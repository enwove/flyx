// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared fake-backend fixture for borrow/return (prefill borrow) fault coverage on CPU CI.
//
// Why it exists (2D offload prep): the offload decision, ledger, cold path and borrow/return
// paths are about to be rewritten and many existing tests will be edited or deleted. On CPU CI
// the only coverage of "borrowed VRAM is returned, and what happens when the return fails" was
// two hand-written fake backends: elastic_load_test's hook table and inkling2_test's FakeBorrow.
// This header concentrates that coverage in one place under tests/, so later test edits cannot
// silently drop it. Product code is untouched.
//
// Contents (union of both fakes; behavior identical to the originals):
//   flyx::test::fake_backend -- elastic_load_test.cpp's fake backend (former lines 61-1367).
//     Entries: probe, device_stats, host_pinned, estimate_load, draft_weights, open, close,
//       lower, plan_free, memory, trim, seq_size, seq_new_in, prefill_align, seq_new, seq_free,
//       prefill, read, launch, last_error, snapshot_save/bytes/load, link_rate, cold_routes,
//       prefill_rows_like, plan_apply, set_expert_residency.
//     Faults: open OOM ladder (always/eagle4/allocator caps/refused splits/MTP past/any-mtp/
//       any-drafter/any-dflash/non-nvfp4-dflash, residue), non-VRAM errors, remap/WDDM refusals,
//       partial shrink/grow (half moves, first-page OOM, sticky bytes, plateaus), context loss
//       (mid-prefill fault-under-reserve, launch-time loss, residency-time loss), seq failures
//       after moves, scratch/session accounting, snapshot refusals, trim/speed memory, pin caps.
//     Counters: open calls/now/most, closes, exact-path opens, est calls, residency calls,
//       resident experts per layer, pass rows, seq layouts, snapshot bytes, etc.
//   flyx::test::fake_borrow -- inkling2_test.cpp's FakeBorrow (former lines 2972-3406).
//     Entries: probe, device_stats, link_rate, estimate_load, open, memory, seq_size, seq_new,
//       seq_new_in, seq_free, lower, plan_free, request_boundary, set_expert_residency,
//       expert_cold_routes, replay_head, seq_limits, prefill, launch, launch_batch,
//       keep_lent_pages, ready, last_error.
//     Faults: max_prefill_rows, OOM above rows for borrow plans, temporary-plan lower OOM,
//       host-allocation throw after temporary lower/probe shrink, refused seq rows/limits,
//       residency refusal when requests open (quiescence contract), before_borrow_shrink /
//       on_prefill / on_ready / on_check_replay / before_prefill_barrier injections.
//     Counters/trace: requests, boundary2 calls, refused residency calls, residency history,
//       prefill calls (rows/experts/is_borrow), decode experts, route queries, live sessions and
//       session bytes, borrow workspace/base workspace, borrow plans live, moves string
//       (s shrink, g grow, l temporary lowered, x refused, f freed, p borrow pass; '+' kept).
//
// Known semantic differences (kept as two variants, not force-merged):
//   - set_expert_residency: fake_backend tracks per-layer experts, pages of 2 MiB, fake-clock
//     timing, WDDM remap refusals, partial moves and context loss; it returns 2 when the open
//     kept every expert (nothing mapped). fake_borrow enforces the request_boundary quiescence
//     contract (returns 1 when requests are open), records residency_history/moves, and uses
//     asymmetric shrink/grow timing. Tests needing the CUDA contract use fake_borrow's.
//   - memory/lower accounting: fake_backend models weights+workspace+scratch vs free VRAM with
//     reserve floors and speed/trimmable bytes; fake_borrow models base_weights + resident
//     experts + base_ws + borrow_ws + live sessions vs free VRAM with granularity. Same borrow
//     shape, different ledger details; both preserved.
//   - session tracking: fake_backend sizes sessions via seq_size hooks (per-ctx bytes, pin caps,
//     strata/QSA); fake_borrow tracks live sessions/bytes in seq_new/seq_new_in/seq_free with a
//     fixed session_bytes model. Both preserved.
// New tests should prefer fake_borrow for borrow/return state machines (request_boundary,
// keep_lent_pages, temporary plans) and fake_backend for open/OOM-ladder and residency fault
// injection; both namespaces are available from this header.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backends/cuda/runtime/prefill_width.h"
#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/interfaces/options.h"
#include "core/modelfile/readers.h"
#include "core/os/env.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/budget.h"
#include "core/plan/chooser.h"
#include "core/plan/residency_fitter.h"
#include "core/session/prefix_cache.h"
#include "core/session/session.h"
#include "flyx/backend_abi.h"
namespace flyx::test::fake_backend {
inline const flyx_backend_api* g_backend = nullptr;
inline std::string g_err;
inline uint64_t g_total_vram = 0;
inline uint64_t g_free_vram = 0;
inline uint64_t g_probe_free_vram = 0;  // nonzero: the device's probe reports this (another program's memory, freed by the open)
inline uint64_t g_reserve_floor = 0;
inline uint64_t g_target_bytes = 8ull << 30;
inline uint64_t g_dflash_bytes = 3800ull << 20;
inline uint64_t g_dflash_savings = 2700ull << 20;  // savings from compacting DFlash2 -> NVFP4
inline uint64_t g_mtp_bytes = 300ull << 20;
inline bool g_oom_non_nvfp4_dflash = false;
inline bool g_oom_any_dflash = false;
inline bool g_oom_any_drafter = false;
inline bool g_oom_any_mtp = false;  // a model with an MTP layer refused for memory
inline bool g_oom_always = false;
inline bool g_oom_eagle4 = false;
inline bool g_refuse_dflash = false;  // a model with DFlash2 refused (not for memory: a drafter the backend does not run)
inline bool g_refuse_mtp = false;     // ... with MTP
inline int g_oom_mtp_past = 0;        // past this many opens, a model with MTP refused for memory (0: never)
inline int g_shrink_at_close = 0;     // at this close, free VRAM g_shrink_bytes less (another process took it; 0: never)
inline uint64_t g_shrink_bytes = 0;
inline int g_closes = 0;
inline int g_exact_path_opens = 0;  // opens whose options name expert_path=exact
inline int g_auto_switch = -1;
inline bool g_non_vram_error = false;
inline bool g_generic_rc_with_vram_text = false;
inline int g_open_calls = 0;
inline int g_open_now = 0, g_open_most = 0;  // models open at once (hook_open, hook_close), and the most
inline bool g_expert_caps = false, g_layer_caps = false;
inline bool g_mapped_experts = false;
inline bool g_cpu_experts = false;  // a split of fewer than every expert takes the CPU's arithmetic (cpu_experts)
// expert_path=auto takes the CPU path (cpu_experts as above), as x8's rates make it, unless the options name the
// mapped path or the hybrid; g_cpu_path_opens counts the opens it took the CPU path at.
inline bool g_auto_cpu_path = false;
inline bool g_q8x_cpu_path = false;
inline int g_cpu_path_opens = 0;
inline uint64_t g_dspark_bytes = 300ull << 20;
inline uint64_t g_session_bytes = 0;
inline uint32_t g_used_experts = 0, g_used_layers = 0;
inline int g_open_round_rows = 0;
struct EstCall {
  bool has_df = false;
  bool has_mtp = false;
  bool has_dspark = false;
  uint32_t exp_cap = 0;
  int round_rows = 0;
};
inline std::vector<EstCall> g_est_calls;
inline bool g_round_rows_crossover = false;
inline int g_allocator_experts = -1;
inline int g_allocator_experts_plain = -1;  // without a drafter, when set: the device takes more experts (-2: every one)
inline std::vector<int> g_refused_experts;  // splits (resident experts per layer) whose weights the device refuses
// Device memory a refused open leaves held (what the process keeps of a failed attempt), taken off the free memory.
inline uint64_t g_oom_residue = 0;
inline uint64_t g_expert_bytes = 64ull << 20;  // an expert's bytes, every layer's, on the GPU or in host memory
inline uint64_t g_expert_page_bytes = 0;       // when > 0, round offloaded resident expert bytes down to this page size
inline uint64_t g_session_host_bytes = 0;  // host memory every session keeps (its checkpoints), whatever its layout
inline uint64_t g_session_host_per_ctx = 0;  // and a context position's, whatever its layout (a hosted store, say)
// A QSA model's session (flyx_seq_size::qsa_round_bytes, qsa_prompt_bytes): a round's reads into the QSA layers'
// device caches and a prompt row's (0: the backend's).
inline uint64_t g_seq_qsa_round_bytes = 0, g_seq_qsa_prompt_bytes = 0;
inline int g_est_ple_placement = 0;  // when set, the estimate's PLE placement (FLYX_PLE_*)
inline int g_open_ple = -1;          // the PLE placement the last open was given
inline uint64_t g_qsa_host_row = 0;
inline int g_mock_cpu_expert_token = 0;  // positive only while checking the tokens of a particular CPU split
inline std::vector<int32_t> g_seen_dw;
inline std::string g_active_dw;
inline std::string g_opaque_options;
inline int g_vision_device = 0, g_vision_quant = 0;
inline uint64_t g_file_bytes = 0, g_kv_row_bytes = 0;
inline std::vector<std::pair<int, int>> g_target_options;
enum class Refusal { none, lower, size };
inline Refusal g_refusal = Refusal::none;
// Refusal::size past this many rows of a prefill pass lowered since the open (0: the first open's sessions).
inline int g_size_max_rows = 0, g_prefill_rows = 0;
inline int g_align = 0;  // the backend's prefill alignment, if given
inline bool g_custom_memory = false;
inline uint64_t g_mem_weights = 0;
inline uint64_t g_mem_workspace = 0;
inline uint64_t g_mem_dflash = 0, g_mem_mtp = 0;  // what a model opened with DFlash2 / MTP holds of the GPU besides
inline bool g_opened_dflash = false, g_opened_mtp = false;
inline uint64_t g_seq_per_ctx_bytes = 0;
inline uint64_t g_seq_fixed_bytes = 64ull << 20;  // beside g_seq_per_ctx_bytes: a session's fixed state on the device
inline uint64_t g_oom_raise_floor = 0;
inline int g_seq_new_calls = 0;
// A strata-capable backend under the cpu_ref one (ABI 60, FLYX_KV_AUTO): its switch a backend option's
// (strata_from=N among the options the engine passes), else the layout's (a position; -1: 0; FLYX_STRATA_ADVISE: the
// GPU part, at least kFloor positions, no later than the open's), else the open's (g_lock); a session with a switch
// before its context keeps copies of g_copy_bytes a position on the device.  Off: cpu_ref's own (every position
// exact, no switch).
inline bool g_strata = false;
inline int g_lock = -1;
inline uint64_t g_copy_bytes = 0;
inline int g_advice_calls = 0;
// Measuring (prepare_strata_advice, when the test puts hook_prepare in the table): its calls, what the engine passed
// (the cache directory's name copied), and the switch it then advises (-1: the hook's rule above).
inline int g_prepare_calls = 0, g_measured = -1;
inline flyx_strata_request g_request{};
inline std::string g_request_dir;
inline std::vector<flyx_seq_layout> g_seq_layouts;  // the layouts sessions were made of (seq_new_in)
// Per-request plans: the model's experts a layer (the estimate's whole fit), memory() weights by the open's split
// and the residency set since, set_expert_residency's calls and whether it refuses.
inline int g_model_experts = 8;
inline std::vector<int>* g_cost_fit_splits = nullptr;
inline bool g_split_memory = false;
inline int g_residency_calls = 0;
inline bool g_residency_refuse = false;
inline bool g_open_mapped = false;  // the open kept fewer experts than the model has: some mapped, the residency moves
// The resident experts of each of four layers, as the CUDA backend places pages per plane: the open's split in each, a
// warm start's placement (g_warm_open: one expert moved from the first layer to the second, as promote(Load) moves pages
// across layers by the profile), and a residency change moving every layer by the count's change (set_resident's).
inline std::vector<int> g_layer_experts;
inline bool g_warm_open = false;
// The device as memory, for the load's retry ladder: the weights the open's split holds (g_open_weights, the estimate's
// bytes), a prefill pass's buffers g_ws_per_row bytes a row (the rows of the pass lowered last), the sessions beside
// them.  A prefill pass whose buffers do not fit beside the weights in the free memory less the backend's floor is
// refused, as the CUDA backend's allocator refuses it (the engine's own reserve is larger).  0: off.
inline uint64_t g_ws_per_row = 0, g_ws_fixed = 0, g_open_weights = 0;
inline int g_ws_rows = 0;
inline bool g_keep_prefill_buffers = false;
inline int g_layer_major_base = 0;
inline uint64_t g_wide_session_host_bytes = 0;
inline std::map<flyx_plan*, std::multiset<int>::iterator> g_session_prefill_plans;
inline std::multiset<int> g_session_prefill_rows;
std::function<void()> g_on_lower_prefill;
inline uint64_t g_temp_row_bytes = 0, g_temp_extra_bytes = 0, g_temp_live_bytes = 0;
inline flyx_plan* g_temp_plan = nullptr;
inline uint64_t g_partial_borrowed_bytes = 0;
inline bool g_partial_shrink = false;
inline int g_partial_shrink_after = 0;  // shrinks that move whole before g_partial_shrink stops one part way
inline bool g_probe_remap_failure = false;
inline int g_wide_lower_refusals = 0;  // the next 1,024-row prefill lowerings the device refuses (out of memory)
inline int g_widest_routes = 0;
// A device that cannot run the load's prompt: every prefill fails with this status (0: off), as a CUDA fault does.
inline int g_prefill_rc = 0;
// A device whose context fails at this round launch (1: the load's first; 0: never) and says so only to memory(), as
// the backend's latch answers FLYX_ERR_DEVICE from then on: the launch, its read and the passes after it succeed.
inline int g_lose_context_at_launch = 0, g_launches = 0;
inline bool g_context_lost = false;
// On the device as memory: the bytes the calibration's scratch sequence (seq_new) holds while it lives, and a device
// whose kernels fault once less than the engine's reserve is free when they run (the driver's own allocations find no
// room), every prefill failing after, as a CUDA context does.
inline uint64_t g_scratch_bytes = 0, g_scratch_live = 0;
inline uint64_t g_seq_alloc_on_prefill = 0, g_seq_alloc_live = 0;
inline int g_prefill_fail_rows = 0;
std::function<int(int, int)> g_pass_ms_fn;
inline int g_pass_call_idx = 0;
// Passes of more rows than this (0: none) are the load's prefill borrow probe's (Engine::time_borrow_passes) in tests
// whose prompts are all narrower: counted, their compute skipped, timed at a constant cost a row.
inline int g_probe_rows = 0;
inline bool g_fault_under_reserve = false, g_faulted = false;
// And a device whose allocator refuses the scratch sequence where the free memory less its floor does not hold it.
inline bool g_scratch_refuse = false;
// A move's failures: seq_new_in refusals after the next residency change (returning g_seq_failure_rc: the device's
// room, or the session's page-locked host memory), and the bytes a residency change back up leaves on the device
// besides (a backend whose way back is not exact; a change down takes them off).
inline int g_fail_seqs_on_move = 0, g_seq_failures = 0;
inline int g_seq_failure_rc = FLYX_ERR_OOM;
inline uint64_t g_sticky_bytes = 0, g_weights_extra = 0;
inline uint64_t g_shrink_shortfall_per_expert = 0;
inline uint64_t g_first_shrink_plateau = 0;
// Residency changes up that move half the way, then find the device short (FLYX_ERR_OOM, the pages moved standing),
// the next this many.
inline int g_partial_grows = 0;
// Residency changes up the driver refuses at their first remap for a moment (WDDM), nothing moved: the next this many.
inline int g_remap_refusals = 0;
// Residency changes up that find the device's context failed (FLYX_ERR_DEVICE, memory() answering it from then on, as
// the CUDA backend's latch does), nothing moved: the request plans' residency probe's way back.
inline bool g_residency_loses_context = false;
// Queries (set_expert_residency's -1) that fail with an error: the next this many.
inline int g_query_errors = 0;
// Residency changes down whose first host page finds no room (FLYX_ERR_OOM, nothing moved): the next this many.
inline int g_shrink_refusals = 0;
// The timing hooks can advance a virtual clock instead of measuring through wall-clock delays.
inline std::atomic<bool> g_fake_clock{false};
inline std::atomic<double> g_fake_clock_ms{1000.0};
inline double g_residency_ms = 0.0, g_seq_ms = 0.0, g_snapshot_ms = 0.0;
inline uint64_t g_last_snapshot_bytes = 0;

inline double fake_now_ms() { return g_fake_clock_ms.load(std::memory_order_acquire); }

inline void advance_fake_clock(double delta_ms) {
  double cur = g_fake_clock_ms.load(std::memory_order_acquire);
  while (!g_fake_clock_ms.compare_exchange_weak(cur, cur + delta_ms, std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
  }
}

struct ScopedFakeClock {
  os::NowMsFn prev = nullptr;
  explicit ScopedFakeClock(double start_ms = 1000.0) {
    g_fake_clock_ms.store(start_ms, std::memory_order_release);
    g_fake_clock.store(true, std::memory_order_release);
    prev = os::set_now_ms_for_test(&fake_now_ms);
  }
  ~ScopedFakeClock() {
    os::set_now_ms_for_test(prev);
    g_fake_clock.store(false, std::memory_order_release);
    g_residency_ms = g_seq_ms = g_snapshot_ms = 0.0;
  }
  ScopedFakeClock(const ScopedFakeClock&) = delete;
  ScopedFakeClock& operator=(const ScopedFakeClock&) = delete;
};
inline std::vector<int> g_pass_rows;  // the rows of every prefill pass since the last clear
inline std::vector<int> g_unsampled_passes;  // ... of those with no token chosen (the warm-up's: spec::warm_prefill)
// The backend's wider automatic prefill passes, as hook_estimate_load reports them (ABI 88: rows 0, none).
inline int32_t g_wide_rows = 0;
inline uint64_t g_wide_free = 0;
// The estimate sizes the runtime (ABI 63) as the device here takes it: a session g_session_bytes, a prefill pass
// g_ws_per_row bytes a row.  False: it leaves them to min_runtime_bytes.
inline bool g_est_runtime = false;
// The estimate's runtime floor follows its weights, as the CUDA backend's does (interfaces::device_runtime_floor: 5% of
// them between 7.5 and 20 GiB).  False: a fixed 512 MiB.
inline bool g_floor_follows_weights = false;
inline std::vector<int> g_est_ctx;  // with g_est_runtime: the contexts the estimates were asked at
inline bool g_est_quiet = false;    // the hooks' own estimate (hook_open's): not recorded
inline uint64_t g_est_session_less = 0;  // with g_est_runtime: the estimate's session this much short of the device's
inline uint64_t g_est_gather_row = 0;    // with g_est_runtime: the estimate's expert gather buffers a round row (ABI 64)
// With g_est_runtime and sessions sized by their positions (g_seq_per_ctx_bytes, g_session_bytes 0): the estimate's
// session, the least one (its K/V in host memory).
inline uint64_t g_est_session = 0;
// With g_seq_per_ctx_bytes: what a session with any position in host memory keeps on the GPU besides (its stagings),
// so that a tiered session can take more of the GPU than a short context wholly on it.
inline uint64_t g_host_staging_bytes = 0;
// GPU-only K/V (e.g., QSA): session_bytes grows with max_ctx on GPU and ignores host tiering (0 copies, 0 host K/V).
inline bool g_gpu_only_kv = false;
// Bounded sliding-window K/V (e.g., Inkling-2-Mini's 40 SWA layers): GPU-resident up to g_swa_window tokens.
// When g_swa_window < 0, derive the window from desc->states[i].window (the real production model descriptor path).
inline uint64_t g_window_kv_row_bytes = 0;
inline int g_swa_window = 0;
inline int g_open_desc_swa_window = 0;
// When true with g_mapped_experts or g_layer_caps, offloaded weights are pinned-only (mapped or cudaHostAlloc).
inline bool g_pinned_only_offload = false;
// The most expert bytes (with g_layer_caps and g_layer_bytes, with the offloaded dense layers' bytes) the backend maps
// into host memory (0: no bound).  A split that would map more keeps every expert on the device, as CUDA does where
// the cold experts' host pages, with any offloaded dense layer's, exceed what the driver may pin and no CPU path takes
// them (load_layout.cpp), and its estimate is the one with every expert resident.
inline uint64_t g_expert_pin_budget = 0;
inline bool g_pin_fallback_cpu = false;
inline int g_model_dense_layers = 8;
// The process's page-locked memory (flyx_backend_api::host_pinned, Windows' WDDM budget), where g_pin_cap is nonzero:
// the most it may hold (g_pin_cap), what it holds beside the open model (g_pin_other), and the open model's own pins (a
// mapped split's cold experts' host pages, as its estimate prices them: offload_pinned_bytes).  A session pins its host
// bytes (flyx_seq_size::pinned), and one past the room left (cap less usage) is short (pinned_short), as CUDA's.
// g_pin_cap_at_open: the cap an open leaves behind it (another program's pins taken or let go of during it).
inline uint64_t g_pin_cap = 0, g_pin_other = 0, g_open_pins = 0, g_pin_cap_at_open = 0;
// flyx_memory_info::process as a system that tells a process's share: all the device memory the process holds.
inline bool g_report_process = false;

inline int hook_host_pinned(uint64_t* usage, uint64_t* cap) {
  *usage = g_pin_cap ? g_pin_other + g_open_pins : 0;
  *cap = g_pin_cap;
  return 0;
}

inline int desc_max_swa_window(const flyx_model_desc* desc) {
  int w = 0;
  if (!desc) return 0;
  for (int i = 0; i < desc->n_states; ++i)
    if (desc->states[i].kind == FLYX_STATE_KV && desc->states[i].window > w) w = desc->states[i].window;
  return w;
}

inline bool patch_gguf_u32(const std::string& src, const std::string& dst, const std::string& key, uint32_t value) {
  std::ifstream in(src, std::ios::binary);
  if (!in) return false;
  std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const size_t pos = data.find(key);
  if (pos == std::string::npos || pos + key.size() + 8 > data.size()) return false;
  uint32_t type = 0;
  std::memcpy(&type, data.data() + pos + key.size(), 4);
  if (type != 4u) return false;  // GGUF_TYPE_UINT32
  std::memcpy(&data[pos + key.size() + 4], &value, 4);
  std::ofstream out(dst, std::ios::binary | std::ios::trunc);
  out.write(data.data(), std::streamsize(data.size()));
  return out.good();
}
// Per-token non-KV metadata (like CUDA's 4 B/token s->oracle) and conservative pre-open session overestimate.
inline uint64_t g_est_oracle_per_tok = 0;
inline uint64_t g_est_session_more = 0;
// Separate per-layer weight size when both g_expert_caps and g_layer_caps are active (hybrid MoE+dense).
inline uint64_t g_layer_bytes = 0;
// Number of prefill hook_lower calls to fail with OOM immediately after hook_trim releases speed memory.
inline int g_lower_oom_after_trim = 0;
inline double g_link_rate_bytes_per_ms = 0;
inline int g_link_rate_rc = 0;
inline int g_link_rate_calls = 0;
// Optional head copies kept for speed only (flyx_memory_info::speed: head_w12, head_cert), excluded from
// estimate_load::weights_bytes, allocated on open when room allows, and released by trim().
inline uint64_t g_speed_bytes = 0, g_open_speed = 0;
// Optional draft-head copies (trim() steps 3-4: h.draft, h.coarse, markov_coarse), reported in mi.trimmable but NOT
// in mi.speed (so speed_in_the_way() never trims them).
inline uint64_t g_draft_speed_bytes = 0, g_open_draft_speed = 0;
// Backend-reported allocation piece granularity (flyx_memory_info::granularity; default 8 MiB matching CUDA VMM piece).
inline uint64_t g_granularity = 8ull << 20;
// Optional split/drafter-dependent session extra past the estimate (tests oscillation & drafter key separation).
std::function<uint64_t(int kept, bool has_df, bool has_mtp)> g_extra_fn;
// Extra workspace deducted when prefill widens past 256 rows (tests pre-widen_prefill room_final measurement).
inline uint64_t g_widen_extra_ws = 0;
// External VRAM freed or allocated during hook_open (tests immunity to external VRAM changes).
inline uint64_t g_external_free_on_open = 0;
inline uint64_t g_external_alloc_on_open = 0;
// Extra non-trimmable fixed model bytes held by open() past estimate_load::weights_bytes.
inline uint64_t g_unestimated_fixed_bytes = 0;
// Extra session_bytes reported by hook_estimate_load when gpu_layers_plus_one != 0 (tests canonical caps key).
inline uint64_t g_est_session_capped_delta = 0;
// Optional backend prefill row cap reported by hook_probe and enforced in hook_lower (0 = pass through backend).
inline int32_t g_max_prefill_rows = 0;
// Per-request plans with prefill buffers that grow with the rows (g_split_memory's workspace): bytes a row, 0: off.
inline uint64_t g_split_ws_per_row = 0;
// Optional per-row session device growth past 256 prefill rows (SWA rings/stagings; ABI 63 session_row_bytes).
inline uint64_t g_seq_row_bytes = 0;


inline bool has_block(const flyx_model_desc* desc, int kind) {
  for (int i = 0; i < desc->n_blocks; ++i)
    if (desc->blocks[i].kind == kind) return true;
  return false;
}

inline int hook_probe(flyx_device_info* out) {
  const int rc = g_backend->probe(out);
  if (rc != 0) return rc;
  out->mem_total = g_total_vram;
  out->mem_free = g_probe_free_vram ? g_probe_free_vram : g_free_vram;
  out->reserve_floor = g_reserve_floor;
  if (g_max_prefill_rows > 0) out->max_prefill_rows = g_max_prefill_rows;
  return 0;
}

inline int hook_device_stats(flyx_device_stats* out) {
  *out = {};
  if (g_total_vram == 0) return -1;
  out->mem_total = g_total_vram;
  out->mem_used = g_total_vram > g_free_vram ? g_total_vram - g_free_vram : 0;
  return 0;
}

inline int hook_estimate_load(const flyx_model_desc* desc, const flyx_open_options* opts, uint64_t /*free_vram*/,
                       uint64_t total_vram, flyx_load_estimate* out) {
  *out = {};
  const bool has_df = has_block(desc, FLYX_BLOCK_DFLASH2);
  const bool has_mtp = has_block(desc, FLYX_BLOCK_MTP);
  const bool has_ds = has_block(desc, FLYX_BLOCK_DSPARK);
  g_est_calls.push_back({has_df, has_mtp, has_ds, opts ? opts->gpu_experts_plus_one : 0u, opts ? opts->round_rows : 0});
  out->cold_pad = FLYX_ESTIMATE_COLD_PATH_RESOLVED;
  if (g_cost_fit_splits && opts->gpu_experts_plus_one)
    g_cost_fit_splits->push_back(int(opts->gpu_experts_plus_one - 1));
  const int32_t dw = opts ? opts->draft_weights : FLYX_DRAFT_WEIGHTS_AUTO;
  uint64_t draft_b = 0, savings = 0;
  if (has_df) {
    const uint64_t df_nvfp4 = g_dflash_bytes > g_dflash_savings ? g_dflash_bytes - g_dflash_savings : 0;
    if (dw == FLYX_DRAFT_WEIGHTS_NVFP4) {
      draft_b += df_nvfp4;
    } else {
      draft_b += g_dflash_bytes;
      savings += g_dflash_savings;
    }
  }
  if (has_mtp) draft_b += g_mtp_bytes;
  if (has_ds) draft_b += g_dspark_bytes;
  out->weights_bytes = g_target_bytes + draft_b;
  if (g_expert_caps && g_layer_caps && g_layer_bytes > 0) {
    int kept_e =
        opts->gpu_experts_plus_one ? std::min(int(opts->gpu_experts_plus_one - 1), g_model_experts) : g_model_experts;
    const int kept_l = opts->gpu_layers_plus_one ? std::min(int(opts->gpu_layers_plus_one - 1), g_model_dense_layers)
                                                : g_model_dense_layers;
    // The pinned budget holds the cold experts and the offloaded dense layers together (CUDA's offload plan).
    const bool pin_exceeded = kept_e < g_model_experts && g_expert_pin_budget &&
                              (uint64_t(g_model_experts - kept_e) * g_expert_bytes +
                               uint64_t(g_model_dense_layers - kept_l) * g_layer_bytes > g_expert_pin_budget);
    if (pin_exceeded && !g_pin_fallback_cpu)
      kept_e = g_model_experts;
    out->experts_per_layer = g_model_experts;
    out->dense_layers = g_model_dense_layers;
    const uint64_t total_exp = uint64_t(g_model_experts) * g_expert_bytes;
    const uint64_t kept_exp = uint64_t(kept_e) * g_expert_bytes;
    const uint64_t total_lay = uint64_t(g_model_dense_layers) * g_layer_bytes;
    const uint64_t kept_lay = uint64_t(kept_l) * g_layer_bytes;
    out->weights_bytes = g_target_bytes + draft_b + kept_exp + kept_lay;
    const uint64_t cold_exp = total_exp - kept_exp, cold_lay = total_lay - kept_lay;
    out->offload_pageable_bytes = g_pinned_only_offload ? 0 : cold_exp + cold_lay;
    out->offload_pinned_bytes = (g_mapped_experts ? cold_exp : 0) + (g_pinned_only_offload ? cold_lay : 0);
    out->cpu_experts = (g_cpu_experts && kept_e < g_model_experts) || (pin_exceeded && g_pin_fallback_cpu);
    if (kept_e < g_model_experts)
      out->cold_path = out->cpu_experts || !g_mapped_experts ? plan::kCpuPath : plan::kMapped;
  } else if (g_expert_caps || g_layer_caps) {
    const uint32_t requested = g_expert_caps ? opts->gpu_experts_plus_one : opts->gpu_layers_plus_one;
    int kept = requested ? std::min(int(requested - 1), g_model_experts) : g_model_experts;
    const bool pin_exceeded = g_expert_caps && g_expert_pin_budget &&
                              uint64_t(g_model_experts - kept) * g_expert_bytes > g_expert_pin_budget;
    if (pin_exceeded && !g_pin_fallback_cpu)
      kept = g_model_experts;
    out->experts_per_layer = g_expert_caps ? g_model_experts : 0;
    out->dense_layers = g_layer_caps ? 8 : 0;
    const uint64_t total_exp = uint64_t(g_model_experts) * g_expert_bytes;
    const uint64_t raw_kept = uint64_t(kept) * g_expert_bytes;
    const uint64_t kept_bytes = (g_expert_page_bytes && kept < g_model_experts)
                                    ? (raw_kept / g_expert_page_bytes) * g_expert_page_bytes
                                    : raw_kept;
    out->weights_bytes = g_target_bytes + draft_b + kept_bytes;
    const uint64_t off_bytes = total_exp > kept_bytes ? total_exp - kept_bytes : 0;
    if ((g_mapped_experts || g_layer_caps) && g_pinned_only_offload) {
      out->offload_pinned_bytes = off_bytes;
      out->offload_pageable_bytes = 0;
    } else {
      out->offload_pageable_bytes = off_bytes;
      if (g_mapped_experts) out->offload_pinned_bytes = off_bytes;
    }
    if (g_round_rows_crossover && opts && opts->round_rows >= 4 && off_bytes > 0) {
      // Simulate crossover at 4r (CPU path adds extra pageable host footprint vs 1r hybrid).
      out->offload_pageable_bytes += 64ull << 20;
    }
    out->cpu_experts = (g_cpu_experts && g_expert_caps && kept < g_model_experts) || (pin_exceeded && g_pin_fallback_cpu);
    if (g_auto_cpu_path) {
      const std::string_view o = opts->options ? opts->options : "";
      out->cpu_experts = kept < 8 && o.find("expert_path=mapped") == o.npos && o.find("expert_path=hybrid") == o.npos &&
                         o.find("expert_path=exact") == o.npos;
    }
    if (g_expert_caps && kept < g_model_experts)
      out->cold_path = out->cpu_experts || !g_mapped_experts ? plan::kCpuPath : plan::kMapped;
    if (g_q8x_cpu_path && g_expert_caps && kept < g_model_experts) {
      out->cold_path = plan::kCpuPath;
      out->cpu_experts = 0;
    }
  }
  out->target_kv_bytes_per_position = g_kv_row_bytes;
  if (g_qsa_host_row && interfaces::backend_opt_get(opts->options, "qsa_host") != "0") {
    const bool exact = interfaces::backend_opt_get(opts->options, "qsa_host_store") == "exact";
    out->qsa_host_bytes_per_position = g_qsa_host_row * (exact ? 2 : 1);
  }
  out->window_kv_bytes_per_position = g_window_kv_row_bytes;
  out->draft_weights_bytes = draft_b;
  out->draft_compact_savings = savings;
  out->min_runtime_bytes = g_floor_follows_weights ? interfaces::device_runtime_floor(out->weights_bytes) : 512ull << 20;
  if (g_est_runtime) {
    if (!g_est_quiet) g_est_ctx.push_back(opts ? opts->max_ctx : 0);
    const int est_ctx = std::max(0, opts ? opts->max_ctx : 0);
    const int swa_win = g_swa_window < 0 ? desc_max_swa_window(desc) : g_swa_window;
    const uint64_t swa_bytes =
        g_window_kv_row_bytes > 0 && swa_win > 0 ? uint64_t(std::min(est_ctx, swa_win)) * g_window_kv_row_bytes : 0;
    if (g_gpu_only_kv && g_seq_per_ctx_bytes > 0) {
      const uint64_t full = g_seq_fixed_bytes + swa_bytes + uint64_t(est_ctx) * g_seq_per_ctx_bytes;
      out->session_bytes = full - std::min(full, g_est_session_less) + g_est_session_more;
    } else {
      out->session_bytes = (g_est_session ? g_est_session : g_session_bytes - std::min(g_session_bytes, g_est_session_less)) +
                           swa_bytes + uint64_t(est_ctx) * g_est_oracle_per_tok + g_est_session_more;
    }
    if (g_est_session_capped_delta && g_layer_caps && opts && opts->gpu_layers_plus_one != 0)
      out->session_bytes += g_est_session_capped_delta;
    out->gather_row_bytes = g_est_gather_row;
    out->prefill_fixed_bytes = g_ws_fixed;
    out->prefill_row_bytes = g_ws_per_row;
    out->session_row_bytes = g_seq_row_bytes;
  }
  out->comfort_margin_bytes = total_vram > 0 ? (1536ull << 20) : 0;
  if (g_est_ple_placement) out->ple_placement = g_est_ple_placement;
  out->wide_prefill_rows = g_wide_rows;
  out->wide_prefill_free = g_wide_free;
  return 0;
}

inline const char* hook_draft_weights(flyx_bmodel*) { return g_active_dw.c_str(); }

// The cold-expert arithmetic and path of the last open (hook_plan_apply reports them): the estimate's at the open's own
// options (hook_estimate_load's cpu_experts and cold_path), so a test's estimate and its bind never disagree.  Taken at
// the open, whose descriptor is alive then, and without the estimate's records (g_est_calls, g_cost_fit_splits).
inline bool g_open_cpu_experts = false;
inline int g_open_cold_path = 0;  // plan::ColdPath; kNoPath where every expert is resident
inline void open_arithmetic(const flyx_model_desc* desc, const flyx_open_options* opts) {
  const size_t calls = g_est_calls.size(), splits = g_cost_fit_splits ? g_cost_fit_splits->size() : 0;
  const bool quiet = std::exchange(g_est_quiet, true);
  flyx_load_estimate est{};
  hook_estimate_load(desc, opts, g_free_vram, g_total_vram, &est);
  g_est_quiet = quiet;
  g_est_calls.resize(calls);
  if (g_cost_fit_splits) g_cost_fit_splits->resize(splits);
  g_open_cpu_experts = est.cpu_experts != 0;
  g_open_cold_path = est.cold_path;
}

// A refused open: what it leaves held comes off the free memory (g_oom_residue).
inline int refused() {
  g_free_vram -= std::min(g_free_vram, g_oom_residue);
  return FLYX_ERR_OOM;
}

inline int hook_open(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  ++g_open_calls;
  g_open_desc_swa_window = desc_max_swa_window(desc);
  g_prefill_rows = 0;
  g_used_experts = opts->gpu_experts_plus_one;
  g_used_layers = opts->gpu_layers_plus_one;
  g_open_round_rows = opts->round_rows;
  g_open_ple = opts->ple_placement;
  g_open_mapped = !g_q8x_cpu_path && g_used_experts != 0 && int(g_used_experts) - 1 < g_model_experts;
  g_layer_experts.assign(4, g_used_experts ? std::min(int(g_used_experts) - 1, g_model_experts) : g_model_experts);
  if (g_warm_open && g_open_mapped && g_layer_experts[0] > 0) --g_layer_experts[0], ++g_layer_experts[1];
  g_file_bytes = 0;
  for (int i = 0; i < desc->n_weights; ++i)
    if (auto* t = desc->weights[i].t) g_file_bytes += t->nbytes;
  g_target_options.emplace_back(opts->kv_fp8, opts->lock_auto_from ? opts->auto_from : -1);
  g_lock = opts->lock_auto_from ? opts->auto_from : -1;
  const int32_t dw = opts ? opts->draft_weights : FLYX_DRAFT_WEIGHTS_AUTO;
  g_seen_dw.push_back(dw);
  g_opaque_options = opts->options;
  open_arithmetic(desc, opts);
  g_cpu_path_opens += g_auto_cpu_path && g_opaque_options.find("expert_path=mapped") == std::string::npos &&
                      g_opaque_options.find("expert_path=hybrid") == std::string::npos &&
                      g_opaque_options.find("expert_path=exact") == std::string::npos;
  if (g_pin_fallback_cpu) {
    flyx_load_estimate est{};
    hook_estimate_load(desc, opts, g_free_vram, g_total_vram, &est);
    g_cpu_path_opens += est.cpu_experts != 0;
  }
  g_exact_path_opens += g_opaque_options.find("expert_path=exact") != std::string::npos;
  g_vision_device = opts->vision_device;
  g_vision_quant = opts->vision_quant;
  if (g_non_vram_error) {
    g_err = "options: unknown option \"bad_key\"";
    return -1;
  }
  if (g_generic_rc_with_vram_text) {
    g_err = "Not enough VRAM (simulated non-OOM status -1)";
    return -1;
  }
  const bool drafted =
      has_block(desc, FLYX_BLOCK_DFLASH2) || has_block(desc, FLYX_BLOCK_MTP) || has_block(desc, FLYX_BLOCK_DSPARK);
  const int allowed = !drafted && g_allocator_experts_plain != -1 ? g_allocator_experts_plain : g_allocator_experts;
  if (g_oom_always || (g_oom_eagle4 && has_block(desc, FLYX_BLOCK_EAGLE4)) ||
      (allowed >= 0 && (!g_used_experts || int(g_used_experts - 1) > allowed)) ||
      (g_used_experts && std::count(g_refused_experts.begin(), g_refused_experts.end(), int(g_used_experts - 1)))) {
    g_err = "Not enough VRAM while loading weights (16.00 GB GPU). Use a smaller quantization.";
    return refused();
  }
  const bool has_df = has_block(desc, FLYX_BLOCK_DFLASH2);
  const bool has_mtp = has_block(desc, FLYX_BLOCK_MTP);
  g_opened_dflash = has_df;
  g_opened_mtp = has_mtp;
  if (g_refuse_dflash && has_df) {
    g_err = "the backend does not run DFlash2 here";
    return -1;
  }
  if (g_refuse_mtp && has_mtp) {
    g_err = "the backend does not run MTP here";
    return -1;
  }
  if (g_oom_mtp_past && has_mtp && g_open_calls > g_oom_mtp_past) {
    g_err = "Not enough VRAM while loading weights: 5.00 / 16.00 GB used by other apps. Close other apps.";
    return refused();
  }
  if (g_oom_any_mtp && has_mtp) {
    g_err = "Not enough VRAM while loading weights: 4.50 / 16.00 GB used by other apps. Close other apps.";
    return refused();
  }
  if (g_oom_any_drafter && (has_df || has_mtp)) {
    g_err = "Not enough VRAM while loading weights: 4.00 / 16.00 GB used by other apps. Close other apps.";
    return refused();
  }
  if (g_oom_any_dflash && has_df) {
    g_err = "Not enough VRAM while loading weights: 3.00 / 16.00 GB used by other apps. Close other apps.";
    return refused();
  }
  if (g_oom_non_nvfp4_dflash && has_df && dw != FLYX_DRAFT_WEIGHTS_NVFP4) {
    g_err = "Not enough VRAM while loading weights: 2.00 / 16.00 GB used by other apps. Close other apps.";
    return refused();
  }
  if (has_df) {
    g_active_dw = dw == FLYX_DRAFT_WEIGHTS_NVFP4 ? "nvfp4"
                  : dw == FLYX_DRAFT_WEIGHTS_Q8  ? "q8"
                                                 : "exact";
  } else if (has_mtp) {
    g_active_dw = dw == FLYX_DRAFT_WEIGHTS_EXACT ? "exact"
                  : dw == FLYX_DRAFT_WEIGHTS_Q8  ? "q8"
                                                 : "nvfp4";
  } else {
    g_active_dw.clear();
  }
  if (g_ws_per_row) {
    flyx_load_estimate est{};
    g_est_quiet = true;
    hook_estimate_load(desc, opts, g_free_vram, g_total_vram, &est);
    g_est_quiet = false;
    g_open_weights = est.weights_bytes + g_unestimated_fixed_bytes;
    g_open_speed = g_speed_bytes && g_open_weights + g_speed_bytes + g_reserve_floor <= g_free_vram ? g_speed_bytes : 0;
    g_open_draft_speed =
        g_draft_speed_bytes && g_open_weights + g_open_speed + g_draft_speed_bytes + g_reserve_floor <= g_free_vram
            ? g_draft_speed_bytes
            : 0;
    g_ws_rows = 0;
    if (g_gpu_only_kv && g_open_weights + g_reserve_floor > g_free_vram) {
      g_err = "Not enough VRAM while loading weights (simulated GPU).";
      return refused();
    }
  }
  if (g_external_free_on_open) {
    g_free_vram += g_external_free_on_open;
    g_external_free_on_open = 0;
  }
  if (g_external_alloc_on_open) {
    g_free_vram -= std::min(g_free_vram, g_external_alloc_on_open);
    g_external_alloc_on_open = 0;
  }
  if (g_pin_cap) {
    flyx_load_estimate est{};
    g_est_quiet = true;
    hook_estimate_load(desc, opts, g_free_vram, g_total_vram, &est);
    g_est_quiet = false;
    g_open_pins = est.offload_pinned_bytes;
  }
  if (g_pin_cap_at_open) g_pin_cap = std::exchange(g_pin_cap_at_open, 0);
  // Forward to cpu_ref without CUDA-specific backend options (cpu_ref rejects unknown keys).
  flyx_open_options clean = *opts;
  clean.options = "";
  const int rc = g_backend->open(desc, &clean, out);
  if (rc != 0) g_err = g_backend->last_error();
  if (rc == 0) g_open_most = std::max(g_open_most, ++g_open_now);
  return rc;
}

inline void hook_close(flyx_bmodel* m) {
  if (m) --g_open_now;
  if (m) g_open_pins = 0;
  if (m && ++g_closes == g_shrink_at_close) g_free_vram -= std::min(g_free_vram, g_shrink_bytes);
  g_backend->close(m);
}

// The arithmetic the mocked open applied, for plan_apply: the load trusts the backend's report over the estimate's
// (engine.cpp's opened_expert_fit), so a test whose estimate and open are mocked must mock this too.  It reports the
// estimate's own at the open's options (open_arithmetic): the CPU's arithmetic where the estimate's cpu_experts says so
// (g_cpu_experts with the caps; with g_auto_cpu_path, cold experts under an expert_path=auto that names neither mapped,
// hybrid nor exact, whatever g_cpu_experts says), and the estimate's cold path (none where every expert is resident).
inline int hook_plan_apply(flyx_bmodel*, const flyx_cold_plan*, flyx_cold_state* state) {
  *state = {};
  state->path = g_open_cold_path;
  state->expert_arithmetic =
      g_open_cpu_experts ? FLYX_EXPERT_ARITHMETIC_SPLIT_DEPENDENT : FLYX_EXPERT_ARITHMETIC_PLACEMENT_INVARIANT;
  return 0;
}

inline int hook_memory(flyx_bmodel* m, flyx_memory_info* out);

inline int hook_lower(flyx_bmodel* m, const flyx_program* p, flyx_plan** out) {
  if (p->phase == FLYX_PHASE_PREFILL) g_prefill_rows = std::max(g_prefill_rows, int(p->max_rows));
  if (g_max_prefill_rows > 0 && p->phase == FLYX_PHASE_PREFILL && p->max_rows > g_max_prefill_rows) {
    g_err = "bad row count";
    return -1;
  }
  if (p->phase == FLYX_PHASE_PREFILL) {
    if (auto before_lower = std::exchange(g_on_lower_prefill, {})) before_lower();
    if (g_probe_remap_failure && p->max_rows == 1024) return FLYX_ERR_OOM;
    if (g_wide_lower_refusals > 0 && p->max_rows == 1024) {
      --g_wide_lower_refusals;
      g_err = "prefill buffers: out of GPU memory (the test's device, beside the session)";
      return FLYX_ERR_OOM;
    }
    if (p->temporary && g_temp_row_bytes) {
      const int rc = g_backend->lower(m, p, out);
      if (rc == 0) {
        g_temp_plan = *out;
        g_temp_live_bytes = uint64_t(p->max_rows) * g_temp_row_bytes + (p->max_rows == 4096 ? g_temp_extra_bytes : 0);
      }
      return rc;
    }
  }
  if (g_split_ws_per_row && p->phase == FLYX_PHASE_PREFILL) {
    // The split's weights now (a residency change moves them) and the buffers of the widest prefill plan alive.
    flyx_memory_info mi{};
    const int had = g_ws_rows;
    g_ws_rows = 0;
    hook_memory(m, &mi);
    if (mi.weights + uint64_t(p->max_rows) * g_split_ws_per_row + g_reserve_floor > g_free_vram) {
      g_ws_rows = had;
      g_err = "prefill buffers: out of GPU memory (the test's device)";
      return FLYX_ERR_OOM;
    }
    g_ws_rows = g_keep_prefill_buffers ? std::max(had, int(p->max_rows)) : int(p->max_rows);
  }
  if (g_ws_per_row && p->phase == FLYX_PHASE_PREFILL) {
    const uint64_t ws_need = g_ws_fixed + uint64_t(p->max_rows) * g_ws_per_row;
    if (g_open_weights + ws_need + g_reserve_floor > g_free_vram) {
      g_err = "prefill buffers: out of GPU memory: " + std::to_string(ws_need >> 20) +
              " MiB asked, the driver refused it";
      return FLYX_ERR_OOM;
    }
    g_ws_rows = int(p->max_rows);
  }
  if (p->phase == FLYX_PHASE_PREFILL && g_lower_oom_after_trim > 0 && g_speed_bytes > 0 && g_open_speed == 0) {
    --g_lower_oom_after_trim;
    g_err = "prefill re-lower after trim refused";
    return FLYX_ERR_OOM;
  }
  if (g_refusal == Refusal::lower && g_open_calls == 1) {
    g_err = "prefill allocation refused";
    return FLYX_ERR_OOM;
  }
  const int rc = g_backend->lower(m, p, out);
  if (rc) g_err = g_backend->last_error();
  if (!rc && g_wide_session_host_bytes && p->phase == FLYX_PHASE_PREFILL && !p->temporary)
    g_session_prefill_plans.emplace(*out, g_session_prefill_rows.insert(p->max_rows));
  return rc;
}

inline void hook_plan_free(flyx_plan* p) {
  if (const auto it = g_session_prefill_plans.find(p); it != g_session_prefill_plans.end()) {
    g_session_prefill_rows.erase(it->second);
    g_session_prefill_plans.erase(it);
  }
  if (p == g_temp_plan) {
    g_temp_plan = nullptr;
    g_temp_live_bytes = 0;
  }
  g_backend->plan_free(p);
}

inline int32_t hook_cold_routes(flyx_bmodel*, int32_t rows, double* out, int32_t count) {
  g_widest_routes = std::max(g_widest_routes, int(rows));
  for (int i = 0; i < count; ++i)
    out[i] = std::max(0, g_model_experts - i) * (1.0 - std::pow(0.9999, rows));
  return count;
}

inline int hook_size(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) {
  if (g_refusal == Refusal::size && (g_size_max_rows > 0 ? g_prefill_rows > g_size_max_rows : g_open_calls == 1)) {
    g_err = "round graph scratch allocation refused";
    return FLYX_ERR_OOM;
  }
  const int rc = g_backend->seq_size(m, layout, out);
  if (rc) {
    g_err = g_backend->last_error();
  } else if (g_seq_per_ctx_bytes > 0) {
    const int swa_win = g_swa_window < 0 ? g_open_desc_swa_window : g_swa_window;
    const uint64_t swa_bytes = g_window_kv_row_bytes > 0 && swa_win > 0
                                   ? uint64_t(std::min(std::max(layout->max_ctx, 0), swa_win)) * g_window_kv_row_bytes
                                   : 0;
    if (g_gpu_only_kv) {
      out->device = uint64_t(std::max(layout->max_ctx, 0)) * g_seq_per_ctx_bytes + g_seq_fixed_bytes + swa_bytes;
      out->host = 0;
      out->device_positions = layout->max_ctx;
      out->copies = 0;
    } else {
      const int dev_pos = std::min(layout->max_ctx, layout->device_positions);
      out->device = uint64_t(std::max(dev_pos, 0)) * g_seq_per_ctx_bytes + g_seq_fixed_bytes + swa_bytes;
      out->host = uint64_t(std::max(layout->max_ctx - std::max(dev_pos, 0), 0)) * g_seq_per_ctx_bytes;
      if (out->host) out->device += g_host_staging_bytes;
    }
    if (g_seq_row_bytes && g_ws_rows > 256) out->device += uint64_t(g_ws_rows - 256) * g_seq_row_bytes;
  }
  if (!rc && g_session_bytes) out->device = g_session_bytes;
  if (!rc && g_extra_fn) {
    const uint32_t used = g_layer_caps ? g_used_layers : g_used_experts;
    const int kept = used ? std::min(int(used - 1), g_model_experts) : g_model_experts;
    const uint64_t extra = g_extra_fn(kept, g_opened_dflash, g_opened_mtp);
    if (g_seq_per_ctx_bytes > 0) {
      out->device += extra;
    } else {
      const uint64_t base =
          g_est_session ? g_est_session : g_session_bytes - std::min(g_session_bytes, g_est_session_less);
      out->device = base + extra;
    }
  }
  if (!rc) {
    const int width = cuda::sequence_prefill_width(g_session_prefill_rows, g_ws_rows);
    out->host += g_session_host_bytes + (width > 512 ? g_wide_session_host_bytes : 0) +
                 uint64_t(std::max(layout->max_ctx, 0)) * g_session_host_per_ctx;
  }
  if (!rc) {
    out->pinned = out->host;
    const uint64_t used = g_pin_other + g_open_pins, room = g_pin_cap > used ? g_pin_cap - used : 0;
    out->pinned_short = g_pin_cap && out->pinned > room ? out->pinned - room : 0;
  }
  if (!rc && g_seq_qsa_round_bytes) out->qsa_round_bytes = g_seq_qsa_round_bytes;
  if (!rc && g_seq_qsa_prompt_bytes) out->qsa_prompt_bytes = g_seq_qsa_prompt_bytes;
  if (!rc && g_auto_switch >= 0 && layout->method == FLYX_KV_AUTO) out->strata_from = g_auto_switch;
  if (!rc && g_strata) {
    constexpr int kFloor = 1024;
    const int ctx = layout->max_ctx, dev = std::clamp(layout->device_positions, 0, ctx);
    out->device_positions = dev;  // the part priced (cpu_ref reports every position, a host backend's)
    out->host_mapped = g_opaque_options.find("pageable_kv=on") != std::string::npos
                           ? 0
                           : uint64_t(ctx - dev) * g_seq_per_ctx_bytes;
    int from = ctx;
    if (layout->method == FLYX_KV_STRATA) {
      from = 0;
    } else if (layout->method != FLYX_KV_AUTO) {
      from = ctx;
    } else if (const auto at = g_opaque_options.find("strata_from="); at != std::string::npos) {
      from = std::atoi(g_opaque_options.c_str() + at + 12);
    } else if (layout->strata_from > 0) {
      from = layout->strata_from;
    } else if (layout->strata_from == FLYX_STRATA_AT_ZERO) {
      from = 0;
    } else if (layout->strata_from == FLYX_STRATA_ADVISE) {
      ++g_advice_calls;
      const int host = dev >= ctx ? ctx : dev >= kFloor ? dev : std::min(ctx, kFloor);
      from = g_measured >= 0 ? g_measured : std::min(g_lock >= 0 ? g_lock : INT32_MAX, host);
    } else {
      from = g_lock >= 0 ? g_lock : dev;
    }
    const bool copy = from < ctx;
    out->strata_from = copy ? from : ctx;
    out->copies = copy ? 2 : 0;
    if (copy) out->device += g_copy_bytes * uint64_t(ctx);
  }
  return rc;
}

inline int hook_prepare(flyx_bmodel*, const flyx_seq_layout* layout, const flyx_strata_request* req, flyx_strata_report* out) {
  *out = {};
  if (!req) return 0;  // the engine froze another placement: nothing kept to forget here
  ++g_prepare_calls;
  g_request = *req;
  g_request_dir = req->cache_dir ? req->cache_dir : "";
  *out = {};
  out->source = FLYX_STRATA_MEASURED;
  out->strata_from = std::min(g_measured, layout->max_ctx);
  out->points = 2;
  out->wall_ms = 1;
  std::snprintf(out->note, sizeof(out->note), "hook");
  return 0;
}

inline int hook_memory(flyx_bmodel* m, flyx_memory_info* out) {
  if (g_context_lost) {
    g_err = "the GPU's CUDA context failed (cudaErrorIllegalAddress, injected); every later call on the GPU fails the "
            "same way: restart flyx";
    return FLYX_ERR_DEVICE;
  }
  if (g_ws_per_row) {
    *out = {};
    out->total = g_total_vram;
    out->weights = g_open_weights + g_open_speed + g_open_draft_speed;
    out->speed = g_open_speed;
    out->trimmable = g_open_speed + g_open_draft_speed;
    out->granularity = g_granularity;
    out->workspace = g_ws_fixed + uint64_t(g_ws_rows) * g_ws_per_row + (g_ws_rows > 256 ? g_widen_extra_ws : 0);
    out->free = g_free_vram - std::min(g_free_vram, out->weights + out->workspace + g_scratch_live + g_seq_alloc_live);
    out->reserve_floor = g_reserve_floor;
    if (g_report_process) out->process = out->weights + out->workspace + g_scratch_live + g_seq_alloc_live;
    return 0;
  }
  if (g_split_memory) {
    const int kept = g_used_experts ? std::min(int(g_used_experts) - 1, g_model_experts) : g_model_experts;
    *out = {};
    out->total = g_total_vram;
    out->free = g_free_vram;
    out->weights = g_target_bytes + uint64_t(kept) * g_expert_bytes + g_weights_extra - g_partial_borrowed_bytes +
                   uint64_t(std::max(0, g_allocator_experts - kept)) * g_shrink_shortfall_per_expert +
                   (kept == g_allocator_experts - 1 ? g_first_shrink_plateau : 0);
    const int ws_rows = g_layer_major_base ? std::min(g_layer_major_base, g_ws_rows) : g_ws_rows;
    out->workspace = (g_split_ws_per_row ? uint64_t(ws_rows) * g_split_ws_per_row : 512ull << 20) + g_temp_live_bytes;
    out->free = g_free_vram - std::min(g_free_vram, out->weights + out->workspace);
    out->reserve_floor = g_reserve_floor;
    return 0;
  }
  if (g_session_bytes) {
    const unsigned kept = g_used_experts ? g_used_experts - 1 : 8;
    *out = {};
    out->total = g_total_vram;
    out->weights = g_target_bytes + uint64_t(kept) * g_expert_bytes;
    out->workspace = 512ull << 20;
    // As a device reports it: no free memory past what it holds (an open past it wrapped around to the overflow
    // error, not the VRAM shortfall).
    out->free = g_free_vram - std::min(g_free_vram, out->weights + out->workspace);
    return 0;
  }
  if (!g_custom_memory) return g_backend->memory(m, out);
  *out = {};
  const uint64_t drafters = (g_opened_dflash ? g_mem_dflash : 0) + (g_opened_mtp ? g_mem_mtp : 0);
  out->total = g_total_vram;
  out->free = g_free_vram - drafters;
  out->weights = g_mem_weights + drafters;
  out->workspace = g_mem_workspace;
  out->reserve_floor = g_reserve_floor;
  return 0;
}

inline uint64_t hook_trim(flyx_bmodel*, uint64_t bytes) {
  uint64_t freed = 0;
  if (g_open_speed) {
    freed += g_open_speed;
    g_open_speed = 0;
  }
  if (freed < bytes && g_open_draft_speed) {
    freed += g_open_draft_speed;
    g_open_draft_speed = 0;
  }
  return freed;
}

inline int hook_seq_new_in(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out) {
  if (g_fake_clock.load(std::memory_order_acquire) && g_seq_ms > 0.0) advance_fake_clock(g_seq_ms);
  ++g_seq_new_calls;
  if (g_seq_failures > 0) {
    --g_seq_failures;
    g_err = g_seq_failure_rc == FLYX_ERR_HOST_OOM
                ? "simulated: the session's page-locked host memory refused after the residency moved"
                : "simulated: no room for the session after the residency moved";
    return g_seq_failure_rc;
  }
  if (g_oom_raise_floor > 0) {
    g_reserve_floor = g_oom_raise_floor;
    g_oom_raise_floor = 0;
    g_err = "simulated late VMM fallback OOM";
    return FLYX_ERR_OOM;
  }
  const int rc = g_backend->seq_new_in(m, layout, out);
  if (rc) g_err = g_backend->last_error();
  if (!rc) g_seq_layouts.push_back(*layout);
  return rc;
}

// set_expert_residency on mapped experts: the split moves (memory() follows), the pages' bytes and count reported.  An
// open that kept every expert mapped none, and its residency never moves (2), as on CUDA.
inline int hook_set_residency(flyx_bmodel*, int32_t experts, flyx_residency_cost* out) {
  ++g_residency_calls;
  *out = {};
  if (!g_open_mapped) return 2;
  if (g_residency_refuse) return 1;
  if (experts < 0 && g_query_errors > 0) {
    --g_query_errors;
    g_err = "set_expert_residency: the device failed (the test's)";
    return -1;
  }
  if (experts < 0) return 0;  // asked only: nothing moves
  const int now = g_used_experts ? std::min(int(g_used_experts) - 1, g_model_experts) : g_model_experts;
  const int to = std::clamp(int(experts), 0, g_model_experts);
  if (to < now && std::exchange(g_probe_remap_failure, false)) {
    g_err = "set_expert_residency: mapping the first page back failed";
    return -1;  // no page count, and the weight and base workspace bills still match
  }
  if (to < now && g_partial_shrink && g_partial_shrink_after > 0) {
    --g_partial_shrink_after;
  } else if (to < now && std::exchange(g_partial_shrink, false)) {
    --g_layer_experts.front();
    out->pages = 1;
    out->bytes = g_partial_borrowed_bytes = 2ull << 20;
    g_err = "set_expert_residency: out of host memory after the first page (the test's)";
    return FLYX_ERR_OOM;
  }
  if (g_remap_refusals > 0 && to > now) {
    --g_remap_refusals;
    g_err = "set_expert_residency: the driver refused a remap (the test's)";
    return -1;
  }
  if (g_residency_loses_context && to > now) {
    g_context_lost = true;
    return FLYX_ERR_DEVICE;
  }
  if (g_shrink_refusals > 0 && to < now) {
    --g_shrink_refusals;
    g_err = "set_expert_residency: no host room for the first page (the test's)";
    return FLYX_ERR_OOM;
  }
  if (g_partial_grows > 0 && to > now) {
    --g_partial_grows;
    const int part = now + (to - now) / 2;
    out->bytes = uint64_t(part - now) * g_expert_bytes;
    out->pages = uint32_t(out->bytes >> 21);
    g_used_experts = uint32_t(part + 1);
    g_err = "set_expert_residency: no room for the next expert page (the test's)";
    return FLYX_ERR_OOM;
  }
  out->bytes = uint64_t(std::abs(to - now)) * g_expert_bytes;
  out->pages = uint32_t(out->bytes >> 21);
  if (g_partial_borrowed_bytes) {
    ++g_layer_experts.front();
    out->bytes += std::exchange(g_partial_borrowed_bytes, 0);
    ++out->pages;
  }
  // The call's whole time, as the CUDA backend reports it: when g_fake_clock is active, advance the virtual clock by
  // the configured duration directly (zero wall-clock jitter); otherwise spin 1 ms as a fallback.
  if (g_fake_clock.load(std::memory_order_acquire)) {
    const double ms = (to != now && g_residency_ms > 0.0) ? g_residency_ms : 1.0;
    advance_fake_clock(ms);
    if (g_ws_per_row) g_open_weights = uint64_t(int64_t(g_open_weights) + int64_t(to - now) * int64_t(g_expert_bytes));
    out->ms = ms;
  } else {
    const auto started = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - started < std::chrono::milliseconds(1)) {
    }
    if (g_ws_per_row) g_open_weights = uint64_t(int64_t(g_open_weights) + int64_t(to - now) * int64_t(g_expert_bytes));
    out->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  }
  g_used_experts = uint32_t(to + 1);
  for (int& l : g_layer_experts) l = std::clamp(l + to - now, 0, g_model_experts);
  g_weights_extra = to > now ? g_sticky_bytes : to < now ? 0 : g_weights_extra;
  g_seq_failures += std::exchange(g_fail_seqs_on_move, 0);
  return 0;
}

inline int32_t hook_align(flyx_bmodel* m) { return g_align > 0 ? g_align : g_backend->prefill_align(m); }

inline int hook_seq_new(flyx_bmodel* m, int32_t capacity, flyx_seq** out) {
  if (g_scratch_refuse && g_scratch_bytes) {
    flyx_memory_info mi{};
    hook_memory(nullptr, &mi);
    if (mi.free < g_scratch_bytes + g_reserve_floor) {
      g_err = "seq_new: out of GPU memory: " + std::to_string(g_scratch_bytes >> 20) + " MiB asked";
      return FLYX_ERR_OOM;
    }
  }
  const int rc = g_backend->seq_new(m, capacity, out);
  if (rc) g_err = g_backend->last_error();
  if (!rc) g_scratch_live += g_scratch_bytes;
  return rc;
}

inline flyx_seq* g_mock_read_seq = nullptr;  // the sequence whose next read a mocked pass answers

inline void hook_seq_free(flyx_seq* s) {
  if (s == g_mock_read_seq) g_mock_read_seq = nullptr;  // a pass never read (no sampling): not a later sequence's
  g_backend->seq_free(s);
  g_scratch_live -= std::min(g_scratch_live, g_scratch_bytes);
  g_seq_alloc_live = 0;
}

inline std::vector<std::pair<int, int>> g_pass_ms;  // (rows, sleep ms) for pass-compute timing tests
inline bool g_pass_ms_mock = false;                 // skip cpu_ref work during mocked timing passes
inline uint64_t g_prefill_module_bytes = 0;         // persistent driver/module VRAM consumed on first >=256-row prefill
inline bool g_prefill_module_charged = false;

inline int hook_prefill(flyx_plan* p, flyx_seq* s, const int32_t* tokens, int32_t n, const flyx_gen_params* g) {
  if (g_fault_under_reserve && !g_faulted) {
    flyx_memory_info mi{};
    hook_memory(nullptr, &mi);
    g_faulted = mi.free < plan::device_reserve(g_total_vram, os::gpu_memory_paged());
  }
  if (g_prefill_rc || g_faulted || (g_prefill_fail_rows > 0 && n == g_prefill_fail_rows)) {
    g_err = "prefill: cudaGetLastError(): unknown error";
    return g_prefill_rc ? g_prefill_rc : -1;
  }
  if (n >= 256 && g_prefill_module_bytes && !g_prefill_module_charged) {
    g_prefill_module_charged = true;
    g_free_vram = g_free_vram > g_prefill_module_bytes ? g_free_vram - g_prefill_module_bytes : 0;
  }
  if (g_seq_alloc_on_prefill && g_seq_alloc_live == 0) g_seq_alloc_live = g_seq_alloc_on_prefill;
  g_pass_rows.push_back(n);
  if (!g) g_unsampled_passes.push_back(n);
  auto wait_or_advance_ms = [](int ms) {
    if (ms <= 0) return;
    if (g_fake_clock.load(std::memory_order_acquire)) {
      advance_fake_clock(double(ms));
      return;
    }
    // Avoid Windows' 15.6 ms sleep quantum skewing mocked linear compute curves.
    const double target = os::now_ms() + double(ms);
    while (os::now_ms() < target) {
      if (target - os::now_ms() > 20.0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  };
  if (g_probe_rows > 0 && n > g_probe_rows) {
    wait_or_advance_ms(std::max(1, n / 1024));
    return 0;
  }
  if (g_pass_ms_fn) {
    const int ms = g_pass_ms_fn(n, g_pass_call_idx++);
    if (ms >= 0) {
      wait_or_advance_ms(ms);
      if (g_pass_ms_mock) {
        g_mock_read_seq = s;
        return 0;
      }
    }
  }
  for (const auto& [rows, ms] : g_pass_ms) {
    if (rows == n) {
      wait_or_advance_ms(ms);
      if (g_pass_ms_mock) {
        g_mock_read_seq = s;
        return 0;
      }
      break;
    }
  }
  const int rc = g_backend->prefill(p, s, tokens, n, g);
  if (rc) g_err = g_backend->last_error();
  return rc;
}

inline int hook_read(flyx_seq* s, flyx_round_result* out) {
  if (g_mock_read_seq && s == g_mock_read_seq) {
    g_mock_read_seq = nullptr;
    if (out) {
      *out = {};
      out->n_tokens = 1;
      out->tokens[0] = 0;
    }
    return 0;
  }
  const int rc = g_backend->read(s, out);
  if (!rc && out && g_mock_cpu_expert_token > 0)
    for (int i = 0; i < out->n_tokens; ++i) out->tokens[i] = g_mock_cpu_expert_token;
  return rc;
}

inline const char* hook_last_error() { return g_err.c_str(); }

inline int hook_launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  if (g_lose_context_at_launch > 0 && ++g_launches == g_lose_context_at_launch) g_context_lost = true;
  return g_backend->launch(p, s, g);
}

// Sequences that take no snapshot of the state, the next this many (as a layout adding or dropping a copy takes none
// of another's; the layout the snapshot came from takes it).
inline int g_refuse_snapshots = 0;
// snapshot_save's calls, and the next this many refused (no host memory for the state, say).
inline int g_save_calls = 0, g_refuse_saves = 0;
inline int hook_snapshot_save(flyx_seq* s, int32_t slot, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes) {
  ++g_save_calls;
  if (g_refuse_saves > 0) {
    --g_refuse_saves;
    g_err = "snapshot_save: no host memory (the test's)";
    return -1;
  }
  g_last_snapshot_bytes = bytes;
  if (g_fake_clock.load(std::memory_order_acquire) && g_snapshot_ms > 0.0) advance_fake_clock(g_snapshot_ms);
  return g_backend->snapshot_save(s, slot, begin, dst, bytes);
}
// A checkpoint this many bytes larger than the backend's (state a plan's K/V price leaves out: recurrent, windows).
inline uint64_t g_snapshot_bytes_more = 0;
inline int hook_snapshot_bytes(flyx_seq* s, int32_t slot, int32_t begin, uint64_t* out) {
  const int rc = g_backend->snapshot_bytes(s, slot, begin, out);
  if (rc == 0 && out) *out += g_snapshot_bytes_more;
  return rc;
}
inline int hook_snapshot_load(flyx_seq* s, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor) {
  if (g_refuse_snapshots > 0) {
    --g_refuse_snapshots;
    g_err = "a snapshot of another model, layout or version (the test's)";
    return -1;
  }
  return g_backend->snapshot_load(s, src, bytes, anchor);
}

inline int hook_link_rate(double* bytes_per_ms) {
  ++g_link_rate_calls;
  if (g_link_rate_rc != 0) {
    g_err = "link_rate: simulated failure";
    return g_link_rate_rc;
  }
  if (bytes_per_ms) *bytes_per_ms = g_link_rate_bytes_per_ms;
  return 0;
}

inline int g_prefill_rows_like = 0;

inline int32_t hook_prefill_rows_like(flyx_bmodel*, int32_t rows, int32_t) {
  return g_prefill_rows_like > rows ? g_prefill_rows_like : rows;
}

inline void reset_hooks() {
  g_err.clear();
  g_refuse_snapshots = 0;
  g_prefill_rows_like = 0;
  g_pass_ms.clear();
  g_pass_ms_mock = false;
  g_mock_read_seq = nullptr;
  g_prefill_module_bytes = 0;
  g_prefill_module_charged = false;
  g_unsampled_passes.clear();
  g_wide_rows = 0;
  g_wide_free = 0;
  g_size_max_rows = g_prefill_rows = g_align = 0;
  g_custom_memory = false;
  g_mem_weights = 0;
  g_mem_workspace = 0;
  g_mem_dflash = g_mem_mtp = 0;
  g_seq_per_ctx_bytes = 0;
  g_seq_fixed_bytes = 64ull << 20;
  g_oom_raise_floor = 0;
  g_seq_new_calls = 0;
  g_total_vram = 0;
  g_free_vram = 0;
  g_probe_free_vram = 0;
  g_reserve_floor = 0;
  g_target_bytes = 8ull << 30;
  g_dflash_bytes = 3800ull << 20;
  g_dflash_savings = 2700ull << 20;
  g_mtp_bytes = 300ull << 20;
  g_oom_non_nvfp4_dflash = false;
  g_oom_any_dflash = false;
  g_oom_any_drafter = false;
  g_oom_any_mtp = false;
  g_oom_always = g_oom_eagle4 = false;
  g_refuse_dflash = g_refuse_mtp = false;
  g_oom_mtp_past = g_shrink_at_close = g_closes = g_exact_path_opens = 0;
  g_shrink_bytes = 0;
  g_auto_switch = -1;
  g_non_vram_error = false;
  g_generic_rc_with_vram_text = false;
  g_open_calls = 0;
  g_open_round_rows = 0;
  g_est_calls.clear();
  g_round_rows_crossover = false;
  g_expert_caps = g_layer_caps = false;
  g_mapped_experts = g_cpu_experts = g_auto_cpu_path = g_q8x_cpu_path = false;
  g_cpu_path_opens = 0;
  g_dspark_bytes = 300ull << 20;
  g_allocator_experts = -1;
  g_allocator_experts_plain = -1;
  g_refused_experts.clear();
  g_oom_residue = 0;
  g_expert_bytes = 64ull << 20;
  g_expert_page_bytes = 0;
  g_session_host_bytes = 0;
  g_session_host_per_ctx = 0;
  g_seq_qsa_round_bytes = g_seq_qsa_prompt_bytes = 0;
  g_qsa_host_row = 0;
  g_est_ple_placement = 0;
  g_open_ple = -1;
  g_session_bytes = 0;
  g_est_runtime = false;
  g_est_ctx.clear();
  g_est_session_less = 0;
  g_est_gather_row = 0;
  g_est_session = 0;
  g_host_staging_bytes = 0;
  g_gpu_only_kv = false;
  g_expert_pin_budget = 0;
  g_pin_fallback_cpu = false;
  g_pin_cap = g_pin_other = g_open_pins = g_pin_cap_at_open = 0;
  g_report_process = false;
  g_model_dense_layers = 8;
  g_window_kv_row_bytes = 0;
  g_swa_window = 0;
  g_open_desc_swa_window = 0;
  g_pinned_only_offload = false;
  g_est_oracle_per_tok = 0;
  g_est_session_more = 0;
  g_layer_bytes = 0;
  g_lower_oom_after_trim = 0;
  g_keep_prefill_buffers = false;
  g_floor_follows_weights = false;
  g_layer_major_base = 0;
  g_wide_session_host_bytes = 0;
  g_session_prefill_plans.clear();
  g_session_prefill_rows.clear();
  g_on_lower_prefill = {};
  g_temp_row_bytes = g_temp_extra_bytes = g_temp_live_bytes = g_partial_borrowed_bytes = 0;
  g_temp_plan = nullptr;
  g_partial_shrink = false;
  g_partial_shrink_after = 0;
  g_probe_remap_failure = false;
  g_widest_routes = 0;
  g_link_rate_bytes_per_ms = 0;
  g_link_rate_rc = 0;
  g_link_rate_calls = 0;
  g_speed_bytes = g_open_speed = 0;
  g_draft_speed_bytes = g_open_draft_speed = 0;
  g_granularity = 8ull << 20;
  g_extra_fn = nullptr;
  g_widen_extra_ws = 0;
  g_external_free_on_open = 0;
  g_external_alloc_on_open = 0;
  g_unestimated_fixed_bytes = 0;
  g_est_session_capped_delta = 0;
  g_max_prefill_rows = 0;
  g_seq_row_bytes = 0;
  g_target_options.clear();
  g_kv_row_bytes = 0;
  g_refusal = Refusal::none;
  g_seen_dw.clear();
  g_active_dw.clear();
  g_strata = false;
  g_refuse_snapshots = 0;
  g_refuse_saves = 0;
  g_snapshot_bytes_more = 0;
  g_lock = -1;
  g_copy_bytes = 0;
  g_advice_calls = 0;
  g_prepare_calls = 0;  // g_measured stays: the test sets it around the loads it measures in
  g_request = {};
  g_request_dir.clear();
  g_seq_layouts.clear();
  g_model_experts = 8;
  g_split_memory = false;
  g_residency_calls = 0;
  g_residency_refuse = false;
  g_open_mapped = false;
  g_layer_experts.clear();
  g_warm_open = false;
  g_ws_per_row = g_ws_fixed = g_open_weights = 0;
  g_scratch_bytes = g_scratch_live = 0;
  g_seq_alloc_on_prefill = g_seq_alloc_live = 0;
  g_prefill_fail_rows = 0;
  g_pass_ms_fn = nullptr;
  g_pass_call_idx = 0;
  g_probe_rows = 0;
  g_fault_under_reserve = g_faulted = false;
  g_scratch_refuse = false;
  g_ws_rows = 0;
  g_prefill_rc = 0;
  g_lose_context_at_launch = g_launches = 0;
  g_context_lost = false;
  g_fail_seqs_on_move = g_seq_failures = 0;
  g_seq_failure_rc = FLYX_ERR_OOM;
  g_sticky_bytes = g_weights_extra = 0;
  g_shrink_shortfall_per_expert = 0;
  g_first_shrink_plateau = 0;
  g_wide_lower_refusals = 0;
  g_partial_grows = 0;
  g_remap_refusals = 0;
  g_residency_loses_context = false;
  g_query_errors = 0;
  g_residency_ms = g_seq_ms = g_snapshot_ms = 0.0;
  g_last_snapshot_bytes = 0;
  g_shrink_refusals = 0;
  g_pass_rows.clear();
  g_split_ws_per_row = 0;
}

inline void set_vram(uint64_t total, uint64_t free, uint64_t reserve_floor = 0) {
  g_total_vram = total;
  g_free_vram = free;
  g_reserve_floor = reserve_floor;
}
}  // namespace flyx::test::fake_backend

namespace flyx::test::fake_borrow {
struct FakeBorrowState {
  const flyx_backend_api* cpu = nullptr;
  std::mutex mu;
  uint64_t total_vram = 16ull << 30;
  uint64_t free_vram = 0;
  uint64_t base_weights = 2ull << 30;
  uint64_t expert_bytes = 512ull << 20;
  uint64_t extra_growth = 0;
  uint64_t ws_fixed = 32ull << 20;
  uint64_t ws_per_row = 1ull << 20;
  uint64_t session_bytes = 64ull << 20;
  int total_experts = 4;
  int current_experts = 2;
  int max_prefill_rows = 2048;
  int seq_max_rows = 0;  // seq_limits' max_rows (0: INT32_MAX), above which prefill fails as CUDA's does
  int refuse_seq_rows = 0;
  bool refuse_seq_limits = false;
  bool fail_after_temporary_lower = false;
  bool fail_after_probe_shrink = false;
  int opened_dense_layers = -1;
  int session_switch = INT32_MAX;
  int pcie_width = 16;
  uint64_t granularity = 0;          // memory()'s device piece granularity (the seed's step)
  double temporary_lower_ms = 0;     // a temporary plan's lowering takes this long (its allocation, timed at load)
  int base_prefill_rows = 0;
  uint64_t base_ws = 0;
  uint64_t borrow_ws = 0;
  uint64_t live_session_bytes = 0;
  std::unordered_map<flyx_seq*, uint64_t> seq_bytes_map;
  int live_sessions = 0;
  int borrow_plans_live = 0;
  int requests = 0;
  bool prefill_quiesced = false;
  int oom_above_rows = 0;
  int boundary2_calls = 0;
  int refused_residency_calls = 0;
  std::unordered_map<flyx_plan*, std::pair<int, bool>> plans;  // plan -> {max_rows, is_borrow}
  std::vector<int> residency_history;
  struct PrefillCall {
    int rows = 0;
    int experts = 0;
    bool is_borrow = false;
  };
  std::vector<PrefillCall> prefill_calls;
  std::vector<int> decode_experts;
  std::atomic<int> route_queries{0};
  std::function<void(int rows, bool is_borrow, int call_idx)> on_prefill;
  std::function<int()> on_ready;
  std::function<void()> before_borrow_shrink;
  std::function<void(flyx_seq*)> on_check_replay;
  std::function<void()> before_prefill_barrier;
  std::string last_err;
  // keep_lent_pages' state, and the borrow's moves in order, each with it: s shrink, g grow, l a temporary plan lowered,
  // x one refused, f one freed, p a borrow pass; '+' kept, '-' not (borrow_moves()).
  bool keeping = false;
  std::string moves;

  uint64_t ws_for(int rows) const { return ws_fixed + uint64_t(std::max(0, rows)) * ws_per_row; }
  uint64_t seq_bytes_for(int ctx) const {
    return std::max<uint64_t>(8ull << 20, session_bytes * uint64_t(std::max(1, ctx)) / 2048);
  }

  void reset(int max_rows = 2048) {
    std::lock_guard<std::mutex> lock(mu);
    const uint64_t reserve = plan::device_reserve(total_vram, os::gpu_memory_paged());
    // Fit 2 of 4 experts + 256-row workspace (288 MiB) + 2 full-context sessions (128 MiB) + 32 MiB slack
    // (160 MiB < 256 MiB delta to 512-row workspace, so base prefill settles at 256 rows while 2 sessions fit).
    free_vram = reserve + base_weights + 2 * expert_bytes + ws_for(256) + 2 * session_bytes + (32ull << 20);
    current_experts = 2;
    extra_growth = 0;
    max_prefill_rows = max_rows;
    seq_max_rows = 0;
    refuse_seq_rows = 0;
    refuse_seq_limits = false;
    fail_after_temporary_lower = false;
    fail_after_probe_shrink = false;
    opened_dense_layers = -1;
    session_switch = INT32_MAX;
    pcie_width = 16;
    granularity = 0;
    temporary_lower_ms = 0;
    base_prefill_rows = 0;
    base_ws = 0;
    borrow_ws = 0;
    live_session_bytes = 0;
    seq_bytes_map.clear();
    live_sessions = 0;
    borrow_plans_live = 0;
    requests = 0;
    prefill_quiesced = false;
    oom_above_rows = 0;
    boundary2_calls = 0;
    refused_residency_calls = 0;
    plans.clear();
    residency_history.clear();
    prefill_calls.clear();
    decode_experts.clear();
    route_queries = 0;
    on_prefill = nullptr;
    on_ready = nullptr;
    before_borrow_shrink = nullptr;
    on_check_replay = nullptr;
    before_prefill_barrier = nullptr;
    last_err.clear();
    keeping = false;
    moves.clear();
  }
  void note_move(char what) {  // under mu
    moves += what;
    moves += keeping ? '+' : '-';
  }
};

inline FakeBorrowState g_fake_borrow;
inline flyx_backend_api g_fake_borrow_api{};

inline const char* fake_borrow_last_error() {
  if (!g_fake_borrow.last_err.empty()) return g_fake_borrow.last_err.c_str();
  return g_fake_borrow.cpu->last_error();
}

inline int fake_borrow_probe(flyx_device_info* out) {
  std::memset(out, 0, sizeof(*out));
  std::snprintf(out->name, sizeof(out->name), "mock-borrow-gpu-4e");
  out->mem_total = g_fake_borrow.total_vram;
  out->mem_free = g_fake_borrow.free_vram;
  out->max_prefill_rows = g_fake_borrow.max_prefill_rows;
  return 0;
}

inline int fake_borrow_device_stats(flyx_device_stats* out) {
  std::memset(out, 0, sizeof(*out));
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  out->mem_total = g_fake_borrow.total_vram;
  const uint64_t used = g_fake_borrow.base_weights + uint64_t(g_fake_borrow.current_experts) * g_fake_borrow.expert_bytes +
                        g_fake_borrow.base_ws + g_fake_borrow.borrow_ws + g_fake_borrow.live_session_bytes;
  out->mem_used = used;
  out->pcie_gen = 5;
  out->pcie_width = g_fake_borrow.pcie_width;
  return 0;
}

inline int fake_borrow_link_rate(double* out) {
  // Tiny test model experts are a few KiB; scale link rate proportionally so cold expert transfer dominates borrow/return.
  *out = 100.0;
  return 0;
}

inline int fake_borrow_estimate_load(const flyx_model_desc*, const flyx_open_options* opts, uint64_t, uint64_t,
                            flyx_load_estimate* out) {
  std::memset(out, 0, sizeof(*out));
  const int cap = opts ? flyx_decode_cap(opts->gpu_experts_plus_one) : -1;
  const int e = cap >= 0 ? std::min(cap, g_fake_borrow.total_experts) : 2;
  out->experts_per_layer = e;
  out->dense_layers = 0;
  out->weights_bytes = g_fake_borrow.base_weights + uint64_t(e) * g_fake_borrow.expert_bytes;
  out->offload_pinned_bytes = uint64_t(g_fake_borrow.total_experts - e) * g_fake_borrow.expert_bytes;
  out->min_runtime_bytes = 0;
  out->session_bytes = g_fake_borrow.session_bytes;
  out->prefill_fixed_bytes = g_fake_borrow.ws_fixed;
  out->prefill_row_bytes = g_fake_borrow.ws_per_row;
  out->cpu_experts = 0;
  return 0;
}

inline int fake_borrow_open(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  flyx_open_options cpu_opts = opts ? *opts : flyx_open_options{};
  cpu_opts.options = nullptr;
  const int rc = g_fake_borrow.cpu->open(desc, &cpu_opts, out);
  if (rc != 0) return rc;
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  const int cap = opts ? flyx_decode_cap(opts->gpu_experts_plus_one) : -1;
  g_fake_borrow.current_experts = cap >= 0 ? std::min(cap, g_fake_borrow.total_experts) : 2;
  g_fake_borrow.opened_dense_layers = opts ? flyx_decode_cap(opts->gpu_layers_plus_one) : -1;
  g_fake_borrow.base_prefill_rows = 0;
  g_fake_borrow.base_ws = 0;
  g_fake_borrow.borrow_ws = 0;
  g_fake_borrow.live_session_bytes = 0;
  g_fake_borrow.seq_bytes_map.clear();
  g_fake_borrow.live_sessions = 0;
  g_fake_borrow.borrow_plans_live = 0;
  g_fake_borrow.requests = 0;
  g_fake_borrow.prefill_quiesced = false;
  g_fake_borrow.plans.clear();
  return 0;
}

inline int fake_borrow_memory(flyx_bmodel*, flyx_memory_info* out) {
  std::memset(out, 0, sizeof(*out));
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  if (g_fake_borrow.fail_after_temporary_lower && g_fake_borrow.borrow_plans_live > 0) {
    g_fake_borrow.fail_after_temporary_lower = false;
    throw std::bad_alloc();  // simulate a host allocation failure in the probe after lowering the temporary plan
  }
  if (g_fake_borrow.fail_after_probe_shrink && g_fake_borrow.live_sessions > 0 &&
      g_fake_borrow.current_experts < 2) {
    g_fake_borrow.fail_after_probe_shrink = false;
    throw std::bad_alloc();  // probe shrink happened inside time_borrow_passes (scratch sequence is live)
  }
  out->total = g_fake_borrow.total_vram;
  out->weights = g_fake_borrow.base_weights + uint64_t(g_fake_borrow.current_experts) * g_fake_borrow.expert_bytes;
  if (g_fake_borrow.current_experts == 1) out->weights -= g_fake_borrow.extra_growth;
  out->workspace = g_fake_borrow.base_ws + g_fake_borrow.borrow_ws;
  out->granularity = g_fake_borrow.granularity;
  const uint64_t used = out->weights + out->workspace + g_fake_borrow.live_session_bytes;
  out->free = g_fake_borrow.free_vram > used ? g_fake_borrow.free_vram - used : 0;
  return 0;
}

inline int fake_borrow_seq_size(flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
  std::memset(out, 0, sizeof(*out));
  const int ctx = l && l->max_ctx > 0 ? l->max_ctx : 2048;
  out->device = g_fake_borrow.seq_bytes_for(ctx);
  out->device_positions = ctx;
  out->host = 0;
  out->strata_from = l && l->method == FLYX_KV_AUTO ? g_fake_borrow.session_switch : INT32_MAX;
  return 0;
}

inline int fake_borrow_seq_new(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out) {
  if (max_ctx == g_fake_borrow.refuse_seq_rows) return FLYX_ERR_OOM;
  const int rc = g_fake_borrow.cpu->seq_new(m, max_ctx, out);
  if (rc == 0) {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    const uint64_t b = g_fake_borrow.seq_bytes_for(max_ctx);
    g_fake_borrow.seq_bytes_map[*out] = b;
    g_fake_borrow.live_session_bytes += b;
    ++g_fake_borrow.live_sessions;
  }
  return rc;
}

inline int fake_borrow_seq_new_in(flyx_bmodel* m, const flyx_seq_layout* l, flyx_seq** out) {
  const int ctx = l && l->max_ctx > 0 ? l->max_ctx : 2048;
  const int rc = g_fake_borrow.cpu->seq_new(m, ctx, out);
  if (rc == 0) {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    const uint64_t b = g_fake_borrow.seq_bytes_for(ctx);
    g_fake_borrow.seq_bytes_map[*out] = b;
    g_fake_borrow.live_session_bytes += b;
    ++g_fake_borrow.live_sessions;
  }
  return rc;
}

inline void fake_borrow_seq_free(flyx_seq* s) {
  if (s) {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    if (const auto it = g_fake_borrow.seq_bytes_map.find(s); it != g_fake_borrow.seq_bytes_map.end()) {
      g_fake_borrow.live_session_bytes -= std::min(g_fake_borrow.live_session_bytes, it->second);
      g_fake_borrow.seq_bytes_map.erase(it);
    }
    if (g_fake_borrow.live_sessions > 0) --g_fake_borrow.live_sessions;
  }
  g_fake_borrow.cpu->seq_free(s);
}

inline int fake_borrow_lower(flyx_bmodel* m, const flyx_program* prog, flyx_plan** out) {
  {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    if (prog->phase == FLYX_PHASE_PREFILL) {
      if (prog->max_rows > g_fake_borrow.max_prefill_rows) {
        g_fake_borrow.last_err = "mock: prefill rows exceed max_prefill_rows";
        return -1;
      }
      if (g_fake_borrow.oom_above_rows > 0 && prog->max_rows > g_fake_borrow.oom_above_rows) {
        g_fake_borrow.last_err = "mock: injected OOM for wide borrow plan";
        if (prog->temporary) g_fake_borrow.note_move('x');
        return FLYX_ERR_OOM;
      }
      const bool is_borrow = prog->temporary != 0;
      const uint64_t ws = g_fake_borrow.ws_for(prog->max_rows);
      const uint64_t weights =
          g_fake_borrow.base_weights + uint64_t(g_fake_borrow.current_experts) * g_fake_borrow.expert_bytes;
      const uint64_t sess = g_fake_borrow.live_session_bytes;
      const uint64_t reserve = plan::device_reserve(g_fake_borrow.total_vram, os::gpu_memory_paged());
      const uint64_t next_ws = is_borrow ? g_fake_borrow.base_ws + g_fake_borrow.borrow_ws + ws : ws;
      if (weights + next_ws + sess + reserve > g_fake_borrow.free_vram) {
        g_fake_borrow.last_err = "mock: OOM lowering prefill plan";
        return FLYX_ERR_OOM;
      }
    }
  }
  if (prog->phase == FLYX_PHASE_PREFILL && prog->temporary && g_fake_borrow.temporary_lower_ms > 0)
    os::sleep_us(int64_t(g_fake_borrow.temporary_lower_ms * 1000));
  const int rc = g_fake_borrow.cpu->lower(m, prog, out);
  if (rc != 0) return rc;
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  if (prog->phase == FLYX_PHASE_PREFILL) {
    const bool is_borrow = prog->temporary != 0;
    if (is_borrow) {
      g_fake_borrow.borrow_ws += g_fake_borrow.ws_for(prog->max_rows);
      ++g_fake_borrow.borrow_plans_live;
      g_fake_borrow.note_move('l');
    } else if (prog->max_rows > g_fake_borrow.base_prefill_rows) {
      g_fake_borrow.base_prefill_rows = prog->max_rows;
      g_fake_borrow.base_ws = g_fake_borrow.ws_for(prog->max_rows);
    }
    g_fake_borrow.plans[*out] = {prog->max_rows, is_borrow};
  }
  return 0;
}

inline void fake_borrow_plan_free(flyx_plan* p) {
  {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    if (const auto it = g_fake_borrow.plans.find(p); it != g_fake_borrow.plans.end()) {
      if (it->second.second) {
        const uint64_t ws = g_fake_borrow.ws_for(it->second.first);
        g_fake_borrow.borrow_ws -= std::min(g_fake_borrow.borrow_ws, ws);
        if (g_fake_borrow.borrow_plans_live > 0) --g_fake_borrow.borrow_plans_live;
        g_fake_borrow.note_move('f');
      }
      g_fake_borrow.plans.erase(it);
    }
  }
  g_fake_borrow.cpu->plan_free(p);
}

inline int fake_borrow_request_boundary(flyx_seq*, int32_t begin) {
  if (begin == 2 && g_fake_borrow.before_prefill_barrier) g_fake_borrow.before_prefill_barrier();
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  if (begin == 1) {
    ++g_fake_borrow.requests;
    g_fake_borrow.prefill_quiesced = false;
  } else if (begin == 2) {
    if (g_fake_borrow.requests != 1) return 1;  // not set: another request is open (the CUDA backend's contract)
    g_fake_borrow.prefill_quiesced = true;
    ++g_fake_borrow.boundary2_calls;
  } else {
    if (g_fake_borrow.requests > 0) --g_fake_borrow.requests;
    g_fake_borrow.prefill_quiesced = false;
  }
  return 0;
}

inline int fake_borrow_set_expert_residency(flyx_bmodel*, int32_t experts, flyx_residency_cost* out) {
  // Track D deleted the KeepLentPages scope guard, so nothing sets keeping
  // anymore: fire the shrink hook on every shrink (the test needs a hook
  // inside the borrow while the engine holds the borrow lock).
  if (g_fake_borrow.before_borrow_shrink && experts >= 0 && experts < g_fake_borrow.current_experts)
    g_fake_borrow.before_borrow_shrink();
  if (out) std::memset(out, 0, sizeof(*out));
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  // Enforce the exact CUDA ABI contract: residency moves only at quiescence or request_boundary(2) sole barrier.
  if (g_fake_borrow.requests > 0 && !(g_fake_borrow.requests == 1 && g_fake_borrow.prefill_quiesced)) {
    ++g_fake_borrow.refused_residency_calls;
    return 1;
  }
  if (experts == -1) return 0;
  if (experts < 0 || experts > g_fake_borrow.total_experts) return -1;
  const int diff = std::abs(experts - g_fake_borrow.current_experts);
  const uint64_t bytes = uint64_t(diff) * g_fake_borrow.expert_bytes;
  const bool shrink = experts < g_fake_borrow.current_experts;
  if (diff > 0) g_fake_borrow.note_move(shrink ? 's' : 'g');
  g_fake_borrow.current_experts = experts;
  g_fake_borrow.residency_history.push_back(experts);
  if (out) {
    out->pages = uint32_t(bytes / (2ull << 20));
    out->bytes = bytes;
    // Asymmetric: shrink (borrow) faster than grow (return).
    out->ms = diff > 0 ? (shrink ? 2.0 * diff : 8.0 * diff) : 0.0;
  }
  return 0;
}

inline int fake_borrow_ready(flyx_seq* seq) {
  return g_fake_borrow.on_ready ? g_fake_borrow.on_ready() : g_fake_borrow.cpu->ready(seq);
}

inline int32_t fake_borrow_expert_cold_routes(flyx_bmodel*, int32_t, double*, int32_t) {
  ++g_fake_borrow.route_queries;
  return 0;  // keep the uniform route estimate
}

inline int fake_borrow_replay_head(flyx_plan* plan, flyx_seq* seq, const flyx_gen_params* gen) {
  if (!gen && g_fake_borrow.on_check_replay) g_fake_borrow.on_check_replay(seq);
  return g_fake_borrow.cpu->replay_head(plan, seq, gen);
}

inline int fake_borrow_seq_limits(flyx_seq*, flyx_seq_limits* out) {
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  if (g_fake_borrow.refuse_seq_limits) return -1;
  out->max_rows = g_fake_borrow.seq_max_rows > 0 ? g_fake_borrow.seq_max_rows : INT32_MAX;
  out->max_snap_lag = INT32_MAX;
  return 0;
}

inline int fake_borrow_prefill(flyx_plan* plan, flyx_seq* seq, const int32_t* tokens, int32_t n, const flyx_gen_params* gen) {
  bool is_borrow = false;
  int call_idx = 0;
  std::function<void(int, bool, int)> cb;
  {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    if (g_fake_borrow.seq_max_rows > 0 && n > g_fake_borrow.seq_max_rows) {
      g_fake_borrow.last_err = "prefill chunk size out of range";
      return -1;
    }
    g_fake_borrow.prefill_quiesced = false;
    if (const auto it = g_fake_borrow.plans.find(plan); it != g_fake_borrow.plans.end()) is_borrow = it->second.second;
    call_idx = int(g_fake_borrow.prefill_calls.size());
    g_fake_borrow.prefill_calls.push_back({n, g_fake_borrow.current_experts, is_borrow});
    if (is_borrow) g_fake_borrow.note_move('p');
    cb = g_fake_borrow.on_prefill;
  }
  if (cb) cb(n, is_borrow, call_idx);
  return g_fake_borrow.cpu->prefill(plan, seq, tokens, n, gen);
}

inline int fake_borrow_launch(flyx_plan* plan, flyx_seq* seq, const flyx_gen_params* gen) {
  {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    g_fake_borrow.prefill_quiesced = false;
    g_fake_borrow.decode_experts.push_back(g_fake_borrow.current_experts);
  }
  return g_fake_borrow.cpu->launch(plan, seq, gen);
}

inline int fake_borrow_launch_batch(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens,
                           int32_t n) {
  {
    std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
    g_fake_borrow.prefill_quiesced = false;
    g_fake_borrow.decode_experts.push_back(g_fake_borrow.current_experts);
  }
  if (g_fake_borrow.cpu->launch_batch) return g_fake_borrow.cpu->launch_batch(plans, seqs, gens, n);
  for (int32_t i = 0; i < n; ++i)
    if (const int rc = g_fake_borrow.cpu->launch(plans[i], seqs[i], gens[i]); rc != 0) return rc;
  return 0;
}

inline int fake_borrow_keep_lent_pages(flyx_bmodel*, int32_t on) {
  std::lock_guard<std::mutex> lock(g_fake_borrow.mu);
  g_fake_borrow.keeping = on != 0;
  return 0;
}

const flyx_backend_api* fake_borrow_entry() { return &g_fake_borrow_api; }

}  // namespace flyx::test::fake_borrow
