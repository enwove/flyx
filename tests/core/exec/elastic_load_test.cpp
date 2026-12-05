// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Elastic VRAM loading (Engine::load, ABI 48): verifies the ordered degradation ladder on FLYX_ERR_OOM and
// backend-reported pre-flight estimates (estimate_load / draft_weights), meaningful NVFP4 savings threshold,
// strict non-degradation when elastic_load=false (bench mode), immediate failure on non-OOM errors (even if the
// error message mentions VRAM; a packed file's later recommended drafter passed over once another loaded), Gate 4
// bit-identical greedy outputs across every degraded tier, and a packed file's recommended drafters tried in order for
// the longest context, then the most target layers on the GPU.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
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
#include "core/os/path.h"
#include "core/plan/residency_fitter.h"
#include "core/session/prefix_cache.h"
#include "core/session/session.h"
#include "core/speculation/calibrate.h"
#include "tests/common/check.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#undef near
#undef far
#else
#include <errno.h>
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif

using namespace flyx;

extern "C" void flyx_test_delegate(const flyx_backend_api*);
void set_profile_dir(const std::string& dir);

namespace {

const flyx_backend_api* g_backend = nullptr;
std::string g_err;
uint64_t g_total_vram = 0;
uint64_t g_free_vram = 0;
uint64_t g_probe_free_vram = 0;  // nonzero: the device's probe reports this (another program's memory, freed by the open)
uint64_t g_reserve_floor = 0;
uint64_t g_target_bytes = 8ull << 30;
uint64_t g_dflash_bytes = 3800ull << 20;
uint64_t g_dflash_savings = 2700ull << 20;  // savings from compacting DFlash2 -> NVFP4
uint64_t g_mtp_bytes = 300ull << 20;
bool g_oom_non_nvfp4_dflash = false;
bool g_oom_any_dflash = false;
bool g_oom_any_drafter = false;
bool g_oom_any_mtp = false;  // a model with an MTP layer refused for memory
bool g_oom_always = false;
bool g_oom_eagle4 = false;
bool g_refuse_dflash = false;  // a model with DFlash2 refused (not for memory: a drafter the backend does not run)
bool g_refuse_mtp = false;     // ... with MTP
int g_oom_mtp_past = 0;        // past this many opens, a model with MTP refused for memory (0: never)
int g_shrink_at_close = 0;     // at this close, free VRAM g_shrink_bytes less (another process took it; 0: never)
uint64_t g_shrink_bytes = 0;
int g_closes = 0;
int g_exact_path_opens = 0;  // opens whose options name expert_path=exact
int g_auto_switch = -1;
bool g_non_vram_error = false;
bool g_generic_rc_with_vram_text = false;
int g_open_calls = 0;
int g_open_now = 0, g_open_most = 0;  // models open at once (hook_open, hook_close), and the most
bool g_expert_caps = false, g_layer_caps = false;
bool g_mapped_experts = false;
bool g_cpu_experts = false;  // a split of fewer than every expert takes the CPU's arithmetic (cpu_experts)
// expert_path=auto takes the CPU path (cpu_experts as above), as x8's rates make it, unless the options name the
// mapped path or the hybrid; g_cpu_path_opens counts the opens it took the CPU path at.
bool g_auto_cpu_path = false;
bool g_q8x_cpu_path = false;
int g_cpu_path_opens = 0;
uint64_t g_dspark_bytes = 300ull << 20;
uint64_t g_eagle4_bytes = 0;
uint64_t g_session_bytes = 0;
uint32_t g_used_experts = 0, g_used_layers = 0;
int g_open_round_rows = 0;
struct EstCall {
  bool has_df = false;
  bool has_mtp = false;
  bool has_dspark = false;
  uint32_t exp_cap = 0;
  int round_rows = 0;
};
std::vector<EstCall> g_est_calls;
bool g_round_rows_crossover = false;
int g_allocator_experts = -1;
int g_allocator_experts_plain = -1;  // without a drafter, when set: the device takes more experts (-2: every one)
std::vector<int> g_refused_experts;  // splits (resident experts per layer) whose weights the device refuses
// Device memory a refused open leaves held (what the process keeps of a failed attempt), taken off the free memory.
uint64_t g_oom_residue = 0;
uint64_t g_expert_bytes = 64ull << 20;  // an expert's bytes, every layer's, on the GPU or in host memory
uint64_t g_expert_page_bytes = 0;       // when > 0, round offloaded resident expert bytes down to this page size
uint64_t g_session_host_bytes = 0;  // host memory every session keeps (its checkpoints), whatever its layout
uint64_t g_session_host_per_ctx = 0;  // and a context position's, whatever its layout (a hosted store, say)
// A QSA model's session (flyx_seq_size::qsa_round_bytes, qsa_prompt_bytes): a round's reads into the QSA layers'
// device caches and a prompt row's (0: the backend's).
uint64_t g_seq_qsa_round_bytes = 0, g_seq_qsa_prompt_bytes = 0;
int g_est_ple_placement = 0;  // when set, the estimate's PLE placement (FLYX_PLE_*)
int g_open_ple = -1;          // the PLE placement the last open was given
uint64_t g_qsa_host_row = 0;
int g_mock_cpu_expert_token = 0;  // positive only while checking the tokens of a particular CPU split
std::vector<int32_t> g_seen_dw;
std::string g_active_dw;
std::string g_opaque_options;
int g_vision_device = 0, g_vision_quant = 0;
uint64_t g_file_bytes = 0, g_kv_row_bytes = 0;
std::vector<std::pair<int, int>> g_target_options;
enum class Refusal { none, lower, size };
Refusal g_refusal = Refusal::none;
// Refusal::size past this many rows of a prefill pass lowered since the open (0: the first open's sessions).
int g_size_max_rows = 0, g_prefill_rows = 0;
int g_align = 0;  // the backend's prefill alignment, if given
bool g_custom_memory = false;
uint64_t g_mem_weights = 0;
uint64_t g_mem_workspace = 0;
uint64_t g_mem_dflash = 0, g_mem_mtp = 0;  // what a model opened with DFlash2 / MTP holds of the GPU besides
bool g_opened_dflash = false, g_opened_mtp = false;
uint64_t g_seq_per_ctx_bytes = 0;
uint64_t g_seq_fixed_bytes = 64ull << 20;  // beside g_seq_per_ctx_bytes: a session's fixed state on the device
uint64_t g_oom_raise_floor = 0;
int g_seq_new_calls = 0;
// A strata-capable backend under the cpu_ref one (ABI 60, FLYX_KV_AUTO): its switch a backend option's
// (strata_from=N among the options the engine passes), else the layout's (a position; -1: 0; FLYX_STRATA_ADVISE: the
// GPU part, at least kFloor positions, no later than the open's), else the open's (g_lock); a session with a switch
// before its context keeps copies of g_copy_bytes a position on the device.  Off: cpu_ref's own (every position
// exact, no switch).
bool g_strata = false;
int g_lock = -1;
uint64_t g_copy_bytes = 0;
int g_advice_calls = 0;
// Measuring (prepare_strata_advice, when the test puts hook_prepare in the table): its calls, what the engine passed
// (the cache directory's name copied), and the switch it then advises (-1: the hook's rule above).
int g_prepare_calls = 0, g_measured = -1;
flyx_strata_request g_request{};
std::string g_request_dir;
std::vector<flyx_seq_layout> g_seq_layouts;  // the layouts sessions were made of (seq_new_in)
// Per-request plans: the model's experts a layer (the estimate's whole fit), memory() weights by the open's split
// and the residency set since, set_expert_residency's calls and whether it refuses.
int g_model_experts = 8;
std::vector<int>* g_cost_fit_splits = nullptr;
bool g_split_memory = false;
int g_residency_calls = 0;
bool g_residency_refuse = false;
bool g_open_mapped = false;  // the open kept fewer experts than the model has: some mapped, the residency moves
// The resident experts of each of four layers, as the CUDA backend places pages per plane: the open's split in each, a
// warm start's placement (g_warm_open: one expert moved from the first layer to the second, as promote(Load) moves pages
// across layers by the profile), and a residency change moving every layer by the count's change (set_resident's).
std::vector<int> g_layer_experts;
bool g_warm_open = false;
// The device as memory, for the load's retry ladder: the weights the open's split holds (g_open_weights, the estimate's
// bytes), a prefill pass's buffers g_ws_per_row bytes a row (the rows of the pass lowered last), the sessions beside
// them.  A prefill pass whose buffers do not fit beside the weights in the free memory less the backend's floor is
// refused, as the CUDA backend's allocator refuses it (the engine's own reserve is larger).  0: off.
uint64_t g_ws_per_row = 0, g_ws_fixed = 0, g_open_weights = 0;
int g_ws_rows = 0;
bool g_keep_prefill_buffers = false;
int g_layer_major_base = 0;
uint64_t g_wide_session_host_bytes = 0;
std::map<flyx_plan*, std::multiset<int>::iterator> g_session_prefill_plans;
std::multiset<int> g_session_prefill_rows;
std::function<void()> g_on_lower_prefill;
uint64_t g_temp_row_bytes = 0, g_temp_extra_bytes = 0, g_temp_live_bytes = 0;
flyx_plan* g_temp_plan = nullptr;
uint64_t g_partial_lent_bytes = 0;
bool g_partial_shrink = false;
int g_partial_shrink_after = 0;  // shrinks that move whole before g_partial_shrink stops one part way
bool g_probe_remap_failure = false;
int g_wide_lower_refusals = 0;  // the next 1,024-row prefill lowerings the device refuses (out of memory)
int g_widest_routes = 0;
// A device that cannot run the load's prompt: every prefill fails with this status (0: off), as a CUDA fault does.
int g_prefill_rc = 0;
// A device whose context fails at this round launch (1: the load's first; 0: never) and says so only to memory(), as
// the backend's latch answers FLYX_ERR_DEVICE from then on: the launch, its read and the passes after it succeed.
int g_lose_context_at_launch = 0, g_launches = 0;
bool g_context_lost = false;
// On the device as memory: the bytes the calibration's scratch sequence (seq_new) holds while it lives, and a device
// whose kernels fault once less than the engine's reserve is free when they run (the driver's own allocations find no
// room), every prefill failing after, as a CUDA context does.
uint64_t g_scratch_bytes = 0, g_scratch_live = 0;
uint64_t g_seq_alloc_on_prefill = 0, g_seq_alloc_live = 0;
int g_prefill_fail_rows = 0;
std::function<int(int, int)> g_pass_ms_fn;
int g_pass_call_idx = 0;
// Passes of more rows than this (0: none) are the load's prefill loan probe's (Engine::time_loan_passes) in tests
// whose prompts are all narrower: counted, their compute skipped, timed at a constant cost a row.
int g_probe_rows = 0;
bool g_fault_under_reserve = false, g_faulted = false;
// And a device whose allocator refuses the scratch sequence where the free memory less its floor does not hold it.
bool g_scratch_refuse = false;
// A move's failures: seq_new_in refusals after the next residency change, and the bytes a residency change back up
// leaves on the device besides (a backend whose way back is not exact; a change down takes them off).
int g_fail_seqs_on_move = 0, g_seq_failures = 0;
uint64_t g_sticky_bytes = 0, g_weights_extra = 0;
uint64_t g_shrink_shortfall_per_expert = 0;
uint64_t g_first_shrink_plateau = 0;
// Residency changes up that move half the way, then find the device short (FLYX_ERR_OOM, the pages moved standing),
// the next this many.
int g_partial_grows = 0;
// Residency changes up the driver refuses at their first remap for a moment (WDDM), nothing moved: the next this many.
int g_remap_refusals = 0;
// Residency changes up that find the device's context failed (FLYX_ERR_DEVICE, memory() answering it from then on, as
// the CUDA backend's latch does), nothing moved: the request plans' residency probe's way back.
bool g_residency_loses_context = false;
// Queries (set_expert_residency's -1) that fail with an error: the next this many.
int g_query_errors = 0;
// Residency changes down whose first host page finds no room (FLYX_ERR_OOM, nothing moved): the next this many.
int g_shrink_refusals = 0;
// The timing hooks can advance a virtual clock instead of measuring through wall-clock delays.
std::atomic<bool> g_fake_clock{false};
std::atomic<double> g_fake_clock_ms{1000.0};
double g_residency_ms = 0.0, g_seq_ms = 0.0, g_snapshot_ms = 0.0;
uint64_t g_last_snapshot_bytes = 0;

double fake_now_ms() { return g_fake_clock_ms.load(std::memory_order_acquire); }

void advance_fake_clock(double delta_ms) {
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
std::vector<int> g_pass_rows;  // the rows of every prefill pass since the last clear
// The estimate sizes the runtime (ABI 63) as the device here takes it: a session g_session_bytes, a prefill pass
// g_ws_per_row bytes a row.  False: it leaves them to min_runtime_bytes.
bool g_est_runtime = false;
// The estimate's runtime floor follows its weights, as the CUDA backend's does (interfaces::device_runtime_floor: 5% of
// them between 7.5 and 20 GiB).  False: a fixed 512 MiB.
bool g_floor_follows_weights = false;
std::vector<int> g_est_ctx;  // with g_est_runtime: the contexts the estimates were asked at
bool g_est_quiet = false;    // the hooks' own estimate (hook_open's): not recorded
uint64_t g_est_session_less = 0;  // with g_est_runtime: the estimate's session this much short of the device's
uint64_t g_est_gather_row = 0;    // with g_est_runtime: the estimate's expert gather buffers a round row (ABI 64)
// With g_est_runtime and sessions sized by their positions (g_seq_per_ctx_bytes, g_session_bytes 0): the estimate's
// session, the least one (its K/V in host memory).
uint64_t g_est_session = 0;
// With g_seq_per_ctx_bytes: what a session with any position in host memory keeps on the GPU besides (its stagings),
// so that a tiered session can take more of the GPU than a short context wholly on it.
uint64_t g_host_staging_bytes = 0;
// GPU-only K/V (e.g., QSA): session_bytes grows with max_ctx on GPU and ignores host tiering (0 copies, 0 host K/V).
bool g_gpu_only_kv = false;
// Bounded sliding-window K/V (e.g., Inkling-2-Mini's 40 SWA layers): GPU-resident up to g_swa_window tokens.
// When g_swa_window < 0, derive the window from desc->states[i].window (the real production model descriptor path).
uint64_t g_window_kv_row_bytes = 0;
int g_swa_window = 0;
int g_open_desc_swa_window = 0;
// When true with g_mapped_experts or g_layer_caps, offloaded weights are pinned-only (mapped or cudaHostAlloc).
bool g_pinned_only_offload = false;
// The most expert bytes (with g_layer_caps and g_layer_bytes, with the offloaded dense layers' bytes) the backend maps
// into host memory (0: no bound).  A split that would map more keeps every expert on the device, as CUDA does where
// the cold experts' host pages, with any offloaded dense layer's, exceed what the driver may pin and no CPU path takes
// them (offload_plan.cpp), and its estimate is the one with every expert resident.
uint64_t g_expert_pin_budget = 0;
bool g_pin_fallback_cpu = false;
int g_model_dense_layers = 8;
// The process's page-locked memory (flyx_backend_api::host_pinned, Windows' WDDM budget), where g_pin_cap is nonzero:
// the most it may hold (g_pin_cap), what it holds beside the open model (g_pin_other), and the open model's own pins (a
// mapped split's cold experts' host pages, as its estimate prices them: offload_pinned_bytes).  A session pins its host
// bytes (flyx_seq_size::pinned), and one past the room left (cap less usage) is short (pinned_short), as CUDA's.
// g_pin_cap_at_open: the cap an open leaves behind it (another program's pins taken or let go of during it).
uint64_t g_pin_cap = 0, g_pin_other = 0, g_open_pins = 0, g_pin_cap_at_open = 0;
// flyx_memory_info::process as a system that tells a process's share: all the device memory the process holds.
bool g_report_process = false;

int hook_host_pinned(uint64_t* usage, uint64_t* cap) {
  *usage = g_pin_cap ? g_pin_other + g_open_pins : 0;
  *cap = g_pin_cap;
  return 0;
}

int desc_max_swa_window(const flyx_model_desc* desc) {
  int w = 0;
  if (!desc) return 0;
  for (int i = 0; i < desc->n_states; ++i)
    if (desc->states[i].kind == FLYX_STATE_KV && desc->states[i].window > w) w = desc->states[i].window;
  return w;
}

bool patch_gguf_u32(const std::string& src, const std::string& dst, const std::string& key, uint32_t value) {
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
uint64_t g_est_oracle_per_tok = 0;
uint64_t g_est_session_more = 0;
// Separate per-layer weight size when both g_expert_caps and g_layer_caps are active (hybrid MoE+dense).
uint64_t g_layer_bytes = 0;
// Pinned bounce-ring capacity reported in offload_pinned_bytes when pageable dense layers are offloaded.
uint64_t g_layer_bounce_bytes = 0;
// Number of prefill hook_lower calls to fail with OOM immediately after hook_trim releases speed memory.
int g_lower_oom_after_trim = 0;
double g_link_rate_bytes_per_ms = 0;
int g_link_rate_rc = 0;
int g_link_rate_calls = 0;
// Optional head copies kept for speed only (flyx_memory_info::speed: head_w12, head_cert), excluded from
// estimate_load::weights_bytes, allocated on open when room allows, and released by trim().
uint64_t g_speed_bytes = 0, g_open_speed = 0;
// Optional draft-head copies (trim() steps 3-4: h.draft, h.coarse, markov_coarse), reported in mi.trimmable but NOT
// in mi.speed (so speed_in_the_way() never trims them).
uint64_t g_draft_speed_bytes = 0, g_open_draft_speed = 0;
// Backend-reported allocation piece granularity (flyx_memory_info::granularity; default 8 MiB matching CUDA VMM piece).
uint64_t g_granularity = 8ull << 20;
// Optional split/drafter-dependent session extra past the estimate (tests oscillation & drafter key separation).
std::function<uint64_t(int kept, bool has_df, bool has_mtp)> g_extra_fn;
// Extra workspace deducted when prefill widens past 256 rows (tests pre-widen_prefill room_final measurement).
uint64_t g_widen_extra_ws = 0;
// External VRAM freed or allocated during hook_open (tests immunity to external VRAM changes).
uint64_t g_external_free_on_open = 0;
uint64_t g_external_alloc_on_open = 0;
// Extra non-trimmable fixed model bytes held by open() past estimate_load::weights_bytes.
uint64_t g_unestimated_fixed_bytes = 0;
// Extra session_bytes reported by hook_estimate_load when gpu_layers_plus_one != 0 (tests canonical caps key).
uint64_t g_est_session_capped_delta = 0;
// Optional backend prefill row cap reported by hook_probe and enforced in hook_lower (0 = pass through backend).
int32_t g_max_prefill_rows = 0;
// Optional pre-open round-graph room reported by hook_estimate_load (ABI 86) and open options observed in hook_open.
uint64_t g_est_graph_room = 0;
uint64_t g_est_lookup_graph_bytes = 0;
uint64_t g_seen_device_reserve = 0;
int32_t g_seen_prefill_rows = 0;
int32_t g_seen_lookup_plans = 0;
uint8_t g_seen_lookup_wide_plans = 0;
int32_t g_seen_round_fixed_width = 0;
uint8_t g_seen_round_adaptive_off = 0;
uint8_t g_seen_device_reserve_set = 0;
int32_t g_seen_n_round_drafters = 0;
int32_t g_est_same_model_nolookup_drafters = -1;
int32_t g_est_same_model_nolookup_round_rows = -1;
int g_est_same_model_nolookup_calls = 0;
bool g_est_same_model_nolookup_same_desc = false;
int g_est_plain_reclaim_calls = 0;
int32_t g_est_plain_reclaim_round_rows = -1;
int32_t g_est_plain_reclaim_drafters = -1;
bool g_est_plain_reclaim_all_match = true;
bool g_est_row_crossover_cpu_hybrid = false;
int g_est_plain_cold_path_override = -1;
bool g_est_plain_cold_pad_unresolved = false;
bool g_est_all_cold_pad_unresolved = false;
const flyx_block* g_active_open_blocks = nullptr;
int32_t g_active_open_n_blocks = 0;
int32_t g_active_open_round_rows = 0;
int32_t g_max_drafted_open_round_rows = 0;
bool g_active_open_has_drafter = false;
bool g_active_open_lookup_on = false;
std::vector<std::pair<int, int>> g_est_drafter_tree_counts;  // (first round_drafter block_kind, n_tree_widths)
flyx_round_drafter_plan g_seen_round_drafters[4]{};
// Offload drafter evaluation test hooks (ABI 86 mapped read metrics, deterministic per-round delay, adaptive tracking).
double g_mapped_read_bytes_per_ms = 0.0;
double g_mapped_cold_host_share = -1.0;
double g_mapped_resident_visit_ms = 0.0;
double g_mapped_cold_bytes_per_token = -1.0;
double g_mapped_resident_ms_per_token = 0.0;
int32_t g_mapped_resident_ms_valid = 0;
struct HookPlanMeta {
  int width = 0;
  int drafter_kind = 0;  // 0 = plain/given, FLYX_BLOCK_DFLASH2, FLYX_BLOCK_MTP, ...
  bool is_adaptive = false;
  bool is_given = false;
};
std::vector<int> g_open_block_kinds;
std::unordered_map<flyx_plan*, HookPlanMeta> g_plan_meta;
bool g_allow_adaptive_mock = false;
int g_adaptive_lowered = 0;
int g_adaptive_freed = 0;
std::vector<int> g_last_adaptive_checkpoints;
bool g_size_add_gather = false;
int g_given_non_null_drafts = 0;
int g_given_launches = 0;  // prompt lookup rounds launched (timed at load, then drafted)
std::function<int(int drafter_kind, int width, bool is_adaptive)> g_round_delay_us_fn;
// Per-request plans with prefill buffers that grow with the rows (g_split_memory's workspace): bytes a row, 0: off.
uint64_t g_split_ws_per_row = 0;
// Optional per-row session device growth past 256 prefill rows (SWA rings/stagings; ABI 63 session_row_bytes).
uint64_t g_seq_row_bytes = 0;


bool has_block(const flyx_model_desc* desc, int kind) {
  for (int i = 0; i < desc->n_blocks; ++i)
    if (desc->blocks[i].kind == kind) return true;
  return false;
}

int hook_probe(flyx_device_info* out) {
  const int rc = g_backend->probe(out);
  if (rc != 0) return rc;
  out->mem_total = g_total_vram;
  out->mem_free = g_probe_free_vram ? g_probe_free_vram : g_free_vram;
  out->reserve_floor = g_reserve_floor;
  if (g_max_prefill_rows > 0) out->max_prefill_rows = g_max_prefill_rows;
  return 0;
}

int hook_device_stats(flyx_device_stats* out) {
  *out = {};
  if (g_total_vram == 0) return -1;
  out->mem_total = g_total_vram;
  out->mem_used = g_total_vram > g_free_vram ? g_total_vram - g_free_vram : 0;
  return 0;
}

int hook_estimate_load(const flyx_model_desc* desc, const flyx_open_options* opts, uint64_t /*free_vram*/,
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
  if (has_block(desc, FLYX_BLOCK_EAGLE4)) draft_b += g_eagle4_bytes;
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
      if (g_layer_caps && !g_expert_caps && g_layer_bounce_bytes > 0 && off_bytes > 0)
        out->offload_pinned_bytes = g_layer_bounce_bytes;
    }
    if (g_layer_caps && !g_expert_caps) out->offload_stream_bytes = off_bytes;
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
    if (g_expert_caps && kept < g_model_experts) {
      const bool plain_desc = !has_df && !has_mtp && !has_ds && !has_block(desc, FLYX_BLOCK_EAGLE4);
      if (plain_desc && g_est_plain_cold_path_override >= 0)
        out->cold_path = g_est_plain_cold_path_override;
      else if (g_est_row_crossover_cpu_hybrid)
        out->cold_path = (opts && opts->round_rows >= 4) ? plan::kCpuPath : plan::kHybrid;
      else
        out->cold_path = out->cpu_experts || !g_mapped_experts ? plan::kCpuPath : plan::kMapped;
      if (g_est_all_cold_pad_unresolved || (plain_desc && g_est_plain_cold_pad_unresolved)) out->cold_pad = 0;
    }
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
  if (!g_est_quiet && g_active_open_blocks != nullptr && desc && desc->blocks && opts) {
    bool has_d = false;
    for (int i = 0; i < desc->n_blocks; ++i) {
      const int k = desc->blocks[i].kind;
      if (k == FLYX_BLOCK_MTP || k == FLYX_BLOCK_DFLASH2 || k == FLYX_BLOCK_DSPINE || k == FLYX_BLOCK_DSPARK ||
          k == FLYX_BLOCK_EAGLE4 || k == FLYX_BLOCK_DV) {
        has_d = true;
        break;
      }
    }
    if (g_active_open_lookup_on && opts->lookup_plans < 0 && has_d) {
      if (g_est_same_model_nolookup_calls == 0) {
        g_est_same_model_nolookup_drafters = opts->n_round_drafters;
        g_est_same_model_nolookup_round_rows = opts->round_rows;
        g_est_same_model_nolookup_same_desc =
            desc->blocks == g_active_open_blocks && desc->n_blocks == g_active_open_n_blocks;
      }
      ++g_est_same_model_nolookup_calls;
    } else if (g_active_open_has_drafter && !has_d) {
      if (g_est_plain_reclaim_calls == 0) {
        g_est_plain_reclaim_round_rows = opts->round_rows;
        g_est_plain_reclaim_drafters = opts->n_round_drafters;
      }
      if (opts->round_rows != 1 || opts->n_round_drafters != 0) g_est_plain_reclaim_all_match = false;
      ++g_est_plain_reclaim_calls;
    }
  }
  if (!g_est_quiet && opts && opts->n_round_drafters > 0) {
    g_est_drafter_tree_counts.emplace_back(int(opts->round_drafters[0].block_kind),
                                           int(opts->round_drafters[0].n_tree_widths));
  }
  const int32_t lk_plans = opts ? (opts->lookup_plans < 0 ? 0 : (opts->lookup_plans > 0 ? opts->lookup_plans : 3)) : 0;
  out->graph_room_bytes = g_est_graph_room + uint64_t(lk_plans) * g_est_lookup_graph_bytes;
  out->comfort_margin_bytes = total_vram > 0 ? (1536ull << 20) : 0;
  if (g_est_ple_placement) out->ple_placement = g_est_ple_placement;
  return 0;
}

const char* hook_draft_weights(flyx_bmodel*) { return g_active_dw.c_str(); }

// The cold-expert arithmetic and path of the last open (hook_plan_apply reports them): the estimate's at the open's own
// options (hook_estimate_load's cpu_experts and cold_path), so a test's estimate and its bind never disagree.  Taken at
// the open, whose descriptor is alive then, and without the estimate's records (g_est_calls, g_cost_fit_splits).
bool g_open_cpu_experts = false;
int g_open_cold_path = 0;  // plan::ColdPath; kNoPath where every expert is resident
void open_arithmetic(const flyx_model_desc* desc, const flyx_open_options* opts) {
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
int refused() {
  g_free_vram -= std::min(g_free_vram, g_oom_residue);
  return FLYX_ERR_OOM;
}

int hook_open(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  ++g_open_calls;
  g_open_desc_swa_window = desc_max_swa_window(desc);
  g_prefill_rows = 0;
  g_seen_device_reserve = opts ? opts->device_reserve : 0;
  g_seen_prefill_rows = opts ? opts->prefill_rows : 0;
  g_seen_lookup_plans = opts ? opts->lookup_plans : 0;
  g_seen_lookup_wide_plans = opts ? opts->lookup_wide_plans : 0;
  g_seen_round_fixed_width = opts ? opts->round_fixed_width : 0;
  g_seen_round_adaptive_off = opts ? opts->round_adaptive_off : 0;
  g_seen_device_reserve_set = opts ? opts->device_reserve_set : 0;
  g_seen_n_round_drafters = opts ? opts->n_round_drafters : 0;
  std::memset(g_seen_round_drafters, 0, sizeof(g_seen_round_drafters));
  if (opts && opts->n_round_drafters > 0)
    for (int i = 0; i < std::min<int>(opts->n_round_drafters, 4); ++i)
      g_seen_round_drafters[i] = opts->round_drafters[i];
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
  if (rc == 0) {
    g_open_most = std::max(g_open_most, ++g_open_now);
    g_active_open_blocks = desc ? desc->blocks : nullptr;
    g_active_open_n_blocks = desc ? desc->n_blocks : 0;
    g_active_open_round_rows = opts ? opts->round_rows : 0;
    g_active_open_has_drafter = false;
    g_active_open_lookup_on = opts && opts->lookup_plans >= 0;
    g_open_block_kinds.resize(size_t(desc->n_blocks));
    for (int i = 0; i < desc->n_blocks; ++i) {
      const int k = desc->blocks[i].kind;
      g_open_block_kinds[size_t(i)] = k;
      if (k == FLYX_BLOCK_MTP || k == FLYX_BLOCK_DFLASH2 || k == FLYX_BLOCK_DSPINE || k == FLYX_BLOCK_DSPARK ||
          k == FLYX_BLOCK_EAGLE4 || k == FLYX_BLOCK_DV) {
        g_active_open_has_drafter = true;
      }
    }
    if (g_active_open_has_drafter)
      g_max_drafted_open_round_rows = std::max(g_max_drafted_open_round_rows, g_active_open_round_rows);
  }
  return rc;
}

void hook_close(flyx_bmodel* m) {
  if (m) --g_open_now;
  if (g_open_now == 0) {
    g_active_open_blocks = nullptr;
    g_active_open_n_blocks = 0;
    g_active_open_round_rows = 0;
    g_active_open_has_drafter = false;
    g_active_open_lookup_on = false;
  }
  if (m) g_open_pins = 0;
  if (m && ++g_closes == g_shrink_at_close) g_free_vram -= std::min(g_free_vram, g_shrink_bytes);
  g_backend->close(m);
}

// The arithmetic the mocked open applied, for plan_apply: the load trusts the backend's report over the estimate's
// (engine.cpp's opened_expert_fit), so a test whose estimate and open are mocked must mock this too.  It reports the
// estimate's own at the open's options (open_arithmetic): the CPU's arithmetic where the estimate's cpu_experts says so
// (g_cpu_experts with the caps; with g_auto_cpu_path, cold experts under an expert_path=auto that names neither mapped,
// hybrid nor exact, whatever g_cpu_experts says), and the estimate's cold path (none where every expert is resident).
int hook_plan_apply(flyx_bmodel*, const flyx_cold_plan*, flyx_cold_state* state) {
  *state = {};
  state->path = g_open_cold_path;
  state->expert_arithmetic =
      g_open_cpu_experts ? FLYX_EXPERT_ARITHMETIC_SPLIT_DEPENDENT : FLYX_EXPERT_ARITHMETIC_PLACEMENT_INVARIANT;
  return 0;
}

int hook_memory(flyx_bmodel* m, flyx_memory_info* out);

int hook_lower(flyx_bmodel* m, const flyx_program* p, flyx_plan** out) {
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
  const bool adaptive_req = p->phase == FLYX_PHASE_ROUND && p->n_checkpoints > 0;
  flyx_program stripped = *p;
  const flyx_program* fwd = p;
  if (adaptive_req && g_allow_adaptive_mock) {
    stripped.n_checkpoints = 0;
    stripped.checkpoints = nullptr;
    fwd = &stripped;
  }
  const int rc = g_backend->lower(m, fwd, out);
  if (rc) {
    g_err = g_backend->last_error();
  } else if (out && *out && p->phase == FLYX_PHASE_ROUND) {
    HookPlanMeta meta;
    meta.width = p->width;
    meta.is_adaptive = adaptive_req;
    for (int i = 0; i < p->n_nodes; ++i) {
      if (p->nodes[i].kind == FLYX_NODE_GIVEN) meta.is_given = true;
      if (p->nodes[i].kind == FLYX_NODE_DRAFT && p->nodes[i].block >= 0 &&
          size_t(p->nodes[i].block) < g_open_block_kinds.size()) {
        meta.drafter_kind = g_open_block_kinds[size_t(p->nodes[i].block)];
        break;
      }
    }
    g_plan_meta[*out] = meta;
    if (adaptive_req) {
      ++g_adaptive_lowered;
      g_last_adaptive_checkpoints.assign(p->checkpoints, p->checkpoints + p->n_checkpoints);
    }
  }
  if (!rc && g_wide_session_host_bytes && p->phase == FLYX_PHASE_PREFILL && !p->temporary)
    g_session_prefill_plans.emplace(*out, g_session_prefill_rows.insert(p->max_rows));
  return rc;
}

void hook_plan_free(flyx_plan* p) {
  if (auto it = g_plan_meta.find(p); it != g_plan_meta.end()) {
    if (it->second.is_adaptive) ++g_adaptive_freed;
    g_plan_meta.erase(it);
  }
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

int hook_round_launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  if (g_lose_context_at_launch > 0 && ++g_launches == g_lose_context_at_launch) g_context_lost = true;
  HookPlanMeta meta;
  if (auto it = g_plan_meta.find(p); it != g_plan_meta.end()) meta = it->second;
  if (meta.is_given && g && g->drafts && g->n_drafts > 0) ++g_given_non_null_drafts;
  if (meta.is_given) ++g_given_launches;
  if (g_round_delay_us_fn) {
    const int delay_us = g_round_delay_us_fn(meta.drafter_kind, meta.width, meta.is_adaptive);
    if (g_fake_clock.load(std::memory_order_acquire)) {
      advance_fake_clock(std::max(0.05, double(delay_us) / 1000.0));
    } else if (delay_us > 0) {
      const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(delay_us);
      while (std::chrono::steady_clock::now() < until) {
      }
    }
  } else if (g_fake_clock.load(std::memory_order_acquire)) {
    advance_fake_clock(0.1);
  }
  const int rc = g_backend->launch(p, s, g);
  if (rc) g_err = g_backend->last_error();
  return rc;
}

int g_null_model_size_calls = 0;

int32_t hook_cold_routes(flyx_bmodel*, int32_t rows, double* out, int32_t count) {
  g_widest_routes = std::max(g_widest_routes, int(rows));
  for (int i = 0; i < count; ++i)
    out[i] = std::max(0, g_model_experts - i) * (1.0 - std::pow(0.9999, rows));
  return count;
}

int hook_size(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) {
  if (!m) {
    ++g_null_model_size_calls;
    g_err = "null backend model handle passed to seq_size";
    return -1;
  }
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
  if (!rc && g_size_add_gather && g_est_gather_row > 0) {
    int planned_rows = 0;
    for (const auto& [_, pm] : g_plan_meta) {
      const int r = pm.width + 1;
      if (r >= 1 && r <= FLYX_MAX_ROWS && r > planned_rows) planned_rows = r;
    }
    out->device += uint64_t(planned_rows) * g_est_gather_row;
  }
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

int hook_prepare(flyx_bmodel*, const flyx_seq_layout* layout, const flyx_strata_request* req, flyx_strata_report* out) {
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

int hook_memory(flyx_bmodel* m, flyx_memory_info* out) {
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
    out->mapped_read_bytes_per_ms = g_mapped_read_bytes_per_ms;
    out->mapped_cold_host_share = g_mapped_cold_host_share;
    out->mapped_resident_visit_ms = g_mapped_resident_visit_ms;
    out->mapped_cold_bytes_per_token = g_mapped_cold_bytes_per_token;
    out->mapped_resident_ms_per_token = g_mapped_resident_ms_per_token;
    out->mapped_resident_ms_valid = g_mapped_resident_ms_valid;
    if (g_report_process) out->process = out->weights + out->workspace + g_scratch_live + g_seq_alloc_live;
    return 0;
  }
  if (g_split_memory) {
    const int kept = g_used_experts ? std::min(int(g_used_experts) - 1, g_model_experts) : g_model_experts;
    *out = {};
    out->total = g_total_vram;
    out->free = g_free_vram;
    out->weights = g_target_bytes + uint64_t(kept) * g_expert_bytes + g_weights_extra - g_partial_lent_bytes +
                   uint64_t(std::max(0, g_allocator_experts - kept)) * g_shrink_shortfall_per_expert +
                   (kept == g_allocator_experts - 1 ? g_first_shrink_plateau : 0);
    const int ws_rows = g_layer_major_base ? std::min(g_layer_major_base, g_ws_rows) : g_ws_rows;
    out->workspace = (g_split_ws_per_row ? uint64_t(ws_rows) * g_split_ws_per_row : 512ull << 20) + g_temp_live_bytes;
    out->free = g_free_vram - std::min(g_free_vram, out->weights + out->workspace);
    out->reserve_floor = g_reserve_floor;
    out->mapped_read_bytes_per_ms = g_mapped_read_bytes_per_ms;
    out->mapped_cold_host_share = g_mapped_cold_host_share;
    out->mapped_resident_visit_ms = g_mapped_resident_visit_ms;
    out->mapped_cold_bytes_per_token = g_mapped_cold_bytes_per_token;
    out->mapped_resident_ms_per_token = g_mapped_resident_ms_per_token;
    out->mapped_resident_ms_valid = g_mapped_resident_ms_valid;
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
    out->mapped_read_bytes_per_ms = g_mapped_read_bytes_per_ms;
    out->mapped_cold_host_share = g_mapped_cold_host_share;
    out->mapped_resident_visit_ms = g_mapped_resident_visit_ms;
    out->mapped_cold_bytes_per_token = g_mapped_cold_bytes_per_token;
    out->mapped_resident_ms_per_token = g_mapped_resident_ms_per_token;
    out->mapped_resident_ms_valid = g_mapped_resident_ms_valid;
    return 0;
  }
  if (!g_custom_memory) {
    const int rc = g_backend->memory(m, out);
    if (rc == 0) {
      if (g_mapped_read_bytes_per_ms > 0.0) out->mapped_read_bytes_per_ms = g_mapped_read_bytes_per_ms;
      if (g_mapped_cold_host_share >= 0.0) out->mapped_cold_host_share = g_mapped_cold_host_share;
      if (g_mapped_resident_visit_ms > 0.0) out->mapped_resident_visit_ms = g_mapped_resident_visit_ms;
      if (g_mapped_cold_bytes_per_token >= 0.0) out->mapped_cold_bytes_per_token = g_mapped_cold_bytes_per_token;
      if (g_mapped_resident_ms_per_token > 0.0 || g_mapped_resident_ms_valid)
        out->mapped_resident_ms_per_token = g_mapped_resident_ms_per_token;
      if (g_mapped_resident_ms_valid) out->mapped_resident_ms_valid = g_mapped_resident_ms_valid;
    }
    return rc;
  }
  *out = {};
  const uint64_t drafters = (g_opened_dflash ? g_mem_dflash : 0) + (g_opened_mtp ? g_mem_mtp : 0);
  out->total = g_total_vram;
  out->free = g_free_vram - drafters;
  out->weights = g_mem_weights + drafters;
  out->workspace = g_mem_workspace;
  out->reserve_floor = g_reserve_floor;
  out->mapped_read_bytes_per_ms = g_mapped_read_bytes_per_ms;
  out->mapped_cold_host_share = g_mapped_cold_host_share;
  out->mapped_resident_visit_ms = g_mapped_resident_visit_ms;
  out->mapped_cold_bytes_per_token = g_mapped_cold_bytes_per_token;
  out->mapped_resident_ms_per_token = g_mapped_resident_ms_per_token;
  out->mapped_resident_ms_valid = g_mapped_resident_ms_valid;
  return 0;
}

uint64_t hook_trim(flyx_bmodel*, uint64_t bytes) {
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

int hook_seq_new_in(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out) {
  if (g_fake_clock.load(std::memory_order_acquire) && g_seq_ms > 0.0) advance_fake_clock(g_seq_ms);
  ++g_seq_new_calls;
  if (g_seq_failures > 0) {
    --g_seq_failures;
    g_err = "simulated: no room for the session after the residency moved";
    return FLYX_ERR_OOM;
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
int hook_set_residency(flyx_bmodel*, int32_t experts, flyx_residency_cost* out) {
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
    out->bytes = g_partial_lent_bytes = 2ull << 20;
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
  if (g_partial_lent_bytes) {
    ++g_layer_experts.front();
    out->bytes += std::exchange(g_partial_lent_bytes, 0);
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

int32_t hook_align(flyx_bmodel* m) { return g_align > 0 ? g_align : g_backend->prefill_align(m); }

int hook_seq_new(flyx_bmodel* m, int32_t capacity, flyx_seq** out) {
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

flyx_seq* g_mock_read_seq = nullptr;  // the sequence whose next read a mocked pass answers

void hook_seq_free(flyx_seq* s) {
  if (s == g_mock_read_seq) g_mock_read_seq = nullptr;  // a pass never read (no sampling): not a later sequence's
  g_backend->seq_free(s);
  g_scratch_live -= std::min(g_scratch_live, g_scratch_bytes);
  g_seq_alloc_live = 0;
}

std::vector<std::pair<int, int>> g_pass_ms;  // (rows, sleep ms) for pass-compute timing tests
bool g_pass_ms_mock = false;                 // skip cpu_ref work during mocked timing passes
uint64_t g_prefill_module_bytes = 0;         // persistent driver/module VRAM consumed on first >=256-row prefill
bool g_prefill_module_charged = false;

int hook_prefill(flyx_plan* p, flyx_seq* s, const int32_t* tokens, int32_t n, const flyx_gen_params* g) {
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

int hook_read(flyx_seq* s, flyx_round_result* out) {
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

const char* hook_last_error() { return g_err.c_str(); }

// Sequences that take no snapshot of the state, the next this many (as a layout adding or dropping a copy takes none
// of another's; the layout the snapshot came from takes it).
int g_refuse_snapshots = 0;
// snapshot_save's calls, and the next this many refused (no host memory for the state, say).
int g_save_calls = 0, g_refuse_saves = 0;
int hook_snapshot_save(flyx_seq* s, int32_t slot, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes) {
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
uint64_t g_snapshot_bytes_more = 0;
int hook_snapshot_bytes(flyx_seq* s, int32_t slot, int32_t begin, uint64_t* out) {
  const int rc = g_backend->snapshot_bytes(s, slot, begin, out);
  if (rc == 0 && out) *out += g_snapshot_bytes_more;
  return rc;
}
int hook_snapshot_load(flyx_seq* s, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor) {
  if (g_refuse_snapshots > 0) {
    --g_refuse_snapshots;
    g_err = "a snapshot of another model, layout or version (the test's)";
    return -1;
  }
  return g_backend->snapshot_load(s, src, bytes, anchor);
}

int hook_link_rate(double* bytes_per_ms) {
  ++g_link_rate_calls;
  if (g_link_rate_rc != 0) {
    g_err = "link_rate: simulated failure";
    return g_link_rate_rc;
  }
  if (bytes_per_ms) *bytes_per_ms = g_link_rate_bytes_per_ms;
  return 0;
}

int g_prefill_rows_like = 0;

int32_t hook_prefill_rows_like(flyx_bmodel*, int32_t rows, int32_t) {
  return g_prefill_rows_like > rows ? g_prefill_rows_like : rows;
}

void reset_hooks() {
  g_err.clear();
  g_refuse_snapshots = 0;
  g_prefill_rows_like = 0;
  g_pass_ms.clear();
  g_pass_ms_mock = false;
  g_mock_read_seq = nullptr;
  g_prefill_module_bytes = 0;
  g_prefill_module_charged = false;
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
  g_eagle4_bytes = 0;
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
  g_layer_bounce_bytes = 0;
  g_lower_oom_after_trim = 0;
  g_keep_prefill_buffers = false;
  g_floor_follows_weights = false;
  g_layer_major_base = 0;
  g_wide_session_host_bytes = 0;
  g_session_prefill_plans.clear();
  g_session_prefill_rows.clear();
  g_on_lower_prefill = {};
  g_temp_row_bytes = g_temp_extra_bytes = g_temp_live_bytes = g_partial_lent_bytes = 0;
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
  g_est_graph_room = 0;
  g_est_lookup_graph_bytes = 0;
  g_seen_device_reserve = 0;
  g_seen_prefill_rows = 0;
  g_seen_lookup_plans = 0;
  g_seen_lookup_wide_plans = 0;
  g_seen_round_fixed_width = 0;
  g_seen_round_adaptive_off = 0;
  g_seen_device_reserve_set = 0;
  g_seen_n_round_drafters = 0;
  g_est_same_model_nolookup_drafters = -1;
  g_est_same_model_nolookup_round_rows = -1;
  g_est_same_model_nolookup_calls = 0;
  g_est_same_model_nolookup_same_desc = false;
  g_est_plain_reclaim_calls = 0;
  g_est_plain_reclaim_round_rows = -1;
  g_est_plain_reclaim_drafters = -1;
  g_est_plain_reclaim_all_match = true;
  g_est_row_crossover_cpu_hybrid = false;
  g_est_plain_cold_path_override = -1;
  g_est_plain_cold_pad_unresolved = false;
  g_est_all_cold_pad_unresolved = false;
  g_active_open_blocks = nullptr;
  g_active_open_n_blocks = 0;
  g_active_open_round_rows = 0;
  g_max_drafted_open_round_rows = 0;
  g_active_open_has_drafter = false;
  g_active_open_lookup_on = false;
  g_est_drafter_tree_counts.clear();
  std::memset(g_seen_round_drafters, 0, sizeof(g_seen_round_drafters));
  g_mapped_read_bytes_per_ms = 0.0;
  g_mapped_cold_host_share = -1.0;
  g_mapped_resident_visit_ms = 0.0;
  g_mapped_cold_bytes_per_token = -1.0;
  g_mapped_resident_ms_per_token = 0.0;
  g_mapped_resident_ms_valid = 0;
  g_open_block_kinds.clear();
  g_plan_meta.clear();
  g_allow_adaptive_mock = false;
  g_adaptive_lowered = 0;
  g_adaptive_freed = 0;
  g_last_adaptive_checkpoints.clear();
  g_size_add_gather = false;
  g_given_non_null_drafts = 0;
  g_given_launches = 0;
  g_round_delay_us_fn = nullptr;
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

void set_vram(uint64_t total, uint64_t free, uint64_t reserve_floor = 0) {
  g_total_vram = total;
  g_free_vram = free;
  g_reserve_floor = reserve_floor;
}

std::vector<int32_t> tokens(Engine& e, int prompt_length = 0, bool sampled = false) {
  Session s(&e);
  std::string err;
  if (!s.init(&err)) return {};
  GenerateRequest rq;
  rq.prompt = e.tokenizer().encode("The quick brown fox");
  if (prompt_length > 0) rq.prompt.resize(size_t(prompt_length), rq.prompt.back());
  if (sampled) {
    rq.sampling.seed = 142;
    rq.sampling.temperature = 0.8f;
  }
  rq.max_new_tokens = 12;
  rq.ignore_eos = true;
  std::vector<int32_t> out;
  GenerateResult res;
  TextSink sink = [&](std::string_view, const int32_t* toks, int n) {
    out.insert(out.end(), toks, toks + n);
    return true;
  };
  if (generate(s, rq, sink, &res, &err) != 0) return {};
  return out;
}

EngineOptions pass_width_setup(int ctx) {
  reset_hooks();
  g_expert_caps = g_mapped_experts = true;
  g_model_experts = 32;
  g_target_bytes = 1ull << 30;
  g_expert_bytes = 64ull << 20;
  g_ws_per_row = 256ull << 10;
  g_session_bytes = 128ull << 20;
  g_est_runtime = true;
  g_total_vram = 16ull << 30;
  g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 20 * g_expert_bytes +
                g_session_bytes + 256 * g_ws_per_row + (8ull << 20);
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = ctx;
  eo.ctx_given = true;
  eo.kv_method = "exact";
  eo.kv_ram = 32ll << 30;
  eo.speculative = false;
  eo.drafter = "none";
  eo.verbose = std::getenv("FLYX_TEST_VERBOSE") != nullptr;
  g_probe_rows = 1024;  // these loads' prompts take at most 510 rows
  return eo;
}

// Prefill passes against resident experts (engine.cpp's price_widths, plan::cheapest_width) on a tiny MoE model of 32
// experts a layer, four a token (qwen4exp_wide), its experts mapped, 64 MiB an expert a layer, a session of 128 MiB,
// 256 KiB of pass buffers a row, the estimate sizing both (g_est_runtime): beside 256-row passes 20 experts fit, beside
// 512 rows 19, beside 1,024 (the automatic size) 17.  The reference requests' 3,584 fresh prompt tokens read the
// ~12 cold experts once a pass, their 512-token replies an eighth of them a round: 19 experts at 512 rows (14 passes
// halved for an expert; 1,024 rows' two more cost the rounds more than their three passes save), at 4,096 tokens and
// at 32K alike (a turn's fresh tokens, not the context, make the passes).  One open each, at the split and passes
// priced, the same tokens as the split at the least passes.  Before: 20 experts at 256 rows both times.
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void pass_widths(const std::string& model, flyx_backend_api* delegated) {
  const auto setup = pass_width_setup;
  std::string err;
  std::vector<int32_t> least_tokens;
  {
    EngineOptions eo = setup(4096);
    eo.gpu_experts = 20;
    eo.prefill_chunk = 256;
    Engine e;
    check(e.load(model, eo, &err), "pass widths: the split at the least passes, given: " + err);
    least_tokens = tokens(e, 300);
  }
  for (const int ctx : {4096, 32768}) {
    const EngineOptions eo = setup(ctx);
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    const int experts = int(g_used_experts) - 1, rows = loaded ? e.prefill_chunk() : 0;
    const std::string what = std::to_string(experts) + " experts, " + std::to_string(rows) + " rows, opens " +
                             std::to_string(g_open_calls) + "): " + err;
    check(loaded && experts == 19 && rows == 512 && g_open_calls == 1,
          std::to_string(ctx) + " tokens: an expert for 512-row passes, not three for 1,024 (" + what);
    if (loaded)
      check(!least_tokens.empty() && tokens(e, 300) == least_tokens,
            "pass widths: the tokens of the split at the least passes (" + std::to_string(ctx) + ")");
  }
  // Prompt lookup on (its widest round FLYX_MAX_ROWS rows): the device's session of 128 MiB holds 64 MiB of expert
  // gather buffers, which the estimate gives a round row at a time (4 MiB) beside a session of 64 MiB.  The fit counts
  // them for lookup's rounds: 19 experts at 512 rows in one open.  Before: the estimate's session alone, a split the
  // open then found no room beside.
  {
    EngineOptions eo = setup(4096);
    eo.speculative = true;
    eo.lookup = true;
    eo.lookup_given = true;
    g_est_session_less = 64ull << 20;
    g_est_gather_row = 4ull << 20;
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    const int experts = int(g_used_experts) - 1, rows = loaded ? e.prefill_chunk() : 0;
    check(loaded && experts == 19 && rows == 512 && g_open_calls == 1,
          "lookup's rounds: the estimate's gather buffers counted, one open (" + std::to_string(experts) +
              " experts, " + std::to_string(rows) + " rows, opens " + std::to_string(g_open_calls) + "): " + err);
  }
  // The estimate's session 24 MiB short of the device's (the round graphs' room, which only the plans lowered size)
  // and 16 MiB less free (the estimate's 512-row split then 16 MiB to spare): the priced 19 experts at 512 rows open,
  // the session 8 MiB short of room.  Measured on that
  // open, the difference goes into the fit and the pricing again: 18 experts at 512 rows, the width priced kept, two
  // opens.  Before: the ladder halved the passes, 19 at 256 rows.
  {
    EngineOptions eo = setup(4096);
    g_free_vram -= 16ull << 20;
    g_est_session_less = 24ull << 20;
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    const int experts = int(g_used_experts) - 1, rows = loaded ? e.prefill_chunk() : 0;
    check(loaded && experts == 18 && rows == 512 && g_open_calls == 2,
          "the session larger than the estimate: the fit again with it measured, the width priced kept (" +
              std::to_string(experts) + " experts, " + std::to_string(rows) + " rows, opens " +
              std::to_string(g_open_calls) + "): " + err);
  }
  // Passes of 64 KiB a row, the automatic 1,024 rows 48 MiB more than 256, less than an expert a layer: beside the 20
  // experts that fit with the least session and 256-row passes, 52 or 44 MiB past them, the automatic passes fit in
  // one, not in the other.  The session of 64 MiB fixed state and its K/V, 40 MiB a 1,024 positions, on the GPU as
  // room allows (the estimate's: the fixed state alone).  Either way the widths are priced (price_widths, then the
  // restore against the session's positions): both load alike, one open.  Before: in the first, 20 experts and
  // 1,024-row passes taken unpriced, the session's positions left what they did not take.
  {
    int experts[2] = {}, rows[2] = {}, positions[2] = {};
    for (const uint64_t over : {52ull << 20, 44ull << 20}) {
      EngineOptions eo = setup(4096);
      g_ws_per_row = 64ull << 10;
      g_session_bytes = 0;
      g_seq_fixed_bytes = 64ull << 20;
      g_seq_per_ctx_bytes = g_kv_row_bytes = 40ull << 10;
      g_est_session = g_seq_fixed_bytes;
      g_strata = true;  // the device's part of the positions reported (every position read exactly: kv_method exact)
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes +
                    20 * g_expert_bytes + g_seq_fixed_bytes + 256 * g_ws_per_row + over;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      const int i = over == (52ull << 20) ? 0 : 1;
      experts[i] = int(g_used_experts) - 1;
      rows[i] = loaded ? e.prefill_chunk() : -1;
      positions[i] = loaded ? e.kv_layout().device_positions : -1;
      check(loaded && g_open_calls == 1,
            "pass widths beside the session's positions (" + std::to_string(over >> 20) + " MiB past the least): one "
                "open (" + std::to_string(experts[i]) + " experts, " + std::to_string(rows[i]) + " rows, " +
                std::to_string(positions[i]) + " positions, opens " + std::to_string(g_open_calls) + "): " + err);
    }
    check(experts[0] == experts[1] && rows[0] == rows[1] && positions[0] == positions[1],
          "pass widths priced whether the automatic passes fit beside the split or not (" +
              std::to_string(experts[0]) + " experts, " + std::to_string(rows[0]) + " rows, " +
              std::to_string(positions[0]) + " positions; " + std::to_string(experts[1]) + ", " +
              std::to_string(rows[1]) + ", " + std::to_string(positions[1]) + ")");
  }
  // The same where the backend moves mapped experts' residency (set_expert_residency): the 8 MiB taken back in place,
  // an expert a layer to host memory, the session placed again on the same open: 18 experts at 512 rows, one open.
  {
    EngineOptions eo = setup(4096);
    g_free_vram -= 16ull << 20;
    g_est_session_less = 24ull << 20;
    delegated->set_expert_residency = hook_set_residency;
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    delegated->set_expert_residency = nullptr;
    const int experts = int(g_used_experts) - 1, rows = loaded ? e.prefill_chunk() : 0;
    const auto& adj = e.load_adjustments();
    const bool told = std::any_of(adj.begin(), adj.end(), [](const LoadAdjustment& a) {
      return a.kind == "gpu_experts" && a.detail.find("1 fewer at load, in place") != std::string::npos;
    });
    check(loaded && experts == 18 && rows == 512 && g_open_calls == 1 && told,
          "the session larger than the estimate, mapped experts: taken back in place, one open (" +
              std::to_string(experts) + " experts, " + std::to_string(rows) + " rows, opens " +
              std::to_string(g_open_calls) + ", the adjustment told " + std::to_string(int(told)) + "): " + err);
  }
  // Sub-page experts (e.g. qwen4exp NVFP4: 819 KiB plane < 2 MiB VMM page, ~2.5-3 experts per page):
  // floor(kept * 32 MiB / 96 MiB) * 96 MiB keeps weights_bytes unchanged across kept = 8, 7, and 6 (192 MiB)
  // before freeing 96 MiB at kept = 5 (96 MiB). With 64 KiB/row workspace (+16 MiB at 512 rows, +48 MiB at 1024),
  // dropping 1 or 2 experts frees 0 bytes, so price_widths must walk downward until pages actually free at 5 experts
  // and widen to 1,024 rows instead of returning early and locking passes at 256 rows.
  {
    EngineOptions eo = setup(4096);
    g_expert_bytes = 32ull << 20;
    g_expert_page_bytes = 96ull << 20;
    g_ws_per_row = 64ull << 10;
    // 192 MiB resident experts (kept = 8, 7, 6) + 8 MiB slack: 9 experts (288 MiB) do not fit at 256 rows.
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + (192ull << 20) +
                  g_session_bytes + 256 * g_ws_per_row + (8ull << 20);
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    const int experts = int(g_used_experts) - 1, rows = loaded ? e.prefill_chunk() : 0;
    check(loaded && experts == 5 && rows == 1024 && g_open_calls == 1,
          "sub-page experts: price_widths walks past 0-byte drops to free pages and widen passes (" +
              std::to_string(experts) + " experts, " + std::to_string(rows) + " rows, opens " +
              std::to_string(g_open_calls) + "): " + err);
    if (loaded)
      check(!least_tokens.empty() && tokens(e, 300) == least_tokens,
            "sub-page experts: widened passes produce identical tokens");
  }
  // Sub-page free-VRAM slack where 512 rows (+16 MiB) already fits beside the 8 resident experts (24 MiB slack < 96 MiB
  // page), while 1,024 rows (+48 MiB) would drop 3 experts down to 5: price_widths must price 512 rows at all 8
  // experts rather than clamping to drop_n (5), so the load keeps 8 experts and widens to 512 rows in one open.
  {
    EngineOptions eo = setup(4096);
    g_expert_bytes = 32ull << 20;
    g_expert_page_bytes = 96ull << 20;
    g_ws_per_row = 64ull << 10;
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + (192ull << 20) +
                  g_session_bytes + 256 * g_ws_per_row + (24ull << 20);
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    const int experts = int(g_used_experts) - 1, rows = loaded ? e.prefill_chunk() : 0;
    check(loaded && experts == 8 && rows == 512 && g_open_calls == 1,
          "sub-page slack: wider width that fits without dropping keeps all resident experts (" +
              std::to_string(experts) + " experts, " + std::to_string(rows) + " rows, opens " +
              std::to_string(g_open_calls) + "): " + err);
    if (loaded)
      check(!least_tokens.empty() && tokens(e, 300) == least_tokens,
            "sub-page slack: widened passes produce identical tokens");
  }
  // Measured pass compute time C(rows) + disk cache + Load 1 == Load 2 + backend-option separation:
  // On the same 32-expert mapped model (link-only winner: 19 experts @ 512 rows), a non-linear compute curve where
  // narrower passes carry high per-row overhead (simulating W4A4 moe_nvfp4=2) must shift the pick to 17 experts @
  // 1,024 rows on BOTH the cold first load (measures + refits) and the warm second load (reads cache, 1 open, 0
  // timing passes).  A different backend option (moe_nvfp4=1) with a linear compute curve must use a distinct cache
  // entry and keep 19 experts @ 512 rows on both loads, with byte-identical tokens.
  {
    // Measure the mock's supplied timings without scheduler delays changing the curve or suppressing the cache.
    const ScopedFakeClock clock;
    const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
    const std::string dir = (std::filesystem::temp_directory_path() / "flyx-pass-compute-test").string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
#if defined(_WIN32)
    _putenv_s(env::kStrataProfileDir, dir.c_str());
#else
    setenv(env::kStrataProfileDir, dir.c_str(), 1);
#endif
    delegated->link_rate = hook_link_rate;
    delegated->set_expert_residency = hook_set_residency;
    auto run_mode = [&](const std::string& bopt, const std::vector<std::pair<int, int>>& curve) {
      EngineOptions eo = setup(4096);
      eo.backend_options = bopt;
      g_link_rate_bytes_per_ms = 16e6;  // 16 GB/s (link-only baseline picks 19 experts @ 512 rows)
      g_pass_ms = curve;
      g_pass_ms_mock = true;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      g_pass_ms_mock = false;
      g_pass_ms.clear();
      const int experts = int(g_used_experts) - 1;
      const int rows = loaded ? e.prefill_chunk() : 0;
      const int opens = g_open_calls;
      int timed_passes = 0;
      for (const int n : g_pass_rows)
        if (n >= 256) ++timed_passes;
      const std::vector<int32_t> toks = loaded ? tokens(e, 300) : std::vector<int32_t>{};
      return std::tuple{loaded, experts, rows, opens, timed_passes, toks, err};
    };
    // Mode 2 (non-linear W4A4-like): high per-row overhead at narrower widths shifts pick to 17 experts @ 1,024 rows.
    const std::vector<std::pair<int, int>> nonlinear = {{256, 150}, {512, 160}, {1024, 170}};
    const auto m2_cold = run_mode("moe_nvfp4=2", nonlinear);
    check(std::get<0>(m2_cold) && std::get<1>(m2_cold) == 17 && std::get<2>(m2_cold) == 1024 &&
              std::get<3>(m2_cold) == 2 && std::get<4>(m2_cold) >= 9,
          "pass compute cold load (moe_nvfp4=2): non-linear curve shifts pick to 17 experts @ 1024 rows via refit (" +
              std::to_string(std::get<1>(m2_cold)) + " experts, " + std::to_string(std::get<2>(m2_cold)) +
              " rows, opens " + std::to_string(std::get<3>(m2_cold)) + ", timed passes " +
              std::to_string(std::get<4>(m2_cold)) + "): " + std::get<6>(m2_cold));
    check(!least_tokens.empty() && std::get<5>(m2_cold) == least_tokens,
          "pass compute cold load (moe_nvfp4=2): tokens identical to baseline");

    const auto m2_warm = run_mode("moe_nvfp4=2", nonlinear);
    check(std::get<0>(m2_warm) && std::get<1>(m2_warm) == std::get<1>(m2_cold) &&
              std::get<2>(m2_warm) == std::get<2>(m2_cold) && std::get<3>(m2_warm) == 1 && std::get<4>(m2_warm) == 0,
          "pass compute warm load (moe_nvfp4=2): matches cold load in 1 open with 0 timing passes (" +
              std::to_string(std::get<1>(m2_warm)) + " experts, " + std::to_string(std::get<2>(m2_warm)) +
              " rows, opens " + std::to_string(std::get<3>(m2_warm)) + ", timed passes " +
              std::to_string(std::get<4>(m2_warm)) + "): " + std::get<6>(m2_warm));

    // Mode 1 (W4A16-like compute where 512 rows is cheaper than both 256 and 1,024): a distinct cache key leaves
    // 19 experts @ 512 rows on both loads.
    const std::vector<std::pair<int, int>> linear = {{256, 28}, {512, 45}, {1024, 110}};
    {
      auto eo = setup(4096);
      eo.backend_options = "expert_path=cpu,moe_nvfp4_rounds=q8,moe_situ=exact,expert_cpu_order=gpu";
      g_q8x_cpu_path = true;
      g_prefill_fail_rows = 1024;
      g_pass_ms = linear;
      g_pass_ms_mock = true;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      g_pass_ms_mock = false;
      check(loaded && g_open_calls == 1 &&
                std::none_of(g_pass_rows.begin(), g_pass_rows.end(), [](int n) { return n >= 256; }),
            "placement-invariant CPU experts load once without probing pass compute: " + err);
    }
    const auto m1_cold = run_mode("moe_nvfp4=1", linear);
    check(std::get<0>(m1_cold) && std::get<1>(m1_cold) == 19 && std::get<2>(m1_cold) == 512 &&
              std::get<3>(m1_cold) == 1 && std::get<4>(m1_cold) >= 9,
          "pass compute cold load (moe_nvfp4=1): separate cache key keeps 19 experts @ 512 rows (" +
              std::to_string(std::get<1>(m1_cold)) + " experts, " + std::to_string(std::get<2>(m1_cold)) +
              " rows, opens " + std::to_string(std::get<3>(m1_cold)) + ", timed passes " +
              std::to_string(std::get<4>(m1_cold)) + "): " + std::get<6>(m1_cold));
    check(!least_tokens.empty() && std::get<5>(m1_cold) == least_tokens,
          "pass compute cold load (moe_nvfp4=1): tokens identical to baseline");

    {
      auto eo = setup(4096);
      eo.backend_options = "strata_profile=nocache";
      g_link_rate_bytes_per_ms = 16e6;
      g_pass_ms = linear;
      g_pass_ms_mock = true;
      g_probe_remap_failure = true;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      g_pass_ms_mock = false;
      check(loaded && !g_probe_remap_failure && g_open_calls == 2 && int(g_used_experts) - 1 == 19 &&
                e.prefill_chunk() == 512,
            "pass compute reopens after an indeterminate remap with zero reported pages: " + err);
    }
    const auto m1_warm = run_mode("moe_nvfp4=1", linear);
    check(std::get<0>(m1_warm) && std::get<1>(m1_warm) == 19 && std::get<2>(m1_warm) == 512 &&
              std::get<3>(m1_warm) == 1 && std::get<4>(m1_warm) == 0,
          "pass compute warm load (moe_nvfp4=1): matches cold load in 1 open with 0 timing passes (" +
              std::to_string(std::get<1>(m1_warm)) + " experts, " + std::to_string(std::get<2>(m1_warm)) +
              " rows, opens " + std::to_string(std::get<3>(m1_warm)) + ", timed passes " +
              std::to_string(std::get<4>(m1_warm)) + "): " + std::get<6>(m1_warm));

    // Tight VRAM boundary (8 MiB slack) with 40 MiB of persistent driver/module VRAM consumed on the first prefill
    // pass (simulating lazy CUDA kernel module loading): the cold load's workspace restoration must still
    // pick the exact same split and width as warm Load 2 (19 experts @ 512 rows, not 18).
    auto run_module_drop = [&](const std::string& bopt) {
      EngineOptions eo = setup(4096);
      eo.backend_options = bopt;
      g_link_rate_bytes_per_ms = 16e6;
      g_pass_ms = linear;
      g_pass_ms_mock = true;
      g_prefill_module_bytes = 40ull << 20;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      g_pass_ms_mock = false;
      g_pass_ms.clear();
      return std::tuple{loaded, int(g_used_experts) - 1, loaded ? e.prefill_chunk() : 0, g_open_calls, err};
    };
    const auto mod_cold = run_module_drop("moe_nvfp4=1,mod_drop=1");
    const auto mod_warm = run_module_drop("moe_nvfp4=1,mod_drop=1");
    check(std::get<0>(mod_cold) && std::get<1>(mod_cold) == 19 && std::get<2>(mod_cold) == 512 &&
              std::get<3>(mod_cold) == 1,
          "pass compute cold load with 40 MiB lazy module drop: keeps 19 experts @ 512 rows (" +
              std::to_string(std::get<1>(mod_cold)) + " experts, " + std::to_string(std::get<2>(mod_cold)) +
              " rows, opens " + std::to_string(std::get<3>(mod_cold)) + "): " + std::get<4>(mod_cold));
    check(std::get<0>(mod_warm) && std::get<1>(mod_warm) == std::get<1>(mod_cold) &&
              std::get<2>(mod_warm) == std::get<2>(mod_cold) && std::get<3>(mod_warm) == 1,
          "pass compute warm load after 40 MiB lazy module drop: matches cold load (" +
              std::to_string(std::get<1>(mod_warm)) + " experts, " + std::to_string(std::get<2>(mod_warm)) +
              " rows, opens " + std::to_string(std::get<3>(mod_warm)) + "): " + std::get<4>(mod_warm));

    // Persistent VRAM charged during open()/lower_and_time() (40 MiB, paid by both Load 1 and Load 2 before
    // plan_memory()) must only be credited pre-open, NOT in plan_memory(): otherwise cold Load 1 over-credits
    // 40 MiB and stays at 19@512 while warm Load 2 steps down via retry_prefill to 19@256.
    auto run_open_drop = [&](const std::string& bopt) {
      EngineOptions eo = setup(4096);
      eo.backend_options = bopt;
      g_link_rate_bytes_per_ms = 16e6;
      g_pass_ms = linear;
      g_pass_ms_mock = true;
      g_external_alloc_on_open = 40ull << 20;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      g_pass_ms_mock = false;
      g_pass_ms.clear();
      return std::tuple{loaded, int(g_used_experts) - 1, loaded ? e.prefill_chunk() : 0, g_open_calls, err};
    };
    const auto open_cold = run_open_drop("moe_nvfp4=1,open_drop=1");
    const auto open_warm = run_open_drop("moe_nvfp4=1,open_drop=1");
    check(std::get<0>(open_cold) && std::get<1>(open_cold) == 19 && std::get<2>(open_cold) == 256 &&
              std::get<3>(open_cold) == 2 && std::get<0>(open_warm) && std::get<1>(open_warm) == 19 &&
              std::get<2>(open_warm) == 256 && std::get<3>(open_warm) == 2,
          "pass compute open/lower persistent 40 MiB drop: cold Load 1 does not over-credit plan_memory and matches "
          "warm Load 2 (cold " +
              std::to_string(std::get<1>(open_cold)) + "@" + std::to_string(std::get<2>(open_cold)) + " opens=" +
              std::to_string(std::get<3>(open_cold)) + ", warm " + std::to_string(std::get<1>(open_warm)) + "@" +
              std::to_string(std::get<2>(open_warm)) + " opens=" + std::to_string(std::get<3>(open_warm)) + "): " +
              std::get<4>(open_cold));

    // strata_profile=nocache suppresses pass-compute disk cache reads/writes while still measuring fresh.
    const std::string nocache_dir = (std::filesystem::temp_directory_path() / "flyx-pass-compute-nocache").string();
    std::filesystem::remove_all(nocache_dir, ec);
#if defined(_WIN32)
    _putenv_s(env::kStrataProfileDir, nocache_dir.c_str());
#else
    setenv(env::kStrataProfileDir, nocache_dir.c_str(), 1);
#endif
    const auto nc1 = run_mode("moe_nvfp4=2,strata_profile=nocache", nonlinear);
    const auto nc2 = run_mode("moe_nvfp4=2,strata_profile=nocache", nonlinear);
    const bool nocache_created = std::filesystem::exists(nocache_dir, ec);
    check(std::get<0>(nc1) && std::get<1>(nc1) == 17 && std::get<2>(nc1) == 1024 && std::get<3>(nc1) == 2 &&
              std::get<0>(nc2) && std::get<1>(nc2) == 17 && std::get<2>(nc2) == 1024 && std::get<3>(nc2) == 2 &&
              !nocache_created,
          "pass compute with strata_profile=nocache: measures fresh both loads without creating cache dir");
    std::filesystem::remove_all(nocache_dir, ec);

    auto list_pc_files = [](const std::string& d) {
      std::vector<std::filesystem::path> out;
      std::error_code lec;
      if (!std::filesystem::exists(d, lec)) return out;
      for (const auto& entry : std::filesystem::directory_iterator(d, lec)) {
        const std::string fn = entry.path().filename().string();
        if (fn.rfind("pass-compute-", 0) == 0 && fn.size() > 4 && fn.substr(fn.size() - 4) == ".txt")
          out.push_back(entry.path());
      }
      return out;
    };

    // A failed wide pass still restores the clean link-only pick (19@512) without publishing a partial cache.
    {
      const std::string fail_dir = (std::filesystem::temp_directory_path() / "flyx-pass-compute-fail").string();
      std::filesystem::remove_all(fail_dir, ec);
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, fail_dir.c_str());
#else
      setenv(env::kStrataProfileDir, fail_dir.c_str(), 1);
#endif
      EngineOptions eo = setup(4096);
      eo.backend_options = "moe_nvfp4=2";
      g_link_rate_bytes_per_ms = 16e6;
      g_pass_ms = nonlinear;
      g_pass_ms_mock = true;
      g_prefill_fail_rows = 1024;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      g_pass_ms_mock = false;
      g_pass_ms.clear();
      g_prefill_fail_rows = 0;
      const auto pc_files = list_pc_files(fail_dir);
      check(loaded && int(g_used_experts) - 1 == 19 && e.prefill_chunk() == 512 && g_open_calls == 1 &&
                pc_files.empty(),
            "partial C(rows) probe restores the open's workspace and writes no cache (" +
                std::to_string(int(g_used_experts) - 1) + " experts, " + std::to_string(e.prefill_chunk()) +
                " rows, opens " + std::to_string(g_open_calls) + ", files " + std::to_string(pc_files.size()) +
                "): " + err);
      std::filesystem::remove_all(fail_dir, ec);
    }

    // Item 4: (a) Cross-split cache isolation via offload bucket: two offload regimes (20/32 vs 4/32 experts) write
    // distinct pass-compute-*.txt files so one split never poisons another. (b) Frankencurve rejection: a pre-seeded
    // partial file (missing 512 & 1024) re-measures ALL widths atomically rather than keeping the stale 256-row value.
    {
      const std::string iso_dir = (std::filesystem::temp_directory_path() / "flyx-pass-compute-iso").string();
      std::filesystem::remove_all(iso_dir, ec);
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, iso_dir.c_str());
#else
      setenv(env::kStrataProfileDir, iso_dir.c_str(), 1);
#endif
      auto run_split = [&](int target_exp, const std::vector<std::pair<int, int>>& curve) {
        EngineOptions eo = setup(4096);
        eo.backend_options = "moe_nvfp4=2";
        g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes +
                      uint64_t(target_exp) * g_expert_bytes + g_session_bytes + 256 * g_ws_per_row + (8ull << 20);
        g_link_rate_bytes_per_ms = 16e6;
        g_pass_ms = curve;
        g_pass_ms_mock = true;
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        g_pass_ms_mock = false;
        g_pass_ms.clear();
        int timed = 0;
        for (const int n : g_pass_rows)
          if (n >= 256) ++timed;
        return std::tuple{loaded, int(g_used_experts) - 1, loaded ? e.prefill_chunk() : 0, g_open_calls, timed, err};
      };
      const auto b1 = run_split(20, nonlinear);  // 20/32 offloaded=12 -> bucket 3
      const auto files_after_b1 = list_pc_files(iso_dir);
      const auto b2 = run_split(4, linear);  // 4/32 offloaded=28 -> bucket 7
      const auto files_after_b2 = list_pc_files(iso_dir);
      check(std::get<0>(b1) && std::get<0>(b2) && files_after_b1.size() == 1 && files_after_b2.size() == 2 &&
                std::get<4>(b2) >= 9,
            "distinct offload buckets isolate pass-compute caches (files " + std::to_string(files_after_b1.size()) +
                " -> " + std::to_string(files_after_b2.size()) + ", b2 timed " + std::to_string(std::get<4>(b2)) +
                "): " + std::get<5>(b2));
      // Seed partial (Frankencurve) content into b1's exact key file: only "256 500" (missing 512 and 1024).
      if (!files_after_b1.empty()) {
        std::string key_line;
        {
          std::ifstream in(files_after_b1[0]);
          std::getline(in, key_line);
        }
        {
          std::ofstream out(files_after_b1[0], std::ios::trunc);
          out << key_line << "\n256 500\n";
        }
        // Re-run b1 with the LINEAR curve: if the stale 256=500 point were kept (Frankencurve), 256 would look huge
        // and force 17@1024; atomic full re-measurement overwrites 256 too and keeps 19@512!
        const auto frank = run_split(20, linear);
        std::string rewritten;
        {
          std::ifstream in(files_after_b1[0]);
          rewritten.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        }
        check(std::get<0>(frank) && std::get<1>(frank) == 19 && std::get<2>(frank) == 512 &&
                  std::get<4>(frank) >= 9 && rewritten.find("256 500") == std::string::npos &&
                  rewritten.find("\n1024 ") != std::string::npos,
              "partial cached pass-compute file re-measures all widths atomically (no Frankencurve: " +
                  std::to_string(std::get<1>(frank)) + "@" + std::to_string(std::get<2>(frank)) + ", timed " +
                  std::to_string(std::get<4>(frank)) + "): " + std::get<5>(frank));
      }
      std::filesystem::remove_all(iso_dir, ec);
    }

    // Item 5a: Temporary per-sequence allocation during prefill (64 MiB freed by seq_free) must NOT inflate
    // measure_vram_paid_ during cold refit (cold Load 1 must match warm Load 2 at 19@256 under 40 MiB open drop).
    {
      const std::string seq_dir = (std::filesystem::temp_directory_path() / "flyx-pass-compute-seqalloc").string();
      std::filesystem::remove_all(seq_dir, ec);
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, seq_dir.c_str());
#else
      setenv(env::kStrataProfileDir, seq_dir.c_str(), 1);
#endif
      auto run_seq_alloc = [&]() {
        EngineOptions eo = setup(4096);
        eo.backend_options = "moe_nvfp4=1,seq_alloc=1";
        g_link_rate_bytes_per_ms = 16e6;
        g_pass_ms = linear;
        g_pass_ms_mock = true;
        g_external_alloc_on_open = 40ull << 20;
        g_seq_alloc_on_prefill = 64ull << 20;
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        g_pass_ms_mock = false;
        g_pass_ms.clear();
        return std::tuple{loaded, int(g_used_experts) - 1, loaded ? e.prefill_chunk() : 0, g_open_calls, err};
      };
      const auto sa_cold = run_seq_alloc();
      const auto sa_warm = run_seq_alloc();
      check(std::get<0>(sa_cold) && std::get<0>(sa_warm) && std::get<1>(sa_cold) == std::get<1>(sa_warm) &&
                std::get<2>(sa_cold) == std::get<2>(sa_warm) && std::get<1>(sa_cold) == 19 &&
                std::get<2>(sa_cold) == 256,
            "temporary per-sequence prefill allocation does not over-credit refit VRAM (cold " +
                std::to_string(std::get<1>(sa_cold)) + "@" + std::to_string(std::get<2>(sa_cold)) + ", warm " +
                std::to_string(std::get<1>(sa_warm)) + "@" + std::to_string(std::get<2>(sa_warm)) + "): " +
                std::get<4>(sa_cold));
      std::filesystem::remove_all(seq_dir, ec);
    }

    // Item 6: Malformed pass-compute cache files, strata_profile=off / FLYX_STRATA_PROFILE_DIR=off, and noisy probes
    // (> 25% spread between samples suppresses disk write while still completing load).
    {
      const std::string val_dir = (std::filesystem::temp_directory_path() / "flyx-pass-compute-val").string();
      std::filesystem::remove_all(val_dir, ec);
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, val_dir.c_str());
#else
      setenv(env::kStrataProfileDir, val_dir.c_str(), 1);
#endif
      // Seed one valid cache file to obtain its exact key and path.
      const auto seed = run_mode("moe_nvfp4=1", linear);
      const auto seed_files = list_pc_files(val_dir);
      check(std::get<0>(seed) && seed_files.size() == 1, "seed pass-compute file for malformed-cache tests");
      if (!seed_files.empty()) {
        std::string key_line;
        {
          std::ifstream in(seed_files[0]);
          std::getline(in, key_line);
        }
        std::string many_pts;
        for (int i = 1; i <= 33; ++i) many_pts += std::to_string(i * 16) + " 10\n";
        std::string huge_pad(70 * 1024, ' ');
        const std::vector<std::pair<std::string, std::string>> bad_payloads = {
            {"trailing garbage", "256 10 garbage\n512 20\n1024 40\n"},
            {"truncated line", "256\n512 20\n1024 40\n"},
            {"duplicate rows", "256 10\n256 20\n512 30\n1024 40\n"},
            {"negative ms", "256 -5\n512 20\n1024 40\n"},
            {"NaN ms", "256 NaN\n512 20\n1024 40\n"},
            {"huge ms", "256 900000\n512 20\n1024 40\n"},
            {"too many points", many_pts},
            {"oversized file", "256 10\n512 20\n1024 40\n" + huge_pad + "\n"},
        };
        for (const auto& [label, body] : bad_payloads) {
          {
            std::ofstream out(seed_files[0], std::ios::trunc | std::ios::binary);
            out << key_line << "\n" << body;
          }
          const auto r = run_mode("moe_nvfp4=1", linear);
          check(std::get<0>(r) && std::get<3>(r) == 1 && std::get<4>(r) >= 9,
                "malformed pass-compute cache (" + label + ") rejected and re-measured (opens " +
                    std::to_string(std::get<3>(r)) + ", timed " + std::to_string(std::get<4>(r)) + "): " +
                    std::get<6>(r));
        }
        // strata_profile=off ignores the warm file (measures fresh) and leaves disk untouched.
        const auto off_res = run_mode("moe_nvfp4=1,strata_profile=off", linear);
        check(std::get<0>(off_res) && std::get<3>(off_res) == 1 && std::get<4>(off_res) >= 9,
              "pass compute with strata_profile=off ignores warm cache and measures fresh (opens " +
                  std::to_string(std::get<3>(off_res)) + ", timed " + std::to_string(std::get<4>(off_res)) + ")");
      }
      // FLYX_STRATA_PROFILE_DIR=off disables cache reads and writes.
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, "off");
#else
      setenv(env::kStrataProfileDir, "off", 1);
#endif
      const auto env_off = run_mode("moe_nvfp4=1", linear);
      check(std::get<0>(env_off) && std::get<3>(env_off) == 1 && std::get<4>(env_off) >= 9,
            "pass compute with FLYX_STRATA_PROFILE_DIR=off measures fresh without disk cache");

      // Noisy probe (> 25% spread between samples): still decides load, writes ZERO pass-compute-*.txt files.
      const std::string noisy_dir = (std::filesystem::temp_directory_path() / "flyx-pass-compute-noisy").string();
      std::filesystem::remove_all(noisy_dir, ec);
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, noisy_dir.c_str());
#else
      setenv(env::kStrataProfileDir, noisy_dir.c_str(), 1);
#endif
      {
        EngineOptions eo = setup(4096);
        eo.backend_options = "moe_nvfp4=2";
        g_link_rate_bytes_per_ms = 16e6;
        g_pass_ms_mock = true;
        // Per width: warmup (1 ms), sample 1 (10 ms), sample 2 (40 ms), tie-breaker (80 ms) -> two fastest disagree >25%.
        std::map<int, int> per_width_calls;
        g_pass_ms_fn = [per_width_calls](int rows, int) mutable {
          const int c = per_width_calls[rows]++;
          return c == 0 ? 1 : c == 1 ? 10 : c == 2 ? 40 : 80;
        };
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        g_pass_ms_mock = false;
        g_pass_ms_fn = nullptr;
        const auto noisy_files = list_pc_files(noisy_dir);
        check(loaded && g_open_calls == 2 && noisy_files.empty(),
              "noisy C(rows) probe (> 25% spread) suppresses disk cache write (opens " +
                  std::to_string(g_open_calls) + ", files " + std::to_string(noisy_files.size()) + "): " + err);
      }
      std::filesystem::remove_all(noisy_dir, ec);
      std::filesystem::remove_all(val_dir, ec);
    }

    // PR #129 re-review Item B3: observe_prefill_compute must skip observation when per-request plans moved live
    // expert residency away from pass_compute_experts_, and resume once residency returns.
    {
      const std::string res_dir = (std::filesystem::temp_directory_path() / "flyx-pc-residency-test").string();
      std::filesystem::remove_all(res_dir, ec);
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, res_dir.c_str());
#else
      setenv(env::kStrataProfileDir, res_dir.c_str(), 1);
#endif
      {
        EngineOptions eo = setup(4096);
        eo.backend_options = "moe_nvfp4=2";
        g_link_rate_bytes_per_ms = 16e6;
        g_pass_ms = {{256, 80}, {512, 85}, {1024, 90}};
        g_pass_ms_mock = true;
        Engine seed_e;
        err.clear();
        check(seed_e.load(model, eo, &err), "residency-guard seed load: " + err);
        g_pass_ms_mock = false;
        g_pass_ms.clear();
      }
      const auto rfiles = list_pc_files(res_dir);
      check(rfiles.size() == 1, "residency-guard seeded 1 pass-compute file");
      if (!rfiles.empty()) {
        std::string key_line;
        {
          std::ifstream in(rfiles[0]);
          std::getline(in, key_line);
        }
        {
          std::ofstream out(rfiles[0], std::ios::trunc);
          out << key_line << "\n256 20000\n512 25000\n1024 30000\n";
        }
        EngineOptions eo = setup(4096);
        eo.backend_options = "moe_nvfp4=2";
        g_link_rate_bytes_per_ms = 16e6;
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        const int load_exp = loaded ? e.plan_facts(e.full_session()).experts : -1;
        check(loaded && e.plan_dynamic() && load_exp > 1,
              "residency-guard warm load enables dyn_ (experts=" + std::to_string(load_exp) + "): " + err);
        if (loaded && e.plan_dynamic() && load_exp > 1) {
          auto move_to = [&](int target_exp, const char* why) {
            Session mover(&e);
            std::string merr;
            if (!mover.init(&merr)) return false;
            Engine::PlanQuery q;
            q.prompt = 24;
            q.expected_length = 32;
            Engine::PlanEstimate est = e.plan_estimate(q, mover.plan());
            est.experts = target_exp;
            est.request_ms = 1e300;
            Engine::PlanChange mc;
            e.plan_move(mover, est, {}, why, &mc);
            return true;
          };
          check(move_to(load_exp - 1, "test: move residency down"), "residency-guard mover session init (down)");
          const int moved_exp = e.plan_facts(e.full_session()).experts;
          check(moved_exp == load_exp - 1,
                "residency-guard moved dyn_.experts away from load (" + std::to_string(moved_exp) + " vs " +
                    std::to_string(load_exp) + ")");
          std::string run_err;
          auto run_clean = [&](int len) {
            Session s(&e);
            if (!s.init(&run_err)) return false;
            GenerateRequest rq;
            rq.prompt.assign(size_t(len), 1);
            rq.max_new_tokens = 1;
            rq.sampling.temperature = 0;
            GenerateResult res;
            return generate(s, rq, {}, &res, &run_err) == 0;
          };
          const int prompt_len = e.prefill_chunk();
          g_pass_ms = {{prompt_len, 5}};
          g_pass_ms_mock = true;
          bool ok_moved = true;
          for (int i = 0; i < 4; ++i) ok_moved = ok_moved && run_clean(prompt_len);
          check(ok_moved && std::filesystem::exists(rfiles[0], ec),
                "observe_prefill_compute skips invalidation while dyn_.experts != pass_compute_experts_ (ok=" +
                    std::to_string(ok_moved) + ", exists=" + std::to_string(std::filesystem::exists(rfiles[0], ec)) +
                    ", err=" + run_err + ")");
          check(move_to(load_exp, "test: move residency back"), "residency-guard mover session init (back)");
          check(e.plan_facts(e.full_session()).experts == load_exp, "residency-guard restored dyn_.experts to load");
          bool ok_back = true;
          for (int i = 0; i < 3; ++i) ok_back = ok_back && run_clean(prompt_len);
          g_pass_ms_mock = false;
          g_pass_ms.clear();
          check(ok_back && !std::filesystem::exists(rfiles[0], ec),
                "observe_prefill_compute resumes invalidation once dyn_.experts returns to load split (ok=" +
                    std::to_string(ok_back) + ", exists=" + std::to_string(std::filesystem::exists(rfiles[0], ec)) +
                    ", err=" + run_err + ")");
        }
      }
      std::filesystem::remove_all(res_dir, ec);
    }

    delegated->link_rate = nullptr;
    delegated->set_expert_residency = nullptr;
#if defined(_WIN32)
    _putenv_s(env::kStrataProfileDir, saved_dir.c_str());
#else
    if (saved_dir.empty()) unsetenv(env::kStrataProfileDir);
    else setenv(env::kStrataProfileDir, saved_dir.c_str(), 1);
#endif
    std::filesystem::remove_all(dir, ec);
  }

  // Layer-major widening (prefill_rows_like) must preserve the pre-widening round-tail grid (prefill_base):
  // drafter tap buffers make prefill_rows_like() return a narrower width for DSpark/DFlash2 than for plain
  // (e.g., 585 vs 633 from a 256-row base). Keeping unmerged_chunk_ == 256 lets Generation::fresh_passes() /
  // Session::first_long_pass() split a 590-token prompt as {590} vs {573, 17} (both > FLYX_MAX_ROWS, no 5-row
  // round tail) while a 260-token prompt keeps {256, 4} on both loads (Gate 4 / Class K).
  {
    delegated->prefill_rows_like = hook_prefill_rows_like;
    auto fmt_passes = [](const std::vector<int>& ps) {
      std::string s = "{";
      for (size_t i = 0; i < ps.size(); ++i) s += (i ? "," : "") + std::to_string(ps[i]);
      return s + "}";
    };
    auto run_lm = [&](int base_chunk, int widened_rows, int prompt_len) {
      EngineOptions eo = setup(4096);
      eo.prefill_chunk = base_chunk;
      g_prefill_rows_like = widened_rows;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      const int base = loaded ? e.prefill_base() : 0;
      const int chunk = loaded ? e.prefill_chunk() : 0;
      const int grid_end = loaded ? e.prefill_end(0, prompt_len, prompt_len) : 0;
      g_pass_rows.clear();
      const std::vector<int32_t> toks = loaded ? tokens(e, prompt_len) : std::vector<int32_t>{};
      const std::vector<int> passes = g_pass_rows;
      return std::tuple{loaded, base, chunk, grid_end, passes, toks, err};
    };
    const auto plain_590 = run_lm(256, 633, 590);
    const auto draft_590 = run_lm(256, 585, 590);
    check(std::get<0>(plain_590) && std::get<1>(plain_590) == 256 && std::get<2>(plain_590) == 633 &&
              std::get<3>(plain_590) == 590 && std::get<4>(plain_590) == (std::vector<int>{590}),
          "layer-major widening (plain 256->633): keeps prefill_base=256 and runs 590 tokens in {590} (base=" +
              std::to_string(std::get<1>(plain_590)) + ", chunk=" + std::to_string(std::get<2>(plain_590)) +
              ", passes=" + fmt_passes(std::get<4>(plain_590)) + "): " + std::get<6>(plain_590));
    check(std::get<0>(draft_590) && std::get<1>(draft_590) == 256 && std::get<2>(draft_590) == 585 &&
              std::get<3>(draft_590) == 512 && std::get<4>(draft_590) == (std::vector<int>{573, 17}),
          "layer-major widening (draft 256->585): keeps prefill_base=256 and splits 590 as {573, 17} without a round "
          "tail (base=" +
              std::to_string(std::get<1>(draft_590)) + ", chunk=" + std::to_string(std::get<2>(draft_590)) +
              ", end=" + std::to_string(std::get<3>(draft_590)) + ", passes=" + fmt_passes(std::get<4>(draft_590)) +
              "): " + std::get<6>(draft_590));
    check(!std::get<5>(plain_590).empty() && std::get<5>(plain_590) == std::get<5>(draft_590),
          "layer-major widening: 590-token prompt produces identical tokens for 633 vs 585 widened widths");

    const auto plain_260 = run_lm(256, 633, 260);
    const auto draft_260 = run_lm(256, 585, 260);
    check(std::get<0>(plain_260) && std::get<0>(draft_260) &&
              std::get<4>(plain_260) == (std::vector<int>{256, 4}) &&
              std::get<4>(draft_260) == (std::vector<int>{256, 4}),
          "layer-major widening: 260-token prompt preserves the {256, 4} round tail on both 633 and 585 loads");

    // When widen_prefill() already widened the base (1024 -> 2048), layer_major_passes() (2048 -> 4096) must
    // preserve the original unmerged base (1024), not replace it with 2048 or 4096.
    {
      EngineOptions eo = setup(4096);
      eo.elastic_load = false;
      eo.gpu_experts = 17;
      g_free_vram += 512ull << 20;  // spare room for widen_prefill (1024 -> 2048) after reserving default sessions
      g_prefill_rows_like = 0;
      Engine e_plain;
      err.clear();
      const bool plain_ok = e_plain.load(model, eo, &err);
      const int plain_base = plain_ok ? e_plain.prefill_base() : 0;
      const int plain_wide = plain_ok ? e_plain.prefill_chunk() : 0;

      g_prefill_rows_like = 4096;
      Engine e_lm;
      err.clear();
      const bool lm_ok = e_lm.load(model, eo, &err);
      check(plain_ok && plain_base == 1024 && plain_wide > plain_base && lm_ok && e_lm.prefill_base() == 1024 &&
                e_lm.prefill_chunk() == 4096,
            "layer-major widening after widen_prefill keeps original prefill_base=1024 (widen=" +
                std::to_string(plain_base) + "->" + std::to_string(plain_wide) + ", lm=" +
                std::to_string(lm_ok ? e_lm.prefill_base() : 0) + "->" +
                std::to_string(lm_ok ? e_lm.prefill_chunk() : 0) + "): " + err);
    }

    // Round-only base chunks (<= FLYX_MAX_ROWS) must never be widened by layer_major_passes().
    {
      EngineOptions eo = setup(4096);
      eo.prefill_chunk = 8;
      g_prefill_rows_like = 64;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      check(loaded && e.prefill_base() == 8 && e.prefill_chunk() == 8,
            "layer-major widening skips <= FLYX_MAX_ROWS base chunks (base=" +
                std::to_string(loaded ? e.prefill_base() : 0) + ", chunk=" +
                std::to_string(loaded ? e.prefill_chunk() : 0) + "): " + err);
    }
    delegated->prefill_rows_like = nullptr;
    g_prefill_rows_like = 0;
  }
}

// Per-request plans (core/exec/request_plans.cpp) on a tiny MoE model (4 experts a layer of 256 MB each, mapped): three
// of them and the session's first 1,024 positions on the GPU at load.  A long prompt's rounds read the rest of
// its exact K/V over the link, so it moves to fewer experts and its K/V on the GPU; a follow-up stays there; the
// tokens are the load's plan's throughout.  Another generation under way, or the options that give the placement,
// keep the load's plan.
void request_plans_setup() {
  reset_hooks();
  g_expert_caps = g_mapped_experts = g_split_memory = true;
  g_strata = true;  // seq_size reports the device's part of a layout (exact attention: no copy)
  g_model_experts = 4;
  g_target_bytes = 1ull << 30;
  g_expert_bytes = 256ull << 20;  // two experts a layer less: 1,024 positions more on the GPU
  // 512 KB of K/V a position: a whole session (2 GB) fits at no split, as a long context's on a real model
  g_seq_per_ctx_bytes = 512ull << 10;
  g_kv_row_bytes = 512ull << 10;
  g_total_vram = 16ull << 30;
  // the weights, the runtime and 1,024 positions of the session's K/V beside its own 64 MB
  g_free_vram = g_target_bytes + 4 * g_expert_bytes + (512ull << 20) + (64ull << 20) + 1024 * g_seq_per_ctx_bytes +
                (16ull << 20) + plan::device_reserve(g_total_vram, os::gpu_memory_paged());
  // and an open that finds room for three experts a layer: one mapped to host pages, so the residency moves (a load
  // keeping every expert maps none, as the CUDA backend's)
  g_allocator_experts = 3;
}

EngineOptions request_plans_options(const std::string& backend_options) {
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 4096;
  eo.prefill_chunk = 256;
  eo.kv_method = "exact";
  eo.kv_ram = 32ll << 30;  // the host's K/V and offloaded weights: a fixed budget, not what the machine has free now
  eo.speculative = false;
  eo.backend_options = backend_options;
  eo.verbose = std::getenv("FLYX_TEST_VERBOSE") != nullptr;
  return eo;
}

void qsa_placement(const std::string& model, flyx_backend_api& delegated) {
  // Both explicit modes price QSA when the user forces it on with nominally full device positions.
  std::string err;
  for (const int stage : {0, 1}) {
    EngineOptions eo = pass_width_setup(32768);
    eo.backend_options = "qsa_host=1,qsa_stage=" + std::to_string(stage);
    eo.verbose = true;
    g_qsa_host_row = 4096;
    static std::string pricing;
    pricing.clear();
    log::set_sink([](log::Level, std::string_view msg) {
      if (msg.starts_with("flyx: prefill passes priced against resident experts")) pricing = msg;
    });
    delegated.qsa_fetch_rate = [](const flyx_model_desc*, const flyx_open_options*, double* rate) {
      *rate = 250000.0;
      return 0;
    };
    Engine e;
    const bool loaded = e.load(model, eo, &err);
    delegated.qsa_fetch_rate = nullptr;
    log::set_sink(nullptr);
    check(loaded && e.kv_layout().device_positions >= eo.max_ctx &&
              (stage ? pricing.find("rows +qsa_stage") != std::string::npos &&
                           pricing.find("rows +qsa_stage 0 ms") == std::string::npos
                     : pricing.find("unstaged QSA fetch 0.25 GB/s measured") != std::string::npos),
          "full device positions price forced hosted QSA with qsa_stage=" + std::to_string(stage) + ": " + pricing);
  }

  // The mock draft upload consumes the slack that kept all positions resident for the plain target.
  reset_hooks();
  g_strata = true;
  g_target_bytes = 1ull << 30;
  g_qsa_host_row = 144;
  g_seq_per_ctx_bytes = g_kv_row_bytes = 512ull << 10;
  g_ws_per_row = 1ull << 20;
  g_total_vram = 16ull << 30;
  g_free_vram = g_target_bytes + (2ull << 30) + (224ull << 20) +
                plan::device_reserve(g_total_vram, os::gpu_memory_paged());
  auto opt = request_plans_options("");
  opt.kv = FLYX_KV_16;
  opt.prefill_chunk = 32;
  opt.ctx_given = true;
  opt.drafter = "none";
  opt.plan_switch = "off";
  {
    Engine plain;
    const bool ok = plain.load(model, opt, &err);
    check(ok && plain.kv_layout().device_positions >= opt.max_ctx, "QSA target alone fits all of its K/V: " + err);
  }
  {
    Engine drafted;
    opt.speculative = true;
    opt.drafter = "mtp";
    const bool ok = drafted.load(model, opt, &err);
    check(ok && drafted.model().drafters() > 0 && drafted.kv_layout().device_positions < opt.max_ctx &&
              interfaces::backend_opt_get(g_opaque_options, "qsa_host_store") == "exact",
          "QSA: fitting the draft weights keeps plain decoding's exact arithmetic when positions move to the host: " +
              err);
  }

  {
    static bool wide_round = false;
    delegated.open = [](const flyx_model_desc* d, const flyx_open_options* o, flyx_bmodel** m) {
      wide_round = false;
      return hook_open(d, o, m);
    };
    delegated.lower = [](flyx_bmodel* m, const flyx_program* p, flyx_plan** out) {
      // Plain loads also attempt given-tree plans. Charge the gather workspace only to lookup's chain plans.
      for (int i = 0; i < p->n_nodes; ++i)
        if (p->nodes[i].kind == FLYX_NODE_GIVEN && p->nodes[i].arg1 != FLYX_GIVEN_TREE) wide_round = true;
      return hook_lower(m, p, out);
    };
    g_extra_fn = [](int, bool, bool) -> uint64_t { return wide_round ? 300ull << 20 : 0; };
    opt.drafter = "none";
    opt.speculative = opt.lookup = opt.lookup_given = true;
    Engine lookup;
    const bool ok = lookup.load(model, opt, &err);
    delegated.open = hook_open;
    delegated.lower = hook_lower;
    check(ok && !lookup.lookup_widths().empty() && lookup.kv_layout().device_positions < opt.max_ctx &&
              interfaces::backend_opt_get(g_opaque_options, "qsa_host_store") == "exact",
          "QSA: lookup-only gather buffers can move the K/V boundary while preserving plain decoding's exact bits (" +
              std::to_string(lookup.lookup_widths().size()) + " lookup widths, " +
              std::to_string(lookup.kv_layout().device_positions) + " device positions, backend options '" +
              g_opaque_options + "'): " + err);
  }

  for (const bool miss_first : {false, true}) {
    request_plans_setup();
    g_expert_bytes = 1ull << 30;
    g_free_vram += 3ull << 30;
    g_qsa_host_row = 144;
    delegated.set_expert_residency = hook_set_residency;
    opt = request_plans_options("");
    opt.kv = FLYX_KV_16;
    opt.drafter = "none";
    static bool miss;
    miss = miss_first;
    delegated.estimate_load = [](const flyx_model_desc* d, const flyx_open_options* o, uint64_t free, uint64_t total,
                                flyx_load_estimate* e) {
      if (std::exchange(miss, false)) return -1;
      return hook_estimate_load(d, o, free, total, e);
    };
    Engine e;
    const bool loaded = e.load(model, opt, &err);
    delegated.set_expert_residency = nullptr;
    delegated.estimate_load = hook_estimate_load;
    check(loaded && e.plan_dynamic() && e.kv_layout().device_positions < opt.max_ctx,
          "QSA: start the request planner with a partially hosted layout: " + err);
    if (loaded && e.plan_dynamic())
      check(!e.plan_fits(e.full_session(), 0, e.prefill_chunk()),
            std::string("QSA: request placement preserves rounded K/V") + (miss_first ? " after the first estimate fails" : ""));
    if (loaded && miss_first) {
      const int device = e.kv_layout().device_positions;
      check(device > 1024 && e.plan_for_capacity(1024).layout.max_ctx == opt.max_ctx,
            "QSA: shortening keeps the rounded host store after the first estimate fails");
    }
  }

  for (const auto mode : {std::string_view("forced"), std::string_view("pool only"), std::string_view("auto"),
                          std::string_view("sparse copy"), std::string_view("padded"), std::string_view("kv cap")}) {
    const bool short_ctx = mode == "sparse copy" || mode == "padded";
    const os::ScopedHostMemoryForTest warm_host([mode] {
      os::HostMemory m;
      m.total = m.host_total = m.cgroup_limit = 32ull << 30;
      const uint64_t ordinary_room = (mode == "forced" || mode == "kv cap" ? 2ull << 30 : 0) + (4ull << 20);
      m.available = m.cgroup_available = m.cgroup_non_file_available = ordinary_room;
      if (mode == "sparse copy") m.available = m.cgroup_available = m.cgroup_non_file_available = 8ull << 10;
      if (mode == "padded") m.available = m.cgroup_available = m.cgroup_non_file_available = 72ull << 10;
      m.host_available = m.cgroup_pinnable_available = 12ull << 30;
      m.cgroup_current = 29ull << 30;
      m.cgroup_kernel = m.cgroup_kernel_reclaimable = 9ull << 30;
      m.cgroup_v2 = true;
      return m;
    });
    request_plans_setup();
    g_allocator_experts = -1;
    g_expert_bytes = 2ull << 30;
    g_pinned_only_offload = mode == "pool only" || short_ctx;
    g_seq_per_ctx_bytes = g_kv_row_bytes = 256ull << 10;
    g_qsa_host_row = 256;  // the exact store in the mock doubles the row
    g_free_vram = g_target_bytes + 4 * g_expert_bytes + (512ull << 20) + g_seq_fixed_bytes +
                  (mode == "auto" ? 10240 : 1024) * g_seq_per_ctx_bytes + (16ull << 20) +
                  plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    if (mode == "kv cap") g_seq_per_ctx_bytes = 0;  // isolate the pre-open QSA bill from simulated ordinary K/V
    opt = request_plans_options(mode == "auto" ? "qsa_host=auto,qsa_host_store=exact" :
                                               "qsa_host=1,qsa_host_store=exact");
    opt.kv = FLYX_KV_16;
    static bool found_split;
    found_split = false;
    if (mode == "sparse copy") {
      opt.backend_options = "qsa_host=0";
      opt.kv_method = "strata:2";
      opt.kv_copy_gpu = 0;
    }
    if (short_ctx || mode == "kv cap") {
      opt.verbose = true;
      log::set_sink([](log::Level, std::string_view msg) {
        found_split |= msg.starts_with("flyx: joint fit for the target:");
      });
    }
    opt.drafter = "none";
    opt.max_ctx = short_ctx ? 128 : 16384;
    opt.ctx_given = true;
    opt.kv_ram = mode == "kv cap" ? 64ll << 10 : -1;
    opt.ram_reserve = 0;
    opt.joint_fit = "on";
    opt.plan_switch = "off";
    static uint32_t first_open;
    first_open = UINT32_MAX;
    delegated.open = [](const flyx_model_desc* d, const flyx_open_options* o, flyx_bmodel** m) {
      if (!g_open_calls) first_open = o->gpu_experts_plus_one;
      return hook_open(d, o, m);
    };
    if (mode == "auto")
      delegated.estimate_load = [](const flyx_model_desc* d, const flyx_open_options* o, uint64_t free, uint64_t total,
                                  flyx_load_estimate* e) {
        const int rc = hook_estimate_load(d, o, free, total, e);
        if (!rc && e->offload_pageable_bytes) e->offload_pageable_bytes = 2ull << 20;
        return rc;
      };
    Engine e;
    const bool loaded = e.load(model, opt, &err);
    if (short_ctx || mode == "kv cap") log::set_sink(nullptr);
    delegated.open = hook_open;
    delegated.estimate_load = hook_estimate_load;
    const bool lowered = first_open > 0 && first_open < 5;
    check(loaded && (mode == "auto" ? lowered : !lowered) && found_split == (mode == "sparse copy"),
          "warm driver pool: " + std::string(mode == "auto" ? "a fully resident candidate needs no auto QSA arena"
                                            : mode == "sparse copy" ? "a sparse cache has no copy to charge"
                                            : mode == "padded" ? "the QSA arena needs room for the padded positions"
                                            : mode == "kv cap" ? "the pre-open joint split respects the session cap"
                                            : "the QSA arena must fit ordinary RAM beside the offload") +
              " (" + std::string(mode) + ", first cap " + std::to_string(first_open) + "): " + err);
  }
}

void qsa_drafter_arithmetic(const std::string& model, flyx_backend_api& delegated) {
  static bool opened_cpu_experts;
  static int opened_cold_path;
  static bool round_rows_crossover;
  static uint64_t live_pin_budget;
  delegated.open = [](const flyx_model_desc* d, const flyx_open_options* o, flyx_bmodel** m) {
    const int kept = o->gpu_experts_plus_one ? int(o->gpu_experts_plus_one - 1) : g_model_experts;
    const uint64_t cold = uint64_t(g_model_experts - kept) * g_expert_bytes;
    const uint64_t streamed = o->gpu_layers_plus_one
        ? uint64_t(g_model_dense_layers - int(o->gpu_layers_plus_one - 1)) * g_layer_bytes : 0;
    opened_cpu_experts = cold && (g_cpu_experts || (live_pin_budget && cold + streamed > live_pin_budget));
    opened_cold_path = !cold ? plan::kNoPath : opened_cpu_experts ? plan::kCpuPath : plan::kMapped;
    if (cold && round_rows_crossover) opened_cold_path = o->round_rows > 1 ? plan::kCpuPath : plan::kHybrid;
    return hook_open(d, o, m);
  };
  const auto old_apply = delegated.plan_apply;
  delegated.plan_apply = [](flyx_bmodel*, const flyx_cold_plan*, flyx_cold_state* state) {
    *state = {};
    state->path = opened_cold_path;
    state->expert_arithmetic = opened_cpu_experts ? FLYX_EXPERT_ARITHMETIC_SPLIT_DEPENDENT
                                                   : FLYX_EXPERT_ARITHMETIC_PLACEMENT_INVARIANT;
    return 0;
  };
  enum class Case { automatic_store, staging, exact_store, lookup, live_fallback, fixed_count, matching_cpu, crossover };
  for (const auto scenario : {Case::automatic_store, Case::staging, Case::exact_store, Case::lookup,
                             Case::live_fallback, Case::fixed_count, Case::matching_cpu, Case::crossover}) {
    const bool fixed_count = scenario == Case::fixed_count;
    const bool staging = scenario == Case::staging || fixed_count;
    const bool lookup = scenario == Case::lookup;
    const bool live_fallback = scenario == Case::live_fallback;
    const bool matching_cpu = scenario == Case::matching_cpu;
    round_rows_crossover = scenario == Case::crossover;
    auto eo = pass_width_setup(4096);
    g_model_experts = 8;
    g_expert_bytes = 256ull << 20;
    g_mtp_bytes = 64ull << 20;
    g_qsa_host_row = 4096;
    g_kv_row_bytes = 512ull << 10;
    g_cpu_experts = !(staging || live_fallback || matching_cpu || round_rows_crossover) || fixed_count;
    g_max_prefill_rows = staging ? 256 : 1024;
    eo.kv = FLYX_KV_16;
    eo.kv_gpu = 1024;
    eo.joint_fit = eo.plan_switch = "off";
    eo.backend_options = staging ? "qsa_host=1,expert_path=mapped" : "expert_path=cpu,qsa_stage=0";
    if (scenario == Case::exact_store || lookup) eo.backend_options += ",qsa_host_store=exact";
    if (live_fallback || matching_cpu) eo.backend_options = "expert_path=mapped,qsa_stage=0";
    if (round_rows_crossover) {
      eo.backend_options = "expert_path=auto,qsa_host_store=exact,qsa_stage=0";
      eo.width = 3;
      g_max_prefill_rows = 256;
      g_mtp_bytes = 160ull << 20;
    }
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes +
                  6 * g_expert_bytes + g_session_bytes + 256 * g_ws_per_row + (128ull << 20);
    live_pin_budget = 0;
    if (live_fallback) {
      // A different loaded model's pins are credited to the estimates. Its pins remain held during both opens.
      live_pin_budget = 2 * g_expert_bytes;
      g_expert_pin_budget = live_pin_budget + g_expert_bytes;
      g_pin_fallback_cpu = true;
      g_max_prefill_rows = 256;
      g_mtp_bytes = 160ull << 20;
    }
    if (lookup) g_est_gather_row = 12ull << 20;
    if (matching_cpu) {
      g_max_prefill_rows = 256;
      eo.gpu_experts = 6;
      g_expert_caps = g_layer_caps = g_pin_fallback_cpu = true;
      g_model_dense_layers = 2;
      g_layer_bytes = 128ull << 20;
      g_expert_pin_budget = 2 * g_expert_bytes + g_layer_bytes / 2;
      live_pin_budget = g_expert_pin_budget - g_layer_bytes;
      g_free_vram += 2 * g_layer_bytes;
      g_mtp_bytes = 160ull << 20;
    }
    if (staging) {
      g_expert_pin_budget = 2 * g_expert_bytes;
      live_pin_budget = g_expert_pin_budget;
      g_pin_fallback_cpu = true;
      delegated.estimate_load = [](const flyx_model_desc* d, const flyx_open_options* o, uint64_t free,
                                   uint64_t total, flyx_load_estimate* e) {
        const int rc = hook_estimate_load(d, o, free, total, e);
        if (!rc && interfaces::backend_opt_get(o->options, "qsa_stage") == "1") e->session_bytes += 96ull << 20;
        return rc;
      };
      delegated.qsa_fetch_rate = [](const flyx_model_desc*, const flyx_open_options*, double* rate) {
        *rate = 100000;
        return 0;
      };
    }
    if (fixed_count) eo.gpu_experts = 5;
    auto greedy = [&](Engine& engine) {
      const int split = g_used_experts ? int(g_used_experts - 1) : g_model_experts;
      g_mock_cpu_expert_token = opened_cpu_experts ? split + 1 : 0;
      auto result = tokens(engine);
      g_mock_cpu_expert_token = 0;
      return result;
    };
    std::string err;
    std::vector<int32_t> want;
    {
      Engine plain;
      if (plain.load(model, eo, &err)) want = greedy(plain);
      check(want.size() == 12 && g_used_experts == (fixed_count ? 6 : 7),
            "plain QSA decoding fits the expected split and emits tokens: " + err);
      if (round_rows_crossover)
        check(g_open_round_rows == 1 && opened_cold_path == plan::kHybrid, "the 1-row plain fit uses the hybrid path");
    }
    if (scenario == Case::staging) {
      g_free_vram -= g_mtp_bytes;  // plain now has the same staging headroom the drafted load will have
      Engine tight;
      const bool loaded = tight.load(model, eo, &err);
      check(loaded && g_used_experts == 6 && greedy(tight) != want,
            "plain QSA keeps its original staging and CPU-dot choice under tight room: " + err);
      g_free_vram += g_mtp_bytes;
    }
    eo.drafter = lookup ? "none" : "mtp";
    eo.lookup = lookup;
    eo.speculative = true;
    Engine drafted;
    const bool loaded = drafted.load(model, eo, &err);
    const auto actual = loaded ? greedy(drafted) : std::vector<int32_t>{};
    if (scenario == Case::staging) {
      check(loaded && drafted.model().drafters() > 0 && actual == want && g_used_experts == 7,
            "drafted QSA staging cannot trade mapped expert dots for CPU dots: " + err);
    } else if (fixed_count) {
      check(loaded && actual == want && g_used_experts == 6 &&
                interfaces::backend_opt_get(g_opaque_options, "qsa_stage") == "1",
            "an explicit CPU expert split can stage QSA at the same count: " + err);
    } else if (matching_cpu) {
      check(loaded && actual == want && g_used_experts == 7 && g_used_layers == 2,
            "both actual opens use CPU dots at six experts even if the plain estimate says mapped: " + err);
    } else if (round_rows_crossover) {
      check(loaded && actual == want && g_open_round_rows == 4 && opened_cold_path == plan::kCpuPath &&
                g_used_experts == 6 && interfaces::backend_opt_get(g_opaque_options, "expert_path") == "auto",
            "drafter-aware auto can use bit-identical CPU dots at four rows and a different split: " + err);
    } else {
      const char* path = live_fallback ? "after the live pin budget changes the cold path" :
                         lookup ? "with lookup alone" :
                         scenario == Case::exact_store ? "with an exact QSA store" : "with an automatic QSA store";
      check((loaded && (lookup || drafted.model().drafters() > 0) && actual == want) ||
                (!loaded && err.find("split plain decoding loads at") != std::string::npos),
            std::string("speculation preserves the plain QSA expert arithmetic ") + path + ": " + err);
    }
    delegated.estimate_load = hook_estimate_load;
    delegated.qsa_fetch_rate = nullptr;
  }
  round_rows_crossover = false;
  {
    request_plans_setup();
    g_cpu_experts = true;
    g_allocator_experts = -1;
    g_expert_bytes = 1ull << 30;
    g_mtp_bytes = 0;
    g_qsa_host_row = 256;
    g_seq_per_ctx_bytes = g_kv_row_bytes = 256ull << 10;
    g_free_vram = g_target_bytes + 4 * g_expert_bytes + (512ull << 20) + g_seq_fixed_bytes +
                  4096 * g_seq_per_ctx_bytes + (16ull << 20) +
                  plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    live_pin_budget = 0;
    auto eo = request_plans_options("expert_path=cpu,qsa_stage=0");
    eo.kv = FLYX_KV_16;
    eo.ctx_given = true;
    eo.max_ctx = 8192;
    eo.joint_fit = "on";
    eo.plan_switch = "off";
    eo.drafter = "none";
    std::string err;
    std::vector<int32_t> want;
    {
      Engine plain;
      if (plain.load(model, eo, &err)) {
        g_mock_cpu_expert_token = opened_cpu_experts ? int(g_used_experts) : 0;
        want = tokens(plain);
        g_mock_cpu_expert_token = 0;
      }
      check(want.size() == 12 && g_used_experts > 0 && g_used_experts <= 4,
            "plain joint fit uses a placement-sensitive CPU split: " + err);
    }
    static int drafted_split_failures;
    drafted_split_failures = 0;
    const auto sized = delegated.seq_size;
    delegated.seq_size = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* size) {
      if (g_opened_mtp && g_used_experts && int(g_used_experts - 1) < g_model_experts) {
        ++drafted_split_failures;
        g_err = "simulated: the drafted joint split's session does not fit";
        return FLYX_ERR_OOM;
      }
      return hook_size(m, layout, size);
    };
    static bool retried_without_joint;
    retried_without_joint = false;
    log::set_sink([](log::Level, std::string_view text) {
      retried_without_joint |= text.starts_with("flyx: the joint fit's split did not load");
    });
    eo.drafter = "mtp";
    eo.speculative = true;
    Engine drafted;
    const bool loaded = drafted.load(model, eo, &err);
    log::set_sink(nullptr);
    delegated.seq_size = sized;
    g_mock_cpu_expert_token = opened_cpu_experts ? int(g_used_experts) : 0;
    const auto actual = loaded ? tokens(drafted) : std::vector<int32_t>{};
    g_mock_cpu_expert_token = 0;
    check(drafted_split_failures > 0 && retried_without_joint &&
              (loaded ? actual == want : err.find("split plain decoding loads at") != std::string::npos),
          "a drafter's joint-off retry still checks the original plain split: " + err);
  }
  delegated.open = hook_open;
  delegated.plan_apply = old_apply;
}

// The model's own MTP drafter, the load's choice, beside routed experts (engine.cpp's mtp_kept): where it does not fit
// beside plain decoding's split, the split sheds experts for it rather than the load dropping it (the drafter kept,
// no drafter adjustment, plain decoding's tokens); a refused open (OOM) and a session measured past the estimate (the
// fit again) shed further with it kept.  It goes, reported skipped at the split prompt lookup alone loads at, only
// where no split holds it, or where the caller fixed the split (--gpu-experts: no expert moves for it, step_down's step
// 4 as before).
// An automatic PLE placement stays the backend's to resolve (bug hunt A, 6): where the estimate puts the table in host
// memory, the open still says auto, so a bind that cannot pin it reads it from its file (the backend's fallback for
// auto's choice) instead of copying the whole table into pageable memory.  A placement the caller names goes as named.
void qsa_ple_auto(const std::string& model) {
  for (const int asked : {int(FLYX_PLE_AUTO), int(FLYX_PLE_HOST)}) {
    auto eo = pass_width_setup(4096);
    eo.ple_placement = asked;
    g_est_ple_placement = FLYX_PLE_HOST;
    std::string err;
    Engine e;
    const bool loaded = e.load(model, eo, &err);
    check(loaded && g_open_ple == asked,
          "a PLE table the estimate puts in host memory opens as " + std::string(asked ? "named" : "auto") +
              " (asked " + std::to_string(asked) + ", opened " + std::to_string(g_open_ple) + "): " + err);
  }
}

void qsa_default_mtp(const std::string& model) {
  enum class Case { kept, oom, refit, no_split, pinned };
  for (const auto scenario : {Case::kept, Case::oom, Case::refit, Case::no_split, Case::pinned}) {
    const char* name = scenario == Case::kept       ? "kept"
                       : scenario == Case::oom      ? "oom"
                       : scenario == Case::refit    ? "refit"
                       : scenario == Case::no_split ? "no split"
                                                    : "pinned";
    auto eo = pass_width_setup(4096);
    g_model_experts = 8;
    g_expert_bytes = 256ull << 20;
    g_mtp_bytes = scenario == Case::no_split ? 8 * g_expert_bytes : 160ull << 20;
    g_qsa_host_row = 4096;
    g_kv_row_bytes = 512ull << 10;
    g_max_prefill_rows = 1024;
    eo.kv = FLYX_KV_16;
    eo.kv_gpu = 1024;
    eo.joint_fit = eo.plan_switch = "off";
    eo.backend_options = "expert_path=mapped,qsa_stage=0";
    if (scenario == Case::pinned) eo.gpu_experts = 6;
    // Plain decoding's split holds six of the eight experts, with 128 MiB to spare: less than MTP's 160 MiB.
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 6 * g_expert_bytes +
                  g_session_bytes + 256 * g_ws_per_row + (128ull << 20);
    std::string err;
    std::vector<int32_t> want;
    int plain_split = -1;
    {
      Engine plain;
      if (plain.load(model, eo, &err)) want = tokens(plain), plain_split = int(g_used_experts) - 1;
      check(want.size() == 12 && plain_split == 6,
            std::string("default MTP (") + name + "): plain decoding holds six experts: " + err);
    }
    // Where the drafter goes, the load is the one without it: prompt lookup's, whose gathers take room too.
    int lookup_split = -1, lookup_given = 0;
    {
      EngineOptions none = eo;
      none.drafter = "none";
      none.speculative = none.lookup = true;
      Engine lookup;
      g_given_launches = 0;
      if (lookup.load(model, none, &err)) lookup_split = int(g_used_experts) - 1;
      lookup_given = g_given_launches;
      check(lookup_split > 0 && tokens(lookup) == want,
            std::string("default MTP (") + name + "): prompt lookup alone at " + std::to_string(lookup_split) +
                " experts: " + err);
    }
    if (scenario == Case::oom) g_refused_experts = {5};  // the drafted split the estimate finds first
    if (scenario == Case::refit)
      g_extra_fn = [](int kept, bool, bool mtp) -> uint64_t { return mtp && kept >= 5 ? 300ull << 20 : 0; };
    eo.drafter = "";  // the model's own
    eo.speculative = true;
    eo.lookup = true;
    Engine drafted;
    g_given_launches = 0;
    const bool loaded = drafted.load(model, eo, &err);
    const int split = int(g_used_experts) - 1, drafted_given = g_given_launches;
    bool skipped = false, any_drafter_adj = false;
    for (const LoadAdjustment& a : drafted.load_adjustments()) {
      any_drafter_adj |= a.kind == "drafter";
      skipped |= a.kind == "drafter" && a.to == "none" &&
                 a.detail.find("skipped due to tight VRAM") != std::string::npos;
    }
    const std::string drafter = loaded ? drafted.drafter() : "-";
    const auto actual = loaded ? tokens(drafted) : std::vector<int32_t>{};
    const std::string what = std::string("default MTP (") + name + "): drafter " + drafter + " at " +
                             std::to_string(split) + " experts (plain decoding's " + std::to_string(plain_split) +
                             "): " + err;
    if (scenario == Case::no_split || scenario == Case::pinned)
      check(loaded && drafter == "none" && skipped && split == (scenario == Case::pinned ? 6 : lookup_split) &&
                actual == want,
            what + " - dropped, reported skipped, at prompt lookup's split (" + std::to_string(lookup_split) + ")");
    else
      check(loaded && drafter == "mtp" && !any_drafter_adj && actual == want &&
                split < (scenario == Case::kept ? plain_split : 5),
            what + " - kept, fewer experts on the GPU");
    // Kept, neither it nor prompt lookup beside it is evaluated at load: its lookup rounds are timed once each, not
    // the offload evaluation's kOffloadTimingReps that prompt lookup alone takes at its offloaded split.
    if (scenario == Case::kept)
      check(drafted_given > 0 && drafted_given * spec::kOffloadTimingReps <= lookup_given,
            what + " - its lookup rounds timed without the offload evaluation (" + std::to_string(drafted_given) +
                " launches against prompt lookup alone's " + std::to_string(lookup_given) + ")");
    g_extra_fn = nullptr;
    g_refused_experts.clear();
  }
}

// The model's own MTP drafter beside auto's CPU path (bug hunt A, 1, and its review): where the estimate puts plain
// decoding's six experts on the CPU path and leaves them no room beside MTP's 160 MiB, no split keeps the drafter's
// tokens plain decoding's (the CPU path's sums follow the split) and the GPU's bits (expert_path=exact, which v0.3.0
// took) would give other tokens than plain decoding with the same options: the load drops the drafter at once and
// loads as prompt lookup alone does, with the same uploads, none for plain decoding's split or the drafter's probe.
void qsa_kept_mtp_cpu_path(const std::string& model) {
  auto setup = [] {
    auto eo = pass_width_setup(4096);
    g_auto_cpu_path = true;
    g_model_experts = 8;
    g_expert_bytes = 256ull << 20;
    g_mtp_bytes = 160ull << 20;
    g_qsa_host_row = 4096;
    g_kv_row_bytes = 512ull << 10;
    g_max_prefill_rows = 1024;
    eo.kv = FLYX_KV_16;
    eo.kv_gpu = 1024;
    eo.joint_fit = eo.plan_switch = "off";
    eo.backend_options = "qsa_stage=0";
    eo.speculative = eo.lookup = true;
    // Plain decoding's split holds six of the eight experts, with 128 MiB to spare: less than MTP's 160 MiB.
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 6 * g_expert_bytes +
                  g_session_bytes + 256 * g_ws_per_row + (128ull << 20);
    return eo;
  };
  std::string err;
  auto eo = setup();
  eo.drafter = "none";
  Engine lookup;
  g_open_calls = 0;
  const bool lookup_loaded = lookup.load(model, eo, &err);
  const int lookup_split = int(g_used_experts) - 1, lookup_opens = g_open_calls;
  const auto want = lookup_loaded ? tokens(lookup) : std::vector<int32_t>{};
  check(lookup_loaded && lookup_split > 0 && lookup_split < 8 && g_cpu_path_opens > 0,
        "default MTP beside auto's CPU path: prompt lookup alone keeps " + std::to_string(lookup_split) +
            " experts on the CPU path: " + err);
  eo = setup();
  eo.drafter = "";  // the model's own
  Engine drafted;
  g_open_calls = 0;
  static std::string passed_over;  // the warning that passes the drafter over, with its reason
  passed_over.clear();
  log::set_sink([](log::Level, std::string_view msg) {
    if (msg.find("retrying with the model file's drafter") != std::string_view::npos) passed_over = msg;
  });
  const bool loaded = drafted.load(model, eo, &err);
  log::set_sink(nullptr);
  bool skipped = false;
  for (const LoadAdjustment& a : drafted.load_adjustments())
    skipped |= a.kind == "drafter" && a.to == "none" && a.detail.find("skipped due to tight VRAM") != std::string::npos;
  check(loaded && std::string(drafted.drafter()) == "none" && skipped && g_open_calls == lookup_opens &&
            int(g_used_experts) - 1 == lookup_split && g_opaque_options.find("expert_path=exact") == std::string::npos &&
            tokens(drafted) == want,
        "default MTP beside auto's CPU path, no room at plain decoding's split by the estimate: dropped at once (" +
            std::to_string(g_open_calls) + " opens, prompt lookup's " + std::to_string(lookup_opens) + ", drafter " +
            (loaded ? drafted.drafter() : "-") + " at " + std::to_string(int(g_used_experts) - 1) + " experts, options '" +
            g_opaque_options + "'): " + err);
  check(passed_over.find("no room beside the drafter for plain decoding's split") != std::string::npos,
        "default MTP beside auto's CPU path: the warning names why it goes: " + passed_over);
}

// The drafter-free load a default MTP load of a QSA MoE model runs first (plain decoding's QSA K/V store and expert
// arithmetic) is kept between loads (plain-probe-*.txt beside the pass-compute records): a second load of the same
// files, build and options at free memory within the record's bounds takes it and opens once, with plain decoding's
// tokens; free memory outside them, a damaged record, or a disabled cache load the target alone first again, and a
// drafted load that fails leaves no record.
void qsa_probe_cache(const std::string& model) {
  const std::string dir = (std::filesystem::temp_directory_path() / "flyx-plain-probe-test").string();
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  auto setup = [] {
    auto eo = pass_width_setup(4096);
    g_model_experts = 8;
    g_expert_bytes = 256ull << 20;
    g_mtp_bytes = 160ull << 20;
    g_qsa_host_row = 4096;
    g_kv_row_bytes = 512ull << 10;
    g_max_prefill_rows = 1024;
    eo.kv = FLYX_KV_16;
    eo.kv_gpu = 1024;
    eo.joint_fit = eo.plan_switch = "off";
    eo.backend_options = "expert_path=mapped,qsa_stage=0";
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 6 * g_expert_bytes +
                  g_session_bytes + 256 * g_ws_per_row + (128ull << 20);
    return eo;
  };
  auto records = [&] {
    int n = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec))
      n += e.path().filename().string().rfind("plain-probe-", 0) == 0;
    return n;
  };
  auto plain_tokens = [&](EngineOptions eo, int sessions = 1) {
    std::string err;
    Engine plain;
    return plain.load(model, eo, &err, sessions) ? tokens(plain) : std::vector<int32_t>{};
  };
  // The one record: its file and text, plain decoding's QSA store in it, and its free GPU memory bounds.
  struct Kept {
    bool ok = false, rounded = false;
    std::filesystem::path file;
    std::string text;
    uint64_t lo = 0, hi = 0;
  };
  auto kept = [&] {
    Kept k;
    int n = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec))
      if (e.path().filename().string().rfind("plain-probe-", 0) == 0) k.file = e.path(), ++n;
    if (n != 1) return k;
    std::ifstream f(k.file, std::ios::binary);
    k.text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    const size_t eol = k.text.find('\n');
    if (eol == std::string::npos) return k;
    std::istringstream line(k.text.substr(eol + 1));
    int rounded = -1, experts = 0, cpu = 0;
    unsigned long long lo = 0, hi = 0;
    k.ok = bool(line >> rounded >> experts >> cpu >> lo >> hi) && (rounded == 0 || rounded == 1);
    k.rounded = rounded == 1, k.lo = lo, k.hi = hi;
    return k;
  };
  auto put = [&](const Kept& k) {
    for (const auto& e : std::filesystem::directory_iterator(dir, ec))
      if (e.path().filename().string().rfind("plain-probe-", 0) == 0) std::filesystem::remove(e.path(), ec);
    std::ofstream(k.file, std::ios::binary) << k.text;
  };
  // A default MTP load: its opens, its drafter and its tokens.
  struct Drafted {
    bool loaded = false;
    int opens = 0;
    std::string drafter;
    std::vector<int32_t> out;
    std::string err;
  };
  auto drafted = [&](EngineOptions eo, int sessions = 1) {
    eo.drafter = "";
    eo.speculative = eo.lookup = true;
    Drafted d;
    g_open_calls = 0;
    Engine e;
    d.loaded = e.load(model, eo, &d.err, sessions);
    d.opens = g_open_calls;
    if (d.loaded) d.drafter = e.drafter(), d.out = tokens(e);
    return d;
  };
  auto what = [](const char* step, const Drafted& d) {
    return std::string("plain probe record (") + step + "): " + std::to_string(d.opens) + " opens, drafter " +
           d.drafter + ": " + d.err;
  };
  set_profile_dir(dir);
  auto eo = setup();
  const auto want = plain_tokens(eo);
  check(want.size() == 12, "plain probe record: plain decoding's tokens");
  const Drafted first = drafted(setup());
  check(first.loaded && first.drafter == "mtp" && first.out == want && records() == 1 && first.opens >= 2,
        what("first load: the target alone, then MTP, one record", first));
  const Drafted second = drafted(setup());
  check(second.loaded && second.drafter == "mtp" && second.out == want && second.opens < first.opens &&
            records() == 1,
        what("second load: the record, one load fewer", second));
  // A damaged record is not read: the target loads alone again and the record is written anew.
  for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
    std::ofstream f(e.path(), std::ios::trunc);
    f << "flyx plain probe 1|another key\n0 6 0 1 1 1 1\n";
  }
  const Drafted damaged = drafted(setup());
  const Drafted after = drafted(setup());
  check(damaged.loaded && damaged.out == want && damaged.opens == first.opens && after.loaded &&
            after.out == want && after.opens == second.opens,
        what("a damaged record", damaged) + "; then " + what("rewritten", after));
  // The record's free GPU memory bounds, at each edge and just past it, for plain decoding reading every QSA position
  // exactly and rounding the ones it keeps in host memory, with one session and four.  Exact (every position on the
  // GPU, where less room would round): from what plain decoding's placement left unused beside every session it plans,
  // up.  Rounded: from where its session still fits with every position in host memory (no split takes the CPU's
  // arithmetic here), up to just short of the room for every position on the GPU, whatever the sessions
  // (Engine::plain_probe_bounds).  At every point the drafted load gives the tokens of a drafter-free load there; it
  // takes the record (left as it was) within the bounds and loads the target alone first past them (a new record).
  for (const bool exact : {true, false}) {
    for (const int sessions : {1, 4}) {
      std::filesystem::remove_all(dir, ec);
      setup();
      const uint64_t base = g_free_vram;
      // A session's positions on the GPU take 32 KiB each (all 4096 fit beside the experts: exact) or 1 MiB each (4 GiB
      // for all of them, past what is free: the rest in host memory, rounded; g_strata: seq_size prices the GPU's part).
      auto at = [&](uint64_t free) {
        auto o = setup();
        o.kv_gpu = -1;
        g_session_bytes = 0;
        g_seq_per_ctx_bytes = exact ? (32ull << 10) : (1ull << 20);
        g_strata = !exact;
        g_free_vram = free;
        return o;
      };
      const std::string where =
          std::string(exact ? "exact" : "rounded") + ", " + std::to_string(sessions) + " session(s)";
      const Drafted made = drafted(at(base), sessions);
      const Kept rec = kept();
      check(made.loaded && made.drafter == "mtp" && made.out == plain_tokens(at(base), sessions) && rec.ok &&
                rec.rounded == !exact && rec.lo <= base &&
                (exact ? rec.hi == UINT64_MAX : rec.lo < base && base < rec.hi && rec.hi != UINT64_MAX),
            what(("bounds made, " + where).c_str(), made) + " [" + std::to_string(rec.lo) + ", " +
                std::to_string(rec.hi) + "] at " + std::to_string(base));
      std::vector<std::pair<uint64_t, bool>> points = {{rec.lo, true}, {base, true}};
      if (rec.lo > 0) points.emplace_back(rec.lo - 1, false);
      if (exact) {
        points.emplace_back(base + 2 * g_expert_bytes, true);
      } else if (rec.hi != UINT64_MAX) {
        points.emplace_back(base + 1, true);
        points.emplace_back(rec.hi, true);
        points.emplace_back(rec.hi + 1, false);
      }
      for (const auto& [free, within] : points) {
        put(rec);
        const auto want_there = plain_tokens(at(free), sessions);
        const Drafted d = drafted(at(free), sessions);
        const Kept after = kept();
        const std::string step = where + ", " + std::to_string(free) + " free (" +
                                 (free >= base ? "+" + std::to_string(free - base)
                                               : "-" + std::to_string(base - free)) +
                                 ", " + (within ? "within" : "past") + " the bounds)";
        check(d.loaded && want_there.size() == 12 && d.out == want_there &&
                  (after.text == rec.text) == within && after.ok,
              what(step.c_str(), d));
      }
    }
  }
  // A probe that another program's memory left stale (freed before the opens): the record's bounds follow the free
  // memory the placement was made at, which the opens report, not the probe.
  {
    std::filesystem::remove_all(dir, ec);
    setup();
    const uint64_t base = g_free_vram;
    const Drafted fresh = drafted(setup());
    const Kept at_open = kept();
    std::filesystem::remove_all(dir, ec);
    auto stale = [&] {
      auto o = setup();
      g_probe_free_vram = base - 2 * g_expert_bytes;
      return o;
    };
    const Drafted probed = drafted(stale());
    const Kept rec = kept();
    g_probe_free_vram = 0;
    check(fresh.loaded && at_open.ok && probed.loaded && probed.out == want && rec.ok && rec.lo == at_open.lo &&
              rec.hi == at_open.hi,
          what("a stale probe", probed) + " [" + std::to_string(rec.lo) + ", " + std::to_string(rec.hi) +
              "], at the open's free memory [" + std::to_string(at_open.lo) + ", " + std::to_string(at_open.hi) + "]");
  }
  // A drafted load that fails for a reason of its own (the backend refuses MTP) leaves no record: the next load loads
  // the target alone first and fails as the first did, no open more.
  {
    std::filesystem::remove_all(dir, ec);
    auto refusing = [&] {
      auto o = setup();
      g_refuse_mtp = true;
      return o;
    };
    const Drafted refused = drafted(refusing());
    const int left = records();
    const Drafted again = drafted(refusing());
    g_refuse_mtp = false;
    check(!refused.loaded && left == 0 && !again.loaded && again.opens == refused.opens && records() == 0,
          what("a drafted load the backend refuses", refused) + "; then " + what("again", again));
  }
  // The cache off (FLYX_STRATA_PROFILE_DIR=off): no record is read or written.
  set_profile_dir("off");
  const Drafted off = drafted(setup());
  check(off.loaded && off.out == want && off.opens == first.opens,
        what("records off", off));
  std::filesystem::remove_all(dir, ec);
}

// flyx serve's defaults on a QSA MoE model (v0.3.1's load profile, gap 1): the model's own MTP, --ctx max, K/V host
// memory as the machine leaves it, the sessions a load plans by default.  The record's bounds were the room left
// beside every session such a load plans, eight full-context bills, which none left: a record held only at the very
// free memory it was made at, and every start loaded the target alone first (Qwen4-35B UD-IQ4_XS on an RTX 5070 Ti:
// 16-18 s a start).  A record made at one free GPU and host memory holds near it, the drafted load opening once with
// the QSA store a drafter-free load there gives (the copied choice: qsa_host=1, rounded, or qsa_host_store=exact) and
// its tokens; where the GPU could hold every position, so that plain decoding reads them all exactly, it does not
// hold and the target loads alone first again.  Where a split past the pinned budget would take the CPU's arithmetic,
// the bounds keep to the session as plain decoding placed it, and host memory is bounded above as below.  Where the
// target keeps head copies only its rounds read (flyx_memory_info::speed), plain decoding gives them back once its
// room falls short of every position by that much or less (plan_memory: speed_in_the_way) and reads them all exactly:
// the GPU's upper bound stops that much lower (PR #206 review, M1).
void qsa_probe_serve(const std::string& model) {
  const std::string dir = (std::filesystem::temp_directory_path() / "flyx-plain-probe-serve").string();
  const std::string fresh_dir = dir + "-fresh";
  std::error_code ec;
  static uint64_t ram_free;  // the host memory the machine reports available
  const os::ScopedHostMemoryForTest host([] {
    os::HostMemory m;
    m.total = m.host_total = 64ull << 30;
    m.available = m.host_available = ram_free;
    return m;
  });
  // The model's 128 positions (its context, --ctx max's) take 8 MiB each on the GPU, a GiB for all of them, past the
  // room plain decoding's split of six experts leaves: the rest in host memory, rounded.
  static uint64_t pin_budget, speed;
  auto at = [](uint64_t vram, uint64_t ram) {
    auto eo = pass_width_setup(4096);
    g_model_experts = 8;
    g_expert_bytes = 256ull << 20;
    g_mtp_bytes = 160ull << 20;
    g_qsa_host_row = 4096;
    g_max_prefill_rows = 1024;
    g_session_bytes = 0;
    g_seq_per_ctx_bytes = g_kv_row_bytes = 8ull << 20;
    g_strata = true;
    g_expert_pin_budget = pin_budget;
    g_pin_fallback_cpu = pin_budget != 0;
    g_speed_bytes = speed;
    eo.backend_options = "expert_path=mapped,qsa_stage=0";
    eo.joint_fit = eo.plan_switch = "off";
    eo.kv = FLYX_KV_DEFAULT;
    eo.ctx_max = true;
    eo.ctx_given = false;
    eo.kv_gpu = -1;
    eo.kv_ram = -1;
    eo.ram_reserve = 0;
    eo.drafter = "";  // the model's own
    eo.speculative = eo.lookup = true;
    g_free_vram = vram;
    ram_free = ram;
    return eo;
  };
  // The one record (in `in`, else dir): its text (key and line), its bounds and store; its file in *file.
  auto record = [&](uint64_t* lo, uint64_t* hi, uint64_t* ram_lo, uint64_t* ram_hi, int* rounded,
                    std::filesystem::path* file = nullptr, const std::string& in = std::string()) {
    std::string text;
    for (const auto& e : std::filesystem::directory_iterator(in.empty() ? dir : in, ec))
      if (e.path().filename().string().rfind("plain-probe-", 0) == 0) {
        std::ifstream f(e.path(), std::ios::binary);
        text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        if (file) *file = e.path();
      }
    const size_t eol = text.find('\n');
    std::istringstream line(eol == std::string::npos ? std::string() : text.substr(eol + 1));
    int experts = 0, cpu = 0;
    unsigned long long l = 0, h = 0, rl = 0, rh = 0;
    *rounded = -1;
    if (line >> *rounded >> experts >> cpu >> l >> h >> rl >> rh) *lo = l, *hi = h, *ram_lo = rl, *ram_hi = rh;
    return text;
  };
  struct Start {
    bool loaded = false;
    int opens = 0;
    std::string drafter, copied, err;
    int ctx = 0;
    std::vector<int32_t> out;
  };
  // A serve start: the drafted load, its opens, the QSA store it copied from plain decoding's answer, its tokens.
  auto start = [&](uint64_t vram, uint64_t ram, const std::string& in) {
    set_profile_dir(in);
    Start s;
    auto eo = at(vram, ram);
    g_open_calls = 0;
    Engine e;
    s.loaded = e.load(model, eo, &s.err, 0);
    s.opens = g_open_calls;
    s.copied = "qsa_host=" + interfaces::backend_opt_get(g_opaque_options, "qsa_host") +
               " qsa_host_store=" + interfaces::backend_opt_get(g_opaque_options, "qsa_host_store");
    if (s.loaded) s.drafter = e.drafter(), s.ctx = e.options().max_ctx, s.out = tokens(e);
    set_profile_dir(dir);
    return s;
  };
  // A drafter-free load there (plain decoding's tokens) and a drafted load with no record (a fresh probe's choice).
  auto plain_tokens = [&](uint64_t vram, uint64_t ram) {
    auto eo = at(vram, ram);
    eo.drafter = "none";
    eo.speculative = eo.lookup = false;
    std::string err;
    Engine e;
    return e.load(model, eo, &err, 0) ? tokens(e) : std::vector<int32_t>{};
  };
  auto fresh = [&](uint64_t vram, uint64_t ram) {
    std::filesystem::remove_all(fresh_dir, ec);
    return start(vram, ram, fresh_dir);
  };
  enum class Case { serve, cpu_split, speed };
  for (const Case c : {Case::serve, Case::cpu_split, Case::speed}) {
    std::filesystem::remove_all(dir, ec);
    const bool pinned_short = c == Case::cpu_split;
    pin_budget = pinned_short ? 1ull << 30 : 0;  // two cold experts pin, eight do not: the CPU's arithmetic
    // Head copies of 512 MiB, kept: every expert resident (more free memory goes to the passes and the session's room,
    // not to more experts) and 256 MiB of room more, so that the copies leave a session of its least device part.
    speed = c == Case::speed ? 512ull << 20 : 0;
    at(0, 0);
    const uint64_t vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes +
                          (c == Case::speed ? 8 : 6) * g_expert_bytes + (128ull << 20) + 256 * g_ws_per_row +
                          (128ull << 20) + (c == Case::speed ? speed + (256ull << 20) : 0);
    const uint64_t ram = 24ull << 30;
    const std::string name = pinned_short     ? "serve defaults, a split past the pinned budget"
                             : c == Case::speed ? "serve defaults, head copies plain decoding gives back"
                                                : "serve defaults";
    const Start made = start(vram, ram, dir);
    uint64_t lo = 0, hi = 0, ram_lo = 0, ram_hi = 0;
    int rounded = -1;
    std::filesystem::path rec_file;
    const std::string rec = record(&lo, &hi, &ram_lo, &ram_hi, &rounded, &rec_file);
    // Where a split could take the CPU's arithmetic, host memory above is bounded as below (the 128 positions are placed
    // in 1,024-position steps: none on the GPU here, so the session as placed is the one with every position in host
    // memory, and the GPU's bound below is the same).
    check(made.loaded && made.drafter == "mtp" && made.opens >= 2 && made.ctx == 128 && rounded == 1 &&
              lo + (64ull << 20) < vram && vram < hi && hi != UINT64_MAX && ram_lo < ram &&
              (ram_hi == UINT64_MAX) != pinned_short && made.copied == "qsa_host=1 qsa_host_store=",
          name + ": the first start loads the target alone first and records its rounded store (" +
              std::to_string(made.opens) + " opens, context " + std::to_string(made.ctx) + ", " + made.copied + ") [" +
              std::to_string(lo) + ", " + std::to_string(hi) + "] at " + std::to_string(vram) + ": " + made.err);
    if (c == Case::speed) {
      // The same placement and room with no copies (free memory that much less): plan_memory gives the copies back
      // once the room falls short of every position by them or less (speed_in_the_way), and a fresh load there reads
      // every position exactly where the GPU then holds them; the upper bound stops that much lower than without them
      // (PR #206 review, M1).  This fake's placer puts positions on the GPU only with room for more than one whole
      // session, so no free memory reaches that window here: the bound itself is what holds it.
      const std::string bare_dir = dir + "-bare";
      std::filesystem::remove_all(bare_dir, ec);
      speed = 0;
      const Start bare = start(vram - (512ull << 20), ram, bare_dir);
      speed = 512ull << 20;
      uint64_t bare_lo = 0, bare_hi = 0, bare_ram_lo = 0, bare_ram_hi = 0;
      int bare_rounded = -1;
      record(&bare_lo, &bare_hi, &bare_ram_lo, &bare_ram_hi, &bare_rounded, nullptr, bare_dir);
      const uint64_t bare_vram = vram - (512ull << 20);
      check(bare.loaded && bare_rounded == 1 && bare_hi != UINT64_MAX && bare_hi > bare_vram && hi > vram &&
                bare_hi - bare_vram == hi - vram + speed && bare_vram - bare_lo == vram - lo,
            name + ": the upper bound stops the copies' bytes lower than the same room's without them (" +
                std::to_string(hi - vram) + " past the free memory with them, " + std::to_string(bare_hi - bare_vram) +
                " without; lower bounds " + std::to_string(vram - lo) + " and " + std::to_string(bare_vram - bare_lo) +
                " below): " + bare.err);
      std::filesystem::remove_all(bare_dir, ec);
    }
    // Later starts at the free memory another program's use moves: one open fewer, the copied choice and the tokens a
    // drafter-free load there gives.  On the GPU's side 64 MiB either way (eight positions; plain decoding's split
    // keeps a different count of them on the GPU), the record's own edges; on the host's, 2 GiB either way.
    struct Point {
      uint64_t vram, ram;
      bool within;
    };
    std::vector<Point> points = {{vram, ram, true},
                                 {vram + (64ull << 20), ram, true},
                                 {hi, ram, true},
                                 {hi + 1, ram, false},
                                 {lo, ram, true},
                                 {lo - 1, ram, false},
                                 {vram, ram + (2ull << 30), true},
                                 {vram, ram - (2ull << 30), true}};
    points.push_back({vram - (64ull << 20), ram, true});
    if (pinned_short) points.push_back({vram, ram_hi + 1, false});
    else points.push_back({vram, ram + (16ull << 30), true});
    // Where the room holds every position (eight experts and the GiB of positions): plain decoding reads them exactly.
    points.push_back({hi + 1 + 8 * g_expert_bytes, ram, false});
    for (const Point& p : points) {
      // The record as the first start made it, alone.
      std::filesystem::remove_all(dir, ec);
      std::filesystem::create_directories(dir, ec);
      std::ofstream(rec_file, std::ios::binary) << rec;
      const Start fresh_start = fresh(p.vram, p.ram);
      const auto want = plain_tokens(p.vram, p.ram);
      const Start s = start(p.vram, p.ram, dir);
      uint64_t l2 = 0, h2 = 0, r2 = 0, rh2 = 0;
      int rounded2 = -1;
      const std::string after = record(&l2, &h2, &r2, &rh2, &rounded2);
      const std::string step = name + ": a start at " + std::to_string(p.vram) + " GPU (" +
                               (p.vram >= vram ? "+" + std::to_string(p.vram - vram) : "-" + std::to_string(vram - p.vram)) +
                               "), " + std::to_string(p.ram >> 20) + " MiB host free, " +
                               (p.within ? "within" : "past") + " the record's bounds: " + std::to_string(s.opens) +
                               " opens (fresh " + std::to_string(fresh_start.opens) + "), " + s.copied + " (fresh " +
                               fresh_start.copied + ")";
      check(s.loaded && fresh_start.loaded && want.size() == 12 && s.out == want && fresh_start.out == want &&
                s.copied == fresh_start.copied && s.ctx == fresh_start.ctx && (after == rec) == p.within &&
                (p.within ? s.opens < fresh_start.opens : s.opens == fresh_start.opens),
            step + ": " + s.err);
    }
  }
  pin_budget = speed = 0;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::remove_all(fresh_dir, ec);
}

// The cap on the process's page-locked memory (Windows' WDDM budget: flyx_backend_api::host_pinned) moves plain
// decoding's session as well (PR #206 review, M2): a session that pins past what the process may still pin is not
// placed, and a load of the default context then fits the longest the GPU holds alone, which reads every QSA position
// exactly.  A record of a rounded store holds where the cap leaves room for what plain decoding's load pins beside what
// the process held before it (its own pins and its session's): at that room exactly the drafted load takes it, a byte
// less it loads the target alone first.  The record is checked again once the drafted load has opened, at the open's
// own figures: a cap lowered, or GPU memory let go of, during the open (another program's) fails that load, and the
// target loads alone first.  Every start gives the copied store, the context and the tokens a start with no record
// gives there.
void qsa_probe_pinned(const std::string& model) {
  const std::string dir = (std::filesystem::temp_directory_path() / "flyx-plain-probe-pinned").string();
  const std::string fresh_dir = dir + "-fresh";
  std::error_code ec;
  const os::ScopedHostMemoryForTest host([] {
    os::HostMemory m;
    m.total = m.host_total = 64ull << 30;
    m.available = m.host_available = 24ull << 30;
    return m;
  });
  // The default context (8192 positions asked, 4096 at least: not --ctx max), 64 KiB a position on the GPU: the 320 MiB
  // of room beside plain decoding's split of six experts holds 5120 of them, the rest in host memory (rounded), or 5120
  // on the GPU alone.  The process holds 1 GiB page-locked beside the load; the cap is the test's.  The system tells
  // the process's GPU memory (flyx_memory_info::process), which the check after the open reads.
  struct Mem {
    uint64_t vram, cap, cap_at_open = 0, freed_at_open = 0;
  };
  auto at = [](const Mem& m) {
    auto eo = pass_width_setup(8192);
    g_model_experts = 8;
    g_expert_bytes = 256ull << 20;
    g_mtp_bytes = 160ull << 20;
    g_qsa_host_row = 4096;
    g_max_prefill_rows = 1024;
    g_session_bytes = 0;
    g_seq_per_ctx_bytes = g_kv_row_bytes = 64ull << 10;
    g_strata = true;
    g_report_process = true;
    g_pin_cap = m.cap;
    g_pin_other = 1ull << 30;
    g_pin_cap_at_open = m.cap_at_open;
    g_external_free_on_open = m.freed_at_open;
    eo.backend_options = "expert_path=mapped,qsa_stage=0";
    eo.joint_fit = eo.plan_switch = "off";
    eo.kv = FLYX_KV_16;
    eo.ctx_given = false;
    eo.kv_gpu = -1;
    eo.kv_ram = -1;
    eo.ram_reserve = 0;
    g_free_vram = m.vram;
    return eo;
  };
  // The one record's text, its GPU bounds and its page-locked need; its file in *file.
  auto record = [&](uint64_t* lo, uint64_t* hi, uint64_t* need, std::filesystem::path* file = nullptr) {
    std::string text;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec))
      if (e.path().filename().string().rfind("plain-probe-", 0) == 0) {
        std::ifstream f(e.path(), std::ios::binary);
        text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        if (file) *file = e.path();
      }
    const size_t eol = text.find('\n');
    std::istringstream line(eol == std::string::npos ? std::string() : text.substr(eol + 1));
    int rounded = 0, experts = 0, cpu = 0;
    unsigned long long l = 0, h = 0, rl = 0, rh = 0, n = 0;
    *lo = *hi = *need = 0;
    if (line >> rounded >> experts >> cpu >> l >> h >> rl >> rh >> n && rounded == 1) *lo = l, *hi = h, *need = n;
    return text;
  };
  struct Start {
    bool loaded = false;
    int opens = 0, ctx = 0;
    std::string drafter, copied, err;
    std::vector<int32_t> out;
  };
  auto start = [&](const Mem& m, const std::string& in) {
    set_profile_dir(in);
    Start s;
    auto eo = at(m);
    eo.drafter = "";  // the model's own MTP
    eo.speculative = eo.lookup = true;
    g_open_calls = 0;
    Engine e;
    s.loaded = e.load(model, eo, &s.err, 1);
    s.opens = g_open_calls;
    s.copied = "qsa_host=" + interfaces::backend_opt_get(g_opaque_options, "qsa_host") +
               " qsa_host_store=" + interfaces::backend_opt_get(g_opaque_options, "qsa_host_store");
    if (s.loaded) s.drafter = e.drafter(), s.ctx = e.options().max_ctx, s.out = tokens(e);
    set_profile_dir(dir);
    return s;
  };
  auto fresh = [&](const Mem& m) {
    std::filesystem::remove_all(fresh_dir, ec);
    return start(m, fresh_dir);
  };
  auto plain_tokens = [&](const Mem& m) {
    auto eo = at(m);
    std::string err;
    Engine e;
    return e.load(model, eo, &err, 1) ? tokens(e) : std::vector<int32_t>{};
  };
  at({0, 0});
  const uint64_t vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes +
                        6 * g_expert_bytes + (128ull << 20) + 256 * g_ws_per_row + (192ull << 20);
  const uint64_t other = 1ull << 30;
  // Roomy: every position in host memory (8192, 512 MiB) pins within the cap, so the GPU's bound reaches it, and the
  // record keeps what a split of no resident expert pins as well.  Tight: beside the two cold experts' pages (512 MiB)
  // a byte less than that, so only the session as placed (fewer positions in host memory) fits, and a byte short of the
  // record's need plain decoding falls back to the context the GPU holds alone and reads every position exactly.
  for (const bool tight : {false, true}) {
    std::filesystem::remove_all(dir, ec);
    const uint64_t cap0 = tight ? other + (512ull << 20) + (512ull << 20) - 1 : 16ull << 30;
    const std::string name = std::string("page-locked cap (") + (tight ? "tight" : "roomy") + ")";
    const Start made = start({vram, cap0}, dir);
    uint64_t lo = 0, hi = 0, need = 0;
    std::filesystem::path rec_file;
    const std::string rec = record(&lo, &hi, &need, &rec_file);
    check(made.loaded && made.drafter == "mtp" && made.opens >= 2 && made.copied == "qsa_host=1 qsa_host_store=" &&
              lo <= vram && vram < hi && hi != UINT64_MAX && need > 0 && other + need <= cap0 &&
              (tight ? need < (1ull << 30) : need > (2ull << 30)),
          name + ": the first start loads the target alone first and records its rounded store (" +
              std::to_string(made.opens) + " opens, context " + std::to_string(made.ctx) + ", " + made.copied + ") [" +
              std::to_string(lo) + ", " + std::to_string(hi) + "] at " + std::to_string(vram) + ", pinning " +
              std::to_string(need) + ": " + made.err);
    struct Point {
      const char* what;
      Mem mem;
      bool takes;  // the drafted load opens once, from the record
    };
    const Point points[] = {
        {"the cap as it was", {vram, cap0}, true},
        {"the cap leaving just what plain decoding pins", {vram, other + need}, true},
        {"the cap a byte short of it", {vram, other + need - 1}, false},
        {"the cap lowered to a byte short during the drafted open", {vram, cap0, other + need - 1}, false},
        {"GPU memory let go of during the drafted open, past the record's bound", {vram, cap0, 0, hi + 1 - vram},
         false},
    };
    for (const Point& p : points) {
      if (!hi || !need) break;  // no rounded record (reported above)
      std::filesystem::remove_all(dir, ec);
      std::filesystem::create_directories(dir, ec);
      std::ofstream(rec_file, std::ios::binary) << rec;
      // A start with no record at the memory the drafted load ends up with.
      const Mem after_open{p.mem.vram + p.mem.freed_at_open, p.mem.cap_at_open ? p.mem.cap_at_open : p.mem.cap};
      const Start fresh_start = fresh(after_open);
      const auto want = plain_tokens(after_open);
      const Start s = start(p.mem, dir);
      uint64_t l2 = 0, h2 = 0, n2 = 0;
      const std::string after = record(&l2, &h2, &n2);
      const bool raced = p.mem.cap_at_open || p.mem.freed_at_open;
      // Where the cap is a byte short of a tight record's need, plain decoding reads every position exactly (gate 4:
      // a drafted load that copied the rounded store would not).
      const bool exact_there = tight && !p.takes && p.mem.freed_at_open == 0;
      const std::string step = name + ", " + p.what + ": " + std::to_string(s.opens) + " opens (fresh " +
                               std::to_string(fresh_start.opens) + "), " + s.copied + " (fresh " +
                               fresh_start.copied + "), context " + std::to_string(s.ctx) + " (fresh " +
                               std::to_string(fresh_start.ctx) + ")";
      check(s.loaded && fresh_start.loaded && want.size() == 12 && s.out == want && fresh_start.out == want &&
                s.copied == fresh_start.copied && s.ctx == fresh_start.ctx && (!p.takes || after == rec) &&
                (!exact_there || fresh_start.copied == "qsa_host= qsa_host_store=exact") &&
                (p.takes ? s.opens < fresh_start.opens
                 : raced ? s.opens > fresh_start.opens  // the drafted open, then the target alone and again
                         : s.opens == fresh_start.opens),
            step + ": " + s.err);
    }
  }
  g_pin_cap = g_pin_other = g_pin_cap_at_open = 0;
  g_report_process = false;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::remove_all(fresh_dir, ec);
}

void request_plans_recovery(const std::string& model, flyx_backend_api* delegated);
void request_plans_link_rate(const std::string& model, flyx_backend_api* delegated);
void request_plans_host_short(const std::string& model, flyx_backend_api* delegated);

void cost_fit_splits(const std::string& model, flyx_backend_api* delegated) {
  auto* facts_before = delegated->plan_facts;
  static std::vector<int> splits;
  delegated->plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) {
    *out = {};
    out->path = plan::kCpuPath;
    out->link = 16e9;
    g_cost_fit_splits = &splits;
    return 0;
  };
  std::string err;
  std::string input = model;
  auto load = [&](const std::string& options, bool placement_sensitive = false, int kv = FLYX_KV_DEFAULT) {
    request_plans_setup();
    g_mapped_experts = false;
    g_cpu_experts = placement_sensitive;
    g_model_experts = 512;
    g_allocator_experts = 300;
    g_expert_bytes = 1ull << 20;
    g_free_vram = g_target_bytes + 300 * g_expert_bytes + (512ull << 20) + g_seq_fixed_bytes +
                  (512ull << 20) + plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    EngineOptions eo = request_plans_options("cost_fit=on," + options);
    eo.prefill_chunk = 0;
    eo.ctx_given = true;
    eo.plan_switch = "off";
    if (kv != FLYX_KV_DEFAULT) {
      eo.kv = kv;
      eo.kv_method = "auto";
      eo.kv_gpu = 1024;
      g_qsa_host_row = 144;
    }
    splits.clear();
    Engine e;
    const bool loaded = e.load(input, eo, &err);
    g_cost_fit_splits = nullptr;
    return loaded;
  };
  const bool loaded = load("cost_switch=off");
  const std::string tested = splits.empty()
                                 ? "no splits"
                                 : std::to_string(splits.front()) + " down to " +
                                       std::to_string(*std::min_element(splits.begin(), splits.end()));
  check(loaded && !splits.empty() && splits.front() >= 65 &&
            std::find(splits.begin(), splits.end(), splits.front() - 65) != splits.end() &&
            std::find(splits.begin(), splits.end(), 0) != splits.end(),
        "cost fit visits splits 65 experts below the load and down to zero while K/V remains on the host (" +
            tested + "): " + err);
  const bool sensitive_loaded = load("cost_switch=off", true);
  check(sensitive_loaded && !splits.empty() &&
            std::all_of(splits.begin(), splits.end(), [&](int n) { return n == splits.front(); }),
        "cost fit keeps the weight fit's split when CPU arithmetic depends on placement: " + err);

  const auto dir = std::filesystem::temp_directory_path() / ("flyx-cost-fit-cache-" + std::to_string(os::process_id()));
  const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  set_profile_dir(dir.string());
  auto records = [&] {
    int count = 0;
    for (const auto& f : std::filesystem::directory_iterator(dir))
      if (f.path().filename().string().rfind("costfit-", 0) == 0) ++count;
    return count;
  };
  check(load("cost_switch=on") && records() == 1 && load("cost_switch=on") && splits.empty(),
        "cost fit persists and reuses a decision with the Strata cache on: " + err);
  check(load("cost_switch=on", false, FLYX_KV_16) && !splits.empty() && records() == 2,
        "binary16 K/V writes a cost-fit record at an explicit AUTO boundary: " + err);
  const bool separate_precision = load("cost_switch=on", false, FLYX_KV_FP8) && !splits.empty() && records() == 3;
  check(separate_precision && load("cost_switch=on", false, FLYX_KV_FP8) && splits.empty(),
        "FP8 K/V performs its own cost fit once at the same initial AUTO switch: " + err);
  const std::string long_prior = "cost_switch=on,cost_fit_long=0.75";
  const int before_prior = records();
  const bool separate_prior = load(long_prior) && !splits.empty() && records() == before_prior + 1;
  check(separate_prior && load(long_prior) && splits.empty(),
        "a different long-request weight gets its own reusable cost-fit record: " + err);
  for (const std::string opt : {"off", "nocache"}) {
    const std::string opts = "cost_switch=on,strata_profile=" + opt;
    const int before = records();
    check(load(opts) && !splits.empty() && load(opts) && !splits.empty() && records() == before,
          "cost fit measures on each load without writing a record with strata_profile=" + opt + ": " + err);
  }
  auto long_root = dir;
#if defined(_WIN32)
  long_root = std::filesystem::path(L"\\\\?\\" + long_root.make_preferred().native());
#endif
  auto long_path = long_root;
  while (os::from_path(long_path).size() < 560) long_path /= std::string(64, 'a');
  std::filesystem::create_directories(long_path);
  const int before_long = records();
  for (const char* name : {"first.gguf", "second.gguf"}) {
    const auto file = long_path / name;
    std::filesystem::copy_file(os::to_path(model), file);
    input = os::from_path(file);
    check(load("cost_switch=on") && !splits.empty(), std::string("cost fit measures a distinct long path: ") + name);
  }
  check(records() == before_long + 2, "long paths sharing 512 bytes keep distinct cost-fit records");
  set_profile_dir(saved_dir);
  std::filesystem::remove_all(long_root);
  delegated->plan_facts = facts_before;
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void request_plans(const std::string& model, flyx_backend_api* delegated) {
  ScopedFakeClock fake_clock;
  auto setup = request_plans_setup;
  auto options = request_plans_options;
  std::string err;
  const int32_t token = 7;
  auto request = [&](Session& s, const std::vector<int32_t>& prompt, int n, GenerateResult* res) {
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = n;
    rq.ignore_eos = true;
    std::vector<int32_t> out;
    TextSink sink = [&](std::string_view, const int32_t* t, int k) {
      out.insert(out.end(), t, t + k);
      return true;
    };
    *res = {};
    if (generate(s, rq, sink, res, &err) != 0) check(false, "request plans: generate: " + err);
    return out;
  };
  const std::vector<int32_t> long_prompt(3500, token), short_prompt(24, token);
  // The load's plan throughout, for the tokens every plan must give.
  std::vector<int32_t> want_long, want_follow, want_short, follow;
  delegated->set_expert_residency = hook_set_residency;
  {
    setup();
    EngineOptions eo = options("");
    eo.plan_switch = "off";
    Engine e;
    if (!e.load(model, eo, &err)) {
      check(false, "request plans: load: " + err);
      return;
    }
    check(!e.plan_dynamic() && e.plan_dynamic_off() == "--plan-switch off", "--plan-switch off: the load's plan throughout");
    Session s(&e);
    if (!s.init(&err)) {
      check(false, "request plans: session: " + err);
      return;
    }
    GenerateResult r;
    want_long = request(s, long_prompt, 32, &r);
    follow = long_prompt;
    follow.insert(follow.end(), want_long.begin(), want_long.end());
    follow.insert(follow.end(), 20, token);
    want_follow = request(s, follow, 16, &r);
    want_short = request(s, short_prompt, 16, &r);
    check(g_residency_calls == 0 && want_long.size() == 32, "--plan-switch off moves no expert");
  }
  {  // deprecated --backend-opt plan_switch=off still works (with warning); explicit --plan-switch on wins over it
    setup();
    Engine legacy;
    check(legacy.load(model, options("plan_switch=off"), &err) && !legacy.plan_dynamic() &&
              legacy.plan_dynamic_off() == "--plan-switch off",
          "deprecated --backend-opt plan_switch=off still disables switching");
    setup();
    EngineOptions override_eo = options("plan_switch=off");
    override_eo.plan_switch = "on";
    Engine wins;
    check(wins.load(model, override_eo, &err) && wins.plan_dynamic(),
          "--plan-switch on takes precedence over deprecated --backend-opt plan_switch=off");
    setup();
    EngineOptions bad = options("");
    bad.plan_switch = "bogus";
    Engine rejected;
    std::string bad_err;
    check(!rejected.load(model, bad, &bad_err) && bad_err.find("--plan-switch") != std::string::npos,
          "invalid EngineOptions::plan_switch fails load cleanly");
  }
  setup();
  Engine e;
  if (!e.load(model, options(""), &err)) {
    check(false, "request plans: load: " + err);
    return;
  }
  const flyx_seq_layout at_load = e.kv_layout();
  // The load asked whether its residency moves, then timed one expert a layer down and back (a move's seed).
  const int probed = g_residency_calls;
  check(e.plan_dynamic() && e.plan_facts(e.full_session()).experts == 3 && at_load.device_positions < 4096 &&
            probed == 3 && int(g_used_experts) - 1 == 3,
        "at load three experts of four on the GPU and the session's K/V partly in host memory (" +
            std::to_string(e.plan_facts(e.full_session()).experts) + " experts, " +
            std::to_string(at_load.device_positions) +
            " positions)" + (e.plan_dynamic() ? "" : "; plans off: " + e.plan_dynamic_off()));
  Session s(&e);
  if (!s.init(&err)) {
    check(false, "request plans: session: " + err);
    return;
  }
  {  // the estimate-only interface: a long request's plan, nothing moved
    Engine::PlanQuery q;
    q.prompt = 3500;
    q.expected_length = 3532;
    const Engine::PlanEstimate est = e.plan_estimate(q, s.plan());
    check(est.ok && est.experts < 3 && est.device_positions > at_load.device_positions && est.gate4 &&
              est.switch_pays && est.link_bytes > 0 && g_residency_calls == probed,
          "estimate: a long request's plan, fewer experts and more positions on the GPU, nothing moved (" +
              std::to_string(est.experts) + " experts, " + std::to_string(est.device_positions) + " positions" +
              (est.ok ? "" : ": " + est.why) + ")");
    q.cpu_path = true;
    check(!e.plan_estimate(q, s.plan()).ok, "estimate: cold experts on the CPU are not priced");
  }
  GenerateResult r;
  const auto got_long = request(s, long_prompt, 32, &r);
  check(got_long == want_long, "the long request's tokens are the load's plan's");
  check(r.plan_note.rfind("moved", 0) == 0 && r.plan.experts < 3 && r.plan.experts + 1 == int(g_used_experts) &&
            r.plan.layout.device_positions > at_load.device_positions && r.plan.epoch == 1 && e.plan_epoch() == 1,
        "a long request moves to fewer experts and its K/V on the GPU, epoch 1 (" + r.plan_note + ")");
  const auto changes = e.plan_changes();
  check(changes.size() == 1 && changes[0].type == "layout" && changes[0].epoch == 1 && changes[0].bytes > 0 &&
            changes[0].pages > 0 && changes[0].seconds >= 0 && !changes[0].from.empty() && !changes[0].to.empty(),
        "one change recorded: its type, from and to, bytes, pages and time");
  {  // the planner's cold-path change at the same boundary: the same epoch; at the next boundary's: the next
    Engine::PlanChange cold;
    cold.type = "cold";
    check(e.plan_record(cold) == 1 && e.plan_changes().size() == 2 && e.plan_changes()[1].epoch == 1,
          "a cold-path change at the layout's boundary records under its epoch");
  }
  const auto got_follow = request(s, follow, 16, &r);
  check(got_follow == want_follow && e.plan_epoch() == 1 && r.plan.epoch == 1 && r.plan_note.rfind("kept", 0) == 0,
        "the document's follow-up stays, the load's plan's tokens (" + r.plan_note + ")");
  {
    Engine::PlanChange cold;
    cold.type = "cold";
    check(e.plan_record(cold) == 2, "one at a later boundary: the next epoch");
  }
  const auto got_short = request(s, short_prompt, 16, &r);
  check(got_short == want_short, "a short request after them: the load's plan's tokens (" + r.plan_note + ")");
  {  // another generation under way (one begun on a session without a sequence counts): the plan stays
    Session other(&e);
    GenerateRequest rq;
    rq.prompt = short_prompt;
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    Generation running(&other, rq, {});
    const uint64_t before = e.plan_epoch();
    const int calls = g_residency_calls;
    request(s, long_prompt, 8, &r);
    check(r.plan_note == "kept: other generations run" && e.plan_epoch() == before && g_residency_calls == calls,
          "with another generation under way the plan stays (" + r.plan_note + ")");
  }
  {  // an explicit context: the elastic fit's split by default (today's switch and tokens); --joint-fit on lowers it
    setup();
    EngineOptions eo = options("");
    eo.ctx_given = true;
    Engine elastic;
    if (!elastic.load(model, eo, &err)) {
      check(false, "request plans: --ctx load: " + err);
      return;
    }
    const int kept = elastic.plan_facts(elastic.full_session()).experts;
    const int positions = elastic.kv_layout().device_positions;
    setup();
    eo.joint_fit = "on";
    Engine joint;
    if (!joint.load(model, eo, &err)) {
      check(false, "request plans: --joint-fit on load: " + err);
      return;
    }
    check(kept == 3 && positions == 1024 && joint.plan_facts(joint.full_session()).experts < 3 &&
              joint.kv_layout().device_positions > positions,
          "--ctx N: the elastic fit's 3 experts and 1,024 positions by default; --joint-fit on: " +
              std::to_string(joint.plan_facts(joint.full_session()).experts) + " experts, " +
              std::to_string(joint.kv_layout().device_positions) + " positions");
    setup();
    static int pre_open_profile_queries = 0, post_open_profile_queries = 0, models_before = 0;
    pre_open_profile_queries = post_open_profile_queries = 0;
    models_before = g_open_now;
    const auto old_routes = delegated->estimate_cold_routes;
    delegated->estimate_cold_routes = [](const flyx_model_desc*, const flyx_open_options*, int32_t rows,
                                          double* out, int32_t n) -> int32_t {
      if (rows != 1 || n != 5) return 0;
      ++(g_open_now > models_before ? post_open_profile_queries : pre_open_profile_queries);
      // All decode routes go to one expert a layer, so keeping it has no cold-read bill.
      std::fill_n(out, n, 0.0);
      out[0] = 1.0;
      return n;
    };
    Engine profiled;
    const bool opened = profiled.load(model, eo, &err);
    delegated->estimate_cold_routes = old_routes;
    check(opened && pre_open_profile_queries > 0, "joint fit asks for the decode routing curve before opening");
    check(opened && post_open_profile_queries > 0, "joint fit asks for the curve again when pricing the placed session");
    // The load estimate can fit the full context, but the larger live sequence bill leaves some exact positions
    // in host memory. The uniform route penalty outweighs those small reads, while a saved curve makes room for them.
    int splits[2] = {};
    int gpu_positions[2] = {};
    for (int i : {0, 1}) {
      setup();
      g_kv_row_bytes = 4;
      models_before = g_open_now;
      if (i == 1)
        delegated->estimate_cold_routes = [](const flyx_model_desc*, const flyx_open_options*, int32_t rows,
                                              double* out, int32_t n) -> int32_t {
          if (g_open_now <= models_before || rows != 1 || n != 5) return 0;
          std::fill_n(out, n, 0.0);
          out[0] = 1.0;
          return n;
        };
      Engine placed;
      const bool loaded = placed.load(model, eo, &err);
      delegated->estimate_cold_routes = old_routes;
      if (!loaded) return check(false, "joint fit placed-curve fixture: " + err);
      splits[i] = placed.plan_facts(placed.full_session()).experts;
      gpu_positions[i] = placed.kv_layout().device_positions;
    }
    check(splits[1] < splits[0] && gpu_positions[1] > gpu_positions[0],
          "the saved routes buy more device positions during the placed-session refit (" +
              std::to_string(splits[0]) + " -> " + std::to_string(splits[1]) + " experts, " +
              std::to_string(gpu_positions[0]) + " -> " + std::to_string(gpu_positions[1]) + " positions)");
    // Deprecated --backend-opt joint_fit=on still works; explicit --joint-fit off takes precedence.
    setup();
    EngineOptions legacy_eo = options("joint_fit=on");
    legacy_eo.ctx_given = true;
    Engine legacy_joint;
    check(legacy_joint.load(model, legacy_eo, &err) && legacy_joint.plan_facts(legacy_joint.full_session()).experts < 3,
          "deprecated --backend-opt joint_fit=on still lowers the split");
    setup();
    legacy_eo.joint_fit = "off";
    Engine explicit_off;
    check(explicit_off.load(model, legacy_eo, &err) &&
              explicit_off.plan_facts(explicit_off.full_session()).experts == 3,
          "--joint-fit off takes precedence over deprecated --backend-opt joint_fit=on");
    // Joint-fit fallback retry emits legacy --backend-opt deprecation warnings only once per Engine::load(),
    // whether the legacy keys come from --backend-opt or FLYX_BACKEND_OPTIONS.
    {
      static std::vector<std::string> warnings;
      auto count = [](const std::string& sub) {
        int n = 0;
        for (const std::string& w : warnings)
          if (w.find(sub) != std::string::npos) ++n;
        return n;
      };
      struct SinkGuard {
        SinkGuard() {
          warnings.clear();
          log::set_sink([](log::Level lvl, std::string_view msg) {
            if (lvl == log::Level::kWarn) warnings.emplace_back(msg);
          });
        }
        ~SinkGuard() { log::set_sink(nullptr); }
      } guard;

      setup();
      g_refusal = Refusal::size;  // fails the first open (joint-fit split), succeeds on fallback retry
      EngineOptions retry_eo = options("joint_fit=on,plan_switch=off");
      retry_eo.ctx_given = true;
      Engine retried;
      std::string retry_err;
      const bool ok1 = retried.load(model, retry_eo, &retry_err);
      check(ok1 && count("the joint fit's split did not load") == 1 &&
                count("--backend-opt joint_fit=on is deprecated") == 1 &&
                count("--backend-opt plan_switch=off is deprecated") == 1 &&
                !retried.plan_dynamic() && retried.plan_dynamic_off() == "--plan-switch off",
            "joint-fit fallback retry warns once per deprecated --backend-opt key (" +
                std::to_string(count("the joint fit's split did not load")) + " retry, " +
                std::to_string(count("--backend-opt joint_fit=on is deprecated")) + " joint_fit, " +
                std::to_string(count("--backend-opt plan_switch=off is deprecated")) + " plan_switch)");

      warnings.clear();
      setup();
      g_refusal = Refusal::size;
      const std::string prev_env = os::getenv_str(env::kBackendOptions);
      auto set_env = [](const std::string& v) {
#ifdef _WIN32
        _putenv_s(env::kBackendOptions, v.c_str());
#else
        if (v.empty()) unsetenv(env::kBackendOptions);
        else setenv(env::kBackendOptions, v.c_str(), 1);
#endif
      };
      set_env("joint_fit=on,plan_switch=off");
      EngineOptions env_eo = options("");
      env_eo.ctx_given = true;
      Engine env_retried;
      retry_err.clear();
      const bool ok2 = env_retried.load(model, env_eo, &retry_err);
      set_env(prev_env);
      g_refusal = Refusal::none;
      check(ok2 && count("the joint fit's split did not load") == 1 &&
                count("--backend-opt joint_fit=on is deprecated") == 1 &&
                count("--backend-opt plan_switch=off is deprecated") == 1 &&
                !env_retried.plan_dynamic() && env_retried.plan_dynamic_off() == "--plan-switch off",
            "joint-fit fallback retry warns once per deprecated FLYX_BACKEND_OPTIONS key (" +
                std::to_string(count("the joint fit's split did not load")) + " retry, " +
                std::to_string(count("--backend-opt joint_fit=on is deprecated")) + " joint_fit, " +
                std::to_string(count("--backend-opt plan_switch=off is deprecated")) + " plan_switch)");
    }
  }
  // A move that fails after the split moved: every step undone (the split, then the layout the session left, its state
  // loaded there) and the request served on the load's plan, its tokens the load's; the session keeps serving.
  //   1: the session refused beside the new split;
  //   2: that, and the way back leaves more on the device (the residency the field saw grow 283 pages for one expert
  //      and come back with none): fewer experts until the weights are back within their bytes;
  //   3: the layout it left refused once too, by the device beside a ledger with room for it: one expert a layer
  //      fewer, the layout it left there.
  for (int failing = 1; failing <= 3; ++failing) {
    setup();
    Engine f;
    if (!f.load(model, options(""), &err)) {
      check(false, "request plans: load: " + err);
      return;
    }
    Session fs(&f);
    if (!fs.init(&err)) {
      check(false, "request plans: session: " + err);
      return;
    }
    const flyx_seq_layout loaded = fs.plan().layout;
    flyx_memory_info held{};
    f.api()->memory(f.bmodel(), &held);
    g_fail_seqs_on_move = failing == 3 ? 2 : 1;
    if (failing == 2) g_sticky_bytes = g_expert_bytes / 2;
    const std::string what = "a move failing (" + std::to_string(failing) + ")";
    const auto got = request(fs, long_prompt, 32, &r);
    flyx_memory_info after{};
    f.api()->memory(f.bmodel(), &after);
    const int experts = f.plan_facts(fs.plan()).experts;
    const auto changes = f.plan_changes();
    // 1: nothing changed, none recorded; 2: the split one lower, recorded as the change it is; 3: the split one lower
    // too, for the layout it left.
    const bool noted = failing == 2 ? r.plan_note.rfind("moved", 0) == 0 && changes.size() == 1 &&
                                          changes[0].why.find("the split undone to 2") != std::string::npos
                       : failing == 1 ? r.plan_note.rfind("kept: undone", 0) == 0 && changes.empty()
                                      : !r.plan_note.empty();
    check(got == want_long && fs.seq() && noted && experts == (failing == 1 ? 3 : 2) &&
              int(g_used_experts) - 1 == experts && after.weights <= held.weights && g_seq_failures == 0 &&
              fs.plan().layout.device_positions == loaded.device_positions &&
              fs.plan().layout.copy_host == loaded.copy_host &&
              (failing != 3 || (changes.size() == 1 &&
                                changes[0].why.find("the layout it left at 2 experts") != std::string::npos)),
          what + ": undone, the load's tokens, " + std::to_string(experts) + " experts, the weights " +
              std::to_string(after.weights >> 20) + " MiB of " + std::to_string(held.weights >> 20) + ", " +
              std::to_string(fs.plan().layout.device_positions) + " positions of the load's " +
              std::to_string(loaded.device_positions) + " (" + r.plan_note + ")");
    const auto again = request(fs, follow, 16, &r);
    check(again == want_follow && fs.seq(), what + ": the session serves its follow-up (" + r.plan_note + ")");
  }
  {  // cold experts on the CPU path whose tokens no split moves (q8x: the estimate's cpu_experts 0): the backend moves
     // mapped experts alone, so the load's plan throughout
    setup();
    auto* facts_before = delegated->plan_facts;
    delegated->plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) {
      *out = {};
      out->choice = 1;
      out->path = 3;
      return 0;
    };
    Engine cpu_path;
    EngineOptions eo = options("");
    eo.plan_shadow = false;
    const bool loaded = cpu_path.load(model, eo, &err);
    delegated->plan_facts = facts_before;
    const std::string why = loaded ? cpu_path.plan_dynamic_off() : err;
    check(loaded && !cpu_path.plan_dynamic() &&
              why == "cold experts on the CPU path: the backend moves mapped experts' residency alone",
          "the CPU path loaded: the load's plan throughout (" + why + ")");
  }
  {  // a warm start's placement across layers (the profile's) survives the load: plans asked whether the residency
     // moves without moving it (a change to the split it was at set every layer back to the formula's)
    setup();
    g_warm_open = true;
    Engine warm;
    if (!warm.load(model, options(""), &err)) {
      check(false, "request plans: warm: load: " + err);
      return;
    }
    auto layers = [] {
      std::string t;
      for (int l : g_layer_experts) t += (t.empty() ? "" : " ") + std::to_string(l);
      return t;
    };
    check(warm.plan_dynamic() && g_layer_experts == std::vector<int>{2, 4, 3, 3},
          "a warm start's placement across layers kept through the load (" + layers() + " experts in its four layers)");
    // ... and through a move undone (its way back), and a move and the move back.
    Session ws(&warm);
    if (!ws.init(&err)) {
      check(false, "request plans: warm: session: " + err);
      return;
    }
    Engine::PlanQuery sq;
    sq.prompt = 24;
    sq.expected_length = 32;
    Engine::PlanEstimate down = warm.plan_estimate(sq, ws.plan());
    down.experts = 2;
    down.in_place = false;
    down.request_ms = 1e300;
    Engine::PlanChange wc;
    g_fail_seqs_on_move = 1;
    warm.plan_move(ws, down, {}, "test: warm, undone", &wc);
    g_seq_failures = 0;
    const std::string undone = layers();
    warm.plan_move(ws, down, {}, "test: warm, down", &wc);
    const std::string moved = layers();
    Engine::PlanEstimate up = warm.plan_estimate(sq, ws.plan());
    up.experts = 3;
    up.request_ms = 1e300;
    warm.plan_move(ws, up, {}, "test: warm, back", &wc);
    check(undone == "2 4 3 3" && moved == "1 3 2 2" && layers() == "2 4 3 3",
          "the warm placement through a move undone (" + undone + "), a move down (" + moved + ") and back (" +
              layers() + ")");
  }
  {  // a load keeping every expert maps none (the default where the model fits): its residency never moves, so plans
     // are off, asked once at load (each move was refused after its session's state went to host memory and back)
    setup();
    g_allocator_experts = -1;
    Engine whole;
    if (!whole.load(model, options(""), &err)) {
      check(false, "request plans: every expert: load: " + err);
      return;
    }
    check(!whole.plan_dynamic() && whole.plan_dynamic_off().find("maps no expert") != std::string::npos &&
              g_residency_calls == 1 && !g_open_mapped,
          "every expert resident: plans off, asked once at load (" + whole.plan_dynamic_off() + ", " +
              std::to_string(g_residency_calls) + " residency calls)");
  }
  {  // two full-context sessions planned (--sessions 2, the room for both at the load's placement): the long request's
     // plan leaves the second its room, admitted at once beside the moved one (it took it before)
    setup();
    g_free_vram += 1024 * g_seq_per_ctx_bytes + (64ull << 20);
    Engine two;
    if (!two.load(model, options(""), &err, 2)) {
      check(false, "request plans: two sessions: load: " + err);
      return;
    }
    Session a(&two);
    if (!a.init(&err)) {
      check(false, "request plans: two sessions: session: " + err);
      return;
    }
    request(a, long_prompt, 32, &r);
    check(r.plan_note.rfind("moved", 0) == 0 && two.ledger().available() >= two.full_session().size.device,
          "two full-context sessions planned: the long request's plan leaves the second its room (" +
              std::to_string(two.ledger().available() >> 20) + " MiB free, a session " +
              std::to_string(two.full_session().size.device >> 20) + " MiB, the moved one " +
              std::to_string(a.bytes().device >> 20) + " MiB; " + r.plan_note + ")");
  }
  request_plans_recovery(model, delegated);
  request_plans_link_rate(model, delegated);
  request_plans_host_short(model, delegated);
  delegated->set_expert_residency = nullptr;
}

void request_plans_recovery(const std::string& model, flyx_backend_api* delegated) {
  (void)delegated;
  auto setup = request_plans_setup;
  auto options = request_plans_options;
  std::string err;
  const int32_t token = 7;
  auto request = [&](Session& s, const std::vector<int32_t>& prompt, int n, GenerateResult* res) {
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = n;
    rq.ignore_eos = true;
    std::vector<int32_t> out;
    TextSink sink = [&](std::string_view, const int32_t* t, int k) {
      out.insert(out.end(), t, t + k);
      return true;
    };
    *res = {};
    if (generate(s, rq, sink, res, &err) != 0) check(false, "request plans: generate: " + err);
    return out;
  };
  const std::vector<int32_t> long_prompt(3500, token), short_prompt(24, token);
  GenerateResult r;
  {  // A long request's move undone (its layout takes no snapshot of the state): not the plan plan_estimate gives from
     // there again.  The record holds the split and the placement the move went for, checked for every candidate that
     // moves after it is placed: a placement at the same split is another move, not refused.
    setup();
    Engine u;
    if (!u.load(model, options(""), &err)) {
      check(false, "request plans: undone: load: " + err);
      return;
    }
    Session us(&u);
    if (!us.init(&err)) {
      check(false, "request plans: undone: session: " + err);
      return;
    }
    request(us, short_prompt, 8, &r);  // a state to move
    Engine::PlanQuery lq;
    lq.prompt = 3500;
    lq.expected_length = 3532;
    Engine::PlanEstimate go = u.plan_estimate(lq, us.plan());
    go.request_ms = 1e300;
    const int state = int(us.resident_tokens());
    g_refuse_snapshots = 1;
    Engine::PlanChange uc;
    const bool tried = u.plan_move(us, go, long_prompt, "test: no snapshot", &uc);
    g_refuse_snapshots = 0;
    const Engine::PlanEstimate next = u.plan_estimate(lq, us.plan());
    const plan::PlanPoint went{go.experts, go.device_positions, go.copies_host, go.strata_from};
    plan::PlanPoint beside = went;
    beside.device_positions -= 256;
    const bool chosen = next.experts == go.experts && next.device_positions == go.device_positions &&
                        next.copies_host == go.copies_host;
    check(go.ok && tried && uc.epoch == 0 && us.seq() && int(us.resident_tokens()) == state && state > 0 && !chosen &&
              u.plan_refused(us.plan(), went) && !u.plan_refused(us.plan(), beside),
          "a long request's move undone: not the estimate again (" + std::to_string(go.experts) + " experts and " +
              std::to_string(go.device_positions) + " positions refused, " + std::to_string(next.experts) + " and " +
              std::to_string(next.device_positions) + " now), another placement at its split not refused (" +
              uc.why + ")");
  }
  {  // A move down whose session finds no room, its way back up stopping part way (the device short): the split
     // recorded is the one the pages landed at whole (the next count down), not the one the way back went for.
    setup();
    Engine w;
    if (!w.load(model, options(""), &err)) {
      check(false, "request plans: the way back: load: " + err);
      return;
    }
    Session ws(&w);
    if (!ws.init(&err)) {
      check(false, "request plans: the way back: session: " + err);
      return;
    }
    Engine::PlanQuery sq;
    sq.prompt = 24;
    sq.expected_length = 32;
    Engine::PlanEstimate fewer = w.plan_estimate(sq, ws.plan());
    const int at = w.plan_facts(ws.plan()).experts;
    fewer.experts = at - 1;
    fewer.in_place = false;
    fewer.request_ms = 1e300;
    g_fail_seqs_on_move = 1;
    g_partial_grows = 1;
    Engine::PlanChange wc;
    w.plan_move(ws, fewer, {}, "test: the way back short", &wc);
    g_partial_grows = 0;
    g_seq_failures = 0;
    const int recorded = w.plan_facts(ws.plan()).experts;
    check(at > 0 && ws.seq() && recorded == int(g_used_experts) - 1 && recorded == at - 1 &&
              wc.why.find("undone to " + std::to_string(at - 1)) != std::string::npos,
          "the way back stopped part way: the split recorded is where the pages are (" + std::to_string(recorded) +
              " experts recorded, " + std::to_string(int(g_used_experts) - 1) + " on the device; " + wc.why + ")");
  }
  {  // A move whose session's state cannot be saved (no host memory for it, say): refused before anything moved, and
     // not the plan from there again (each try overwrote a checkpoint and took the state's host memory and gave it
     // back).
    setup();
    Engine v;
    if (!v.load(model, options(""), &err)) {
      check(false, "request plans: unsaved: load: " + err);
      return;
    }
    Session vs(&v);
    if (!vs.init(&err)) {
      check(false, "request plans: unsaved: session: " + err);
      return;
    }
    request(vs, short_prompt, 8, &r);  // a state to save
    Engine::PlanQuery lq;
    lq.prompt = 3500;
    lq.expected_length = 3532;
    const int at = v.plan_facts(vs.plan()).experts;
    const Engine::PlanEstimate unsaved = v.plan_estimate(lq, vs.plan());
    const int saves = g_save_calls;
    g_refuse_saves = 1;
    Engine::PlanChange vc;
    const bool saved = v.plan_move(vs, unsaved, long_prompt, "test: no host memory for the state", &vc);
    g_refuse_saves = 0;
    const Engine::PlanEstimate after = v.plan_estimate(lq, vs.plan());
    check(unsaved.ok && unsaved.experts != at && !saved && vs.seq() && g_save_calls == saves + 1 &&
              !(after.experts == unsaved.experts && after.device_positions == unsaved.device_positions &&
                after.copies_host == unsaved.copies_host),
          "the state not saved: the move refused before anything moved, and not the plan from there again (" +
              std::to_string(unsaved.experts) + " experts and " + std::to_string(unsaved.device_positions) +
              " positions refused, " + std::to_string(after.experts) + " and " + std::to_string(after.device_positions) +
              " now; " + vc.why + ")");
  }
  {  // plan_boundary state snapshot uses HostBuffer (cudaHostAlloc / new[]), NOT cuMemCreate(HOST): under a warm
     // driver pool (24 GiB pinnable, 0 GiB pageable left), plan_boundary must refuse the move instead of snapshots
     // leaking into the warm pool and OOM-killing the cgroup.
    bool tight_snap = false;
    const os::ScopedHostMemoryForTest snap_warm_pool([&] {
      os::HostMemory m;
      m.host_total = 64ull << 30;
      m.host_available = 31ull << 30;
      m.min_free = 64ull << 20;
      m.watermark_headroom = 16ull << 20;
      m.cgroup_v2 = true;
      m.cgroup_limit = 45ull << 30;
      m.cgroup_kernel = 24ull << 30;
      m.cgroup_kernel_reclaimable = 23ull << 30;
      m.cgroup_available = tight_snap ? (128ull << 20) : (16ull << 30);
      m.cgroup_non_file_available = m.cgroup_available;
      m.cgroup_pinnable_available = 24ull << 30;
      m.total = m.cgroup_limit;
      m.available = m.cgroup_available;
      m.process_anon = 96ull << 20;
      m.process_file = 32ull << 20;
      m.process_rss = 128ull << 20;
      return m;
    });
    setup();
    Engine wp;
    EngineOptions eo = options("");
    eo.ram_reserve = 128ull << 20;
    if (!wp.load(model, eo, &err)) {
      check(false, "request plans: warm-pool snapshot refusal: load: " + err);
      return;
    }
    Session ws(&wp);
    if (!ws.init(&err)) {
      check(false, "request plans: warm-pool snapshot refusal: session: " + err);
      return;
    }
    request(ws, short_prompt, 8, &r);  // populate session state so state_bytes > 0
    Engine::PlanQuery lq;
    lq.prompt = static_cast<int>(long_prompt.size());
    lq.reused = 8;
    lq.expected_length = lq.prompt + 32;
    const int at = wp.plan_facts(ws.plan()).experts;
    const Engine::PlanEstimate est = wp.plan_estimate(lq, ws.plan());
    tight_snap = true;  // pageable room = 128 MiB - 128 MiB = 0, pinned room = 24 GiB - 128 MiB >> est.state_bytes
    const int saves_before = g_save_calls;
    GenerateRequest gr;
    gr.prompt = long_prompt;
    gr.max_new_tokens = 32;
    wp.generation_began();
    std::string note;
    const bool moved = wp.plan_boundary(ws, gr, 8, &note);
    wp.generation_ended();
    check(est.ok && est.experts != at && est.state_bytes > 0 && !moved && g_save_calls == saves_before &&
              note.find("does not fit in the host memory free") != std::string::npos,
          "plan_boundary refuses state snapshot when pageable host room is 0 despite 24 GiB warm driver pool (" +
              note + ")");
  }
  {  // A move's state priced at the target's K/V a reused position (state_bytes) but saved whole: the checkpoint's own
     // size goes against the host room before any of it is allocated (bug hunt A, 7).  Host room 64 MiB past the
     // price, the checkpoint 128 MiB past it: refused, nothing saved, the session decoding on its own sequence.
     // Before, the admission passed on the price and the save allocated the whole checkpoint.
    uint64_t room = 0;  // 0: the machine's
    const os::ScopedHostMemoryForTest priced_room([&] {
      os::HostMemory m;
      m.total = m.host_total = 64ull << 30;
      m.available = m.host_available = room ? room : (32ull << 30);
      m.min_free = 64ull << 20;
      m.watermark_headroom = 16ull << 20;
      return m;
    });
    setup();
    Engine sb;
    EngineOptions eo = options("");
    eo.ram_reserve = 0;
    if (!sb.load(model, eo, &err)) {
      check(false, "request plans: checkpoint past its price: load: " + err);
      return;
    }
    Session bs(&sb);
    if (!bs.init(&err)) {
      check(false, "request plans: checkpoint past its price: session: " + err);
      return;
    }
    request(bs, short_prompt, 8, &r);
    Engine::PlanQuery lq;
    lq.prompt = static_cast<int>(long_prompt.size());
    lq.reused = 8;
    lq.expected_length = lq.prompt + 32;
    const int at = sb.plan_facts(bs.plan()).experts;
    const Engine::PlanEstimate est = sb.plan_estimate(lq, bs.plan());
    room = est.state_bytes + (64ull << 20);
    g_snapshot_bytes_more = 128ull << 20;
    const int saves_before = g_save_calls;
    GenerateRequest gr;
    gr.prompt = long_prompt;
    gr.max_new_tokens = 32;
    sb.generation_began();
    std::string note;
    const bool moved = sb.plan_boundary(bs, gr, 8, &note);
    sb.generation_ended();
    g_snapshot_bytes_more = 0;
    room = 0;
    const bool decodes = bs.seq() != nullptr && request(bs, short_prompt, 4, &r).size() == 4;
    check(est.ok && est.experts != at && est.state_bytes > 0 && !moved && g_save_calls == saves_before && decodes,
          "a checkpoint past the move's price and the host room: refused before it is saved, the session decoding (" +
              note + ")");
  }
  {  // A move down undone, its way back refused once by the driver (a remap, for a moment): the same count again,
     // not a step down (it walked the split down on any error)
    setup();
    Engine rw;
    if (!rw.load(model, options(""), &err)) {
      check(false, "request plans: remap refused: load: " + err);
      return;
    }
    Session rs(&rw);
    if (!rs.init(&err)) {
      check(false, "request plans: remap refused: session: " + err);
      return;
    }
    Engine::PlanQuery sq;
    sq.prompt = 24;
    sq.expected_length = 32;
    Engine::PlanEstimate fewer = rw.plan_estimate(sq, rs.plan());
    const int at = rw.plan_facts(rs.plan()).experts;
    fewer.experts = at - 1;
    fewer.in_place = false;
    fewer.request_ms = 1e300;
    Engine::PlanChange rc;
    g_fail_seqs_on_move = 1;  // the session refused beside the new split: the move undone
    g_remap_refusals = 1;     // and the way back up refused once
    rw.plan_move(rs, fewer, {}, "test: a remap refused on the way back", &rc);
    g_remap_refusals = 0;
    g_seq_failures = 0;
    const int recorded = rw.plan_facts(rs.plan()).experts;
    check(at > 0 && rs.seq() && rw.plan_dynamic() && recorded == at && int(g_used_experts) - 1 == at &&
              rc.why.find("the split undone") != std::string::npos &&
              rc.why.find("undone to") == std::string::npos,
          "a remap refused on the way back: the same count again, back at " + std::to_string(at) + " (" +
              std::to_string(recorded) + " recorded, " + std::to_string(int(g_used_experts) - 1) +
              " on the device; " + rc.why + ")");
  }
  {  // A move whose residency query fails with an error: refused before anything moved, and not the plan from there again
    setup();
    Engine qe;
    if (!qe.load(model, options(""), &err)) {
      check(false, "request plans: query error: load: " + err);
      return;
    }
    Session qs(&qe);
    if (!qs.init(&err)) {
      check(false, "request plans: query error: session: " + err);
      return;
    }
    Engine::PlanQuery lq;
    lq.prompt = 3500;
    lq.expected_length = 3532;
    const Engine::PlanEstimate go = qe.plan_estimate(lq, qs.plan());
    g_query_errors = 1;
    Engine::PlanChange qc;
    const bool moved = qe.plan_move(qs, go, long_prompt, "test: the query failed", &qc);
    g_query_errors = 0;
    const Engine::PlanEstimate next = qe.plan_estimate(lq, qs.plan());
    check(go.ok && go.experts != 3 && !moved && qs.seq() && qe.plan_dynamic() &&
              !(next.experts == go.experts && next.device_positions == go.device_positions &&
                next.copies_host == go.copies_host),
          "a failed residency query: the move refused, not the plan from there again (" + qc.why + ")");
  }
  {  // A move's price, measured: the load's seed (one expert a layer down and back) gives the pages' rate (here a
     // relocation's 40 ms of driver work, the call's whole time).  The price follows the recent moves' measurements:
     // two moves ten times slower than their pages' price (the device slowed) raise it, and three normal ones after
     // them bring it back (it kept the most one took for the rest of the load: one move another program slowed priced
     // every later one at it, and plans stopped moving).  At the copy rate alone a 104 -> 105 move was priced 7 ms and
     // took 1.90 s.
    setup();
    g_residency_ms = 40.0;
    Engine m;
    if (!m.load(model, options(""), &err)) {
      check(false, "request plans: priced: load: " + err);
      return;
    }
    Session ps(&m);
    if (!ps.init(&err)) {
      check(false, "request plans: priced: session: " + err);
      return;
    }
    Engine::PlanQuery lq;
    lq.prompt = 3500;
    lq.expected_length = 3532;
    const Engine::PlanEstimate go = m.plan_estimate(lq, ps.plan());
    const double seeded = go.switch_ms;
    const int at = m.plan_facts(ps.plan()).experts, moved_experts = std::abs(go.experts - at);
    // Forced moves between the load's split and the long request's, `n` of them, each `ms` of driver work.
    std::string why;
    auto moves = [&](int n, double ms) {
      g_residency_ms = ms;
      for (int k = 0; k < n; ++k) {
        Engine::PlanEstimate t = m.plan_estimate(lq, ps.plan());
        t.experts = m.plan_facts(ps.plan()).experts == at ? go.experts : at;
        t.request_ms = 1e300;
        Engine::PlanChange c;
        m.plan_move(ps, t, long_prompt, "test: a move", &c);
        why = c.why;
      }
      g_residency_ms = 40.0;
    };
    auto price = [&] {  // an expert move's price from the load's split to the long request's
      if (m.plan_facts(ps.plan()).experts != at) moves(1, 40.0);
      return m.plan_estimate(lq, ps.plan()).switch_ms;
    };
    moves(2, 1200.0);  // slower: out and back
    const double slowed = price();
    moves(4, 40.0);  // normal: out, back, out, back
    const double again = price();
    const double expected_seeded = 40.0 * moved_experts;
    check(go.ok && moved_experts > 0 && std::abs(seeded - expected_seeded) < 1e-6 &&
              std::abs(slowed - 1200.0) < 1e-6 && std::abs(again - expected_seeded) < 1e-6,
          "a move's price from the seed (" + std::to_string(int(seeded)) + " ms for " + std::to_string(moved_experts) +
              " experts a layer), raised by moves ten times slower (" + std::to_string(int(slowed)) +
              " ms), back with normal ones (" + std::to_string(int(again)) + " ms; " + why + ")");
  }
  {  // A grow that stops part way (pages moved), its way back down refused before a page moved (no host room): the
     // split was the one it left, which the pages are not at; now unknown there, the next count down lands one
    setup();
    g_allocator_experts = 2;  // an open finding room for two at most: a grow of two can stop half way
    Engine pw;
    if (!pw.load(model, options(""), &err)) {
      check(false, "request plans: partial grow: load: " + err);
      return;
    }
    Session ps(&pw);
    if (!ps.init(&err)) {
      check(false, "request plans: partial grow: session: " + err);
      return;
    }
    Engine::PlanQuery sq;
    sq.prompt = 24;
    sq.expected_length = 32;
    Engine::PlanEstimate more = pw.plan_estimate(sq, ps.plan());
    const int at = pw.plan_facts(ps.plan()).experts;
    more.experts = at + 2;
    more.request_ms = 1e300;
    g_partial_grows = 1;    // the way out stops at at + 1
    g_shrink_refusals = 1;  // the way back's first call moves nothing
    Engine::PlanChange pc;
    pw.plan_move(ps, more, {}, "test: a grow stopped part way", &pc);
    g_partial_grows = g_shrink_refusals = 0;
    const int recorded = pw.plan_facts(ps.plan()).experts;
    check(at >= 1 && at + 2 <= 4 && ps.seq() && recorded == int(g_used_experts) - 1 && recorded != at + 1,
          "a grow stopped part way, its way back refused: the split recorded is where the pages are (" +
              std::to_string(recorded) + " recorded, " + std::to_string(int(g_used_experts) - 1) +
              " on the device; " + pc.why + ")");
    // Its why names the backend's refusal once, as the backend gave it (the device's or the host's room: a Windows
    // pinned budget stops it as well), where it said "the device was short part way" and then again after "; ;".
    const std::string short_note = "short of room part way (set_expert_residency: no room for the next expert page";
    const size_t first = pc.why.find(short_note);
    check(first != std::string::npos && pc.why.find(short_note, first + 1) == std::string::npos &&
              pc.why.find("; ;") == std::string::npos && pc.why.find("the device was short") == std::string::npos,
          "a grow stopped part way: its why names the backend's refusal once: " + pc.why);
  }
  {  // A move of the session's placement alone (no expert page) does not price the pages: its time (here its sequence
     // made 150 ms slower) is a move's relayout time, not the residency's overrun.  It drove the scale to its cap of 8
     // before (priced against the seed's fixed time, a call's overhead), every later page priced eight times over.
    setup();
    g_residency_ms = 40.0;
    Engine lo;
    if (!lo.load(model, options(""), &err)) {
      check(false, "request plans: placement alone: load: " + err);
      return;
    }
    Session ls(&lo);
    if (!ls.init(&err)) {
      check(false, "request plans: placement alone: session: " + err);
      return;
    }
    Engine::PlanQuery lq;
    lq.prompt = 3500;
    lq.expected_length = 3532;
    const Engine::PlanEstimate pages = lo.plan_estimate(lq, ls.plan());
    Engine::PlanEstimate placement = pages;
    placement.experts = lo.plan_facts(ls.plan()).experts;  // the split it is at: the placement alone moves
    placement.request_ms = 1e300;
    g_seq_ms = 150.0;
    Engine::PlanChange pc;
    const bool moved = lo.plan_move(ls, placement, long_prompt, "test: the placement alone", &pc);
    g_seq_ms = 0.0;
    const Engine::PlanEstimate after = lo.plan_estimate(lq, ls.plan());
    check(pages.ok && pages.experts != placement.experts && moved && pc.pages == 0 && after.experts == pages.experts &&
              std::abs(after.switch_ms - (pages.switch_ms + 150.0)) < 1e-6,
          "a move of the placement alone prices no page: the expert move's " + std::to_string(int(pages.switch_ms)) +
              " ms before it, " + std::to_string(int(after.switch_ms)) + " ms after (its relayout time added; " +
              pc.why + ")");
    // The first move's relayout time apart (it may carry a first capture): two moves of the placement alone at a
    // normal pace after it bring the price back.
    g_seq_ms = 5.0;
    for (int k = 0; k < 2; ++k) {
      Engine::PlanEstimate again = lo.plan_estimate(lq, ls.plan());
      again.experts = lo.plan_facts(ls.plan()).experts;
      again.request_ms = 1e300;
      lo.plan_move(ls, again, long_prompt, "test: the placement alone again", &pc);
    }
    g_seq_ms = 0.0;
    const Engine::PlanEstimate settled = lo.plan_estimate(lq, ls.plan());
    check(std::abs(settled.switch_ms - (pages.switch_ms + 5.0)) < 1e-6,
          "the relayout time back with normal moves (" + std::to_string(int(settled.switch_ms)) + " ms, " +
              std::to_string(int(pages.switch_ms)) + " before the slow one)");
  }
  {  // Before any move was measured, a move placed anew is priced its sequence made again at the time the session's
     // own sequence took (Session::init): priced at nothing, an Inkling-2-Mini 128K session's 0.37 s let a permanent
     // plan beat a loan by the switch it underpriced.  A move's own measurement replaces it.
    setup();
    g_residency_ms = 40.0;
    Engine sp;
    if (!sp.load(model, options(""), &err)) {
      check(false, "request plans: sequence prior: load: " + err);
      return;
    }
    const double unmade = sp.loan_link().relayout_ms;
    g_seq_ms = 120.0;
    Session ss(&sp);
    const bool made = ss.init(&err);
    g_seq_ms = 0.0;
    if (!made) {
      check(false, "request plans: sequence prior: session: " + err);
      return;
    }
    check(unmade == 0 && std::abs(sp.loan_link().relayout_ms - 120.0) < 1e-6,
          "a move's relayout priced at the session's sequence time before any move (" +
              std::to_string(sp.loan_link().relayout_ms) + " ms)");
    Engine::PlanQuery sq;
    sq.prompt = 3500;
    sq.expected_length = 3532;
    Engine::PlanEstimate placement = sp.plan_estimate(sq, ss.plan());
    const double priced = placement.in_place ? 120.0 : placement.switch_ms;  // in place: no sequence made
    placement.experts = sp.plan_facts(ss.plan()).experts;  // the placement alone moves
    placement.request_ms = 1e300;
    g_seq_ms = 30.0;
    Engine::PlanChange pc;
    const bool moved = sp.plan_move(ss, placement, long_prompt, "test: a measured relayout", &pc);
    g_seq_ms = 0.0;
    check(priced >= 120.0 && moved && pc.epoch > 0 && std::abs(sp.loan_link().relayout_ms - 30.0) < 1e-6,
          "the move's own relayout replaces the sequence's prior (" + std::to_string(sp.loan_link().relayout_ms) +
              " ms; " + pc.why + ")");
  }
  {  // Only what is known: a fresh engine's estimate counts no later request (the rule's EWMA is the recorded
     // requests'), and prices no reply past the first token where the request names no max tokens; a recorded request
     // gives both, its reply's length the EWMA's.
    setup();
    Engine fe;
    if (!fe.load(model, options(""), &err)) {
      check(false, "request plans: recorded requests: load: " + err);
      return;
    }
    Session fs(&fe);
    if (!fs.init(&err)) {
      check(false, "request plans: recorded requests: session: " + err);
      return;
    }
    Engine::PlanQuery named, unnamed;
    named.prompt = unnamed.prompt = 3500;
    named.expected_length = 3532;
    const Engine::PlanEstimate fresh = fe.plan_estimate(named, fs.plan());
    const Engine::PlanEstimate fresh_reply = fe.plan_estimate(unnamed, fs.plan());
    const bool moves = fresh.experts != fe.plan_facts(fs.plan()).experts;
    fe.plan_observe(fe.plan_facts(fs.plan()), 0, 3500, 32, flyx_usage{});
    const Engine::PlanEstimate recorded = fe.plan_estimate(named, fs.plan());
    const Engine::PlanEstimate recorded_reply = fe.plan_estimate(unnamed, fs.plan());
    check(fresh.ok && moves && fresh.later_ms == 0 && recorded.ok && recorded.experts == fresh.experts &&
              recorded.later_ms > 0,
          "no later request assumed before one is recorded (" + std::to_string(fresh.later_ms) + " ms), the recorded "
              "one's gain after (" + std::to_string(recorded.later_ms) + " ms)");
    check(fresh.span.end == 3532 && fresh_reply.span.end == 3500 && recorded_reply.span.end == 3532,
          "the reply priced at the request's max tokens, else none before a reply is recorded, then the recorded "
          "replies' length (" + std::to_string(fresh_reply.span.end - 3500) + " then " +
              std::to_string(recorded_reply.span.end - 3500) + " tokens)");
    // A request whose rounds took far longer than their priced reads, at the split the plan holds: that alone cannot
    // say whether its reads or its compute were slower, so a split's decode keeps its price (the ridges put half of it
    // on the reads, and every split with fewer experts was priced that much slower).
    flyx_usage slow{};
    slow.rounds = 64;
    slow.new_tokens = 64;
    slow.decode_ms = 64 * 1000.0;
    fe.plan_observe(fe.plan_facts(fs.plan()), 0, 3500, 64, slow);
    const Engine::PlanEstimate slow_rounds = fe.plan_estimate(named, fs.plan());
    check(recorded.current_cost.decode_ms > 0 &&
              std::abs(slow_rounds.current_cost.decode_ms - recorded.current_cost.decode_ms) <=
                  1e-9 * recorded.current_cost.decode_ms,
          "rounds at one split leave the reads at their price (decode " +
              std::to_string(recorded.current_cost.decode_ms) + " ms, after slow rounds " +
              std::to_string(slow_rounds.current_cost.decode_ms) + " ms)");
  }
  {  // A session's state transfer rate (state_bytes_per_ms) follows the recent moves' lower median (window size 8)
     // rather than keeping the slowest move forever: two slow state snapshots raise the state part of switch_ms,
     // four normal moves bring it back down, and later moves age out the oldest slow samples from the 8-move window.
    setup();
    g_residency_ms = 10.0;
    g_snapshot_ms = 2.0;  // deterministic calibration state_ms during load
    Engine st;
    if (!st.load(model, options(""), &err)) {
      check(false, "request plans: state rate window: load: " + err);
      return;
    }
    const uint64_t calib_bytes = g_last_snapshot_bytes;
    Session ss(&st);
    if (!ss.init(&err)) {
      check(false, "request plans: state rate window: session: " + err);
      return;
    }
    request(ss, short_prompt, 8, &r);  // populate resident state so plan_move saves and reloads it
    Engine::PlanQuery lq_no_state, lq_state;
    lq_no_state.prompt = lq_state.prompt = 3500;
    lq_no_state.expected_length = lq_state.expected_length = 3532;
    lq_state.reused = int(ss.resident_tokens());
    const int at = st.plan_facts(ss.plan()).experts;
    const int target = st.plan_estimate(lq_state, ss.plan()).experts;
    auto do_moves = [&](int n, double snap_ms) {
      g_snapshot_ms = snap_ms;
      for (int k = 0; k < n; ++k) {
        Engine::PlanEstimate t = st.plan_estimate(lq_state, ss.plan());
        t.experts = st.plan_facts(ss.plan()).experts == at ? target : at;
        t.request_ms = 1e300;
        Engine::PlanChange c;
        st.plan_move(ss, t, short_prompt, "test: state rate move", &c);
      }
      g_snapshot_ms = 0.0;
    };
    uint64_t state_bytes = 0;
    auto state_part_ms = [&] {
      if (st.plan_facts(ss.plan()).experts != at) do_moves(1, 2.0);
      const Engine::PlanEstimate a = st.plan_estimate(lq_no_state, ss.plan());
      const Engine::PlanEstimate b = st.plan_estimate(lq_state, ss.plan());
      check(a.ok && b.ok && a.experts == b.experts && b.state_bytes > 0,
            "state rate window: state query matches split and prices state bytes");
      state_bytes = b.state_bytes;
      return b.switch_ms - a.switch_ms;
    };
    // Initial window: [F0] (calib at 2 ms).
    const double before_state = state_part_ms();
    // Window [F0, S, S] (size 3): lower_median index 1 -> S (200 ms).
    do_moves(2, 200.0);
    const uint64_t move_bytes = g_last_snapshot_bytes;
    const double slowed_state = state_part_ms();
    // Window [F0, S, S, N, N, N, N] (size 7): lower_median index 3 -> N (2 ms).
    do_moves(4, 2.0);
    const double recovered_state = state_part_ms();
    // Window [S, S, N, N, N, N, S, S] (size 8, F0 evicted): lower_median index 3 -> S (200 ms).
    do_moves(2, 200.0);
    const double re_slowed_state = state_part_ms();
    // Window [N, N, N, N, S, S, N, N] (size 8, oldest 2 slow evicted): lower_median index 3 -> N (2 ms).
    do_moves(2, 2.0);
    const double evicted_state = state_part_ms();
    const double expected_before = calib_bytes ? 2.0 * double(state_bytes) / double(calib_bytes) : 0.0;
    const double expected_slow = move_bytes ? 200.0 * double(state_bytes) / double(move_bytes) : 0.0;
    const double expected_normal = move_bytes ? 2.0 * double(state_bytes) / double(move_bytes) : 0.0;
    auto near = [](double got, double want) { return std::abs(got - want) <= 1e-6 * std::max(1.0, want); };
    check(target != at && calib_bytes > 0 && move_bytes > 0 && near(before_state, expected_before) &&
              near(slowed_state, expected_slow) && near(recovered_state, expected_normal) &&
              near(re_slowed_state, expected_slow) && near(evicted_state, expected_normal),
          "state_bytes_per_ms rolling window: before " + std::to_string(int(before_state)) + " ms (want " +
              std::to_string(int(expected_before)) + "), after 2 slow moves " + std::to_string(int(slowed_state)) +
              " ms (want " + std::to_string(int(expected_slow)) + "), recovered after 4 normal moves to " +
              std::to_string(int(recovered_state)) + " ms (want " + std::to_string(int(expected_normal)) +
              "), re-slowed " + std::to_string(int(re_slowed_state)) + " ms, evicted " +
              std::to_string(int(evicted_state)) + " ms");
  }
  {  // The seed's way back refused for a moment (the driver's remap): the same count again, the load's split recorded
     // where the pages are.  Refused every time: plans off, the weights' lease following what the device holds (one
     // expert a layer fewer), as a plan's way back does (it warned and went on, the split recorded one the pages were
     // not at).
    setup();
    uint64_t lease = 0;
    {
      Engine plain;
      if (!plain.load(model, options(""), &err)) return check(false, "request plans: seed: load: " + err);
      lease = plain.budget().weights.bytes();
    }
    setup();
    g_remap_refusals = 1;
    Engine once;
    if (!once.load(model, options(""), &err)) return check(false, "request plans: seed refused once: load: " + err);
    const int recorded = once.plan_facts(once.full_session()).experts;
    check(once.plan_dynamic() && recorded == 3 && int(g_used_experts) - 1 == 3 && once.budget().weights.bytes() == lease,
          "the seed's way back refused once: the same count again, 3 experts recorded and on the device (" +
              std::to_string(int(g_used_experts) - 1) + ")");
    setup();
    g_remap_refusals = 5;
    Engine never;
    if (!never.load(model, options(""), &err)) return check(false, "request plans: seed refused: load: " + err);
    check(!never.plan_dynamic() && never.plan_dynamic_off().find("did not come back") != std::string::npos &&
              int(g_used_experts) - 1 == 2 && never.budget().weights.bytes() + g_expert_bytes == lease,
          "the seed's way back refused every time: plans off, the lease following the device (" +
              std::to_string(never.budget().weights.bytes() >> 20) + " MiB, " + std::to_string(lease >> 20) +
              " at the load's split; " + never.plan_dynamic_off() + ")");
    // The seed's way back finding the device's context failed (FLYX_ERR_DEVICE, memory() answering it from then on):
    // the load fails with the backend's message.  Before, it loaded with the plans off, and every request to it was
    // then refused for memory (memory()'s failure counted no room).
    setup();
    g_residency_loses_context = true;
    Engine lost;
    err.clear();
    const bool loaded = lost.load(model, options(""), &err);
    const std::string lost_why =
        "the GPU failed during the load: the GPU's CUDA context failed (cudaErrorIllegalAddress";
    check(!loaded && g_context_lost && err.rfind(lost_why, 0) == 0,
          "the seed's way back finding the device's context failed: the load fails (" + err + ")");
  }
  {  // the options that give the placement keep it
    setup();
    Engine pinned;
    EngineOptions eo = options("");
    eo.gpu_experts = 3;
    if (!pinned.load(model, eo, &err)) {
      check(false, "request plans: --gpu-experts load: " + err);
      return;
    }
    check(!pinned.plan_dynamic() && pinned.plan_dynamic_off() == "--gpu-experts gives the split",
          "--gpu-experts: the load's plan throughout");
  }
}

// A move down that the host stops part way (FLYX_ERR_OOM after the first page: on Windows the pinned budget, which the
// sessions' checkpoints share): undone, and no split as small chosen again from there, for any session and whatever
// the device has free, until the sessions hold less host memory.  Before, a refusal short of room blocked only moves up
// with the device's room as it was, so each new request on Qwen4-35B UD-Q5_K_XL beside another session moved pages
// down and back again (292, 160, then 80 pages, 0.2 to 0.6 s each).
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void request_plans_host_short(const std::string& model, flyx_backend_api* delegated) {
  (void)delegated;
  std::string err;
  request_plans_setup();
  g_session_host_bytes = 16ull << 20;  // every session's checkpoints in host memory
  g_free_vram += 1024 * g_seq_per_ctx_bytes + (64ull << 20);  // two full-context sessions planned
  Engine u;
  if (!u.load(model, request_plans_options(""), &err, 2)) return check(false, "host-short shrink: load: " + err);
  Session us(&u);
  auto other = std::make_unique<Session>(&u);
  if (!us.init(&err) || !other->init(&err)) return check(false, "host-short shrink: sessions: " + err);
  const int at = u.plan_facts(us.plan()).experts;
  Engine::PlanQuery sq;
  sq.prompt = 24;
  sq.expected_length = 32;
  auto point = [&](const Session& s, int experts) {
    const Engine::PlanEstimate e = u.plan_estimate(sq, s.plan());
    return plan::PlanPoint{experts, e.device_positions, e.copies_host, e.strata_from, e.rows};
  };
  // One expert a layer down, its first page out and the host short of the next: back at the split it left.
  auto move_down = [&](const std::string& what) {
    Engine::PlanEstimate down = u.plan_estimate(sq, us.plan());
    down.experts = at - 1;
    down.request_ms = 1e300;
    g_partial_shrink = true;
    Engine::PlanChange c;
    u.plan_move(us, down, {}, "test: " + what, &c);
    const bool stopped = !g_partial_shrink;
    g_partial_shrink = false;
    const bool back = u.plan_facts(us.plan()).experts == at &&
                      std::all_of(g_layer_experts.begin(), g_layer_experts.end(), [&](int n) { return n == at; });
    check(at >= 2 && stopped && c.epoch == 0 && us.seq() && back &&
              c.why.find("short of room part way (set_expert_residency: out of host memory") != std::string::npos,
          "host-short shrink, " + what + ": stopped part way and undone, back at " + std::to_string(at) +
              " experts a layer (" + c.why + ")");
  };
  move_down("two sessions");
  const bool same = u.plan_refused(us.plan(), point(us, at - 1));
  const bool fewer = u.plan_refused(us.plan(), point(us, at - 2));
  const bool more = u.plan_refused(us.plan(), point(us, at + 1));
  const bool beside = u.plan_refused(other->plan(), point(*other, at - 1));
  check(same && fewer && !more && beside,
        "host-short shrink: no split as small chosen again from there (" + std::to_string(at - 1) + ": " +
            (same ? "refused" : "chosen") + ", " + std::to_string(at - 2) + ": " + (fewer ? "refused" : "chosen") +
            ", the other session's " + (beside ? "refused" : "chosen") + "), a move up still chosen (" +
            (more ? "refused" : "chosen") + ")");
  // The other session gone (its host memory given back): the move down is asked again.
  const uint64_t host_with_two = u.host_in_use();
  other.reset();
  check(u.host_in_use() < host_with_two && !u.plan_refused(us.plan(), point(us, at - 1)),
        "host-short shrink: a session gone, its host memory back (" + std::to_string(host_with_two >> 20) + " -> " +
            std::to_string(u.host_in_use() >> 20) + " MiB), the move down asked again");
  // Refused again with one session, then a new session beside it: its device room (another lease) does not make the
  // move down worth trying again, nor does the session asking.
  move_down("one session");
  const uint64_t free_with_one = u.ledger().available();
  Session third(&u);
  if (!third.init(&err)) return check(false, "host-short shrink: a new session: " + err);
  const uint64_t free_with_two = u.ledger().available();
  check(free_with_two + (256ull << 20) < free_with_one && u.plan_refused(us.plan(), point(us, at - 1)) &&
            u.plan_refused(third.plan(), point(third, at - 1)),
        "host-short shrink: a new session (the device's free memory " + std::to_string(free_with_one >> 20) + " -> " +
            std::to_string(free_with_two >> 20) + " MiB) still finds the move down refused, for either session");
}

void request_plans_link_rate(const std::string& model, flyx_backend_api* delegated) {
  auto setup = request_plans_setup;
  auto options = request_plans_options;
  std::string err;
  {  // Measured H2D link rate (ABI 65): probed fresh on every load that places experts, dense layers, or K/V in host
     // memory (no disk cache), skipped completely on fully resident loads, wired into dyn_.link.bytes_per_ms (scaling
     // plan_estimate's request_ms and Policy A's switch_pays), with 16 GB/s fallback when NULL or failed.
    const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
    auto set_dir = [](const std::string& v) {
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, v.c_str());
#else
      if (v.empty()) unsetenv(env::kStrataProfileDir);
      else setenv(env::kStrataProfileDir, v.c_str(), 1);
#endif
    };
    const std::string dir = (std::filesystem::temp_directory_path() / "flyx-elastic-link-rate").string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    struct RestoreDir {
      std::string saved;
      std::string dir;
      flyx_backend_api* api;
      ~RestoreDir() {
        api->link_rate = nullptr;
        std::error_code e;
        std::filesystem::remove_all(dir, e);
#if defined(_WIN32)
        _putenv_s(env::kStrataProfileDir, saved.c_str());
#else
        if (saved.empty()) unsetenv(env::kStrataProfileDir);
        else setenv(env::kStrataProfileDir, saved.c_str(), 1);
#endif
      }
    } restore{saved_dir, dir, delegated};

    Engine::PlanQuery lq;
    lq.prompt = 3500;
    lq.expected_length = 3532;
    // Decode-only query (reused == prompt): isolates link-rate scaling from prefill pass_ms wall-clock timing.
    Engine::PlanQuery dq = lq;
    dq.reused = 3500;

    // 1. Probe scope: fully resident dense and MoE loads skip link_rate completely (0 calls).
    delegated->link_rate = hook_link_rate;
    set_dir(dir);
    {
      setup();
      g_expert_caps = false;
      g_layer_caps = false;
      g_allocator_experts = -1;
      g_free_vram = 12ull << 30;  // ample for all weights + full 4096 GPU K/V
      g_link_rate_bytes_per_ms = 64e6;
      Engine e_dense;
      const bool ok = e_dense.load(model, options(""), &err);
      check(ok && g_link_rate_calls == 0 && e_dense.link_bytes_per_ms() == 0.0,
            "link_rate scope: fully resident dense load skips probe (calls=" + std::to_string(g_link_rate_calls) +
                "): " + err);
    }
    {
      setup();
      g_allocator_experts = -1;
      g_free_vram = 12ull << 30;  // ample for all 4 experts + full 4096 GPU K/V
      g_link_rate_bytes_per_ms = 64e6;
      Engine e_moe;
      const bool ok = e_moe.load(model, options(""), &err);
      check(ok && g_link_rate_calls == 0 && e_moe.link_bytes_per_ms() == 0.0,
            "link_rate scope: fully resident MoE load skips probe (calls=" + std::to_string(g_link_rate_calls) +
                "): " + err);
    }

    // 2. Probe scope: offloaded dense layers, explicit host K/V, and automatic host K/V spill each probe once.
    {
      setup();
      g_expert_caps = false;
      g_layer_caps = true;
      g_allocator_experts = -1;
      g_free_vram = 12ull << 30;
      g_link_rate_bytes_per_ms = 64e6;
      EngineOptions eo = options("");
      eo.gpu_layers = 2;
      Engine e_layers;
      const bool ok = e_layers.load(model, eo, &err);
      check(ok && g_link_rate_calls == 1 && e_layers.link_bytes_per_ms() == 64e6,
            "link_rate scope: offloaded dense layers probe once (calls=" + std::to_string(g_link_rate_calls) +
                "): " + err);
    }
    {
      setup();
      g_expert_caps = false;
      g_layer_caps = false;
      g_allocator_experts = -1;
      g_free_vram = 12ull << 30;
      g_link_rate_bytes_per_ms = 64e6;
      EngineOptions eo = options("");
      eo.kv_gpu = 512;
      Engine e_kv_explicit;
      const bool ok = e_kv_explicit.load(model, eo, &err);
      check(ok && g_link_rate_calls == 1 && e_kv_explicit.link_bytes_per_ms() == 64e6,
            "link_rate scope: explicit host K/V probes once (calls=" + std::to_string(g_link_rate_calls) +
                "): " + err);
    }
    {
      setup();
      g_expert_caps = false;
      g_layer_caps = false;
      g_allocator_experts = -1;
      // Weights fit on GPU, but free VRAM holds only ~1024 of 4096 K/V positions, spilling K/V to host automatically.
      g_link_rate_bytes_per_ms = 64e6;
      Engine e_kv_spill;
      const bool ok = e_kv_spill.load(model, options(""), &err);
      check(ok && e_kv_spill.kv_layout().device_positions < 4096 && g_link_rate_calls == 1 &&
                e_kv_spill.link_bytes_per_ms() == 64e6,
            "link_rate scope: automatic host K/V spill probes once (calls=" + std::to_string(g_link_rate_calls) +
                "): " + err);
    }

    // 3. NULL link_rate: fallback to 16 GB/s.
    delegated->link_rate = nullptr;
    double fallback_ms = 0;
    {
      setup();
      Engine e_null;
      check(e_null.load(model, options(""), &err) && e_null.link_bytes_per_ms() == 0.0,
            "link_rate NULL: uses fallback (0 stored): " + err);
      Session sn(&e_null);
      check(sn.init(&err), "link_rate NULL: session: " + err);
      const Engine::PlanEstimate est = e_null.plan_estimate(dq, sn.plan());
      fallback_ms = est.request_ms;
      check(est.ok && fallback_ms > 0, "link_rate NULL: plan_estimate produces positive request_ms");
    }

    // 4. Failing link_rate: falls back to 16 GB/s and still loads cleanly.
    delegated->link_rate = hook_link_rate;
    {
      setup();
      g_link_rate_rc = -1;
      Engine e_fail;
      check(e_fail.load(model, options(""), &err) && g_link_rate_calls == 1 && e_fail.link_bytes_per_ms() == 0.0,
            "link_rate failure: falls back to 16 GB/s: " + err);
      Session sf(&e_fail);
      check(sf.init(&err), "link_rate failure: session: " + err);
      const Engine::PlanEstimate est = e_fail.plan_estimate(dq, sf.plan());
      check(est.ok && std::abs(est.request_ms - fallback_ms) <= 1e-6 * fallback_ms,
            "link_rate failure: request_ms matches 16 GB/s fallback");
    }

    // 5. Measured link_rate: measured fresh on every offloaded load (no disk cache), scaling request_ms accordingly.
    {
      setup();
      g_link_rate_bytes_per_ms = 64e6;
      Engine e1;
      check(e1.load(model, options(""), &err) && g_link_rate_calls == 1 && e1.link_bytes_per_ms() == 64e6,
            "link_rate 64 GB/s: probed once and stored 64 GB/s: " + err);
      Session s1(&e1);
      check(s1.init(&err), "link_rate 64 GB/s: session: " + err);
      const Engine::PlanEstimate est1 = e1.plan_estimate(dq, s1.plan());
      check(est1.ok && std::abs(est1.request_ms * 4.0 - fallback_ms) <= 0.02 * fallback_ms,
            "link_rate 64 GB/s: dyn_.link.bytes_per_ms scales request_ms to 1/4 of 16 GB/s fallback");
    }
    bool wrote_link_cache = false;
    if (std::filesystem::exists(dir, ec)) {
      for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
        if (f.path().filename().string().rfind("link-rate-", 0) == 0) wrote_link_cache = true;
      }
    }
    check(!wrote_link_cache, "link_rate writes no link-rate-*.txt cache file to disk");
    {
      setup();
      g_link_rate_bytes_per_ms = 8e6;  // must be re-measured fresh on the next load
      Engine e2;
      check(e2.load(model, options(""), &err) && g_link_rate_calls == 1 && e2.link_bytes_per_ms() == 8e6,
            "link_rate fresh: next offloaded load re-measures 8 GB/s: " + err);
      Session s2(&e2);
      check(s2.init(&err), "link_rate fresh: session: " + err);
      const Engine::PlanEstimate est2 = e2.plan_estimate(dq, s2.plan());
      check(est2.ok && std::abs(est2.request_ms - fallback_ms * 2.0) <= 0.02 * fallback_ms,
            "link_rate 8 GB/s: request_ms doubles relative to 16 GB/s fallback");
    }

    // 6. Policy A switch_pays flips with measured link rate against the same measured switch cost.
    Engine::PlanEstimate est_slow, est_fast;
    {
      setup();
      g_residency_ms = 80.0;
      g_link_rate_bytes_per_ms = 16e6;
      Engine es;
      check(es.load(model, options(""), &err), "link_rate Policy A slow: load: " + err);
      Session ss(&es);
      check(ss.init(&err), "link_rate Policy A slow: session: " + err);
      est_slow = es.plan_estimate(lq, ss.plan());
    }
    {
      setup();
      g_residency_ms = 80.0;
      g_link_rate_bytes_per_ms = 512e6;
      Engine ef;
      check(ef.load(model, options(""), &err), "link_rate Policy A fast: load: " + err);
      Session sf(&ef);
      check(sf.init(&err), "link_rate Policy A fast: session: " + err);
      est_fast = ef.plan_estimate(lq, sf.plan());
    }
    check(est_slow.switch_pays && !est_fast.switch_pays && std::abs(est_slow.switch_ms - est_fast.switch_ms) < 1e-6,
          "link_rate Policy A: switch pays on 16 GB/s (" + std::to_string(int(est_slow.request_ms)) +
              " ms, switch " + std::to_string(int(est_slow.switch_ms)) + " ms) and stops paying on 512 GB/s (" +
              std::to_string(int(est_fast.request_ms)) + " ms, switch " + std::to_string(int(est_fast.switch_ms)) +
              " ms)");
  }
}

}  // namespace

// A request's plan changes the prefill passes' width with the residency (Engine::set_pass_rows): wider passes for
// fewer experts, then back, always whole passes of the load's own joined, so every width gives the load's bits.  On
// a device whose prefill buffers grow 1 MiB a row: the load keeps every expert and cuts its passes to 512 rows (the
// retry order); a move to 2 experts and 1,024-row passes widens the buffers and makes the session's sequence again
// for them; the way back to 4 experts and 512 rows moves in place (the session's sequence holds the rows, its
// placement the same), the buffers back to 512 rows.  Prompts whose last 1 to 16 rows the load's passes leave to a
// round keep them so at every width, and every request gives the tokens of the load's plan throughout.  A width the
// device refuses undoes the move.
void request_widths(const std::string& model, flyx_backend_api* delegated) {
  auto setup = [] {
    reset_hooks();
    g_expert_caps = g_mapped_experts = g_split_memory = true;
    g_model_experts = 4;
    g_target_bytes = 1ull << 30;
    g_expert_bytes = 256ull << 20;
    g_split_ws_per_row = 1ull << 20;
    g_seq_per_ctx_bytes = 64ull << 10;  // a 4,096-token session: 256 MB of K/V and 64 MB beside
    g_kv_row_bytes = 64ull << 10;
    g_total_vram = 16ull << 30;
    // every expert, a session and 640 rows of prefill buffers: 1,024-row passes leave no session room
    g_free_vram = g_target_bytes + 4 * g_expert_bytes + (320ull << 20) + (640ull << 20) +
                  plan::device_reserve(g_total_vram, os::gpu_memory_paged());
  };
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 4096;
  eo.kv_method = "exact";
  eo.kv_ram = 32ll << 30;  // the host's K/V and offloaded weights: a fixed budget, not what the machine has free now
  eo.speculative = false;
  eo.verbose = std::getenv("FLYX_TEST_VERBOSE") != nullptr;
  std::string err;
  auto request = [&](Session& s, std::vector<int32_t> prompt, int n, GenerateResult* res) {
    GenerateRequest rq;
    rq.prompt = std::move(prompt);
    rq.max_new_tokens = n;
    rq.ignore_eos = true;
    std::vector<int32_t> out;
    TextSink sink = [&](std::string_view, const int32_t* t, int k) {
      out.insert(out.end(), t, t + k);
      return true;
    };
    *res = {};
    if (generate(s, rq, sink, res, &err) != 0) check(false, "request widths: generate: " + err);
    return out;
  };
  auto prompt_of = [](int n) {  // no two share a first token: each prefills whole in the same session
    std::vector<int32_t> p(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) p[size_t(i)] = 3 + (i * 7 + n) % 40;
    return p;
  };
  // Prompts 1, 16 and 17 rows past four passes of the load's 512, and one of many passes.
  const std::vector<int> lengths = {2049, 2064, 2065, 3000};
  std::vector<std::vector<int32_t>> want;
  delegated->set_expert_residency = hook_set_residency;
  {
    setup();
    eo.backend_options = "plan_switch=off";
    Engine e;
    if (!e.load(model, eo, &err)) return check(false, "request widths: load: " + err);
    check(e.prefill_chunk() == 512 && e.prefill_base() == 512 && g_used_experts == 0,
          "the load keeps every expert and cuts its passes to 512 rows (" + std::to_string(e.prefill_chunk()) + ")");
    for (const int n : lengths) {
      Session s(&e);
      if (!s.init(&err)) return check(false, "request widths: session: " + err);
      GenerateResult r;
      want.push_back(request(s, prompt_of(n), 12, &r));
    }
  }
  setup();
  g_model_experts = 5;
  g_allocator_experts = 4;
  g_seq_row_bytes = 16ull << 10;
  // The requests' own plans price their prompts by the passes timed (plan_estimate), here on a fake clock: 1,024-row
  // passes 0.5% cheaper a row than 512-row ones, too little to pay a switch either way, and wider ones dearer, so the
  // requests keep the plans the test moves to (the tiny model's CPU passes, timed, made 512 rows the cheaper by more:
  // the requests moved back to them).
  const ScopedFakeClock clock;
  g_pass_ms_fn = [](int rows, int) { return rows <= 512 ? 100 : rows <= 1024 ? 199 : rows; };
  eo.backend_options = "";
  Engine e;
  if (!e.load(model, eo, &err)) return check(false, "request widths: load: " + err);
  if (!e.plan_dynamic()) return check(false, "request widths: plans off: " + e.plan_dynamic_off());
  Session s(&e);
  if (!s.init(&err)) return check(false, "request widths: session: " + err);
  const auto narrow_bill = e.full_session();
  // The move a long prompt's plan makes: 2 experts and 1,024-row passes (forced here: the tiny model's experts weigh
  // too little for the prices to choose it; request_plan_test has the prices).
  Engine::PlanQuery q;
  q.prompt = 3000;
  q.expected_length = 3012;
  q.session_rows = s.seq_rows();
  Engine::PlanEstimate wide = e.plan_estimate(q, s.plan());
  if (!wide.ok) return check(false, "request widths: estimate: " + wide.why);
  check(wide.rows == s.seq_rows() || (wide.device_positions == std::min(s.plan().layout.device_positions,
                                                                       s.plan().layout.max_ctx) &&
                                      wide.copies_host == std::min(s.plan().layout.copy_host, s.plan().size.copies)),
        "a plan changes the session's placement or its rows, never both (" + std::to_string(wide.rows) + " rows, " +
            std::to_string(wide.device_positions) + " positions on the GPU)");
  wide.experts = 2;
  wide.rows = 1024;
  wide.device_positions = s.plan().layout.device_positions;
  wide.copies_host = s.plan().layout.copy_host;
  wide.in_place = false;
  wide.request_ms = 1e300;  // any placement the room gives
  const int seqs = g_seq_new_calls;
  Engine::PlanChange c;
  const bool moved = e.plan_move(s, wide, prompt_of(3000), "test: wider", &c);
  flyx_memory_info mi{};
  e.api()->memory(e.bmodel(), &mi);
  check(moved && c.epoch == 1 && e.prefill_chunk() == 1024 && e.prefill_base() == 512 && g_used_experts == 3 &&
            mi.workspace == 1024 * g_split_ws_per_row && s.seq_rows() == 1024 && g_seq_new_calls == seqs + 1 &&
            c.to.find("1024-row prefill passes") != std::string::npos,
        "to 2 experts and 1,024-row passes: the buffers and the session's sequence made for them (" + c.to + "; " +
            std::to_string(mi.workspace >> 20) + " MiB of buffers)");
  flyx_seq_size resized{};
  e.api()->seq_size(e.bmodel(), &s.plan().layout, &resized);
  check(resized.device > narrow_bill.size.device && s.plan().size.device == resized.device &&
            e.full_session().size.device == resized.device,
        "widening rebills both the recreated sequence and the full-context admission plan");
  for (size_t i = 0; i < lengths.size(); ++i) {
    const int n = lengths[i], tail = n % 512;
    g_pass_rows.clear();
    GenerateResult r;
    const auto got = request(s, prompt_of(n), 12, &r);
    std::string passes;
    for (int rows : g_pass_rows) passes += " " + std::to_string(rows);
    const int last = tail > 0 && tail <= FLYX_MAX_ROWS ? tail : g_pass_rows.empty() ? 0 : g_pass_rows.back();
    check(got == want[i] && !g_pass_rows.empty() && g_pass_rows.back() == last && g_pass_rows.front() > 512,
          "at 1,024-row passes, a " + std::to_string(n) + "-token prompt: the load's plan's tokens, passes" + passes);
  }
  {  // A request continuing the session's state: placed anew only at its sequence's rows (a sequence made for other
     // rows takes no snapshot of the state), else in place or where it is.
    Engine::PlanQuery cq;
    cq.prompt = 3100;
    cq.reused = 3000;
    cq.expected_length = 3112;
    cq.session_rows = s.seq_rows();
    const Engine::PlanEstimate ce = e.plan_estimate(cq, s.plan());
    const bool stays = ce.experts == e.plan_facts(s.plan()).experts && ce.rows == e.prefill_chunk();
    check(ce.ok && (stays || ce.in_place || ce.rows == s.seq_rows()),
          "a continued state's plan: where it is, in place, or placed anew at its sequence's rows (" +
              std::to_string(ce.experts) + " experts, " + std::to_string(ce.rows) + "-row passes, in place " +
              std::to_string(ce.in_place) + ")");
  }
  // Back: 4 experts and the load's 512 rows, in place.
  Engine::PlanEstimate narrow = e.plan_estimate(q, s.plan());
  narrow.experts = 4;
  narrow.rows = 512;
  narrow.device_positions = std::min(s.plan().layout.device_positions, s.plan().layout.max_ctx);
  narrow.copies_host = 0;
  narrow.in_place = true;
  narrow.request_ms = 1e300;
  const int before = g_seq_new_calls;
  const bool back = e.plan_move(s, narrow, prompt_of(2049), "test: back", &c);
  e.api()->memory(e.bmodel(), &mi);
  check(back && c.epoch == 2 && e.prefill_chunk() == 512 && g_used_experts == 5 &&
            mi.workspace == 512 * g_split_ws_per_row && g_seq_new_calls == before && s.seq(),
        "back to 4 experts and 512-row passes in place: the session's sequence kept, the buffers 512 rows again (" +
            c.to + ")");
  for (size_t i = 0; i < lengths.size(); ++i) {
    GenerateResult r;
    check(request(s, prompt_of(lengths[i]), 12, &r) == want[i],
          "back at 512-row passes, a " + std::to_string(lengths[i]) + "-token prompt: the load's plan's tokens");
  }
  // A width the device refuses: undone, the passes and the split as they were (the requests' own boundaries may have
  // moved them since: from where they are).
  g_free_vram -= 1ull << 30;
  Engine::PlanEstimate refused = e.plan_estimate(q, s.plan());
  const int rows_had = e.prefill_chunk(), experts_had = e.plan_facts(s.plan()).experts;
  const uint32_t used_had = g_used_experts;
  const uint64_t epoch_had = e.plan_epoch();
  refused.experts = experts_had;
  refused.rows = 4096;
  refused.in_place = false;
  refused.request_ms = 1e300;
  const bool tried = e.plan_move(s, refused, prompt_of(3000), "test: refused", &c);
  check(tried && c.epoch == 0 && e.plan_epoch() == epoch_had && e.prefill_chunk() == rows_had &&
            g_used_experts == used_had && s.seq(),
        "a width the device refuses: the move undone (" + c.why + ")");
  GenerateResult r;
  check(request(s, prompt_of(3000), 12, &r) == want[3], "after the refusal: the load's plan's tokens");
}

void set_profile_dir(const std::string& dir);

void request_session_bills(const std::string& model, flyx_backend_api* delegated) {
  auto setup = [](uint64_t room_mib = 700) {
    reset_hooks();
    g_expert_caps = g_mapped_experts = g_split_memory = g_pinned_only_offload = true;
    g_model_experts = 5;
    g_allocator_experts = 4;
    g_target_bytes = 1ull << 30;
    g_expert_bytes = 256ull << 20;
    g_split_ws_per_row = 512ull << 10;
    g_seq_per_ctx_bytes = g_kv_row_bytes = 8ull << 10;
    g_seq_fixed_bytes = 43ull << 20;
    g_seq_row_bytes = 100ull << 10;  // full bills of 100 MiB at 512 rows and 150 MiB at 1024
    g_total_vram = 16ull << 30;
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes +
                  4 * g_expert_bytes + (256ull << 20) + (room_mib << 20);
    g_max_prefill_rows = 512;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.kv_method = "exact";
    eo.kv_ram = 32ll << 30;
    eo.speculative = false;
    return eo;
  };
  auto move = [](Engine& e, Session& s, int experts, int rows, bool in_place, Engine::PlanChange* change) {
    Engine::PlanQuery q;
    q.prompt = 3000;
    q.expected_length = 3032;
    q.session_rows = s.seq_rows();
    auto target = e.plan_estimate(q, s.plan());
    target.rows = rows;
    target.experts = experts;
    target.device_positions = std::min(s.plan().layout.device_positions, s.plan().layout.max_ctx);
    target.copies_host = std::min(s.plan().layout.copy_host, s.plan().size.copies);
    target.request_ms = 1e300;
    target.in_place = in_place;
    return e.plan_move(s, target, {}, "test: session bills", change);
  };
  const ScopedFakeClock clock;
  delegated->set_expert_residency = hook_set_residency;
  std::string err;
  {
    const EngineOptions eo = setup();
    Engine e;
    Session s(&e);
    if (!e.load(model, eo, &err) || !s.init(&err)) return check(false, "rollback bill setup: " + err);
    const uint64_t original = s.plan().size.device;
    g_max_prefill_rows = 0;
    g_keep_prefill_buffers = true;
    g_seq_failures = 1;
    Engine::PlanChange change;
    const bool tried = move(e, s, 4, 1024, false, &change);
    check(tried && s.seq() && g_seq_failures == 0 && e.prefill_chunk() == 512 && g_ws_rows == 1024,
          "rollback fixture restores the logical width with wider buffers retained");
    check(s.plan().size.device > original && s.plan().size.device == e.full_session().size.device,
          "the recreated session after width rollback is billed for the retained buffers");
  }
  for (const bool pageable_only : {false, true}) {
    EngineOptions eo = setup();
    g_session_host_bytes = 90ull << 20;
    g_wide_session_host_bytes = 20ull << 20;
    eo.kv_ram = pageable_only ? -1 : 200ll << 20;
    eo.ram_reserve = 0;
    const os::ScopedHostMemoryForTest host([&] {
      os::HostMemory m;
      m.total = m.host_total = 32ull << 30;
      m.host_available = 24ull << 30;
      m.available = m.cgroup_available = m.cgroup_non_file_available = pageable_only ? 200ull << 20 : 16ull << 30;
      m.cgroup_v2 = true;
      m.cgroup_limit = m.host_total;
      m.cgroup_pinnable_available = 24ull << 30;
      m.cgroup_kernel_reclaimable = m.cgroup_kernel = 16ull << 30;
      return m;
    });
    Engine e;
    Session s(&e);
    if (!e.load(model, eo, &err, 2) || !s.init(&err)) return check(false, "wider host bill setup: " + err);
    check(e.host_pageable_room() == (200ull << 20) &&
              (pageable_only ? e.host_room() >= (220ull << 20) : e.host_room() == (200ull << 20)),
          "host fixture caps the intended host pool");
    g_max_prefill_rows = 0;
    g_keep_prefill_buffers = true;
    Engine::PlanChange change;
    move(e, s, 4, 1024, false, &change);
    check(s.seq() && e.prefill_chunk() == 512 && g_ws_rows == 1024 && change.epoch == 0,
          pageable_only ? "widening leaves both planned sessions room in pageable host memory"
                        : "widening leaves both planned sessions room in total host memory");
    Session second(&e);
    const bool admitted = second.init(&err);
    check(admitted, std::string("the second full session opens after a widen exceeds the ") +
                        (pageable_only ? "pageable" : "total") + " host budget: " + (admitted ? "" : err));
  }
  {
    const EngineOptions eo = setup(310);
    Engine e;
    Session active(&e), second(&e);
    if (!e.load(model, eo, &err, 2) || !active.init(&err)) return check(false, "in-place grow setup: " + err);
    Engine::PlanChange change;
    move(e, active, 3, 512, true, &change);
    if (e.plan_facts(active.plan()).experts != 3 || !e.plan_fits(active.plan(), 4, 512))
      return check(false, "the in-place grow fits its estimate at the unchanged width");
    g_sticky_bytes = 128ull << 20;
    move(e, active, 4, 512, true, &change);
    const bool admitted = second.init(&err);
    check(change.pages > 0 && change.epoch == 0 && e.plan_facts(active.plan()).experts == 3 && admitted,
          "an in-place grow exceeding its estimate is undone and the second session opens: " + change.why +
              (admitted ? "" : "; " + err));
  }
  for (const int room_mib : {160, 240, 260}) {
    const EngineOptions eo = setup(room_mib);
    g_allocator_experts = 3;
    g_seq_fixed_bytes = 11ull << 20;
    g_seq_per_ctx_bytes = g_kv_row_bytes = 16ull << 10;
    Engine e;
    Session active(&e), extra_idle(&e);
    if (!e.load(model, eo, &err, 0) || !active.init(&err)) return check(false, "short idle slot setup: " + err);
    const auto short_plan = e.plan_for_capacity(896);
    if (room_mib != 160 && !extra_idle.init(short_plan, &err))
      return check(false, "extra short idle slot admission: " + err);
    const bool can_grow = room_mib == 260;
    {
      Session idle(&e);
      if (!idle.init(short_plan, &err)) return check(false, "short idle slot admission: " + err);
      if (e.plan_facts(active.plan()).experts != 3 || idle.plan().size.device != (50ull << 20) ||
          active.plan().size.device != (100ull << 20))
        return check(false, "the short idle slot has a 50 MiB lease and the full slot needs 100 MiB");
      check(e.plan_fits(active.plan(), 4, 512) == can_grow,
            "a grow charges every lease and reserves two full contexts with " + std::to_string(room_mib) + " MiB");
      Engine::PlanChange change;
      move(e, active, 4, 512, true, &change);
      check((e.plan_facts(active.plan()).experts == 4) == can_grow,
            "the measured grow agrees with the fit at " + std::to_string(room_mib) + " MiB: " + change.why);
    }
    Session replacement(&e);
    const bool admitted = replacement.init(&err);
    check(admitted, "the short idle slot can be replaced by a full session: " + (admitted ? "" : err));
  }
  {
    const EngineOptions eo = setup(310);
    Engine e;
    Session idle(&e), active(&e);
    if (!e.load(model, eo, &err, 3) || !idle.init(&err)) return check(false, "live session bill setup: " + err);
    g_max_prefill_rows = 0;
    Engine::PlanChange change;
    move(e, idle, 2, 1024, false, &change);
    if (e.prefill_chunk() != 1024) return check(false, "live session fixture widens: " + change.why);
    const auto* wide_seq = idle.seq();
    move(e, idle, 3, 512, true, &change);
    if (e.prefill_chunk() != 512 || idle.seq() != wide_seq || !active.init(&err))
      return check(false, "live session fixture narrows and admits a second session: " + err);
    const uint64_t free = e.ledger().available();
    const uint64_t full = e.full_session().size.device;
    check(idle.plan().size.device > active.plan().size.device && free >= g_expert_bytes &&
              free - g_expert_bytes < full && e.budget().sessions_room >= g_expert_bytes + 3 * full,
          "the wider idle bill leaves enough room to grow the weights but too little for a vacant slot (idle " +
              gb(idle.plan().size.device) + ", active " + gb(active.plan().size.device) + ", free " + gb(free) + ")");
    check(!e.plan_fits(active.plan(), 4, 512), "a grow must keep room for an empty slot beside the actual wider bill");
  }
  {
    const EngineOptions eo = setup();
    delegated->prefill_rows_like = [](flyx_bmodel*, int32_t rows, int32_t) {
      g_max_prefill_rows = 0;
      g_layer_major_base = rows;
      return 2 * rows;
    };
    Engine e;
    const bool loaded = e.load(model, eo, &err, 2);
    delegated->prefill_rows_like = nullptr;
    if (!loaded) return check(false, "layer-major bill setup: " + err);
    Session s(&e);
    const bool admitted = s.init(&err);
    check(e.prefill_chunk() == 1024 && admitted && s.plan().size.device == (150ull << 20) &&
              e.full_session().size.device == s.plan().size.device && e.session_bytes() == s.plan().size.device,
          "the full-context bill is measured after the layer-major lowering");
  }
  {  // A move whose new sequence does not fit in the room its pages and passes left (read after they moved) is undone
     // around the session, which never left its sequence: none made, the request served on its layout (v0.3.0's
     // self-test: a 32K prompt on a 16 GB card, "the request's plan left the session no sequence").  A short request:
     // fewer experts for the room would cost its decode more than the wider passes give its prompt.
    const EngineOptions eo = setup(320);
    Engine e;
    Session s(&e);
    if (!e.load(model, eo, &err, 1) || !s.init(&err)) return check(false, "layout kept setup: " + err);
    const flyx_seq_layout layout = s.plan().layout;
    const auto* seq = s.seq();
    const int experts = e.plan_facts(s.plan()).experts, seqs = g_seq_new_calls;
    g_max_prefill_rows = 0;
    g_keep_prefill_buffers = true;
    Engine::PlanQuery q;
    q.prompt = 8;
    q.expected_length = 12;
    q.session_rows = s.seq_rows();
    auto target = e.plan_estimate(q, s.plan());
    target.rows = 1024;
    target.experts = experts;
    target.device_positions = std::min(layout.device_positions, layout.max_ctx);
    target.copies_host = std::min(layout.copy_host, s.plan().size.copies);
    target.request_ms = 1e300;
    target.in_place = false;
    Engine::PlanChange change;
    e.plan_move(s, target, {}, "test: layout kept", &change);
    check(s.seq() == seq && g_seq_new_calls == seqs && e.plan_facts(s.plan()).experts == experts &&
              e.prefill_chunk() == 512 && change.epoch == 0 &&
              change.why.find("fits nowhere") != std::string::npos,
          "a move short of room is undone around the session, its sequence never left (" + change.why + ")");
    GenerateRequest rq;
    rq.prompt = {3, 4, 5, 6, 7, 8, 9, 10};
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    GenerateResult res;
    std::vector<int32_t> out;
    TextSink sink = [&](std::string_view, const int32_t* t, int k) {
      out.insert(out.end(), t, t + k);
      return true;
    };
    const int rc = generate(s, rq, sink, &res, &err);
    check(rc == 0 && out.size() == 4 && s.seq(),
          "the session serves the request after the move undone (" + (rc == 0 ? res.plan_note : err) + ")");
  }
  // The room the ledger holds for no other beside the session set to `spare` exactly: a lease of the test's takes
  // what it has past that.
  auto pad_to = [](Engine& e, Session& s, int64_t spare, Lease* pad, std::string* why) {
    const uint64_t bill = s.plan().size.device, used = e.ledger().used();
    const int64_t now = int64_t(e.ledger().budget()) - int64_t(used - std::min(used, bill)) - int64_t(bill);
    if (now < spare)
      return *why = std::to_string(now >> 20) + " MiB spare at load, " + std::to_string(spare >> 20) + " wanted", false;
    if (now > spare) *pad = e.ledger().reserve("test", "pad", uint64_t(now - spare), why);
    return now == spare || bool(*pad);
  };
  {  // The room a plan fits a move in is the room the relayout finds: the weights a split gives back are its pages'
     // bytes (memory()), not the runtime floor a fresh load keeps beside them (CUDA's estimate: 5% of the weights,
     // interfaces::device_runtime_floor), which priced a move down 5% more room than it gave.  One expert a layer
     // fewer and 1,024-row passes, the session kept in its placement, with 6 MiB short of its bill or 6 MiB spare:
     // the fit and the move agree on both sides of the boundary.  Short, the move steps the split down by what the
     // placement lacks (one expert a layer more) and lands there.
    for (const int64_t side_mib : {-6, 6}) {
      EngineOptions eo = setup(320);
      g_floor_follows_weights = true;
      g_free_vram += (8ull << 30) - g_target_bytes;
      g_target_bytes = 8ull << 30;        // weights where the floor is their 5%
      g_split_ws_per_row = 600ull << 10;  // 1,024-row passes take 300 MiB more: an expert's 256 and 44 MiB
      g_seq_row_bytes = 0;                // the session's bill the same at every width: the weights decide
      const int64_t wider = int64_t(1024 - 512) * int64_t(g_split_ws_per_row) - int64_t(g_expert_bytes);
      Engine e;
      Session s(&e);
      if (!e.load(model, eo, &err, 1) || !s.init(&err)) return check(false, "boundary setup: " + err);
      g_max_prefill_rows = 0;
      const int experts = e.plan_facts(s.plan()).experts;
      Lease pad;
      std::string why;
      if (e.prefill_chunk() != 512 || experts < 2 || !pad_to(e, s, wider + side_mib * (1ll << 20), &pad, &why))
        return check(false, "boundary fixture: " + why + "; " + std::to_string(e.prefill_chunk()) + "-row passes, " +
                                std::to_string(experts) + " experts");
      const bool fits = e.plan_fits(s.plan(), experts - 1, 1024, /*same_place=*/true);
      Engine::PlanChange change;
      move(e, s, experts - 1, 1024, false, &change);
      const int now = e.plan_facts(s.plan()).experts;
      const bool landed = s.seq() && e.prefill_chunk() == 1024 && now == experts - 1 && change.epoch > 0;
      check(fits == landed && landed == (side_mib > 0),
            "the fit agrees with the move " + std::to_string(side_mib) + " MiB from the boundary (fits " +
                std::to_string(fits) + ", landed " + std::to_string(landed) + "; " + change.why + ")");
    }
  }
  {  // Short at its placement where a step further down still prices better than staying (prompt passes of a fixed
     // time, so half as many of them pay; a link fast enough that the cold experts cost next to nothing): the move
     // steps the split down by what the placement lacks, one expert a layer, and lands there.
    EngineOptions eo = setup(320);
    g_floor_follows_weights = true;
    g_free_vram += (8ull << 30) - g_target_bytes;
    g_target_bytes = 8ull << 30;
    g_split_ws_per_row = 600ull << 10;
    g_seq_row_bytes = 0;
    g_link_rate_bytes_per_ms = 1e12;
    g_pass_ms_fn = [](int, int) { return 200; };
    g_pass_ms_mock = true;
    const int64_t wider = int64_t(1024 - 512) * int64_t(g_split_ws_per_row) - int64_t(g_expert_bytes);
    Engine e;
    Session s(&e);
    if (!e.load(model, eo, &err, 1) || !s.init(&err)) return check(false, "step-down setup: " + err);
    g_max_prefill_rows = 0;
    const int experts = e.plan_facts(s.plan()).experts;
    Lease pad;
    std::string why;
    if (e.prefill_chunk() != 512 || experts < 3 || !pad_to(e, s, wider - (6ll << 20), &pad, &why))
      return check(false, "step-down fixture: " + why + "; " + std::to_string(e.prefill_chunk()) + "-row passes, " +
                              std::to_string(experts) + " experts");
    Engine::PlanQuery q;
    q.prompt = 4000;
    q.expected_length = 4001;
    q.session_rows = s.seq_rows();
    auto target = e.plan_estimate(q, s.plan());
    target.rows = 1024;
    target.experts = experts - 1;
    target.device_positions = std::min(s.plan().layout.device_positions, s.plan().layout.max_ctx);
    target.copies_host = std::min(s.plan().layout.copy_host, s.plan().size.copies);
    target.request_ms = 1e300;
    target.in_place = false;
    Engine::PlanChange change;
    e.plan_move(s, target, {}, "test: step down", &change);
    const int now = e.plan_facts(s.plan()).experts;
    check(s.seq() && e.prefill_chunk() == 1024 && now == experts - 2 && change.epoch > 0 &&
              change.why.find("the placement was 0.006 GB short") != std::string::npos,
          "a move 6 MiB short at its placement steps one expert a layer further down and lands (" +
              std::to_string(now) + " experts of " + std::to_string(experts) + "; " + change.why + ")");
  }
  {  // The same step down for wider passes at the same split: taken for a reply of known length (half as many
     // prompt passes pay), never for one of unknown length (no max_tokens, none recorded), whose rounds the expert it
     // gives up would slow at every position: the move undone instead, the split and the passes as they were.
    for (const int reply : {4001, 0}) {
      EngineOptions eo = setup(320);
      g_floor_follows_weights = true;
      g_free_vram += (8ull << 30) - g_target_bytes;
      g_target_bytes = 8ull << 30;
      g_split_ws_per_row = 300ull << 10;  // 1,024-row passes take 150 MiB more: less than an expert's 256
      g_seq_row_bytes = 0;
      g_link_rate_bytes_per_ms = 1e12;
      g_pass_ms_fn = [](int, int) { return 200; };
      g_pass_ms_mock = true;
      const int64_t wider = int64_t(1024 - 512) * int64_t(g_split_ws_per_row);
      Engine e;
      Session s(&e);
      if (!e.load(model, eo, &err, 1) || !s.init(&err)) return check(false, "unbounded step-down setup: " + err);
      g_max_prefill_rows = 0;
      const int experts = e.plan_facts(s.plan()).experts;
      Lease pad;
      std::string why;
      if (e.prefill_chunk() != 512 || experts < 3 || !pad_to(e, s, wider - (6ll << 20), &pad, &why))
        return check(false, "unbounded step-down fixture: " + why + "; " + std::to_string(e.prefill_chunk()) +
                                "-row passes, " + std::to_string(experts) + " experts");
      Engine::PlanQuery q;
      q.prompt = 4000;
      q.expected_length = reply;
      q.session_rows = s.seq_rows();
      auto target = e.plan_estimate(q, s.plan());
      target.rows = 1024;
      target.experts = experts;
      target.device_positions = std::min(s.plan().layout.device_positions, s.plan().layout.max_ctx);
      target.copies_host = std::min(s.plan().layout.copy_host, s.plan().size.copies);
      target.request_ms = 1e300;
      target.in_place = false;
      Engine::PlanChange change;
      e.plan_move(s, target, {}, "test: unbounded step down", &change);
      const int now = e.plan_facts(s.plan()).experts;
      const bool stepped = s.seq() && e.prefill_chunk() == 1024 && now == experts - 1 && change.epoch > 0;
      const bool kept = s.seq() && e.prefill_chunk() == 512 && now == experts && change.epoch == 0;
      check(target.reply_unbounded == (reply == 0) && (reply > 0 ? stepped : kept),
            std::string(reply > 0 ? "a reply of known length: the move steps one expert down for wider passes"
                                  : "a reply of unknown length: no step down to slower rounds, the move undone") +
                " (" + std::to_string(now) + " experts of " + std::to_string(experts) + ", " +
                std::to_string(e.prefill_chunk()) + "-row passes; " + change.why + ")");
    }
  }
  {  // Experts coming back take the session's room: its sequence goes first.  A move undone from there whose layout
     // it left no longer fits beside the split it came back to (its bill priced again with the wider buffers the way
     // back kept, past the room the ledger has): fewer experts a layer until that layout fits, the request served on
     // it, never the session given up (v0.3.0's self-test: 20 MB short, "the request's plan left the session no
     // sequence").
    const EngineOptions eo = setup(600);
    Engine e;
    Session s(&e);
    if (!e.load(model, eo, &err, 1) || !s.init(&err)) return check(false, "layout it left setup: " + err);
    const flyx_seq_layout layout = s.plan().layout;
    const int experts = e.plan_facts(s.plan()).experts;
    Lease pad;
    std::string why;
    // 280 MiB beside the 100 MiB bill: an expert's 256 back, the wider buffers' 256 kept, 124 left for its 150.
    if (experts >= g_model_experts || e.prefill_chunk() != 512 || !pad_to(e, s, 280ll << 20, &pad, &why))
      return check(false, "layout it left fixture: " + why + "; " + std::to_string(experts) + " experts");
    g_max_prefill_rows = 0;
    g_keep_prefill_buffers = true;
    Engine::PlanChange change;
    move(e, s, experts + 1, 1024, false, &change);
    const int landed = e.plan_facts(s.plan()).experts;
    check(s.seq() && landed == experts - 1 && landed == int(g_used_experts) - 1 && e.prefill_chunk() == 512 &&
              s.plan().layout.device_positions == layout.device_positions &&
              s.plan().layout.copy_host == layout.copy_host &&
              change.why.find("the layout it left at " + std::to_string(landed) + " experts") != std::string::npos,
          "a move up undone beside wider buffers kept: the layout it left at fewer experts (" + std::to_string(landed) +
              " of " + std::to_string(experts) + "; " + change.why + ")");
    GenerateRequest rq;
    rq.prompt = {3, 4, 5, 6, 7, 8, 9, 10};
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    GenerateResult res;
    std::vector<int32_t> out;
    TextSink sink = [&](std::string_view, const int32_t* tk, int k) {
      out.insert(out.end(), tk, tk + k);
      return true;
    };
    const int rc = generate(s, rq, sink, &res, &err);
    check(rc == 0 && out.size() == 4 && s.seq(),
          "the session serves the request on the layout it left (" + (rc == 0 ? res.plan_note : err) + ")");
  }
  for (const int refusals : {1, 2}) {
    // The device refuses the wider passes beside a session keeping its sequence through a move down: its sequence's
    // room can be what they take, so it goes and they are asked again.  Made then, the move lands; refused again,
    // the session is made again on the layout it left.
    const EngineOptions eo = setup(600);
    Engine e;
    Session s(&e);
    if (!e.load(model, eo, &err, 1) || !s.init(&err)) return check(false, "wider passes refused setup: " + err);
    const int experts = e.plan_facts(s.plan()).experts;
    if (experts < 1 || e.prefill_chunk() != 512)
      return check(false, "wider passes refused fixture: " + std::to_string(experts) + " experts");
    g_max_prefill_rows = 0;
    g_wide_lower_refusals = refusals;
    Engine::PlanChange change;
    move(e, s, experts - 1, 1024, false, &change);
    const int now = e.plan_facts(s.plan()).experts;
    if (refusals == 1)
      check(s.seq() && g_wide_lower_refusals == 0 && e.prefill_chunk() == 1024 && s.seq_rows() == 1024 &&
                now == experts - 1 && change.epoch > 0,
            "wider passes refused beside the session: its sequence goes, the passes are made, the move lands (" +
                change.why + ")");
    else
      check(s.seq() && g_wide_lower_refusals == 0 && e.prefill_chunk() == 512 && now == experts &&
                change.epoch == 0 && change.why.find("prefill passes of 1024 rows") != std::string::npos,
            "wider passes refused again: the move undone, the session on the layout it left (" + change.why + ")");
  }
}

void request_loan_admission(const std::string& model, flyx_backend_api* delegated) {
  auto setup = [] {
    reset_hooks();
    g_expert_caps = g_mapped_experts = g_split_memory = true;
    g_model_experts = 5;
    g_allocator_experts = 4;
    g_target_bytes = 1ull << 30;
    g_expert_bytes = 256ull << 20;
    g_split_ws_per_row = 1ull << 20;
    g_temp_row_bytes = 56ull << 10;
    g_seq_per_ctx_bytes = g_kv_row_bytes = 8ull << 10;
    g_total_vram = 16ull << 30;
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes +
                  4 * g_expert_bytes + (992ull << 20);
    g_max_prefill_rows = 8192;
    g_pass_ms_fn = [](int rows, int) {
      return rows == 512 ? 800 : rows == 1024 ? 1000 : rows == 2048 ? 1100 : rows == 4096 ? 1200 : 1300;
    };
    g_pass_ms_mock = true;
  };
  ScopedFakeClock clock;
  delegated->set_expert_residency = hook_set_residency;
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 8192;
  eo.kv_method = "exact";
  eo.kv_ram = 32ll << 30;
  eo.speculative = false;
  eo.verbose = std::getenv("FLYX_TEST_VERBOSE") != nullptr;
  std::string err;
  EngineOptions measured_opts = eo;
  measured_opts.backend_options = "strata_profile=off";
  {
    setup();
    g_max_prefill_rows = 1024;
    g_temp_row_bytes = 256ull << 10;
    g_first_shrink_plateau = g_expert_bytes;
    Engine e;
    if (!e.load(model, measured_opts, &err, 2)) return check(false, "measured lend fixture: " + err);
    Session owner(&e);
    if (!owner.init(&err)) return check(false, "measured lend session: " + err);
    const int base = e.plan_facts(owner.plan()).experts;
    check(base == 4 && e.prefill_chunk() == 512, "measured lend starts at four experts and 512 rows");
    Engine::PlanQuery q;
    q.prompt = 4096;
    q.expected_length = 4097;
    auto split = e.plan_estimate(q, owner.plan());
    split.rows = e.prefill_chunk();
    split.device_positions = owner.plan().layout.device_positions;
    split.copies_host = owner.plan().layout.copy_host;
    split.in_place = true;
    split.request_ms = 1e300;
    for (int experts : {2, base}) {
      split.experts = experts;
      Engine::PlanChange change;
      check(e.plan_move(owner, split, {}, "test: measure the split", &change) &&
                e.plan_facts(owner.plan()).experts == experts,
            "measured lend records residency at " + std::to_string(experts) + " experts (" + change.why + ")");
    }
    constexpr uint64_t headroom = 120ull << 20;
    const uint64_t free = e.ledger().available();
    if (free <= headroom) return check(false, "measured lend fixture needs VRAM slack");
    auto fill = e.ledger().reserve("test", "other allocations", free - headroom, &err);
    if (!fill) return check(false, "measured lend fixture reserve: " + err);
    e.generation_began();
    bool loaned = false;
    const auto rc = e.open_request(owner, 0, 4096, true, &loaned, &err);
    check(rc == 0 && loaned && g_used_experts == 3,
          "a page plateau preserves the known fitting loan at two experts (" + err + ")");
    e.end_prefill_loan(owner, false);
    e.generation_ended();
  }
  // A prompt whose timed passes make 1,024 rows far cheaper than 512 (a long context's: Inkling-2-Mini at 128K), a loan
  // too slow to take: a 1-token reply moves for good to fewer experts and the wider passes.  The same request with no
  // max tokens on a fresh engine (an OpenAI chat request without max_tokens) has a reply of unknown length: unbounded,
  // no plan whose rounds run slower.  Priced at its first token alone, it gave its experts up as the 1-token one does.
  for (const int max_new : {1, 0}) {
    const std::string tag = max_new ? "a 1-token reply" : "a reply of unknown length";
    setup();
    g_max_prefill_rows = 1024;
    g_temp_row_bytes = 256ull << 10;
    g_pass_ms_fn = [](int rows, int) { return rows == 512 ? 2000 : rows == 1024 ? 500 : 0; };
    const auto old_lower = delegated->lower;
    delegated->lower = [](flyx_bmodel* m, const flyx_program* p, flyx_plan** out) {
      if (p->temporary) advance_fake_clock(3000);
      return hook_lower(m, p, out);
    };
    Engine e;
    const bool loaded = e.load(model, measured_opts, &err, 2);
    delegated->lower = old_lower;
    if (!loaded) return check(false, "measured switch fixture (" + tag + "): " + err);
    Session owner(&e);
    if (!owner.init(&err)) return check(false, "measured switch session (" + tag + "): " + err);
    const int experts = e.plan_facts(owner.plan()).experts;
    check(e.prefill_chunk() == 512, "measured switch starts at 512 rows");
    GenerateRequest request;
    request.prompt.assign(4096, 7);
    request.max_new_tokens = max_new;
    std::string note;
    e.generation_began();
    const bool moved = e.plan_boundary(owner, request, 0, &note);
    e.generation_ended();
    const int after = e.plan_facts(owner.plan()).experts;
    if (max_new)
      check(moved && e.prefill_chunk() == 1024 && after < experts,
            "the request boundary accepts the measured permanent winner for " + tag + ": " +
                std::to_string(after) + " of " + std::to_string(experts) + " experts (" + note + ")");
    else
      check(after == experts,
            "the request boundary keeps the experts for " + tag + ": " + std::to_string(after) + " of " +
                std::to_string(experts) + " (" + note + ")");
  }
  {  // The same request where the timed passes say wider ones save nothing (a row costs the same at 512 and 1,024):
     // the plan stays.  The link model's prompt (a pass's cold reads and fixed time) halves the passes' fixed time at
     // 1,024 rows and moved for it: on Inkling-2-Mini at 4K, 4,096-row passes priced a second of a 1.4 s request
     // where the timed passes save 0.4 s, and each later round ran 28% slower at the split they took.
    setup();
    g_max_prefill_rows = 1024;
    g_temp_row_bytes = 256ull << 10;
    g_pass_ms_fn = [](int rows, int) { return rows == 512 ? 800 : rows == 1024 ? 1600 : 0; };
    const auto old_lower = delegated->lower;
    delegated->lower = [](flyx_bmodel* m, const flyx_program* p, flyx_plan** out) {
      if (p->temporary) advance_fake_clock(3000);
      return hook_lower(m, p, out);
    };
    Engine e;
    const bool loaded = e.load(model, measured_opts, &err, 2);
    delegated->lower = old_lower;
    if (!loaded) return check(false, "timed flat passes fixture: " + err);
    Session owner(&e);
    if (!owner.init(&err)) return check(false, "timed flat passes session: " + err);
    const int experts = e.plan_facts(owner.plan()).experts;
    GenerateRequest request;
    request.prompt.assign(4096, 7);
    request.max_new_tokens = 1;
    std::string note;
    e.generation_began();
    const bool moved = e.plan_boundary(owner, request, 0, &note);
    e.generation_ended();
    check(!moved && e.prefill_chunk() == 512 && e.plan_facts(owner.plan()).experts == experts,
          "passes timed no faster a row when wider: the plan stays (" + note + ")");
  }
  {
    const auto dir = std::filesystem::temp_directory_path() / ("flyx-loan-cache-" + std::to_string(os::process_id()));
    std::filesystem::create_directories(dir);
    const std::string old_dir = os::getenv_str(env::kStrataProfileDir);
    set_profile_dir(dir.string());
    setup();
    {
      Engine cold;
      check(cold.load(model, eo, &err), "prime the loan pass cache: " + err);
    }
    bool edited = false;
    for (const auto& f : std::filesystem::directory_iterator(dir)) {
      if (f.path().filename().string().rfind("loan-passes-", 0) != 0) continue;
      std::vector<std::string> lines;
      {
        std::ifstream in(f.path());
        for (std::string line; std::getline(in, line);) {
          if (!edited && line.rfind("ws ", 0) == 0) {
            const auto bytes = line.find(' ', 3) + 1;
            line.replace(bytes, line.find(' ', bytes) - bytes, "18446744073709551615");
            edited = true;
          }
          lines.push_back(std::move(line));
        }
      }
      std::ofstream out(f.path());
      for (const auto& line : lines) out << line << '\n';
    }
    setup();
    {
      Engine warm;
      const bool loaded = warm.load(model, eo, &err);
      check(edited && loaded && std::count(g_pass_rows.begin(), g_pass_rows.end(), 8192) > 0,
            "a cache with an impossible workspace size is discarded and reprobed");
    }

    // The seed only sees the first expert's page plateau. The wider scratch pass measures a deeper split
    // that frees memory. Its fit must survive replay of the ladder even when that pass is never rerun.
    const auto old_rate = delegated->link_rate;
    delegated->link_rate = hook_link_rate;
    std::pair<int, int> fresh_plan;
    auto measured_loan = [&](bool warm) {
      setup();
      g_max_prefill_rows = 2048;
      g_temp_row_bytes = 384ull << 10;
      g_first_shrink_plateau = g_expert_bytes;
      g_link_rate_bytes_per_ms = 16e6;
      Engine engine;
      if (!engine.load(model, eo, &err, 2)) return check(false, "cached loan split: " + err);
      const bool timed = std::find(g_pass_rows.begin(), g_pass_rows.end(), 2048) != g_pass_rows.end();
      check(timed != warm, "only the fresh load times the wider temporary pass");
      Session owner(&engine);
      if (!owner.init(&err)) return check(false, "cached loan split session: " + err);
      constexpr uint64_t headroom = 120ull << 20;
      const uint64_t free = engine.ledger().available();
      if (free <= headroom) return check(false, "cached loan split needs VRAM slack");
      auto fill = engine.ledger().reserve("test", "other allocations", free - headroom, &err);
      if (!fill) return check(false, "cached loan split reserve: " + err);
      engine.generation_began();
      bool loaned = false;
      const auto rc = engine.open_request(owner, 0, 4096, true, &loaned, &err);
      const auto chosen = std::pair{engine.active_prefill_chunk(owner), int(g_used_experts) - 1};
      check(rc == 0 && loaned && chosen.first >= 1024 && chosen.second < 3,
            "the measured deeper split fits a loan (" + err + ")");
      if (warm)
        check(chosen == fresh_plan, "replaying the ladder preserves the fresh loan's split and width");
      else
        fresh_plan = chosen;
      engine.end_prefill_loan(owner, false);
      engine.generation_ended();
    };
    measured_loan(false);
    measured_loan(true);
    delegated->link_rate = old_rate;
    set_profile_dir(old_dir);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  setup();
  delegated->expert_cold_routes = hook_cold_routes;
  Engine e;
  if (!e.load(model, eo, &err, 2) || !e.plan_dynamic())
    return check(false, "loan admission setup: " + err + " " + e.plan_dynamic_off());
  check(g_widest_routes == 8192, "cold-route sampling reaches a supported 8192-row pass");
  delegated->expert_cold_routes = nullptr;

  Session owner(&e);
  if (!owner.init(&err)) return check(false, "loan admission session: " + err);
  const int experts_at_load = e.plan_facts(owner.plan()).experts;
  const uint64_t room_at_load = e.budget().sessions_room;
  const uint64_t ws_at_load = e.budget().workspace.bytes();
  if (e.prefill_chunk() != 512 || experts_at_load < 3)
    return check(false, "loan admission fixture requires 512-row passes with room to lend");
  Engine::PlanQuery q;
  q.prompt = 4096;
  q.expected_length = 4097;
  q.session_rows = owner.seq_rows();
  auto wide = e.plan_estimate(q, owner.plan());
  wide.rows = 1024;
  wide.experts = experts_at_load - 2;
  wide.device_positions = owner.plan().layout.device_positions;
  wide.copies_host = owner.plan().layout.copy_host;
  wide.in_place = false;
  wide.request_ms = 1e300;
  Engine::PlanChange changed;
  if (!e.plan_move(owner, wide, {}, "test: widen before loan", &changed) || e.prefill_chunk() != 1024)
    return check(false, "loan admission fixture failed to widen: " + changed.why);
  const uint64_t room_wide = room_at_load + 2 * g_expert_bytes - (e.budget().workspace.bytes() - ws_at_load);
  check(e.budget().sessions_room == room_wide && room_wide >= 2 * e.full_session().size.device,
        "the permanent width leaves two full-context session bills");

  constexpr uint64_t free_before_loan = 120ull << 20;
  if (e.ledger().available() <= free_before_loan) return check(false, "loan fixture needs additional VRAM slack");
  auto fill = e.ledger().reserve("test", "other allocations", e.ledger().available() - free_before_loan, &err);
  if (!fill) return check(false, "loan fixture reserve: " + err);
  e.generation_began();
  auto open = [&](int expected_rows) {
    bool loaned = false;
    const auto rc = e.open_request(owner, 0, 4096, true, &loaned, &err);
    check(rc == 0 && loaned && e.active_prefill_chunk(owner) == expected_rows,
          "loan takes " + std::to_string(expected_rows) + " rows (" + err + ")");
  };

  // Once the lend has freed the weight lease, session admission must wait for the workspace and return reserve.
  auto bill = e.full_session();
  bill.size.device = free_before_loan + 1;
  std::future<bool> admission;
  g_on_lower_prefill = [&] {
    std::promise<void> attempting;
    auto started = attempting.get_future();
    admission = std::async(std::launch::async, [&, attempting = std::move(attempting)]() mutable {
      attempting.set_value();
      Lease device, host, pageable;
      std::string why;
      const bool ok = e.reserve_session(bill, &device, &host, &pageable, &why);
      if (ok) e.release_mapped(bill.size.host_mapped);
      return ok;
    });
    started.wait();
    admission.wait_for(std::chrono::milliseconds(250));
  };
  open(4096);
  check(admission.valid() && !admission.get(), "admission during a lend cannot spend the pages needed for return");
  check(e.ledger().available() == free_before_loan, "a loan holds the difference between lent pages and workspace");
  e.end_prefill_loan(owner, false);
  check(e.budget().sessions_room == room_wide, "a lend and return preserve the permanent workspace adjustment");

  const auto base_pages = g_layer_experts;
  g_partial_shrink = true;
  open(2048);
  check(!g_partial_shrink && g_layer_experts == base_pages,
        "a narrower candidate at the base count reconciles pages from the partial OOM");
  e.end_prefill_loan(owner, false);
  check(g_layer_experts == base_pages, "the original physical expert placement is present after backoff and return");

  g_temp_extra_bytes = 512ull << 20;
  open(2048);
  check(e.ledger().used() <= e.ledger().budget(), "an oversized actual workspace is refused and retried");
  e.end_prefill_loan(owner, false);
  g_temp_extra_bytes = 0;
  fill.release();

  // A second generation can fetch the old shared plan after the final sole-generation check unless admission
  // is held through lowering and publication. Record whether it obtained the plan while replacement was paused.
  std::future<void> other;
  bool fetched_during_move = false;
  Session incoming(&e);
  if (incoming.init(&err)) {
    g_on_lower_prefill = [&] {
      std::promise<void> attempting;
      auto started = attempting.get_future();
      other = std::async(std::launch::async, [&, attempting = std::move(attempting)]() mutable {
        attempting.set_value();
        e.generation_began();
        e.active_prefill_plan(incoming);
        e.generation_ended();
      });
      started.wait();
      fetched_during_move = other.wait_for(std::chrono::milliseconds(250)) == std::future_status::ready;
    };
    auto narrow = wide;
    narrow.rows = 512;
    narrow.in_place = true;
    check(e.plan_move(owner, narrow, {}, "test: width only", &changed) && e.prefill_chunk() == 512,
          "the width-only admission fixture changes the shared plan");
    check(other.valid() && !fetched_during_move, "a generation cannot fetch a prefill plan during replacement");
    if (other.valid()) other.get();
  } else {
    check(false, "width-only admission session: " + err);
  }
  e.generation_ended();
}

void request_live_reserve(const std::string& model) {
  reset_hooks();
  g_custom_memory = true;
  g_total_vram = 4ull << 30;
  g_mem_weights = 2ull << 30;
  g_free_vram = 1536ull << 20;
  g_reserve_floor = 768ull << 20;
  g_seq_per_ctx_bytes = 128ull << 10;
  g_on_lower_prefill = [] { g_reserve_floor = 256ull << 20; };
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 8192;
  eo.drafter = "none";
  eo.kv_ram = 0;
  eo.vram_reserve = 0;
  Engine recovered;
  std::string err;
  check(recovered.load(model, eo, &err) && recovered.options().max_ctx == 8192 &&
            recovered.budget().device_reserve == (256ull << 20),
        "session placement recovers the full context when the discovery reserve drops (" + err + ")");
}

// A long context, its sessions' K/V in host memory: a candidate's session takes all the room it is given (more positions
// on the GPU), so the full-context sessions a wider pass leaves room for are the load's, at the load's placement.
// Measured by the candidate's own placement, no pass wider than the load's ever fit (NVFP4 at --ctx 1048576 prefilled
// a 512K-token document in 256-row passes, every wider width refused down to 8 experts a layer).
void request_widths_long(const std::string& model, bool short_shrink = false, int* residency_calls = nullptr) {
  reset_hooks();
  g_expert_caps = g_mapped_experts = g_split_memory = true;
  g_strata = true;  // seq_size reports the device's part of a layout (exact attention: no copy)
  g_model_experts = 5;
  g_allocator_experts = 4;
  if (short_shrink) {
    g_shrink_shortfall_per_expert = 240ull << 20;
    g_link_rate_bytes_per_ms = 16e6;
  }
  g_target_bytes = 1ull << 30;
  g_expert_bytes = 256ull << 20;
  g_split_ws_per_row = 1ull << 20;
  g_seq_per_ctx_bytes = 512ull << 10;  // a 4,096-token session: 2 GB of K/V, as a long context's on a real model
  g_kv_row_bytes = 512ull << 10;
  g_total_vram = 16ull << 30;
  // every expert, 1,024 rows of prefill buffers and the session's own 64 MB: its K/V in host memory
  g_free_vram = g_target_bytes + 4 * g_expert_bytes + (512ull << 20) + (64ull << 20) + 1024 * g_seq_per_ctx_bytes +
                (16ull << 20) + plan::device_reserve(g_total_vram, os::gpu_memory_paged());
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 4096;
  eo.kv_method = "exact";
  eo.kv_ram = 32ll << 30;  // the host's K/V and offloaded weights: a fixed budget, not what the machine has free now
  eo.speculative = false;
  eo.verbose = std::getenv("FLYX_TEST_VERBOSE") != nullptr;
  std::string err;
  Engine e;
  if (!e.load(model, eo, &err)) return check(false, "long-context widths: load: " + err);
  if (!e.plan_dynamic()) return check(false, "long-context widths: plans off: " + e.plan_dynamic_off());
  Session s(&e);
  if (!s.init(&err)) return check(false, "long-context widths: session: " + err);
  const flyx_seq_layout& l = s.plan().layout;
  const int rows = e.prefill_chunk(), wider = 2 * rows;
  // No expert on the GPU gives back the room twice the passes take; every expert leaves none for them.
  const bool fits = e.plan_fits(s.plan(), 0, wider), refused = !e.plan_fits(s.plan(), 4, wider);
  if (residency_calls) *residency_calls = g_residency_calls;
  if (short_shrink) {
    check(!fits, "the measured shrink frees too little memory for the wider passes");
    return;
  }
  check(l.device_positions < l.max_ctx && fits && refused,
        std::to_string(l.device_positions) + " positions of 4,096 on the GPU at load, " + std::to_string(rows) +
            "-row passes: " + std::to_string(wider) + "-row passes fit beside the load's full-context session at no " +
            "expert on the GPU (" + (fits ? "fit" : "refused") + "), not at every expert (" +
            (refused ? "refused" : "fit") + ")");
}

// A sequence grows with the passes' rows (its window rings and stagings hold a pass's: ABI 63's session_row_bytes, and
// seq_size sizes it at the passes lowered now).  A plan's wider passes are priced with that growth, so where the room
// the plan leaves holds the session's bill at the old width but not at the new one, the plan does not fit, and the
// move the estimate would make is the move that lands: on Inkling-2-Mini at 4K, 4,096-row passes were chosen at the
// 512-row bill, found no room for their sequence and were undone (1,128 expert pages there and back), request after
// request.
void request_session_growth(const std::string& model, flyx_backend_api* delegated) {
  for (const uint64_t row_bytes : {uint64_t(0), uint64_t(3) << 19}) {
    const std::string tag = row_bytes ? "a sequence 1.5 MiB more a pass row" : "no growth";
    reset_hooks();
    delegated->set_expert_residency = hook_set_residency;
    g_expert_caps = g_mapped_experts = g_split_memory = true;
    g_strata = true;
    g_model_experts = 5;
    g_allocator_experts = 4;
    g_target_bytes = 1ull << 30;
    g_expert_bytes = 256ull << 20;
    g_split_ws_per_row = 1ull << 20;
    g_seq_per_ctx_bytes = 512ull << 10;
    g_kv_row_bytes = 512ull << 10;
    g_seq_row_bytes = row_bytes;
    g_total_vram = 16ull << 30;
    g_free_vram = g_target_bytes + 4 * g_expert_bytes + (512ull << 20) + (64ull << 20) + 1024 * g_seq_per_ctx_bytes +
                  (16ull << 20) + 256 * row_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.kv_method = "exact";
    eo.kv_ram = 32ll << 30;
    eo.speculative = false;
    eo.verbose = std::getenv("FLYX_TEST_VERBOSE") != nullptr;
    std::string err;
    Engine e;
    if (!e.load(model, eo, &err)) return check(false, "session growth (" + tag + "): load: " + err);
    if (!e.plan_dynamic()) return check(false, "session growth (" + tag + "): plans off: " + e.plan_dynamic_off());
    Session s(&e);
    if (!s.init(&err)) return check(false, "session growth (" + tag + "): session: " + err);
    const int rows = e.prefill_chunk(), wider = 2 * rows, experts = e.plan_facts(s.plan()).experts;
    const bool fits = e.plan_fits(s.plan(), 0, wider);
    Engine::PlanQuery q;
    q.prompt = 3000;
    q.expected_length = 3012;
    q.session_rows = s.seq_rows();
    Engine::PlanEstimate wide = e.plan_estimate(q, s.plan());
    if (!wide.ok) return check(false, "session growth (" + tag + "): estimate: " + wide.why);
    wide.experts = 0;
    wide.rows = wider;
    wide.device_positions = s.plan().layout.device_positions;
    wide.copies_host = s.plan().layout.copy_host;
    wide.in_place = false;
    wide.request_ms = 1e300;  // any placement the room gives
    std::vector<int32_t> prompt(3000, 7);
    Engine::PlanChange c;
    const bool tried = e.plan_move(s, wide, prompt, "test: wider passes", &c);
    const bool landed = tried && c.epoch > 0;
    check(fits == landed && s.seq() && (landed || (e.prefill_chunk() == rows && e.plan_facts(s.plan()).experts ==
                                                                                   experts)),
          "session growth (" + tag + "): " + std::to_string(wider) + "-row passes at no expert on the GPU " +
              (fits ? "fit" : "do not fit") + " by the estimate and the move " + (landed ? "lands" : "is undone") +
              " (" + c.why + ")");
    check(row_bytes ? !fits : fits, "session growth (" + tag + "): " + (row_bytes ? "the growth leaves no room for "
                                                                                   "the wider passes' session"
                                                                                 : "the wider passes fit"));
  }
}

void request_cached_shrink(const std::string& model, flyx_backend_api* delegated) {
  const auto dir = std::filesystem::temp_directory_path() / ("flyx-shrink-cache-" + std::to_string(os::process_id()));
  std::filesystem::create_directories(dir);
  const std::string old_dir = os::getenv_str(env::kStrataProfileDir);
  const auto old_rate = delegated->link_rate;
  set_profile_dir(dir.string());
  delegated->link_rate = hook_link_rate;
  const ScopedFakeClock clock;
  int fresh_calls = 0, warm_calls = 0;
  request_widths_long(model, true, &fresh_calls);
  request_widths_long(model, true, &warm_calls);
  check(warm_calls > 0 && warm_calls < fresh_calls,
        "a warm load keeps the measured shrink decision without another residency seed");
  delegated->link_rate = old_rate;
  set_profile_dir(old_dir);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

// After a request's plan moved, or a move was undone, the next request is admitted at once: admission sizes a new or
// grown session by the load's placement (full_session, plan_for_capacity), so a plan never takes the room the load
// planned for its full-context sessions (a 128K-token conversation on Q2_K_XL waited 600 s in the queue after its plan
// moved to one expert a layer more than the load kept, its own session squeezed into what was left), and a move whose
// new layout takes no snapshot of the session's state is undone with the state, not continued without it (a 40K-token
// conversation's next turn prefilled it all again).
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void request_admission(const std::string& model, flyx_backend_api* delegated) {
  reset_hooks();
  delegated->set_expert_residency = hook_set_residency;
  g_expert_caps = g_mapped_experts = g_split_memory = true;
  g_strata = true;  // seq_size reports the device's part of a layout (exact attention: no copy)
  g_model_experts = 4;
  g_target_bytes = 1ull << 30;
  g_expert_bytes = 256ull << 20;
  g_split_ws_per_row = 1ull << 20;
  g_seq_per_ctx_bytes = 512ull << 10;  // a 4,096-token session: 2 GB of K/V
  g_kv_row_bytes = 512ull << 10;
  g_total_vram = 16ull << 30;
  // every expert, 256-row passes and 1,024 positions of the session's K/V beside its own 64 MB; --joint-fit on gives
  // experts for more positions, the rest of the K/V in host memory
  g_free_vram = g_target_bytes + 4 * g_expert_bytes + (256ull << 20) + (64ull << 20) + 1024 * g_seq_per_ctx_bytes +
                (16ull << 20) + plan::device_reserve(g_total_vram, os::gpu_memory_paged());
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.joint_fit = "on";
  eo.max_ctx = 4096;
  eo.ctx_given = true;
  eo.prefill_chunk = 256;
  eo.kv_method = "exact";
  eo.kv_ram = 32ll << 30;
  eo.speculative = false;
  eo.verbose = std::getenv("FLYX_TEST_VERBOSE") != nullptr;
  std::string err;
  Engine e;
  if (!e.load(model, eo, &err)) return check(false, "admission: load: " + err);
  if (!e.plan_dynamic()) return check(false, "admission: plans off: " + e.plan_dynamic_off());
  const int experts = e.plan_facts(e.full_session()).experts;
  const int positions = e.full_session().layout.device_positions;
  PrefixCache cache(&e, 2);
  PrefixCache::Choice first;
  Session* s = cache.acquire(e.plan_for_capacity(1024), {}, {}, &first, &err);
  if (!s) return check(false, "admission: a session: " + err);
  check(experts < 4 && positions > 0 && positions < 4096 && !e.plan_fits(s->plan(), experts + 1, e.prefill_chunk()),
        "a split taking the room the load planned for a full-context session is not a plan (" +
            std::to_string(experts) + " experts and " + std::to_string(positions) + " positions on the GPU at load)");
  Engine::PlanQuery q;
  q.prompt = 800;
  q.expected_length = 812;
  q.session_rows = s->seq_rows();
  // The same move made anyway (forced): its session finds no room beside the new split, so it is undone, the K/V's
  // host budget stays as it was, and a conversation grown to the full context is admitted at once.
  Engine::PlanEstimate more = e.plan_estimate(q, s->plan());
  more.experts = experts + 1;
  more.rows = e.prefill_chunk();
  more.in_place = false;
  more.request_ms = 1e300;
  const uint64_t host = e.host_room();  // the K/V's host budget: an undone grow leaves it as it was
  {
    Engine::PlanChange moved;
    e.plan_move(*s, more, std::vector<int32_t>(800, 7), "test: more experts", &moved);
    PrefixCache::Choice grown;
    grown.id = first.id;
    Session* again = cache.acquire(e.full_session(), std::vector<int32_t>(800, 7), {}, &grown, &err);
    check(moved.epoch == 0 && e.plan_facts(e.full_session()).experts == experts && again && !grown.pressure &&
              again->capacity() >= 4096 && e.host_room() == host,
          "a move taking that room made anyway: undone, the K/V's host budget as it was (" +
              std::to_string(e.host_room() >> 20) + " MiB of " + std::to_string(host >> 20) +
              "), and the conversation grown to the full context admitted at once (" + moved.why +
              (again ? "" : "; " + err) + ")");
    if (!again) return;
    s = again;
  }
  // A move the device refuses (its passes' buffers): undone, then a grown conversation admitted at once.
  g_free_vram -= 1ull << 30;
  Engine::PlanEstimate refused = e.plan_estimate(q, s->plan());
  refused.experts = experts;
  refused.rows = 4096;
  refused.in_place = false;
  refused.request_ms = 1e300;
  std::vector<int32_t> prompt(800, 7);
  Engine::PlanChange c;
  e.plan_move(*s, refused, prompt, "test: refused", &c);
  g_free_vram += 1ull << 30;
  PrefixCache::Choice grown;
  grown.id = first.id;
  Session* again = cache.acquire(e.full_session(), prompt, {}, &grown, &err);
  check(c.epoch == 0 && again && !grown.pressure && again->capacity() >= 4096,
        "after a move undone, the conversation grown to the full context is admitted at once (" + c.why +
            (again ? "" : "; " + err) + ")");
  if (!again) return;
  // A session with a state, moved to a layout whose sequence takes no snapshot of it: undone, the state back on the
  // layout it left; not tried again from there; its next request reuses the state and is admitted at once.
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = 8;
  rq.ignore_eos = true;
  GenerateResult res;
  if (generate(*again, rq, {}, &res, &err) != 0) return check(false, "admission: generate: " + err);
  const int state = again->resident_tokens();
  Engine::PlanEstimate other = e.plan_estimate(q, again->plan());
  other.experts = e.plan_facts(again->plan()).experts;
  other.rows = e.prefill_chunk();
  other.device_positions = again->plan().layout.device_positions + 1024;
  other.in_place = false;
  other.request_ms = 1e300;
  g_refuse_snapshots = 1;
  const bool tried = e.plan_move(*again, other, prompt, "test: no snapshot", &c);
  g_refuse_snapshots = 0;
  check(tried && c.epoch == 0 && again->seq() && int(again->resident_tokens()) == state && state > 0 &&
            e.plan_refused(again->plan(), {other.experts, other.device_positions, other.copies_host,
                                           other.strata_from, other.rows}),
        "a layout taking no snapshot of the state: the move undone, the state of " + std::to_string(state) +
            " tokens back where it was, the move not chosen again from there (" + c.why + ")");
  std::vector<int32_t> follow = again->tokens();  // the conversation so far, its reply among it, and a new turn
  follow.insert(follow.end(), 40, 9);
  PrefixCache::Choice next;
  next.id = grown.id;
  Session* turn = cache.acquire(e.full_session(), follow, {}, &next, &err);
  rq.prompt = follow;
  GenerateResult after;
  const bool ran = turn && generate(*turn, rq, {}, &after, &err) == 0;
  check(turn == again && !next.pressure && ran && after.usage.reused_tokens >= state - 1,
        "its next request admitted at once and reusing the state (" + std::to_string(after.usage.reused_tokens) +
            " tokens reused of " + std::to_string(state) + (turn ? "" : "; " + err) + ")");
  if (!turn) return;
  // A move every layout of which is refused (beside the new split, the one it left, the most of it the room holds):
  // the state is given up and nothing of the conversation stays, and its next turn is a new session's, admitted at
  // once and run (the slot, its history and capacity kept, was handed back to fail every turn: "the session has no
  // sequence").
  g_fail_seqs_on_move = 2;
  e.plan_move(*turn, more, follow, "test: every layout refused", &c);
  g_seq_failures = 0;
  check(!turn->seq() && turn->capacity() == 0 && turn->history().empty() && turn->bytes().device == 0,
        "every layout refused: the state given up, nothing of the conversation kept (" + c.why + ")");
  PrefixCache::Choice lost;
  lost.id = next.id;
  Session* placed = cache.acquire(e.full_session(), follow, {}, &lost, &err);
  GenerateResult anew;
  const bool served = placed && generate(*placed, rq, {}, &anew, &err) == 0;
  check(placed && lost.id != next.id && !lost.pressure && served,
        "its next turn: a new session, admitted at once and run (" + (served ? lost.reason : err) + ")");
  turn = placed;
  if (!turn) return;
  // A move whose pages take more than the ledger has left (the residency's bytes past its estimate): the weights' lease
  // records them past the budget, the move undoes, and back where it was the lease, the sessions' room and the ledger
  // are what they were, as the device's weights are (the lease was left the whole grow short, the room the ledger
  // over-reported then handed to sessions).  A short session's move (no state: a request takes a 4,096-token one),
  // the room taken but for what leaves the grow 1 MB short of it with the session's own room back (plan_move detaches
  // it first): a grow of 512 MB.
  cache.clear();  // its sessions' room for the short one
  Session small(&e);
  if (!small.init(e.plan_for_capacity(512), &err)) return check(false, "admission: a short session: " + err);
  flyx_memory_info held{};
  e.api()->memory(e.bmodel(), &held);
  const uint64_t grow = 512ull << 20, own = small.bytes().device;
  const uint64_t left = grow - (1ull << 20) > own ? grow - (1ull << 20) - own : 0;
  std::string why;
  Lease taken = e.ledger().reserve("test", "the room", e.ledger().available() - std::min(e.ledger().available(), left),
                                   &why);
  const uint64_t lease = e.budget().weights.bytes(), room = e.budget().sessions_room, used = e.ledger().used();
  const uint64_t short_of = e.ledger().available() + own + (1ull << 20);
  check(taken.bytes() > 0 && short_of >= g_expert_bytes && short_of < lease,
        "the test's grow: past the room the move has, within the lease (" + std::to_string(short_of >> 20) + " MiB of " +
            std::to_string(lease >> 20) + ")");
  Engine::PlanEstimate past = e.plan_estimate(q, small.plan());
  past.experts = experts + 1;
  past.request_ms = 1e300;
  g_sticky_bytes = short_of - g_expert_bytes;
  e.plan_move(small, past, {}, "test: pages past the lease", &c);
  g_sticky_bytes = 0;
  flyx_memory_info now{};
  e.api()->memory(e.bmodel(), &now);
  check(c.epoch == 0 && small.seq() && now.weights == held.weights && e.budget().weights.bytes() == lease &&
            e.budget().sessions_room == room && e.ledger().used() == used && e.host_room() == host &&
            c.why.find("the weights' lease found no room") != std::string::npos,
        "pages past the weights' lease: undone, the lease " + std::to_string(e.budget().weights.bytes() >> 20) +
            " MiB as before (" + std::to_string(lease >> 20) + "), the sessions' room " +
            std::to_string(e.budget().sessions_room >> 20) + " MiB (" + std::to_string(room >> 20) + "), the ledger " +
            std::to_string(e.ledger().used() >> 20) + " MiB in use (" + std::to_string(used >> 20) +
            "), the device's weights back (" + c.why + ")");
  // Production SWA path via real desc.states[i].window (no mock g_swa_window):
  // 1) Target SWA (unmodified tiny_inkling2_bf16.gguf, real desc.states[i].window = 8): fit_before_open reads
  //    max_swa_window = 8 from desc.states and probes at 8 + 5120 = 5128 and 9224 (distinct from the 4096 fallback
  //    9216/13312 and non-SWA 512/4096), loading cleanly while true gpu_only_kv still fast-fails before open().
  // 2) Multi-window (target window = 8, DSpark draft window = 8192 > fit_ctx = 4096): max_swa_window must include
  //    draft states (8192 > 8) and probe at 8192 + 5120 = 13312 and 17408 (past the 8192 window); skipping draft
  //    states would probe 5128/9224 inside the draft SWA ring and falsely fast-fail as gpu_only_kv.
  {
    const auto dir = std::filesystem::path(model).parent_path();
    const auto pid = std::to_string(os::process_id());
    const auto tmp = std::filesystem::temp_directory_path();
    const std::string dspark_8k = (tmp / ("flyx_swa_dspark8k_" + pid + ".gguf")).string();
    struct Cleanup {
      std::string file;
      ~Cleanup() {
        std::error_code ec;
        if (!file.empty()) std::filesystem::remove(file, ec);
      }
    } cleanup{dspark_8k};
    const std::string dspark_src = (dir / "dspark-tiny-q8.gguf").string();
    const bool okd =
        std::filesystem::exists(dspark_src) && patch_gguf_u32(dspark_src, dspark_8k, "dflash.attention.sliding_window", 8192);
    check(okd, "patched real dspark-tiny-q8.gguf dflash.attention.sliding_window to 8192");
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    const os::ScopedHostMemoryForTest swa_host([] {
      os::HostMemory m;
      m.total = m.host_total = 32ull << 30;
      m.available = m.host_available = g_open_calls > 0 ? (8192ull << 20) : (6400ull << 20);
      m.min_free = 64ull << 20;
      m.watermark_headroom = 16ull << 20;
      m.process_anon = 96ull << 20;
      m.process_file = 32ull << 20;
      m.process_rss = 128ull << 20;
      return m;
    });
    auto run_real_swa = [&](const std::string& mpath, const std::string& dpath, bool gpu_only, uint64_t est_more,
                            uint64_t free_extra, int expect_lo, int expect_hi) {
      reset_hooks();
      g_expert_caps = g_mapped_experts = g_pinned_only_offload = g_est_runtime = g_strata = true;
      g_gpu_only_kv = gpu_only;
      g_model_experts = 8;
      g_target_bytes = 5ull << 30;
      g_dflash_bytes = 0;
      g_dflash_savings = 0;
      g_expert_bytes = 1536ull << 20;
      g_ws_per_row = 256ull << 10;
      g_window_kv_row_bytes = 160ull << 10;
      g_swa_window = -1;  // derive window directly from real desc->states[i].window!
      g_kv_row_bytes = g_seq_per_ctx_bytes = 32ull << 10;
      g_seq_fixed_bytes = g_est_session = 64ull << 20;
      g_est_oracle_per_tok = 4;
      g_est_session_more = est_more;
      g_allocator_experts = 4;
      g_total_vram = 16ull << 30;
      g_free_vram = reserve + (11ull << 30) + free_extra;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 4096;  // fit_ctx (4096) < draft window (8192)
      eo.ctx_given = true;
      eo.kv_method = "exact";
      eo.plan_switch = "off";
      if (dpath.empty()) {
        eo.speculative = false;
        eo.drafter = "none";
      } else {
        eo.speculative = true;
        eo.drafter = "dspark";
        eo.drafter_files = {dpath};
      }
      Engine eng;
      std::string load_err;
      const bool ok = eng.load(mpath, eo, &load_err);
      const bool probed_lo = std::find(g_est_ctx.begin(), g_est_ctx.end(), expect_lo) != g_est_ctx.end();
      const bool probed_hi = std::find(g_est_ctx.begin(), g_est_ctx.end(), expect_hi) != g_est_ctx.end();
      return std::tuple{ok, g_open_calls, probed_lo && probed_hi, load_err};
    };
    // 1) Real target SWA window=8: probes 5128 & 9224 (reading desc.states[i].window, not 4096 fallback) and loads.
    const auto r_tgt = run_real_swa(model, "", false, 128ull << 20, 192ull << 20, 5128, 9224);
    check(std::get<0>(r_tgt) && std::get<1>(r_tgt) >= 1 && std::get<2>(r_tgt),
          "real target desc.states[i].window=8 probes 5128/9224 and loads cleanly: " + std::get<3>(r_tgt));
    // The tight host memory (6400 MiB) keeps 4 experts on the GPU, where none would leave the context room: the
    // refusals name host memory.
    const auto r_tgt_gpu = run_real_swa(model, "", true, 0, 180ull << 20, 5128, 9224);
    check(!std::get<0>(r_tgt_gpu) && std::get<1>(r_tgt_gpu) == 0 && std::get<2>(r_tgt_gpu) &&
              std::get<3>(r_tgt_gpu).find("Not enough host memory") != std::string::npos,
          "real target desc.states[i].window=8 with true gpu_only_kv fast-fails before open(): " +
              std::get<3>(r_tgt_gpu));
    // 2) Multi-window (target window=8 + draft DSpark window=8192) at fit_ctx=4096: must pick max=8192 (including
    // draft state!) and probe 13312/17408 instead of probing 5128/9224 inside the draft SWA ring.
    if (okd) {
      const auto r_multi = run_real_swa(model, dspark_8k, false, 128ull << 20, 832ull << 20, 13312, 17408);
      check(std::get<0>(r_multi) && std::get<1>(r_multi) >= 1 && std::get<2>(r_multi),
            "multi-window (target 8 + draft 8192) at fit_ctx=4096 scans draft SWA window=8192 (probes 13312/17408) "
            "and loads: " +
                std::get<3>(r_multi));
      const auto r_multi_gpu = run_real_swa(model, dspark_8k, true, 0, 750ull << 20, 13312, 17408);
      check(!std::get<0>(r_multi_gpu) && std::get<1>(r_multi_gpu) == 0 && std::get<2>(r_multi_gpu) &&
                std::get<3>(r_multi_gpu).find("Not enough host memory") != std::string::npos,
            "multi-window (target 8 + draft 8192) with true gpu_only_kv still fast-fails before open(): " +
                std::get<3>(r_multi_gpu));
    }
  }
  // 3) Pre-open joint_fit_of under Linux 7.0 warm driver pool (6 GiB pageable, 24 GiB pinnable): long-context mapped
  //    K/V (8 GiB > 6 GiB pageable) beside mapped experts carrying pageable offload bytes must deduct session_host via
  //    minus_mapped (not minus) so pre-open joint-fit still lowers experts in a single open.
  // 4) Post-open fewer-experts joint-fit loop (engine.cpp: place_in_room(..., 0, FLYX_STRATA_ADVISE, pg_left)):
  //    when real session VRAM exceeds the pre-open estimate and pg_left (~1.25 GiB) is positive if truncated to int
  //    max_ctx, place_in_room must use budget_.layout.max_ctx (0) and enforce pg_left as host_pageable_budget,
  //    reopening at fewer experts.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    const os::ScopedHostMemoryForTest warm_host([] {
      os::HostMemory m;
      m.total = 32ull << 30;
      m.available = 6ull << 30;
      m.host_total = 32ull << 30;
      m.host_available = 24ull << 30;
      m.cgroup_v2 = true;
      m.cgroup_limit = 32ull << 30;
      m.cgroup_available = 6ull << 30;
      m.cgroup_non_file_available = 6ull << 30;
      m.cgroup_pinnable_available = 24ull << 30;
      m.cgroup_current = 26ull << 30;
      m.cgroup_anon = 8ull << 30;
      m.cgroup_kernel = 18ull << 30;
      m.cgroup_kernel_reclaimable = 18ull << 30;
      m.min_free = 64ull << 20;
      m.watermark_headroom = 16ull << 20;
      m.process_anon = 96ull << 20;
      m.process_file = 32ull << 20;
      m.process_rss = 128ull << 20;
      return m;
    });
    // Pre-open joint_fit_of with warm driver pool + 8 GiB mapped K/V + mapped experts carrying pageable offload bytes.
    {
      reset_hooks();
      g_expert_caps = g_mapped_experts = g_split_memory = g_strata = true;
      g_pinned_only_offload = false;  // each offloaded expert reports both offload_pinned and offload_pageable bytes
      g_model_experts = 4;
      g_target_bytes = 1ull << 30;
      g_expert_bytes = 512ull << 20;
      g_seq_per_ctx_bytes = g_kv_row_bytes = 512ull << 10;  // 16K ctx = 8 GiB mapped K/V (> 6 GiB pageable)
      g_seq_fixed_bytes = 64ull << 20;
      g_total_vram = 16ull << 30;
      g_free_vram = g_target_bytes + 4 * g_expert_bytes + (512ull << 20) + g_seq_fixed_bytes +
                    1024 * g_seq_per_ctx_bytes + (16ull << 20) + reserve;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.joint_fit = "on";
      eo.max_ctx = 16384;
      eo.ctx_given = true;
      eo.prefill_chunk = 256;
      eo.kv_method = "exact";
      eo.kv_ram = -1;
      eo.speculative = false;
      eo.drafter = "none";
      eo.plan_switch = "off";
      Engine e_jf;
      std::string err;
      const bool ok = e_jf.load(model, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts - 1) : g_model_experts;
      check(ok && kept < 4 && g_open_calls == 1,
            "Linux 7.0 warm pool: pre-open joint_fit_of uses minus_mapped so 8 GiB mapped K/V still lowers experts "
            "with pageable offload bytes in 1 open (kept=" +
                std::to_string(kept) + ", opens=" + std::to_string(g_open_calls) + "): " + err);
    }
    {
      request_plans_setup();
      g_allocator_experts = -1;
      auto eo = request_plans_options("pageable_kv=on");
      eo.drafter = "none";
      eo.joint_fit = "on";
      eo.plan_switch = "off";
      eo.kv_method = "strata:2";
      eo.kv_gpu = 1024;
      eo.kv_ram = -1;
      eo.max_ctx = 16384;  // more ordinary K/V than the 6 GiB pageable ceiling at every split
      eo.ctx_given = true;
      eo.verbose = true;
      static bool fitted_before_open;
      fitted_before_open = false;
      log::set_sink([](log::Level, std::string_view msg) {
        fitted_before_open |= msg.starts_with("flyx: joint fit for the target:");
      });
      Engine e;
      std::string err;
      const bool ok = e.load(model, eo, &err);
      log::set_sink(nullptr);
      check(!ok && !fitted_before_open, "pre-open joint fit cannot spend driver-pool pages on pageable K/V: " + err);
    }
    // Post-open joint-fit loop: pre-open estimate omits 768 MiB real session VRAM (g_extra_fn), so open #1 keeps 4
    // experts; post-open joint-fit tries fewer experts with pg_left (~1.25 GiB > 0 as int) and must reopen at < 4.
    {
      reset_hooks();
      g_expert_caps = g_mapped_experts = g_split_memory = g_strata = g_pinned_only_offload = true;
      g_model_experts = 4;
      g_target_bytes = 1ull << 30;
      g_expert_bytes = 256ull << 20;
      g_seq_per_ctx_bytes = g_kv_row_bytes = 256ull << 10;  // 4K ctx = 1 GiB K/V
      g_seq_fixed_bytes = 64ull << 20;
      g_extra_fn = [](int, bool, bool) -> uint64_t { return 768ull << 20; };  // real session adds 768 MiB post-open
      g_total_vram = 16ull << 30;
      g_free_vram = g_target_bytes + 4 * g_expert_bytes + (512ull << 20) + g_seq_fixed_bytes +
                    4096 * g_seq_per_ctx_bytes + (16ull << 20) + reserve;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.joint_fit = "on";
      eo.max_ctx = 4096;
      eo.ctx_given = true;
      eo.prefill_chunk = 256;
      eo.kv_method = "exact";
      eo.kv_ram = int64_t(1536ull << 20);  // 1.5 GiB -> pg_left ~ 1.25 GiB (positive 32-bit int if passed as max_ctx!)
      eo.speculative = false;
      eo.drafter = "none";
      eo.plan_switch = "off";
      delegated->estimate_load = [](const flyx_model_desc* d, const flyx_open_options* o, uint64_t free,
                                    uint64_t total, flyx_load_estimate* e) {
        const int rc = hook_estimate_load(d, o, free, total, e);
        if (!rc && e->offload_pinned_bytes) e->offload_pinned_bytes += 2ull << 30;
        return rc;
      };
      Engine e_post;
      std::string err;
      const bool ok = e_post.load(model, eo, &err);
      delegated->estimate_load = hook_estimate_load;
      const int kept = g_used_experts ? int(g_used_experts - 1) : g_model_experts;
      check(ok && kept < 4 && g_open_calls == 2,
            "post-open joint fit reopens when weights exceed the session cap but hosted K/V fits it "
            "(kept=" +
                std::to_string(kept) + ", opens=" + std::to_string(g_open_calls) + "): " + err);
    }
    {
      reset_hooks();
      g_expert_caps = g_mapped_experts = g_split_memory = g_strata = g_pinned_only_offload = true;
      g_model_experts = 4;
      g_target_bytes = 1ull << 30;
      g_expert_bytes = 256ull << 20;
      g_expert_pin_budget = g_expert_bytes;  // the first cold expert maps; a smaller split falls back to CPU dots
      g_pin_fallback_cpu = true;
      g_seq_per_ctx_bytes = g_kv_row_bytes = 256ull << 10;
      g_total_vram = 16ull << 30;
      g_dspark_bytes = 512ull << 20;
      g_free_vram = g_target_bytes + 4 * g_expert_bytes + (512ull << 20) + g_seq_fixed_bytes +
                    4096 * g_seq_per_ctx_bytes + (16ull << 20) + reserve;
      auto eo = request_plans_options("expert_path=mapped");
      eo.joint_fit = "on";
      eo.ctx_given = true;
      eo.drafter = "dspark";
      eo.speculative = true;
      eo.drafter_files = {(std::filesystem::path(model).parent_path() / "dspark-tiny-q8.gguf").string()};
      eo.plan_switch = "off";
      Engine drafted;
      std::string err;
      const bool ok = drafted.load(model, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts - 1) : g_model_experts;
      check(ok && std::string(drafted.drafter()) == "dspark" && kept == 3 && g_open_calls == 1,
            "pre-open joint fit rejects splits that exceed the mapped pin budget beside DSpark (kept=" +
                std::to_string(kept) + ", opens=" + std::to_string(g_open_calls) + "): " + err);
    }
    for (const char* joint : {"off", "on"}) {
      auto setup = [&] {
        reset_hooks();
        g_expert_caps = g_layer_caps = g_mapped_experts = g_strata = g_pinned_only_offload = true;
        g_model_experts = 4;
        g_model_dense_layers = 1;
        g_target_bytes = 1ull << 30;
        g_expert_bytes = 256ull << 20;
        g_layer_bytes = 128ull << 20;
        g_expert_pin_budget = 320ull << 20;
        g_pin_fallback_cpu = true;
        g_dspark_bytes = g_layer_bytes;
        g_seq_per_ctx_bytes = g_kv_row_bytes = 16ull << 10;
        g_ws_per_row = 4096;
        g_total_vram = 16ull << 30;
        g_allocator_experts = 3;
        g_free_vram = g_target_bytes + 3 * g_expert_bytes + g_layer_bytes + (608ull << 20) + reserve;
      };
      setup();
      auto eo = request_plans_options("expert_path=mapped");
      eo.joint_fit = joint;
      eo.ctx_given = true;
      eo.drafter = "none";
      eo.plan_switch = "off";
      std::string err;
      {
        Engine plain;
        const bool ok = plain.load(model, eo, &err);
        check(ok && g_used_experts == flyx_encode_cap(3) && g_used_layers == 0 && g_cpu_path_opens == 0,
              std::string("plain decoding maps 256 MiB of experts without streaming a dense layer (joint=") + joint +
                  "): " + err);
      }
      setup();
      eo.drafter = "dspark";
      eo.speculative = true;
      eo.drafter_files = {(std::filesystem::path(model).parent_path() / "dspark-tiny-q8.gguf").string()};
      Engine drafted;
      err.clear();
      const bool ok = drafted.load(model, eo, &err);
      check(!ok && err.find("CPU") != std::string::npos && err.find("fits both") == std::string::npos,
            std::string("streaming 128 MiB beside DSpark cannot replace mapped experts with CPU dots (joint=") + joint +
                ", expert cap=" + std::to_string(g_used_experts) + ", layer cap=" + std::to_string(g_used_layers) +
                ", CPU-path attempts=" + std::to_string(g_cpu_path_opens) + "): " + err);
    }
    {
      reset_hooks();
      g_expert_caps = g_cpu_experts = g_split_memory = g_strata = true;
      g_model_experts = 4;
      g_target_bytes = 1ull << 30;
      g_expert_bytes = 256ull << 20;
      g_seq_per_ctx_bytes = g_kv_row_bytes = 256ull << 10;
      g_total_vram = 16ull << 30;
      g_dspark_bytes = 0;  // only the real session's extra device bytes surprise the estimate
      g_extra_fn = [](int, bool, bool) -> uint64_t { return 256ull << 20; };
      g_free_vram = g_target_bytes + 4 * g_expert_bytes + (512ull << 20) + g_seq_fixed_bytes +
                    4096 * g_seq_per_ctx_bytes + (16ull << 20) + reserve;
      auto eo = request_plans_options("expert_path=cpu,expert_cpu_kernels=0");
      eo.joint_fit = "on";
      eo.ctx_given = true;
      eo.drafter = "dspark";
      eo.speculative = true;
      eo.drafter_files = {(std::filesystem::path(model).parent_path() / "dspark-tiny-q8.gguf").string()};
      eo.plan_switch = "off";
      Engine drafted;
      std::string err;
      const bool ok = drafted.load(model, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts - 1) : g_model_experts;
      check(ok && std::string(drafted.drafter()) == "dspark" && kept == 4 && g_open_calls == 1 &&
                drafted.kv_layout().device_positions < eo.max_ctx,
            "post-open joint fit keeps full expert residency beside DSpark with generic CPU dots (kept=" +
                std::to_string(kept) + ", opens=" + std::to_string(g_open_calls) + "): " + err);
    }
  }
  {
    // The initial split streams five layers and maps one expert. The K/V estimate rules out a smaller split before
    // open, but seq_size finds room for most K/V on the GPU. Moving another expert to mapped pages costs 256 MiB.
    constexpr uint64_t GiB = 1ull << 30;
    const uint64_t reserve = plan::device_reserve(16 * GiB, os::gpu_memory_paged());
    const int other_models = g_open_now;
    int first_loaded = -1;
    const os::ScopedHostMemoryForTest shared_host([&] {
      os::HostMemory m;
      m.total = m.host_total = 32ull << 30;
      const int kept = g_used_experts ? int(g_used_experts - 1) : g_model_experts;
      const bool loaded = g_open_now > other_models;
      if (loaded && first_loaded < 0) first_loaded = kept;
      const uint64_t offload = loaded ? 5 * g_layer_bytes + uint64_t(g_model_experts - kept) * g_expert_bytes : 0;
      m.available = m.host_available = (5ull << 30) - offload;
      return m;
    });
    reset_hooks();
    g_expert_caps = g_layer_caps = g_mapped_experts = g_strata = g_pinned_only_offload = true;
    g_model_experts = 4;
    g_target_bytes = GiB;
    g_expert_bytes = 256ull << 20;
    g_layer_bytes = 768ull << 20;
    g_kv_row_bytes = 320ull << 10;
    g_seq_per_ctx_bytes = 256ull << 10;
    g_ws_per_row = 4096;
    g_total_vram = 16 * GiB;
    g_free_vram = g_target_bytes + 3 * g_expert_bytes + 3 * g_layer_bytes + (880ull << 20) + reserve;
    auto eo = request_plans_options("");
    eo.joint_fit = "on";
    eo.ctx_given = true;
    eo.gpu_layers = 3;
    eo.kv_ram = -1;
    eo.ram_reserve = 0;
    eo.plan_switch = "off";
    Engine mixed;
    std::string err;
    const bool ok = mixed.load(model, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts - 1) : g_model_experts;
    check(ok && first_loaded == 3 && kept == 2 && g_open_calls == 2 && g_used_layers == flyx_encode_cap(3),
          "mixed allocators reopen from 4 to 4.25 GiB of offload with 1 GiB of equal host room (kept " +
              std::to_string(first_loaded) + " -> " + std::to_string(kept) + ", opens=" + std::to_string(g_open_calls) +
              "): " + err);
  }
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void test_moe_offload_reclaim_m3(const std::string& packed_moe_df, const std::string& packed_moe_ds,
                                 const std::vector<int32_t>& plain_ref, flyx_backend_api* delegated) {
  static int s_path = 3;
  static int s_hybrid_mode = 0;
  static int s_rounds = 1;
  static double s_cpu_dot_bps = 0.0;
  static double s_hybrid_dot_bps = 0.0;
  static bool s_use_routes = false;
  auto* orig_pf = delegated->plan_facts;
  auto* orig_routes = delegated->expert_cold_routes;
  auto* orig_link = delegated->link_rate;
  delegated->link_rate = hook_link_rate;
  delegated->plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) -> int {
    if (!out) return -1;
    *out = {};
    out->path = s_path;
    out->hybrid_mode = s_hybrid_mode;
    out->rounds = s_rounds;
    out->cpu_gpu_order = 1;
    out->cpu_dot[1] = s_cpu_dot_bps;
    if (s_rounds >= 0 && s_rounds < 3) out->hybrid_dot[s_rounds] = s_hybrid_dot_bps;
    return 0;
  };
  delegated->expert_cold_routes = [](flyx_bmodel*, int rows, double* out, int n) -> int {
    if (!s_use_routes || rows != 1 || !out || n < 5) return 0;
    out[0] = 4.0;
    out[1] = 3.0;
    out[2] = 2.0;
    out[3] = 1.0;
    out[4] = 0.0;
    return 5;
  };
  auto run_m3 = [&](int path, int hybrid_mode, int rounds, double cpu_dot_bps, double hybrid_dot_bps,
                    double mapped_bpms, double dma_bpms, bool use_routes, bool want_drop, const char* label) {
    reset_hooks();
    delegated->set_expert_residency = nullptr;
    s_path = path;
    s_hybrid_mode = hybrid_mode;
    s_rounds = rounds;
    s_cpu_dot_bps = cpu_dot_bps;
    s_hybrid_dot_bps = hybrid_dot_bps;
    s_use_routes = use_routes;
    g_total_vram = 16ull << 30;
    g_expert_caps = true;
    g_mapped_experts = true;
    g_model_experts = 4;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 128ull << 20;
    g_dflash_bytes = 256ull << 20;
    g_dflash_savings = 0;
    g_session_bytes = 256ull << 20;
    g_ws_per_row = 128ull << 10;
    g_est_runtime = true;
    g_mapped_read_bytes_per_ms = mapped_bpms;
    g_link_rate_bytes_per_ms = dma_bpms;
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 4 * g_expert_bytes +
                  g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
    g_round_delay_us_fn = [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 20000 : 15000; };
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.kv_method = "exact";
    eo.kv_ram = int64_t(4ull << 30);
    eo.speculative = true;
    eo.lookup = false;
    eo.plan_switch = "off";
    Engine e;
    std::string err;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    const bool dropped = std::string_view(e.drafter()) == "none";
    const int want_kept = want_drop ? 4 : 2;
    check(loaded && dropped == want_drop && kept == want_kept && tokens(e) == plain_ref,
          std::string("m3 ") + label + " (drafter=" + std::string(e.drafter()) + ", kept=" + std::to_string(kept) +
              "): " + err);
  };
  auto* orig_bytes = delegated->expert_cold_bytes;
  // (a) Fast PCIe DMA (20 GB/s) + slow CPU cold dots (1e6 B/s = 1e3 B/ms): prices CPU dots, drops 15 ms drafter.
  //     Uses expert_cold_routes with expert_cold_bytes == nullptr (CPU archive path).
  delegated->expert_cold_bytes = nullptr;
  run_m3(/*path=*/3, /*hybrid_mode=*/0, /*rounds=*/1, /*cpu_dot_bps=*/1e6, /*hybrid_dot_bps=*/0.0,
         /*mapped_bpms=*/0.0, /*dma_bpms=*/20e6, /*use_routes=*/true, /*want_drop=*/true,
         "cpu cold path slow cpu_dot vs fast dma");
  // (b) Slow PCIe DMA (1e3 B/ms) + fast CPU cold dots (1e15 B/s): prices CPU dots, keeps 15 ms drafter.
  run_m3(/*path=*/3, /*hybrid_mode=*/0, /*rounds=*/1, /*cpu_dot_bps=*/1e15, /*hybrid_dot_bps=*/0.0,
         /*mapped_bpms=*/0.0, /*dma_bpms=*/1e3, /*use_routes=*/true, /*want_drop=*/false,
         "cpu cold path fast cpu_dot vs slow dma");
  // (c) CPU cold path with unmeasured cpu_dot + slow DMA: abstains instead of substituting DMA, keeps drafter.
  run_m3(/*path=*/3, /*hybrid_mode=*/0, /*rounds=*/1, /*cpu_dot_bps=*/0.0, /*hybrid_dot_bps=*/0.0,
         /*mapped_bpms=*/0.0, /*dma_bpms=*/1e3, /*use_routes=*/true, /*want_drop=*/false,
         "cpu cold path unmeasured cpu_dot abstains");
  // Provide a real per-bucket cold-bytes curve for hybrid rate checks (d)-(i) so they test rate math, not null-callback
  // withholding (tested explicitly in (l) below).
  delegated->expert_cold_bytes = [](flyx_bmodel*, int32_t /*target_only*/, flyx_cold_bytes_point* out, int n) -> int {
    if (!out || n < 5) return 0;
    for (int i = 0; i < 5; ++i) {
      const double rem = double(4 - i) / 4.0;
      const double tot = 60000.0 * rem;
      if (s_path == 2 && s_hybrid_mode == 2) {
        out[i] = {tot, 0.0, 0.0, 0.0, tot};
      } else if (s_path == 2 && s_hybrid_mode == 1) {
        out[i] = {tot, 0.0, 40000.0 * rem, 20000.0 * rem, 0.0};
      } else {
        out[i] = {tot, tot, 0.0, 0.0, 0.0};
      }
    }
    return 5;
  };
  // (d) Hybrid path with unmeasured mapped_rate and hybrid_dot + slow DMA: abstains, keeps drafter.
  run_m3(/*path=*/2, /*hybrid_mode=*/1, /*rounds=*/1, /*cpu_dot_bps=*/0.0, /*hybrid_dot_bps=*/0.0,
         /*mapped_bpms=*/0.0, /*dma_bpms=*/1e3, /*use_routes=*/false, /*want_drop=*/false,
         "hybrid path unmeasured rates abstains");
  // (e) Hybrid mode 1 (gate|up only): arbitrarily fast hybrid_dot + cpu_dot cannot eliminate slow mapped down read.
  run_m3(/*path=*/2, /*hybrid_mode=*/1, /*rounds=*/1, /*cpu_dot_bps=*/1e15, /*hybrid_dot_bps=*/1e15,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/true,
         "hybrid mode 1 fast cpu cannot eliminate slow mapped down");
  // (f) Hybrid mode 2 (whole pairs): fast hybrid_dot overlaps down too, so reclaim saves ~0 ms and keeps drafter.
  run_m3(/*path=*/2, /*hybrid_mode=*/2, /*rounds=*/2, /*cpu_dot_bps=*/1e6, /*hybrid_dot_bps=*/1e15,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/false,
         "hybrid mode 2 fast hybrid_dot overlaps whole pairs");
  // (g) Hybrid mode 1 uses hybrid_dot (slow) rather than cpu_dot (fast): drops 15 ms drafter.
  run_m3(/*path=*/2, /*hybrid_mode=*/1, /*rounds=*/2, /*cpu_dot_bps=*/1e15, /*hybrid_dot_bps=*/1e6,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/true,
         "hybrid mode 1 prices hybrid_dot not cpu_dot");
  // (h) Hybrid mode 1 with unmeasured hybrid_dot + slow mapped_rate: withholds estimate instead of using mapped alone.
  run_m3(/*path=*/2, /*hybrid_mode=*/1, /*rounds=*/1, /*cpu_dot_bps=*/0.0, /*hybrid_dot_bps=*/0.0,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/false,
         "hybrid mode 1 missing hybrid_dot withholds");
  // (i) Hybrid mode 1 with both fast mapped_rate and fast hybrid_dot: tiny reclaim savings, keeps drafter.
  run_m3(/*path=*/2, /*hybrid_mode=*/1, /*rounds=*/1, /*cpu_dot_bps=*/1e6, /*hybrid_dot_bps=*/1e15,
         /*mapped_bpms=*/1e9, /*dma_bpms=*/1e3, /*use_routes=*/false, /*want_drop=*/false,
         "hybrid mode 1 fast mapped and fast hybrid_dot keeps drafter");

  // (j) H3 page plateau: mapped path with slow reads, but expert_cold_bytes shows zero byte delta between
  //     resident cap 2 and reclaimed cap 4 -> zero latency credit -> keeps winning 15 ms drafter.
  static bool s_plateau = false;
  delegated->expert_cold_bytes = [](flyx_bmodel*, int32_t /*target_only*/, flyx_cold_bytes_point* out, int n) -> int {
    if (!out || n < 5) return 0;
    if (s_plateau) {
      for (int i = 0; i < 5; ++i) out[i] = {40000.0, 40000.0, 0.0, 0.0, 0.0};
    } else {
      out[0] = {40000.0, 40000.0, 0.0, 0.0, 0.0};
      out[1] = {40000.0, 40000.0, 0.0, 0.0, 0.0};
      out[2] = {40000.0, 40000.0, 0.0, 0.0, 0.0};
      out[3] = {20000.0, 20000.0, 0.0, 0.0, 0.0};
      out[4] = {0.0, 0.0, 0.0, 0.0, 0.0};
    }
    return 5;
  };
  s_plateau = true;
  run_m3(/*path=*/1, /*hybrid_mode=*/0, /*rounds=*/1, /*cpu_dot_bps=*/0.0, /*hybrid_dot_bps=*/0.0,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/false,
         "mapped page plateau gives zero credit and keeps drafter");
  // (k) H3 page boundary: same slow mapped reads, expert_cold_bytes drops from 40000 B at cap 2 to 0 B at cap 4 ->
  //     reclaim saves 40 ms (> 5 ms drafter gain) -> drops drafter.
  s_plateau = false;
  run_m3(/*path=*/1, /*hybrid_mode=*/0, /*rounds=*/1, /*cpu_dot_bps=*/0.0, /*hybrid_dot_bps=*/0.0,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/true,
         "mapped page boundary credits cold-byte drop and drops drafter");
  // (l) Unpriced mapped/hybrid curve: null callback, empty (0), or short (< cand_exp + 1) expert_cold_bytes must
  //     withhold mapped/hybrid credit instead of falling back to ideal per-expert linear stepping across page plateaus.
  delegated->expert_cold_bytes = nullptr;
  run_m3(/*path=*/1, /*hybrid_mode=*/0, /*rounds=*/1, /*cpu_dot_bps=*/0.0, /*hybrid_dot_bps=*/0.0,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/false,
         "null expert_cold_bytes callback on mapped path withholds credit instead of linear fallback");
  run_m3(/*path=*/2, /*hybrid_mode=*/1, /*rounds=*/1, /*cpu_dot_bps=*/1e15, /*hybrid_dot_bps=*/1e15,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/false,
         "null expert_cold_bytes callback on hybrid path withholds credit instead of linear fallback");
  delegated->expert_cold_bytes = [](flyx_bmodel*, int32_t, flyx_cold_bytes_point*, int) -> int { return 0; };
  run_m3(/*path=*/1, /*hybrid_mode=*/0, /*rounds=*/1, /*cpu_dot_bps=*/0.0, /*hybrid_dot_bps=*/0.0,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/false,
         "empty mapped cold curve withholds credit instead of linear fallback");
  delegated->expert_cold_bytes = [](flyx_bmodel*, int32_t, flyx_cold_bytes_point* out, int n) -> int {
    if (!out || n < 3) return 0;
    out[0] = out[1] = out[2] = {40000.0, 40000.0, 0.0, 0.0, 0.0};
    return 3;  // covers resident cap 2 but stops short of cand cap 4
  };
  run_m3(/*path=*/1, /*hybrid_mode=*/0, /*rounds=*/1, /*cpu_dot_bps=*/0.0, /*hybrid_dot_bps=*/0.0,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/false,
         "short mapped cold curve missing cand endpoint withholds credit");
  // (m) M2 target_only split for plain-target reopen: drafted split (target_only=0) is flat at 40000 B across
  //     caps 0..4, while target-only split (target_only=1) drops to 0 B at cap 4 -> core must query target_only=1
  //     for the plain-target candidate, credit the 40 ms de-concentration drop, and drop the drafter.
  static int s_seen_target_only_0 = 0;
  static int s_seen_target_only_1 = 0;
  s_seen_target_only_0 = 0;
  s_seen_target_only_1 = 0;
  delegated->expert_cold_bytes = [](flyx_bmodel*, int32_t target_only, flyx_cold_bytes_point* out, int n) -> int {
    if (!out || n < 5) return 0;
    if (target_only != 0) {
      ++s_seen_target_only_1;
      for (int i = 0; i < 5; ++i) out[i] = {0.0, 0.0, 0.0, 0.0, 0.0};
    } else {
      ++s_seen_target_only_0;
      for (int i = 0; i < 5; ++i) out[i] = {40000.0, 40000.0, 0.0, 0.0, 0.0};
    }
    return 5;
  };
  run_m3(/*path=*/1, /*hybrid_mode=*/0, /*rounds=*/1, /*cpu_dot_bps=*/0.0, /*hybrid_dot_bps=*/0.0,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/true,
         "M2 plain-reopen candidate queries target_only=1 curve and credits de-concentration");
  check(s_seen_target_only_0 > 0 && s_seen_target_only_1 > 0,
        "M2 core queried both target_only=0 (current) and target_only=1 (plain reopen)");

  // (n) M5 down-only promotion in gate|up-only hybrid: fast CPU hides gate|up (par ~ 0), so promoting 12000 B of
  //     mapped down alone saves the full 12000 / 1e3 = 12 ms (> 5 ms drafter gain), NOT 12000 / (3e3) = 4 ms -> drops.
  static flyx_cold_bytes_point s_m5_cur{}, s_m5_cand{};
  delegated->expert_cold_bytes = [](flyx_bmodel*, int32_t /*target_only*/, flyx_cold_bytes_point* out, int n) -> int {
    if (!out || n < 5) return 0;
    out[0] = out[1] = out[2] = s_m5_cur;
    out[3] = out[4] = s_m5_cand;
    return 5;
  };
  s_m5_cur = {52000.0, 0.0, 40000.0, 12000.0, 0.0};
  s_m5_cand = {40000.0, 0.0, 40000.0, 0.0, 0.0};
  run_m3(/*path=*/2, /*hybrid_mode=*/1, /*rounds=*/1, /*cpu_dot_bps=*/1e15, /*hybrid_dot_bps=*/1e15,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/true,
         "M5 hybrid down-only promotion gets full mapped_rate credit and drops drafter");
  // (o) M5 gate|up-only promotion under fast CPU: promoting 40000 B of CPU-hidden gate|up saves ~0 ms -> keeps drafter.
  s_m5_cur = {52000.0, 0.0, 40000.0, 12000.0, 0.0};
  s_m5_cand = {12000.0, 0.0, 0.0, 12000.0, 0.0};
  run_m3(/*path=*/2, /*hybrid_mode=*/1, /*rounds=*/1, /*cpu_dot_bps=*/1e15, /*hybrid_dot_bps=*/1e15,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/false,
         "M5 hybrid gate|up-only promotion under fast CPU saves ~0 ms and keeps drafter");
  // (p) M5 mixed model (mapped_only + hybrid_whole) in mode 2: promoting 12000 B of mapped_only saves 12 ms -> drops,
  //     while promoting 40000 B of fast-CPU hybrid_whole saves ~0 ms -> keeps drafter.
  s_m5_cur = {52000.0, 12000.0, 0.0, 0.0, 40000.0};
  s_m5_cand = {40000.0, 0.0, 0.0, 0.0, 40000.0};
  run_m3(/*path=*/2, /*hybrid_mode=*/2, /*rounds=*/2, /*cpu_dot_bps=*/1e15, /*hybrid_dot_bps=*/1e15,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/true,
         "M5 mixed mapped_only promotion under mode 2 gets full mapped_rate credit and drops drafter");
  s_m5_cand = {12000.0, 12000.0, 0.0, 0.0, 0.0};
  run_m3(/*path=*/2, /*hybrid_mode=*/2, /*rounds=*/2, /*cpu_dot_bps=*/1e15, /*hybrid_dot_bps=*/1e15,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/false,
         "M5 mixed hybrid_whole promotion under fast CPU saves ~0 ms and keeps drafter");
  // (q) M5 unpopulated hybrid buckets (total > 0 with all 4 buckets 0) must withhold hybrid credit -> keeps drafter.
  s_m5_cur = {40000.0, 0.0, 0.0, 0.0, 0.0};
  s_m5_cand = {0.0, 0.0, 0.0, 0.0, 0.0};
  run_m3(/*path=*/2, /*hybrid_mode=*/1, /*rounds=*/1, /*cpu_dot_bps=*/1e15, /*hybrid_dot_bps=*/1e15,
         /*mapped_bpms=*/1e3, /*dma_bpms=*/20e6, /*use_routes=*/false, /*want_drop=*/false,
         "M5 unpopulated hybrid breakdown withholds credit and keeps drafter");
  // (r) Round-8 Medium 1: automatic-width CPU-drafted (>=4 rows) -> hybrid-plain (1 row) cold-path crossover.
  //     When dropping the drafter reclaims 2->3 of 4 experts (leaving cold experts on the plain reopen) and the
  //     1-row plain estimate resolves to hybrid (path 2) while the active drafted open runs CPU (path 3), core
  //     must withhold the CPU-path expert credit and keep the drafter. Positive controls:
  //     (r2) same-path CPU->CPU at 2->3 credits CPU route savings and drops the drafter;
  //     (r3) full residency 2->4 under the crossover config leaves no cold experts and drops the drafter.
  delegated->expert_cold_bytes = nullptr;
  auto run_crossover = [&](bool crossover_to_hybrid, uint64_t draft_bytes, uint64_t exp_budget_slots, bool want_drop,
                           int want_kept, const char* label) {
    reset_hooks();
    delegated->set_expert_residency = nullptr;
    s_path = plan::kCpuPath;
    s_hybrid_mode = 0;
    s_rounds = 1;
    s_cpu_dot_bps = 1e6;  // slow CPU cold dots -> strong CPU reclaim credit when not withheld
    s_hybrid_dot_bps = 0.0;
    s_use_routes = true;
    g_total_vram = 16ull << 30;
    g_expert_caps = true;
    g_mapped_experts = crossover_to_hybrid;
    g_est_row_crossover_cpu_hybrid = crossover_to_hybrid;
    g_model_experts = 4;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 128ull << 20;
    g_dflash_bytes = draft_bytes;
    g_dflash_savings = 0;
    g_session_bytes = 256ull << 20;
    g_ws_per_row = 128ull << 10;
    g_est_runtime = true;
    g_mapped_read_bytes_per_ms = 0.0;
    g_link_rate_bytes_per_ms = 20e6;
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes +
                  exp_budget_slots * g_expert_bytes + g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
    g_round_delay_us_fn = [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 20000 : 15000; };
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.kv_method = "exact";
    eo.kv_ram = int64_t(4ull << 30);
    eo.speculative = true;
    eo.width = -1;
    eo.lookup = false;
    eo.plan_switch = "off";
    Engine e;
    std::string err;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    const bool dropped = std::string_view(e.drafter()) == "none";
    check(loaded && dropped == want_drop && kept == want_kept && g_max_drafted_open_round_rows >= 4 &&
              (want_drop ? g_active_open_round_rows == 1 : g_active_open_round_rows >= 4) &&
              g_est_plain_reclaim_calls > 0 && g_est_plain_reclaim_round_rows == 1 &&
              g_est_plain_reclaim_drafters == 0 && g_est_plain_reclaim_all_match && tokens(e) == plain_ref,
          std::string("m1-crossover ") + label + " (drafter=" + std::string(e.drafter()) +
              ", kept=" + std::to_string(kept) + ", draft_rr=" + std::to_string(g_max_drafted_open_round_rows) +
              ", open_rr=" + std::to_string(g_active_open_round_rows) +
              ", plain_calls=" + std::to_string(g_est_plain_reclaim_calls) +
              ", plain_rr=" + std::to_string(g_est_plain_reclaim_round_rows) + "): " + err);
  };
  run_crossover(/*crossover_to_hybrid=*/true, /*draft_bytes=*/128ull << 20, /*exp_budget_slots=*/3,
                /*want_drop=*/false, /*want_kept=*/2,
                "CPU drafted -> hybrid plain with cold experts withholds credit and keeps drafter");
  run_crossover(/*crossover_to_hybrid=*/false, /*draft_bytes=*/128ull << 20, /*exp_budget_slots=*/3,
                /*want_drop=*/true, /*want_kept=*/3,
                "same-path CPU drafted -> CPU plain with cold experts credits CPU savings and drops drafter");
  run_crossover(/*crossover_to_hybrid=*/true, /*draft_bytes=*/256ull << 20, /*exp_budget_slots=*/4,
                /*want_drop=*/true, /*want_kept=*/4,
                "CPU drafted -> all-resident plain leaves no cold experts and drops drafter");
  // (s) Round-9 M1 + consistent cold_path==0 / unresolved cold_pad / per-cap negative sentinel checks:
  //     Automatic-width (width=-1) mapped open at 2/4 experts with expert_path=hybrid requested (ineligible BF16):
  //     active plan_facts reports mapped (1) and mapped cold curve drops 40000 -> 20000 -> 0 B across caps 2 -> 3 -> 4
  //     at slow 1e3 B/ms (20 ms saving at 2->3 > 5 ms drafter gain).
  static bool s_neg_cap3 = false;
  delegated->expert_cold_bytes = [](flyx_bmodel*, int32_t target_only, flyx_cold_bytes_point* out, int n) -> int {
    if (!out || n < 5) return 0;
    out[0] = {40000.0, 40000.0, 0.0, 0.0, 0.0};
    out[1] = {40000.0, 40000.0, 0.0, 0.0, 0.0};
    out[2] = {40000.0, 40000.0, 0.0, 0.0, 0.0};
    out[3] = (target_only != 0 && s_neg_cap3) ? flyx_cold_bytes_point{-1.0, -1.0, -1.0, -1.0, -1.0}
                                              : flyx_cold_bytes_point{20000.0, 20000.0, 0.0, 0.0, 0.0};
    out[4] = {0.0, 0.0, 0.0, 0.0, 0.0};
    return 5;
  };
  auto run_r9_path = [&](int active_pf_path, int plain_cold_override, bool plain_unresolved, bool all_unresolved,
                         bool neg_cap3, uint64_t draft_bytes, uint64_t exp_budget_slots, bool want_drop,
                         int want_kept, const char* label) {
    reset_hooks();
    delegated->set_expert_residency = nullptr;
    s_path = active_pf_path;
    s_hybrid_mode = 0;
    s_rounds = 1;
    s_cpu_dot_bps = 0.0;
    s_hybrid_dot_bps = 0.0;
    s_use_routes = false;
    s_neg_cap3 = neg_cap3;
    g_total_vram = 16ull << 30;
    g_expert_caps = true;
    g_mapped_experts = true;
    g_est_plain_cold_path_override = plain_cold_override;
    g_est_plain_cold_pad_unresolved = plain_unresolved;
    g_est_all_cold_pad_unresolved = all_unresolved;
    g_model_experts = 4;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 128ull << 20;
    g_dflash_bytes = draft_bytes;
    g_dflash_savings = 0;
    g_session_bytes = 256ull << 20;
    g_ws_per_row = 128ull << 10;
    g_est_runtime = true;
    g_mapped_read_bytes_per_ms = 1e3;
    g_link_rate_bytes_per_ms = 20e6;
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes +
                  exp_budget_slots * g_expert_bytes + g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
    g_round_delay_us_fn = [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 20000 : 15000; };
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.backend_options = "expert_path=hybrid";
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.kv_method = "exact";
    eo.kv_ram = int64_t(4ull << 30);
    eo.speculative = true;
    eo.width = -1;
    eo.lookup = false;
    eo.plan_switch = "off";
    Engine e;
    std::string err;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    const bool dropped = std::string_view(e.drafter()) == "none";
    check(loaded && dropped == want_drop && kept == want_kept && g_max_drafted_open_round_rows >= 4 &&
              (want_drop ? g_active_open_round_rows == 1 : g_active_open_round_rows >= 4) &&
              g_est_plain_reclaim_calls > 0 && g_est_plain_reclaim_round_rows == 1 &&
              g_est_plain_reclaim_drafters == 0 && g_est_plain_reclaim_all_match && tokens(e) == plain_ref,
          std::string("r9-path ") + label + " (drafter=" + std::string(e.drafter()) +
              ", kept=" + std::to_string(kept) + ", draft_rr=" + std::to_string(g_max_drafted_open_round_rows) +
              ", open_rr=" + std::to_string(g_active_open_round_rows) + "): " + err);
  };
  run_r9_path(/*active_pf_path=*/plan::kMapped, /*plain_cold_override=*/plan::kMapped, /*plain_unresolved=*/false,
              /*all_unresolved=*/false, /*neg_cap3=*/false, /*draft_bytes=*/128ull << 20, /*exp_budget_slots=*/3,
              /*want_drop=*/true, /*want_kept=*/3,
              "same-path mapped->mapped under expert_path=hybrid credits mapped savings and drops drafter");
  run_r9_path(/*active_pf_path=*/plan::kMapped, /*plain_cold_override=*/plan::kHybrid, /*plain_unresolved=*/false,
              /*all_unresolved=*/false, /*neg_cap3=*/false, /*draft_bytes=*/128ull << 20, /*exp_budget_slots=*/3,
              /*want_drop=*/false, /*want_kept=*/2,
              "mismatched mapped->hybrid candidate with cold experts withholds credit");
  run_r9_path(/*active_pf_path=*/plan::kMapped, /*plain_cold_override=*/0, /*plain_unresolved=*/false,
              /*all_unresolved=*/false, /*neg_cap3=*/false, /*draft_bytes=*/128ull << 20, /*exp_budget_slots=*/3,
              /*want_drop=*/false, /*want_kept=*/2,
              "unknown candidate cold_path==0 with cold experts withholds credit");
  run_r9_path(/*active_pf_path=*/plan::kMapped, /*plain_cold_override=*/plan::kMapped, /*plain_unresolved=*/true,
              /*all_unresolved=*/false, /*neg_cap3=*/false, /*draft_bytes=*/128ull << 20, /*exp_budget_slots=*/3,
              /*want_drop=*/false, /*want_kept=*/2,
              "unresolved candidate cold_pad==0 with cold experts withholds credit");
  run_r9_path(/*active_pf_path=*/0, /*plain_cold_override=*/plan::kMapped, /*plain_unresolved=*/false,
              /*all_unresolved=*/true, /*neg_cap3=*/false, /*draft_bytes=*/128ull << 20, /*exp_budget_slots=*/3,
              /*want_drop=*/false, /*want_kept=*/2,
              "unknown active cold_path==0 withholds credit instead of pricing as mapped");
  run_r9_path(/*active_pf_path=*/plan::kMapped, /*plain_cold_override=*/plan::kMapped, /*plain_unresolved=*/false,
              /*all_unresolved=*/false, /*neg_cap3=*/true, /*draft_bytes=*/128ull << 20, /*exp_budget_slots=*/3,
              /*want_drop=*/false, /*want_kept=*/2,
              "per-cap negative sentinel at cap=3 withholds mapped credit and keeps drafter");
  run_r9_path(/*active_pf_path=*/plan::kMapped, /*plain_cold_override=*/plan::kMapped, /*plain_unresolved=*/false,
              /*all_unresolved=*/false, /*neg_cap3=*/true, /*draft_bytes=*/256ull << 20, /*exp_budget_slots=*/4,
              /*want_drop=*/true, /*want_kept=*/4,
              "all-resident cap=4 (0.0) still drops drafter when partial cap=3 carries negative sentinel");

  // (t) Round-10 M4: lookup refits that reclaim VRAM call tear_down() + restart_fit() and must price by the planned
  //     operation rather than using the in-place curve (mode 0):
  //     (i) Drafter-free lookup reopen uses FLYX_COLD_BYTES_FRESH_TARGET (1): when mode 0 and mode 2 cap=3 are 0.0
  //         but mode 1 cap=3 is -1.0, credit is withheld and lookup stays enabled at 2 experts.
  //     (ii) Drafter-free lookup reopen positive control: when mode 1 cap=3 is 0.0, lookup is disabled and reopen
  //          reclaims to 3 experts.
  //     (iii) Drafter-retaining lookup reopen (fast dflash2 kept) uses FLYX_COLD_BYTES_FRESH_FULL (2): when mode 0 and
  //           mode 1 cap=3 are 0.0 but mode 2 cap=3 is -1.0, credit is withheld and lookup stays enabled at 2 experts.
  //     (iv) Drafter-retaining lookup reopen positive control: when mode 2 cap=3 is 0.0, lookup is disabled, dflash2
  //          stays enabled, and reopen reclaims to 3 experts.
  static int s_lk_neg_mode = -1;
  static int s_lk_mode_calls[3] = {0, 0, 0};
  delegated->expert_cold_bytes = [](flyx_bmodel*, int32_t mode, flyx_cold_bytes_point* out, int n) -> int {
    if (!out || n < 5) return 0;
    if (mode >= 0 && mode <= 2) ++s_lk_mode_calls[mode];
    out[0] = {40000.0, 40000.0, 0.0, 0.0, 0.0};
    out[1] = {40000.0, 40000.0, 0.0, 0.0, 0.0};
    out[2] = {40000.0, 40000.0, 0.0, 0.0, 0.0};
    out[3] = (mode == s_lk_neg_mode) ? flyx_cold_bytes_point{-1.0, -1.0, -1.0, -1.0, -1.0}
                                     : flyx_cold_bytes_point{0.0, 0.0, 0.0, 0.0, 0.0};
    out[4] = {0.0, 0.0, 0.0, 0.0, 0.0};
    return 5;
  };
  auto run_r10_lookup = [&](const std::string& fixture, const char* drafter_opt, int neg_mode, bool want_lookup,
                            int want_kept, const char* want_drafter, int want_mode, const char* label) {
    reset_hooks();
    delegated->set_expert_residency = nullptr;
    s_path = plan::kMapped;
    s_hybrid_mode = 0;
    s_rounds = 1;
    s_cpu_dot_bps = 0.0;
    s_hybrid_dot_bps = 0.0;
    s_use_routes = false;
    s_lk_neg_mode = neg_mode;
    s_lk_mode_calls[0] = s_lk_mode_calls[1] = s_lk_mode_calls[2] = 0;
    g_total_vram = 16ull << 30;
    g_expert_caps = true;
    g_mapped_experts = true;
    g_model_experts = 4;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 128ull << 20;
    g_dflash_bytes = 0;
    g_dspark_bytes = 0;
    g_dflash_savings = 0;
    g_session_bytes = 128ull << 20;
    g_est_session = 128ull << 20;
    // 16 lookup rows; disabling lookup frees 15 rows (none: 180 MiB) or 8 rows (dspark: 136 MiB),
    // which fits +1 expert (128 MiB) in both target_fp and the actual reopen (+32 MiB slack < 256 MiB).
    g_est_gather_row = (std::string_view(drafter_opt) == "none") ? (12ull << 20) : (17ull << 20);
    g_size_add_gather = true;
    g_ws_per_row = 128ull << 10;
    g_est_runtime = true;
    g_mapped_read_bytes_per_ms = 1e3;  // slow cold reads: 40000 B -> 0 B would save > 15 ms if credited
    g_link_rate_bytes_per_ms = 20e6;
    // Fits 2 experts + 16 gather rows (+32 MiB slack), cannot fit 3 experts + 16 rows (+128 > 32),
    // CAN fit 3 experts without lookup, cannot fit 4 experts even with the +32 MiB slack.
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 2 * g_expert_bytes +
                  g_session_bytes + 16 * g_est_gather_row + 256 * g_ws_per_row + (32ull << 20);
    // Plain = 20 ms; lookup w=15 blended ~19.5 ms/tok (beats 20 ms without reclaim, loses if +1 expert is credited),
    // while lookup w<15 is slow so capping is never chosen; neural drafter (dk > 0) = 2 ms so dspark stays enabled.
    g_round_delay_us_fn = [](int dk, int w, bool) {
      if (dk > 0) return 2000;
      if (w == 0) return 20000;
      if (w < 15) return 50000 * (w + 1);
      return 10000 + (w + 1) * 14375;
    };
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.kv_method = "exact";
    eo.kv_ram = int64_t(4ull << 30);
    eo.speculative = true;
    eo.drafter = drafter_opt;
    eo.lookup = true;
    eo.lookup_given = false;
    eo.plan_switch = "off";
    eo.backend_options = "cost_fit=off";
    Engine e;
    std::string err;
    const bool loaded = e.load(fixture, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    const bool has_lookup = !e.lookup_widths().empty();
    const bool mode_ok = s_lk_mode_calls[want_mode] > 0;
    check(loaded && has_lookup == want_lookup && kept == want_kept && std::string_view(e.drafter()) == want_drafter &&
              mode_ok && tokens(e) == plain_ref,
          std::string("r10-m4 ") + label + " (drafter=" + std::string(e.drafter()) +
              ", has_lookup=" + std::to_string(has_lookup) + ", kept=" + std::to_string(kept) +
              ", calls=[" + std::to_string(s_lk_mode_calls[0]) + "," + std::to_string(s_lk_mode_calls[1]) + "," +
              std::to_string(s_lk_mode_calls[2]) + "]): " + err);
  };
  run_r10_lookup(packed_moe_df, "none", /*neg_mode=*/FLYX_COLD_BYTES_FRESH_TARGET, /*want_lookup=*/true,
                 /*want_kept=*/2, "none", FLYX_COLD_BYTES_FRESH_TARGET,
                 "drafter-free lookup reopen withholds when mode 1 is -1 despite mode 0/2 = 0");
  run_r10_lookup(packed_moe_df, "none", /*neg_mode=*/-1, /*want_lookup=*/false, /*want_kept=*/3, "none",
                 FLYX_COLD_BYTES_FRESH_TARGET,
                 "drafter-free lookup reopen credits valid mode 1 = 0 and reclaims to 3 experts");
  if (!packed_moe_ds.empty()) {
    run_r10_lookup(packed_moe_ds, "dspark", /*neg_mode=*/FLYX_COLD_BYTES_FRESH_FULL, /*want_lookup=*/true,
                   /*want_kept=*/2, "dspark", FLYX_COLD_BYTES_FRESH_FULL,
                   "drafter-retaining lookup reopen withholds when mode 2 is -1 despite mode 0/1 = 0");
    run_r10_lookup(packed_moe_ds, "dspark", /*neg_mode=*/-1, /*want_lookup=*/false, /*want_kept=*/3, "dspark",
                   FLYX_COLD_BYTES_FRESH_FULL,
                   "drafter-retaining lookup reopen credits valid mode 2 = 0, keeps dspark, and reclaims to 3 experts");
  }

  delegated->expert_cold_bytes = orig_bytes;
  delegated->plan_facts = orig_pf;
  delegated->expert_cold_routes = orig_routes;
  delegated->link_rate = orig_link;
}

// Real MoE block (shape.moe_visits > 0) expert reclamation pricing & plain_ms_est non-zero floor check:
// exercises estimate_reclaimed_plain()'s MoE path on tiny_inkling2_bf16.gguf beside companion dflash2-tiny-q8.gguf.
void moe_offload_reclamation(const std::string& model, flyx_backend_api* delegated) {
  const std::filesystem::path draft_path = std::filesystem::path(model).parent_path() / "dflash2-tiny-q8.gguf";
  if (!std::filesystem::exists(draft_path)) {
    check(false, "moe_offload_reclamation: missing sibling drafter " + draft_path.string());
    return;
  }
  auto base_opts = [] {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.kv_method = "exact";
    eo.kv_ram = int64_t(4ull << 30);
    eo.speculative = true;
    eo.lookup = false;
    eo.plan_switch = "off";
    return eo;
  };
  ScopedFakeClock fake_clock;
  int moe_visits = 0;
  std::vector<int32_t> plain_ref;
  {
    reset_hooks();
    delegated->set_expert_residency = nullptr;
    g_total_vram = 16ull << 30;
    g_free_vram = 15ull << 30;
    EngineOptions eo = base_opts();
    eo.speculative = false;
    eo.drafter = "none";
    Engine e;
    std::string err;
    if (!e.load(model, eo, &err)) return check(false, "moe_offload_reclamation: plain load: " + err);
    for (int i = 0; i < e.model().desc().n_blocks; ++i)
      if (e.model().desc().blocks[i].kind == FLYX_BLOCK_MOE) ++moe_visits;
    check(moe_visits > 0, "moe_offload_reclamation: fixture has real FLYX_BLOCK_MOE (shape.moe_visits > 0)");
    plain_ref = tokens(e);
    check(!plain_ref.empty(), "moe_offload_reclamation: plain reference produces tokens");
  }
  auto setup_moe = [&](double mapped_rate, int plain_us, int draft_us) {
    reset_hooks();
    delegated->set_expert_residency = nullptr;
    g_total_vram = 16ull << 30;
    g_expert_caps = true;
    g_mapped_experts = true;
    g_model_experts = 4;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 128ull << 20;
    g_dflash_bytes = 256ull << 20;  // reclaiming DFlash2 recovers 2 experts -> all 4 experts resident (exp_cold_frac=1)
    g_dflash_savings = 0;
    g_session_bytes = 256ull << 20;
    g_ws_per_row = 128ull << 10;
    g_est_runtime = true;
    g_mapped_read_bytes_per_ms = mapped_rate;
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 4 * g_expert_bytes +
                  g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
    g_round_delay_us_fn = [plain_us, draft_us](int dk, int w, bool) {
      return (dk == 0 && w == 0) ? plain_us : draft_us;
    };
  };
  const std::string packed_moe_df =
      (std::filesystem::temp_directory_path() /
       ("elastic_load_moe_df-" + std::to_string(os::process_id()) + ".flyx"))
          .string();
  {
    ModelFile two;
    std::string werr;
    if (!(two.open(model, &werr) && two.add(draft_path.string(), &werr, {}, ModelFile::CompanionRole::Drafter) &&
          modelfile::write_packed(two, {{"recommended", {{"drafter", {"dflash2"}}}}}, packed_moe_df, &werr))) {
      check(false, "moe_offload_reclamation: write packed fixture: " + werr);
      return;
    }
  }
  auto* orig_moe_cold_bytes = delegated->expert_cold_bytes;
  delegated->expert_cold_bytes = [](flyx_bmodel*, int32_t /*target_only*/, flyx_cold_bytes_point* out, int n) -> int {
    if (!out || n < 5) return 0;
    const double base_cur = g_mapped_cold_bytes_per_token >= 0.0
                                ? g_mapped_cold_bytes_per_token
                                : (g_mapped_cold_host_share >= 0.0 ? g_mapped_cold_host_share * 40000.0 : 40000.0);
    for (int i = 0; i < 5; ++i) {
      const double b = i >= 4 ? 0.0 : (i <= 2 ? base_cur : base_cur * 0.5);
      out[i] = {b, b, 0.0, 0.0, 0.0};
    }
    return 5;
  };
  std::string err;
  {  // Finite mapped_rate on real MoE -> saved_ms lowers plain_ms_est below 15 ms drafter -> disables & reclaims 4 exp.
    setup_moe(1e3, 20000, 15000);
    EngineOptions eo = base_opts();
    Engine e;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    check(loaded && std::string_view(e.drafter()) == "none" && kept == 4 && tokens(e) == plain_ref,
          "real MoE offload reclamation disables slower drafter and reclaims all 4 experts (drafter=" +
              std::string(e.drafter()) + ", kept=" + std::to_string(kept) + "): " + err);
  }
  {  // Negligible saved_ms (1e12 B/ms) on same 15 ms drafter -> stays enabled at 2 resident experts.
    setup_moe(1e12, 20000, 15000);
    EngineOptions eo = base_opts();
    Engine e;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    check(loaded && std::string_view(e.drafter()) != "none" && kept == 2 && tokens(e) == plain_ref,
          "real MoE offload keeps drafter when saved_ms ~ 0 (drafter=" + std::string(e.drafter()) +
              ", kept=" + std::to_string(kept) + "): " + err);
  }
  {  // Warm-placed cold_host_share (ABI 86): same slow mapped_rate (1e3 B/ms) where uniform routing disabled the 15 ms
     // drafter, but warm placement leaves only 0.1% cold traffic -> small saved_ms -> drafter stays enabled!
    setup_moe(1e3, 20000, 15000);
    g_mapped_cold_host_share = 0.001;
    EngineOptions eo = base_opts();
    Engine e;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    check(loaded && std::string_view(e.drafter()) != "none" && kept == 2 && tokens(e) == plain_ref,
          "real MoE offload prices warm-placed cold_host_share instead of uniform routing (drafter=" +
              std::string(e.drafter()) + ", kept=" + std::to_string(kept) + "): " + err);
  }
  {  // Measured cold_host_share == 0.0 (all routed experts resident): MUST NOT fall back to uniform routing (only
     // negative values mean unmeasured), so reclaimed cold traffic is 0 ms and the drafter stays enabled in 1 open.
    setup_moe(1e3, 20000, 15000);
    g_mapped_cold_host_share = 0.0;
    EngineOptions eo = base_opts();
    Engine e;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    check(loaded && std::string_view(e.drafter()) != "none" && kept == 2 && g_open_calls == 1 &&
              tokens(e) == plain_ref,
          "real MoE offload treats measured cold_host_share=0.0 as zero cold traffic, not unmeasured (drafter=" +
              std::string(e.drafter()) + ", kept=" + std::to_string(kept) + ", opens=" + std::to_string(g_open_calls) +
              "): " + err);
  }
  {  // Fallback 90% floor when resident_visit_ms == 0: even with cand_exp == shape.experts (exp_cold_frac == 1.0) and
     // tiny mapped_rate (1.0 B/ms, raw exp_saved_ms >> plain_ms), 90% fallback keeps plain_ms_est >= 0.1 * plain_ms
     // (~4.0 ms/tok) so a fast drafter (< 2.5 ms/tok) stays enabled instead of losing to a bogus 0.0 ms/tok floor.
    setup_moe(1.0, 40000, 100);
    EngineOptions eo = base_opts();
    Engine e;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    check(loaded && std::string_view(e.drafter()) != "none" && tokens(e) == plain_ref,
          "real MoE offload fallback 90% floor keeps fast drafter when resident_visit_ms == 0 (drafter=" +
              std::string(e.drafter()) + "): " + err);
  }
  {  // Hardware-derived resident_visit_ms floor (ABI 86):
     // (a) High resident floor (moe_visits * resident_visit_ms = 18 ms on 20 ms plain) bounds max_reclaim_ms <= 2 ms,
     //     so the 8 ms drafter stays enabled even with tiny mapped_rate = 1.0 B/ms (where 90% fallback dropped to 2 ms).
    setup_moe(1.0, 20000, 8000);
    g_mapped_resident_visit_ms = 18.0 / double(moe_visits);
    EngineOptions eo = base_opts();
    Engine e;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    check(loaded && std::string_view(e.drafter()) != "none" && kept == 2 && tokens(e) == plain_ref,
          "real MoE offload uses resident_visit_ms as high non-offload floor (drafter=" + std::string(e.drafter()) +
              ", kept=" + std::to_string(kept) + "): " + err);
  }
  {  // (b) Low resident floor (moe_visits * resident_visit_ms = 0.01 ms on 40 ms plain) allows reclaiming past the 90%
     //     fallback cap (plain_ms_est drops to 0.01 ms), disabling the drafter where fallback 90% (4.0 ms) kept it!
    setup_moe(1.0, 40000, 100);
    g_mapped_resident_visit_ms = 0.01 / double(moe_visits);
    EngineOptions eo = base_opts();
    Engine e;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    check(loaded && std::string_view(e.drafter()) == "none" && kept == 4 && tokens(e) == plain_ref,
          "real MoE offload uses resident_visit_ms instead of hardcoded 90% floor (drafter=" +
              std::string(e.drafter()) + ", kept=" + std::to_string(kept) + "): " + err);
  }
  {  // M2: mapped_cold_bytes_per_token overrides conditional cold_host_share (e.g., concentrated split where most
     // banks are fully resident) so tiny true cold bytes keep a beneficial drafter even when cold_host_share is high.
    setup_moe(1e3, 20000, 15000);
    g_mapped_cold_host_share = 0.5;
    g_mapped_cold_bytes_per_token = 100.0;  // 0.1 ms at 1e3 B/ms -> negligible reclaim -> drafter kept
    EngineOptions eo = base_opts();
    Engine e;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    check(loaded && std::string_view(e.drafter()) != "none" && kept == 2 && tokens(e) == plain_ref,
          "m2 mapped_cold_bytes_per_token overrides inflated cold_host_share (drafter=" + std::string(e.drafter()) +
              ", kept=" + std::to_string(kept) + "): " + err);
  }
  {  // M2: mapped_resident_ms_per_token bounds non-offload floor directly (shape-matched lower bound) instead of
     // multiplying mapped_resident_visit_ms across all MoE visits.
    setup_moe(1.0, 20000, 8000);
    g_mapped_resident_visit_ms = 0.01 / double(moe_visits);
    g_mapped_resident_ms_per_token = 18.0;  // bounds max_reclaim_ms <= 2 ms -> keeps 8 ms drafter
    EngineOptions eo = base_opts();
    Engine e;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    check(loaded && std::string_view(e.drafter()) != "none" && kept == 2 && tokens(e) == plain_ref,
          "m2 mapped_resident_ms_per_token overrides single-layer resident_visit_ms extrapolation (drafter=" +
              std::string(e.drafter()) + ", kept=" + std::to_string(kept) + "): " + err);
  }
  {  // M3: mapped_resident_ms_valid=1 with mapped_resident_ms_per_token=0.0 (e.g., measure_reads timed a differently
     // shaped bank matching zero target visits) must NOT extrapolate mapped_resident_visit_ms across all target visits.
    setup_moe(1.0, 20000, 8000);
    g_mapped_resident_visit_ms = 18.0 / double(moe_visits);  // would cap reclaim <= 2 ms if extrapolated
    g_mapped_resident_ms_per_token = 0.0;
    g_mapped_resident_ms_valid = 1;
    EngineOptions eo = base_opts();
    Engine e;
    const bool loaded = e.load(packed_moe_df, eo, &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    check(loaded && std::string_view(e.drafter()) == "none" && kept == 4 && tokens(e) == plain_ref,
          "m3 mapped_resident_ms_valid=1 with 0 per-token floor suppresses resident_visit_ms extrapolation (drafter=" +
              std::string(e.drafter()) + ", kept=" + std::to_string(kept) + "): " + err);
  }
  delegated->expert_cold_bytes = orig_moe_cold_bytes;
  const std::filesystem::path dspark_path = std::filesystem::path(model).parent_path() / "dspark-tiny-q8.gguf";
  std::string packed_moe_ds;
  if (std::filesystem::exists(dspark_path)) {
    packed_moe_ds =
        (std::filesystem::temp_directory_path() /
         ("elastic_load_moe_ds-" + std::to_string(os::process_id()) + ".flyx"))
            .string();
    ModelFile two;
    std::string werr;
    check(two.open(model, &werr) && two.add(dspark_path.string(), &werr, {}, ModelFile::CompanionRole::Drafter) &&
              modelfile::write_packed(two, {{"recommended", {{"drafter", {"dspark"}}}}}, packed_moe_ds, &werr),
          "moe_offload_reclamation: write packed dspark fixture: " + werr);
  }
  test_moe_offload_reclaim_m3(packed_moe_df, packed_moe_ds, plain_ref, delegated);
  if (!packed_moe_ds.empty()) {
    // Issue #1 regression: DSpark (block=8 -> max_drafts=7 -> 8 gather rows) vs uncapped lookup (16 gather rows).
    // Pass 1 prunes slow DSpark widths (w > 1) and frees its adaptive plan; then check_lookup disables (or caps)
    // lookup and reopens to reclaim 8 gather rows (kept: 4 -> 6 of 8, still offloaded). Pass 2 must re-run
    // check_drafter at the new residency so slow DSpark widths and its adaptive plan are NOT resurrected.
    auto run_dspark_reopen = [&](bool cap_lookup, const std::string& label) {
      reset_hooks();
      delegated->set_expert_residency = nullptr;
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_dflash_bytes = 256ull << 20;
      g_dspark_bytes = 0;
      g_dflash_savings = 0;
      g_session_bytes = 256ull << 20;
      g_est_gather_row = 32ull << 20;  // 16 rows = 512 MiB (4 exp), 8 rows = 256 MiB (2 exp)
      g_size_add_gather = true;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = 1e12;
      g_allow_adaptive_mock = true;
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                    g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
      g_round_delay_us_fn = [cap_lookup](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 2000;
        if (dk == 0) return (cap_lookup && w <= 3) ? 100 : 50000;
        return w <= 1 ? 100 : 25000;
      };
      EngineOptions eo = base_opts();
      eo.lookup = true;
      eo.lookup_given = false;
      Engine e;
      const bool loaded = e.load(packed_moe_ds, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      int max_kept_w = 0;
      for (int w : e.widths()) max_kept_w = std::max(max_kept_w, w);
      const bool lw_ok = cap_lookup ? (e.lookup_widths() == std::vector<int>{3}) : e.lookup_widths().empty();
      check(loaded && std::string_view(e.drafter()) == "dspark" && kept == 6 && max_kept_w == 1 &&
                g_adaptive_freed == 2 && lw_ok && tokens(e) == plain_ref,
            label + " (drafter=" + std::string(e.drafter()) + ", kept=" + std::to_string(kept) +
                ", max_w=" + std::to_string(max_kept_w) + ", adaptive_freed=" + std::to_string(g_adaptive_freed) +
                ", n_lw=" + std::to_string(e.lookup_widths().size()) + "): " + err);
    };
    run_dspark_reopen(false, "DSpark + lookup disable reopen re-prunes slow widths and frees adaptive plan");
    run_dspark_reopen(true, "DSpark + lookup cap-to-3 reopen re-prunes slow widths and frees adaptive plan");
    {  // (3) Widths > 1 slow at 4/8 experts become fast at 6/8 experts after lookup disable reclaims gather buffers ->
       //     Pass 2 re-evaluates check_drafter at kept=6 and restores full width w=7!
      reset_hooks();
      delegated->set_expert_residency = nullptr;
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_dflash_bytes = 256ull << 20;
      g_dspark_bytes = 0;
      g_dflash_savings = 0;
      g_session_bytes = 256ull << 20;
      g_est_gather_row = 32ull << 20;
      g_size_add_gather = true;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = 1e12;
      g_allow_adaptive_mock = true;
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                    g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
      g_round_delay_us_fn = [](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 5000;
        if (dk == 0) return 100000;
        const int cur_exp = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
        if (w > 1) return cur_exp < 6 ? 25000 : 0;
        return 0;
      };
      EngineOptions eo = base_opts();
      eo.lookup = true;
      eo.lookup_given = false;
      Engine e;
      const bool loaded = e.load(packed_moe_ds, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      int max_kept_w = 0;
      for (int w : e.widths()) max_kept_w = std::max(max_kept_w, w);
      check(loaded && std::string_view(e.drafter()) == "dspark" && kept == 6 && max_kept_w == 7 &&
                g_adaptive_freed == 1 && e.lookup_widths().empty() && tokens(e) == plain_ref,
            "DSpark + lookup disable reopen restores w=7 when fast at higher residency (drafter=" +
                std::string(e.drafter()) + ", kept=" + std::to_string(kept) +
                ", max_w=" + std::to_string(max_kept_w) + ", adaptive_freed=" + std::to_string(g_adaptive_freed) +
                "): " + err);
    }
    {  // (4) At 4/8 experts w=1 passes (pruned to <=1), then lookup disable reopens at 6/8 where all DSpark widths are
       //     slower than plain -> Pass 2 re-evaluates check_drafter and disables DSpark completely (reclaiming all 8).
      reset_hooks();
      delegated->set_expert_residency = nullptr;
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_dflash_bytes = 256ull << 20;
      g_dspark_bytes = 0;
      g_dflash_savings = 0;
      g_session_bytes = 256ull << 20;
      g_est_gather_row = 32ull << 20;
      g_size_add_gather = true;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = 1e12;
      g_allow_adaptive_mock = true;
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                    g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
      g_round_delay_us_fn = [](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 2000;
        if (dk == 0) return 50000;
        const int cur_exp = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
        if (cur_exp < 6) return w <= 1 ? 100 : 25000;
        return 25000;  // all DSpark widths slower than plain at 6/8
      };
      EngineOptions eo = base_opts();
      eo.lookup = true;
      eo.lookup_given = false;
      Engine e;
      const bool loaded = e.load(packed_moe_ds, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      check(loaded && std::string_view(e.drafter()) == "none" && kept == 8 && e.lookup_widths().empty() &&
                tokens(e) == plain_ref,
            "DSpark + lookup disable reopen disables drafter when all widths slow at new residency (drafter=" +
                std::string(e.drafter()) + ", kept=" + std::to_string(kept) + "): " + err);
    }
    std::error_code ec;
    std::filesystem::remove(packed_moe_ds, ec);
  }
  {
    std::error_code ec;
    std::filesystem::remove(packed_moe_df, ec);
  }
}

int run_process(const std::string& exe, const std::vector<std::string>& args) {
  std::fflush(stdout);
#if defined(_WIN32)
  auto quote = [](const std::wstring& a) {
    std::wstring q = L"\"";
    size_t slashes = 0;
    for (wchar_t c : a) {
      if (c == L'\\') {
        ++slashes;
        continue;
      }
      q.append(c == L'"' ? slashes * 2 + 1 : slashes, L'\\');
      slashes = 0;
      q += c;
    }
    q.append(slashes * 2, L'\\');
    return q + L"\"";
  };
  const std::wstring program = os::to_path(exe).wstring();
  std::wstring line = quote(program);
  for (const std::string& a : args) line += L" " + quote(os::to_path(a).wstring());
  STARTUPINFOW si{};
  si.cb = sizeof si;
  PROCESS_INFORMATION pi{};
  if (!CreateProcessW(program.c_str(), line.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) return -1;
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  return int(code);
#else
  std::vector<std::string> all = {exe};
  all.insert(all.end(), args.begin(), args.end());
  std::vector<char*> argv;
  for (std::string& a : all) argv.push_back(a.data());
  argv.push_back(nullptr);
  pid_t pid = 0;
  if (posix_spawn(&pid, exe.c_str(), nullptr, nullptr, argv.data(), environ) != 0) return -1;
  int status = 0;
  while (waitpid(pid, &status, 0) < 0)
    if (errno != EINTR) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

void set_profile_dir(const std::string& dir) {
#if defined(_WIN32)
  _putenv_s(env::kStrataProfileDir, dir.c_str());
#else
  if (dir.empty()) unsetenv(env::kStrataProfileDir);
  else setenv(env::kStrataProfileDir, dir.c_str(), 1);
#endif
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void test_qsa_fit(const std::string& model, flyx_backend_api& delegated) {
  const auto device = [](uint64_t per_row, uint64_t session, uint64_t over) {
    reset_hooks();
    g_expert_caps = g_mapped_experts = true;
    g_target_bytes = 4ull << 30;
    g_expert_bytes = 256ull << 20;
    g_ws_per_row = per_row;
    g_session_bytes = session;
    g_total_vram = 16ull << 30;
    g_free_vram =
        g_target_bytes + 8 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + over;
  };
  const auto options = [] {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.ctx_given = true;
    eo.kv_ram = 0;
    eo.speculative = false;
    eo.drafter = "none";
    return eo;
  };
  std::string err;

  // QSA-style GPU-only K/V (MoE weights exceed VRAM, e.g., Flash-Next 1M on 32 GB): an explicit --ctx that does not
  // fit even at 0 resident experts fails fast with 0 opens and names the exact 1024-aligned max supported context;
  // requesting that max loads in 1 open with expert offloading.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    auto setup_qsa_moe = [&] {
      device(16ull << 10, 0, 0);
      g_expert_caps = g_mapped_experts = g_est_runtime = g_gpu_only_kv = true;
      g_target_bytes = 256ull << 20;
      g_expert_bytes = 16ull << 20;  // 8 experts = 128 MiB (+ 128 MiB pinned), whole = 384 MiB > 352 MiB room
      g_seq_fixed_bytes = 8ull << 20;
      g_seq_per_ctx_bytes = 8ull << 10;  // 16384 tokens = 128 MiB + 8 MiB
      g_free_vram = (352ull << 20) + reserve;
    };
    setup_qsa_moe();
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = false;
    eo.max_ctx = 16384;
    eo.kv_ram = int64_t(1ull << 30);
    Engine e1;
    err.clear();
    const bool loaded1 = e1.load(model, eo, &err);
    const size_t at = err.find("Max supported context: ");
    const int max_named = at == std::string::npos ? 0 : std::atoi(err.c_str() + at + 23);
    check(!loaded1 && g_open_calls == 0 && max_named == 10240 &&
              err.find("with weight offloading") != std::string::npos &&
              err.find("AUTO attention switch") == std::string::npos,
          "QSA MoE explicit --ctx exceeding VRAM fails fast with 0 opens naming max context (opens " +
              std::to_string(g_open_calls) + ", max " + std::to_string(max_named) + "): " + err);
    setup_qsa_moe();
    eo.max_ctx = max_named > 0 ? max_named : 10240;
    Engine e2;
    err.clear();
    const bool loaded2 = e2.load(model, eo, &err);
    check(loaded2 && g_open_calls == 1 && e2.options().max_ctx == 10240 && g_used_experts == 1,
          "QSA MoE at reported max context loads in 1 open with expert offloading (opens " +
              std::to_string(g_open_calls) + ", ctx " + std::to_string(e2.options().max_ctx) + ", cap " +
              std::to_string(g_used_experts) + "): " + err);
  }
  // QSA-style dense model whose whole weights fit on GPU (e.g., Qwen4 4B on 12 GB, Qwen4 27B on 24/32 GB): explicit
  // --ctx past what 0 resident layers hold fails fast with 0 opens; --ctx max offloads layers to reach the longest
  // fitting context in 1 open (never shorter than an explicit --ctx N); default context keeps all layers on GPU.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    auto setup_qsa_dense_fits = [&] {
      device(16ull << 10, 0, 0);
      g_expert_caps = g_mapped_experts = false;
      g_layer_caps = g_est_runtime = g_gpu_only_kv = true;
      g_target_bytes = 192ull << 20;
      g_expert_bytes = 8ull << 20;  // 8 layers = 64 MiB, whole weights = 256 MiB <= 416 MiB room
      g_seq_fixed_bytes = 4ull << 20;
      g_seq_per_ctx_bytes = 64ull << 10;  // 2048 fits all-GPU; 3072 fits with layer offload; 4096 exceeds VRAM
      g_free_vram = (416ull << 20) + reserve;
    };
    setup_qsa_dense_fits();
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = false;
    eo.max_ctx = 4096;
    eo.kv_ram = int64_t(1ull << 30);
    Engine e1;
    err.clear();
    const bool loaded1 = e1.load(model, eo, &err);
    check(!loaded1 && g_open_calls == 0 && err.find("Max supported context: 3072 tokens") != std::string::npos &&
              err.find("AUTO attention switch") == std::string::npos,
          "QSA dense explicit --ctx past VRAM fails fast with 0 opens (opens " + std::to_string(g_open_calls) +
              "): " + err);
    setup_qsa_dense_fits();
    eo.ctx_max = true;
    Engine e2;
    err.clear();
    const bool loaded2 = e2.load(model, eo, &err);
    check(loaded2 && g_open_calls == 1 && g_used_layers > 0 && e2.options().max_ctx == 3072,
          "QSA dense --ctx max with fitting weights offloads layers for longest context in 1 open (opens " +
              std::to_string(g_open_calls) + ", cap " + std::to_string(g_used_layers) + ", ctx " +
              std::to_string(e2.options().max_ctx) + "): " + err);
    setup_qsa_dense_fits();
    g_seq_per_ctx_bytes = 32ull << 10;  // 4096 (kMinFittedCtx) fits all-GPU; 8192 exceeds VRAM even at 0 layers
    eo.ctx_given = false;
    eo.ctx_max = false;
    eo.max_ctx = 8192;
    Engine e3;
    err.clear();
    const bool loaded3 = e3.load(model, eo, &err);
    check(loaded3 && g_open_calls == 1 && g_used_layers == 0 && e3.options().max_ctx == 4096,
          "QSA dense default context with fitting weights keeps all layers on GPU in 1 open (opens " +
              std::to_string(g_open_calls) + ", cap " + std::to_string(g_used_layers) + ", ctx " +
              std::to_string(e3.options().max_ctx) + "): " + err);
  }
  // Every position on the GPU, yet a session keeps 128 KiB of host memory a position (a hosted store; bug hunt A, 5):
  // 16,384 tokens, the default asked, take 2 GiB there, the machine leaves 1 GiB.  The default context is the longest
  // whose GPU and host bills both hold, 8,192, with --kv-ram auto and 0 alike; before, the device bill alone chose
  // 16,384 and the load's final bill failed the whole load.
  for (const int64_t kv_ram : {int64_t(-1), int64_t(0)}) {
    const uint64_t available = 16ull << 30;
    const os::ScopedHostMemoryForTest host([available] {
      os::HostMemory m;
      m.total = m.host_total = 64ull << 30;
      m.available = m.host_available = available;
      m.min_free = 64ull << 20;
      m.watermark_headroom = 16ull << 20;
      return m;
    });
    device(16ull << 10, 0, 64ull << 20);
    g_est_runtime = g_gpu_only_kv = true;
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 1ull << 10;
    g_session_host_per_ctx = 128ull << 10;
    EngineOptions eo = options();
    eo.ctx_given = false;
    eo.ctx_max = false;
    eo.max_ctx = 16384;
    eo.kv_ram = kv_ram;
    eo.kv_method = "exact";
    eo.ram_reserve = int64_t(available - ((1ull << 30) + (4ull << 20)));
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    check(loaded && e.options().max_ctx == 8192,
          "a GPU-only session's host bytes bound the default context (--kv-ram " + std::to_string(kv_ram) + ", ctx " +
              std::to_string(loaded ? e.options().max_ctx : 0) + "): " + err);
  }
  // QSA-style MoE whose whole weights fit on GPU (e.g., Qwen4 35B-A3B on 24 GB): --ctx max offloads mapped experts
  // in 1 open to reach the longest fitting context (at least as long as explicit --ctx N), not all-GPU short ctx.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    auto setup_qsa_moe_fits = [&] {
      device(16ull << 10, 0, 0);
      g_expert_caps = g_mapped_experts = g_est_runtime = g_gpu_only_kv = true;
      g_layer_caps = false;
      g_target_bytes = 128ull << 20;
      g_expert_bytes = 16ull << 20;  // 8 experts = 128 MiB (+ 128 MiB pinned), whole = 256 MiB <= 352 MiB room
      g_seq_fixed_bytes = 4ull << 20;
      g_seq_per_ctx_bytes = 64ull << 10;  // 4096 trained_ctx = 256 MiB; max_fit_ctx at 0 experts = 3072
      g_free_vram = (352ull << 20) + reserve;
    };
    setup_qsa_moe_fits();
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = false;
    eo.max_ctx = 3072;
    eo.kv_ram = int64_t(1ull << 30);
    Engine e_exp;
    err.clear();
    const bool ok_exp = e_exp.load(model, eo, &err);
    setup_qsa_moe_fits();
    eo.ctx_max = true;
    Engine e_max;
    err.clear();
    const bool ok_max = e_max.load(model, eo, &err);
    check(ok_exp && ok_max && g_open_calls == 1 && g_used_experts > 0 &&
              e_max.options().max_ctx >= e_exp.options().max_ctx && e_max.options().max_ctx == 3072,
          "QSA MoE --ctx max with fitting weights offloads experts to match longest explicit --ctx in 1 open (opens " +
              std::to_string(g_open_calls) + ", cap " + std::to_string(g_used_experts) + ", max_ctx " +
              std::to_string(e_max.options().max_ctx) + ", explicit " + std::to_string(e_exp.options().max_ctx) +
              "): " + err);
  }
  // QSA-style dense model whose whole weights exceed VRAM (e.g., Qwen4 27B on 16/12 GB): explicit --ctx past what
  // layer offloading holds fails fast with 0 opens; --ctx max offloads layers and picks the longest fitting context
  // in <=2 opens instead of crashing in backend open.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    auto setup_qsa_dense_big = [&] {
      device(16ull << 10, 0, 0);
      g_expert_caps = g_mapped_experts = false;
      g_layer_caps = g_est_runtime = g_gpu_only_kv = true;
      g_target_bytes = 256ull << 20;
      g_expert_bytes = 32ull << 20;  // 8 layers = 256 MiB, whole weights = 512 MiB > 448 MiB room
      g_seq_fixed_bytes = 4ull << 20;
      g_seq_per_ctx_bytes = 64ull << 10;  // 4096 trained_ctx = 256 MiB > 192 MiB left at 0 layers; max_fit_ctx = 2048
      g_free_vram = (448ull << 20) + reserve;
    };
    setup_qsa_dense_big();
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = false;
    eo.max_ctx = 4096;
    eo.kv_ram = int64_t(1ull << 30);
    Engine e1;
    err.clear();
    const bool loaded1 = e1.load(model, eo, &err);
    check(!loaded1 && g_open_calls == 0 && err.find("Max supported context: 2048 tokens") != std::string::npos,
          "QSA large dense explicit --ctx fails fast with 0 opens (opens " + std::to_string(g_open_calls) +
              "): " + err);
    setup_qsa_dense_big();
    eo.ctx_max = true;
    Engine e2;
    err.clear();
    const bool loaded2 = e2.load(model, eo, &err);
    check(loaded2 && g_open_calls <= 2 && g_used_layers > 0 && e2.options().max_ctx == 2048,
          "QSA large dense --ctx max offloads layers and picks longest fitting context (opens " +
              std::to_string(g_open_calls) + ", cap " + std::to_string(g_used_layers) + ", ctx " +
              std::to_string(e2.options().max_ctx) + "): " + err);
  }
  // Post-open futile prefill-halving guard: when an open's session shortfall exceeds everything shrinking prefill
  // down to kElasticMinPrefill can free and no weights can be offloaded, fail immediately instead of halving prefill.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_layer_caps = false;
    g_est_runtime = g_gpu_only_kv = true;
    g_target_bytes = 128ull << 20;
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 16ull << 10;
    g_est_session_less = 192ull << 20;  // pre-open estimate underreports so open #1 happens; real shortfall > 128 MiB
    g_free_vram = (256ull << 20) + reserve;
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = false;
    eo.max_ctx = 16384;
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    check(!loaded && g_open_calls == 1 && err.find("needs 0.27 GB") != std::string::npos,
          "post-open shortfall larger than prefill savings fails in 1 open naming full session need (opens " +
              std::to_string(g_open_calls) + "): " + err);
  }
  // Mapped experts cut short of --ctx max (e.g., Flash-Next 302 -> 296 experts): context_trades reclaims the needed
  // experts in place via set_expert_residency and re-runs plan_memory in 1 open instead of reopening the model.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_est_runtime = g_gpu_only_kv = true;
    g_target_bytes = 128ull << 20;
    g_expert_bytes = 32ull << 20;      // 8 experts = 256 MiB (+ 256 MiB pinned), whole = 384 MiB
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 16ull << 10;  // 4096 trained_ctx = 68 MiB
    g_est_session_less = 32ull << 20;   // pre-open fit picks 6 mapped experts; 5 experts fit full 4096 context
    g_free_vram = (372ull << 20) + reserve;
    delegated.set_expert_residency = hook_set_residency;
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = true;
    eo.kv_ram = int64_t(1ull << 30);
    eo.plan_switch = "off";
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    delegated.set_expert_residency = nullptr;
    check(loaded && g_open_calls == 1 && g_residency_calls > 0 && e.options().max_ctx == 4096 &&
              int(g_used_experts) - 1 == 5,
          "mapped experts short of --ctx max reclaim in place in 1 open (opens " + std::to_string(g_open_calls) +
              ", moves " + std::to_string(g_residency_calls) + ", ctx " + std::to_string(e.options().max_ctx) +
              ", experts " + std::to_string(int(g_used_experts) - 1) + "): " + err);
  }
  // Host-RAM-limited explicit --ctx (e.g., Qwen3.8-27B 512K/1M on 12 GB with tight RAM): tiered placement fits on
  // GPU but exceeds host RAM by gigabytes; fail in 1 open naming max supported context without halving prefill or
  // offloading layers into host RAM.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_gpu_only_kv = false;
    g_layer_caps = g_est_runtime = g_strata = true;
    g_target_bytes = 128ull << 20;
    g_expert_bytes = 16ull << 20;     // 8 layers = 128 MiB, whole weights = 256 MiB
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 32ull << 10;  // 16384 tokens = 512 MiB K/V
    g_free_vram = (320ull << 20) + reserve;  // 64 MiB free after weights
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = false;
    eo.max_ctx = 16384;
    eo.kv_ram = int64_t(256ull << 20);  // 256 MiB host RAM -> ~256 MiB short
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    check(!loaded && g_open_calls == 1 && g_used_layers == 0 &&
              err.find("Not enough host memory") != std::string::npos &&
              err.find("Max supported context: ") != std::string::npos,
          "host-RAM-limited explicit --ctx fails in 1 open without layer offload or prefill halving (opens " +
              std::to_string(g_open_calls) + ", cap " + std::to_string(g_used_layers) + "): " + err);
  }
  // Non-QSA fully resident model with CUDA-like 4 B/token s->oracle growth in estimate_load: a conservative
  // pre-open overestimate must NEVER trigger GPU-only K/V fast-fail or unwanted offloading; it must proceed to
  // open() + plan_memory() and succeed just as on main.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_layer_caps = g_gpu_only_kv = false;
    g_est_runtime = true;
    g_kv_row_bytes = 32ull << 10;
    g_target_bytes = 256ull << 20;
    g_session_bytes = 64ull << 20;
    g_est_oracle_per_tok = 4;          // CUDA s->oracle: 4 B/token even when K/V tiers to host
    g_est_session_more = 96ull << 20;  // pre-open overshoot (e.g. wide_rows / arena rounding)
    g_free_vram = (352ull << 20) + reserve;  // actual 256 + 64 + 16 = 336 MiB <= 352 MiB fits on open
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = false;
    eo.max_ctx = 16384;
    eo.kv_ram = int64_t(1ull << 30);
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    check(loaded && g_open_calls == 1 && e.options().max_ctx == 16384,
          "fully resident non-QSA model with 4 B/tok oracle and pre-open overshoot opens and loads (opens " +
              std::to_string(g_open_calls) + ", ctx " + std::to_string(e.options().max_ctx) + "): " + err);
  }
  // GPU-only K/V model with a borderline pre-open estimate overshoot within arena-rounding slack: must proceed to
  // open() and succeed rather than falsely failing with 0 opens.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_layer_caps = false;
    g_est_runtime = g_gpu_only_kv = true;
    g_target_bytes = 256ull << 20;
    g_seq_fixed_bytes = 8ull << 20;
    g_seq_per_ctx_bytes = 8ull << 10;  // 4096 tokens = 32 MiB + 8 MiB = 40 MiB
    g_est_session_more = 18ull << 20;  // estimate at min_rows = 256+4+40+18 = 318 MiB (+4 MiB <= 16 MiB slack)
    g_free_vram = (314ull << 20) + reserve;  // actual at 1024 rows = 256+16+40 = 312 MiB <= 314 MiB fits in 1 open
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = false;
    eo.max_ctx = 4096;
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    check(loaded && g_open_calls == 1 && e.options().max_ctx == 4096,
          "GPU-only K/V model with borderline pre-open overshoot within slack opens and loads (opens " +
              std::to_string(g_open_calls) + ", ctx " + std::to_string(e.options().max_ctx) + "): " + err);
  }
  // Pre-open fast-fail when VRAM deficit is within slack but host RAM refuses offloaded weights: report "Not enough
  // host memory" instead of a misleading "Not enough VRAM".
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_est_runtime = g_gpu_only_kv = true;
    g_target_bytes = 128ull << 20;
    g_expert_bytes = 32ull << 20;       // 8 experts pinned + pageable = 512 MiB offloaded when gpu_experts=0
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 16ull << 10;  // 4096 tokens = 68 MiB: need_min = 128+4+68 = 200 MiB (+4 MiB <= 8 MiB slack)
    g_free_vram = (196ull << 20) + reserve;
    const auto ram = os::system_memory();
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = false;
    eo.max_ctx = 4096;
    eo.gpu_experts = 0;  // pin all experts to host so host_ok(*e_min_full) fails while VRAM deficit is within slack
    eo.ram_reserve = ram.available > (128ull << 20) ? ram.available - (128ull << 20) : ram.available;
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    check(!loaded && g_open_calls == 0 && err.find("Not enough host memory") != std::string::npos,
          "pre-open fast-fail blocked by host RAM reports host memory instead of VRAM (opens " +
              std::to_string(g_open_calls) + "): " + err);
  }
  // Host memory takes fewer experts than the GPU must give up, and the backend keeps every expert on the GPU for a split
  // whose host pages it cannot pin (Flash-Next UD-IQ1_S, 37 GB, on 16 GB with 20 GiB of RAM free): the refusal names
  // host memory, and the longest context the split host memory allows fits, where one does.  Where even no resident
  // expert would leave the context too little, the GPU stops it, and the refusal names the GPU.
  for (const int gpu_mib : {224, 328, 176}) {
    const bool some_ctx = gpu_mib == 328, gpu_stops = gpu_mib == 176;
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_est_runtime = g_gpu_only_kv = g_pinned_only_offload = true;
    g_target_bytes = 128ull << 20;
    g_expert_bytes = 32ull << 20;       // 8 experts = 256 MiB, whole = 384 MiB
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 16ull << 10;  // 4096 tokens = 68 MiB, 2048 = 36 MiB
    g_expert_pin_budget = 112ull << 20;  // 3 experts mapped at most (4 would be 128 MiB)
    // Host room for 3.5 experts: the least split keeps 5 (288 MiB with the rest).  The GPU: 288 MiB and 40 MiB
    // (2048 tokens fit), or 288 MiB less 64 (not even 1024 tokens).  With no expert resident (128 MiB), 4096 tokens
    // fit in 224 MiB, not in 176.
    g_free_vram = (uint64_t(gpu_mib) << 20) + reserve;
    const auto ram = os::system_memory();
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = false;
    eo.max_ctx = 4096;
    eo.ram_reserve = ram.available > (112ull << 20) ? ram.available - (112ull << 20) : ram.available;
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    const bool names_ctx = err.find("Max supported context: 2048 tokens") != std::string::npos;
    const bool names_host = err.find("Not enough host memory") != std::string::npos;
    const bool names_gpu = err.find("Not enough VRAM") != std::string::npos;
    check(!loaded && g_open_calls == 0 && names_host == !gpu_stops && names_gpu == gpu_stops &&
              names_ctx == some_ctx &&
              (some_ctx || err.find("Even a 1024-token context does not fit") != std::string::npos),
          std::string("host memory short of the split the GPU needs reports ") + (gpu_stops ? "the GPU " : "host memory ") +
              (some_ctx ? "and the longest context" : "and no context") + " (" + std::to_string(gpu_mib) +
              " MiB free, opens " + std::to_string(g_open_calls) + "): " + err);
  }
  // Experts and dense layers share what the driver may pin (Flash-Next UD-IQ1_S on the desktop: 291 resident experts a
  // layer fit it beside every dense layer, not beside none).  The dense layers' split keeps the experts' split one the
  // backend makes: 5 experts beside 7 dense layers (96 + 16 MiB pinned), not the 2 the 200 MiB of host room would take
  // (96 + 96 MiB, past the budget: every expert back on the GPU, and the GPU blamed).  The refusal names host memory, as
  // much as the driver may pin of it.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_layer_caps = g_mapped_experts = g_est_runtime = g_gpu_only_kv = true;
    g_target_bytes = 128ull << 20;
    g_expert_bytes = 32ull << 20;  // 8 experts = 256 MiB
    g_layer_bytes = 16ull << 20;   // 8 dense layers = 128 MiB: 512 MiB whole
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 16ull << 10;
    g_expert_pin_budget = 112ull << 20;
    g_free_vram = (300ull << 20) + reserve;  // the least split keeps 400 MiB; none resident would keep 128
    const auto ram = os::system_memory();
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = false;
    eo.max_ctx = 4096;
    eo.ram_reserve = ram.available > (200ull << 20) ? ram.available - (200ull << 20) : ram.available;
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    check(!loaded && g_open_calls == 0 && err.find("Not enough host memory") != std::string::npos &&
              err.find("what the GPU driver may pin of it takes") != std::string::npos &&
              err.find("Not enough VRAM") == std::string::npos,
          "experts and dense layers past what the driver may pin together: the refusal names host memory (opens " +
              std::to_string(g_open_calls) + "): " + err);
  }
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void test_reclaim_invariants(const std::string& model, flyx_backend_api& delegated) {
  const auto device = [](uint64_t per_row, uint64_t session, uint64_t over) {
    reset_hooks();
    g_expert_caps = g_mapped_experts = true;
    g_target_bytes = 4ull << 30;
    g_expert_bytes = 256ull << 20;
    g_ws_per_row = per_row;
    g_session_bytes = session;
    g_total_vram = 16ull << 30;
    g_free_vram =
        g_target_bytes + 8 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + over;
  };
  const auto options = [] {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.ctx_given = true;
    eo.kv_ram = 0;
    eo.speculative = false;
    eo.drafter = "none";
    return eo;
  };
  std::string err;

  // [B2] Hybrid MoE+dense model where context_trades lowers BOTH resident_experts and resident_layers (2D fit): must
  // NOT use in-place expert-only reclaim (which would leave bm_ holding all dense layers), must reopen with streamed
  // layers to reach 4096 tokens.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_layer_caps = g_est_runtime = g_gpu_only_kv = true;
    g_target_bytes = 64ull << 20;
    g_expert_bytes = 20ull << 20;  // 8 experts = 160 MiB (6 kept = 120 MiB remaining)
    g_layer_bytes = 12ull << 20;   // 8 dense layers = 96 MiB (whole = 320 MiB)
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 56ull << 10;  // 1024 = 60 MiB, 4096 = 228 MiB
    g_est_session_less = 172ull << 20;  // pre-open picks 6 experts, 8 layers (280 MiB); open fits 1024, needs +164 MiB
    g_free_vram = (348ull << 20) + reserve;
    delegated.set_expert_residency = hook_set_residency;
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = true;
    eo.kv_ram = int64_t(1ull << 30);
    eo.plan_switch = "off";
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    delegated.set_expert_residency = nullptr;
    check(loaded && g_open_calls == 2 && g_residency_calls == 0 && g_used_layers > 0 && e.options().max_ctx == 4096,
          "hybrid MoE+dense context_trades lowering experts and layers skips in-place reclaim and reopens (opens " +
              std::to_string(g_open_calls) + ", moves " + std::to_string(g_residency_calls) + ", layers_cap " +
              std::to_string(g_used_layers) + ", ctx " + std::to_string(e.options().max_ctx) + "): " + err);
  }
  // Host memory that follows the open split, as a machine's does: an offloaded expert's 2 x 32 MiB (pinned and
  // pageable) out of the available memory while a model is open.  The tests below set the room with nothing loaded.
  const auto follows_split = [](uint64_t base) {
    return [base] {
      os::HostMemory m;
      m.total = m.host_total = 16ull << 30;
      const int kept = g_used_experts ? std::min(int(g_used_experts) - 1, g_model_experts) : g_model_experts;
      const uint64_t held = g_open_now > 0 ? uint64_t(g_model_experts - kept) * 2 * g_expert_bytes : 0;
      m.available = m.host_available = base - std::min(base, held);
      m.min_free = 64ull << 20;
      m.watermark_headroom = 16ull << 20;
      return m;
    };
  };
  // [B3] + [I2] In-place context_trades reclaim must stop before breaching --ram-reserve on next = to - 1, and must
  // keep the improved in-place state (5 experts, 3072 ctx) in 1 open instead of reopening at the disproven split.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_est_runtime = g_gpu_only_kv = true;
    g_target_bytes = 128ull << 20;
    g_expert_bytes = 32ull << 20;       // 8 experts = 256 MiB (+ 256 MiB pinned -> 64 MiB host per offloaded expert)
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 16ull << 10;  // 2048 = 36 MiB, 3072 = 52 MiB, 4096 = 68 MiB
    g_est_session_less = 44ull << 20;   // pre-open picks 6 experts (320 MiB); open fits 2048, needs +30 MiB (1 expert)
    g_extra_fn = [](int kept, bool, bool) -> uint64_t { return kept >= 6 ? 0 : (18ull << 20); };  // 5 experts fits 3072
    g_free_vram = (362ull << 20) + reserve;
    delegated.set_expert_residency = hook_set_residency;
    const uint64_t base = 8ull << 30;
    const os::ScopedHostMemoryForTest host(follows_split(base));
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = true;
    eo.kv_ram = int64_t(1ull << 30);
    eo.plan_switch = "off";
    // 200 MiB of room with nothing loaded: 5 experts' 192 MiB fit, 4 experts' 256 MiB breach --ram-reserve (beside
    // the six the load opens at, 72 MiB left: one step of 64 MiB, not two).
    eo.ram_reserve = int64_t(base - (200ull << 20));
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    delegated.set_expert_residency = nullptr;
    check(loaded && g_open_calls == 1 && g_residency_calls == 1 && int(g_used_experts) - 1 == 5 &&
              e.options().max_ctx == 3072,
          "in-place reclaim respects --ram-reserve and keeps improved state in 1 open (opens " +
              std::to_string(g_open_calls) + ", moves " + std::to_string(g_residency_calls) + ", experts " +
              std::to_string(int(g_used_experts) - 1) + ", ctx " + std::to_string(e.options().max_ctx) + "): " + err);
  }
  // A context trade measures host room while the model it trades for is open: the split's host pages are already out
  // of that room, so a reopen counts them back and a step in place adds only its own (bug hunt A, 4).  228 MiB of room
  // with nothing loaded, 100 MiB beside the six experts the load opens at (128 MiB offloaded): five experts' 192 MiB
  // take the place of six's 128.  Before: the trade asked the whole 192 MiB of the 100 left and kept the short context.
  {
    const uint64_t base = 8ull << 30;
    const os::ScopedHostMemoryForTest host(follows_split(base));
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_est_runtime = g_gpu_only_kv = true;
    g_target_bytes = 128ull << 20;
    g_expert_bytes = 32ull << 20;
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 16ull << 10;  // 4096 tokens = 68 MiB
    g_est_session_less = 32ull << 20;   // pre-open fit picks 6 mapped experts; 5 experts fit the whole 4096
    g_free_vram = (372ull << 20) + reserve;
    delegated.set_expert_residency = hook_set_residency;
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = true;
    eo.kv_ram = int64_t(1ull << 30);
    eo.plan_switch = "off";
    eo.ram_reserve = int64_t(base - (228ull << 20));
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    delegated.set_expert_residency = nullptr;
    check(loaded && e.options().max_ctx == 4096 && int(g_used_experts) - 1 == 5,
          "a context trade counts the open split's host pages as its own room (ctx " +
              std::to_string(loaded ? e.options().max_ctx : 0) + ", experts " +
              std::to_string(int(g_used_experts) - 1) + ", opens " + std::to_string(g_open_calls) + "): " + err);
  }
  // A trade's second step the backend stops part way (bug hunt A, 8): six experts to five holds 3,072 tokens, five to
  // four moves a page before the host refuses the next.  The load stands at five where the last plan placed its
  // session, every layer's pages back at five; before, one layer's page stayed in host memory beside a plan that
  // never counted it.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_est_runtime = g_gpu_only_kv = true;
    g_target_bytes = 128ull << 20;
    g_expert_bytes = 32ull << 20;
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 16ull << 10;  // 2048 = 36 MiB, 3072 = 52 MiB, 4096 = 68 MiB
    g_est_session_less = 44ull << 20;   // pre-open picks 6 experts; open fits 2048
    g_extra_fn = [](int kept, bool, bool) -> uint64_t { return kept >= 6 ? 0 : (18ull << 20); };  // 5 fits 3072
    g_free_vram = (362ull << 20) + reserve;
    g_partial_shrink = true;
    g_partial_shrink_after = 1;
    delegated.set_expert_residency = hook_set_residency;
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = true;
    eo.kv_ram = int64_t(1ull << 30);
    eo.plan_switch = "off";
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    delegated.set_expert_residency = nullptr;
    const bool placed_at_five =
        std::all_of(g_layer_experts.begin(), g_layer_experts.end(), [](int n) { return n == 5; });
    check(loaded && !g_partial_shrink && int(g_used_experts) - 1 == 5 && placed_at_five &&
              e.options().max_ctx == 3072,
          "a trade step stopped part way goes back to the split its plan placed (experts " +
              std::to_string(int(g_used_experts) - 1) + ", first layer " +
              std::to_string(g_layer_experts.empty() ? -1 : g_layer_experts.front()) + ", ctx " +
              std::to_string(loaded ? e.options().max_ctx : 0) + "): " + err);
  }
  // The load-time refit (a session past the estimate, an explicit --ctx) moves experts to host memory only where it
  // holds them (bug hunt A, 3): 168 MiB of room with nothing loaded, 40 MiB beside the six experts the open keeps, an
  // expert a layer 64 MiB.  No page moves past the room; before, the refit moved one in place to 192 MiB.
  {
    const uint64_t base = 8ull << 30;
    const os::ScopedHostMemoryForTest host(follows_split(base));
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_est_runtime = g_gpu_only_kv = true;
    g_target_bytes = 128ull << 20;
    g_expert_bytes = 32ull << 20;
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 16ull << 10;
    g_est_session_less = 32ull << 20;
    g_free_vram = (372ull << 20) + reserve;
    delegated.set_expert_residency = hook_set_residency;
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = false;
    eo.max_ctx = 4096;
    eo.kv_ram = int64_t(1ull << 30);
    eo.plan_switch = "off";
    eo.ram_reserve = int64_t(base - (168ull << 20));
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    delegated.set_expert_residency = nullptr;
    const int kept = int(g_used_experts) - 1;
    const uint64_t held = uint64_t(g_model_experts - kept) * 2 * g_expert_bytes;
    check(!loaded || held <= (168ull << 20),
          "the load-time refit keeps the host room (" + std::string(loaded ? "loaded" : "refused") + " at " +
              std::to_string(kept) + " experts, " + std::to_string(held >> 20) + " MiB in host memory of 168): " + err);
  }
  // [B4] When give_back() frees plans_.prefill and lower_and_time() fails in iteration 1 of in-place reclaim, the
  // next iteration's plan_memory() must re-lower plans_.prefill before returning true so generation works.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_est_runtime = g_gpu_only_kv = true;
    g_target_bytes = 128ull << 20;
    g_expert_bytes = 32ull << 20;
    g_speed_bytes = 24ull << 20;        // held on open #1 (30 > 24); released by give_back() at 5 experts (16 <= 24)
    g_lower_oom_after_trim = 1;         // fail re-lower after trim at 5 experts; succeed on re-lower at 4 experts
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 16ull << 10;  // 2048 = 36 MiB, 3072 = 52 MiB, 4096 = 68 MiB
    g_est_session_less = 20ull << 20;   // pre-open picks 6 experts (320 + 4 + 48 = 372 <= 386)
    g_extra_fn = [](int kept, bool, bool) -> uint64_t { return kept >= 6 ? 0 : (18ull << 20); };
    g_free_vram = (386ull << 20) + reserve;  // open #1: 386 - 320 - 24(speed) - 4(ws) = 38 MiB -> fits 2048
    delegated.set_expert_residency = hook_set_residency;
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = true;
    eo.kv_ram = int64_t(1ull << 30);
    eo.plan_switch = "off";
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    delegated.set_expert_residency = nullptr;
    const auto out = loaded ? tokens(e) : std::vector<int32_t>{};
    check(loaded && g_open_calls == 1 && g_lower_oom_after_trim == 0 && e.options().max_ctx == 4096 && !out.empty(),
          "in-place reclaim re-lowers plans_.prefill after give_back() + failed lower_and_time() (opens " +
              std::to_string(g_open_calls) + ", remaining_oom " + std::to_string(g_lower_oom_after_trim) + ", ctx " +
              std::to_string(e.options().max_ctx) + ", toks " + std::to_string(out.size()) + "): " + err);
  }
  // [B5] In-place reclaim under a warm Linux >= 7.0 driver pool (24 GiB pinnable, 200 MiB pageable): unmapped
  // session bytes (160 MiB checkpoints) + 128 MiB pageable offload component must be bounded by pageable room (200 MiB),
  // stopping at 5 experts (3072 ctx) instead of leaking the 24 GiB warm pool to step to 4 experts.
  {
    const os::ScopedHostMemoryForTest reclaim_warm([] {
      os::HostMemory m;
      m.host_total = 64ull << 30;
      m.host_available = 31ull << 30;
      m.min_free = 64ull << 20;
      m.watermark_headroom = 16ull << 20;
      m.cgroup_v2 = true;
      m.cgroup_limit = 45ull << 30;
      m.cgroup_kernel = 24ull << 30;
      m.cgroup_kernel_reclaimable = 23ull << 30;
      // 328 - 128(ram_reserve) = 200 MiB pageable room with nothing loaded; an open split's pageable halves out of it
      // (its pinned halves reuse the pool).
      const int kept = g_used_experts ? std::min(int(g_used_experts) - 1, g_model_experts) : g_model_experts;
      const uint64_t held = g_open_now > 0 ? uint64_t(g_model_experts - kept) * g_expert_bytes : 0;
      m.cgroup_available = (328ull << 20) - held;
      m.cgroup_non_file_available = m.cgroup_available;
      m.cgroup_pinnable_available = 24ull << 30;
      m.total = m.cgroup_limit;
      m.available = m.cgroup_available;
      m.process_anon = 96ull << 20;
      m.process_file = 32ull << 20;
      m.process_rss = 128ull << 20;
      return m;
    });
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    device(16ull << 10, 0, 0);
    g_expert_caps = g_mapped_experts = g_est_runtime = g_gpu_only_kv = true;
    g_target_bytes = 128ull << 20;
    g_expert_bytes = 32ull << 20;        // 32 MiB pinned + 32 MiB pageable per offloaded expert
    g_session_host_bytes = 96ull << 20;  // unmapped host checkpoints (96 MiB): 5 exp needs 96+96=192<=200, 4 exp needs 128+96=224>200
    g_seq_fixed_bytes = 4ull << 20;
    g_seq_per_ctx_bytes = 16ull << 10;   // 2048 = 36 MiB, 3072 = 52 MiB, 4096 = 68 MiB
    g_est_session_less = 44ull << 20;
    g_extra_fn = [](int kept, bool, bool) -> uint64_t { return kept >= 6 ? 0 : (18ull << 20); };
    g_free_vram = (362ull << 20) + reserve;
    delegated.set_expert_residency = hook_set_residency;
    EngineOptions eo = options();
    eo.ctx_given = true;
    eo.ctx_max = true;
    eo.kv_ram = int64_t(1ull << 30);
    eo.ram_reserve = 128ull << 20;
    eo.plan_switch = "off";
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    delegated.set_expert_residency = nullptr;
    check(loaded && g_open_calls == 1 && g_residency_calls == 1 && int(g_used_experts) - 1 == 5 &&
              e.options().max_ctx == 3072,
          "in-place reclaim under warm driver pool enforces pageable ceiling for unmapped bytes (opens " +
              std::to_string(g_open_calls) + ", moves " + std::to_string(g_residency_calls) + ", experts " +
              std::to_string(int(g_used_experts) - 1) + ", ctx " + std::to_string(e.options().max_ctx) + "): " + err);
  }
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void test_host_keep_engine_path(const std::string& model) {
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / ("flyx_hk_engine_" + std::to_string(os::process_id()));
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
  struct Guard {
    std::string saved;
    std::filesystem::path dir;
    ~Guard() {
      set_profile_dir(saved);
      std::error_code ignored;
      std::filesystem::remove_all(dir, ignored);
    }
  } guard{saved_dir, tmp_dir};
  set_profile_dir(tmp_dir.string());

  auto make_opts = [] {
    reset_hooks();
    g_custom_memory = true;
    g_strata = true;
    g_total_vram = 16ull << 30;
    g_free_vram = 14ull << 30;
    g_mem_weights = 256ull << 20;
    g_mem_workspace = 256ull << 20;
    g_target_bytes = 256ull << 20;
    // 32 KiB/token tiered K/V with 6144 GPU positions: an 8192-token full session holds 64 MiB of host K/V
    // (plan.size.host > 0), while a short 5120-token session fits wholly on the GPU (plan.size.host == 0)
    // and still satisfies request_capacity() (4096 base tier + 1024 guard headroom).
    g_seq_per_ctx_bytes = 32ull << 10;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 8192;
    eo.ctx_given = true;
    eo.prefill_chunk = 256;
    eo.kv_method = "exact";
    eo.kv_gpu = 6144;
    eo.speculative = false;
    eo.drafter = "none";
    eo.plan_switch = "off";
    return eo;
  };
  auto run_one = [](Session& s, std::string* err) {
    GenerateRequest rq;
    rq.prompt = {1, 2, 3, 4};
    rq.max_new_tokens = 2;
    rq.sampling.temperature = 0;
    GenerateResult res;
    return generate(s, rq, {}, &res, err) == 0;
  };

  uint64_t fake_anon = 96ull << 20;
  const os::ScopedHostMemoryForTest hk_host_mem([&] {
    os::HostMemory m;
    m.total = m.host_total = 64ull << 30;
    m.available = m.host_available = 32ull << 30;
    m.min_free = 64ull << 20;
    m.watermark_headroom = 16ull << 20;
    m.process_anon = fake_anon;
    m.process_file = 32ull << 20;
    m.process_rss = fake_anon + m.process_file;
    return m;
  });

  // 1. Cold load -> host-K/V Session::init() (plan.size.host > 0) -> 1st generate() measures and persists v2
  // host-keep-*.txt on disk.
  std::string key;
  uint64_t after_first = 0;
  {
    Engine e;
    std::string err;
    check(e.load(model, make_opts(), &err), "host_keep engine load #1: " + err);
    check(e.full_session().size.host == (64ull << 20),
          "host_keep engine full_session has positive host K/V (" + std::to_string(e.full_session().size.host >> 20) +
              " MiB)");
    key = e.host_keep_key();
    check(key.rfind("v2|", 0) == 0, "Engine host_keep_key uses v2 format: " + key);
    check(!e.host_keep_profile().has_measurement, "cold Engine starts without a cached host_keep measurement");
    Session s(&e);
    check(s.init(&err), "host_keep engine session init #1: " + err);
    // Simulate 64 MiB mapped K/V + 24 MiB non-KV runtime growth during the 1st request.
    fake_anon += (64ull << 20) + (24ull << 20);
    check(run_one(s, &err), "host_keep engine generate #1: " + err);
    const auto p1 = e.host_keep_profile();
    after_first = p1.measured_extra;
    const auto disk1 = plan::read_host_keep(tmp_dir.string(), key);
    check(p1.has_measurement && p1.measured_extra == (24ull << 20) && disk1.has_value() && disk1->has_measurement &&
              disk1->measured_extra == p1.measured_extra,
          "Engine -> host-K/V Session::init() -> generate() persists exact measured_extra (24 MiB) in host-keep-*.txt");

    // 2. Bounded single-request window: +128 MiB private memory growth before/during a 2nd request on the same
    // session must NOT ratchet measured_extra upward (host_keep_measured_ is sealed after the 1st host-K/V request).
    fake_anon += 128ull << 20;
    check(run_one(s, &err), "host_keep engine generate #2: " + err);
    const auto p2 = e.host_keep_profile();
    const auto disk2 = plan::read_host_keep(tmp_dir.string(), key);
    check(p2.measured_extra == after_first && disk2.has_value() && disk2->measured_extra == after_first,
          "2nd request on same single-session Engine does not ratchet measured_extra (" +
              std::to_string(p2.measured_extra) + " == " + std::to_string(after_first) + ")");
  }

  // 3. GPU-only session guard + downward healing: seed an inflated valid cached record (512 MiB), reload Engine,
  // first run a GPU-only session (plan.size.host == 0) and confirm it neither decreases cached measured_extra nor
  // seals host_keep_measured_; then run a host-K/V session (plan.size.host == 64 MiB > 0) on the SAME Engine and
  // confirm it still measures and heals downward both in memory and on disk.
  {
    fake_anon = 96ull << 20;
    constexpr uint64_t kInflated = 512ull << 20;
    plan::HostKeepProfile inflated;
    inflated.has_measurement = true;
    inflated.measured_extra = kInflated;
    check(plan::write_host_keep(tmp_dir.string(), key, inflated), "seed inflated host-keep record");
    Engine e2;
    std::string err;
    check(e2.load(model, make_opts(), &err), "host_keep engine load #2: " + err);
    check(e2.host_keep_profile().has_measurement && e2.host_keep_profile().measured_extra == kInflated,
          "Engine::load() reads cached host-keep record");
    {
      const plan::SessionPlan gpu_only = e2.plan_for_capacity(5120);
      check(gpu_only.size.host == 0 && gpu_only.layout.max_ctx == 5120,
            "short session plan is GPU-only (size.host == 0, max_ctx == 5120)");
      Session s_gpu(&e2);
      check(s_gpu.init(gpu_only, &err), "host_keep GPU-only session init: " + err);
      check(run_one(s_gpu, &err), "host_keep GPU-only session generate: " + err);
      const auto after_gpu = e2.host_keep_profile();
      const auto disk_after_gpu = plan::read_host_keep(tmp_dir.string(), key);
      check(after_gpu.measured_extra == kInflated && disk_after_gpu.has_value() &&
                disk_after_gpu->measured_extra == kInflated,
            "GPU-only session (size.host == 0) does not overwrite cached host_keep downward");
    }
    {
      Session s_host(&e2);
      check(s_host.init(&err), "host_keep engine session init #2 (host K/V): " + err);
      check(e2.host_keep_profile().measured_extra == kInflated,
            "Session::init() alone does not decrease cached host_keep before 1st request finishes");
      fake_anon += (64ull << 20) + (20ull << 20);
      check(run_one(s_host, &err), "host_keep engine generate #2 (heal): " + err);
      const auto healed = e2.host_keep_profile();
      const auto disk_healed = plan::read_host_keep(tmp_dir.string(), key);
      check(healed.measured_extra == (20ull << 20) && disk_healed.has_value() &&
                disk_healed->measured_extra == healed.measured_extra,
            "host-K/V session after GPU-only session still measures and heals inflated host_keep downward (" +
                std::to_string(healed.measured_extra >> 20) + " MiB == 20 MiB < 512 MiB)");
    }
  }

  // 3b. CUDA-realistic GPU-only session with positive host checkpoint bytes (size.host == 4 MiB > 0,
  // size.host_mapped == 0, device_positions == max_ctx, copy_host == 0): must STILL be treated as GPU-only so it
  // neither seals host_keep_measured_ nor overwrites cached measured_extra downward; a subsequent host-K/V session
  // (64 MiB host K/V + 4 MiB checkpoints) on the same Engine must still measure and heal downward.
  {
    fake_anon = 96ull << 20;
    constexpr uint64_t kInflated = 512ull << 20;
    constexpr uint64_t kCkpBytes = 4ull << 20;
    plan::HostKeepProfile inflated;
    inflated.has_measurement = true;
    inflated.measured_extra = kInflated;
    check(plan::write_host_keep(tmp_dir.string(), key, inflated), "seed inflated host-keep record (checkpoint test)");
    auto eo_ckp = make_opts();
    g_session_host_bytes = kCkpBytes;
    Engine e_ckp;
    std::string err;
    check(e_ckp.load(model, eo_ckp, &err), "host_keep engine load #2b (checkpoint-bearing GPU-only): " + err);
    check(e_ckp.full_session().size.host == (64ull << 20) + kCkpBytes,
          "full_session includes host K/V plus checkpoint bytes");
    {
      const plan::SessionPlan gpu_ckp = e_ckp.plan_for_capacity(5120);
      check(gpu_ckp.size.host == kCkpBytes && gpu_ckp.size.host_mapped == 0 &&
                gpu_ckp.size.device_positions == 5120 && gpu_ckp.layout.max_ctx == 5120 &&
                gpu_ckp.layout.copy_host == 0,
            "GPU-only session with checkpoints has size.host > 0 but no host K/V or host copies");
      Session s_gpu(&e_ckp);
      check(s_gpu.init(gpu_ckp, &err), "host_keep GPU-only+checkpoints session init: " + err);
      check(run_one(s_gpu, &err), "host_keep GPU-only+checkpoints session generate: " + err);
      const auto after_gpu = e_ckp.host_keep_profile();
      const auto disk_after_gpu = plan::read_host_keep(tmp_dir.string(), key);
      check(after_gpu.measured_extra == kInflated && disk_after_gpu.has_value() &&
                disk_after_gpu->measured_extra == kInflated,
            "GPU-only session with positive checkpoint bytes does not overwrite cached host_keep downward");
    }
    {
      Session s_host(&e_ckp);
      check(s_host.init(&err), "host_keep engine session init #2b (host K/V + checkpoints): " + err);
      fake_anon += (64ull << 20) + kCkpBytes + (28ull << 20);
      check(run_one(s_host, &err), "host_keep engine generate #2b (heal after GPU-only+checkpoints): " + err);
      const auto healed = e_ckp.host_keep_profile();
      const auto disk_healed = plan::read_host_keep(tmp_dir.string(), key);
      check(healed.measured_extra == (28ull << 20) && disk_healed.has_value() &&
                disk_healed->measured_extra == healed.measured_extra,
            "host-K/V session after GPU-only+checkpoints session still measures and heals downward (" +
                std::to_string(healed.measured_extra >> 20) + " MiB == 28 MiB < 512 MiB)");
    }
  }

  // 4. Corrupt / out-of-range record on disk is rejected on Engine::load() (starts cold without poisoned reserve).
  {
    fake_anon = 96ull << 20;
    const std::filesystem::path rec_path = os::to_path(plan::host_keep_path(tmp_dir.string(), key));
    std::ofstream out(rec_path, std::ios::binary | std::ios::trunc);
    out << key << "\nmeasured_extra=999999999999999\npin_overhead_ppm=0\ncgroup_kernel_accounted=0\n";
    out.close();
    Engine e3;
    std::string err;
    check(e3.load(model, make_opts(), &err), "host_keep engine load #3 (corrupt cache): " + err);
    check(!e3.host_keep_profile().has_measurement,
          "Engine::load() ignores corrupt / out-of-range host-keep record on disk");
  }

  // 5. Tight 8 GiB host with 1.5 GiB CMA and 256 MiB /proc/zoneinfo watermark headroom: Engine::load() computes
  // exact host_room() from the injected HostMemory without touching real OS counters.
  {
    const os::ScopedHostMemoryForTest tight_8g([] {
      os::HostMemory m;
      m.total = m.host_total = 8ull << 30;
      m.available = m.host_available = 6ull << 30;
      m.cma_free = 1536ull << 20;
      m.min_free = 64ull << 20;
      m.watermark_headroom = 256ull << 20;
      m.process_anon = 96ull << 20;
      m.process_file = 32ull << 20;
      m.process_rss = 128ull << 20;
      return m;
    });
    Engine e4;
    std::string err;
    check(e4.load(model, make_opts(), &err), "host_keep engine load #4 (8 GiB tight host): " + err);
    const uint64_t expected_room = (6ull << 30) - (1536ull << 20) - (256ull << 20) - (32ull << 20);
    check(e4.host_room() == expected_room,
          "8 GiB tight-host Engine::load() computes exact host_room (" + std::to_string(e4.host_room() >> 20) +
              " MiB == " + std::to_string(expected_room >> 20) + " MiB)");
  }

  // 6a. Sliding-window + host-tierable model (Inkling-2-Mini NVFP4 shape) under tight host RAM:
  // Bounded SWA ring growth below the sliding window (window=4096, 160 KiB/tok) must NOT falsely classify the model as
  // gpu_only_kv at --ctx 4096 and fast-fail before open() while --ctx 32768 loads. Both 4K and 32K must load and
  // produce identical tokens.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    const os::ScopedHostMemoryForTest tight_host([] {
      os::HostMemory m;
      m.total = m.host_total = 32ull << 30;
      // Before open(): 6400 MiB allows 4 offloaded experts (6 GiB), rejects 5 (7.5 GiB).
      // Once open() runs (simulating OS reclaim during model read), 8192 MiB allows 5 offloaded experts.
      m.available = m.host_available = g_open_calls > 0 ? (8192ull << 20) : (6400ull << 20);
      m.min_free = 64ull << 20;
      m.watermark_headroom = 16ull << 20;
      m.process_anon = 96ull << 20;
      m.process_file = 32ull << 20;
      m.process_rss = 128ull << 20;
      return m;
    });
    auto setup_swa = [&](int ctx, bool gpu_only, uint64_t est_more, uint64_t free_extra) {
      reset_hooks();
      g_expert_caps = g_mapped_experts = g_pinned_only_offload = g_est_runtime = g_strata = true;
      g_gpu_only_kv = gpu_only;
      g_model_experts = 8;
      g_target_bytes = 5ull << 30;
      g_expert_bytes = 1536ull << 20;  // 1.5 GiB/expert; 4 resident = 6 GiB -> 11 GiB weights, 6 GiB offloaded
      g_ws_per_row = 256ull << 10;     // 256 rows = 64 MiB
      g_window_kv_row_bytes = 160ull << 10;
      g_swa_window = 4096;             // 640 MiB bounded SWA ring at >= 4096
      g_kv_row_bytes = g_seq_per_ctx_bytes = 32ull << 10;
      g_seq_fixed_bytes = g_est_session = 64ull << 20;
      g_est_oracle_per_tok = 4;
      g_est_session_more = est_more;
      g_allocator_experts = 4;
      g_total_vram = 16ull << 30;
      g_free_vram = reserve + (11ull << 30) + free_extra;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = ctx;
      eo.ctx_given = true;
      eo.kv_method = "exact";
      eo.speculative = false;
      eo.drafter = "none";
      eo.plan_switch = "off";
      return eo;
    };
    std::vector<int32_t> toks_4k, toks_32k;
    for (const int ctx : {4096, 32768}) {
      // Pre-open estimate needs 11 GiB + 64(fixed) + 640(SWA) + 128(est_more) + 64(ws) = 11 GiB + 896 MiB > 11 GiB + 832 MiB,
      // triggering fit_before_open's gpu_only_kv check; actual open() needs only 11 GiB + 768 MiB <= 11 GiB + 832 MiB.
      Engine e;
      std::string err;
      const bool loaded = e.load(model, setup_swa(ctx, /*gpu_only=*/false, 128ull << 20, 832ull << 20), &err);
      check(loaded && g_open_calls >= 1,
            "SWA + host-tierable model does not falsely fast-fail as gpu_only_kv at ctx=" + std::to_string(ctx) +
                " (opens=" + std::to_string(g_open_calls) + "): " + err);
      if (loaded) {
        if (ctx == 4096)
          toks_4k = tokens(e);
        else
          toks_32k = tokens(e);
      }
    }
    check(!toks_4k.empty() && toks_4k == toks_32k,
          "SWA + host-tierable model produces identical tokens at 4K and 32K");

    // 6b. True GPU-only K/V model with SWA layers STILL detects gpu_only_kv and fast-fails before open() at 4K & 32K.
    // The tight host memory keeps 4 experts on the GPU, where no resident expert would leave the context room: the
    // refusal names host memory.
    for (const int ctx : {4096, 32768}) {
      Engine e;
      std::string err;
      const bool loaded = e.load(model, setup_swa(ctx, /*gpu_only=*/true, 0, 750ull << 20), &err);
      check(!loaded && g_open_calls == 0 && err.find("Not enough host memory") != std::string::npos,
            "true GPU-only K/V SWA model still fast-fails before open() at ctx=" + std::to_string(ctx) +
                " (opens=" + std::to_string(g_open_calls) + "): " + err);
    }
  }

  // 6c. Linux >= 7.0 warm NVIDIA driver pool inside a memory-limited cgroup v2 under desktop pressure:
  // cgroup_available is only 6 GiB while cgroup_pinnable_available is 24 GiB (18 GiB idle driver pool reusable in place
  // by cuMemCreate(HOST)). Pinned mapped-expert offloads (9 GiB) must load across 4K, 32K, 128K, and --ctx max in 1 open
  // with byte-identical tokens to unpressured baseline, while pageable-only offloads (9 GiB) must still be capped by
  // cgroup_available (~6 GiB) so they cannot OOM-kill the container.
  {
    const uint64_t reserve = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
    auto make_nvfp4_opts = [&](int ctx, bool ctx_max, bool pageable_layers) {
      reset_hooks();
      g_est_runtime = g_strata = true;
      if (pageable_layers) {
        g_layer_caps = true;
        g_expert_caps = g_mapped_experts = g_pinned_only_offload = false;
      } else {
        g_expert_caps = g_mapped_experts = g_pinned_only_offload = true;
        g_layer_caps = false;
      }
      g_model_experts = 8;
      g_target_bytes = 6ull << 30;
      g_expert_bytes = 1536ull << 20;  // 8 x 1.5 GiB = 12 GiB; 2 resident = 3 GiB -> 9 GiB weights, 9 GiB offloaded
      g_ws_per_row = 256ull << 10;
      g_window_kv_row_bytes = 160ull << 10;
      g_swa_window = 4096;
      g_kv_row_bytes = g_seq_per_ctx_bytes = 24ull << 10;
      g_seq_fixed_bytes = g_est_session = 64ull << 20;
      g_est_oracle_per_tok = 4;
      g_total_vram = 16ull << 30;
      // 11.2 GiB free after reserve: fits 2 resident experts (9 GiB) + 640 MiB SWA + 64 MiB fixed + 256 MiB ws,
      // cannot fit 3 experts (10.5 GiB weights leaves only 700 MiB < 768 MiB). Requires 6 experts (9 GiB) in host RAM.
      g_free_vram = reserve + (10ull << 30) + (256ull << 20);
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = ctx;
      eo.ctx_given = true;
      eo.ctx_max = ctx_max;
      eo.kv_method = "exact";
      eo.speculative = false;
      eo.drafter = "none";
      eo.plan_switch = "off";
      return eo;
    };

    // Unpressured baseline tokens for Gate 4 comparison.
    std::vector<int32_t> base_toks;
    {
      Engine eb;
      std::string err;
      check(eb.load(model, make_nvfp4_opts(4096, false, false), &err), "warm-pool baseline load: " + err);
      base_toks = tokens(eb);
    }

    const os::ScopedHostMemoryForTest linux7_warm_pool([] {
      os::HostMemory m;
      m.host_total = 64ull << 30;
      m.host_available = 31ull << 30;
      m.cma_free = 300ull << 20;
      m.min_free = 64ull << 20;
      m.watermark_headroom = 16ull << 20;
      m.cgroup_v2 = true;
      m.cgroup_limit = 45ull << 30;
      m.cgroup_current = 39ull << 30;
      m.cgroup_anon = 20ull << 30;
      m.cgroup_kernel = (18ull << 30) + (512ull << 20);
      m.cgroup_kernel_reclaimable = 18ull << 30;
      m.cgroup_available = 6ull << 30;
      m.cgroup_non_file_available = 6ull << 30;
      m.cgroup_pinnable_available = 24ull << 30;
      m.total = m.cgroup_limit;
      m.available = m.cgroup_available;
      m.process_anon = 96ull << 20;
      m.process_file = 32ull << 20;
      m.process_rss = 128ull << 20;
      return m;
    });

    struct CtxCase {
      const char* label;
      int ctx;
      bool ctx_max;
    };
    const CtxCase cases[] = {{"4K", 4096, false}, {"32K", 32768, false}, {"128K", 131072, false}, {"max", 0, true}};
    for (const CtxCase& tc : cases) {
      Engine e;
      std::string err;
      const bool loaded = e.load(model, make_nvfp4_opts(tc.ctx, tc.ctx_max, /*pageable_layers=*/false), &err);
      const auto got = loaded ? tokens(e) : std::vector<int32_t>{};
      check(loaded && g_open_calls == 1 && !got.empty() && got == base_toks,
            std::string("Linux 7.0 warm driver pool: pinned offload loads in 1 open with identical tokens at ") +
                tc.label + " (opens=" + std::to_string(g_open_calls) + "): " + err);
    }

    // Same snapshot, pageable-only offload (9 GiB > 6 GiB cgroup_available): must NOT use the warm driver pool.
    {
      Engine ep;
      std::string err;
      // Fail open() if more than 3 layers stay on GPU (since 4 layers = 12 GiB > 10.25 GiB VRAM); with 6 GiB pageable
      // host limit, at most 3 layers (4.5 GiB) can offload, leaving 5 layers on GPU -> must be rejected by host RAM.
      auto eo = make_nvfp4_opts(4096, false, /*pageable_layers=*/true);
      g_oom_always = true;  // if pre-open fails to find a valid split and tries to open, open() also refuses
      const bool loaded = ep.load(model, eo, &err);
      check(!loaded && int(g_used_layers) - 1 != 2,
            "Linux 7.0 warm driver pool: pageable-only 9 GiB offload is rejected by cgroup_available (not pool): " +
                err);
    }

    // Streamed dense layers (cudaHostAlloc, offload_pinned_bytes with dense_layers > 0 and no mapped experts) must
    // NOT use the cuMemCreate(HOST) warm driver pool either: 9 GiB streamed layers > 6 GiB cgroup_available -> reject.
    {
      Engine es;
      std::string err;
      auto eo = make_nvfp4_opts(4096, false, /*pageable_layers=*/true);
      g_pinned_only_offload = true;  // dense layers report offload_pinned_bytes (cudaHostAlloc), 0 pageable
      g_oom_always = true;
      const bool loaded = es.load(model, eo, &err);
      check(!loaded && int(g_used_layers) - 1 != 2,
            "Linux 7.0 warm driver pool: streamed dense layers (cudaHostAlloc) 9 GiB rejected by cgroup_available: " +
                err);
    }

    // Host K/V, --kv-ram 0, reserve_session, and PrefixCache SnapshotStore under the same Linux 7.0 warm pool:
    // mapped K/V (cuMemCreate(HOST)) may use the warm pool (~24 GiB), while pageable_kv=on, --kv-ram 0, unmapped
    // session host bytes, and SnapshotStore (HostBuffer) must all stay within cgroup_available (~6 GiB).
    auto make_host_kv_opts = [&](int ctx, const char* backend_opts, int64_t kv_ram) {
      reset_hooks();
      g_est_runtime = g_strata = true;
      g_expert_caps = g_layer_caps = g_mapped_experts = g_pinned_only_offload = false;
      g_target_bytes = 2ull << 30;
      g_ws_per_row = 256ull << 10;
      g_kv_row_bytes = g_seq_per_ctx_bytes = 512ull << 10;  // 24K ctx = 12 GiB host KV; 4K ctx = 2 GiB
      g_seq_fixed_bytes = g_est_session = 64ull << 20;
      g_total_vram = 16ull << 30;
      g_free_vram = reserve + (4ull << 30);  // fits 2 GiB weights + fixed + ws; forces host K/V for large ctx
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = ctx;
      eo.ctx_given = true;
      eo.kv_method = "exact";
      eo.kv_ram = kv_ram;
      eo.backend_options = backend_opts ? backend_opts : "";
      eo.speculative = false;
      eo.drafter = "none";
      eo.plan_switch = "off";
      return eo;
    };

    // pageable_kv=on: backend reports host_mapped == 0 in flyx_seq_size, so core bounds host K/V by
    // host_pageable_budget (~6 GiB) without inspecting backend options: 12 GiB host-KV context is refused,
    // while a short 4K context loads with host_pageable_room() <= 6 GiB and refuses 10 GiB unmapped sessions.
    {
      Engine e_pg_fail;
      std::string err;
      const bool ok_12g = e_pg_fail.load(model, make_host_kv_opts(24576, "pageable_kv=on", -1), &err);
      check(!ok_12g, "Linux 7.0 warm pool: pageable_kv=on refuses 12 GiB host-KV (capped at 6 GiB pageable): " + err);

      Engine e_pg_ok;
      err.clear();
      const bool ok_4k = e_pg_ok.load(model, make_host_kv_opts(4096, "pageable_kv=on", -1), &err);
      check(ok_4k && e_pg_ok.host_pageable_room() <= (6ull << 30),
            "Linux 7.0 warm pool: pageable_kv=on bounds host_pageable_room <= 6 GiB (pg=" +
                std::to_string(e_pg_ok.host_pageable_room() >> 20) + " MiB): " + err);
      if (ok_4k) {
        plan::SessionPlan big_pg = e_pg_ok.full_session();
        big_pg.size.device = 0;
        big_pg.size.host = 10ull << 30;
        big_pg.size.host_mapped = 0;
        Lease g0, h0, p0;
        std::string rerr;
        check(!e_pg_ok.reserve_session(big_pg, &g0, &h0, &p0, &rerr),
              "Linux 7.0 warm pool: pageable_kv=on refuses 10 GiB unmapped session via host_mapped=0");
      }
    }

    // --kv-ram 0: host_room and host_pageable_room must both stay within cgroup_available (<= 6 GiB), not warm pool.
    {
      Engine e_zero;
      std::string err;
      const bool ok = e_zero.load(model, make_host_kv_opts(2048, "", 0), &err);
      check(ok && e_zero.host_room() <= (6ull << 30) && e_zero.host_pageable_room() <= (6ull << 30),
            "Linux 7.0 warm pool: --kv-ram 0 caps host_room & host_pageable_room at <= 6 GiB (room=" +
                std::to_string(e_zero.host_room() >> 20) + " MiB): " + err);
    }

    // Default mapped K/V (--kv-ram auto): host_room() uses warm pool (> 16 GiB) so 12 GiB mapped host-KV loads,
    // while host_pageable_room() stays <= 6 GiB; reserve_session rejects 10 GiB unmapped (checkpoints/HostBuffer)
    // while accepting 10 GiB mapped; PrefixCache caps SnapshotStore budget at <= host_pageable_room().
    {
      Engine e_map;
      std::string err;
      const bool ok = e_map.load(model, make_host_kv_opts(24576, "", -1), &err);
      check(ok && e_map.host_room() > (16ull << 30) && e_map.host_pageable_room() <= (6ull << 30),
            "Linux 7.0 warm pool: mapped K/V loads 12 GiB with host_room>16 GiB & host_pageable_room<=6 GiB (room=" +
                std::to_string(e_map.host_room() >> 20) + " MiB, pg=" +
                std::to_string(e_map.host_pageable_room() >> 20) + " MiB): " + err);
      if (ok) {
        plan::SessionPlan unmapped_plan = e_map.full_session();
        unmapped_plan.size.device = 0;
        unmapped_plan.size.host = 10ull << 30;
        unmapped_plan.size.host_mapped = 0;
        Lease g1, h1, p1;
        std::string rerr;
        check(!e_map.reserve_session(unmapped_plan, &g1, &h1, &p1, &rerr),
              "Linux 7.0 warm pool: reserve_session rejects 10 GiB unmapped host plan (> 6 GiB pageable)");

        plan::SessionPlan mapped_plan = e_map.full_session();
        mapped_plan.size.device = 0;
        mapped_plan.size.host = 10ull << 30;
        mapped_plan.size.host_mapped = 10ull << 30;
        Lease g2, h2, p2;
        rerr.clear();
        const bool ok_map = e_map.reserve_session(mapped_plan, &g2, &h2, &p2, &rerr);
        check(ok_map, "Linux 7.0 warm pool: reserve_session accepts 10 GiB mapped host plan (<= 24 GiB pool): " + rerr);
        if (ok_map) {
          e_map.release_mapped(mapped_plan.size.host_mapped);
          p2 = {};
          g2 = {};
          h2 = {};
        }

        SnapshotStore store(20ull << 30);
        PrefixCache cache(&e_map, 2, &store);
        PrefixCache::Choice ch{};
        plan::SessionPlan small_plan = e_map.plan_for_capacity(128);
        std::string aerr;
        Session* s = cache.acquire(small_plan, {1, 2, 3, 4}, {}, &ch, &aerr);
        check(s != nullptr && store.budget() <= e_map.host_pageable_room(),
              "Linux 7.0 warm pool: PrefixCache caps SnapshotStore budget at <= host_pageable_room (store=" +
                  std::to_string(store.budget() >> 20) + " MiB, pg=" +
                  std::to_string(e_map.host_pageable_room() >> 20) + " MiB): " + aerr);
      }
    }
  }
}

void test_layer_major_tail(const std::string& model, flyx_backend_api& delegated) {
  reset_hooks();
  const auto saved = delegated.prefill_rows_like;
  delegated.prefill_rows_like = [](flyx_bmodel*, int32_t rows, int32_t) { return 2 * rows; };
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.prefill_chunk = 256;
  eo.max_ctx = 1024;
  eo.ctx_given = true;
  eo.speculative = false;
  Engine e;
  std::string err;
  const bool loaded = e.load(model, eo, &err);
  delegated.prefill_rows_like = saved;
  check(loaded && e.prefill_chunk() == 512, "the layer-major pass widens from 256 to 512 rows: " + err);
  g_pass_rows.clear();
  if (loaded) tokens(e, 257);
  check(g_pass_rows == std::vector<int>({256, 1}),
        "a 257-token layer-major prompt keeps the one-row tail on the rounds' arithmetic");
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void test_graph_room_and_open_options(const std::string& model) {
  auto setup = [](uint64_t graph_room) {
    reset_hooks();
    g_total_vram = 16ull << 30;
    g_expert_caps = true;
    g_mapped_experts = true;
    g_model_experts = 8;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 128ull << 20;
    g_session_bytes = 256ull << 20;
    g_ws_per_row = 128ull << 10;  // 256 rows = 32 MiB
    g_est_runtime = true;
    g_est_graph_room = graph_room;
    // All 8 experts + session + 256-row prefill + 64 MiB slack fit without graph_room,
    // while graph_room = 160 MiB exceeds slack and forces 1 fewer resident expert on the first open.
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                  g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
  };
  auto opts = []() {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.kv_method = "exact";
    eo.kv_ram = int64_t(4ull << 30);
    eo.speculative = false;
    eo.plan_switch = "off";
    return eo;
  };
  std::string err;
  {  // Without graph_room_bytes: all 8 experts stay resident in 1 open.
    setup(0);
    Engine e;
    const bool loaded = e.load(model, opts(), &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    check(loaded && kept == 8 && g_open_calls == 1,
          "graph_room_bytes=0 keeps all 8 experts in one open (kept " + std::to_string(kept) + ", opens " +
              std::to_string(g_open_calls) + "): " + err);
  }
  {  // With graph_room_bytes=160 MiB on primary shape_runtime() path: offloads 1 expert on open #1.
    setup(160ull << 20);
    Engine e;
    const bool loaded = e.load(model, opts(), &err);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    check(loaded && kept == 7 && g_open_calls == 1,
          "graph_room_bytes=160 MiB reduces resident experts to 7 on first open (kept " + std::to_string(kept) +
              ", opens " + std::to_string(g_open_calls) + "): " + err);
  }
  {  // api_->open() receives effective device_reserve (honoring --vram-reserve) and prefill_rows (honoring --prefill-chunk).
    setup(0);
    g_free_vram += 1ull << 30;
    EngineOptions eo = opts();
    eo.vram_reserve = int64_t(1024ull << 20);
    eo.prefill_chunk = 128;
    Engine e;
    const bool loaded = e.load(model, eo, &err);
    const uint64_t want_reserve =
        plan::effective_device_reserve(g_total_vram, os::gpu_memory_paged(), eo.vram_reserve, g_reserve_floor);
    check(loaded && g_seen_device_reserve == want_reserve && g_seen_device_reserve_set == 1 &&
              g_seen_prefill_rows == 128 && g_seen_lookup_plans == -1 && g_seen_round_fixed_width == 0 &&
              g_seen_round_adaptive_off == 0,
          "api_->open() receives effective device_reserve (" + std::to_string(g_seen_device_reserve >> 20) +
              " MiB vs " + std::to_string(want_reserve >> 20) + " MiB), set=" +
              std::to_string(g_seen_device_reserve_set) + ", prefill_rows (" + std::to_string(g_seen_prefill_rows) +
              "), lookup_plans=" + std::to_string(g_seen_lookup_plans) +
              ", fixed_w=" + std::to_string(g_seen_round_fixed_width) +
              ", adapt_off=" + std::to_string(g_seen_round_adaptive_off) + ": " + err);
  }
  {  // M6: explicit --vram-reserve 0 on a zero-floor backend forwards device_reserve=0 with device_reserve_set=1.
    setup(0);
    g_reserve_floor = 0;
    g_free_vram += 1ull << 30;
    EngineOptions eo = opts();
    eo.vram_reserve = 0;
    Engine e;
    const bool loaded = e.load(model, eo, &err);
    check(loaded && g_seen_device_reserve == 0 && g_seen_device_reserve_set == 1,
          "m6 explicit vram_reserve=0 on zero-floor backend forwards device_reserve=0 with device_reserve_set=1 "
          "(reserve=" +
              std::to_string(g_seen_device_reserve) + ", set=" + std::to_string(g_seen_device_reserve_set) + "): " +
              err);
  }
  {  // M5: --width 1 --no-adaptive --no-lookup forwards fixed_width=1, adaptive_off=1, lookup_plans=-1; --width 0 -> -1.
    setup(0);
    g_free_vram += 1ull << 30;
    EngineOptions eo = opts();
    eo.speculative = true;
    eo.drafter = "mtp";
    eo.width = 1;
    eo.adaptive = false;
    eo.lookup = false;
    Engine e;
    const bool loaded = e.load(model, eo, &err);
    check(loaded && g_seen_round_fixed_width == 1 && g_seen_round_adaptive_off == 1 && g_seen_lookup_plans == -1 &&
              g_seen_lookup_wide_plans == 0,
          "m5 --width 1 --no-adaptive --no-lookup forwards round_fixed_width=1, adaptive_off=1, lookup_plans=-1, wide=0: " +
              err);
    const auto& rd0 = g_seen_round_drafters[0];
    check(g_seen_n_round_drafters == 1 && rd0.block_kind == FLYX_BLOCK_MTP && rd0.n_widths == 5 &&
              rd0.widths[0] == 1 && rd0.widths[1] == 3 && rd0.widths[2] == 5 && rd0.widths[3] == 7 &&
              rd0.widths[4] == 15 && rd0.adaptive_checkpoints == 5 && rd0.adaptive_max_width == 15 &&
              rd0.n_tree_widths == 0,
          "m5 forwards MTP planned width ladder {1,3,5,7,15} and 5 adaptive checkpoints via round_drafters (n=" +
              std::to_string(g_seen_n_round_drafters) + ", kind=" + std::to_string(rd0.block_kind) + ", nw=" +
              std::to_string(rd0.n_widths) + ", max_w=" + std::to_string(rd0.widths[4]) + ", cps=" +
              std::to_string(rd0.adaptive_checkpoints) + ")");
    setup(0);
    g_free_vram += 1ull << 30;
    eo.drafter = "dflash2";
    eo.width = 0;
    eo.adaptive = true;
    eo.lookup = true;
    Engine e0;
    const bool loaded0 = e0.load(model, eo, &err);
    const auto& rdf = g_seen_round_drafters[0];
    check(loaded0 && g_seen_round_fixed_width == -1 && g_seen_round_adaptive_off == 0 && g_seen_lookup_plans == 3 &&
              g_seen_lookup_wide_plans == 3 && g_seen_n_round_drafters == 1 && rdf.block_kind == FLYX_BLOCK_DFLASH2 &&
              rdf.n_widths >= 2 && rdf.adaptive_checkpoints == 0 && rdf.adaptive_max_width == 0 &&
              rdf.n_tree_widths == 0,
          "m5 --width 0 forwards round_fixed_width=-1, lookup_plans=3, lookup_wide_plans=3, and dense DFlash2 plan (n=" +
              std::to_string(g_seen_n_round_drafters) + ", kind=" + std::to_string(rdf.block_kind) + ", nw=" +
              std::to_string(rdf.n_widths) + ", cps=" + std::to_string(rdf.adaptive_checkpoints) + "): " + err);
    // H2: draft_trees in auto width mode forwards tree_widths {9, 11, 15} in round_drafters.
    setup(0);
    g_free_vram += 1ull << 30;
    eo.drafter = "dflash2";
    eo.width = -1;
    eo.draft_trees = true;
    eo.draft_trees_given = true;
    eo.lookup = true;
    Engine et;
    const bool loaded_t = et.load(model, eo, &err);
    const auto& rdt = g_seen_round_drafters[0];
    check(loaded_t && g_seen_n_round_drafters == 1 && rdt.block_kind == FLYX_BLOCK_DFLASH2 && rdt.n_tree_widths == 3 &&
              rdt.tree_widths[0] == 9 && rdt.tree_widths[1] == 11 && rdt.tree_widths[2] == 15,
          "H2 draft_trees forwards DFlash2 tree_widths {9,11,15} via round_drafters (nt=" +
              std::to_string(rdt.n_tree_widths) + "): " + err);
    // Implicit default draft_trees on initial fit (DeepSpec DSpark -> n_tree_widths=3) and across recommended
    // candidate switches (tiny_gguf.gguf + tiny_draft_eagle4.flyx: EAGLE-4 [n_tree_widths=1] <-> MTP [0]).
    {
      const auto assets_dir = std::filesystem::path(model).parent_path();
      const auto tiny_qwen3 = assets_dir / "tiny_qwen3.flyx";
      const auto tiny_dspark_qwen3 = assets_dir / "tiny_dspark_qwen3.flyx";
      check(std::filesystem::exists(tiny_qwen3) && std::filesystem::exists(tiny_dspark_qwen3),
            "default draft_trees DeepSpec DSpark fixtures exist");
      // (a) Direct first-fit check on DeepSpec DSpark (pure-attention Qwen3) with implicit default draft_trees.
      {
        setup(0);
        g_free_vram += 1ull << 30;
        EngineOptions eo_ds = opts();
        eo_ds.speculative = true;
        eo_ds.drafter = "dspark";
        eo_ds.drafter_files = {tiny_dspark_qwen3.string()};
        eo_ds.draft_trees = false;
        eo_ds.draft_trees_given = false;
        eo_ds.width = -1;
        eo_ds.lookup = false;
        Engine eds;
        std::string derr;
        const bool ok_ds = eds.load(tiny_qwen3.string(), eo_ds, &derr);
        const bool first_has_3 = !g_est_drafter_tree_counts.empty() &&
                                 (g_est_drafter_tree_counts.front().first == FLYX_BLOCK_DFLASH2 ||
                                  g_est_drafter_tree_counts.front().first == FLYX_BLOCK_DSPARK) &&
                                 g_est_drafter_tree_counts.front().second == 3;
        check(ok_ds && first_has_3,
              "default draft_trees: DeepSpec DSpark prices 3 tree widths on very first estimate_load (n=" +
                  std::to_string(g_est_drafter_tree_counts.size()) + ", first_nt=" +
                  std::to_string(g_est_drafter_tree_counts.empty() ? -1 : g_est_drafter_tree_counts.front().second) +
                  "): " + derr);
      }
      // (b) Recommended candidate switches across differing draft_trees_by_default() values (EAGLE-4 <-> MTP).
      const auto tiny_gguf = assets_dir / "tiny_gguf.gguf";
      const auto eagle4_draft = assets_dir / "tiny_draft_eagle4.flyx";
      check(std::filesystem::exists(tiny_gguf) && std::filesystem::exists(eagle4_draft),
            "default draft_trees GGUF + EAGLE-4 fixtures exist");
      const auto tmp = std::filesystem::temp_directory_path();
      const std::string pid = std::to_string(os::process_id());
      const std::string packed_e4_mtp = (tmp / ("flyx_m4_e4_mtp_" + pid + ".flyx")).string();
      const std::string packed_mtp_e4 = (tmp / ("flyx_m4_mtp_e4_" + pid + ".flyx")).string();
      struct TmpCleanup {
        std::string a, b;
        ~TmpCleanup() {
          std::error_code ec;
          std::filesystem::remove(a, ec);
          std::filesystem::remove(b, ec);
        }
      } cleanup{packed_e4_mtp, packed_mtp_e4};
      std::string werr;
      ModelFile mf;
      const bool ok_pack =
          mf.open(tiny_gguf.string(), &werr) &&
          mf.add(eagle4_draft.string(), &werr, {}, ModelFile::CompanionRole::Drafter) &&
          modelfile::write_packed(mf, {{"recommended", {{"drafter", {"eagle4", "mtp"}}}}}, packed_e4_mtp, &werr) &&
          modelfile::write_packed(mf, {{"recommended", {{"drafter", {"mtp", "eagle4"}}}}}, packed_mtp_e4, &werr);
      check(ok_pack, "default draft_trees GGUF+EAGLE-4 fixture pack: " + werr);

      auto verify_switch = [&](const std::string& file, uint64_t e4_bytes, uint64_t mtp_bytes,
                               const char* expect_winner, const char* label) {
        reset_hooks();
        g_total_vram = 16ull << 30;
        g_target_bytes = 2ull << 30;
        g_eagle4_bytes = e4_bytes;
        g_mtp_bytes = mtp_bytes;
        g_est_runtime = true;
        g_gpu_only_kv = true;
        g_seq_fixed_bytes = 64ull << 20;
        g_seq_per_ctx_bytes = 256ull << 10;  // 256 KiB/tok -> 4096 tok = 1 GiB
        g_ws_fixed = 0;
        g_ws_per_row = 128ull << 10;
        g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes +
                      std::min(e4_bytes, mtp_bytes) + g_seq_fixed_bytes + 4096ull * g_seq_per_ctx_bytes +
                      256ull * g_ws_per_row + (128ull << 20);
        EngineOptions eo_sw = opts();
        eo_sw.speculative = true;
        eo_sw.max_ctx = 4096;
        eo_sw.drafter = "";
        eo_sw.draft_trees = false;
        eo_sw.draft_trees_given = false;
        eo_sw.width = -1;
        eo_sw.lookup = false;
        Engine esw;
        std::string serr;
        const bool ok = esw.load(file, eo_sw, &serr);
        int e4_seen = 0, mtp_seen = 0;
        bool e4_all_trees = true, mtp_all_zero = true;
        for (const auto& [kind, nt] : g_est_drafter_tree_counts) {
          if (kind == FLYX_BLOCK_EAGLE4) {
            ++e4_seen;
            if (nt != 1) e4_all_trees = false;
          } else if (kind == FLYX_BLOCK_MTP) {
            ++mtp_seen;
            if (nt != 0) mtp_all_zero = false;
          }
        }
        check(ok && std::string_view(esw.drafter()) == expect_winner && e4_seen > 0 && mtp_seen > 0 &&
                  e4_all_trees && mtp_all_zero,
              std::string(label) + " (winner=" + esw.drafter() + ", e4_seen=" + std::to_string(e4_seen) +
                  ", mtp_seen=" + std::to_string(mtp_seen) + ", e4_trees=" + std::to_string(e4_all_trees) +
                  ", mtp_zero=" + std::to_string(mtp_all_zero) + "): " + serr);
      };
      // First candidate EAGLE-4 (implicit default tree on very first estimate_load) -> switches to MTP (no stale trees).
      verify_switch(packed_e4_mtp, 900ull << 20, 256ull << 20, "mtp",
                    "default draft_trees: [eagle4->mtp] prices EAGLE-4 tree on first fit and clears for MTP");
      // First candidate MTP (no trees) -> switches to EAGLE-4 (resolves default tree on EAGLE-4's first fit).
      verify_switch(packed_mtp_e4, 256ull << 20, 900ull << 20, "eagle4",
                    "default draft_trees: [mtp->eagle4] resolves EAGLE-4 default tree on candidate refit");

      // M1: with automatic width (-1) and an auto-selected drafter on an offloaded model, estimate_reclaimed_plain must
      // build base_oo from make_open_options(target_m): plain target gets round_rows=1 and n_round_drafters=0, while
      // the same-descriptor lookup-off trial keeps drafted round_rows (> 1) and n_round_drafters=1.
      setup(0);
      g_layer_caps = true;
      g_est_runtime = true;
      g_est_graph_room = 64ull << 20;
      g_est_lookup_graph_bytes = 16ull << 20;
      g_free_vram = (2ull << 30) + 5 * (128ull << 20) + (900ull << 20);
      g_round_delay_us_fn = [](int drafter_kind, int width, bool /*is_adaptive*/) -> int {
        if (drafter_kind == FLYX_BLOCK_MTP) return 100;
        if (width > 0) return 200000;
        return 3000;
      };
      EngineOptions eo_m1 = opts();
      eo_m1.speculative = true;
      eo_m1.drafter = "";
      eo_m1.width = -1;
      eo_m1.lookup = true;
      eo_m1.gpu_layers = 4;
      {
        Engine em1;
        const bool loaded_m1 = em1.load(packed_mtp_e4, eo_m1, &err);
        check(loaded_m1 && g_est_plain_reclaim_calls > 0 && g_est_plain_reclaim_round_rows == 1 &&
                  g_est_plain_reclaim_drafters == 0 && g_est_plain_reclaim_all_match &&
                  g_est_same_model_nolookup_calls > 0 && g_est_same_model_nolookup_same_desc &&
                  g_est_same_model_nolookup_drafters == 1 && g_active_open_round_rows > 1 &&
                  g_est_same_model_nolookup_round_rows == g_active_open_round_rows &&
                  std::string_view(em1.drafter()) == "mtp" && em1.lookup_widths().empty(),
              "M1 estimate_reclaimed_plain recomputes round_rows from target_m (plain_calls=" +
                  std::to_string(g_est_plain_reclaim_calls) + ", plain_rr=" +
                  std::to_string(g_est_plain_reclaim_round_rows) + ", plain_d=" +
                  std::to_string(g_est_plain_reclaim_drafters) + ", plain_all=" +
                  std::to_string(g_est_plain_reclaim_all_match) + ", sm_calls=" +
                  std::to_string(g_est_same_model_nolookup_calls) + ", sm_rr=" +
                  std::to_string(g_est_same_model_nolookup_round_rows) + ", open_rr=" +
                  std::to_string(g_active_open_round_rows) + ", drafter=" + std::string(em1.drafter()) + "): " + err);
      }
    }
    // H2: same-model lookup candidate evaluation on a drafted offloaded model retains n_round_drafters and drafted
    // round_rows, while plain-target reclaim evaluation receives round_rows=1 and n_round_drafters=0.
    setup(0);
    g_layer_caps = true;
    g_est_runtime = true;
    g_est_graph_room = 64ull << 20;
    g_est_lookup_graph_bytes = 16ull << 20;
    g_free_vram = (2ull << 30) + 5 * (128ull << 20) + (900ull << 20);
    g_round_delay_us_fn = [](int drafter_kind, int width, bool /*is_adaptive*/) -> int {
      if (drafter_kind == FLYX_BLOCK_MTP) return 100;
      if (width > 0) return 50000;
      return 300;
    };
    EngineOptions eo_sm = opts();
    eo_sm.speculative = true;
    eo_sm.drafter = "mtp";
    eo_sm.width = -1;
    eo_sm.lookup = true;
    eo_sm.gpu_layers = 4;
    {
      Engine esm;
      const bool loaded_sm = esm.load(model, eo_sm, &err);
      check(loaded_sm && g_est_plain_reclaim_calls > 0 && g_est_plain_reclaim_round_rows == 1 &&
                g_est_plain_reclaim_drafters == 0 && g_est_plain_reclaim_all_match &&
                g_est_same_model_nolookup_calls > 0 && g_est_same_model_nolookup_same_desc &&
                g_est_same_model_nolookup_drafters == 1 && g_active_open_round_rows > 1 &&
                g_est_same_model_nolookup_round_rows == g_active_open_round_rows &&
                std::string_view(esm.drafter()) == "mtp" && esm.lookup_widths().empty(),
            "H2 same-model lookup evaluation on drafted offloaded model observes lookup-off estimate with "
            "n_round_drafters=1 and drafted round_rows (plain_calls=" +
                std::to_string(g_est_plain_reclaim_calls) + ", plain_rr=" +
                std::to_string(g_est_plain_reclaim_round_rows) + ", calls=" +
                std::to_string(g_est_same_model_nolookup_calls) + ", same_desc=" +
                std::to_string(g_est_same_model_nolookup_same_desc) + ", drafters=" +
                std::to_string(g_est_same_model_nolookup_drafters) + ", est_rr=" +
                std::to_string(g_est_same_model_nolookup_round_rows) + ", open_rr=" +
                std::to_string(g_active_open_round_rows) + ", drafter=" + std::string(esm.drafter()) +
                ", n_lw=" + std::to_string(esm.lookup_widths().size()) + "): " + err);
    }
    setup(0);
    g_free_vram += 1ull << 30;
    EngineOptions eo_plain = opts();
    eo_plain.speculative = false;
    Engine ep;
    const bool loaded_p = ep.load(model, eo_plain, &err);
    check(loaded_p && g_seen_n_round_drafters == 0 && g_seen_lookup_wide_plans == 0,
          "m5 speculative=false forwards n_round_drafters=0 and lookup_wide_plans=0 (got " +
              std::to_string(g_seen_n_round_drafters) + "): " + err);
  }
  {  // Dense-layer OOM when session_extra (0) < extra (120 MiB) <= graph_room_bytes (160 MiB):
     // external allocation during open #1 causes session OOM (352 MiB < 376 MiB) while measured extra (120 MiB) is
     // already covered by graph_room_bytes (160 MiB). Must NOT trigger refit; goes straight to measure_shortfall.
    reset_hooks();
    g_total_vram = 16ull << 30;
    g_layer_caps = true;
    g_model_experts = 8;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 128ull << 20;
    g_est_runtime = true;
    g_est_session = 256ull << 20;
    g_session_bytes = 376ull << 20;           // extra = 120 MiB <= graph_room_bytes = 160 MiB
    g_est_graph_room = 160ull << 20;
    g_external_alloc_on_open = 64ull << 20;   // drops free by 64 MiB on open #1 -> 352 MiB < 376 MiB -> session OOM
    g_ws_per_row = 128ull << 10;              // 256 rows = 32 MiB
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                  g_est_session + g_est_graph_room + 256 * g_ws_per_row;
    static bool saw_refit = false;
    saw_refit = false;
    struct LogGuard {
      LogGuard() {
        log::set_sink([](log::Level, std::string_view msg) {
          if (msg.find("the fit again with it") != std::string_view::npos) saw_refit = true;
        });
      }
      ~LogGuard() { log::set_sink(nullptr); }
    } lg;
    Engine e;
    err.clear();
    const bool loaded = e.load(model, opts(), &err);
    const int kept = g_used_layers ? int(g_used_layers) - 1 : g_model_experts;
    check(loaded && kept == 7 && g_open_calls == 2 && !saw_refit,
          "session OOM with extra <= graph_room_bytes skips futile refit and lowers layers via shortfall (kept " +
              std::to_string(kept) + ", opens " + std::to_string(g_open_calls) +
              ", refit=" + std::to_string(saw_refit) + "): " + err);
  }
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void test_offload_drafter_policy(const std::string& model, flyx_backend_api* delegated) {
  // 1) Pure unit tests for tree_depth() and evaluate_offload_drafter():
  //    noise-margin hysteresis, empirical & fallback tree depth pricing, and multi-drafter independence.
  {
    const int32_t chain3[3] = {-1, 0, 1};
    const int32_t bush_d2[5] = {-1, -1, 0, 0, 1};
    const int32_t tree_15_d3[15] = {-1, -1, -1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8};
    check(spec::tree_depth(chain3, 3) == 3 && spec::tree_depth(bush_d2, 5) == 2 &&
              spec::tree_depth(tree_15_d3, 15) == 3 && spec::tree_depth(nullptr, 0) == 0,
          "tree_depth computes max root-to-leaf depth");
  }
  {
    // Borderline timing within Student-t margin must NOT flip (hysteresis); clear regression beyond margin DOES drop.
    spec::OffloadAcceptStats st;
    st.chain_accepted = {15};
    st.chain_trials = {30};  // Jeffreys p = 15.5/31 = 0.5 -> w=1 E[T]=1.5, w=3 E[T]=1.875
    const std::vector<int> widths = {0, 1, 3};
    const std::vector<int> drafters = {-1, 0, 0};
    const std::vector<bool> trees = {false, false, false};
    const std::vector<int> trunks = {0, 0, 0};
    const std::vector<bool> timed = {true, true, true};
    // plain = 10.0 ms (SE 0.3).
    // w=1: ms = 15.6 -> ms/tok = 10.4 (excess 0.4 < Student-t margin) -> KEPT.
    // w=3: ms = 28.0 -> ms/tok = 14.93 (excess 4.93 > 2.132 * sigma ~ 3.75) -> DROPPED.
    const std::vector<double> ms = {10.0, 15.6, 28.0};
    const std::vector<double> se = {0.3, 0.4, 0.3};
    const auto ev = spec::evaluate_offload_drafter(widths, drafters, trees, trunks, ms, se, timed, 0, 10.0, 1, st);
    check(ev.keep_round[0] && ev.keep_round[1] && !ev.keep_round[2] && ev.drafters_beating_reclaimed == 1 &&
              ev.widest_kept_per_drafter[0] == 1 && ev.dropped_any,
          "evaluate_offload_drafter: Student-t hysteresis keeps borderline w=1 and drops clearly slower w=3");
  }
  {
    // Sample-size-derived Student-t critical multiplier: decreases with reps and exceeds z_0.95 = 1.645.
    // At kOffloadTimingReps = 5 (df = 4, t_crit = 2.132), a 1.5-sigma excess is kept while a 2.5-sigma excess is dropped.
    check(spec::offload_t_crit(3) > spec::offload_t_crit(5) && spec::offload_t_crit(5) > spec::offload_t_crit(20) &&
              spec::offload_t_crit(20) > 1.645 && spec::offload_t_crit(5) > 2.1 && spec::offload_t_crit(5) < 2.2,
          "offload_t_crit decreases monotonically with sample count and matches one-sided 95% Student-t");
    spec::OffloadAcceptStats st;
    st.chain_accepted = {100000};
    st.chain_trials = {200000};  // E[T] = 1.5 with negligible acceptance SE
    const std::vector<int> widths = {0, 1, 1};
    const std::vector<int> drafters = {-1, 0, 0};
    const std::vector<bool> trees = {false, false, false};
    const std::vector<int> trunks = {0, 0, 0};
    const std::vector<bool> timed = {true, true, true};
    // plain = 10.0 (SE 0). Round 1: ms/tok = 10.6 (SE 0.4 -> 1.5 sigma < 2.132 -> KEPT).
    // Round 2: ms/tok = 11.0 (SE 0.4 -> 2.5 sigma > 2.132 -> DROPPED).
    const std::vector<double> ms = {10.0, 15.9, 16.5};
    const std::vector<double> se = {0.0, 0.6, 0.6};
    const auto ev = spec::evaluate_offload_drafter(widths, drafters, trees, trunks, ms, se, timed, 0, 10.0, 1, st,
                                                   spec::kOffloadTimingReps);
    check(ev.keep_round[1] && !ev.keep_round[2],
          "evaluate_offload_drafter: Student-t margin at reps=5 keeps 1.5-sigma excess and drops 2.5-sigma excess");
    const double e3 = 1.0 + 0.75 * 3.0;  // RoundChooser narrow model: 1 + 0.75 * w = 3.25
    const auto lev_keep = spec::evaluate_offload_lookup({3}, {10.6 * e3}, {0.4 * e3}, {true}, 10.0, 0.0, true, 10.0,
                                                        {}, 0.10, spec::kOffloadTimingReps);
    const auto lev_drop = spec::evaluate_offload_lookup({3}, {11.0 * e3}, {0.4 * e3}, {true}, 10.0, 0.0, true, 10.0,
                                                        {}, 0.10, spec::kOffloadTimingReps);
    const auto lev_small_n = spec::evaluate_offload_lookup({3}, {11.0 * e3}, {0.4 * e3}, {true}, 10.0, 0.0, true, 10.0,
                                                           {}, 0.10, 3);
    check(lev_keep.keep_any && !lev_drop.keep_any && lev_small_n.keep_any,
          "evaluate_offload_lookup: Student-t margin at reps=5 keeps 1.5-sigma and drops 2.5-sigma (kept at reps=3)");
  }
  {
    // Tree plans:
    // - Sampled tree (round 1): uses empirical tokens/round (2.0), NOT linear chain sum over 15 nodes.
    // - Unsampled tree (round 2, width 15, trunk/depth 2): falls back to depth 2 (E[T] = 1 + 0.5 + 0.25 = 1.75),
    //   NOT linear chain sum over 15 nodes (which would falsely make 22 ms look faster than 10 ms plain!).
    spec::OffloadAcceptStats st;
    st.chain_accepted = {40};
    st.chain_trials = {50};  // p ~ 0.8 (linear sum over 15 nodes would be ~4.82 -> 22/4.82 = 4.6 ms/tok!)
    st.round_tok_sum = {0.0, 24.0, 0.0};
    st.round_tok_sq_sum = {0.0, 48.0, 0.0};  // 12 samples of exactly 2.0 tokens -> mean 2.0, SE 0.0
    st.round_samples = {0, 12, 0};
    st.tree_depth = {0, 3, 2};  // depth 2 at p=0.8 -> E[T] = 1 + 0.8 + 0.64 = 2.44 -> 26 / 2.44 = 10.66 ms/tok
    const std::vector<int> widths = {0, 15, 15};
    const std::vector<int> drafters = {-1, 0, 0};
    const std::vector<bool> trees = {false, true, true};
    const std::vector<int> trunks = {0, 3, 2};
    const std::vector<double> ms = {10.0, 24.0, 32.0};
    const std::vector<double> se = {0.1, 0.1, 0.1};
    const std::vector<bool> timed = {true, true, true};
    const auto ev = spec::evaluate_offload_drafter(widths, drafters, trees, trunks, ms, se, timed, 0, 10.0, 1, st);
    check(!ev.keep_round[1] && !ev.keep_round[2] && ev.drafters_beating_reclaimed == 0,
          "evaluate_offload_drafter: tree rounds use empirical tokens / tree depth, never linear node-count sum");
    // Now make round 1 empirically fast (3.0 tok/round at 24 ms -> 8.0 ms/tok < 10.0 ms plain).
    st.round_tok_sum[1] = 36.0;
    st.round_tok_sq_sum[1] = 108.0;
    const auto ev_fast = spec::evaluate_offload_drafter(widths, drafters, trees, trunks, ms, se, timed, 0, 10.0, 1, st);
    check(ev_fast.keep_round[1] && !ev_fast.keep_round[2] && ev_fast.drafters_beating_reclaimed == 1,
          "evaluate_offload_drafter: empirically fast tree round is kept while slow unsampled tree is dropped");
  }
  {
    // Multi-drafter independence: drafter 0 fast, drafter 1 slow (including drafter 1's width-0 warm-up round!).
    spec::OffloadAcceptStats st;
    st.chain_accepted = {40, 2};
    st.chain_trials = {50, 50};
    const std::vector<int> widths = {0, 3, 0, 3};
    const std::vector<int> drafters = {-1, 0, 1, 1};
    const std::vector<bool> trees = {false, false, false, false};
    const std::vector<int> trunks = {0, 0, 0, 0};
    const std::vector<double> ms = {10.0, 12.0, 11.0, 25.0};
    const std::vector<double> se = {0.1, 0.1, 0.1, 0.1};
    const std::vector<bool> timed = {true, true, true, true};
    const auto ev = spec::evaluate_offload_drafter(widths, drafters, trees, trunks, ms, se, timed, 0, 10.0, 2, st);
    check(ev.keep_round[0] && ev.keep_round[1] && !ev.keep_round[2] && !ev.keep_round[3] &&
              ev.drafters_beating_reclaimed == 1 && ev.widest_kept_per_drafter[0] == 3 &&
              ev.widest_kept_per_drafter[1] == 0,
          "evaluate_offload_drafter: evaluates drafters independently and drops slow drafter's warm-up round");
  }

  // Reference plain greedy tokens for Gate 4 verification across all end-to-end tests below.
  const auto assets = std::filesystem::path(model).parent_path();
  const std::string tiny_base = (assets / "tiny_gguf.gguf").string();
  const std::string tiny_draft = (assets / "tiny_draft_q8.gguf").string();
  auto base_opts = []() {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.kv_method = "exact";
    eo.kv_ram = int64_t(4ull << 30);
    eo.speculative = true;
    eo.lookup = false;
    eo.plan_switch = "off";
    return eo;
  };
  std::vector<int32_t> plain_ref_tokens;
  {
    reset_hooks();
    g_total_vram = 16ull << 30;
    g_free_vram = 15ull << 30;
    EngineOptions eo = base_opts();
    eo.speculative = false;
    eo.drafter = "none";
    Engine e;
    std::string err;
    check(e.load(tiny_base, eo, &err), "offload drafter policy: plain reference load: " + err);
    plain_ref_tokens = tokens(e);
    check(!plain_ref_tokens.empty(), "offload drafter policy: plain reference produces tokens");
  }

  const std::string packed_dflash =
      (std::filesystem::temp_directory_path() /
       ("elastic_load_offload_df-" + std::to_string(os::process_id()) + ".flyx"))
          .string();
  const std::string packed_mtp =
      (std::filesystem::temp_directory_path() /
       ("elastic_load_offload_mtp-" + std::to_string(os::process_id()) + ".flyx"))
          .string();
  {
    ModelFile two;
    std::string werr;
    check(two.open(tiny_base, &werr) &&
              two.add(tiny_draft, &werr, {}, ModelFile::CompanionRole::Drafter) &&
              modelfile::write_packed(two, {{"recommended", {{"drafter", {"dflash2"}}}}}, packed_dflash, &werr) &&
              modelfile::write_packed(two, {{"recommended", {{"drafter", {"mtp"}}}}}, packed_mtp, &werr),
          "write packed recommended fixtures for offload drafter policy: " + werr);
  }

  // 2) Finite mapped-read rate (ABI 86 mapped_read_bytes_per_ms): saved_ms > 0 decides between keep vs disable.
  ScopedFakeClock fake_clock;
  //    With 4 resident experts + 512 MiB DFlash2, reclaiming DFlash2 recovers 4 experts (512 MiB pinned).
  //    On the virtual clock, plain = 20.0 ms and the slow drafter = 8.0 ms (beats 20.0 ms plain at any p >= 0!).
  //    - At mapped_read_bytes_per_ms = 35e6 B/ms -> saved_ms = 15.3 ms -> plain_ms_est ~ 4.7 ms ->
  //      auto-disables drafter and reclaims all 8 experts!
  //    - At mapped_read_bytes_per_ms = 1e12 B/ms -> saved_ms ~ 0 -> plain_ms_est ~ 20.0 ms -> keeps drafter!
  //    - Fast drafter (0.1 ms virtual delay) even at 35e6 B/ms -> beats 4.7 ms -> keeps drafter!
  {
    auto setup_mapped = [&](double mapped_rate, int draft_us) {
      reset_hooks();
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_dflash_bytes = 512ull << 20;
      g_dflash_savings = 0;
      g_session_bytes = 256ull << 20;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = mapped_rate;
      // Room for target (2 GiB) + 4 experts (512 MiB) + DFlash2 (512 MiB) + session + 256-row prefill + 64 MiB.
      // Without DFlash2, all 8 experts fit!
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                    g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
      g_round_delay_us_fn = [draft_us](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 20000;  // plain ~ 20.3 ms
        return draft_us;
      };
    };
    std::string err;
    {  // 2a) Realistic mapped rate -> saved_ms > 0 lowers plain_ms_est -> auto-disables & reclaims all 8 experts.
      setup_mapped(35e6, 8000);
      EngineOptions eo = base_opts();
      Engine e;
      const bool loaded = e.load(packed_dflash, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      check(loaded && std::string_view(e.drafter()) == "none" && kept == 8 && tokens(e) == plain_ref_tokens,
            "mapped offload with finite mapped_read_bytes_per_ms disables slow drafter, reclaims 8 experts, and "
            "matches plain tokens (drafter=" +
                std::string(e.drafter()) + ", kept=" + std::to_string(kept) + "): " + err);
    }
    {  // 2b) Same 8 ms drafter with negligible saved_ms (1e12 B/ms) -> stays enabled!
      setup_mapped(1e12, 8000);
      EngineOptions eo = base_opts();
      Engine e;
      const bool loaded = e.load(packed_dflash, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      check(loaded && std::string_view(e.drafter()) == "dflash2" && kept == 4 && tokens(e) == plain_ref_tokens,
            "same 8 ms drafter stays enabled when saved_ms ~ 0 (drafter=" + std::string(e.drafter()) +
                ", kept=" + std::to_string(kept) + "): " + err);
    }
    {  // 2c) Fast drafter (0.1 ms delay -> ~2.3 ms) beats 5.0 ms plain_ms_est even at 35e6 B/ms -> stays enabled!
      setup_mapped(35e6, 100);
      EngineOptions eo = base_opts();
      Engine e;
      const bool loaded = e.load(packed_dflash, eo, &err);
      check(loaded && std::string_view(e.drafter()) == "dflash2" && tokens(e) == plain_ref_tokens,
            "fast offloaded drafter beats reclaimed plain_ms_est and stays enabled (drafter=" +
                std::string(e.drafter()) + "): " + err);
    }
  }

  // 3) Dense-layer offload (g_layer_caps = true) with finite DMA link_rate -> disables slow drafter & reclaims layers.
  {
    reset_hooks();
    g_total_vram = 16ull << 30;
    g_layer_caps = true;
    g_model_experts = 8;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 128ull << 20;  // 8 dense layers * 128 MiB
    g_dflash_bytes = 256ull << 20;  // reclaiming DFlash2 recovers 2 dense layers (256 MiB pageable)
    g_dflash_savings = 0;
    g_session_bytes = 256ull << 20;
    g_ws_per_row = 128ull << 10;
    g_est_runtime = true;
    g_link_rate_bytes_per_ms = 15e6;  // 15 GB/s -> 256 MiB / 15e6 = 17.9 ms saved!
    delegated->link_rate = hook_link_rate;
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                  g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
    g_round_delay_us_fn = [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 20000 : 8000; };
    EngineOptions eo = base_opts();
    Engine e;
    std::string err;
    const bool loaded = e.load(packed_dflash, eo, &err);
    delegated->link_rate = nullptr;
    const int kept_layers = g_used_layers ? int(g_used_layers) - 1 : 8;
    check(loaded && std::string_view(e.drafter()) == "none" && kept_layers == 8 && tokens(e) == plain_ref_tokens,
          "dense-layer offload disables slow drafter via DMA link_rate, reclaims all 8 layers, and matches plain "
          "tokens (drafter=" +
              std::string(e.drafter()) + ", layers=" + std::to_string(kept_layers) + "): " + err);
  }

  // 4) Recommended drafter list (["dflash2", "mtp"]) in packed file:
  //    - When dflash2 is slow while offloading and mtp is fast -> advances to mtp (NOT straight to none!).
  //    - When BOTH dflash2 and mtp are slow while offloading -> falls back cleanly to none.
  {
    const std::string packed_rec =
        (std::filesystem::temp_directory_path() /
         ("elastic_load_offload_rec-" + std::to_string(os::process_id()) + ".flyx"))
            .string();
    {
      ModelFile two;
      std::string werr;
      check(two.open(tiny_base, &werr) &&
                two.add(tiny_draft, &werr, {}, ModelFile::CompanionRole::Drafter) &&
                modelfile::write_packed(two, {{"recommended", {{"drafter", {"dflash2", "mtp"}}}}}, packed_rec, &werr),
            "write packed file with recommended [dflash2, mtp]: " + werr);
    }
    auto run_rec = [&](int mtp_us, const std::string& label, const std::string& expect_drafter) {
      reset_hooks();
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_dflash_bytes = 384ull << 20;
      g_dflash_savings = 0;
      g_mtp_bytes = 256ull << 20;  // both dflash2 and mtp offload experts (5 and 6 resident respectively)
      g_session_bytes = 256ull << 20;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = 1e12;
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                    g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
      g_round_delay_us_fn = [mtp_us](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 2000;
        if (dk == FLYX_BLOCK_DFLASH2) return 20000;  // guaranteed slower than 2 ms plain
        return mtp_us;
      };
      EngineOptions eo = base_opts();
      Engine e;
      std::string err;
      const bool loaded = e.load(packed_rec, eo, &err);
      bool bogus_not_load = false;
      for (const auto& a : e.load_adjustments())
        if (a.kind == "drafter" && a.detail.find("does not load") != std::string::npos) bogus_not_load = true;
      check(loaded && e.drafter() == expect_drafter && !bogus_not_load && tokens(e) == plain_ref_tokens,
            label + " (got drafter=" + std::string(e.drafter()) + "): " + err);
    };
    run_rec(400, "recommended [dflash2, mtp]: slow dflash2 falls back to fast mtp before none", "mtp");
    run_rec(20000, "recommended [dflash2, mtp]: slow dflash2 and slow mtp fall back to none", "none");
    std::error_code ec;
    std::filesystem::remove(packed_rec, ec);
  }

  // 5) Multi-drafter (--drafter all): slow dflash2 pruned, fast mtp kept, e.drafter() updates to "mtp".
  {
    reset_hooks();
    g_total_vram = 16ull << 30;
    g_expert_caps = true;
    g_mapped_experts = true;
    g_model_experts = 8;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 128ull << 20;
    g_dflash_bytes = 256ull << 20;
    g_dflash_savings = 0;
    g_mtp_bytes = 128ull << 20;
    g_session_bytes = 256ull << 20;
    g_ws_per_row = 128ull << 10;
    g_est_runtime = true;
    g_mapped_read_bytes_per_ms = 1e12;
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                  g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
    g_round_delay_us_fn = [](int dk, int w, bool) {
      if (dk == 0 && w == 0) return 2000;
      if (dk == FLYX_BLOCK_DFLASH2) return 20000;  // slow
      return 400;                                  // mtp fast
    };
    EngineOptions eo = base_opts();
    eo.drafter = "all";
    eo.gpu_experts = 4;  // offloaded with both drafters fitting in VRAM
    eo.drafter_files = {tiny_draft};
    eo.drafter_files_auto = true;
    Engine e;
    std::string err;
    const bool loaded = e.load(tiny_base, eo, &err);
    check(loaded && std::string_view(e.drafter()) == "mtp" && tokens(e) == plain_ref_tokens,
          "--drafter all prunes slow dflash2, keeps fast mtp, updates drafter() to mtp, and matches plain tokens "
          "(drafter=" +
              std::string(e.drafter()) + "): " + err);
  }

  // 6) Width-capping + adaptive-plan teardown & re-lowering:
  //    - Keep only w=1 (1 checkpoint < 2) -> adaptive plan freed and NOT re-lowered.
  //    - Keep w=1, 3 (2 checkpoints >= 2) -> adaptive plan freed AND re-lowered for {1, 3}.
  {
    auto run_cap = [&](int max_fast_w, int expect_lowered, const std::vector<int>& expect_cps, const std::string& label) {
      reset_hooks();
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_mtp_bytes = 256ull << 20;
      g_session_bytes = 256ull << 20;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = 1e12;
      g_allow_adaptive_mock = true;
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                    g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
      g_round_delay_us_fn = [max_fast_w](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 2000;
        return w <= max_fast_w ? 400 : 25000;
      };
      EngineOptions eo = base_opts();
      Engine e;
      std::string err;
      const bool loaded = e.load(packed_mtp, eo, &err);
      int max_kept_w = 0;
      for (int w : e.widths()) max_kept_w = std::max(max_kept_w, w);
      const bool cps_ok = expect_cps.empty() ? (g_adaptive_lowered == expect_lowered)
                                             : (g_adaptive_lowered == expect_lowered &&
                                                g_last_adaptive_checkpoints == expect_cps);
      check(loaded && std::string_view(e.drafter()) == "mtp" && max_kept_w == max_fast_w && g_adaptive_freed == 1 &&
                cps_ok && tokens(e) == plain_ref_tokens,
            label + " (max_w=" + std::to_string(max_kept_w) + ", lowered=" + std::to_string(g_adaptive_lowered) +
                ", freed=" + std::to_string(g_adaptive_freed) + "): " + err);
    };
    run_cap(1, 1, {}, "width cap to w<=1 frees adaptive plan and does not re-lower");
    run_cap(3, 2, {1, 3}, "width cap to w<=3 frees stale adaptive plan and re-lowers for {1, 3}");
  }

  // 7) Explicit --drafter-file without --drafter AND explicit --drafter mtp are preserved even when slow;
  //    auto-attached drafter files (drafter_files_auto = true) are auto-disabled after calibration.
  {
    auto run_explicit = [&](const std::string& drafter_opt, bool use_file, bool file_auto, int gpu_exp,
                            const std::string& expect_drafter, int min_opens, const std::string& label) {
      reset_hooks();
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_dflash_bytes = 384ull << 20;
      g_dflash_savings = 0;
      g_mtp_bytes = 256ull << 20;
      g_session_bytes = 256ull << 20;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = 1e12;
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                    g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
      g_round_delay_us_fn = [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 2000 : 25000; };
      EngineOptions eo = base_opts();
      eo.drafter = drafter_opt;
      if (gpu_exp >= 0) eo.gpu_experts = gpu_exp;
      if (use_file) {
        eo.drafter_files = {tiny_draft};
        eo.drafter_files_auto = file_auto;
      }
      Engine e;
      std::string err;
      const bool loaded = e.load(tiny_base, eo, &err);
      check(loaded && e.drafter() == expect_drafter && g_open_calls >= min_opens && tokens(e) == plain_ref_tokens,
            label + " (got drafter=" + std::string(e.drafter()) + ", opens=" + std::to_string(g_open_calls) +
                "): " + err);
    };
    run_explicit("", true, false, -1, "mtp+dflash2", 1,
                 "explicit --drafter-file without --drafter is preserved even when slow");
    run_explicit("", true, true, 4, "none", 2,
                 "auto-fetched companion drafter file is auto-disabled after offload calibration");
    run_explicit("mtp", false, false, -1, "mtp", 1, "explicit --drafter mtp is preserved even when slow");

    // 7b) Partial-slow explicit --drafter and --drafter-file: narrow/one drafter fast, wide/other drafter slow.
    //     Must NEVER silently width-cap, free adaptive plans, or prune a drafter on explicit selections.
    {
      reset_hooks();
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_mtp_bytes = 256ull << 20;
      g_session_bytes = 256ull << 20;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = 1e12;
      g_allow_adaptive_mock = true;
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                    g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
      g_round_delay_us_fn = [](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 2000;
        return w <= 1 ? 400 : 15000;
      };
      EngineOptions eo = base_opts();
      eo.drafter = "mtp";
      Engine e;
      std::string err;
      const bool loaded = e.load(tiny_base, eo, &err);
      int max_kept_w = 0;
      for (int w : e.widths()) max_kept_w = std::max(max_kept_w, w);
      check(loaded && std::string_view(e.drafter()) == "mtp" && max_kept_w > 1 && g_adaptive_freed == 0 &&
                tokens(e) == plain_ref_tokens,
            "explicit --drafter mtp with partial-slow wide rounds is NOT width-capped or adaptive-freed (max_w=" +
                std::to_string(max_kept_w) + ", adaptive_freed=" + std::to_string(g_adaptive_freed) + "): " + err);
    }
    {
      reset_hooks();
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_dflash_bytes = 256ull << 20;
      g_dflash_savings = 0;
      g_mtp_bytes = 128ull << 20;
      g_session_bytes = 256ull << 20;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = 1e12;
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                    g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
      g_round_delay_us_fn = [](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 2000;
        if (dk == FLYX_BLOCK_DFLASH2) return 15000;  // slow dflash2
        return 400;                                  // fast mtp
      };
      EngineOptions eo = base_opts();
      eo.drafter_files = {tiny_draft};
      eo.drafter_files_auto = false;
      Engine e;
      std::string err;
      const bool loaded = e.load(tiny_base, eo, &err);
      check(loaded && std::string_view(e.drafter()) == "mtp+dflash2" && tokens(e) == plain_ref_tokens,
            "explicit --drafter-file with slow dflash2 and fast mtp is NOT pruned to mtp (got drafter=" +
                std::string(e.drafter()) + "): " + err);
    }
  }

  // 8) Prompt lookup offload evaluation: unit tests for evaluate_offload_lookup() plus end-to-end gather-buffer
  //    reclamation, narrow width capping, explicit --lookup preservation, and combined drafter+lookup disable.
  {
    // 8a) Unit tests for spec::evaluate_offload_lookup().
    {
      // Zero displacement penalty (plain_ms_no_lookup == plain_ms): Student-t hysteresis keeps borderline w=3,
      // drops clearly slower w=7 and w=15, and drops wide w=31 when w=15 is dropped.
      // 1 + 0.75 * 3 = 3.25 -> 33.3 / 3.25 = 10.25 ms/tok vs plain 10.0 (SE 0.4 -> within margin).
      // 1 + 0.75 * 7 = 6.25 -> 80.0 / 6.25 = 12.8 ms/tok; 1 + 0.75 * 15 = 12.25 -> 150.0 / 12.25 = 12.24 ms/tok.
      const std::vector<int> gw = {3, 7, 15, 31};
      const std::vector<double> lms = {33.3, 80.0, 150.0, 40.0};
      const std::vector<double> lse = {0.5, 0.3, 0.3, 0.3};
      const std::vector<bool> ltimed = {true, true, true, true};
      const auto ev = spec::evaluate_offload_lookup(gw, lms, lse, ltimed, 10.0, 0.4, true, 10.0, {});
      check(ev.keep_any && ev.dropped_any && ev.max_narrow_width == 3 && ev.keep_width[0] && !ev.keep_width[1] &&
                !ev.keep_width[2] && !ev.keep_width[3],
            "evaluate_offload_lookup: Student-t hysteresis keeps borderline w=3 and drops slower w=7/15 and dependent "
            "wide w=31");
    }
    {
      // Gather-buffer displacement penalty: plain drops from 20.0 ms to 15.0 ms without lookup (5.0 ms penalty).
      // Even though w=3 hits at 12.0 ms/tok (< 20.0 ms), 10% token share cannot repay displacement penalty ->
      // disables all lookup widths.
      const std::vector<int> gw = {3, 7, 15};
      const std::vector<double> lms = {39.0, 100.0, 180.0};
      const std::vector<double> lse = {0.2, 0.2, 0.2};
      const std::vector<bool> ltimed = {true, true, true};
      const std::vector<double> t_cap = {18.5, 19.2, 20.0};
      const auto ev = spec::evaluate_offload_lookup(gw, lms, lse, ltimed, 20.0, 0.2, true, 15.0, t_cap);
      check(!ev.keep_any && ev.dropped_any && ev.max_narrow_width == 0,
            "evaluate_offload_lookup: permanent gather-buffer displacement penalty disables lookup");
    }
    {
      // Narrower width wins: w=3 is fast (4.0 ms -> ~1.23 ms/tok) and small penalty (0.5 ms vs disabled), while
      // w=7 (120 ms -> 19.2 ms/tok) and w=15 (240 ms -> 19.6 ms/tok) lose once displacement penalty is priced ->
      // caps to max_narrow_width == 3.
      const std::vector<int> gw = {3, 7, 15, 31};
      const std::vector<double> lms = {4.0, 120.0, 240.0, 80.0};
      const std::vector<double> lse = {0.1, 0.2, 0.2, 0.2};
      const std::vector<bool> ltimed = {true, true, true, true};
      const std::vector<double> t_cap = {18.0, 19.0, 20.0, 20.0};
      const auto ev = spec::evaluate_offload_lookup(gw, lms, lse, ltimed, 20.0, 0.1, true, 17.5, t_cap);
      check(ev.keep_any && ev.dropped_any && ev.max_narrow_width == 3 && ev.keep_width[0] && !ev.keep_width[1] &&
                !ev.keep_width[2] && !ev.keep_width[3],
            "evaluate_offload_lookup: caps to narrow width w=3 when w=3 beats reclaimed plain and w>=7 lose");
    }
    {
      // Narrow w=15 matches RoundChooser's linear acceptance (1 + 0.75 * 15 = 12.25 tok/hit, NOT geometric ~3.96):
      // 90 ms at w=15 -> 7.35 ms/tok < 10.0 ms plain -> KEPT, so wide w=31 (180 ms -> ~7.1 ms/tok) survives too!
      const std::vector<int> gw = {3, 7, 15, 31};
      const std::vector<double> lms = {25.0, 50.0, 90.0, 180.0};
      const std::vector<double> lse = {0.2, 0.2, 0.2, 0.2};
      const std::vector<bool> ltimed = {true, true, true, true};
      const auto ev = spec::evaluate_offload_lookup(gw, lms, lse, ltimed, 10.0, 0.1, true, 10.0, {});
      check(ev.keep_any && !ev.dropped_any && ev.max_narrow_width == 15 && ev.keep_width[2] && ev.keep_width[3],
            "evaluate_offload_lookup: w=15 uses RoundChooser's 1 + 0.75*w (12.25 tok/hit) so fast w=15 and w=31 stay");
    }
    {
      // Token-share blending: at hit_rate = 0.10, w=15 hitting at 10.0 ms/tok (122.5 ms / 12.25) saves 1.0 ms/tok
      // across the 10% copied token share, which MUST NOT outweigh a 5.0 ms permanent displacement penalty on plain!
      // (Round-share weighting inflated the hit share with w to 57.6% and falsely kept w=15.)
      const std::vector<int> gw = {15};
      const std::vector<double> lms = {122.5};
      const std::vector<double> lse = {0.2};
      const std::vector<bool> ltimed = {true};
      const std::vector<double> t_cap = {20.0};
      const auto ev = spec::evaluate_offload_lookup(gw, lms, lse, ltimed, 20.0, 0.1, true, 15.0, t_cap, 0.10);
      check(!ev.keep_any && ev.dropped_any && ev.max_narrow_width == 0,
            "evaluate_offload_lookup: blends by token share so wide w=15 does not inflate hit share vs displacement");
    }
    {
      // Lowest blended cost wins among passing narrow widths: all of w=3, 7, 15 beat disabled plain (19.6 ms),
      // yet w=3 has the lowest blend_ms_tok (17.575 vs 18.13 vs 18.5) because it reclaims more resident experts ->
      // picks max_narrow_width == 3 rather than the widest passing width (15).
      const std::vector<int> gw = {3, 7, 15, 31};
      const std::vector<double> lms = {16.25, 31.25, 61.25, 100.0};
      const std::vector<double> lse = {0.1, 0.1, 0.1, 0.1};
      const std::vector<bool> ltimed = {true, true, true, true};
      const std::vector<double> t_cap = {19.0, 19.6, 20.0, 20.0};
      const auto ev = spec::evaluate_offload_lookup(gw, lms, lse, ltimed, 20.0, 0.1, true, 19.6, t_cap, 0.10);
      check(ev.keep_any && ev.dropped_any && ev.max_narrow_width == 3 && ev.keep_width[0] && !ev.keep_width[1] &&
                !ev.keep_width[2] && !ev.keep_width[3],
            "evaluate_offload_lookup: picks passing narrow width with lowest blend_ms_tok (w=3 over passing w=7/15)");
    }

    // 8b) End-to-end mapped MoE offload with gather-buffer displacement (36 MiB/row: 16 rows = 576 MiB, 4 rows = 144
    // MiB, 1 row = 36 MiB under R>=1 gather; freeing 15 rows reclaims 540 MiB >= 4 experts, 12 rows reclaims 432 MiB =
    // 3 experts).
    auto setup_lookup = [&](double mapped_rate, std::function<int(int, int, bool)> delay_fn) {
      reset_hooks();
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_dflash_bytes = 256ull << 20;
      g_dflash_savings = 0;
      g_session_bytes = 256ull << 20;
      g_est_gather_row = 36ull << 20;  // 16 rows = 576 MiB, 4 rows = 144 MiB, 1 row = 36 MiB
      g_size_add_gather = true;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = mapped_rate;
      // Room for target (2 GiB) + 8 experts (1 GiB) + session (256 MiB) + 256-row prefill + 96 MiB (1 row = 36 MiB +
      // 60 MiB slack). With 16-row lookup gather buffers (576 MiB), only 4 experts fit; 4-row cap fits 7; disabled (1
      // gather row) fits all 8!
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                    g_session_bytes + 256 * g_ws_per_row + (96ull << 20);
      g_round_delay_us_fn = std::move(delay_fn);
    };
    auto find_adj = [](const Engine& e, const std::string& kind) -> const LoadAdjustment* {
      for (const auto& a : e.load_adjustments())
        if (a.kind == kind) return &a;
      return nullptr;
    };

    std::string err;
    {  // Default lookup=true (auto): slow lookup disabled, reclaims all 16 gather rows -> 8 experts, real drafts sent.
      setup_lookup(35e6, [](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 20000;
        return 40000;
      });
      EngineOptions eo = base_opts();
      eo.drafter = "none";
      eo.lookup = true;
      eo.lookup_given = false;
      Engine e;
      const bool loaded = e.load(tiny_base, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      const LoadAdjustment* la = find_adj(e, "lookup");
      check(loaded && kept == 8 && e.lookup_widths().empty() && g_given_non_null_drafts > 0 && la && la->from == "on" &&
                la->to == "off" && tokens(e) == plain_ref_tokens,
            "offload lookup auto-disables when slower, passes real calibration drafts, reclaims all 8 experts, and "
            "matches plain tokens (kept=" +
                std::to_string(kept) + ", drafts=" + std::to_string(g_given_non_null_drafts) + "): " + err);
    }
    {  // Narrower lookup width wins: w=3 fast, w>=7 slow -> caps to {3}, shrinks gather buffers -> 7 experts.
      setup_lookup(200e6, [](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 20000;
        if (w <= 3) return 100;
        return 150000;
      });
      EngineOptions eo = base_opts();
      eo.drafter = "none";
      eo.lookup = true;
      eo.lookup_given = false;
      Engine e;
      const bool loaded = e.load(tiny_base, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      const LoadAdjustment* la = find_adj(e, "lookup");
      const std::vector<int> expect_w = {3};
      check(loaded && kept == 7 && e.lookup_widths() == expect_w && la && la->from == "on" && la->to == "max 3" &&
                tokens(e) == plain_ref_tokens,
            "offload lookup caps to winning narrow width {3}, shrinks gather buffers to reclaim 7 experts, and "
            "matches plain tokens (kept=" +
                std::to_string(kept) + ", n_w=" + std::to_string(e.lookup_widths().size()) + "): " + err);
    }
    {  // Explicit --lookup (lookup_given = true): preserved in 1 open even when slow, advisory warning only.
      setup_lookup(35e6, [](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 20000;
        return 40000;
      });
      EngineOptions eo = base_opts();
      eo.drafter = "none";
      eo.lookup = true;
      eo.lookup_given = true;
      Engine e;
      const bool loaded = e.load(tiny_base, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      check(loaded && kept == 4 && !e.lookup_widths().empty() && g_open_calls == 1 && !find_adj(e, "lookup") &&
                tokens(e) == plain_ref_tokens,
            "explicit --lookup preserves lookup in 1 open even when slower on offload (kept=" + std::to_string(kept) +
                ", opens=" + std::to_string(g_open_calls) + "): " + err);
    }
    {  // Explicit --lookup partial-slow (w=3 fast, w>=7 slow): preserves all widths in 1 open with advisory warning.
      setup_lookup(200e6, [](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 20000;
        if (w <= 3) return 100;
        return 120000;
      });
      EngineOptions eo = base_opts();
      eo.drafter = "none";
      eo.lookup = true;
      eo.lookup_given = true;
      Engine e;
      const bool loaded = e.load(tiny_base, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      check(loaded && kept == 4 && e.lookup_widths().size() > 1 && g_open_calls == 1 && !find_adj(e, "lookup") &&
                tokens(e) == plain_ref_tokens,
            "explicit --lookup with partial-slow wide widths preserves all widths in 1 open (kept=" +
                std::to_string(kept) + ", n_w=" + std::to_string(e.lookup_widths().size()) + "): " + err);
    }
    {  // Explicit --no-lookup: 0 gather buffers, 8 experts in 1 open.
      setup_lookup(35e6, [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 20000 : 40000; });
      EngineOptions eo = base_opts();
      eo.drafter = "none";
      eo.lookup = false;
      eo.lookup_given = true;
      Engine e;
      const bool loaded = e.load(tiny_base, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      check(loaded && kept == 8 && e.lookup_widths().empty() && g_open_calls == 1 && !find_adj(e, "lookup") &&
                tokens(e) == plain_ref_tokens,
            "explicit --no-lookup allocates 0 gather buffers and fits all 8 experts in 1 open (kept=" +
                std::to_string(kept) + ", opens=" + std::to_string(g_open_calls) + "): " + err);
    }
    {  // Lookup round graphs (lookup_plans -> graph_room_bytes) alone displace resident experts even with 0 gather
       // buffers: disabling default lookup credits graph_room_bytes reclamation and reopens with all 8 experts.
      setup_lookup(35e6, [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 20000 : 40000; });
      g_est_gather_row = 0;
      g_size_add_gather = false;
      g_est_lookup_graph_bytes = 96ull << 20;  // 3 narrow lookup plans = 288 MiB -> displaces 2 experts (6 vs 8)
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 6 * g_expert_bytes +
                    g_session_bytes + 3 * g_est_lookup_graph_bytes + 256 * g_ws_per_row + (32ull << 20);
      EngineOptions eo = base_opts();
      eo.drafter = "none";
      eo.lookup = true;
      eo.lookup_given = false;
      Engine e;
      const bool loaded = e.load(tiny_base, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      check(loaded && kept == 8 && e.lookup_widths().empty() && g_open_calls == 2 && find_adj(e, "lookup") &&
                tokens(e) == plain_ref_tokens,
            "lookup_plans graph_room_bytes displacement disables default lookup and reclaims experts (kept=" +
                std::to_string(kept) + ", opens=" + std::to_string(g_open_calls) + "): " + err);
    }
    {  // 8c) Combined slow recommended DFlash2 + slow default lookup -> both disabled, all 8 experts reclaimed,
       //     and drafter adjustment text updated from "running with prompt lookup" to "running plain decoding".
      setup_lookup(35e6, [](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 20000;
        return 40000;
      });
      EngineOptions eo = base_opts();
      eo.lookup = true;
      eo.lookup_given = false;
      Engine e;
      const bool loaded = e.load(packed_dflash, eo, &err);
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      const LoadAdjustment* da = find_adj(e, "drafter");
      const LoadAdjustment* la = find_adj(e, "lookup");
      const bool stale_lookup_msg = da && da->detail.find("running with prompt lookup") != std::string::npos;
      check(loaded && std::string_view(e.drafter()) == "none" && kept == 8 && e.lookup_widths().empty() && da && la &&
                la->to == "off" && !stale_lookup_msg && tokens(e) == plain_ref_tokens,
            "combined slow recommended drafter + slow default lookup disables both, reclaims all 8 experts, and "
            "updates drafter adjustment text (drafter=" +
                std::string(e.drafter()) + ", kept=" + std::to_string(kept) + "): " + err);
    }
    {  // 8d) Recommended drafter list [dflash2, mtp]: lookup state & adjustments are isolated across advance() trials
       //     and restored accurately when advance() rolls back to *longest.
      const std::string packed_rec_lk =
          (std::filesystem::temp_directory_path() /
           ("elastic_load_offload_rec_lk-" + std::to_string(os::process_id()) + ".flyx"))
              .string();
      {
        ModelFile two;
        std::string werr;
        check(two.open(tiny_base, &werr) &&
                  two.add(tiny_draft, &werr, {}, ModelFile::CompanionRole::Drafter) &&
                  modelfile::write_packed(two, {{"recommended", {{"drafter", {"dflash2", "mtp"}}}}}, packed_rec_lk,
                                          &werr),
              "write packed recommended [dflash2, mtp] fixture for lookup isolation: " + werr);
      }
      auto setup_rec_lk = [&](uint64_t df_bytes, uint64_t mtp_bytes,
                              std::function<int(int, int, bool)> delay_fn) {
        reset_hooks();
        g_total_vram = 16ull << 30;
        g_expert_caps = true;
        g_mapped_experts = true;
        g_model_experts = 8;
        g_target_bytes = 2ull << 30;
        g_expert_bytes = 128ull << 20;
        g_dflash_bytes = df_bytes;
        g_dflash_savings = 0;
        g_mtp_bytes = mtp_bytes;
        g_ws_per_row = 128ull << 10;
        g_est_runtime = true;
        g_mapped_read_bytes_per_ms = 1e12;
        g_gpu_only_kv = true;
        g_seq_per_ctx_bytes = 128ull << 10;  // 8192 ctx = 1024 MiB, 4096 = 512 MiB, 2048 = 256 MiB
        g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + (1280ull << 20) +
                      256 * g_ws_per_row + (64ull << 20);
        g_round_delay_us_fn = std::move(delay_fn);
      };
      {  // (1) Trial 1 (dflash2) disables lookup and hits gpu_cut (ctx < 8192) -> advance() to Trial 2 (mtp) resets
         //     lookup=on and strips Trial 1's lookup adjustment so fast lookup on mtp stays enabled at full 8192 ctx.
        int dflash_lookup_timed = 0;
        setup_rec_lk(
            640ull << 20, 128ull << 20,
            [&](int dk, int w, bool) {
              if (dk == 0 && w == 0) return 4000;
              if (dk == 0) {
                if (g_opened_dflash) {
                  ++dflash_lookup_timed;
                  return 50000;  // slow lookup on dflash2 -> disables lookup on Trial 1
                }
                return 1000;  // fast lookup on mtp -> stays enabled (all widths) on Trial 2
              }
              return 1000;
            });
        EngineOptions eo = base_opts();
        eo.max_ctx = 8192;
        eo.kv_ram = 0;
        eo.lookup = true;
        eo.lookup_given = false;
        Engine e;
        const bool loaded = e.load(packed_rec_lk, eo, &err);
        check(loaded && dflash_lookup_timed > 0 && std::string_view(e.drafter()) == "mtp" &&
                  e.options().max_ctx == 8192 && !e.lookup_widths().empty() && !find_adj(e, "lookup") &&
                  tokens(e) == plain_ref_tokens,
              "advance() resets lookup state and strips lookup adjustment before trying next recommended drafter "
              "(drafter=" +
                  std::string(e.drafter()) + ", ctx=" + std::to_string(e.options().max_ctx) +
                  ", df_lk=" + std::to_string(dflash_lookup_timed) +
                  ", n_lw=" + std::to_string(e.lookup_widths().size()) + "): " + err);
      }
      {  // (2) Rollback to *longest: Trial 1 (dflash2) caps lookup to {3} and hits gpu_cut with longer ctx (5120);
         //     Trial 2 (mtp) loads at shorter ctx (4096 >= kMinFittedCtx) and disables lookup -> rollback restores
         //     dflash2's max 3 (lookup=true, lookup_max_width=3).
        int mtp_lookup_timed = 0;
        setup_rec_lk(
            640ull << 20, 768ull << 20,
            [&](int dk, int w, bool) {
              if (dk == 0 && w == 0) return 2000;
              if (dk == 0) {
                if (g_opened_dflash) return w <= 3 ? 100 : 50000;  // caps to {3} on dflash2
                if (g_opened_mtp) {
                  ++mtp_lookup_timed;
                  return 50000;  // disables on mtp
                }
              }
              return 100;
            });
        EngineOptions eo = base_opts();
        eo.max_ctx = 8192;
        eo.kv_ram = 0;
        eo.lookup = true;
        eo.lookup_given = false;
        Engine e;
        const bool loaded = e.load(packed_rec_lk, eo, &err);
        const LoadAdjustment* la = find_adj(e, "lookup");
        const std::vector<int> expect_w = {3};
        check(loaded && mtp_lookup_timed > 0 && std::string_view(e.drafter()) == "dflash2" &&
                  e.options().max_ctx < 8192 && e.lookup_widths() == expect_w && la && la->to == "max 3" &&
                  tokens(e) == plain_ref_tokens,
              "advance() rollback to *longest restores longest drafter's lookup state (drafter=" +
                  std::string(e.drafter()) + ", ctx=" + std::to_string(e.options().max_ctx) +
                  ", mtp_lk=" + std::to_string(mtp_lookup_timed) +
                  ", n_lw=" + std::to_string(e.lookup_widths().size()) + "): " + err);
      }
      {  // (3) Same unequal-context candidates (dflash2 ctx=5120 lookup max 3, mtp ctx=4096 lookup off): when
         //     restoring the longest candidate (dflash2) fails descriptor open, next_or_longest must skip dflash2 and
         //     reopen the remaining viable saved candidate (mtp) against mtp's own saved lookup state (off), NOT
         //     dflash2's saved lookup state (max 3), and record dflash2 as not loading again.
        int mtp_lookup_timed = 0;
        setup_rec_lk(
            640ull << 20, 768ull << 20,
            [&](int dk, int w, bool) {
              if (dk == 0 && w == 0) return 2000;
              if (dk == 0) {
                if (g_opened_dflash) return w <= 3 ? 100 : 50000;
                if (g_opened_mtp) {
                  ++mtp_lookup_timed;
                  return 50000;
                }
              }
              return 100;
            });
        int restore_fails = 0;
        ScopedOpenModelForTest hook(
            [&](const ModelFile& f, const interfaces::ModelOptions& mo,
                std::string* e) -> std::unique_ptr<interfaces::Model> {
              if (g_open_calls >= 2 && mo.drafter == "dflash2") {
                ++restore_fails;
                if (e) *e = "injected longest-candidate restore failure";
                return nullptr;
              }
              return interfaces::open_model(f, mo, e);
            });
        EngineOptions eo = base_opts();
        eo.max_ctx = 8192;
        eo.kv_ram = 0;
        eo.lookup = true;
        eo.lookup_given = false;
        Engine e;
        std::string rerr;
        const bool loaded = e.load(packed_rec_lk, eo, &rerr);
        const LoadAdjustment* da = find_adj(e, "drafter");
        check(loaded && mtp_lookup_timed > 0 && restore_fails == 1 && std::string_view(e.drafter()) == "mtp" &&
                  e.options().max_ctx == 4096 && e.lookup_widths().empty() && da &&
                  da->detail.find("dflash2 5120, not loading again") != std::string::npos &&
                  tokens(e) == plain_ref_tokens,
              "longest-candidate restore descriptor failure falls back to viable saved mtp with mtp's own lookup state "
              "(loaded=" +
                  std::to_string(loaded) + ", drafter=" + std::string(e.drafter()) +
                  ", ctx=" + std::to_string(e.options().max_ctx) +
                  ", n_lw=" + std::to_string(e.lookup_widths().size()) +
                  ", restore_fails=" + std::to_string(restore_fails) + "): " + rerr);
      }
      {  // (4) When all saved candidates AND plain fallback ("none") fail descriptor open on restore, propagate the
         //     descriptor failure diagnostic cleanly instead of succeeding or dropping the error.
        setup_rec_lk(
            640ull << 20, 768ull << 20,
            [&](int dk, int w, bool) {
              if (dk == 0 && w == 0) return 2000;
              if (dk == 0) return 50000;
              return 100;
            });
        int restore_fails = 0;
        ScopedOpenModelForTest hook(
            [&](const ModelFile& f, const interfaces::ModelOptions& mo,
                std::string* e) -> std::unique_ptr<interfaces::Model> {
              if (g_open_calls >= 2) {
                ++restore_fails;
                if (e) *e = "injected all-restore failure (" + mo.drafter + ")";
                return nullptr;
              }
              return interfaces::open_model(f, mo, e);
            });
        EngineOptions eo = base_opts();
        eo.max_ctx = 8192;
        eo.kv_ram = 0;
        eo.lookup = true;
        eo.lookup_given = false;
        Engine e;
        std::string rerr;
        const bool loaded = e.load(packed_rec_lk, eo, &rerr);
        check(!loaded && restore_fails == 3 && rerr.find("injected all-restore failure") != std::string::npos,
              "all saved candidates + none failing descriptor reopen propagates error (loaded=" +
                  std::to_string(loaded) + ", fails=" + std::to_string(restore_fails) + "): " + rerr);
      }
      {  // (5) 3-candidate restore fallback ([dflash2, eagle4, mtp]):
         //     dflash2 (512 MiB -> ctx=6144, lookup max 3), eagle4 (640 MiB -> ctx=5120, lookup {3, 7}), mtp (768 MiB
         //     -> ctx=4096, lookup off). When restoring longest dflash2 fails descriptor open, next_or_longest must
         //     skip dflash2 and restore the 2nd-ranked saved candidate (eagle4, ctx=5120) with eagle4's own lookup
         //     state ({3, 7}), neither aborting nor inheriting dflash2's max 3 or mtp's lookup off.
        const std::string eagle4_src =
            (std::filesystem::path(tiny_base).parent_path() / "tiny_draft_eagle4.flyx").string();
        const std::string packed_rec_3 =
            (std::filesystem::temp_directory_path() /
             ("elastic_load_offload_rec3-" + std::to_string(os::process_id()) + ".flyx"))
                .string();
        ModelFile eagle_mf;
        {
          ModelFile three;
          std::string werr;
          check(three.open(tiny_base, &werr) &&
                    three.add(tiny_draft, &werr, {}, ModelFile::CompanionRole::Drafter) &&
                    modelfile::write_packed(three, {{"recommended", {{"drafter", {"dflash2", "eagle4", "mtp"}}}}},
                                            packed_rec_3, &werr) &&
                    eagle_mf.open(tiny_base, &werr) &&
                    eagle_mf.add(eagle4_src, &werr, {}, ModelFile::CompanionRole::Drafter),
                "write packed 3-candidate [dflash2, eagle4, mtp] fixture: " + werr);
        }
        setup_rec_lk(
            512ull << 20, 768ull << 20,
            [&](int dk, int w, bool) {
              if (dk == 0 && w == 0) return 2000;
              if (dk == 0) {
                if (g_opened_dflash) return w <= 3 ? 100 : 50000;  // dflash2: lookup max 3
                if (g_opened_mtp) return 50000;                    // mtp: lookup off
                return w <= 7 ? 100 : 50000;                       // eagle4: lookup {3, 7}
              }
              return 100;
            });
        g_eagle4_bytes = 640ull << 20;
        int df_restore_fails = 0;
        ScopedOpenModelForTest hook(
            [&](const ModelFile& f, const interfaces::ModelOptions& mo,
                std::string* e) -> std::unique_ptr<interfaces::Model> {
              if (mo.drafter == "eagle4") return interfaces::open_model(eagle_mf, mo, e);
              if (g_open_calls >= 3 && mo.drafter == "dflash2") {
                ++df_restore_fails;
                if (e) *e = "injected 3-cand dflash2 reopen failure";
                return nullptr;
              }
              return interfaces::open_model(f, mo, e);
            });
        EngineOptions eo = base_opts();
        eo.max_ctx = 8192;
        eo.kv_ram = 0;
        eo.lookup = true;
        eo.lookup_given = false;
        Engine e;
        std::string rerr;
        const bool loaded = e.load(packed_rec_3, eo, &rerr);
        const std::vector<int> expect_w = {3, 7};
        const LoadAdjustment* da = find_adj(e, "drafter");
        check(loaded && df_restore_fails == 1 && std::string_view(e.drafter()) == "eagle4" &&
                  e.options().max_ctx == 5120 && e.lookup_widths() == expect_w && da &&
                  da->detail.find("dflash2 6144, not loading again") != std::string::npos &&
                  tokens(e) == plain_ref_tokens,
              "3-candidate restore skips failed dflash2 and restores 2nd-ranked eagle4 with its own lookup {3,7} "
              "(loaded=" +
                  std::to_string(loaded) + ", drafter=" + std::string(e.drafter()) +
                  ", ctx=" + std::to_string(e.options().max_ctx) +
                  ", n_lw=" + std::to_string(e.lookup_widths().size()) + "): " + rerr);
        std::error_code ec3;
        std::filesystem::remove(packed_rec_3, ec3);
      }
      std::error_code ec;
      std::filesystem::remove(packed_rec_lk, ec);
    }
  }

  // 9) In-place set_expert_residency refreshes stale round timings before offload evaluation & runtime scheduling:
  //    open #1 fits 6 experts (fast drafter 400 us), then session-room refit moves experts in place from 6 -> 5 where
  //    the drafter becomes slow (15000 us). Without refreshing stale timings, offload evaluation would see 400 us and
  //    wrongly keep dflash2; with refresh it measures 15000 us, disables dflash2, and updates round_ms() for explicit
  //    drafters.
  {
    auto setup_inplace_stale = [&] {
      reset_hooks();
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_dflash_bytes = 256ull << 20;
      g_dflash_savings = 0;
      g_mtp_bytes = 256ull << 20;
      g_est_runtime = true;
      g_est_session = 256ull << 20;
      g_session_bytes = 320ull << 20;  // +64 MiB past estimate -> triggers in-place set_expert_residency 6 -> 5
      g_ws_per_row = 128ull << 10;     // 256 rows = 32 MiB
      g_mapped_read_bytes_per_ms = 1e12;
      // Room for target (2 GiB) + 8 experts (1 GiB) + est_session (256 MiB) + ws (32 MiB) + 16 MiB slack:
      // With 256 MiB drafter, fit_before_open picks 6 experts (6*128 + 256 = 1024 MiB), open #1 is 48 MiB short for
      // 320 MiB actual session, so set_expert_residency moves 6 -> 5 in place!
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                    g_est_session + 256 * g_ws_per_row + (16ull << 20);
      g_round_delay_us_fn = [](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 2000;
        const int cur_exp = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
        return cur_exp >= 6 ? 400 : 15000;  // fast before in-place move (6 exp), slow after move (5 exp)
      };
      delegated->set_expert_residency = hook_set_residency;
    };
    std::string err;
    {  // Auto-recommended dflash2: refreshes timings at 5 experts -> detects 15 ms slow drafter -> disables & reclaims.
      setup_inplace_stale();
      EngineOptions eo = base_opts();
      Engine e;
      const bool loaded = e.load(packed_dflash, eo, &err);
      delegated->set_expert_residency = nullptr;
      check(loaded && g_residency_calls > 0 && std::string_view(e.drafter()) == "none" &&
                tokens(e) == plain_ref_tokens,
            "in-place set_expert_residency refreshes stale timings so offload policy disables post-move slow drafter "
            "(moves=" +
                std::to_string(g_residency_calls) + ", drafter=" + std::string(e.drafter()) + "): " + err);
    }
    {  // Explicit --drafter mtp: kept as requested, and refreshed round_ms() reflects post-move 15 ms timing (> 10 ms).
      setup_inplace_stale();
      EngineOptions eo = base_opts();
      eo.drafter = "mtp";
      Engine e;
      const bool loaded = e.load(tiny_base, eo, &err);
      delegated->set_expert_residency = nullptr;
      double max_draft_ms = 0.0;
      for (size_t i = 0; i < e.widths().size(); ++i)
        if (e.widths()[i] > 0) max_draft_ms = std::max(max_draft_ms, e.round_ms()[i]);
      check(loaded && g_residency_calls > 0 && g_open_calls == 1 && std::string_view(e.drafter()) == "mtp" &&
                max_draft_ms > 10.0 && tokens(e) == plain_ref_tokens,
            "in-place set_expert_residency refreshes Engine::round_ms() to post-move residency (moves=" +
                std::to_string(g_residency_calls) + ", opens=" + std::to_string(g_open_calls) +
                ", max_draft_ms=" + std::to_string(max_draft_ms) + "): " + err);
    }
  }
  // 10) B1: Failed plain-model descriptor open during slow-drafter fallback after tear_down() must return false with
  //     the descriptor error rather than exiting the loop with ok == true and passing bm_ == nullptr to seq_size().
  {
    auto setup_slow_drafter = [&] {
      reset_hooks();
      g_null_model_size_calls = 0;
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_dflash_bytes = 384ull << 20;
      g_dflash_savings = 0;
      g_mtp_bytes = 256ull << 20;
      g_session_bytes = 256ull << 20;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = 1e12;
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                    g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
      g_round_delay_us_fn = [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 2000 : 25000; };
    };
    {  // Settled single recommended drafter fallback to "none" fails descriptor open.
      setup_slow_drafter();
      int none_fails = 0;
      ScopedOpenModelForTest hook(
          [&](const ModelFile& f, const interfaces::ModelOptions& mo, std::string* e) -> std::unique_ptr<interfaces::Model> {
            if (g_open_calls >= 1 && mo.drafter == "none") {
              ++none_fails;
              if (e) *e = "injected plain fallback failure";
              return nullptr;
            }
            return interfaces::open_model(f, mo, e);
          });
      EngineOptions eo = base_opts();
      Engine e;
      std::string err;
      const bool loaded = e.load(packed_dflash, eo, &err);
      check(!loaded && none_fails >= 1 && g_null_model_size_calls == 0 &&
                err.find("injected plain fallback failure") != std::string::npos,
            "settled slow-drafter fallback descriptor failure returns error without calling seq_size(nullptr) "
            "(loaded=" +
                std::to_string(loaded) + ", none_fails=" + std::to_string(none_fails) +
                ", null_size=" + std::to_string(g_null_model_size_calls) + "): " + err);
    }
    {  // Unsettled recommended list [dflash2, mtp]: advance() fails to open mtp and fallback "none" fails too.
      const std::string packed_two_fail =
          (std::filesystem::temp_directory_path() /
           ("elastic_load_b1_two-" + std::to_string(os::process_id()) + ".flyx"))
              .string();
      {
        ModelFile mf;
        std::string werr;
        check(mf.open(tiny_base, &werr) && mf.add(tiny_draft, &werr, {}, ModelFile::CompanionRole::Drafter) &&
                  modelfile::write_packed(mf, {{"recommended", {{"drafter", {"dflash2", "mtp"}}}}}, packed_two_fail,
                                          &werr),
              "b1 write recommended list: " + werr);
      }
      setup_slow_drafter();
      int injected = 0;
      ScopedOpenModelForTest hook(
          [&](const ModelFile& f, const interfaces::ModelOptions& mo, std::string* e) -> std::unique_ptr<interfaces::Model> {
            if (g_open_calls >= 1 && (mo.drafter == "mtp" || mo.drafter == "none")) {
              ++injected;
              if (e) *e = "injected alt fallback failure";
              return nullptr;
            }
            return interfaces::open_model(f, mo, e);
          });
      EngineOptions eo = base_opts();
      Engine e;
      std::string err;
      const bool loaded = e.load(packed_two_fail, eo, &err);
      check(!loaded && injected >= 2 && g_null_model_size_calls == 0 &&
                err.find("injected alt fallback failure") != std::string::npos,
            "unsettled slow-drafter fallback descriptor failure returns error without calling seq_size(nullptr) "
            "(loaded=" +
                std::to_string(loaded) + ", injected=" + std::to_string(injected) +
                ", null_size=" + std::to_string(g_null_model_size_calls) + "): " + err);
      std::error_code ec;
      std::filesystem::remove(packed_two_fail, ec);
    }
  }
  {
    std::error_code ec;
    std::filesystem::remove(packed_dflash, ec);
    std::filesystem::remove(packed_mtp, ec);
  }
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void test_offload_policy_reopen_invariants(const std::string& model, flyx_backend_api* delegated) {
  const auto assets = std::filesystem::path(model).parent_path();
  const std::string tiny_base = (assets / "tiny_gguf.gguf").string();
  const std::string tiny_draft = (assets / "tiny_draft_q8.gguf").string();
  ScopedFakeClock fake_clock;
  const std::string packed_dflash =
      (std::filesystem::temp_directory_path() / ("elastic_load_h1_df-" + std::to_string(os::process_id()) + ".flyx"))
          .string();
  {
    ModelFile mf;
    std::string werr;
    check(mf.open(tiny_base, &werr) && mf.add(tiny_draft, &werr, {}, ModelFile::CompanionRole::Drafter) &&
              modelfile::write_packed(mf, {{"recommended", {{"drafter", {"dflash2"}}}}}, packed_dflash, &werr),
          "h1 write packed_dflash: " + werr);
  }
  auto base_opts = []() {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.kv_method = "exact";
    eo.kv_ram = int64_t(4ull << 30);
    eo.speculative = true;
    eo.lookup = false;
    eo.plan_switch = "off";
    return eo;
  };
  // 11) H1: Policy reopens (restart_fit) must preserve the plain target's frozen strata_from switch (fresh and
  //     recorded cost_fit=on,cost_switch=on) and keep expert_path=exact synchronized with cold_path_mapped.
  {
    const std::string h1_dir =
        (std::filesystem::temp_directory_path() / ("elastic_load_h1-" + std::to_string(os::process_id()))).string();
    std::error_code ec;
    std::filesystem::remove_all(h1_dir, ec);
    std::filesystem::create_directories(h1_dir, ec);
    const char* prev_dir_env = std::getenv(env::kStrataProfileDir);
    const std::string prev_dir = prev_dir_env ? prev_dir_env : "";
    auto set_strata_dir = [](const std::string& v) {
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, v.c_str());
#else
      if (v.empty()) unsetenv(env::kStrataProfileDir);
      else setenv(env::kStrataProfileDir, v.c_str(), 1);
#endif
    };
    set_strata_dir(h1_dir);
    auto setup_h1_cost = [&](int measured_pos, std::function<int(int, int, bool)> delay_fn) {
      reset_hooks();
      g_total_vram = 16ull << 30;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 128ull << 20;
      g_dflash_bytes = 384ull << 20;
      g_dflash_savings = 0;
      g_mtp_bytes = 256ull << 20;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = 1e12;
      g_strata = true;
      g_measured = measured_pos;
      g_kv_row_bytes = g_seq_per_ctx_bytes = 512ull << 10;  // 4096 ctx = 2048 MiB -> auto_from < 4096
      g_copy_bytes = 64ull << 10;                           // 4096 ctx = 256 MiB copy
      g_est_gather_row = 32ull << 20;                       // 16 rows = 512 MiB
      g_size_add_gather = true;
      g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 6 * g_expert_bytes +
                    (768ull << 20) + 256 * g_ws_per_row + (64ull << 20);
      g_round_delay_us_fn = std::move(delay_fn);
    };
    auto placed_strata = [](Engine& e) {
      flyx_seq_layout l = e.kv_layout();
      flyx_seq_size sz{};
      return e.api()->seq_size(e.bmodel(), &l, &sz) == 0 ? sz.strata_from : -1;
    };
    std::string err;
    std::vector<int32_t> plain_sampled_ref;
    {  // (a) Fresh cost_fit=on,cost_switch=on with slow recommended drafter -> plain probe pins strata_from=1536,
       //     then slow-drafter drop calls restart_fit(true) and must keep strata_from=1536 on the reopened plain load.
      setup_h1_cost(1536, [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 2000 : 25000; });
      EngineOptions plain_eo = base_opts();
      plain_eo.max_ctx = 4096;
      plain_eo.prefill_chunk = 0;
      plain_eo.kv_method = "auto";
      plain_eo.drafter = "none";
      plain_eo.speculative = false;
      plain_eo.lookup = false;
      plain_eo.lookup_given = true;
      plain_eo.backend_options = "strata_from=1536";
      Engine plain;
      const bool plain_ok = plain.load(tiny_base, plain_eo, &err);
      check(plain_ok, "h1 plain reference load: " + err);
      if (plain_ok) plain_sampled_ref = tokens(plain, 12, /*sampled=*/true);

      setup_h1_cost(1536, [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 2000 : 25000; });
      // After the plain target probe opens (call 1), raise g_measured so losing strata_from=1536 shifts eff to 3072.
      EngineOptions eo = base_opts();
      eo.max_ctx = 4096;
      eo.prefill_chunk = 0;
      eo.kv_method = "auto";
      eo.lookup = false;
      eo.lookup_given = true;
      eo.backend_options = "cost_fit=on,cost_switch=on";
      // Inject plan_facts returning path=3 so cost_fit records plain's CostRecord (strata_from=1536) for (b) too.
      auto* orig_pf = delegated->plan_facts;
      delegated->plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) -> int {
        *out = {};
        out->path = 3;
        out->resident = double(g_used_experts ? int(g_used_experts) - 1 : g_model_experts);
        out->link = 1e12;
        out->cpu_dot[0] = 1e12;
        out->cpu_dot[1] = 1e12;
        if (g_open_calls >= 1) g_measured = 3072;
        return 0;
      };
      Engine e;
      const bool loaded = e.load(packed_dflash, eo, &err);
      delegated->plan_facts = orig_pf;
      const int eff_strata = loaded ? placed_strata(e) : -1;
      const auto toks = loaded ? tokens(e, 12, /*sampled=*/true) : std::vector<int32_t>{};
      check(loaded && std::string_view(e.drafter()) == "none" && eff_strata == 1536 &&
                g_opaque_options.find("strata_from=1536") != std::string::npos && toks == plain_sampled_ref,
            "h1 fresh cost_switch preserves plain strata_from=1536 across slow-drafter drop reopen (eff=" +
                std::to_string(eff_strata) + ", opts=" + g_opaque_options + "): " + err);
    }
    {  // (b) Recorded cost_fit=on,cost_switch=on + lookup-only reopen: recorded strata_from=1536 must survive
       //     restart_fit(false) when slow default lookup is disabled to reclaim gather VRAM.
      setup_h1_cost(3072, [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 2000 : 25000; });
      EngineOptions eo = base_opts();
      eo.max_ctx = 4096;
      eo.prefill_chunk = 0;
      eo.kv_method = "auto";
      eo.drafter = "none";
      eo.lookup = true;
      eo.lookup_given = false;
      eo.backend_options = "cost_fit=on,cost_switch=on";
      Engine e;
      // Load the same file whose plain cost record was written in (a) so load_cost_record hits strata_from=1536.
      const bool loaded = e.load(packed_dflash, eo, &err);
      const int eff_strata = loaded ? placed_strata(e) : -1;
      const auto toks = loaded ? tokens(e, 12, /*sampled=*/true) : std::vector<int32_t>{};
      check(loaded && e.lookup_widths().empty() && g_open_calls >= 2 && eff_strata == 1536 &&
                g_opaque_options.find("strata_from=1536") != std::string::npos && toks == plain_sampled_ref,
            "h1 recorded cost_switch preserves strata_from=1536 across lookup-only reopen (opens=" +
                std::to_string(g_open_calls) + ", eff=" + std::to_string(eff_strata) + ", opts=" + g_opaque_options +
                "): " + err);
    }
    {  // (c) expert_path=exact (cold_path_mapped) stays in backend options across lookup-only reopen (!drafter_changed)
       //     beside a named drafter, keeping fixed-seed output parity with plain decoding on expert_path=exact.
      reset_hooks();
      g_expert_caps = g_auto_cpu_path = true;
      g_mapped_experts = true;
      g_model_experts = 8;
      g_total_vram = 12ull << 30;
      const uint64_t reserve = plan::device_reserve(g_total_vram, os::gpu_memory_paged());
      g_target_bytes = 2ull << 30;
      g_expert_bytes = 64ull << 20;
      g_mtp_bytes = 256ull << 20;
      g_dflash_savings = 0;
      g_ws_per_row = 128ull << 10;
      g_est_runtime = true;
      g_mapped_read_bytes_per_ms = 1e12;
      g_est_gather_row = 32ull << 20;
      g_size_add_gather = true;
      // The device takes the splits the estimate gives (no allocator limit, and 32 MiB past the 20 MB the mock's
      // session runs over the estimate's at the drafter's split): the mapped path stands on the estimate's word.  A
      // refusal at a split that estimate fit would hand it back to plain decoding's own load instead
      // (doubt_mapped_path), whose CPU path then fails the load naming a split (run_main_elastic_tests' scenario 4).
      g_free_vram = g_target_bytes + (512ull << 20) + reserve + 8 * g_expert_bytes + (32ull << 20);
      g_round_delay_us_fn = [](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 2000;
        if (dk == 0 && w > 0) return 25000;  // slow lookup -> disabled with gather reclaim
        return 1000;                         // fast named mtp
      };
      EngineOptions eo = base_opts();
      eo.max_ctx = 128;
      eo.prefill_chunk = 128;
      eo.drafter = "mtp";
      eo.lookup = true;
      eo.lookup_given = false;
      Engine e;
      const bool loaded = e.load(tiny_base, eo, &err);
      const bool has_ep_adj = std::any_of(e.load_adjustments().begin(), e.load_adjustments().end(),
                                          [](const LoadAdjustment& a) { return a.kind == "expert_path"; });
      const bool has_ep_opt = g_opaque_options.find("expert_path=exact") != std::string::npos;
      const auto draft_toks = loaded ? tokens(e, 12, /*sampled=*/true) : std::vector<int32_t>{};
      EngineOptions plain_eo = eo;
      plain_eo.drafter = "none";
      plain_eo.speculative = false;
      plain_eo.lookup = false;
      plain_eo.lookup_given = true;
      plain_eo.backend_options = "expert_path=exact";
      Engine plain;
      const bool plain_ok = plain.load(tiny_base, plain_eo, &err);
      check(plain_ok, "h1 plain exact load: " + err);
      const auto plain_toks = plain_ok ? tokens(plain, 12, /*sampled=*/true) : std::vector<int32_t>{};
      check(loaded && plain_ok && std::string_view(e.drafter()) == "mtp" && e.lookup_widths().empty() &&
                g_open_calls >= 2 && has_ep_adj && has_ep_opt && draft_toks == plain_toks,
            "h1 expert_path=exact survives lookup-only reopen beside named drafter (opens=" +
                std::to_string(g_open_calls) + ", adj=" + std::to_string(has_ep_adj) +
                ", opts=" + g_opaque_options + "): " + err);
    }
    {  // (d1) Fresh probe handoff: seq_size fails right after freeze_auto_switch validated strata_from=1536.
       //      Must preserve the already-validated 1536 switch instead of stripping strata_from and opening at 3072.
      std::filesystem::remove_all(h1_dir, ec);
      std::filesystem::create_directories(h1_dir, ec);
      setup_h1_cost(1536, [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 2000 : 1000; });
      EngineOptions eo = base_opts();
      eo.max_ctx = 4096;
      eo.prefill_chunk = 0;
      eo.kv_method = "auto";
      eo.lookup = false;
      eo.lookup_given = true;
      eo.backend_options = "cost_fit=on,cost_switch=on";
      static bool s_fail_handoff = false;
      static int s_handoff_fails = 0;
      static int (*s_orig_sz)(flyx_bmodel*, const flyx_seq_layout*, flyx_seq_size*) = nullptr;
      s_fail_handoff = false;
      s_handoff_fails = 0;
      auto* orig_pf = delegated->plan_facts;
      s_orig_sz = delegated->seq_size;
      delegated->plan_facts = [](flyx_bmodel*, flyx_plan_facts*) -> int {
        if (g_open_calls == 1) {
          g_measured = 3072;
          s_fail_handoff = true;
        }
        return -1;
      };
      delegated->seq_size = [](flyx_bmodel* m, const flyx_seq_layout* l, flyx_seq_size* out) -> int {
        if (s_fail_handoff && g_open_calls == 1) {
          ++s_handoff_fails;
          g_err = "injected handoff seq_size failure";
          return -1;
        }
        return s_orig_sz(m, l, out);
      };
      Engine e;
      err.clear();
      const bool loaded = e.load(packed_dflash, eo, &err);
      delegated->plan_facts = orig_pf;
      delegated->seq_size = s_orig_sz;
      const int eff_strata = loaded ? placed_strata(e) : -1;
      check(loaded && s_handoff_fails >= 1 && eff_strata == 1536 &&
                g_opaque_options.find("strata_from=1536") != std::string::npos,
            "fresh probe handoff seq_size failure reuses already-validated strata_from=1536 (loaded=" +
                std::to_string(loaded) + ", fails=" + std::to_string(s_handoff_fails) +
                ", eff=" + std::to_string(eff_strata) + ", opts=" + g_opaque_options + "): " + err);
    }
    {  // (d2) Fresh probe handoff: seq_size fails during freeze_auto_switch too so no validated switch exists.
       //      Must fail the load instead of stripping strata_from and opening unfrozen at 3072.
      std::filesystem::remove_all(h1_dir, ec);
      std::filesystem::create_directories(h1_dir, ec);
      setup_h1_cost(1536, [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 2000 : 1000; });
      EngineOptions eo = base_opts();
      eo.max_ctx = 4096;
      eo.prefill_chunk = 0;
      eo.kv_method = "auto";
      eo.lookup = false;
      eo.lookup_given = true;
      eo.backend_options = "cost_fit=on,cost_switch=on";
      static bool s_fail_after_adv = false;
      static int s_adv_sz_fails = 0;
      static int (*s_orig_sz2)(flyx_bmodel*, const flyx_seq_layout*, flyx_seq_size*) = nullptr;
      static int (*s_orig_prep)(flyx_bmodel*, const flyx_seq_layout*, const flyx_strata_request*,
                                flyx_strata_report*) = nullptr;
      s_fail_after_adv = false;
      s_adv_sz_fails = 0;
      auto* orig_pf = delegated->plan_facts;
      s_orig_sz2 = delegated->seq_size;
      s_orig_prep = delegated->prepare_strata_advice;
      delegated->prepare_strata_advice = [](flyx_bmodel* m, const flyx_seq_layout* l, const flyx_strata_request* r,
                                            flyx_strata_report* o) -> int {
        if (g_open_calls == 1) {
          g_measured = 3072;
          s_fail_after_adv = true;
        }
        return s_orig_prep ? s_orig_prep(m, l, r, o) : -1;
      };
      delegated->plan_facts = [](flyx_bmodel*, flyx_plan_facts*) -> int { return -1; };
      delegated->seq_size = [](flyx_bmodel* m, const flyx_seq_layout* l, flyx_seq_size* out) -> int {
        if (s_fail_after_adv && g_open_calls == 1) {
          ++s_adv_sz_fails;
          g_err = "injected unfrozen handoff seq_size failure";
          return -1;
        }
        return s_orig_sz2(m, l, out);
      };
      Engine e;
      err.clear();
      const bool loaded = e.load(packed_dflash, eo, &err);
      delegated->prepare_strata_advice = s_orig_prep;
      delegated->plan_facts = orig_pf;
      delegated->seq_size = s_orig_sz2;
      check(!loaded && s_adv_sz_fails >= 1 &&
                err.find("injected unfrozen handoff seq_size failure") != std::string::npos,
            "fresh probe handoff seq_size failure without validated switch fails load instead of unfreezing precision "
            "(loaded=" +
                std::to_string(loaded) + ", fails=" + std::to_string(s_adv_sz_fails) +
                ", opts=" + g_opaque_options + "): " + err);
    }
    set_strata_dir(prev_dir);
    std::filesystem::remove_all(h1_dir, ec);
  }
  {
    std::error_code ec;
    std::filesystem::remove(packed_dflash, ec);
  }
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void test_offload_policy_reclaim_h2(const std::string& model) {
  const auto assets = std::filesystem::path(model).parent_path();
  const std::string tiny_base = (assets / "tiny_gguf.gguf").string();
  const std::string tiny_draft = (assets / "tiny_draft_q8.gguf").string();
  ScopedFakeClock fake_clock;
  const std::string packed_dflash =
      (std::filesystem::temp_directory_path() / ("elastic_load_h2_df-" + std::to_string(os::process_id()) + ".flyx"))
          .string();
  {
    ModelFile mf;
    std::string werr;
    check(mf.open(tiny_base, &werr) && mf.add(tiny_draft, &werr, {}, ModelFile::CompanionRole::Drafter) &&
              modelfile::write_packed(mf, {{"recommended", {{"drafter", {"dflash2"}}}}}, packed_dflash, &werr),
          "h2 write packed_dflash: " + werr);
  }
  auto run_dense_reclaim = [&](bool pinned_only, const char* label) {
    reset_hooks();
    g_total_vram = 16ull << 30;
    g_layer_caps = true;
    g_expert_caps = false;
    g_pinned_only_offload = pinned_only;
    g_model_experts = 8;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 256ull << 20;  // 8 dense layers = 2 GiB (256 MiB each)
    g_dflash_bytes = 512ull << 20;  // displaces 2 dense layers (6 of 8 resident with drafter, 8 of 8 without)
    g_dflash_savings = 0;
    g_session_bytes = 256ull << 20;
    g_ws_per_row = 128ull << 10;
    g_est_runtime = true;
    // Room for target (2 GiB) + 8 dense layers (2 GiB) + session (256 MiB) + ws (32 MiB) + 64 MiB slack:
    // With 512 MiB dflash2, 6 dense layers fit; reclaiming dflash2 promotes layers 6 -> 8 (512 MiB saved, ~26.8 ms at
    // default 20 GB/s DMA rate). Plain takes 30 ms, dflash2 w=4 takes 75 ms (~22.1 ms/tok at 60% accept): faster than
    // 30 ms without reclaim credit, much slower than 3.2 ms once pinned dense reclaim is priced!
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                  g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
    g_round_delay_us_fn = [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 30000 : 75000; };
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.kv_method = "exact";
    eo.kv_ram = int64_t(4ull << 30);
    eo.speculative = true;
    eo.lookup = false;
    eo.lookup_given = true;
    eo.plan_switch = "off";
    Engine e;
    std::string err;
    const bool loaded = e.load(packed_dflash, eo, &err);
    const int kept_layers = g_used_layers ? int(g_used_layers) - 1 : 8;
    check(loaded && std::string_view(e.drafter()) == "none" && kept_layers == 8 && g_open_calls == 2,
          std::string("h2 ") + label + " dense-layer reclaim disables slow drafter and promotes 6->8 layers (drafter=" +
              std::string(e.drafter()) + ", layers=" + std::to_string(kept_layers) +
              ", opens=" + std::to_string(g_open_calls) + "): " + err);
  };
  run_dense_reclaim(/*pinned_only=*/false, "pageable");
  run_dense_reclaim(/*pinned_only=*/true, "pinned-only");
  {  // Pageable dense offload with a pinned bounce ring: promoting the last offloaded layer (7 -> 8) releases both
     // the 256 MiB pageable image and the 256 MiB pinned bounce ring (512 MiB host capacity), but saves only 256 MiB
     // (~16.8 ms at default 16 GB/s) of per-token DMA, leaving plain_ms_est ~13.2 ms > 10.0 ms/tok dflash2 -> keeps
     // drafter. Pricing offload_pinned_bytes + offload_pageable_bytes would double-count the ring (~27.0 ms capped,
     // plain_ms_est ~3.0 ms) and falsely drop dflash2.
    reset_hooks();
    g_total_vram = 16ull << 30;
    g_layer_caps = true;
    g_expert_caps = false;
    g_pinned_only_offload = false;
    g_model_experts = 8;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 256ull << 20;
    g_layer_bounce_bytes = 256ull << 20;
    g_dflash_bytes = 256ull << 20;
    g_dflash_savings = 0;
    g_session_bytes = 256ull << 20;
    g_ws_per_row = 128ull << 10;
    g_est_runtime = true;
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 8 * g_expert_bytes +
                  g_session_bytes + 256 * g_ws_per_row + (64ull << 20);
    g_round_delay_us_fn = [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 30000 : 10000; };
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.kv_method = "exact";
    eo.kv_ram = int64_t(4ull << 30);
    eo.speculative = true;
    eo.lookup = false;
    eo.lookup_given = true;
    eo.plan_switch = "off";
    Engine e;
    std::string err;
    const bool loaded = e.load(packed_dflash, eo, &err);
    const int kept_layers = g_used_layers ? int(g_used_layers) - 1 : 8;
    check(loaded && std::string_view(e.drafter()) == "dflash2" && kept_layers == 7 && g_open_calls == 1,
          "h2 pageable bounce-ring capacity not double-counted as per-token DMA savings (drafter=" +
              std::string(e.drafter()) + ", layers=" + std::to_string(kept_layers) +
              ", opens=" + std::to_string(g_open_calls) + "): " + err);
  }
  {
    std::error_code ec;
    std::filesystem::remove(packed_dflash, ec);
  }
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void test_offload_policy_m1(const std::string& model) {
  const auto assets = std::filesystem::path(model).parent_path();
  const std::string tiny_base = (assets / "tiny_gguf.gguf").string();
  const std::string tiny_draft = (assets / "tiny_draft_q8.gguf").string();
  ScopedFakeClock fake_clock;
  const std::string packed_two =
      (std::filesystem::temp_directory_path() / ("elastic_load_m1_two-" + std::to_string(os::process_id()) + ".flyx"))
          .string();
  {
    ModelFile mf;
    std::string werr;
    check(mf.open(tiny_base, &werr) && mf.add(tiny_draft, &werr, {}, ModelFile::CompanionRole::Drafter) &&
              modelfile::write_packed(mf, {{"recommended", {{"drafter", {"dflash2", "mtp"}}}}}, packed_two, &werr),
          "m1 write packed_two: " + werr);
  }
  const std::string m1_dir =
      (std::filesystem::temp_directory_path() / ("elastic_load_m1-" + std::to_string(os::process_id()))).string();
  const char* prev_dir_env = std::getenv(env::kStrataProfileDir);
  const std::string prev_dir = prev_dir_env ? prev_dir_env : "";
  auto set_strata_dir = [](const std::string& v) {
#if defined(_WIN32)
    _putenv_s(env::kStrataProfileDir, v.c_str());
#else
    if (v.empty()) unsetenv(env::kStrataProfileDir);
    else setenv(env::kStrataProfileDir, v.c_str(), 1);
#endif
  };
  auto run_case = [&](bool lookup, bool lookup_given, bool want_lookup, const char* label) {
    std::error_code ec;
    std::filesystem::remove_all(m1_dir, ec);
    std::filesystem::create_directories(m1_dir, ec);
    set_strata_dir(m1_dir);
    reset_hooks();
    g_total_vram = 16ull << 30;
    g_expert_caps = true;
    g_mapped_experts = true;
    g_model_experts = 8;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 128ull << 20;
    g_dflash_bytes = 384ull << 20;
    g_dflash_savings = 0;
    g_mtp_bytes = 256ull << 20;
    g_ws_per_row = 128ull << 10;
    g_est_runtime = true;
    g_mapped_read_bytes_per_ms = 1e12;
    g_strata = true;
    g_measured = 1536;
    g_kv_row_bytes = g_seq_per_ctx_bytes = 512ull << 10;  // 4096 ctx = 2048 MiB -> auto_from < 4096
    g_copy_bytes = 64ull << 10;
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 6 * g_expert_bytes +
                  (768ull << 20) + 256 * g_ws_per_row + (64ull << 20);
    // dflash2 is slow -> advance() switches to mtp (fast); lookup is fast so default lookup stays enabled on mtp.
    g_round_delay_us_fn = [](int dk, int w, bool) {
      if (dk == 0 && w == 0) return 2000;
      if (dk == FLYX_BLOCK_DFLASH2) return 25000;
      return 300;
    };
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.prefill_chunk = 0;
    eo.kv_method = "auto";
    eo.kv_ram = int64_t(4ull << 30);
    eo.speculative = true;
    eo.lookup = lookup;
    eo.lookup_given = lookup_given;
    eo.plan_switch = "off";
    eo.backend_options = "cost_fit=on,cost_switch=on";
    Engine e;
    std::string err;
    const bool loaded = e.load(packed_two, eo, &err);
    const bool has_lookup = !e.lookup_widths().empty();
    const bool has_lk_adj = std::any_of(e.load_adjustments().begin(), e.load_adjustments().end(),
                                        [](const LoadAdjustment& a) { return a.kind == "lookup"; });
    check(loaded && std::string_view(e.drafter()) == "mtp" && has_lookup == want_lookup && !has_lk_adj,
          std::string("m1 ") + label + " preserved across cold cost_switch + advance() (drafter=" +
              std::string(e.drafter()) + ", has_lookup=" + std::to_string(has_lookup) +
              ", lk_adj=" + std::to_string(has_lk_adj) + "): " + err);
  };
  run_case(/*lookup=*/true, /*lookup_given=*/true, /*want_lookup=*/true, "explicit --lookup");
  run_case(/*lookup=*/false, /*lookup_given=*/true, /*want_lookup=*/false, "explicit --no-lookup");
  run_case(/*lookup=*/true, /*lookup_given=*/false, /*want_lookup=*/true, "default lookup");
  set_strata_dir(prev_dir);
  std::error_code ec;
  std::filesystem::remove_all(m1_dir, ec);
  std::filesystem::remove(packed_two, ec);
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void test_offload_policy_m4(const std::string& model) {
  const auto assets = std::filesystem::path(model).parent_path();
  const std::string tiny_base = (assets / "tiny_gguf.gguf").string();
  ScopedFakeClock fake_clock;
  auto run_m4 = [&](int64_t kv_ram, int kv_gpu, bool want_lookup, int want_kept, const char* label) {
    reset_hooks();
    g_total_vram = 16ull << 30;
    g_expert_caps = true;
    g_mapped_experts = true;
    g_strata = true;
    g_model_experts = 8;
    g_target_bytes = 2ull << 30;
    g_expert_bytes = 350ull << 20;
    g_seq_fixed_bytes = 128ull << 20;
    g_est_session = g_seq_fixed_bytes;
    g_est_gather_row = 12ull << 20;  // 16 rows = 192 MiB; disabling lookup saves 15*12 = 180 MiB/sess
    g_size_add_gather = true;
    g_kv_row_bytes = g_seq_per_ctx_bytes = 256ull << 10;  // 4096 ctx = 1024 MiB -> whole_bytes = 1344 MiB
    g_ws_per_row = 128ull << 10;
    g_est_runtime = true;
    g_mapped_read_bytes_per_ms = 1e3;  // slow cold reads so +1 expert reclaim beats 19.5 ms/tok blended lookup
    // After 6 experts (2100 MiB) + 32 MiB ws, 660 MiB remains: fits 2 tiered sessions (2 * 320 = 640 MiB)
    // but < 1 all-GPU session (whole_bytes = 1344 MiB), and cannot fit expert #7 (7*350 + 320 = 2770 > 2760).
    g_free_vram = plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_target_bytes + 6 * g_expert_bytes +
                  256 * g_ws_per_row + (660ull << 20);
    // Plain = 20 ms; lookup hit rate improves with width (w=3: 16.9, w=7: 15.6, w=15: 15.0 ms/tok -> blended 19.5 ms/tok).
    // 1 session saves 180 MiB (< 350 MiB, 0 experts) -> keeps uncapped lookup at 6 experts; 2 sessions save 360 MiB
    // (+1 expert, est ~11 ms) -> disables lookup and loads 7 experts.
    g_round_delay_us_fn = [](int dk, int w, bool) {
      if (dk == 0 && w == 0) return 20000;
      return 10000 + (w + 1) * 14375;
    };
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.prefill_chunk = 256;
    eo.kv_method = "exact";
    eo.kv_gpu = kv_gpu;
    eo.kv_ram = kv_ram;
    eo.speculative = true;
    eo.drafter = "none";
    eo.lookup = true;
    eo.lookup_given = false;
    eo.plan_switch = "off";
    eo.backend_options = "cost_fit=off";
    Engine e;
    std::string err;
    const bool loaded = e.load(tiny_base, eo, &err, /*session_limit=*/2);
    const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
    const bool has_lookup = !e.lookup_widths().empty();
    check(loaded && has_lookup == want_lookup && kept == want_kept,
          std::string("m4 ") + label + " (has_lookup=" + std::to_string(has_lookup) +
              ", kept=" + std::to_string(kept) + "): " + err);
  };
  // (a) 8 GiB host RAM: 2 tiered sessions fit -> 2*180 = 360 MiB reclaimed >= 350 MiB -> disables lookup, loads 7 exp.
  run_m4(/*kv_ram=*/int64_t(8ull << 30), /*kv_gpu=*/-1, /*want_lookup=*/false, /*want_kept=*/7,
         "two tiered sessions reclaim expert");
  // (b) 1500 MiB host RAM with kv_gpu=0: device fits 2 (660/320), host fits 1 (1500/1024) -> 1*180 < 350 -> keeps lookup.
  run_m4(/*kv_ram=*/int64_t(1500ull << 20), /*kv_gpu=*/0, /*want_lookup=*/true, /*want_kept=*/6,
         "host budget caps eval_sessions to 1");
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void test_pr129_review_fixes(const std::string& model, flyx_backend_api& delegated) {
  const ScopedFakeClock clock;
  auto list_pc_files = [](const std::string& d) {
    std::vector<std::filesystem::path> out;
    std::error_code lec;
    if (!std::filesystem::exists(d, lec)) return out;
    for (const auto& entry : std::filesystem::directory_iterator(d, lec)) {
      const std::string fn = entry.path().filename().string();
      if (fn.rfind("pass-compute-", 0) == 0 && fn.size() > 4 && fn.substr(fn.size() - 4) == ".txt")
        out.push_back(entry.path());
    }
    return out;
  };
  const uint64_t reserve16 = plan::device_reserve(16ull << 30, os::gpu_memory_paged());
  const uint64_t reserve24 = plan::device_reserve(24ull << 30, os::gpu_memory_paged());
  std::string err;

  // Item 1 (Gate 4): Plain vs named drafter pass-boundary parity on a 260-token prompt (256 + 4 tail).
  // (a) Constrained resident model where K/V spills at wide (target_resident_auto == true): both plain and --drafter
  //     mtp use unmerged_chunk_ == 256, split 260 identically as {256, 4}, and emit identical greedy tokens.
  // (b) Unconstrained resident model where K/V fits at wide (target_resident_auto == false): both plain and --drafter
  //     mtp keep wide == 1024 (1 open, 0 probes), run {260}, and emit identical greedy tokens.
  for (const bool constrained : {true, false}) {
    auto run_g4 = [&](const std::string& drafter) {
      reset_hooks();
      g_layer_caps = true;
      g_target_bytes = 4ull << 30;
      g_expert_bytes = 512ull << 20;  // 8 layers = 4 GiB, whole = 8 GiB
      g_mtp_bytes = 128ull << 20;
      g_ws_per_row = 512ull << 10;
      g_seq_fixed_bytes = 640ull << 20;
      g_seq_per_ctx_bytes = g_kv_row_bytes = 160ull << 10;  // 4096 ctx = 640 MiB K/V
      g_est_runtime = true;
      g_est_session = g_seq_fixed_bytes;
      g_strata = true;
      g_total_vram = 16ull << 30;
      g_free_vram = reserve16 + g_target_bytes + 8 * g_expert_bytes + g_seq_fixed_bytes + 256 * g_ws_per_row +
                    (constrained ? (400ull << 20) : (2048ull << 20));
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 4096;
      eo.ctx_given = true;
      eo.kv_ram = int64_t(4ull << 30);
      eo.speculative = (drafter != "none");
      eo.drafter = drafter;
      eo.backend_options = "strata_from=1024";
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      const int opens = g_open_calls;
      const int chunk = loaded ? e.prefill_chunk() : 0;
      g_pass_rows.clear();
      const auto toks = loaded ? tokens(e, 260) : std::vector<int32_t>{};
      const auto passes = g_pass_rows;
      return std::tuple{loaded, opens, chunk, passes, toks, err};
    };
    const auto plain = run_g4("none");
    const auto mtp = run_g4("mtp");
    const std::string tag = constrained ? "constrained resident" : "unconstrained resident";
    const std::vector<int> want_passes = constrained ? std::vector<int>{256, 4} : std::vector<int>{260};
    check(std::get<0>(plain) && std::get<0>(mtp) && std::get<3>(plain) == want_passes &&
              std::get<3>(mtp) == want_passes && !std::get<4>(plain).empty() &&
              std::get<4>(plain) == std::get<4>(mtp),
          "Gate 4 (" + tag + "): plain and named drafter split 260-token prompt identically and match tokens (" +
              "plain chunk=" + std::to_string(std::get<2>(plain)) + " passes=" +
              std::to_string(std::get<3>(plain).size()) + ", mtp chunk=" + std::to_string(std::get<2>(mtp)) +
              " passes=" + std::to_string(std::get<3>(mtp).size()) + "): " + std::get<5>(plain) + " / " +
              std::get<5>(mtp));
    if (!constrained) {
      check(std::get<1>(plain) == 1 && std::get<1>(mtp) == 1 && std::get<2>(plain) >= 1024 && std::get<2>(mtp) >= 1024,
            "unconstrained resident: both plain and mtp stay at >= wide (1024) in 1 open (plain opens=" +
                std::to_string(std::get<1>(plain)) + " chunk=" + std::to_string(std::get<2>(plain)) +
                ", mtp opens=" + std::to_string(std::get<1>(mtp)) + " chunk=" + std::to_string(std::get<2>(mtp)) + ")");
    }
  }

  // Item 2a: Roomy 24 GB GPU with wide = 4096 and large fixed workspace (200 MiB): preserves wide = 4096, 100% GPU
  // K/V, 1 open, and 0 probes for both --kv-ram 0 and default --kv-ram.
  for (const int64_t kv_ram : {int64_t(0), int64_t(32ull << 30)}) {
    reset_hooks();
    g_layer_caps = true;
    g_target_bytes = 4ull << 30;
    g_expert_bytes = 512ull << 20;  // whole = 8 GiB; free - weights = 14 GiB -> auto_prefill_rows == 4096
    g_ws_fixed = 200ull << 20;
    g_ws_per_row = 256ull << 10;
    g_seq_fixed_bytes = 64ull << 20;
    g_seq_per_ctx_bytes = g_kv_row_bytes = 16ull << 10;  // 4096 ctx = 64 MiB K/V (fits easily beside wide=4096)
    g_est_runtime = true;
    g_est_session = g_seq_fixed_bytes;
    g_strata = true;
    g_total_vram = 24ull << 30;
    g_free_vram = reserve24 + (20ull << 30);
    delegated.link_rate = hook_link_rate;
    g_link_rate_bytes_per_ms = 50e6;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.ctx_given = true;
    eo.kv_ram = kv_ram;
    eo.speculative = false;
    eo.drafter = "none";
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    delegated.link_rate = nullptr;
    int timed = 0;
    for (const int n : g_pass_rows)
      if (n >= 256) ++timed;
    check(loaded && g_open_calls == 1 && timed == 0 && e.prefill_chunk() == 4096 &&
              e.kv_layout().device_positions >= 4096,
          "roomy 24 GB resident (kv_ram=" + std::to_string(kv_ram >> 30) +
              " GiB): preserves wide=4096 and 100% GPU K/V with 0 probes in 1 open (chunk=" +
              std::to_string(loaded ? e.prefill_chunk() : -1) + ", dev_pos=" +
              std::to_string(loaded ? e.kv_layout().device_positions : -1) + ", opens=" +
              std::to_string(g_open_calls) + ", timed=" + std::to_string(timed) + "): " + err);
  }

  // Item 2b: Tight resident model with large fixed workspace (256 MiB) + small per-row workspace (128 KiB):
  // widen_prefill prices via prefill_row_bytes (not 4x fixed ws) and post-refit place_in_room re-expands K/V so
  // device_positions and session_bytes match a direct --prefill-chunk 1024 load with zero stranded GPU K/V.
  {
    const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
    const std::string dir = (std::filesystem::temp_directory_path() / "flyx-pr129-fixedws").string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    set_profile_dir(dir);
    delegated.link_rate = hook_link_rate;
    auto run_fixed_ws = [&](int explicit_chunk) {
      reset_hooks();
      g_layer_caps = true;
      g_target_bytes = 4ull << 30;
      g_expert_bytes = 512ull << 20;
      g_ws_fixed = 256ull << 20;
      g_ws_per_row = 128ull << 10;  // 256r -> 288 MiB, 1024r -> 384 MiB (+96 MiB, NOT +864 MiB)
      g_seq_fixed_bytes = 64ull << 20;
      g_seq_per_ctx_bytes = g_kv_row_bytes = 128ull << 10;  // 4096 ctx = 512 MiB K/V
      g_est_runtime = true;
      g_est_session = g_seq_fixed_bytes;
      g_strata = true;
      g_total_vram = 16ull << 30;
      // 384 MiB left for K/V at 256r (3072 pos); 288 MiB left at 1024r (2304 pos < 4096 -> spills at wide).
      g_free_vram = reserve16 + g_target_bytes + 8 * g_expert_bytes + g_seq_fixed_bytes + g_ws_fixed +
                    256 * g_ws_per_row + (384ull << 20);
      g_link_rate_bytes_per_ms = 50e6;
      g_pass_ms = {{256, 150}, {512, 160}, {1024, 170}};
      g_pass_ms_mock = true;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 4096;
      eo.ctx_given = true;
      eo.prefill_chunk = explicit_chunk;
      eo.kv_ram = int64_t(4ull << 30);
      eo.speculative = false;
      eo.drafter = "none";
      eo.backend_options = "strata_from=1024";
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      g_pass_ms_mock = false;
      g_pass_ms.clear();
      return std::tuple{loaded, loaded ? e.prefill_chunk() : -1, loaded ? e.kv_layout().device_positions : -1,
                        loaded ? e.full_session().size.device : uint64_t(0), err};
    };
    const auto direct = run_fixed_ws(1024);
    const auto auto_w = run_fixed_ws(0);
    delegated.link_rate = nullptr;
    set_profile_dir(saved_dir);
    std::filesystem::remove_all(dir, ec);
    check(std::get<0>(direct) && std::get<0>(auto_w) && std::get<1>(auto_w) == 1024 &&
              std::get<2>(auto_w) == std::get<2>(direct) && std::get<3>(auto_w) == std::get<3>(direct),
          "fixed-workspace resident widening matches direct --prefill-chunk 1024 GPU K/V with zero stranded VRAM "
          "(auto chunk=" +
              std::to_string(std::get<1>(auto_w)) + " pos=" + std::to_string(std::get<2>(auto_w)) +
              ", direct pos=" + std::to_string(std::get<2>(direct)) + "): " + std::get<4>(auto_w));
  }

  // Item 2c: --ctx max shortened below trained_ctx under resident_auto (priced_cut) still widens past 256 rows.
  {
    const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
    const std::string dir = (std::filesystem::temp_directory_path() / "flyx-pr129-ctxmax").string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    set_profile_dir(dir);
    delegated.link_rate = hook_link_rate;
    reset_hooks();
    g_layer_caps = true;
    g_target_bytes = 4ull << 30;
    g_expert_bytes = 512ull << 20;
    g_ws_per_row = 256ull << 10;
    g_seq_fixed_bytes = 64ull << 20;
    g_seq_per_ctx_bytes = g_kv_row_bytes = 128ull << 10;
    g_est_runtime = true;
    g_est_session = g_seq_fixed_bytes;
    g_strata = true;
    g_total_vram = 16ull << 30;
    g_free_vram = reserve16 + g_target_bytes + 8 * g_expert_bytes + g_seq_fixed_bytes + 256 * g_ws_per_row +
                  (320ull << 20);  // 2560 pos at 256r; 1024r takes +192 MiB -> 1024 pos (spills at trained_ctx)
    g_link_rate_bytes_per_ms = 50e6;
    g_pass_ms = {{256, 150}, {512, 160}, {1024, 170}};
    g_pass_ms_mock = true;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.ctx_given = true;
    eo.ctx_max = true;
    // Cap host K/V RAM tightly so --ctx max shortens opt_.max_ctx below trained_ctx (asked_ctx != opt_.max_ctx)
    // while still remaining >= 2048 tokens so 1024-row widening applies.
    eo.kv_ram = int64_t(128ull << 20);
    eo.speculative = false;
    eo.drafter = "none";
    eo.backend_options = "strata_from=1024";
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    g_pass_ms_mock = false;
    g_pass_ms.clear();
    delegated.link_rate = nullptr;
    set_profile_dir(saved_dir);
    std::filesystem::remove_all(dir, ec);
    check(loaded && e.prefill_chunk() > 256,
          "--ctx max shortened under resident_auto (priced_cut) still widens past 256 rows (ctx=" +
              std::to_string(loaded ? e.options().max_ctx : -1) + ", chunk=" +
              std::to_string(loaded ? e.prefill_chunk() : -1) + "): " + err);
  }

  // Item 5b: Drafted model with --joint-fit on and 64 MiB persistent lazy prefill-module drop must NOT double-credit
  // refit_vram_paid_ into joint_fit_of (cold Load 1 == warm Load 2).
  {
    const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
    const std::string dir = (std::filesystem::temp_directory_path() / "flyx-pr129-jointcredit").string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    set_profile_dir(dir);
    delegated.link_rate = hook_link_rate;
    delegated.set_expert_residency = hook_set_residency;
    auto run_jf = [&]() {
      reset_hooks();
      g_expert_caps = g_mapped_experts = true;
      g_model_experts = 8;
      g_target_bytes = 4ull << 30;
      g_expert_bytes = 256ull << 20;
      g_mtp_bytes = 128ull << 20;
      g_ws_per_row = 256ull << 10;
      g_seq_fixed_bytes = 64ull << 20;
      g_seq_per_ctx_bytes = g_kv_row_bytes = 128ull << 10;
      g_est_runtime = true;
      g_est_session = g_seq_fixed_bytes;
      g_strata = true;
      g_total_vram = 16ull << 30;
      g_free_vram = reserve16 + g_target_bytes + 6 * g_expert_bytes + g_mtp_bytes + g_seq_fixed_bytes +
                    256 * g_ws_per_row + (256ull << 20);
      g_link_rate_bytes_per_ms = 16e6;
      g_pass_ms = {{256, 28}, {512, 45}, {1024, 110}};
      g_pass_ms_mock = true;
      g_prefill_module_bytes = 64ull << 20;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 4096;
      eo.ctx_given = true;
      eo.kv_ram = int64_t(4ull << 30);
      eo.speculative = true;
      eo.drafter = "mtp";
      eo.joint_fit = "on";
      eo.backend_options = "strata_from=1024";
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      g_pass_ms_mock = false;
      g_pass_ms.clear();
      return std::tuple{loaded, int(g_used_experts) - 1, loaded ? e.prefill_chunk() : 0, err};
    };
    const auto jf_cold = run_jf();
    const auto jf_warm = run_jf();
    delegated.link_rate = nullptr;
    delegated.set_expert_residency = nullptr;
    set_profile_dir(saved_dir);
    std::filesystem::remove_all(dir, ec);
    check(std::get<0>(jf_cold) && std::get<0>(jf_warm) && std::get<1>(jf_cold) == std::get<1>(jf_warm) &&
              std::get<2>(jf_cold) == std::get<2>(jf_warm),
          "drafted --joint-fit on with 64 MiB lazy module drop does not double-credit VRAM (cold " +
              std::to_string(std::get<1>(jf_cold)) + "@" + std::to_string(std::get<2>(jf_cold)) + ", warm " +
              std::to_string(std::get<1>(jf_warm)) + "@" + std::to_string(std::get<2>(jf_warm)) + "): " +
              std::get<3>(jf_cold));
  }

  // Item 6a: Runtime staleness self-healing (Engine::observe_prefill_compute): a bogus cached curve (500/600/700 ms)
  // survives 2 consecutive mismatched clean full-width prompts and is automatically deleted on the 3rd.
  {
    const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
    const std::string dir = (std::filesystem::temp_directory_path() / "flyx-pr129-stale").string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    set_profile_dir(dir);
    delegated.link_rate = hook_link_rate;
    auto setup_stale = [&]() {
      reset_hooks();
      g_layer_caps = true;
      g_target_bytes = 4ull << 30;
      g_expert_bytes = 512ull << 20;
      g_ws_per_row = 512ull << 10;
      g_seq_fixed_bytes = 640ull << 20;
      g_seq_per_ctx_bytes = g_kv_row_bytes = 160ull << 10;
      g_est_runtime = true;
      g_est_session = g_seq_fixed_bytes;
      g_strata = true;
      g_total_vram = 16ull << 30;
      // 560 MiB above 256r: at 1024r (+384 MiB ws), 176 MiB remains -> 1024 GPU K/V positions (< 4096 so resident_auto
      // triggers, and >= 1024 so clean 1024-token prompts stay in resident K/V for observe_prefill_compute).
      g_free_vram = reserve16 + g_target_bytes + 8 * g_expert_bytes + g_seq_fixed_bytes + 256 * g_ws_per_row +
                    (560ull << 20);
      g_link_rate_bytes_per_ms = 50e6;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 4096;
      eo.ctx_given = true;
      eo.kv_ram = int64_t(4ull << 30);
      eo.speculative = false;
      eo.drafter = "none";
      eo.backend_options = "strata_from=1024";
      return eo;
    };
    {
      EngineOptions eo = setup_stale();
      g_pass_ms = {{256, 150}, {512, 160}, {1024, 170}};
      g_pass_ms_mock = true;
      Engine seed_e;
      err.clear();
      check(seed_e.load(model, eo, &err), "stale self-heal seed load: " + err);
      g_pass_ms_mock = false;
      g_pass_ms.clear();
    }
    const auto files = list_pc_files(dir);
    check(files.size() == 1, "stale self-heal seeded 1 pass-compute file");
    if (!files.empty()) {
      std::string key_line;
      {
        std::ifstream in(files[0]);
        std::getline(in, key_line);
      }
      {
        std::ofstream out(files[0], std::ios::trunc);
        out << key_line << "\n256 5000\n512 6000\n1024 7000\n";
      }
      EngineOptions eo = setup_stale();
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      check(loaded && g_open_calls == 1, "stale self-heal warm load hits seeded cache in 1 open: " + err);
      if (loaded) {
        const int prompt_len = e.prefill_chunk();
        g_pass_ms = {{prompt_len, 5}};
        g_pass_ms_mock = true;
        auto run_clean = [&]() {
          Session s(&e);
          std::string gerr;
          if (!s.init(&gerr)) return false;
          GenerateRequest rq;
          rq.prompt.assign(size_t(prompt_len), 1);
          rq.max_new_tokens = 1;
          rq.sampling.temperature = 0;
          GenerateResult res;
          return generate(s, rq, {}, &res, &gerr) == 0;
        };
        const bool p1 = run_clean();
        const bool exists1 = std::filesystem::exists(files[0], ec);
        const bool p2 = run_clean();
        const bool exists2 = std::filesystem::exists(files[0], ec);
        const bool p3 = run_clean();
        const bool exists3 = std::filesystem::exists(files[0], ec);
        g_pass_ms_mock = false;
        g_pass_ms.clear();
        check(p1 && p2 && p3 && exists1 && exists2 && !exists3,
              "observe_prefill_compute keeps stale cache for 2 prompts and deletes on 3rd (exists: " +
                  std::to_string(exists1) + ", " + std::to_string(exists2) + ", " + std::to_string(exists3) + ")");
      }
    }
    delegated.link_rate = nullptr;
    set_profile_dir(saved_dir);
    std::filesystem::remove_all(dir, ec);
  }

  // Item 6b: --ctx 256 where auto_prefill_rows would be 1024 must emit NO bogus "prefill_chunk" load adjustment
  // and run 0 probes in 1 open.
  {
    reset_hooks();
    g_layer_caps = true;
    g_target_bytes = 4ull << 30;
    g_expert_bytes = 512ull << 20;
    g_ws_per_row = 512ull << 10;
    g_seq_fixed_bytes = 640ull << 20;
    g_seq_per_ctx_bytes = g_kv_row_bytes = 160ull << 10;
    g_est_runtime = true;
    g_est_session = g_seq_fixed_bytes;
    g_strata = true;
    g_total_vram = 16ull << 30;
    g_free_vram = reserve16 + g_target_bytes + 8 * g_expert_bytes + g_seq_fixed_bytes + 256 * g_ws_per_row +
                  (400ull << 20);
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 256;
    eo.ctx_given = true;
    eo.kv_ram = int64_t(4ull << 30);
    eo.speculative = false;
    eo.drafter = "none";
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    const auto& adj = e.load_adjustments();
    const bool has_pf_adj = std::any_of(adj.begin(), adj.end(),
                                        [](const LoadAdjustment& a) { return a.kind == "prefill_chunk"; });
    int timed = 0;
    for (const int n : g_pass_rows)
      if (n >= 256) ++timed;
    check(loaded && g_open_calls == 1 && timed == 0 && !has_pf_adj,
          "--ctx 256 emits no bogus prefill_chunk load adjustment (chunk=" +
              std::to_string(loaded ? e.prefill_chunk() : -1) + ", opens=" + std::to_string(g_open_calls) +
              ", timed=" + std::to_string(timed) + ", has_adj=" + std::to_string(has_pf_adj) + "): " + err);
  }

  // SWA model whose session device bytes grow with prefill rows under --kv-method exact. widen_prefill prices
  // session_row_bytes on the original open after the probe restores its workspace. When post-lowering workspace
  // exceeds the pre-lowering estimate (g_widen_extra_ws > 0), it re-places K/V into the live sessions_room.
  {
    const std::string dir = (std::filesystem::temp_directory_path() / "flyx-swa-widen-test").string();
    const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    set_profile_dir(dir);
    delegated.link_rate = hook_link_rate;
    auto setup_swa = [&]() {
      reset_hooks();
      g_layer_caps = true;
      g_target_bytes = 4ull << 30;
      g_expert_bytes = 512ull << 20;
      g_ws_per_row = 512ull << 10;
      g_seq_row_bytes = 128ull << 10;  // +96 MiB per session from 256 -> 1024 rows (SWA rings/stagings)
      g_seq_fixed_bytes = 640ull << 20;
      g_seq_per_ctx_bytes = g_kv_row_bytes = 160ull << 10;
      g_est_runtime = true;
      g_est_session = g_seq_fixed_bytes;
      g_strata = true;
      g_total_vram = 16ull << 30;
      // 900 MiB above fixed + 256r ws: at 256r places 5120 (< 8192) exact GPU K/V positions; widening to 1024r takes
      // +384 MiB ws (leaving 516 MiB), where ignoring +96 MiB SWA growth places 3072 positions (480 + 96 = 576 > 516
      // -> refit_workspace fails and cascades reloads), whereas pricing session_row_bytes places 2048 (320 + 96 = 416
      // <= 516 -> widens in 1 refit open).
      g_free_vram = reserve16 + g_target_bytes + 8 * g_expert_bytes + g_seq_fixed_bytes + 256 * g_ws_per_row +
                    (900ull << 20);
      g_link_rate_bytes_per_ms = 500e6;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 8192;
      eo.ctx_given = true;
      eo.kv_method = "exact";
      eo.kv_ram = int64_t(4ull << 30);
      eo.speculative = false;
      eo.drafter = "none";
      return eo;
    };
    int cold_chunk = 0, cold_pos = 0, cold_opens = 0;
    {
      EngineOptions eo = setup_swa();
      g_pass_ms = {{256, 80}, {512, 85}, {1024, 90}};
      g_pass_ms_mock = true;
      Engine cold_e;
      err.clear();
      const bool ok = cold_e.load(model, eo, &err);
      g_pass_ms_mock = false;
      g_pass_ms.clear();
      cold_opens = g_open_calls;
      cold_chunk = ok ? cold_e.prefill_chunk() : -1;
      cold_pos = ok ? cold_e.kv_layout().device_positions : -1;
      check(ok && cold_opens == 1 && cold_chunk == 1024 && cold_pos > 0 && cold_pos < 8192,
            "SWA exact cold load widens to 1024 rows in one open (opens=" +
                std::to_string(cold_opens) + ", chunk=" + std::to_string(cold_chunk) +
                ", pos=" + std::to_string(cold_pos) + "): " + err);
    }
    {
      EngineOptions eo = setup_swa();
      Engine warm_e;
      err.clear();
      const bool ok = warm_e.load(model, eo, &err);
      const int warm_chunk = ok ? warm_e.prefill_chunk() : -1;
      const int warm_pos = ok ? warm_e.kv_layout().device_positions : -1;
      check(ok && g_open_calls == 1 && warm_chunk == cold_chunk && warm_pos == cold_pos,
            "SWA exact warm load matches the cold load in one open (opens=" + std::to_string(g_open_calls) +
                ", chunk=" + std::to_string(warm_chunk) + ", pos=" + std::to_string(warm_pos) + "): " + err);
    }
    {
      // Live refit_workspace re-placement fallback: post-lowering workspace is 128 MiB larger than pre-lowering
      // estimate (516 - 128 = 388 < 416 MiB), so initial refit_workspace fails; widen_prefill re-places K/V into
      // live sessions_room (1024 positions: 160 + 96 = 256 <= 388 MiB) with no reload.
      EngineOptions eo = setup_swa();
      g_widen_extra_ws = 128ull << 20;
      Engine live_e;
      err.clear();
      const bool ok = live_e.load(model, eo, &err);
      const int live_chunk = ok ? live_e.prefill_chunk() : -1;
      const int live_pos = ok ? live_e.kv_layout().device_positions : -1;
      check(ok && g_open_calls == 1 && live_chunk == 1024 && live_pos > 0 && live_pos < cold_pos,
            "widen_prefill re-places K/V into live sessions_room when post-lowering ws exceeds estimate (opens=" +
                std::to_string(g_open_calls) + ", chunk=" + std::to_string(live_chunk) +
                ", pos=" + std::to_string(live_pos) + ", cold_pos=" + std::to_string(cold_pos) + "): " + err);
    }
    delegated.link_rate = nullptr;
    set_profile_dir(saved_dir);
    std::filesystem::remove_all(dir, ec);
  }

  // PR #129 re-review Item B1: observe_prefill_compute must NOT invalidate a cached curve on long prompts
  // (> max probed depth, where real models accumulate quadratic attention) while still self-healing on
  // comparable-depth prompts inside [min_probed..max_probed].
  {
    const std::string dir = (std::filesystem::temp_directory_path() / "flyx-pc-depth-test").string();
    const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    set_profile_dir(dir);
    delegated.link_rate = hook_link_rate;
    auto setup_depth = [&]() {
      reset_hooks();
      g_layer_caps = true;
      g_target_bytes = 4ull << 30;
      g_expert_bytes = 512ull << 20;
      g_ws_per_row = 512ull << 10;
      g_seq_fixed_bytes = 640ull << 20;
      g_seq_per_ctx_bytes = g_kv_row_bytes = 160ull << 10;
      g_est_runtime = true;
      g_est_session = g_seq_fixed_bytes;
      g_strata = true;
      g_total_vram = 16ull << 30;
      // 760 MiB above 256r: at 1024r (+384 MiB ws), 376 MiB remains -> >= 2048 GPU K/V positions (< 4096 so
      // resident_auto triggers and probes {256, 512, 1024}, while 2048-token prompts fit in resident K/V).
      g_free_vram = reserve16 + g_target_bytes + 8 * g_expert_bytes + g_seq_fixed_bytes + 256 * g_ws_per_row +
                    (760ull << 20);
      g_link_rate_bytes_per_ms = 50e6;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 4096;
      eo.ctx_given = true;
      eo.kv_ram = int64_t(4ull << 30);
      eo.speculative = false;
      eo.drafter = "none";
      eo.backend_options = "strata_from=2048";
      return eo;
    };
    {
      EngineOptions eo = setup_depth();
      g_pass_ms = {{256, 150}, {512, 160}, {1024, 170}};
      g_pass_ms_mock = true;
      Engine seed_e;
      err.clear();
      check(seed_e.load(model, eo, &err), "depth-bound seed load: " + err);
      g_pass_ms_mock = false;
      g_pass_ms.clear();
    }
    const auto files = list_pc_files(dir);
    check(files.size() == 1, "depth-bound seeded 1 pass-compute file");
    if (!files.empty()) {
      std::string key_line;
      {
        std::ifstream in(files[0]);
        std::getline(in, key_line);
      }
      {
        std::ofstream out(files[0], std::ios::trunc);
        out << key_line << "\n256 5000\n512 6000\n1024 7000\n";
      }
      EngineOptions eo = setup_depth();
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      check(loaded && g_open_calls == 1 && e.prefill_chunk() == 1024 && e.kv_layout().device_positions >= 2048,
            "depth-bound warm load hits cache with >=2048 GPU K/V positions: " + err);
      if (loaded) {
        g_pass_ms = {{1024, 5}};
        g_pass_ms_mock = true;
        auto run_prompt = [&](int len) {
          Session s(&e);
          std::string gerr;
          if (!s.init(&gerr)) return false;
          GenerateRequest rq;
          rq.prompt.assign(size_t(len), 1);
          rq.max_new_tokens = 1;
          rq.sampling.temperature = 0;
          GenerateResult res;
          return generate(s, rq, {}, &res, &gerr) == 0;
        };
        bool ok_long = true;
        for (int i = 0; i < 4; ++i) ok_long = ok_long && run_prompt(2048);
        const bool kept_after_long = std::filesystem::exists(files[0], ec);
        check(ok_long && kept_after_long,
              "observe_prefill_compute ignores prompts longer than probed max_rows (2048 > 1024)");
        bool ok_short = true;
        for (int i = 0; i < 3; ++i) ok_short = ok_short && run_prompt(1024);
        g_pass_ms_mock = false;
        g_pass_ms.clear();
        const bool deleted_after_probed = !std::filesystem::exists(files[0], ec);
        check(ok_short && deleted_after_probed,
              "observe_prefill_compute still invalidates on 3 comparable-depth (1024-token) prompts");
      }
    }
    delegated.link_rate = nullptr;
    set_profile_dir(saved_dir);
    std::filesystem::remove_all(dir, ec);
  }

  // PR #129 re-review Item B2: observe_prefill_compute must NOT invalidate downward (diff < 0) when cached compute
  // is clamped to 0 ms (overlapped DMA hiding compute), while still allowing upward invalidation (diff > 0).
  {
    const std::string dir = (std::filesystem::temp_directory_path() / "flyx-pc-zero-test").string();
    const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    set_profile_dir(dir);
    delegated.link_rate = hook_link_rate;
    auto setup_zero = [&]() {
      reset_hooks();
      g_layer_caps = true;
      g_target_bytes = 4ull << 30;
      g_expert_bytes = 1024ull << 20;  // 1 GiB/layer so 6 of 8 fit cleanly (7th needs 1024 MiB > 560 MiB)
      g_ws_per_row = 512ull << 10;
      g_seq_fixed_bytes = 640ull << 20;
      g_seq_per_ctx_bytes = g_kv_row_bytes = 160ull << 10;
      g_est_runtime = true;
      g_est_session = g_seq_fixed_bytes;
      g_strata = true;
      g_total_vram = 16ull << 30;
      // Fits 6 of 8 dense layers (2 layers = 2 GiB streamed per pass) + 1024r ws + >=1024 GPU K/V positions.
      // At 5 GB/s link rate, 2 GiB streamed = ~429 ms expected_ms even with 0 ms cached compute; mock prefill
      // deterministically drives both downward (5 ms, diff ~ -424 ms < -thresh) and upward (900 ms, diff ~ +470 ms).
      g_free_vram = reserve16 + g_target_bytes + 6 * g_expert_bytes + g_seq_fixed_bytes + 256 * g_ws_per_row +
                    (560ull << 20);
      g_link_rate_bytes_per_ms = 5e6;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 4096;
      eo.ctx_given = true;
      eo.kv_ram = int64_t(4ull << 30);
      eo.speculative = false;
      eo.drafter = "none";
      eo.backend_options = "strata_from=1024";
      return eo;
    };
    {
      EngineOptions eo = setup_zero();
      g_pass_ms = {{256, 80}, {512, 85}, {1024, 90}};
      g_pass_ms_mock = true;
      Engine seed_e;
      err.clear();
      check(seed_e.load(model, eo, &err), "zero-clamp seed load: " + err);
      g_pass_ms_mock = false;
      g_pass_ms.clear();
    }
    const auto files = list_pc_files(dir);
    check(files.size() == 1, "zero-clamp seeded 1 pass-compute file");
    if (!files.empty()) {
      std::string key_line;
      {
        std::ifstream in(files[0]);
        std::getline(in, key_line);
      }
      {
        std::ofstream out(files[0], std::ios::trunc);
        out << key_line << "\n256 0\n512 0\n1024 0\n";
      }
      EngineOptions eo = setup_zero();
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      check(loaded && g_open_calls == 1 && e.kv_layout().device_positions >= e.prefill_chunk(),
            "zero-clamp warm load hits cache (opens=" + std::to_string(g_open_calls) +
                ", pos=" + std::to_string(loaded ? e.kv_layout().device_positions : -1) +
                ", chunk=" + std::to_string(loaded ? e.prefill_chunk() : -1) + "): " + err);
      if (loaded) {
        const int prompt_len = e.prefill_chunk();
        auto run_mocked = [&](int mock_ms, int count) {
          g_pass_ms = {{prompt_len, mock_ms}};
          g_pass_ms_mock = true;
          bool ok = true;
          for (int i = 0; i < count; ++i) {
            Session s(&e);
            std::string gerr;
            if (!s.init(&gerr)) {
              ok = false;
              break;
            }
            GenerateRequest rq;
            rq.prompt.assign(size_t(prompt_len), 1);
            rq.max_new_tokens = 1;
            rq.sampling.temperature = 0;
            GenerateResult res;
            if (generate(s, rq, {}, &res, &gerr) != 0) ok = false;
          }
          g_pass_ms_mock = false;
          g_pass_ms.clear();
          return ok;
        };
        const bool ok_down = run_mocked(5, 4);
        check(ok_down && std::filesystem::exists(files[0], ec),
              "observe_prefill_compute skips downward invalidation when cached compute is clamped to 0 ms");
        const bool ok_up = run_mocked(900, 3);
        check(ok_up && !std::filesystem::exists(files[0], ec),
              "observe_prefill_compute still allows upward invalidation when cached compute is clamped to 0 ms");
      }
    }
    delegated.link_rate = nullptr;
    set_profile_dir(saved_dir);
    std::filesystem::remove_all(dir, ec);
  }
}

int run_main_elastic_tests(const char* argv0, const std::string& model, const EngineOptions& probe_eo,
                           flyx_backend_api& delegated, bool* run_trailing_cpu_tests);

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  // Isolate tests from the host machine's physical RAM, CMA, cgroup limits, and /proc/zoneinfo so results are
  // identical across 8 GB, 16 GB CI runners, and large workstations.
  const os::ScopedHostMemoryForTest default_host_mem([] {
    os::HostMemory m;
    m.total = m.host_total = 64ull << 30;
    m.available = m.host_available = 32ull << 30;
    m.min_free = 64ull << 20;
    m.watermark_headroom = 16ull << 20;
    m.process_rss = 128ull << 20;
    m.process_anon = 96ull << 20;
    m.process_file = 32ull << 20;
    return m;
  });
  if (argc < 2) {
    std::fprintf(stderr, "usage: elastic_load_test TINY_MODEL.flyx [BACKEND] | --plans TINY_MOE_MODEL [BACKEND]\n");
    return 2;
  }
  const bool plans_only = std::string_view(argv[1]) == "--plans", widths_only = std::string_view(argv[1]) == "--widths",
             qsa_only = std::string_view(argv[1]) == "--qsa", room_writer = std::string_view(argv[1]) == "--room-writer";
  const std::string saved_profile_dir = os::getenv_str(env::kStrataProfileDir);
  struct ProfileDirGuard {
    std::string saved;
    bool active = false;
    ~ProfileDirGuard() {
      if (active) set_profile_dir(saved);
    }
  } profile_dir_guard{saved_profile_dir, !room_writer};
  if (!room_writer) set_profile_dir("off");
  if ((plans_only || widths_only || qsa_only) && argc < 3) {
    std::fprintf(stderr, "usage: elastic_load_test --plans|--widths|--qsa TINY_MOE_MODEL [BACKEND]\n");
    return 2;
  }
  if (room_writer && argc < 6) {
    std::fprintf(stderr, "usage: elastic_load_test --room-writer MODEL DIR ITERS EXTRA_MIB [BACKEND]\n");
    return 2;
  }
  const std::string model = plans_only || widths_only || qsa_only || room_writer ? argv[2] : argv[1];
  const int backend_arg = room_writer ? 6 : (plans_only || widths_only || qsa_only ? 3 : 2);

  // Delegate execution to cpu_ref or CUDA while our hooks control VRAM, estimate_load, and FLYX_ERR_OOM.
  EngineOptions probe_eo;
  probe_eo.backend = argc > backend_arg ? argv[backend_arg] : "cpu_ref";
  std::unique_ptr<os::DynLib> lib;

  flyx_device_info info{};
  std::string err;
  if (!open_backend(probe_eo, &lib, &g_backend, &info, &err)) {
    std::fprintf(stderr, "cannot open delegate backend: %s\n", err.c_str());
    return 1;
  }

  flyx_backend_api delegated = *g_backend;
  delegated.name = "test_gpu";
  delegated.probe = hook_probe;
  delegated.device_stats = hook_device_stats;
  delegated.host_pinned = hook_host_pinned;
  delegated.open = hook_open;
  delegated.close = hook_close;
  delegated.lower = hook_lower;
  delegated.plan_free = hook_plan_free;
  delegated.launch = hook_round_launch;
  delegated.memory = hook_memory;
  delegated.trim = hook_trim;
  delegated.seq_size = hook_size;
  delegated.seq_new_in = hook_seq_new_in;
  delegated.prefill_align = hook_align;
  delegated.prefill = hook_prefill;
  delegated.read = hook_read;
  delegated.seq_new = hook_seq_new;
  delegated.seq_free = hook_seq_free;
  delegated.last_error = hook_last_error;
  delegated.estimate_load = hook_estimate_load;
  delegated.draft_weights = hook_draft_weights;
  delegated.snapshot_load = hook_snapshot_load;
  delegated.snapshot_save = hook_snapshot_save;
  delegated.snapshot_bytes = hook_snapshot_bytes;
  delegated.set_expert_residency = nullptr;  // the residency scenario (request_plans) sets its own
  flyx_test_delegate(&delegated);
  if (room_writer) {
    const std::string dir = argv[3];
    const int iters = std::atoi(argv[4]);
    const uint64_t extra_bytes = uint64_t(std::atoll(argv[5])) << 20;
    set_profile_dir(dir);
    for (int i = 0; i < iters; ++i) {
      reset_hooks();
      g_total_vram = 16ull << 30;
      g_target_bytes = 8ull << 30;
      g_ws_per_row = 1ull << 20;
      g_expert_caps = g_mapped_experts = false;
      g_layer_caps = true;
      g_expert_bytes = 512ull << 20;
      g_est_runtime = true;
      g_est_session = 704ull << 20;
      g_session_bytes = g_est_session + extra_bytes;
      g_free_vram = g_target_bytes + 8 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) -
                    (32ull << 20);
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 4096;
      eo.ctx_given = true;
      eo.kv_method = "exact";
      eo.kv_ram = int64_t(4ull << 30);
      eo.ram_reserve = 0;
      eo.speculative = false;
      eo.drafter = "none";
      Engine e;
      std::string load_err;
      if (!e.load(model, eo, &load_err)) {
        std::fprintf(stderr, "room-writer load %d failed: %s\n", i, load_err.c_str());
        return 1;
      }
    }
    return 0;
  }
  if (plans_only) {
    cost_fit_splits(model, &delegated);
    request_plans(model, &delegated);
    request_widths(model, &delegated);
    request_widths_long(model);
    request_session_growth(model, &delegated);
    request_cached_shrink(model, &delegated);
    request_admission(model, &delegated);
    moe_offload_reclamation(model, &delegated);
    request_session_bills(model, &delegated);
    request_loan_admission(model, &delegated);
    request_live_reserve(model);
    return flyx::test::finish("elastic_load_test --plans");
  }
  if (widths_only) {
    pass_widths(model, &delegated);
    return flyx::test::finish("elastic_load_test --widths");
  }
  if (qsa_only) {
    qsa_placement(model, delegated);
    qsa_drafter_arithmetic(model, delegated);
    qsa_default_mtp(model);
    qsa_kept_mtp_cpu_path(model);
    qsa_ple_auto(model);
    qsa_probe_cache(model);
    qsa_probe_serve(model);
    qsa_probe_pinned(model);
    return flyx::test::finish("elastic_load_test --qsa");
  }
  bool run_trailing_cpu_tests = false;
  const int rc = run_main_elastic_tests(argv[0], model, probe_eo, delegated, &run_trailing_cpu_tests);
  if (!run_trailing_cpu_tests) return rc;
  test_qsa_fit(model, delegated);
  test_reclaim_invariants(model, delegated);
  test_host_keep_engine_path(model);
  test_graph_room_and_open_options(model);
  test_offload_drafter_policy(model, &delegated);
  test_offload_policy_reopen_invariants(model, &delegated);
  test_offload_policy_reclaim_h2(model);
  test_offload_policy_m1(model);
  test_offload_policy_m4(model);
  test_pr129_review_fixes(model, delegated);
  return flyx::test::finish("elastic_load_test");
}

// Gate 4 beside auto's CPU path where plain decoding's own load (the drafted load's probe of it) decides: the
// arithmetic bind applied to it, and the refusal where it does not load at all (bug hunt A, 1, and its review).
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
void gate4_bind_arithmetic(const std::string& model, flyx_backend_api& delegated) {
  std::string err;
  // Plain decoding's own load (the probe) reads the arithmetic bind applied, not the estimate's: here the estimate puts
  // cold experts on the CPU path only below six resident experts, bind below eight, and plain decoding settles at six,
  // on the CPU path.  The drafted load (five fit beside MTP) then refuses naming a split both fit, where the estimate's
  // view (no CPU arithmetic at six) let it take the GPU's bits beside the drafter and other tokens than plain
  // decoding's (review of bug hunt A, 1).
  {
    const auto estimate_before = delegated.estimate_load;
    const auto apply_before = delegated.plan_apply;
    delegated.estimate_load = [](const flyx_model_desc* d, const flyx_open_options* o, uint64_t free, uint64_t total,
                                 flyx_load_estimate* out) {
      const int rc = hook_estimate_load(d, o, free, total, out);
      const int kept = o && o->gpu_experts_plus_one ? int(o->gpu_experts_plus_one) - 1 : g_model_experts;
      out->cpu_experts = out->cpu_experts && kept < 6;
      return rc;
    };
    // Bind: auto's CPU path wherever an expert is cold (hook_estimate_load's rule for g_auto_cpu_path).
    static auto opened_cpu = [] {
      const int kept = g_used_experts ? int(g_used_experts) - 1 : g_model_experts;
      return kept < g_model_experts && g_opaque_options.find("expert_path=mapped") == std::string::npos &&
             g_opaque_options.find("expert_path=hybrid") == std::string::npos &&
             g_opaque_options.find("expert_path=exact") == std::string::npos;
    };
    delegated.plan_apply = [](flyx_bmodel*, const flyx_cold_plan*, flyx_cold_state* state) {
      *state = {};
      const bool cpu = opened_cpu();
      state->path = !g_used_experts || int(g_used_experts) - 1 >= g_model_experts ? plan::kNoPath
                    : cpu                                                       ? plan::kCpuPath
                                                                                : plan::kMapped;
      state->expert_arithmetic =
          cpu ? FLYX_EXPERT_ARITHMETIC_SPLIT_DEPENDENT : FLYX_EXPERT_ARITHMETIC_PLACEMENT_INVARIANT;
      return 0;
    };
    auto marked = [](Engine& e) {
      g_mock_cpu_expert_token = opened_cpu() ? int(g_used_experts) : 0;  // the split + 1, as above
      auto out = tokens(e);
      g_mock_cpu_expert_token = 0;
      return out;
    };
    reset_hooks();
    g_expert_caps = g_auto_cpu_path = true;
    g_total_vram = 12ull << 30;
    const uint64_t reserve = plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    g_dflash_savings = 0;
    g_mtp_bytes = g_dspark_bytes = g_dflash_bytes = 30ull << 20;
    g_allocator_experts = 5;
    g_allocator_experts_plain = 6;
    g_free_vram = g_target_bytes + (512ull << 20) + reserve + 7 * (64ull << 20) + (40ull << 20);
    EngineOptions eo;
    eo.prefill_chunk = 128;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    EngineOptions plain_eo = eo;
    plain_eo.drafter = "none";
    plain_eo.speculative = false;
    Engine plain;
    err.clear();
    const bool plain_loaded = plain.load(model, plain_eo, &err);
    const int plain_split = int(g_used_experts) - 1;
    const bool plain_cpu = opened_cpu();
    const auto want = plain_loaded ? marked(plain) : std::vector<int32_t>{};
    check(plain_loaded && plain_split == 6 && plain_cpu,
          "plain decoding settles at six experts, on the CPU path by bind (" + std::to_string(plain_split) + "): " + err);
    eo.drafter = "mtp";
    Engine drafted;
    err.clear();
    if (drafted.load(model, eo, &err)) {
      const int split = int(g_used_experts) - 1;
      check(marked(drafted) == want,
            "bind's CPU path under plain decoding's split: the drafted load decodes plain decoding's tokens (its split " +
                std::to_string(split) + ", options '" + g_opaque_options + "')");
    } else {
      check(err.find("--gpu-experts ") != std::string::npos && err.find("would change the tokens") != std::string::npos,
            "bind's CPU path under plain decoding's split: the drafted load refuses naming a split both fit: " + err);
    }
    delegated.estimate_load = estimate_before;
    delegated.plan_apply = apply_before;
  }

  // Where plain decoding's own load fails at every split (here the device refuses the target alone; the estimate lets
  // its seven experts through beside the drafter, on auto's CPU path), the drafted load still refuses the GPU's bits:
  // a plain load with a little more free memory takes the CPU path and other tokens than expert_path=exact beside the
  // drafter.  The load fails saying plain decoding does not load either; v0.3.0 loaded the drafter on exact here.
  {
    const auto open_before = delegated.open;
    delegated.open = [](const flyx_model_desc* d, const flyx_open_options* o, flyx_bmodel** m) {
      if (has_block(d, FLYX_BLOCK_MTP)) return hook_open(d, o, m);
      ++g_open_calls;
      g_err = "Not enough VRAM while loading weights (16.00 GB GPU). Use a smaller quantization.";
      return refused();
    };
    reset_hooks();
    g_expert_caps = g_auto_cpu_path = true;
    g_total_vram = 12ull << 30;
    const uint64_t reserve = plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    g_dflash_savings = 0;
    g_mtp_bytes = g_dspark_bytes = g_dflash_bytes = 30ull << 20;
    g_allocator_experts = 5;
    g_free_vram = g_target_bytes + (512ull << 20) + reserve + 7 * (64ull << 20) + (40ull << 20);
    EngineOptions eo;
    eo.prefill_chunk = 128;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "mtp";
    Engine drafted;
    err.clear();
    const bool loaded = drafted.load(model, eo, &err);
    check(!loaded && g_exact_path_opens == 0 && err.find("plain decoding does not load here either") != std::string::npos,
          "where plain decoding does not load at all, the drafted load refuses the GPU's bits (" +
              std::to_string(g_exact_path_opens) + " opens on expert_path=exact, options '" + g_opaque_options +
              "'): " + err);
    delegated.open = open_before;
  }
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
int run_main_elastic_tests(const char* argv0, const std::string& model, const EngineOptions& probe_eo,
                           flyx_backend_api& delegated, bool* run_trailing_cpu_tests) {
  std::string err;
  // Reference greedy tokens from plain decoding (Gate 4: degradation never changes output tokens).
  std::vector<int32_t> ref_tokens;
  {
    reset_hooks();
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.speculative = false;
    Engine plain;
    if (!plain.load(model, eo, &err)) { check(false, err); return 1; }
    ref_tokens = tokens(plain);
    check(ref_tokens.size() == 12, "plain reference generated 12 tokens");
  }

  // The ordinary load chooses the placement first. Spare room can buy a wider pass, a whole number of the load's own
  // passes: trial 5's spare room holds a little more than two passes' buffers more, so three (3,072 rows), where
  // halving from 4,096 gave two.  A wider pass the bills refuse retries a quarter narrower (a whole pass at least):
  // trial 6, refused past 3,072 rows, loads at 3,072 in two opens where halving from 4,096 gave 2,048 (NVFP4 at 85
  // experts); trials 2 and 4 step down 4,096, 3,072, 2,048 (one open more than halving where 2,048 is refused too).
  for (int trial = 0; trial < 7; ++trial) {
    reset_hooks();
    g_expert_caps = g_mapped_experts = true;
    g_total_vram = 16ull << 30;
    g_free_vram = trial == 1 ? 11ull << 30 : trial == 5 ? (45ull << 30) / 4 : 15ull << 30;
    g_session_bytes = 1ull << 30;
    if (trial == 2 || trial == 4 || trial == 6) {
      g_refusal = Refusal::size;
      g_size_max_rows = trial == 2 ? 1024 : trial == 4 ? 2048 : 3072;
    }
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.gpu_experts = 3;
    eo.speculative = false;
    eo.elastic_load = false;
    if (trial == 3) eo.prefill_chunk = 1024;
    Engine e;
    if (!e.load(model, eo, &err, 1)) { check(false, err); return 1; }
    if (trial == 0) {
      check(e.prefill_end(0, 2897, 2897) == 2897 && e.prefill_end(0, 2065, 2065) == 2065,
            "mapped passes combine long tails, including 17 rows");
      check(e.prefill_end(0, 2049, 2049) == 2048 && e.prefill_end(2048, 2049, 2049) == 2049 &&
                e.prefill_end(0, 2064, 2064) == 2048,
            "mapped passes never absorb 1-to-16-row tails");
      check(e.prefill_end(0, 3000, 1032) == 1024 && e.prefill_end(0, 3000, 2000) == 2048,
            "checkpoint cuts retain their original arithmetic at either side of a chunk boundary");
      // A prompt whose last 1 to 16 rows the load's 1,024-row passes leave to a round's bits keeps them so in the
      // joined passes (Generation::fresh_passes on the load's grid): 2,049 tokens ran as one pass of 2,049 rows before.
      for (const int n : {2049, 2064, 2065, 1030}) {
        g_pass_rows.clear();
        tokens(e, n);
        const int tail = n % 1024, last = tail > 0 && tail <= FLYX_MAX_ROWS ? tail : n;
        int sum = 0;
        std::string passes;
        for (int r : g_pass_rows) sum += r, passes += " " + std::to_string(r);
        check(!g_pass_rows.empty() && g_pass_rows.back() == last && sum == n,
              "mapped passes joined to 4,096 rows, a " + std::to_string(n) + "-token prompt: passes" + passes);
      }
    }
    constexpr int rows[] = {4096, 2048, 1024, 1024, 2048, 3072, 3072};
    constexpr int opens[] = {1, 1, 4, 1, 3, 1, 2};
    check(e.prefill_chunk() == rows[trial] && g_used_experts == 4 && e.options().max_ctx == 4096 &&
              g_open_calls == opens[trial],
          "mapped prefill fits spare workspace or restores the original pass at the same residency");
  }

  // Every weight on the device widens its passes into spare room left *after* reserving the default full-context
  // sessions (kDefaultSessions = 8 when --sessions is unset, or what fits), so non-offloading servers never lose
  // default full_context_sessions.  Mapped offload reserves kOffloadDefaultSessions (2) when --sessions is unset.
  // The bits are the load's passes' (prefill_end keeps their tails).  A pass size given, or a context the passes
  // already span, keeps the automatic one.
  for (int trial = 0; trial < 5; ++trial) {
    reset_hooks();
    g_expert_caps = trial != 2;
    g_layer_caps = trial == 2;
    g_mapped_experts = true;
    const bool resident_widen = trial == 0 || trial == 2;
    g_total_vram = 16ull << 30;
    g_free_vram = 15ull << 30;
    g_session_bytes = resident_widen ? (512ull << 20) : (1ull << 30);
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = trial == 4 ? 1024 : 4096;
    eo.gpu_experts = trial == 1 ? 7 : -1;
    eo.speculative = false;
    eo.elastic_load = false;
    if (trial == 3) eo.prefill_chunk = 1024;
    Engine e;
    if (!e.load(model, eo, &err, 0)) { check(false, err); return 1; }
    constexpr int rows[] = {4096, 4096, 4096, 1024, 1024};
    const char* what[] = {"every expert resident", "one expert fewer (mapped)", "every dense layer resident",
                          "a pass size given", "a context of one pass"};
    const int min_sessions = resident_widen ? kDefaultSessions : kOffloadDefaultSessions;
    check(e.prefill_chunk() == rows[trial] && g_open_calls == 1 && e.sessions_that_fit() >= min_sessions,
          std::string(what[trial]) + ": " + std::to_string(e.prefill_chunk()) + "-row passes, " +
              std::to_string(g_open_calls) + " open(s), " + std::to_string(e.sessions_that_fit()) +
              " sessions fit");
    if (resident_widen) {
      check(e.prefill_end(0, 2897, 2897) == 2897 && e.prefill_end(0, 2049, 2049) == 2048 &&
                e.prefill_end(0, 3000, 1032) == 1024,
            std::string(what[trial]) + ": the passes keep the automatic size's tails and cuts");
      // The bits of the automatic size's passes: its last pass of 1 to 16 rows stays a round's.
      for (const int n : {2049, 2064, 2065, 1030}) {
        g_pass_rows.clear();
        tokens(e, n);
        const int tail = n % 1024, last = tail > 0 && tail <= FLYX_MAX_ROWS ? tail : n;
        int sum = 0;
        std::string passes;
        for (int r : g_pass_rows) sum += r, passes += " " + std::to_string(r);
        check(!g_pass_rows.empty() && g_pass_rows.back() == last && sum == n,
              std::string(what[trial]) + ", a " + std::to_string(n) + "-token prompt: passes" + passes);
      }
    }
  }
  // Non-offloading vs mapped offload when wider passes would displace sessions:
  // On a device whose prefill buffers grow 1 MiB a row (5.1 GB for sessions of 1 GB beside 1,024-row passes, so 5
  // full-context sessions fit):
  // - Fully resident with --sessions unset (0) keeps all 5 default sessions (does not drop to 2) and stays at 1,024;
  //   with explicit --sessions 4 it keeps 4 and widens to 2,048.
  // - Fully resident with room past 8 default sessions (24 GB total, 22 GB free) keeps >= 8 default sessions and
  //   widens to 4,096 using only the spare room beyond those 8.
  // - Mapped offload (7 of 8 experts) with --sessions unset (0) reserves 2 and widens to 4,096; with --sessions 4 it
  //   keeps 4 and widens to 2,048.
  for (int sessions : {0, 4}) {
    reset_hooks();
    g_expert_caps = g_mapped_experts = true;
    g_total_vram = 16ull << 30;
    g_free_vram = 15ull << 30;
    g_session_bytes = 1ull << 30;
    g_ws_per_row = 1ull << 20;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.speculative = false;
    eo.elastic_load = false;
    Engine e;
    if (!e.load(model, eo, &err, sessions)) { check(false, err); return 1; }
    const int want_rows = sessions ? 2048 : 1024, want_sessions = sessions ? 4 : 5;
    check(e.prefill_chunk() == want_rows && e.sessions_that_fit() == want_sessions && g_open_calls == 1,
          "every expert resident, --sessions " + std::to_string(sessions) + ": " + std::to_string(e.prefill_chunk()) +
              "-row passes, " + std::to_string(e.sessions_that_fit()) + " sessions fit (wanted " +
              std::to_string(want_rows) + ", " + std::to_string(want_sessions) + ")");
  }
  {
    reset_hooks();
    g_expert_caps = g_mapped_experts = true;
    g_total_vram = 24ull << 30;
    g_free_vram = 22ull << 30;
    g_session_bytes = 1ull << 30;
    g_ws_per_row = 1ull << 20;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.speculative = false;
    eo.elastic_load = false;
    Engine e;
    if (!e.load(model, eo, &err, 0)) { check(false, err); return 1; }
    check(e.prefill_chunk() == 4096 && e.sessions_that_fit() >= kDefaultSessions && g_open_calls == 1,
          "every expert resident with room past 8 sessions widens to 4,096 while keeping >= 8 sessions (" +
              std::to_string(e.prefill_chunk()) + "-row passes, " + std::to_string(e.sessions_that_fit()) +
              " sessions fit)");
  }
  for (int sessions : {0, 4}) {
    reset_hooks();
    g_expert_caps = g_mapped_experts = true;
    g_total_vram = 16ull << 30;
    g_free_vram = 15ull << 30;
    g_session_bytes = 1ull << 30;
    g_ws_per_row = 1ull << 20;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.gpu_experts = 7;
    eo.speculative = false;
    eo.elastic_load = false;
    Engine e;
    if (!e.load(model, eo, &err, sessions)) { check(false, err); return 1; }
    const int want_rows = sessions ? 2048 : 4096, want_sessions = sessions ? 4 : 2;
    check(e.prefill_chunk() == want_rows && e.sessions_that_fit() == want_sessions && g_open_calls == 1,
          "mapped offload, --sessions " + std::to_string(sessions) + ": " + std::to_string(e.prefill_chunk()) +
              "-row passes, " + std::to_string(e.sessions_that_fit()) + " sessions fit");
  }
  // Backend-reported flyx_device_info::max_prefill_rows (ABI 66) clamps both automatic initial prefill widths
  // (auto_prefill_chunk / auto_prefill_rows) and widen_prefill so lower() is never asked for rows past the cap.
  {
    reset_hooks();
    g_total_vram = 32ull << 30;
    g_free_vram = 28ull << 30;
    g_session_bytes = 1ull << 30;
    g_ws_per_row = 1ull << 20;
    g_max_prefill_rows = 1536;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.speculative = false;
    eo.elastic_load = false;
    Engine e;
    const bool ok = e.load(model, eo, &err, 0);
    check(ok && e.prefill_chunk() == 1536 && g_prefill_rows == 1536 && g_open_calls == 1,
          "max_prefill_rows=1536 clamps automatic 4096-row pass without hitting bad row count (ok=" +
              std::to_string(ok) + ", chunk=" + std::to_string(e.prefill_chunk()) +
              ", lowered=" + std::to_string(g_prefill_rows) + ", err=" + err + ")");
  }
  {
    reset_hooks();
    g_expert_caps = g_mapped_experts = true;
    g_total_vram = 16ull << 30;
    g_free_vram = 15ull << 30;
    g_session_bytes = 1ull << 30;
    g_ws_per_row = 1ull << 20;
    g_max_prefill_rows = 2048;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.gpu_experts = 7;
    eo.speculative = false;
    eo.elastic_load = false;
    Engine e;
    const bool ok = e.load(model, eo, &err, 0);
    check(ok && e.prefill_chunk() == 2048 && g_prefill_rows == 2048 && g_open_calls == 1,
          "max_prefill_rows=2048 clamps widen_prefill below 4096 (ok=" + std::to_string(ok) +
              ", chunk=" + std::to_string(e.prefill_chunk()) + ", lowered=" + std::to_string(g_prefill_rows) +
              ", err=" + err + ")");
  }
  {
    reset_hooks();
    g_target_bytes = 2ull << 30;
    g_total_vram = 8ull << 30;
    g_free_vram = 6ull << 30;
    g_session_bytes = 512ull << 20;
    g_ws_per_row = 1ull << 20;
    g_max_prefill_rows = 512;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.speculative = false;
    Engine e;
    const bool ok = e.load(model, eo, &err, 0);
    check(ok && e.prefill_chunk() == 512 && g_prefill_rows == 512,
          "max_prefill_rows=512 clamps below 1024-row default on elastic load (ok=" + std::to_string(ok) +
              ", chunk=" + std::to_string(e.prefill_chunk()) + ", lowered=" + std::to_string(g_prefill_rows) +
              ", err=" + err + ")");
  }

  for (bool experts : {false, true}) {
    reset_hooks();
    g_expert_caps = experts;
    g_layer_caps = !experts;
    g_total_vram = 12ull << 30;
    g_free_vram = g_target_bytes + (512ull << 20) + 3 * (64ull << 20) +
                  plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.speculative = false;
    eo.drafter = "none";
    Engine fitted;
    if (!fitted.load(model, eo, &err)) { check(false, err); return 1; }
    check((experts ? g_used_experts : g_used_layers) == 4 && g_open_calls == 1,
          "preflight chooses three resident units at the exact device byte threshold");
    if (experts) eo.gpu_experts = 2;
    else eo.gpu_layers = 2;
    Engine explicit_cap;
    if (!explicit_cap.load(model, eo, &err)) { check(false, err); return 1; }
    check((experts ? g_used_experts : g_used_layers) == 3, "explicit residency cap reaches backend open");
    eo.gpu_experts = eo.gpu_layers = -1;
    eo.backend_options = experts ? "gpu_experts=1" : "gpu_layers=1";
    Engine legacy_cap;
    if (!legacy_cap.load(model, eo, &err)) {
      check(false, err);
      return 1;
    }
    check((experts ? g_used_experts : g_used_layers) == 2 && g_opaque_options.empty(),
          "legacy cap reaches the backend through the typed ABI field");
  }

  for (bool allocator_refusal : {false, true}) {
    reset_hooks();
    g_expert_caps = true;
    g_session_bytes = allocator_refusal ? 0 : 48ull << 20;
    g_allocator_experts = allocator_refusal ? 6 : -1;
    g_total_vram = 12ull << 30;
    g_free_vram = g_target_bytes + (512ull << 20) + 7 * (64ull << 20) +
                  plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    EngineOptions eo;
    eo.prefill_chunk = 128;  // Isolate the weight retry from the automatic prefill-size fallback.
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.speculative = false;
    eo.drafter = "none";
    Engine fitted;
    if (!fitted.load(model, eo, &err)) { check(false, err); return 1; }
    check(g_used_experts == 7 && g_open_calls == 2,
          allocator_refusal ? "an allocator refusal at seven experts retries at six" :
                              "after measuring a 48 MiB shortfall the retry releases one 64 MiB expert and retains six");
  }

  // Where a split leaves cold experts to the CPU's arithmetic (cpu_experts) the tokens depend on the split, so beside
  // a named drafter the target keeps the split plain decoding fits.  Plain decoding keeps all eight experts here:
  // the device takes six of them for the target alone and three beside the 300 MiB MTP drafter, so the drafter's load
  // fails, after finding both, and names them;
  // mapped experts (every split the same tokens) still give it their room; an explicit --gpu-experts chooses one
  // split for both.  A 30 MiB drafter fits beside plain decoding's seven of eight and keeps them.  Scenario 4: as 0,
  // but plain decoding keeps every expert resident, and the message says so.
  for (int scenario = 0; scenario < 5; ++scenario) {
    reset_hooks();
    g_expert_caps = true;
    g_cpu_experts = scenario != 1;
    g_total_vram = 12ull << 30;
    const uint64_t reserve = plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    if (scenario == 3) g_mtp_bytes = 30ull << 20;
    else g_allocator_experts = 3;  // the device refuses more beside the drafter
    if (scenario == 0) g_allocator_experts_plain = 6;  // and takes six without it
    if (scenario == 4) g_allocator_experts_plain = -2;  // or every one
    g_free_vram = g_target_bytes + (512ull << 20) + reserve + (scenario == 3 ? 7 * (64ull << 20) + (40ull << 20)
                                                                            : 8 * (64ull << 20)) +
                  (scenario == 4 ? 6 * (64ull << 20) : 0);  // room for every expert beside plain decoding's session
    EngineOptions eo;
    eo.prefill_chunk = 128;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "mtp";
    if (scenario == 2) eo.gpu_experts = 3;
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    if (scenario == 0)
    {
      // The two splits it names: plain decoding's own load settles at the first, and at the second both load and
      // decode the same tokens.
      const auto at = [&](const char* before) {
        const size_t i = err.find(before);
        return i == std::string::npos ? -1 : std::atoi(err.c_str() + i + std::strlen(before));
      };
      const int plain_split = at("plain decoding loads at, "), both = at("--gpu-experts ");
      check(!loaded && plain_split > 0 && both > 0 && both < plain_split &&
                err.find("fits both") != std::string::npos,
            "beside a named drafter, CPU experts keep plain decoding's split; the load fails naming the split plain "
            "decoding loads at and one the drafter fits: " + err);
      EngineOptions plain_eo = eo;
      plain_eo.drafter = "none";
      plain_eo.speculative = false;
      Engine plain;
      check(plain.load(model, plain_eo, &err) && int(g_used_experts) - 1 == plain_split,
            "plain decoding's own load settles at the split the message names: " + err);
      plain_eo.gpu_experts = both;
      Engine plain_at, drafted_at;
      EngineOptions drafted_eo = eo;
      drafted_eo.gpu_experts = both;
      check(plain_at.load(model, plain_eo, &err) && drafted_at.load(model, drafted_eo, &err) &&
                tokens(plain_at) == tokens(drafted_at),
            "at the split it names both load and decode the same tokens: " + err);
    }
    else if (scenario == 1)
      check(loaded && g_used_experts == 4 && std::string(e.drafter()) == "mtp",
            "mapped experts give a named drafter room from the experts: " + err);
    else if (scenario == 2)
      check(loaded && g_used_experts == 4 && std::string(e.drafter()) == "mtp",
            "an explicit --gpu-experts keeps a named drafter beside CPU experts: " + err);
    else if (scenario == 4) {
      const size_t at = err.find("--gpu-experts ");
      const int both = at == std::string::npos ? -1 : std::atoi(err.c_str() + at + std::strlen("--gpu-experts "));
      check(!loaded && err.find("plain decoding loads at, every expert resident here") != std::string::npos &&
                both >= 0 && both < 8,
            "where plain decoding keeps every expert resident, the message says so and names a split both fit: " + err);
      EngineOptions plain_eo = eo, drafted_eo = eo;
      plain_eo.drafter = "none";
      plain_eo.speculative = false;
      plain_eo.gpu_experts = drafted_eo.gpu_experts = both;
      Engine plain_at, drafted_at;  // plain decoding loads last: the threshold checks below take its file bytes
      check(drafted_at.load(model, drafted_eo, &err) && plain_at.load(model, plain_eo, &err) &&
                tokens(plain_at) == tokens(drafted_at),
            "at that split both load and decode the same tokens: " + err);
    } else {
      check(loaded && g_used_experts == 8 && std::string(e.drafter()) == "mtp",
            "a drafter that fits beside plain decoding's split of seven keeps it: " + err);
      eo.drafter = "none";
      eo.speculative = false;
      Engine plain;
      check(plain.load(model, eo, &err) && g_used_experts == 8, "plain decoding fits the same seven experts: " + err);
    }
  }

  // The open's AUTO switch on an elastic load (FLYX_KV_AUTO): the exact target K/V that fits beside the target's own
  // fit, not beside every weight resident.  Every expert resident needs eight of 64 MiB beside the 512 MiB runtime;
  // the device leaves room for five and 40 MiB, so the target's fit keeps five and the switch is those 40 MiB's
  // positions of 64 KiB, 640 (priced at every expert resident it was 0: every context read through the copy).  The
  // target's alone: beside the 300 MiB MTP drafter, which keeps fewer experts, the open's switch is the same; an
  // explicit --gpu-experts 5 gives it too.
  {
    int switches[3] = {-2, -2, -2};
    for (int run = 0; run < 3; ++run) {
      reset_hooks();
      g_strata = true;
      g_expert_caps = true;
      g_mapped_experts = true;
      g_total_vram = 16ull << 30;
      g_kv_row_bytes = 64ull << 10;
      g_copy_bytes = 4ull << 10;
      g_free_vram = g_target_bytes + (512ull << 20) + 5 * (64ull << 20) + (40ull << 20) +
                    plan::device_reserve(g_total_vram, os::gpu_memory_paged());
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.prefill_chunk = 128;
      eo.max_ctx = 4096;
      eo.ctx_given = true;
      eo.kv_method = "auto";
      eo.drafter = run == 1 ? "mtp" : "none";
      eo.speculative = run == 1;
      if (run == 2) eo.gpu_experts = 5;
      Engine e;
      err.clear();
      if (!e.load(model, eo, &err)) {
        check(false, "elastic load with the AUTO switch: " + err);
        continue;
      }
      switches[run] = g_lock;
      if (run == 0)
        check(g_used_experts == 6, "the target's fit keeps five experts (" + std::to_string(int(g_used_experts) - 1) + ")");
    }
    check(switches[0] == 640 && switches[1] == 640 && switches[2] == 640,
          "the open's switch is the room the target's fit leaves: plain " + std::to_string(switches[0]) +
              ", beside a drafter " + std::to_string(switches[1]) + ", --gpu-experts 5 " + std::to_string(switches[2]));
  }

  // A backend whose expert_path=auto takes the CPU path (x8's rates) beside a named drafter (MTP, or DSpark beside
  // tiny Qwen3), at several contexts: where plain decoding's split does not fit beside the drafter, which fails the
  // load on that path (above), the load takes expert_path=exact instead (the GPU's bits: the backend's hybrid under
  // the q8 rounds, or its mapped path under the tensor cores'), keeps the drafter and gives the tokens plain decoding
  // gives with those options.  Scenario 0: the estimate finds no room for
  // plain decoding's split beside the drafter (as scenario 0 above), and no upload takes the CPU path; 1: the estimate
  // lets plain decoding's seven through beside a 30 MiB drafter, the device then takes six for plain decoding and five
  // beside the drafter: plain decoding's own load keeps its six on the CPU path, so the GPU's bits would change the
  // tokens and the load fails naming the split both fit (below: Gate 4 with the same options); 2: as 0 with
  // expert_path=cpu named, which still fails, naming the splits; 3: as 0 with the tensor cores' rounds named
  // (moe_nvfp4_rounds=mma), under which the backend takes the mapped path for exact; 4: the estimate keeps every one
  // of plain decoding's experts on the GPU (no cold expert: the GPU's bits) and none beside the 30 MiB drafter, so the
  // load takes the mapped path on the estimate's word, as in 0; but the device then refuses the drafter's split the
  // estimate fit (seven, where it takes five), which shows the estimate is not the allocator here: plain decoding's
  // own load decides (on the CPU path at five, where its retries from every expert step past the six the device would
  // take), and the load fails naming the split both fit, as in 1.  In 0 and 3 the drafter's split stands where the
  // estimate fit it (three), and the load keeps the estimate's word: no upload takes the CPU path.  plan_apply reports
  // the mocked open's arithmetic (hook_plan_apply): the delegate backend's own report is of the tiny model, which has
  // no cold experts, and would put plain decoding's own load (the probes of 1 and 4) in the GPU's bits.
  {
    const auto plan_apply_before = delegated.plan_apply;
    delegated.plan_apply = hook_plan_apply;
    const auto assets = std::filesystem::path(model).parent_path();
    for (const char* drafter : {"mtp", "dspark"})
      for (int ctx : {128, 1024, 4096})
        for (int scenario = 0; scenario < 5; ++scenario) {
          reset_hooks();
          g_expert_caps = g_auto_cpu_path = true;
          g_total_vram = 12ull << 30;
          const uint64_t reserve = plan::device_reserve(g_total_vram, os::gpu_memory_paged());
          g_dflash_savings = 0;  // tiny DSpark's drafter is a DFlash2 block: the MTP layer's bytes for it
          g_dflash_bytes = g_mtp_bytes;
          if (scenario == 1 || scenario == 4) {
            g_mtp_bytes = g_dspark_bytes = g_dflash_bytes = 30ull << 20;
            g_allocator_experts = 5;
            g_allocator_experts_plain = 6;
            g_free_vram = g_target_bytes + (512ull << 20) + reserve +
                          (scenario == 1 ? 7 * (64ull << 20) + (40ull << 20) : 8 * (64ull << 20));
          } else {
            g_allocator_experts = 3;
            g_allocator_experts_plain = 6;
            g_free_vram = g_target_bytes + (512ull << 20) + reserve + 8 * (64ull << 20);
          }
          EngineOptions eo;
          eo.prefill_chunk = 128;
          eo.backend = "test-host-kv";
          eo.max_ctx = ctx;
          eo.drafter = drafter;
          if (scenario == 2) eo.backend_options = "expert_path=cpu";
          if (scenario == 3) eo.backend_options = "moe_nvfp4_rounds=mma";
          const bool dspark = std::string_view(drafter) == "dspark";
          const std::string file = dspark ? (assets / "tiny_qwen3.flyx").string() : model;
          if (dspark) eo.drafter_files = {(assets / "tiny_dspark_qwen3.flyx").string()};
          const std::string where = std::string(drafter) + " at " + std::to_string(ctx) + ", scenario " +
                                    std::to_string(scenario) + ": ";
          Engine e;
          err.clear();
          const bool loaded = e.load(file, eo, &err);
          if (scenario == 2) {
            check(!loaded && err.find("plain decoding loads at") != std::string::npos &&
                      g_opaque_options.find("expert_path=mapped") == std::string::npos,
                  where + "a named expert_path=cpu keeps the CPU path and fails, naming the splits: " + err);
            continue;
          }
          if (scenario == 1 || scenario == 4) {
            // Plain decoding alone in the same setup: the split the refusal names, on the CPU path (six in 1; in 4 the
            // fit's retries from every expert step past six to five, as the drafted load's probe of it does).
            const std::string drafted_err = err;
            EngineOptions plain_eo = eo;
            plain_eo.drafter = "none";
            plain_eo.drafter_files.clear();
            plain_eo.speculative = false;
            Engine plain;
            err.clear();
            const bool plain_loaded = plain.load(file, plain_eo, &err);
            const int plain_split = int(g_used_experts) - 1;
            check(plain_loaded && g_open_cpu_experts && plain_split == (scenario == 1 ? 6 : 5),
                  where + "plain decoding alone keeps its split on the CPU path (" + std::to_string(plain_split) +
                      "): " + err);
            check(!loaded &&
                      drafted_err.find(std::to_string(plain_split) + " resident experts per layer here") !=
                          std::string::npos &&
                      drafted_err.find("--gpu-experts 5 fits both") != std::string::npos,
                  where + "plain decoding's own load on the CPU path keeps the GPU's bits away and names the split: " +
                      drafted_err);
            continue;
          }
          // The engine names the path (expert_path=exact), the backend the kernels under it (loader_test).
          const std::string taken = "expert_path=exact";
          const bool adjusted = std::any_of(e.load_adjustments().begin(), e.load_adjustments().end(),
                                            [](const LoadAdjustment& a) { return a.kind == "expert_path"; });
          check(loaded && std::string(e.drafter()) == drafter && adjusted &&
                    g_opaque_options.find(taken) != std::string::npos &&
                    int(g_used_experts) - 1 <= g_allocator_experts &&
                    g_cpu_path_opens == 0,
                where + "auto's CPU path gives way to " + taken + " beside the named drafter, which loads (" +
                    std::to_string(g_cpu_path_opens) + " opens on the CPU path): " + err);
          if (!loaded) continue;
          const std::vector<int32_t> drafted = tokens(e);
          EngineOptions plain_eo = eo;
          plain_eo.drafter = "none";
          plain_eo.drafter_files.clear();
          plain_eo.speculative = false;
          plain_eo.backend_options = (scenario == 3 ? "moe_nvfp4_rounds=mma," : "") + taken;
          Engine plain;
          check(plain.load(file, plain_eo, &err) && drafted.size() == 12 && tokens(plain) == drafted,
                where + "plain decoding with " + taken + " gives the drafter's tokens: " + err);
        }
    delegated.plan_apply = plan_apply_before;
  }

  // The same options with and without the drafter (Gate 4): plain decoding loads six experts on auto's CPU path here
  // (the device takes six for it, five beside the 30 MiB MTP drafter), so the GPU's bits beside the drafter would give
  // other tokens.  Each load's tokens carry its own cold-expert arithmetic (the CPU path's split, else none): the
  // drafted load decodes plain decoding's tokens, or refuses naming a split both fit.
  //
  // The estimate and the bind are the test's here, so plan_apply must report the mocked open's arithmetic (its own
  // report would be the delegate CUDA backend's view of the tiny model, which has no cold experts).
  const auto plan_apply_before = delegated.plan_apply;
  delegated.plan_apply = hook_plan_apply;
  for (int ctx : {128, 1024}) {
    reset_hooks();
    g_expert_caps = g_auto_cpu_path = true;
    g_total_vram = 12ull << 30;
    const uint64_t reserve = plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    g_dflash_savings = 0;
    g_mtp_bytes = g_dspark_bytes = g_dflash_bytes = 30ull << 20;
    g_allocator_experts = 5;
    g_allocator_experts_plain = 6;
    g_free_vram = g_target_bytes + (512ull << 20) + reserve + 7 * (64ull << 20) + (40ull << 20);
    EngineOptions eo;
    eo.prefill_chunk = 128;
    eo.backend = "test-host-kv";
    eo.max_ctx = ctx;
    eo.drafter = "mtp";
    const std::string where = "MTP at " + std::to_string(ctx) + ", plain decoding on the CPU path: ";
    // The last open's cold experts on the CPU path (hook_estimate_load's rule for g_auto_cpu_path), and its split.
    auto opened_cpu = [] {
      const int kept = int(g_used_experts) - 1;
      return g_used_experts != 0 && kept < 8 && g_opaque_options.find("expert_path=mapped") == std::string::npos &&
             g_opaque_options.find("expert_path=hybrid") == std::string::npos &&
             g_opaque_options.find("expert_path=exact") == std::string::npos;
    };
    auto marked = [](Engine& e, bool cpu, int split) {
      g_mock_cpu_expert_token = cpu ? split + 1 : 0;
      auto out = tokens(e);
      g_mock_cpu_expert_token = 0;
      return out;
    };
    EngineOptions plain_eo = eo;
    plain_eo.drafter = "none";
    plain_eo.speculative = false;
    Engine plain;
    err.clear();
    if (!plain.load(model, plain_eo, &err)) {
      check(false, where + "plain decoding loads: " + err);
      continue;
    }
    const bool plain_cpu = opened_cpu();
    const int plain_split = int(g_used_experts) - 1;
    const auto want = marked(plain, plain_cpu, plain_split);
    check(plain_cpu && plain_split == 6, where + "plain decoding keeps six experts on the CPU path (" +
                                             std::to_string(plain_split) + ")");
    Engine drafted;
    err.clear();
    if (drafted.load(model, eo, &err)) {
      const bool cpu = opened_cpu();
      const int split = int(g_used_experts) - 1;
      const auto got = marked(drafted, cpu, split);
      check(got == want, where + "the drafted load decodes plain decoding's tokens (its split " + std::to_string(split) +
                             (cpu ? " on the CPU path" : " in the GPU's bits") + ", options " + g_opaque_options + ")");
    } else {
      check(err.find("--gpu-experts ") != std::string::npos && err.find("would change the tokens") != std::string::npos,
            where + "the drafted load refuses naming a split both fit: " + err);
    }
  }
  delegated.plan_apply = plan_apply_before;

  gate4_bind_arithmetic(model, delegated);

  // Where the drafter fits only at a split this load found by loading the target alone (its retries), the load fails
  // naming it rather than standing there: the estimate keeps all eight experts beside the drafter, the device takes six
  // with or without it, the load's probe of plain decoding settles at five and so does the drafter (review r3, R3-1, where
  // it stood).  At that split both load and give the same tokens.  And where plain decoding's own load fails too, the
  // error names no split for it.
  for (int plain_fails = 0; plain_fails < 2; ++plain_fails) {
    reset_hooks();
    g_expert_caps = true;
    g_cpu_experts = true;
    g_total_vram = 12ull << 30;
    const uint64_t reserve = plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    g_allocator_experts = plain_fails ? 0 : 6;
    g_allocator_experts_plain = plain_fails ? 0 : 6;
    if (plain_fails) g_oom_always = true;
    g_free_vram = g_target_bytes + (512ull << 20) + reserve + 8 * (64ull << 20);
    EngineOptions eo;
    eo.prefill_chunk = 128;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "mtp";
    Engine drafted;
    err.clear();
    const bool loaded = drafted.load(model, eo, &err);
    if (plain_fails) {
      check(!loaded && err.find("plain decoding does not load here either") != std::string::npos &&
                err.find("every expert resident") == std::string::npos,
            "where plain decoding's own load fails, the error names no split for it: " + err);
      continue;
    }
    const size_t at = err.find("--gpu-experts ");
    const int both = at == std::string::npos ? -1 : std::atoi(err.c_str() + at + std::strlen("--gpu-experts "));
    check(!loaded && both == 5 && err.find("fits both") != std::string::npos,
          "a split found by this load's own retries does not stand: the load names it (--gpu-experts 5): " + err);
    EngineOptions plain_eo = eo, drafted_eo = eo;
    plain_eo.drafter = "none";
    plain_eo.speculative = false;
    drafted_eo.gpu_experts = 5;
    Engine drafted_at, plain_at;
    EngineOptions plain_at_eo = plain_eo;
    plain_at_eo.gpu_experts = 5;
    check(drafted_at.load(model, drafted_eo, &err) && plain_at.load(model, plain_at_eo, &err) &&
              tokens(plain_at) == tokens(drafted_at),
          "at the split it names both load and decode the same tokens: " + err);
    Engine plain;  // loads last: the threshold checks below take its file bytes
    check(plain.load(model, plain_eo, &err) && int(g_used_experts) - 1 == 5,
          "plain decoding alone settles at five here: " + err);
  }

  // Why such a split does not stand, from this setup's numbers: free memory less the reserve leaves the target's
  // 512 MiB runtime and six experts of 64 MiB (404 MiB; six leaves 20 MiB spare, seven's 448 MiB are past it), so
  // plain decoding's split is six, the split the plain allocator also caps at (g_allocator_experts_plain).  The 30 MiB
  // drafter does not fit in that 20 MiB spare, so it fits only at five, where it needs 350 MiB of the 404; its own
  // allocator caps it there too (g_allocator_experts).  The probe of plain decoding inside the drafted load first tries
  // every expert, which the plain cap of six refuses, holding 16 MiB (g_oom_residue); six still fits what is left with
  // 4 MiB to spare, so the probe settles at six, and the drafter's open at six is refused by its cap of five before it
  // loads at five.  Were the load to stand at five, the two would decode with other experts on the CPU: plain decoding
  // alone loads at six.  It fails naming five, where both fit, and at five both load and give the same tokens.
  {
    // As above: plan_apply reports this section's mocked arithmetic, not the delegate backend's.
    const auto plan_apply_before = delegated.plan_apply;
    delegated.plan_apply = hook_plan_apply;
    const auto setup = [&] {
      reset_hooks();
      g_expert_caps = true;
      g_cpu_experts = true;
      g_total_vram = 12ull << 30;
      g_mtp_bytes = 30ull << 20;
      g_allocator_experts = 5;        // beside the drafter the device takes five
      g_allocator_experts_plain = 6;  // and six without it
      g_oom_residue = 16ull << 20;
      g_free_vram = g_target_bytes + (512ull << 20) + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) +
                    6 * (64ull << 20) + (20ull << 20);
    };
    setup();
    EngineOptions eo;
    eo.prefill_chunk = 128;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "mtp";
    Engine drafted;
    err.clear();
    const bool loaded = drafted.load(model, eo, &err);
    const size_t at = err.find("--gpu-experts ");
    const int both = at == std::string::npos ? -1 : std::atoi(err.c_str() + at + std::strlen("--gpu-experts "));
    check(!loaded && both == 5 && err.find("fits both") != std::string::npos,
          "the drafter's load does not stand at the split its probe found (" + std::to_string(int(g_used_experts) - 1) +
              "): " + err);
    setup();
    EngineOptions plain_eo = eo;
    plain_eo.drafter = "none";
    plain_eo.speculative = false;
    Engine plain;
    check(plain.load(model, plain_eo, &err) && int(g_used_experts) - 1 == 6,
          "plain decoding alone loads at six, the split the drafted load's probe found: " + err);
    setup();
    plain_eo.gpu_experts = both;
    EngineOptions drafted_eo = eo;
    drafted_eo.gpu_experts = both;
    Engine plain_at, drafted_at;
    check(plain_at.load(model, plain_eo, &err) && drafted_at.load(model, drafted_eo, &err) &&
              tokens(plain_at) == tokens(drafted_at),
          "at the split it names both load and decode the same tokens: " + err);
    // A file's recommended drafter (#114) that stands only on such a split is passed over for the next; none left,
    // plain decoding loads, the drafter reported skipped.  One the caller names is refused, as above.
    {
      const std::string packed = (std::filesystem::temp_directory_path() /
                                  ("elastic_load_probe-" + std::to_string(os::process_id()) + ".flyx"))
                                     .string();
      const auto assets = std::filesystem::path(model).parent_path();
      ModelFile one;
      std::string werr;
      const bool written = one.open((assets / "tiny_gguf.gguf").string(), &werr) &&
                           one.add((assets / "tiny_draft_q8.gguf").string(), &werr, {},
                                   ModelFile::CompanionRole::Drafter) &&
                           modelfile::write_packed(one, {{"recommended", {{"drafter", {"mtp"}}}}}, packed, &werr);
      check(written, "a packed file recommending MTP: " + werr);
      setup();
      EngineOptions rec = eo;
      rec.drafter = "";  // the file's
      bool ok = false, skipped = false;
      std::string why, drafter = "-";
      {
        Engine e;  // closed before its file is removed (Windows keeps a mapped file)
        ok = e.load(packed, rec, &why);
        if (ok) {
          drafter = e.drafter();
          for (const LoadAdjustment& a : e.load_adjustments()) skipped |= a.kind == "drafter" && a.to == "none";
        }
      }
      const std::string what =
          "a recommended drafter standing only on a probed split: passed over, plain decoding loads (" + drafter +
          "): " + why;
      check(ok && drafter == "none" && skipped, what);
      std::error_code ec;
      std::filesystem::remove(packed, ec);
    }
    delegated.plan_apply = plan_apply_before;
  }

  // A load that comes back to an engine with a model open (load()'s retry without the joint fit after an exit that
  // left the first open, or a load again) closes it before it opens another: never two at once.
  {
    reset_hooks();
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.speculative = false;
    Engine e;
    err.clear();
    g_open_now = g_open_most = 0;
    const bool first = e.load(model, eo, &err), second = first && e.load(model, eo, &err);
    check(first && second && g_open_now == 1 && g_open_most == 1,
          "a load into an engine with a model open closes it first (" + std::to_string(g_open_most) +
              " open at once): " + err);
  }

  // Where host memory, not the GPU, stops the elastic fit (no RAM left beside --ram-reserve for the experts that would
  // leave the device), the error leads with host memory (it led with the failed open's "Not enough VRAM while loading
  // weights").
  {
    reset_hooks();
    g_expert_caps = true;
    g_allocator_experts = 6;  // the device refuses more than six experts per layer
    g_total_vram = 12ull << 30;
    g_free_vram = g_target_bytes + (512ull << 20) + 4 * (64ull << 20) +
                  plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    EngineOptions eo;
    eo.prefill_chunk = 128;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.speculative = false;
    eo.drafter = "none";
    eo.ram_reserve = int64_t(os::system_memory().available);  // nothing left for weights off the GPU
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);  // before the check: MSVC builds its message first
    check(!loaded && err.find("Not enough host memory for 128-token context: ") == 0 &&
              err.find("The last attempt: backend open: Not enough VRAM") != std::string::npos,
          "where host memory stops the fit, the error leads with host memory: " + err);
  }

  // The host memory the error names is the split's the host room stopped, the one with the most on the GPU that fits
  // it (four experts a layer: four of 1 GiB off it), not the deepest one tried (none resident, all eight off it,
  // which the error named before as if it were the load's).  No room beside --ram-reserve, as above; experts of 1 GiB,
  // so the machine's available memory growing between the test's read and the load's does not make room.
  {
    reset_hooks();
    g_expert_caps = true;
    g_expert_bytes = 1ull << 30;
    g_allocator_experts = 6;
    g_total_vram = 16ull << 30;
    g_free_vram = g_target_bytes + (512ull << 20) + 4 * g_expert_bytes +
                  plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    EngineOptions eo;
    eo.prefill_chunk = 128;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.speculative = false;
    eo.drafter = "none";
    eo.ram_reserve = int64_t(os::system_memory().available);
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);  // before the check: MSVC builds its message first
    check(!loaded && err.find("Not enough host memory for 128-token context: the split with the most on the GPU that "
                              "fits it (4 resident experts a layer) needs 4096 MiB of host memory") == 0,
          "the host memory error names the split it stopped and that split's bytes: " + err);
  }

  // Where host memory stops the split and the GPU keeps a part of the session that grows with the context more slowly
  // than K/V (QSA's group index keys beside its host store: not GPU-only K/V), the split host memory takes is the
  // open's where the GPU holds it beside the least context (Flash-Next UD-IQ1_S at --ctx 1048576 on a 16 GB GPU with
  // 11.6 GiB of host room opened the whole weights and said only "Not enough VRAM while loading weights").  Experts of
  // 1 GiB, host room for three off the GPU (3.5 GiB), so five stay resident; a session of 64 MiB + 4 KiB a token (half
  // a K/V row of 16 KiB is GPU-only K/V's threshold), 320 MiB at the 65,536 asked.  Where the GPU holds four beside
  // any context, the load fails leading with host memory; where it holds five beside the least context, the open takes
  // five, and the session's placement decides the context.
  if (const uint64_t avail = os::system_memory().available; avail > (8ull << 30)) {
    for (const int gpu_experts : {4, 5}) {
      reset_hooks();
      g_expert_caps = true;
      g_expert_bytes = 1ull << 30;
      g_est_runtime = true;
      g_session_bytes = 64ull << 20;
      g_est_oracle_per_tok = 4096;
      g_kv_row_bytes = 16ull << 10;
      g_total_vram = 16ull << 30;
      g_free_vram = g_target_bytes + (512ull << 20) + uint64_t(gpu_experts) * g_expert_bytes + (224ull << 20) +
                    plan::device_reserve(g_total_vram, os::gpu_memory_paged());
      EngineOptions eo;
      eo.prefill_chunk = 128;
      eo.backend = "test-host-kv";
      eo.max_ctx = 65536;
      eo.ctx_given = true;
      eo.speculative = false;
      eo.drafter = "none";
      eo.ram_reserve = int64_t(os::system_memory().available - (3584ull << 20));
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      if (gpu_experts == 4)
        check(!loaded && err.find("Not enough host memory for 65536-token context: the split with the most on the "
                                  "GPU that fits it (4 resident experts a layer) needs 4096 MiB") == 0,
              "a host-limited split the GPU holds beside no context fails leading with host memory: " + err);
      else
        check(g_open_calls >= 1 && err.find("while loading weights") == std::string::npos,
              "a host-limited split the GPU holds beside the least context opens at it, not the whole weights "
              "(opens " + std::to_string(g_open_calls) + "): " + err);
    }
  } else {
    std::printf("elastic_load_test: the host-limited split cases need 8 GiB of available memory (%llu MiB)\n",
                (unsigned long long)(avail >> 20));
  }

  // The fit leaves a session's own host memory (its checkpoints) room beside the experts it moves off the GPU, from
  // the first attempt whose weights opened.  512 MiB experts; every one fits the estimate, but a session's 256 MiB do
  // not fit beside them (the first attempt, which opens), and the device then refuses seven and six resident.  Host
  // room: 4.5 experts.  Unknown to the fit, the session's 512 MiB would leave 3.5: after the refusal at six the
  // retry's step down to four would take 4 experts of host memory, where five leaves the session its share; counted,
  // the fit takes five.  With 1.5 experts of host room and a session of 1.5, no split leaves the session any: the fit
  // fails, naming host memory and the session's share, where without it the load takes seven.
  if (const uint64_t avail = os::system_memory().available; avail > (6ull << 30)) {
    for (int scenario = 0; scenario < 4; ++scenario) {
      const bool counted = scenario % 2 == 1, tight = scenario >= 2;
      reset_hooks();
      g_expert_caps = true;
      g_expert_bytes = 512ull << 20;
      g_session_bytes = 256ull << 20;
      g_session_host_bytes = counted ? (tight ? 768ull << 20 : 512ull << 20) : 0;
      if (!tight) g_refused_experts = {7, 6};
      g_total_vram = 24ull << 30;
      g_free_vram = g_target_bytes + (512ull << 20) + 8 * g_expert_bytes +
                    plan::device_reserve(g_total_vram, os::gpu_memory_paged());
      EngineOptions eo;
      eo.prefill_chunk = 128;
      eo.backend = "test-host-kv";
      eo.max_ctx = 128;
      eo.speculative = false;
      eo.drafter = "none";
      const uint64_t room = tight ? 768ull << 20 : 2304ull << 20;
      eo.ram_reserve = int64_t(os::system_memory().available - room);
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      if (!tight)
        check(loaded && int(g_used_experts) - 1 == (counted ? 5 : 4),
              std::string(counted ? "the fit leaves the session's host memory room: five experts resident, not four"
                                  : "with no session host memory the retry steps down to four") +
                  " (" + std::to_string(int(g_used_experts) - 1) + "): " + err);
      else if (counted) {
        // The share named: the test's 768 MiB and what the backend's own session keeps there (CUDA: checkpoints).
        const size_t at = err.find(" MiB a session keeps there");
        const size_t from = at == std::string::npos ? at : err.rfind(' ', at - 1);
        const long share = at == std::string::npos ? 0 : std::atol(err.c_str() + from + 1);
        check(!loaded && err.find("Not enough host memory for 128-token context: ") == 0 && share >= 768,
              "where no split leaves the session its host memory, the fit fails naming it (" +
                  std::to_string(share) + " MiB): " + err);
      } else
        check(loaded && int(g_used_experts) - 1 == 7, "without the session's host memory seven fit: " + err);
    }
  } else {
    std::printf("elastic_load_test: the session host room scenarios need 6 GiB of available memory (%llu MiB)\n",
                (unsigned long long)(avail >> 20));
  }

  // Exactly 32 decimal GB after the plain target. Adding any drafter crosses the old precision threshold.
  const uint64_t target_file_bytes = g_file_bytes;
  auto threshold_device = [&] {
    reset_hooks();
    g_total_vram = 40ull << 30;
    g_free_vram = 32000000000ull + target_file_bytes;
    // The target-only estimate leaves room for exactly 512 K/V positions. Generate on both sides of the switch.
    const uint64_t reserve = plan::device_reserve(g_total_vram, os::gpu_memory_paged());
    g_kv_row_bytes = (g_free_vram - g_target_bytes - (512ull << 20) - reserve) / 512;
  };
  EngineOptions contract;
  contract.backend = "test-host-kv";
  contract.max_ctx = 1024;
  contract.speculative = false;
  std::vector<int32_t> plain_greedy, plain_sampled;
  threshold_device();
  {
    Engine plain;
    if (!plain.load(model, contract, &err)) { check(false, err); return 1; }
    plain_greedy = tokens(plain, 510);
    plain_sampled = tokens(plain, 510, true);
    check(plain_greedy.size() == 12 && plain_sampled.size() == 12, "plain greedy and fixed-seed reference");
    check(g_target_options == std::vector<std::pair<int, int>>{{0, 512}}, "target-only binary16 and AUTO switch");
  }
  contract.speculative = true;
  contract.drafter = "all";
  for (Refusal refusal : {Refusal::lower, Refusal::size}) {
    threshold_device();
    g_refusal = refusal;
    if (refusal == Refusal::size) g_dflash_savings = 0;  // reopen with only MTP after the sizing failure
    Engine retried;
    if (!retried.load(model, contract, &err)) { check(false, err); return 1; }
    check(g_open_calls == 2 && g_file_bytes > target_file_bytes &&
              std::all_of(g_target_options.begin(), g_target_options.end(),
                          [](auto x) { return x == std::make_pair(0, 512); }),
          "lower/seq_size OOM reaches elastic retry with the plain target contract");
    if (probe_eo.backend == "cuda") {
      for (int positions : {0, INT32_MAX}) {
        flyx_seq_layout l = retried.kv_layout();
        l.device_positions = positions;
        flyx_seq_size size{};
        check(g_backend->seq_size(retried.bmodel(), &l, &size) == 0 && size.strata_from == 512,
              "physical K/V placement preserves the CUDA attention switch");
      }
    }
    check(tokens(retried, 510) == plain_greedy && tokens(retried, 510, true) == plain_sampled,
          "greedy and fixed-seed tokens across the AUTO switch match plain decoding");
  }
  threshold_device();
  g_dflash_bytes = g_free_vram;  // preflight drops DFlash2 before the first upload
  g_dflash_savings = 0;
  {
    Engine fitted;
    if (!fitted.load(model, contract, &err)) { check(false, err); return 1; }
    check(std::string(fitted.drafter()) == "mtp" &&
              g_target_options == std::vector<std::pair<int, int>>{{0, 512}},
          "preflight keeps the plain target contract on the first upload");
    check(tokens(fitted, 510) == plain_greedy && tokens(fitted, 510, true) == plain_sampled,
          "preflight preserves greedy and fixed-seed decoding across the switch");
  }
  if (probe_eo.backend == "cuda") {
    // A packed down projection selects Q8 for an otherwise floating target. A fixed gate|up stack of a packed and
    // a floating member is held in the format of most of its weights (packed blocks on a tie, the other member
    // quantized into it), BF16 when the floating one is larger. The drafter projection reveals AUTO's choice.
    const flyx_tensor_view dense{"float", FLYX_DT_BF16, 2, {3, 256, 0, 0}, nullptr, 3 * 512};
    const flyx_tensor_view packed{"down", FLYX_DT_GGML_Q4_K, 2, {3, 256, 0, 0}, nullptr, 3 * 144};
    const flyx_tensor_view wider{"float", FLYX_DT_BF16, 2, {6, 256, 0, 0}, nullptr, 6 * 512};
    const flyx_weight ws[] = {{&dense, nullptr, nullptr, FLYX_ACT_Q8, 0}, {&packed, nullptr, nullptr, FLYX_ACT_Q8, 0},
                              {&dense, nullptr, nullptr, FLYX_ACT_Q8, 0}, {&wider, nullptr, nullptr, FLYX_ACT_Q8, 0}};
    flyx_block blocks[2]{};
    blocks[0].kind = FLYX_BLOCK_MLP;
    blocks[0].mlp.gate = blocks[0].mlp.up = 0;
    blocks[0].mlp.down = 1;
    blocks[1].kind = FLYX_BLOCK_DFLASH2;
    auto& df = blocks[1].dflash2;
    df.draft_from = 1;
    df.sel_rank = 16;
    df.fc = 2;
    df.hidden_norm.w = df.norm.w = df.sel_hid = df.sel_pred = df.sel_succ = -1;
    flyx_model_desc d{};
    d.n_weights = 4;
    d.weights = ws;
    d.n_blocks = 2;
    d.blocks = blocks;
    flyx_open_options opts{};
    flyx_load_estimate est{};
    auto draft_bytes = [&] {
      return g_backend->estimate_load(&d, &opts, 0, 0, &est) == 0 ? est.draft_weights_bytes : UINT64_MAX;
    };
    check(draft_bytes() == 3 * 272, "AUTO sees the packed down projection of a mixed target");
    std::swap(blocks[0].mlp.up, blocks[0].mlp.down);
    check(draft_bytes() == 3 * 272, "AUTO sees a gate/up stack half packed as held packed");
    blocks[0].mlp.gate = 3;
    check(draft_bytes() == 3 * 512, "AUTO sees a gate/up stack mostly floating as held in BF16");
    return flyx::test::finish("elastic_load_test");
  }

  const auto assets = std::filesystem::path(model).parent_path();
  for (const char* file : {"tiny_eagle4.flyx", "tiny_dspark.flyx"}) {
    reset_hooks();
    g_oom_eagle4 = g_oom_any_dflash = true;
    g_dflash_savings = 0;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "all";
    Engine e;
    if (!e.load((assets / file).string(), eo, &err)) { check(false, err); return 1; }
    check(std::string(e.drafter()) == "mtp" && !e.options().draft_trees && e.kv_layout().method == FLYX_KV_AUTO &&
              g_open_calls == 2 && tokens(e) == ref_tokens, std::string(file) + " OOM keeps MTP and target AUTO");
  }
  for (int switch_at : {16, 128}) {
    std::vector<int32_t> greedy, sampled;
    for (int mode = 0; mode < 3; ++mode) {
      reset_hooks();
      g_auto_switch = switch_at;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 128;
      eo.drafter = mode == 2 ? "dspark" : "none";
      if (mode) eo.drafter_files = {(assets / "tiny_dspark_qwen3.flyx").string()};
      Engine e;
      if (!e.load((assets / "tiny_qwen3.flyx").string(), eo, &err)) { check(false, err); return 1; }
      const bool trees = mode == 2 && switch_at >= eo.max_ctx;
      check(e.options().draft_trees == trees && e.kv_layout().method == (trees ? FLYX_KV_READ_ALL : FLYX_KV_AUTO) &&
                g_target_options.back().second >= 0, "DSpark trees respect the target-only switch");
      if (!mode) {
        greedy = tokens(e, 20);
        sampled = tokens(e, 20, true);
      } else {
        check(greedy.size() == 12 && sampled.size() == 12 && tokens(e, 20) == greedy && tokens(e, 20, true) == sampled,
              "disabled and active DSpark preserve greedy and fixed-seed tokens");
      }
    }
  }

  // 1. Roomy VRAM: both MTP and DFlash2 load with zero adjustments and backend-reported draft_weights.
  {
    reset_hooks();
    g_total_vram = 32ull << 30;
    g_free_vram = 28ull << 30;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "all";
    eo.backend_options = "vision=host,vision=gpu,vision_quant=fp4";
    Engine e;
    check(e.load(model, eo, &err), "roomy VRAM loads mtp+dflash2: " + err);
    check(std::string(e.drafter()) == "mtp+dflash2" && e.draft_weights() == "exact" &&
              e.load_adjustments().empty() && g_open_calls == 1,
          "roomy VRAM keeps mtp+dflash2 (exact) with no adjustments and 1 open call");
    check(g_opaque_options.empty() && g_vision_device == FLYX_VISION_DEV_GPU &&
              g_vision_quant == FLYX_VISION_QUANT_NVFP4 &&
              e.options().vision_device == "gpu" && e.options().vision_quant == "nvfp4",
          "legacy vision keys resolve once into the typed options used for open and reporting");
    check(tokens(e) == ref_tokens, "roomy mtp+dflash2 matches plain greedy tokens");
  }

  // 2. FLYX_ERR_OOM on non-NVFP4 DFlash2: steps down typed oo.draft_weights -> NVFP4 and succeeds cleanly.
  {
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_oom_non_nvfp4_dflash = true;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "all";
    Engine e;
    check(e.load(model, eo, &err), "FLYX_ERR_OOM on non-NVFP4 DFlash2 retries with draft_weights=nvfp4: " + err);
    check(std::string(e.drafter()) == "mtp+dflash2" && e.draft_weights() == "nvfp4",
          "active config reports mtp+dflash2 with draft_weights=nvfp4");
    check(e.load_adjustments().size() == 1 && e.load_adjustments()[0].kind == "draft_weights" &&
              e.load_adjustments()[0].to == "nvfp4" &&
              e.load_adjustments()[0].detail == "DFlash2 drafter weights quantized to NVFP4 (4-bit) to save VRAM",
          "single draft_weights -> nvfp4 adjustment reported with its dashboard translation key");
    check(g_open_calls == 2 && g_seen_dw.back() == FLYX_DRAFT_WEIGHTS_NVFP4,
          "second open call passed typed FLYX_DRAFT_WEIGHTS_NVFP4");
    check(tokens(e) == ref_tokens, "nvfp4-degraded mtp+dflash2 matches plain greedy tokens");
  }

  // 3. FLYX_ERR_OOM on any DFlash2: drops DFlash2, retains MTP, coalesces superseded draft_weights adjustment.
  {
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_oom_any_dflash = true;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "all";
    Engine e;
    check(e.load(model, eo, &err), "OOM on DFlash2 drops DFlash2 and keeps MTP: " + err);
    check(std::string(e.drafter()) == "mtp" && e.draft_weights() == "nvfp4",
          "active drafter is mtp (nvfp4)");
    check(e.load_adjustments().size() == 1 && e.load_adjustments()[0].kind == "drafter" &&
              e.load_adjustments()[0].from == "mtp+dflash2" && e.load_adjustments()[0].to == "mtp",
          "superseded draft_weights adjustment cleaned up; single drafter mtp+dflash2 -> mtp adjustment reported");
    check(tokens(e) == ref_tokens, "MTP-fallback matches plain greedy tokens");
  }

  // 3b. The same with z-lab's DFlash in the block slot (tiny_dflash.flyx, beside tiny.flyx): the block drafter goes
  // whatever its kind, and MTP stays.
  {
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_oom_any_dflash = true;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "all";
    Engine e;
    const std::string dflash_model = model.substr(0, model.find_last_of("/\\") + 1) + "tiny_dflash.flyx";
    check(e.load(dflash_model, eo, &err), "OOM on DFlash drops DFlash and keeps MTP: " + err);
    check(std::string(e.drafter()) == "mtp" && e.load_adjustments().size() == 1 &&
              e.load_adjustments()[0].kind == "drafter" && e.load_adjustments()[0].from == "mtp+dflash" &&
              e.load_adjustments()[0].to == "mtp" &&
              e.load_adjustments()[0].detail.find("DFlash drafter skipped") != std::string::npos,
          "a single drafter mtp+dflash -> mtp adjustment, naming DFlash");
  }

  // 4. Explicit --drafter dflash2 on a model that also has embedded MTP: a drafter the caller named is never skipped.
  // Its weights may still step down to NVFP4 (the drafter stays); when that does not fit either, the load fails as a
  // load without elastic loading does, and says why.
  {
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_oom_any_dflash = true;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "dflash2";
    Engine e;
    err.clear();
    check(!e.load(model, eo, &err) && err.find("Not enough VRAM") != std::string::npos,
          "explicit dflash2 that does not fit fails instead of falling back to MTP: " + err);
    check(g_open_calls == 2 && g_seen_dw.back() == FLYX_DRAFT_WEIGHTS_NVFP4,
          "explicit dflash2 tried its NVFP4 weights once, and no drafter was dropped");
  }

  // 5. FLYX_ERR_OOM on all neural drafters: drops all drafters, keeps prompt lookup, single coalesced adjustment.
  {
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_oom_any_drafter = true;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "all";
    eo.lookup = true;
    Engine e;
    check(e.load(model, eo, &err), "OOM on all neural drafters falls back to prompt lookup: " + err);
    check(std::string(e.drafter()) == "none" && !e.lookup_widths().empty() && e.draft_weights().empty(),
          "active drafter is none with prompt lookup intact and empty draft_weights");
    check(e.load_adjustments().size() == 1 && e.load_adjustments()[0].kind == "drafter" &&
              e.load_adjustments()[0].from == "mtp+dflash2" && e.load_adjustments()[0].to == "none" &&
              e.load_adjustments()[0].detail.find("prompt lookup") != std::string::npos,
          "single coalesced drafter -> none adjustment mentions prompt lookup");
    check(tokens(e) == ref_tokens, "lookup-only fallback matches plain greedy tokens");
  }

  // 5b. Automatic drafters on a file with an MTP layer and DFlash2 of its own: the load keeps the MTP layer
  // (choose_drafters); where it does not fit, the file's DFlash2 is tried before speculation goes
  // (Model::drafter_fallbacks), as it loads when named, and where that does not fit either the load goes on with none,
  // neither tried again (DFlash2's own fallback is the MTP layer).
  {
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_oom_any_mtp = true;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    Engine named;
    eo.drafter = "dflash2";
    check(named.load(model, eo, &err) && std::string(named.drafter()) == "dflash2",
          "DFlash2 named loads where the MTP layer does not fit: " + err);
    eo.drafter = "";
    Engine e;
    check(e.load(model, eo, &err), "automatic drafters where the MTP layer does not fit: " + err);
    check(std::string(e.drafter()) == "dflash2" && !e.load_adjustments().empty() &&
              e.load_adjustments().back().kind == "drafter" && e.load_adjustments().back().from == "mtp" &&
              e.load_adjustments().back().to == "dflash2",
          std::string("the MTP layer does not fit: the file's own DFlash2 drafts (") + e.drafter() + ")");
    check(tokens(e) == ref_tokens, "the file's DFlash2 in place of its MTP layer matches plain greedy tokens");
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_oom_any_drafter = true;
    Engine none;
    check(none.load(model, eo, &err) && std::string(none.drafter()) == "none",
          "neither fits: no drafter, neither tried again (" + std::to_string(g_open_calls) + " opens): " + err);
  }

  // 6. Strict mode (elastic_load=false, used by flyx bench): fails immediately without silently degrading.
  {
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_oom_any_dflash = true;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "all";
    eo.elastic_load = false;
    Engine e;
    err.clear();
    check(!e.load(model, eo, &err) && g_open_calls == 1 && err.find("Not enough VRAM") != std::string::npos,
          "elastic_load=false refuses OOM immediately without retrying or degrading");
  }

  // 7. Non-OOM error never triggers elastic retries (even if the message mentions VRAM — ABI 48 checks FLYX_ERR_OOM).
  {
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_non_vram_error = true;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "all";
    Engine e;
    err.clear();
    check(!e.load(model, eo, &err) && g_open_calls == 1 && err.find("unknown option") != std::string::npos,
          "non-VRAM error fails immediately on first attempt without degrading");

    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_generic_rc_with_vram_text = true;
    Engine e2;
    err.clear();
    check(!e2.load(model, eo, &err) && g_open_calls == 1,
          "generic return code -1 never retries even when error text mentions VRAM");
  }

  // 8. Total OOM even at minimal plain config fails cleanly after exhausting ladder.
  {
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_oom_always = true;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "all";
    Engine e;
    err.clear();
    check(!e.load(model, eo, &err) && err.find("Not enough VRAM") != std::string::npos,
          "unrecoverable OOM fails cleanly with itemized VRAM error");
  }

  // 9. Pre-flight check via estimate_load: when free VRAM cannot hold weights + reserve + runtime, skips drafters
  // BEFORE the first open() call.
  {
    reset_hooks();
    g_total_vram = 16ull << 30;
    g_free_vram = 9ull << 30;  // target=8 GiB fits alone (~9.3 GiB hard need -> drops all drafters pre-flight)
    g_target_bytes = 7ull << 30;
    g_dflash_bytes = 3800ull << 20;
    g_dflash_savings = 2700ull << 20;
    g_mtp_bytes = 2ull << 30;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "all";
    Engine e;
    check(e.load(model, eo, &err), "pre-flight tight VRAM succeeds on first open call: " + err);
    check(g_open_calls == 1 && std::string(e.drafter()) == "none" && !e.load_adjustments().empty(),
          "pre-flight skipped drafters before uploading weights (1 open call, drafter=none)");
    check(tokens(e) == ref_tokens, "pre-flight degraded load matches plain greedy tokens");
  }

  // 10. Meaningful NVFP4 savings threshold: tiny savings (e.g. 40 MiB on a 1.1 GiB Q4_K_M GGUF drafter) must NOT
  // trigger a spurious auto -> nvfp4 comfort-margin downgrade, whereas large savings (2.7 GiB on BF16) must.
  {
    reset_hooks();
    g_total_vram = 16ull << 30;
    g_free_vram = 12ull << 30;  // hard_need (~10.9 GiB) fits, comfort_need (~12.4 GiB) exceeds 12 GiB
    g_target_bytes = 8500ull << 20;
    g_dflash_bytes = 1100ull << 20;
    g_dflash_savings = 40ull << 20;  // ~3.6% (< 128 MiB and < 10%)
    g_mtp_bytes = 0;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 128;
    eo.drafter = "dflash2";
    Engine e;
    check(e.load(model, eo, &err), "small NVFP4 savings loads cleanly: " + err);
    check(g_open_calls == 1 && g_seen_dw.back() == FLYX_DRAFT_WEIGHTS_AUTO && e.load_adjustments().empty(),
          "small (<128 MiB / <10%) NVFP4 savings does NOT trigger spurious auto -> nvfp4 downgrade");

    // Same comfort pressure, now with large meaningful savings (BF16 drafter -> NVFP4 saves 2.7 GiB / 71%):
    reset_hooks();
    g_total_vram = 16ull << 30;
    g_free_vram = 13500ull << 20;  // weights 8.5+3.8=12.3 + reserve ~0.8 + min 0.5 = 13.6 GiB (> 13.5) -> steps to NVFP4
    g_target_bytes = 8500ull << 20;
    g_dflash_bytes = 3800ull << 20;
    g_dflash_savings = 2700ull << 20;
    g_mtp_bytes = 0;
    Engine e2;
    check(e2.load(model, eo, &err), "large NVFP4 savings steps down pre-flight: " + err);
    check(g_open_calls == 1 && g_seen_dw.back() == FLYX_DRAFT_WEIGHTS_NVFP4 && e2.draft_weights() == "nvfp4" &&
              e2.load_adjustments().size() == 1 && e2.load_adjustments()[0].kind == "draft_weights",
          "large (>=128 MiB & >=10%) NVFP4 savings triggers pre-flight auto -> nvfp4 in 1 open call");
  }

  // 10. Nothing left to drop (no drafter) and a session that does not fit while prefill passes are longer than 256
  // rows (its buffers are sized by them, and a round's graphs on such a session): the load halves the passes until
  // it fits.  A prompt longer than two passes, its last pass over 16 rows, gives one pass's tokens (numerics.md: K).
  // A prefill size the caller gave is kept, and so is a pass no shorter for halving (an alignment of 512 rows).
  {
    const int prompt = 2 * kElasticMinPrefill + 88;
    reset_hooks();
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 1024;
    eo.drafter = "none";
    Engine plain;
    check(plain.load(model, eo, &err) && plain.prefill_chunk() >= prompt,
          "the reference: the prompt in one prefill pass (" + std::to_string(plain.prefill_chunk()) + " rows) " + err);
    const std::vector<int32_t> want = tokens(plain, prompt);
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_refusal = Refusal::size;
    g_size_max_rows = kElasticMinPrefill;
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    check(loaded, "a session that does not fit retries with shorter prefill passes: " + err);
    const auto& adj = e.load_adjustments();
    check(g_open_calls >= 2 && adj.size() == 1 && adj[0].kind == "prefill_chunk" &&
              adj[0].from == std::to_string(plain.prefill_chunk()) && e.prefill_chunk() == kElasticMinPrefill,
          "one adjustment: prefill passes halved to " + std::to_string(e.prefill_chunk()) + " rows, " +
              std::to_string(g_open_calls) + " opens");
    check(want.size() == 12 && tokens(e, prompt) == want,
          "a prompt of " + std::to_string(prompt) + " rows in passes of 256: one pass's greedy tokens");
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_refusal = Refusal::size;
    g_size_max_rows = kElasticMinPrefill;
    g_align = 512;
    Engine a;
    err.clear();
    const bool aligned = a.load(model, eo, &err);
    check(!aligned && g_open_calls == 2,
          "an alignment of 512 rows: passes of 512, then no retry that would not shorten them (" +
              std::to_string(g_open_calls) + " opens): " + err);
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_refusal = Refusal::size;
    g_size_max_rows = kElasticMinPrefill;
    eo.prefill_chunk = 1024;
    Engine f;
    err.clear();
    const bool given = f.load(model, eo, &err);
    check(!given && g_open_calls == 1, "a prefill size the caller gave is kept: " + err);
    // Beside a drafter the caller named, the passes keep their size (plain decoding, fitting with longer ones,
    // could give a prompt other tokens): the load fails and says so.
    reset_hooks();
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_refusal = Refusal::size;
    g_size_max_rows = kElasticMinPrefill;
    eo.prefill_chunk = 0;
    eo.drafter = "mtp";
    Engine named;
    err.clear();
    const bool kept = named.load(model, eo, &err);
    bool halved = false;
    for (const auto& a : named.load_adjustments()) halved = halved || a.kind == "prefill_chunk";
    check(!kept && !halved && err.find("Beside --drafter mtp, prefill passes stay") != std::string::npos,
          "--drafter mtp: no shorter prefill passes, the load refused with the reason: " + err);
  }

  // 11. Explicit --vram-reserve and backend reserve_floor apply to both AUTO exact/Strata boundary (auto_from) and
  // elastic pre-flight checks.
  {
    reset_hooks();
    set_vram(16ull << 30, 12ull << 30);
    g_target_bytes = 8ull << 30;
    g_kv_row_bytes = 1ull << 20;  // 1 MiB per token
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 4096;
    eo.drafter = "none";
    eo.kv_method = "auto";
    eo.vram_reserve = int64_t(1ull << 30);  // 1 GiB reserve -> 2.5 GiB left -> 2560 tokens
    Engine e_lo;
    check(e_lo.load(model, eo, &err), "auto_from with 1 GiB vram_reserve loads: " + err);
    const int auto_from_1g = g_target_options.empty() ? -1 : g_target_options.back().second;

    reset_hooks();
    set_vram(16ull << 30, 12ull << 30);
    g_target_bytes = 8ull << 30;
    g_kv_row_bytes = 1ull << 20;
    eo.vram_reserve = int64_t(2ull << 30);  // 2 GiB reserve -> 1.5 GiB left -> 1536 tokens (1024 fewer)
    Engine e_hi;
    check(e_hi.load(model, eo, &err), "auto_from with 2 GiB vram_reserve loads: " + err);
    const int auto_from_2g = g_target_options.empty() ? -1 : g_target_options.back().second;
    check(auto_from_1g == 2560 && auto_from_2g == 1536,
          "vram_reserve shifts AUTO exact/Strata auto_from boundary (" + std::to_string(auto_from_1g) + " -> " +
              std::to_string(auto_from_2g) + ")");

    // Backend-reported reserve_floor clamps --vram-reserve 0 on auto_from.
    reset_hooks();
    set_vram(16ull << 30, 12ull << 30, 1ull << 30);
    g_target_bytes = 8ull << 30;
    g_kv_row_bytes = 1ull << 20;
    eo.vram_reserve = 0;
    Engine e_floor;
    check(e_floor.load(model, eo, &err), "auto_from with 0 vram_reserve and 1 GiB reserve_floor loads: " + err);
    const int auto_from_floor = g_target_options.empty() ? -1 : g_target_options.back().second;
    check(auto_from_floor == 2560,
          "backend reserve_floor clamps vram_reserve=0 on auto_from (got " + std::to_string(auto_from_floor) + ")");

    // Elastic pre-flight: target 8.5 GiB + dflash 3.8 GiB + min_runtime 0.5 GiB = 12.8 GiB.
    // With 15.0 GiB free and vram_reserve = 256 MiB: comfort_need = 14.55 GiB <= 15.0 GiB -> stays.
    reset_hooks();
    set_vram(16ull << 30, 15000ull << 20, 256ull << 20);
    g_target_bytes = 8500ull << 20;
    g_dflash_bytes = 3800ull << 20;
    g_dflash_savings = 2700ull << 20;
    g_mtp_bytes = 0;
    EngineOptions eo_pf;
    eo_pf.backend = "test-host-kv";
    eo_pf.max_ctx = 128;
    eo_pf.drafter = "dflash2";
    eo_pf.vram_reserve = 0;  // clamped to 256 MiB floor: hard=13068 MiB, comfort=14604 MiB <= 15000 MiB -> keeps auto
    Engine e_keep;
    check(e_keep.load(model, eo_pf, &err), "low reserve_floor keeps dflash2 in elastic pre-flight: " + err);
    check(g_open_calls == 1 && g_seen_dw.back() == FLYX_DRAFT_WEIGHTS_AUTO && e_keep.load_adjustments().empty(),
          "low reserve_floor avoids unnecessary pre-flight step-down");

    reset_hooks();
    set_vram(16ull << 30, 15000ull << 20, 2048ull << 20);
    g_target_bytes = 8500ull << 20;
    g_dflash_bytes = 3800ull << 20;
    g_dflash_savings = 2700ull << 20;
    g_mtp_bytes = 0;
    eo_pf.vram_reserve = 0;  // clamped to 2048 MiB floor: hard=14860 MiB, comfort=16396 MiB > 15000 MiB -> steps to nvfp4
    Engine e_floor_step;
    check(e_floor_step.load(model, eo_pf, &err), "high reserve_floor steps down in elastic pre-flight: " + err);
    check(g_open_calls == 1 && g_seen_dw.back() == FLYX_DRAFT_WEIGHTS_NVFP4 && !e_floor_step.load_adjustments().empty(),
          "backend reserve_floor clamps vram_reserve=0 in elastic pre-flight");

    reset_hooks();
    set_vram(16ull << 30, 15000ull << 20);
    g_target_bytes = 8500ull << 20;
    g_dflash_bytes = 3800ull << 20;
    g_dflash_savings = 2700ull << 20;
    g_mtp_bytes = 0;
    eo_pf.vram_reserve = int64_t(2048ull << 20);  // explicit 2 GiB reserve -> steps to nvfp4
    Engine e_step;
    check(e_step.load(model, eo_pf, &err), "high vram_reserve steps down in elastic pre-flight: " + err);
    check(g_open_calls == 1 && g_seen_dw.back() == FLYX_DRAFT_WEIGHTS_NVFP4 && !e_step.load_adjustments().empty(),
          "high vram_reserve triggers pre-flight auto -> nvfp4 step-down");
  }

  // 12. Backend reserve_floor is honored upfront at load time, and any late FLYX_ERR_OOM during Session::init fails
  // cleanly with actionable advice while leaving the loaded Engine plan and ResourceLedger weight lease untouched.
  {
    reset_hooks();
    g_custom_memory = true;
    g_total_vram = 4ull << 30;
    g_mem_weights = 2ull << 30;
    g_mem_workspace = 0;
    g_free_vram = 1536ull << 20;        // have = 3.5 GiB; with 256 MiB floor -> 1280 MiB session room
    g_reserve_floor = 256ull << 20;
    g_seq_per_ctx_bytes = 128ull << 10;  // 8192 ctx -> 1088 MiB (fits 1280), 4096 ctx -> 576 MiB (fits 768)
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 8192;
    eo.drafter = "none";
    eo.kv_ram = 0;
    eo.vram_reserve = 0;
    Engine e;
    check(e.load(model, eo, &err), "initial load with low reserve_floor succeeds: " + err);
    check(e.options().max_ctx == 8192 && e.budget().device_reserve == (256ull << 20),
          "initial plan keeps 8192 ctx at 256 MiB floor");
    const uint64_t expected_fixed = 2ull << 30;
    const uint64_t expected_session = e.session_bytes();
    check(e.ledger().used() == expected_fixed && expected_session > 0,
          "loaded engine holds fixed weight lease and positive session_bytes");

    // Late OOM on seq_new_in fails cleanly without mutating engine options, budget, or fixed weight lease.
    g_oom_raise_floor = 768ull << 20;
    Session failed(&e);
    std::string init_err;
    const bool init_ok = failed.init(&init_err);
    check(!init_ok && init_err.find("seq_new:") != std::string::npos &&
              init_err.find("simulated late VMM fallback OOM") != std::string::npos &&
              init_err.find("smaller quantization") != std::string::npos,
          "late seq_new_in OOM refuses cleanly with actionable advice: " + init_err);
    check(g_seq_new_calls == 1 && e.options().max_ctx == 8192 && e.budget().device_reserve == (256ull << 20) &&
              e.session_bytes() == expected_session && e.ledger().used() == expected_fixed,
          "late OOM leaves engine context, budget, session_bytes, and fixed weight lease intact");

    // Once transient OOM clears, a subsequent session still succeeds cleanly on the untouched engine.
    g_oom_raise_floor = 0;
    check(tokens(e) == ref_tokens, "subsequent session after clean OOM refusal reproduces plain greedy tokens");
    check(e.ledger().used() == expected_fixed, "ledger returns to fixed weight lease after session closes");

    // When the higher reserve_floor is reported upfront during load, plan_memory fits the context at load time.
    reset_hooks();
    g_custom_memory = true;
    g_total_vram = 4ull << 30;
    g_mem_weights = 2ull << 30;
    g_mem_workspace = 0;
    g_free_vram = 1536ull << 20;
    g_reserve_floor = 768ull << 20;
    g_seq_per_ctx_bytes = 128ull << 10;
    Engine e_high;
    check(e_high.load(model, eo, &err), "load with upfront 768 MiB reserve_floor succeeds: " + err);
    check(e_high.budget().device_reserve == (768ull << 20) && e_high.options().max_ctx < 8192,
          "upfront 768 MiB floor shrinks context at load time (" + std::to_string(e_high.options().max_ctx) + ")");
    check(tokens(e_high) == ref_tokens, "upfront floor-fitted engine reproduces plain greedy tokens");

  }

  {
    using Fitter = plan::ResidencyFitter;
    auto mk_mem = [](uint64_t total, uint64_t avail, uint64_t min_free = 0, uint64_t exec_ws = 0) {
      os::HostMemory m;
      m.total = m.host_total = total;
      m.available = m.host_available = avail;
      m.min_free = min_free;
      m.process_file = exec_ws;
      return m;
    };
    plan::HostKeepProfile prof;
    prof.has_measurement = true;
    prof.measured_extra = 512ull << 20;
    prof.exec_working_set = 256ull << 20;
    const uint64_t keep = plan::host_keep(mk_mem(32ull << 30, 10ull << 30, 64ull << 20, 256ull << 20), prof);
    // Only an unreported machine leaves the cap open: none available is none (a memory cgroup at its limit reports 0,
    // and offloading into it gets the process killed).
    check(Fitter::host_room(mk_mem(0, 0), 0) == UINT64_MAX && Fitter::host_room(mk_mem(16ull << 30, 0), 0) == 0,
          "unreported host RAM leaves the cap open; none available leaves no room");
    // --ram-reserve takes measured host_keep()'s place in the room offloaded weights may take.
    const os::HostMemory m32 = mk_mem(32ull << 30, 10ull << 30, 64ull << 20, 256ull << 20);
    check(Fitter::host_room(m32, 1ull << 30, -1, prof) == (10ull << 30) - keep - (1ull << 30) &&
              Fitter::host_room(m32, 1ull << 30, 0, prof) == (9ull << 30) &&
              Fitter::host_room(m32, 0, int64_t(4ull << 30), prof) == (6ull << 30),
          "ram_reserve replaces measured host_keep in the offload host room");
    // A host PLE table's room takes off the same reserves, the host reservation included (review r3).
    check(Fitter::ple_host_room(m32, 1ull << 30, -1, prof) == Fitter::host_room(m32, 1ull << 30, -1, prof) &&
              Fitter::ple_host_room(m32, 3ull << 30, 0, prof) == (7ull << 30) &&
              Fitter::ple_host_room(mk_mem(16ull << 30, 0), 0) == 0 &&
              Fitter::ple_host_room(mk_mem(0, 8ull << 30), 0) == 0,
          "the PLE table's host room is the offload host room, none where memory is unreported");
    for (bool pages_reclaimed : {false, true}) {
      Fitter fitter;
      int releases = 0;
      auto result = fitter.fit_weights(
          {4, 4}, {4, 4}, false,
          [](Fitter::Caps c) -> std::optional<flyx_load_estimate> {
            if (c != Fitter::Caps{2, 3}) return std::nullopt;
            flyx_load_estimate e{};
            e.offload_pinned_bytes = 4;
            e.offload_pageable_bytes = 8;
            return e;
          },
          [&] { return releases && pages_reclaimed ? 12u : 11u; }, [&] { ++releases; });
      check(releases == 1 && bool(result) == pages_reclaimed,
            "joint estimate retries host room once after page release");
    }
  }
  // 13. FLYX_KV_AUTO's switch for a load (ABI 60): the open locks the compatibility estimate (target-only, as before),
  // account() places the session with it, and the load freezes one literal position before any session: the
  // backend's advice for the placement with the copy, priced at it (plan::freeze_auto_switch).  Every session of the
  // load, short ones too, is made of that layout.  A backend option, --kv-gpu, --kv-ram 0 and --kv-method exact or
  // strata keep their own.
  {
    constexpr int kCtx = 4096;
    struct Loaded {
      bool ok = false;
      int lock = -1, frozen = 0, dev = 0, effective = 0, short_frozen = 0;
      std::string note;
      std::vector<flyx_seq_layout> sessions;
    };
    // `room`: the sessions' share of the GPU after the reserve; a position's K/V 1 MiB (640 KiB by the estimate the
    // open's switch is made of), its copies 16 KiB.
    // `estimate_row`: a position's K/V by the estimate the open's switch is made of.
    auto load = [&](uint64_t room, const std::string& method = "auto", int kv_gpu = -1, int64_t kv_ram = -1,
                    const std::string& backend_opts = "", const std::string& drafter = "none",
                    uint64_t estimate_row = 640ull << 10) {
      reset_hooks();
      g_strata = true;
      g_custom_memory = true;
      g_total_vram = 16ull << 30;
      g_target_bytes = 0;
      g_mtp_bytes = g_dflash_bytes = g_dflash_savings = 0;
      g_free_vram = room + plan::device_reserve(g_total_vram, os::gpu_memory_paged());
      g_seq_per_ctx_bytes = 1ull << 20;
      g_kv_row_bytes = estimate_row;  // the estimate's: its room (2,048 MiB) holds 3,276 positions by default
      g_copy_bytes = 16ull << 10;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = kCtx;
      eo.ctx_given = true;
      eo.drafter = drafter;
      eo.kv_method = method;
      eo.kv_gpu = kv_gpu;
      eo.kv_ram = kv_ram;
      eo.backend_options = backend_opts;
      Loaded r;
      Engine e;
      std::string why;
      r.ok = e.load(model, eo, &why);
      if (!r.ok) {
        check(false, "--kv-method " + method + " loads: " + why);
        return r;
      }
      r.lock = g_lock;
      r.frozen = e.kv_layout().strata_from;
      r.dev = e.kv_layout().device_positions;
      r.note = e.budget().switch_note;
      flyx_seq_size size{};
      flyx_seq_layout l = e.kv_layout();
      r.effective = e.api()->seq_size(e.bmodel(), &l, &size) == 0 ? size.strata_from : -100;
      tokens(e);
      r.short_frozen = e.plan_for_capacity(kCtx / 2).layout.strata_from;
      r.sessions = g_seq_layouts;
      return r;
    };
    // Spilled: 2,560 MiB for the sessions, the open's switch (3,276) past the GPU part (2,048): frozen at the part.
    const uint64_t spill = 2560ull << 20;
    const Loaded none = load(spill);
    bool same_layouts = !none.sessions.empty();
    for (const flyx_seq_layout& l : none.sessions) same_layouts = same_layouts && l.strata_from == none.frozen;
    check(none.ok && none.dev == 2048 && none.frozen == 2048 && none.effective == 2048 && none.lock > none.dev &&
              none.note == "the backend's for this placement" && g_advice_calls >= 2 && same_layouts &&
              none.short_frozen == none.frozen,
          "spilled: the switch frozen at the GPU part " + std::to_string(none.frozen) + " (the open's " +
              std::to_string(none.lock) + "), every session made of it, a short one's layout too");
    for (const char* d : {"mtp", "dflash2", "all"}) {
      const Loaded spec = load(spill, "auto", -1, -1, "", d);
      check(spec.ok && spec.frozen == spec.effective && spec.lock == none.lock,
            std::string("--drafter ") + d + ": the same open's switch, a frozen one its sessions read (" +
                std::to_string(spec.frozen) + ")");
    }
    // The whole context on the GPU, exact (the open's switch past it): no copy, no advice.
    const Loaded whole = load(8ull << 30);
    check(whole.ok && whole.frozen == kCtx && whole.effective == kCtx && whole.dev == INT32_MAX && g_advice_calls == 0,
          "a whole context read exactly: frozen exact, no advice (" + whole.note + ")");
    // The whole context fits with the copy while the open's estimate (1.25 MiB a position: its room, 4,608 MiB, holds
    // 3,686) switches before its end: the open's switch frozen with the session still placed whole (INT32_MAX), as a
    // backend option's switch keeps it.  A device part ending at the context is a layout in tiers to the CUDA backend
    // (v0.2.3's RTX 4090 at --ctx 262144: a session 1 GB smaller, prefill 4-9% slower at the same switch).
    const Loaded resident = load(5ull << 30, "auto", -1, -1, "", "none", 1280ull << 10);
    check(resident.ok && resident.lock > 0 && resident.lock < kCtx && resident.frozen == resident.lock &&
              resident.effective == resident.lock && resident.dev == INT32_MAX,
          "a whole context with the copy: frozen at the open's " + std::to_string(resident.lock) +
              ", the session placed whole (device part " + std::to_string(resident.dev) + ", " + resident.note + ")");
    // The user's.
    const Loaded pinned = load(spill, "auto", -1, -1, "strata_from=1500");
    check(pinned.ok && pinned.frozen == 1500 && pinned.effective == 1500 && pinned.note == "a backend option" &&
              g_advice_calls == 0,
          "--backend-opt strata_from=1500: 1,500, no advice");
    const Loaded capped = load(spill, "auto", 1000);
    check(capped.ok && capped.lock == 1000 && capped.frozen == 1000 && capped.note == "--kv-gpu",
          "--kv-gpu 1000: its own switch");
    const Loaded no_host = load(8ull << 30, "auto", -1, 0);
    check(no_host.ok && no_host.note == "no host memory for K/V" && g_advice_calls == 0, "--kv-ram 0: no advice");
    for (const char* m : {"exact", "strata"}) {
      const Loaded other = load(spill, m);
      check(other.ok && other.frozen == FLYX_STRATA_INHERIT && other.note.empty() && g_advice_calls == 0,
            std::string("--kv-method ") + m + ": no switch frozen");
    }
    // A backend that measures (prepare_strata_advice): asked once, for the placement with the copy, with the rounds the
    // load timed (plain decoding's and the widest drafter chain's), the files' identity and the record directory
    // (FLYX_STRATA_PROFILE_DIR); the switch it then advises frozen.  Without a drafter, plain decoding's round alone
    // (round_ms 0 where nothing was timed: one plan and no lookup rounds).
    {
      const std::string dir = (std::filesystem::temp_directory_path() / "flyx-elastic-strata-profile").string();
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, dir.c_str());
#else
      setenv(env::kStrataProfileDir, dir.c_str(), 1);
#endif
      delegated.prepare_strata_advice = hook_prepare;
      g_measured = 1500;
      const Loaded mtp = load(spill, "auto", -1, -1, "", "mtp");
      check(mtp.ok && mtp.frozen == 1500 && mtp.effective == 1500 && mtp.note == "measured for this placement",
            "a backend that measures: its 1,500 frozen (" + mtp.note + ")");
      check(g_prepare_calls == 1 && g_request.n_widths == 2 && g_request.rows[0] == 1 && g_request.rows[1] >= 2 &&
                g_request.round_ms[0] > 0 && g_request.round_ms[1] > 0 && g_request.round_at > 0 &&
                g_request.plan_id != 0 && g_request_dir == dir,
            "prepared once with plain decoding's and MTP's widest round as timed (" + std::to_string(g_request.rows[1]) +
                " rows), the files' identity and FLYX_STRATA_PROFILE_DIR");
      const Loaded plain_only = load(spill);
      check(plain_only.ok && g_prepare_calls == 1 && g_request.n_widths == 1 && g_request.rows[0] == 1,
            "no drafter: plain decoding's round alone (timed beside the lookup rounds)");
      delegated.prepare_strata_advice = nullptr;
      g_measured = -1;
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, "");
#else
      unsetenv(env::kStrataProfileDir);
#endif
    }
    // The cpu_ref backend refuses a switch ABI 60 does not define.
    reset_hooks();
    EngineOptions plain;
    plain.backend = "test-host-kv";
    plain.max_ctx = 128;
    plain.speculative = false;
    Engine e;
    if (e.load(model, plain, &err)) {
      flyx_seq_layout l = e.kv_layout();
      flyx_seq_size size{};
      l.strata_from = -3;
      const bool refused = g_backend->seq_size(e.bmodel(), &l, &size) != 0;
      l.strata_from = FLYX_STRATA_ADVISE;
      check(refused && g_backend->seq_size(e.bmodel(), &l, &size) == 0 && size.strata_from == l.max_ctx,
            "cpu_ref: strata_from -3 refused; the advice for a backend that reads every position: no switch");
    }
  }

  // 14. A packed file recommending drafters in order (["dflash2", "mtp"], the caller naming none): the first while it
  // gets the context asked; past it each in turn, the drafter of the longest context kept (the earlier of equal ones).
  // 1,280 MiB for sessions of 128 KiB a position: 8,192 positions fit; DFlash2's 512 MiB shorten them.
  {
    const auto assets = std::filesystem::path(model).parent_path();
    const std::string packed = (std::filesystem::temp_directory_path() /
                                ("elastic_load_recommended-" + std::to_string(os::process_id()) + ".flyx"))
                                   .string();
    err.clear();
    ModelFile two;
    check(two.open((assets / "tiny_gguf.gguf").string(), &err) &&
              two.add((assets / "tiny_draft_q8.gguf").string(), &err, {}, ModelFile::CompanionRole::Drafter) &&
              modelfile::write_packed(two, {{"recommended", {{"drafter", {"dflash2", "mtp"}}}}}, packed, &err),
          "a packed file recommending DFlash2, then MTP: " + err);
    struct Loaded {
      std::string drafter;
      int ctx = 0, opens = 0;
      std::vector<LoadAdjustment> adjustments;
      std::vector<int32_t> tokens;
      std::string options;  // the backend options the kept model opened with
    };
    bool tiered = false;  // seq_size places the K/V past the layout's GPU part in host memory (g_strata)
    auto load = [&](uint64_t dflash, uint64_t mtp, const std::string& drafter = "", int64_t kv_ram = 0,
                    const std::string& file = "", int kv_gpu = -1, const std::string& backend_options = "") {
      reset_hooks();
      g_strata = tiered;
      g_custom_memory = true;
      g_target_bytes = 0;
      g_mtp_bytes = g_dflash_bytes = g_dflash_savings = 0;
      g_total_vram = 4ull << 30;
      g_mem_weights = 2ull << 30;
      g_free_vram = 1536ull << 20;
      g_reserve_floor = 256ull << 20;
      g_seq_per_ctx_bytes = 128ull << 10;
      g_mem_dflash = dflash;
      g_mem_mtp = mtp;
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 8192;
      eo.drafter = drafter;
      eo.kv_ram = kv_ram;
      eo.kv_gpu = kv_gpu;
      eo.vram_reserve = 0;
      eo.backend_options = backend_options;
      eo.ctx_given = eo.ctx_max = tiered;  // --ctx max: the longest the two memories hold
      Loaded r;
      Engine e;
      std::string why;
      if (!e.load(file.empty() ? packed : file, eo, &why)) {
        check(false, "the recommending file loads: " + why);
        return r;
      }
      r = {e.drafter(), e.options().max_ctx, g_open_calls, e.load_adjustments(), {}, g_opaque_options};
      r.tokens = tokens(e);
      return r;
    };
    const Loaded plain = load(0, 0, "none");
    const Loaded roomy = load(0, 0);
    check(roomy.drafter == "dflash2" && roomy.ctx == 8192 && roomy.opens == 1 && roomy.adjustments.empty(),
          "the first recommended drafter when it gets the context asked: one load, no adjustment");
    const Loaded tight = load(512ull << 20, 0);
    const bool switched = !tight.adjustments.empty() && tight.adjustments.back().kind == "drafter" &&
                          tight.adjustments.back().to == "mtp" &&
                          tight.adjustments.back().detail.find("longest context") != std::string::npos &&
                          tight.adjustments.back().detail.find("skipped due to tight VRAM") == std::string::npos;
    check(tight.drafter == "mtp" && tight.ctx == 8192 && tight.opens == 2 && switched,
          "DFlash2 shortening the context: MTP, which gets it all, reported as an adjustment (" + tight.drafter + ", " +
              std::to_string(tight.ctx) + ")");
    check(!plain.tokens.empty() && tight.tokens == plain.tokens && roomy.tokens == plain.tokens,
          "either recommended drafter decodes plain decoding's tokens");
    const Loaded shorter = load(512ull << 20, 768ull << 20);
    check(shorter.drafter == "dflash2" && shorter.ctx < 8192 && shorter.opens == 3,
          "MTP getting less than DFlash2: back to DFlash2, the longest (" + shorter.drafter + ", " +
              std::to_string(shorter.ctx) + ", " + std::to_string(shorter.opens) + " opens)");
    const Loaded equal = load(512ull << 20, 512ull << 20);
    check(equal.drafter == "dflash2" && equal.ctx < 8192 && equal.opens == 3,
          "equal contexts: the first of the list (" + equal.drafter + ")");
    reset_hooks();
    g_oom_any_dflash = true;
    {
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 128;
      Engine e;
      std::string why;
      check(e.load(packed, eo, &why) && std::string(e.drafter()) == "mtp" && !e.load_adjustments().empty() &&
                e.load_adjustments().back().detail.find("dflash2 does not load") != std::string::npos,
            "DFlash2 not loading: MTP, the next recommended: " + why);
    }
    const Loaded named = load(512ull << 20, 0, "dflash2");
    check(named.drafter == "dflash2" && named.ctx < 8192 && named.opens == 1,
          "a drafter named: no other is tried, its context shorter");
    // --kv-gpu given, but the K/V past it placed on the GPU too (the test backend keeps it there): the GPU is what
    // cut the context, so the next drafter is tried as without --kv-gpu.
    const Loaded capped = load(512ull << 20, 0, "", 1ll << 30, "", 1024);
    check(capped.drafter == "mtp" && capped.ctx == 8192 && capped.opens == 2,
          "--kv-gpu with all the K/V on the GPU: the next drafter, the longest context (" + capped.drafter + ", " +
              std::to_string(capped.ctx) + ", " + std::to_string(capped.opens) + " opens)");
    // --ctx max (the model's 4,096) with --kv-ram alone (128 MiB: 1,024 positions in host memory): host memory cuts
    // DFlash2's context (1 GiB of the GPU, 1,024 positions left there), but MTP, leaving the GPU all of its 1,280 MiB,
    // holds the context there: tried, the longest kept.  With --kv-gpu 1024 too, the K/V's two parts are the caller's:
    // host memory cuts any drafter's alike (2,048), and the first is kept.
    tiered = true;
    const Loaded host_cut = load(1024ull << 20, 0, "", 128ll << 20);
    check(host_cut.drafter == "mtp" && host_cut.ctx == 4096 && host_cut.opens == 2,
          "--kv-ram alone cutting DFlash2's context: the next drafter, the longest context (" + host_cut.drafter +
              ", " + std::to_string(host_cut.ctx) + ", " + std::to_string(host_cut.opens) + " opens)");
    const Loaded both_parts = load(512ull << 20, 0, "", 128ll << 20, "", 1024);
    const Loaded mtp_parts = load(512ull << 20, 0, "mtp", 128ll << 20, "", 1024);
    tiered = false;
    check(both_parts.drafter == "dflash2" && both_parts.ctx == 2048 && both_parts.opens == 1 && mtp_parts.ctx == 2048,
          "--kv-gpu and --kv-ram cutting the context: the first, no other tried (" + both_parts.drafter + ", " +
              std::to_string(both_parts.ctx) + ", " + std::to_string(both_parts.opens) + " opens; MTP named " +
              std::to_string(mtp_parts.ctx) + ")");
    // The cost switch (the target alone loaded first: plain decoding's switch, pinned for the drafter's load): the
    // drafter kept opens with that switch too, as reported, not with the one AUTO would take for it.
    const Loaded pinned = load(512ull << 20, 0, "", 1ll << 30, "", 1024, "cost_fit=on,cost_switch=on");
    std::string pinned_switch = "none";
    for (const LoadAdjustment& a : pinned.adjustments)
      if (a.kind == "strata_from") pinned_switch = a.to;
    check(pinned.drafter == "mtp" && pinned.ctx == 8192 &&
              pinned.options.find("strata_from=" + pinned_switch) != std::string::npos,
          "the cost switch beside the next drafter: plain decoding's switch " + pinned_switch +
              " pinned on the drafter kept (" + pinned.drafter + ", options \"" + pinned.options + "\")");
    reset_hooks();
    g_oom_any_drafter = true;
    {
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 128;
      Engine e;
      std::string why;
      const bool ok = e.load(packed, eo, &why);
      check(ok && std::string(e.drafter()) == "none" && !e.load_adjustments().empty() &&
                e.load_adjustments().back().kind == "drafter" && e.load_adjustments().back().to == "none",
            "no recommended drafter loading: none drafts, reported as an adjustment: " + why);
    }
    // ... and plain decoding then needing shorter prefill passes: the load shortens them, as for a file recommending
    // none (none is the load's choice, not the caller's).
    reset_hooks();
    g_oom_any_drafter = true;
    g_total_vram = 24ull << 30;
    g_free_vram = 20ull << 30;
    g_refusal = Refusal::size;
    g_size_max_rows = kElasticMinPrefill;
    {
      EngineOptions eo;
      eo.backend = "test-host-kv";
      Engine e;
      std::string why;
      const bool ok = e.load(packed, eo, &why);
      check(ok && std::string(e.drafter()) == "none" && e.prefill_chunk() == kElasticMinPrefill,
            "no recommended drafter loading, plain decoding's prefill passes shortened (" +
                std::to_string(ok ? e.prefill_chunk() : 0) + " rows): " + why);
    }
    // A file packed elsewhere whose first recommended drafter it has not: passed over for the next.
    const std::string unopened = packed + ".eagle4.flyx";
    check(modelfile::write_packed(two, {{"recommended", {{"drafter", {"eagle4", "mtp"}}}}}, unopened, &err),
          "a packed file recommending EAGLE-4 it has not, then MTP: " + err);
    const Loaded passed = load(0, 0, "", 0, unopened);
    check(passed.drafter == "mtp" && passed.ctx == 8192,
          "a recommended drafter the file does not open with: the next (" + passed.drafter + ")");
    std::filesystem::remove(unopened);
    // Both getting the context asked (--ctx max, the K/V on the GPU), MTP, the first, only by streaming target layers
    // from RAM (8 layers of 8 MiB): DFlash2, which keeps more of them on the GPU, though later in the list.
    const std::string mtp_first = packed + ".mtp.flyx";
    check(modelfile::write_packed(two, {{"recommended", {{"drafter", {"mtp", "dflash2"}}}}}, mtp_first, &err),
          "a packed file recommending MTP, then DFlash2: " + err);
    // `more`: hooks set past the room's (a drafter's bytes, a refusal); `refusal`, where given: the load is to fail,
    // and this is what the check says.
    const auto streamed = [&](uint64_t room, const std::string& file, const std::function<void()>& more = nullptr,
                              const std::string& refusal = "") {
      reset_hooks();
      g_layer_caps = g_est_runtime = g_gpu_only_kv = true;
      g_target_bytes = 192ull << 20;
      g_expert_bytes = 8ull << 20;
      g_mtp_bytes = 48ull << 20;
      g_dflash_bytes = g_dflash_savings = 0;
      g_seq_fixed_bytes = 4ull << 20;
      g_seq_per_ctx_bytes = 32ull << 10;  // 4096 positions: 128 MiB
      g_total_vram = 16ull << 30;
      g_free_vram = room + plan::device_reserve(g_total_vram, os::gpu_memory_paged());
      // Model realistic fast drafters while streaming layers so tiny CPU-ref drafter overhead does not trigger the
      // offload-slow drafter pruning policy during GPU-layer tie-break tests.
      g_round_delay_us_fn = [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 20000 : 200; };
      if (more) more();
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 4096;
      eo.ctx_given = eo.ctx_max = true;
      eo.kv_ram = int64_t(1ull << 30);
      Loaded r;
      Engine e;
      std::string why;
      const bool loaded = e.load(file, eo, &why);
      if (!refusal.empty()) {
        check(!loaded, refusal + ": " + why);
        return r;
      }
      if (!loaded) {
        check(false, "the recommending file loads with layers streamed: " + why);
        return r;
      }
      r = {e.drafter(), e.options().max_ctx, g_open_calls, e.load_adjustments(), {}, g_opaque_options};
      return r;
    };
    const auto adjusted = [](const Loaded& l, const std::string& kind) {
      std::string all;
      for (const LoadAdjustment& a : l.adjustments)
        if (a.kind == kind) all += a.to + ": " + a.detail + "; ";
      return all;
    };
    const auto on_gpu = [](const Loaded& l) {  // the target layers on the GPU (8: all of them)
      for (const LoadAdjustment& a : l.adjustments)
        if (a.kind == "gpu_layers") return std::atoi(a.to.c_str());
      return 8;
    };
    for (const auto& [room, dflash_layers] : {std::pair{420ull << 20, 8}, std::pair{380ull << 20, 7}}) {
      const Loaded l = streamed(room, mtp_first);
      const std::string why = adjusted(l, "drafter");
      const std::string mtp_layers =
          room == 420ull << 20 ? "mtp 4096 (6 layers on the GPU)" : "mtp 4096 (1 layer on the GPU)";
      const std::string own = dflash_layers == 8 ? "(4096 tokens; " : "(4096 tokens (7 layers on the GPU); ";
      check(l.drafter == "dflash2" && l.ctx == 4096 && l.opens == 2 && on_gpu(l) == dflash_layers &&
                why.find("with the most target layers on the GPU " + own + mtp_layers + ")") != std::string::npos,
            "MTP streaming layers for the context, DFlash2 " + std::to_string(dflash_layers) +
                " of 8 on the GPU: DFlash2, reported (" + l.drafter + ", " + std::to_string(l.ctx) + ", " +
                std::to_string(l.opens) + " opens, " + std::to_string(on_gpu(l)) + " layers): " + why);
    }
    // Past DFlash2, still streaming one layer, a drafter of the list the file does not open: not a load to set DFlash2
    // aside for (two opens, not a third to load DFlash2 again).
    const std::string tail = packed + ".tail.flyx";
    check(modelfile::write_packed(two, {{"recommended", {{"drafter", {"mtp", "dflash2", "eagle4"}}}}}, tail, &err),
          "a packed file recommending MTP, DFlash2, then EAGLE-4 it has not: " + err);
    const Loaded kept = streamed(380ull << 20, tail);
    check(kept.drafter == "dflash2" && kept.ctx == 4096 && kept.opens == 2 && on_gpu(kept) == 7,
          "a drafter after the best that the file does not open: the best kept as loaded (" + kept.drafter + ", " +
              std::to_string(kept.opens) + " opens)");
    std::filesystem::remove(tail);
    // MTP streaming layers, DFlash2 then refused by the backend (not for memory: a drafter it does not run, with the
    // options MTP loaded with): passed over, MTP loaded again, its layers as before.  The first refused so, before any
    // loaded, is the load's error, as for a file of one drafter: the options may be what the backend refuses.
    const Loaded refused = streamed(420ull << 20, mtp_first, [] { g_refuse_dflash = true; });
    check(refused.drafter == "mtp" && refused.ctx == 4096 && refused.opens == 3 && on_gpu(refused) == 6,
          "the next drafter refused by the backend: passed over, the one before loaded again (" + refused.drafter +
              ", " + std::to_string(refused.opens) + " opens, " + std::to_string(on_gpu(refused)) + " layers)");
    streamed(420ull << 20, packed, [] { g_refuse_dflash = true; },
             "the first drafter refused by the backend, none loaded before: the load's error");
    // MTP the best (DFlash2 48 MiB, MTP none), loaded again after DFlash2, with 16 MiB of the GPU gone meanwhile (at
    // DFlash2's close): reported as it loaded again, two layers fewer.  First in the list a drafter the file has not,
    // so that MTP's is a drafter the load chose (the adjustment).
    const std::string later = packed + ".later.flyx";
    check(modelfile::write_packed(two, {{"recommended", {{"drafter", {"eagle4", "mtp", "dflash2"}}}}}, later, &err),
          "a packed file recommending EAGLE-4 it has not, MTP, then DFlash2: " + err);
    const auto mtp_best = [] {
      g_mtp_bytes = 0;
      g_dflash_bytes = 48ull << 20;
    };
    const Loaded moved = streamed(380ull << 20, later, [&] {
      mtp_best();
      g_shrink_at_close = 2;
      g_shrink_bytes = 16ull << 20;
    });
    const std::string moved_why = adjusted(moved, "drafter");
    check(moved.drafter == "mtp" && moved.ctx == 4096 && moved.opens == 3 && on_gpu(moved) == 5 &&
              moved_why.find("(4096 tokens (5 layers on the GPU); dflash2 4096 (1 layer on the GPU))") !=
                  std::string::npos,
          "the best loaded again with less of the GPU: reported as loaded (" + moved.drafter + ", " +
              std::to_string(moved.opens) + " opens, " + std::to_string(on_gpu(moved)) + " layers): " + moved_why);
    // Combined #148 + #128 state machine: equal-context GPU-layer tie-break restores candidate-specific lookup state
    // (MTP keeps 7 GPU layers and caps lookup to max 3; DFlash2 keeps 1 GPU layer and disables lookup -> restoring MTP
    // keeps 7 GPU layers, restores max 3 lookup, and reports by_layers).
    {
      reset_hooks();
      g_layer_caps = g_est_runtime = g_gpu_only_kv = true;
      g_target_bytes = 192ull << 20;
      g_expert_bytes = 8ull << 20;
      mtp_best();
      g_seq_fixed_bytes = 4ull << 20;
      g_seq_per_ctx_bytes = 32ull << 10;
      g_total_vram = 16ull << 30;
      g_free_vram = (380ull << 20) + plan::device_reserve(g_total_vram, os::gpu_memory_paged());
      int df_lk_timed = 0;
      g_round_delay_us_fn = [&](int dk, int w, bool) {
        if (dk == 0 && w == 0) return 20000;
        if (dk == 0) {
          if (g_opened_mtp) return w <= 3 ? 200 : 50000;  // caps lookup to {3} on MTP
          if (g_opened_dflash) {
            ++df_lk_timed;
            return 50000;  // disables lookup on DFlash2
          }
        }
        return 200;
      };
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 4096;
      eo.ctx_given = eo.ctx_max = true;
      eo.kv_ram = int64_t(1ull << 30);
      eo.lookup = true;
      eo.lookup_given = false;
      Engine e;
      std::string why;
      const bool loaded = e.load(later, eo, &why);
      const Loaded lr = loaded ? Loaded{e.drafter(), e.options().max_ctx, g_open_calls, e.load_adjustments(), {}, {}}
                               : Loaded{};
      const std::string dwhy = adjusted(lr, "drafter");
      const std::string lwhy = adjusted(lr, "lookup");
      const std::vector<int> expect_w = {3};
      check(loaded && df_lk_timed > 0 && lr.drafter == "mtp" && lr.ctx == 4096 && on_gpu(lr) == 7 &&
                e.lookup_widths() == expect_w && lwhy.find("max 3") != std::string::npos &&
                dwhy.find("with the most target layers on the GPU") != std::string::npos,
            "combined equal-context GPU-layer tie-break restores MTP layers and lookup max 3 (drafter=" + lr.drafter +
                ", layers=" + std::to_string(on_gpu(lr)) + ", n_lw=" + std::to_string(e.lookup_widths().size()) +
                ", dwhy=" + dwhy + ", lwhy=" + lwhy + "): " + why);
    }
    // Combined #148 + #128: MTP slow while offloading (skipped into offload_slow_drafters), next drafter DFlash2
    // refused by backend -> falls back cleanly to plain decoding ("none") rather than failing with DFlash2's error.
    {
      const Loaded slow_refused = streamed(420ull << 20, mtp_first, [] {
        g_refuse_dflash = true;
        g_round_delay_us_fn = [](int dk, int w, bool) {
          if (dk == 0 && w == 0) return 200;
          return 50000;  // MTP slower than plain while streaming layers
        };
      });
      check(slow_refused.drafter == "none" && slow_refused.ctx == 4096,
            "offload-slow first drafter followed by backend-refused second falls back to none (" +
                slow_refused.drafter + ", ctx=" + std::to_string(slow_refused.ctx) + ")");
    }
    std::filesystem::remove(later);
    // ... and MTP then refused for memory: back to the next best, DFlash2, not the load's error.
    const Loaded fallen = streamed(380ull << 20, mtp_first, [&] {
      mtp_best();
      g_oom_mtp_past = 2;
    });
    const std::string fallen_why = adjusted(fallen, "drafter");
    check(fallen.drafter == "dflash2" && fallen.ctx == 4096 && on_gpu(fallen) == 1 &&
              fallen_why.find("mtp 4096 (7 layers on the GPU), not loading again") != std::string::npos,
          "the best not loading again: the next best (" + fallen.drafter + ", " + std::to_string(on_gpu(fallen)) +
              " layers): " + fallen_why);
    // DFlash2 taking the mapped path for its cold experts (auto's CPU path would keep plain decoding's split, which
    // does not fit beside it) and still not loading; MTP, small enough for that split beside it: auto's path again,
    // not DFlash2's, and reported so.  plan_apply reports the mocked open's arithmetic (hook_plan_apply), not the
    // delegate backend's view of the tiny model.
    {
      const auto plan_apply_before = delegated.plan_apply;
      delegated.plan_apply = hook_plan_apply;
      reset_hooks();
      g_expert_caps = g_auto_cpu_path = true;
      g_oom_any_dflash = true;
      g_total_vram = 12ull << 30;
      g_dflash_savings = 0;
      g_dflash_bytes = 300ull << 20;
      g_mtp_bytes = 0;
      g_free_vram = g_target_bytes + (512ull << 20) + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) +
                    8 * (64ull << 20);
      EngineOptions eo;
      eo.prefill_chunk = 128;
      eo.backend = "test-host-kv";
      eo.max_ctx = 128;
      Engine e;
      std::string why;
      const bool loaded = e.load(packed, eo, &why);
      std::string path = "auto";
      for (const LoadAdjustment& a : e.load_adjustments())
        if (a.kind == "expert_path") path = a.to;
      check(loaded && std::string(e.drafter()) == "mtp" && g_exact_path_opens > 0 && path == "auto" &&
                g_opaque_options.find("expert_path") == std::string::npos,
            "the next drafter after one on the mapped path: its own path (" + path + ", options \"" +
                g_opaque_options + "\", " + std::to_string(g_exact_path_opens) + " opens on the mapped path, " +
                std::string(loaded ? e.drafter() : "-") + "): " + why);
      delegated.plan_apply = plan_apply_before;
    }
    std::filesystem::remove(mtp_first);
    std::filesystem::remove(packed);
  }

  // A device that cannot run the load's own prompt (a fault in the prefill's kernels): the load fails saying so, once,
  // instead of reporting a model whose every request would then fail.  Before: loaded, every request "unknown error".
  for (const bool drafted : {false, true}) {
    reset_hooks();
    g_prefill_rc = -1;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 256;
    eo.speculative = drafted;
    eo.drafter = drafted ? "mtp" : "none";
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    check(!loaded && g_open_calls == 1 && err.find("plain decoding's round at load") != std::string::npos &&
              err.find("unknown error") != std::string::npos,
          std::string("a load whose prompt fails on the device fails (") + (drafted ? "mtp" : "plain") + "): " + err);
  }

  // A device whose context fails in a round of the load's calibration, with no status the calibration stops on (a
  // round whose failure keeps its stand-in; the longer context's timings, which keep no status): the load fails with
  // the backend's message once its rounds are timed, in both of the calibration's branches (the rounds timed, and
  // plain decoding's alone warmed).  Before: the load went on, every later call on the device failing.
  for (const bool drafted : {false, true}) {
    reset_hooks();
    g_lose_context_at_launch = 1;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 256;
    eo.speculative = drafted;
    eo.drafter = drafted ? "mtp" : "none";
    Engine e;
    err.clear();
    const bool loaded = e.load(model, eo, &err);
    check(!loaded && g_context_lost && g_open_calls == 1 &&
              err.rfind("timing the rounds at load: the GPU's CUDA context failed (cudaErrorIllegalAddress", 0) == 0,
          std::string("a load whose device's context fails in its calibration fails (") + (drafted ? "mtp" : "plain") +
              ", " + std::to_string(g_open_calls) + " opens): " + err);
  }

  // The retry ladder on a device as memory (g_ws_per_row): 4 GiB of weights besides mapped experts of 256 MiB a
  // layer, a prefill pass's buffers growing with its rows, sessions beside them; no K/V in host memory, so a session's
  // shortfall is its bytes.
  {
    const auto device = [](uint64_t per_row, uint64_t session, uint64_t over) {
      reset_hooks();
      g_expert_caps = g_mapped_experts = true;
      g_target_bytes = 4ull << 30;
      g_expert_bytes = 256ull << 20;
      g_ws_per_row = per_row;
      g_session_bytes = session;
      g_total_vram = 16ull << 30;
      g_free_vram = g_target_bytes + 8 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) +
                    over;
    };
    const auto options = [] {
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.max_ctx = 4096;
      eo.ctx_given = true;
      eo.kv_ram = 0;
      eo.speculative = false;
      eo.drafter = "none";
      return eo;
    };
    // The load's calibration, run before its memory plan, on a device its weights and 1,024-row passes leave 768 MiB
    // short of the reserve beside the scratch sequence (512 MiB): the scratch refused as out of memory before a kernel
    // runs, the passes halved, the load at 512 rows (one reopen).  Before: the sequence made, the prefill's kernels
    // faulting with the reserve gone ("unknown error"), the load failing, and before 357c840c "loaded" with every
    // request failing (NVFP4 on an empty 16 GB GPU at --ctx 4096, 105 experts a layer).
    {
      device(1ull << 20, 512ull << 20, 1280ull << 20);
      g_scratch_bytes = 512ull << 20;
      g_fault_under_reserve = true;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, options(), &err);
      check(loaded && !g_faulted && g_open_calls == 2 && e.prefill_chunk() == 512 && g_used_experts == 0,
            "a scratch sequence under the reserve: out of memory, the passes halved, no fault (opens " +
                std::to_string(g_open_calls) + ", " + std::to_string(e.prefill_chunk()) + " rows, every expert " +
                std::to_string(int(g_used_experts == 0)) + ", faulted " + std::to_string(int(g_faulted)) + "): " + err);
    }
    // The engine's reserve not met even at the least prefill passes (the backend's allocator, keeping only its own
    // floor, takes them; 16 experts of 256 MiB, 3 MiB of buffers a row): the deficit at the least passes measured on the
    // first open (1,024-row passes; the reserve and the least a session keeps on the GPU), so the passes go to 256 rows
    // and the split down by it in one reload: 13 experts, two opens.  Before: the passes halved to 512 and 256 rows
    // first, one reload each (four opens); before that the fitter's backoff too (five).
    {
      device(3ull << 20, 128ull << 20, 0);
      g_model_experts = 16;
      g_free_vram = g_target_bytes + 16 * g_expert_bytes + (700ull << 20);
      Engine e;
      err.clear();
      const bool loaded = e.load(model, options(), &err);
      check(loaded && g_open_calls == 2 && e.prefill_chunk() == kElasticMinPrefill && int(g_used_experts) - 1 == 13,
            "the reserve not met at the least passes: measured at the first open, the passes and the split down at "
            "once (opens " +
                std::to_string(g_open_calls) + ", " + std::to_string(e.prefill_chunk()) + " rows, " +
                std::to_string(int(g_used_experts) - 1) + " experts): " + err);
    }
    // The same device with the estimate sizing the session and the passes' buffers: the split priced at the least
    // passes before the first open, which lands at 13 experts and 256-row passes.  Before: the first open at every
    // expert and 1,024 rows, priced by min_runtime_bytes, then the reload above (two opens).
    {
      device(3ull << 20, 128ull << 20, 0);
      g_model_experts = 16;
      g_free_vram = g_target_bytes + 16 * g_expert_bytes + (700ull << 20);
      g_est_runtime = true;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, options(), &err);
      const auto& adj = e.load_adjustments();
      const bool cut = std::any_of(adj.begin(), adj.end(), [](const auto& a) { return a.kind == "prefill_chunk"; });
      check(loaded && g_open_calls == 1 && e.prefill_chunk() == kElasticMinPrefill && int(g_used_experts) - 1 == 13 &&
                cut,
            "the estimate's session and pass buffers: the split priced at the least passes, one open (opens " +
                std::to_string(g_open_calls) + ", " + std::to_string(e.prefill_chunk()) + " rows, " +
                std::to_string(int(g_used_experts) - 1) + " experts, the passes' cut reported " +
                std::to_string(int(cut)) + "): " + err);
    }
    // --ctx max: the sessions are placed at the model's own context (plan_memory), the open sized at the default one;
    // the fit's estimates size the session at the model's, as it is placed.  Before: at the default context
    // (Inkling-2-Mini NVFP4: 8,192 tokens, its 1M then cut to 13,312 and an expert traded for it in a reload).
    {
      device(3ull << 20, 128ull << 20, 0);
      g_model_experts = 16;
      g_free_vram = g_target_bytes + 16 * g_expert_bytes + (700ull << 20);
      g_est_runtime = true;
      EngineOptions eo = options();
      eo.ctx_given = false;
      eo.ctx_max = true;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      const int placed = loaded ? e.options().max_ctx : -1;
      check(loaded && !g_est_ctx.empty() && std::all_of(g_est_ctx.begin(), g_est_ctx.end(), [&](int c) {
              return c == placed;
            }),
            "--ctx max: the fit's estimates at the context the sessions are placed at (" + std::to_string(placed) +
                " tokens; asked at " + (g_est_ctx.empty() ? std::string("none") : std::to_string(g_est_ctx.front())) +
                "): " + err);
    }
    // Beside a named drafter (MTP, 300 MiB: its passes kept at 1,024 rows), the calibration's scratch sequence of 1,200
    // MiB (and a session as large) refused at the estimate's 13 experts and again at the least passes: what it lacks
    // (its bytes and the reserve past the free memory) takes the split down at once, to 11, the most where it leaves
    // the reserve: two opens.  Before: the fitter's backoff, 12 (short of the reserve by 202 MiB) and then 10, an
    // expert below the most that fit (three opens; Inkling-2-Mini NVFP4 beside DSpark at --ctx 32768: 101, 100, 98,
    // 94, then 86 where 92 fit).
    {
      device(16ull << 10, 1200ull << 20, 0);
      g_model_experts = 16;
      g_free_vram = g_target_bytes + g_mtp_bytes + 13 * g_expert_bytes + 1024 * g_ws_per_row + (1152ull << 20);
      g_scratch_bytes = 1200ull << 20;
      g_scratch_refuse = true;
      EngineOptions eo = options();
      eo.speculative = true;
      eo.drafter = "mtp";
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      check(loaded && g_open_calls == 2 && int(g_used_experts) - 1 == 11 && std::string(e.drafter()) == "mtp",
            "a refused scratch sequence beside a named drafter: the split down by what it lacks, at once (opens " +
                std::to_string(g_open_calls) + ", " + std::to_string(int(g_used_experts) - 1) + " experts, drafter " +
                e.drafter() + "): " + err);
    }
    // Streamed dense layers (eight of 512 MiB, a session of 768 MiB): the ladder halves the passes to 256 rows, the
    // session still short, then streams one layer more; the room that frees widens the passes back toward their
    // automatic 1,024 rows, a whole 256-row pass at a time: 512.  Before: 256, as the mapped path's widening never ran
    // past a shortened pass and the dense path had none.
    {
      device(1ull << 20, 768ull << 20, 400ull << 20);
      g_expert_caps = g_mapped_experts = false;
      g_layer_caps = true;
      g_expert_bytes = 512ull << 20;
      g_free_vram = g_target_bytes + 8 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) +
                    (400ull << 20);
      Engine e;
      err.clear();
      const bool loaded = e.load(model, options(), &err);
      check(loaded && int(g_used_layers) - 1 == 6 && e.prefill_chunk() == 512,
            "passes the ladder shortened widen back after the split went down (" + std::to_string(e.prefill_chunk()) +
                " rows, " + std::to_string(int(g_used_layers) - 1) + " layers, opens " + std::to_string(g_open_calls) +
                "): " + err);
    }
    // Streamed dense layers (eight of 512 MiB), the estimate's session 64 MiB short of the device's 768 MiB (the round
    // graphs' room) and 32 MiB to spare by it at 6 layers: the first load opens at 6, finds no room for the session,
    // measures the 64 MiB and loads at 5 (two opens), keeping it in the strata profile cache's directory; the next load
    // of the configuration takes it from there and opens once at 5.  A record that does not read, or a value too small,
    // falls back to the measurement: two opens, 5 layers, never a failure.
    {
      const std::string dir = (std::filesystem::temp_directory_path() / "flyx-elastic-session-room").string();
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, dir.c_str());
#else
      setenv(env::kStrataProfileDir, dir.c_str(), 1);
#endif
      const auto dense = [&] {
        device(1ull << 20, 768ull << 20, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_free_vram = g_target_bytes + 8 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) -
                      (32ull << 20);
        g_est_runtime = true;
        g_est_session_less = 64ull << 20;
        Engine e;
        err.clear();
        const bool loaded = e.load(model, options(), &err);
        return std::tuple{loaded, int(g_used_layers) - 1, g_open_calls, err};
      };
      const auto said = [](const char* what, const std::tuple<bool, int, int, std::string>& r) {
        return std::string(what) + " (" + std::to_string(std::get<1>(r)) + " layers, opens " +
               std::to_string(std::get<2>(r)) + "): " + std::get<3>(r);
      };
      const auto first = dense();
      check(std::get<0>(first) && std::get<1>(first) == 5 && std::get<2>(first) == 2,
            said("the session's room measured on the first open: 5 layers, two opens", first));
      const auto again = dense();
      check(std::get<0>(again) && std::get<1>(again) == 5 && std::get<2>(again) == 1,
            said("the next load takes it from the cache: 5 layers, one open", again));
      for (const auto& f : std::filesystem::directory_iterator(dir, ec)) std::ofstream(f.path()) << "not a record";
      const auto broken = dense();
      check(std::get<0>(broken) && std::get<1>(broken) == 5 && std::get<2>(broken) == 2,
            said("a record that does not read: measured again, 5 layers, two opens", broken));
      // The record the reload wrote, its value replaced by one too small: measured again once.  (Written as the
      // engine writes it, in binary: a text stream's line ends on Windows make a key that is not the record's.)
      for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
        std::ifstream in(f.path());
        std::string key;
        std::getline(in, key);
        in.close();
        std::ofstream(f.path(), std::ios::binary) << key << "\n" << (16ull << 20) << "\n";
      }
      const auto small = dense();
      check(std::get<0>(small) && std::get<1>(small) == 5 && std::get<2>(small) == 2,
            said("a cached value too small: measured again once, 5 layers, two opens", small));
      // A cached value too large (1 GiB, as another driver or build might leave): the load fits 4 layers on it in one
      // open, and its open measures 64 MiB, which the record takes; the next load opens once at the fit's 5 layers.
      // Before: 4 layers on every load (no refit runs where the load succeeds, and nothing rewrote the record).
      for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
        std::ifstream in(f.path());
        std::string key;
        std::getline(in, key);
        in.close();
        std::ofstream(f.path(), std::ios::binary) << key << "\n" << (1ull << 30) << "\n";
      }
      const auto large = dense();
      check(std::get<0>(large) && std::get<1>(large) == 4 && std::get<2>(large) == 1,
            said("a cached value too large: the split it gives, one open, the record rewritten as measured", large));
      const auto corrected = dense();
      check(std::get<0>(corrected) && std::get<1>(corrected) == 5 && std::get<2>(corrected) == 1,
            said("the next load: the fit's 5 layers, one open", corrected));
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, "");
#else
      unsetenv(env::kStrataProfileDir);
#endif
      std::filesystem::remove_all(dir, ec);
    }
    // A context the GPU cut short (the default 8,192 tokens, not given): a session with positions in host memory keeps
    // 256 MiB of stagings on the GPU besides its 64 MiB of fixed state, and the estimate's 64 MiB short of it (the
    // round graphs' room); wholly on the GPU it takes 32 KiB a position.  At 6 of 8 streamed layers it lacks 32 MiB, so
    // the plan holds 7,168 tokens wholly on the GPU, and the load trades a layer for the whole context (two opens, 5
    // layers).  The session's room past the estimate
    // measured on that open goes to the cache, and the next load of the configuration opens once at 5 layers.  Before:
    // two opens every time (the synthetic Qwen4 27B Q4_K at the default context: 47 layers, 7,168 tokens, then 46).
    {
      const std::string dir = (std::filesystem::temp_directory_path() / "flyx-elastic-context-room").string();
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, dir.c_str());
#else
      setenv(env::kStrataProfileDir, dir.c_str(), 1);
#endif
      const auto traded = [&] {
        device(256ull << 10, 0, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_seq_per_ctx_bytes = g_kv_row_bytes = 32ull << 10;
        g_seq_fixed_bytes = 64ull << 20;
        g_host_staging_bytes = 256ull << 20;
        g_est_runtime = true;
        g_est_session = g_seq_fixed_bytes + g_host_staging_bytes - (64ull << 20);
        g_free_vram = g_target_bytes + 6 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) +
                      256 * g_ws_per_row + g_est_session + (32ull << 20);
        EngineOptions eo = options();
        eo.max_ctx = 8192;
        eo.ctx_given = false;
        eo.kv_ram = int64_t(4ull << 30);
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        return std::tuple{loaded, int(g_used_layers) - 1, g_open_calls, loaded ? e.options().max_ctx : 0, err};
      };
      const auto said = [](const char* what, const std::tuple<bool, int, int, int, std::string>& r) {
        return std::string(what) + " (" + std::to_string(std::get<1>(r)) + " layers, opens " +
               std::to_string(std::get<2>(r)) + ", " + std::to_string(std::get<3>(r)) + " tokens): " + std::get<4>(r);
      };
      const auto first = traded();
      check(std::get<0>(first) && std::get<1>(first) == 5 && std::get<2>(first) == 2 && std::get<3>(first) == 8192,
            said("the default context traded for a layer: 5 layers, two opens, the whole context", first));
      const auto again = traded();
      check(std::get<0>(again) && std::get<1>(again) == 5 && std::get<2>(again) == 1 && std::get<3>(again) == 8192,
            said("the next load takes the session's room from the cache: 5 layers, one open, the whole context", again));
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, "");
#else
      unsetenv(env::kStrataProfileDir);
#endif
      std::filesystem::remove_all(dir, ec);
    }
    // Optional head speed copies (mi.speed > 0, excluded from estimate_load::weights_bytes) left untrimmed on an open
    // that succeeds must be credited back in measure_extra so they do not inflate or ratchet the session-room cache:
    //   1) refit from 6 to 5 layers where mi.speed fits untrimmed at 5 layers keeps 64 MiB (not 64 + speed);
    //   2) a stale 1 GiB record landing on 4 layers with 768 MiB untrimmed mi.speed heals to 64 MiB (not 832 MiB,
    //      which would pin the next load at 4 layers);
    //   3) a context trade where speed_in_the_way() is false leaves mi.speed untrimmed and keeps 64 MiB;
    //   4) a context-trade attempt where fit_weights cannot drop another layer (0 resident layers) writes no record.
    {
      const std::string dir = (std::filesystem::temp_directory_path() / "flyx-elastic-speed-room").string();
      std::error_code ec;
      auto clear_dir = [&] { std::filesystem::remove_all(dir, ec); };
      auto read_cached = [&]() -> std::optional<uint64_t> {
        if (!std::filesystem::exists(dir, ec)) return std::nullopt;
        for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
          std::ifstream in(f.path(), std::ios::binary);
          std::string key;
          uint64_t bytes = 0;
          if (std::getline(in, key) && (in >> bytes)) return bytes;
        }
        return std::nullopt;
      };
      auto set_cached = [&](uint64_t bytes) {
        for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
          std::ifstream in(f.path(), std::ios::binary);
          std::string key;
          std::getline(in, key);
          in.close();
          std::ofstream(f.path(), std::ios::binary | std::ios::trunc) << key << "\n" << bytes << "\n";
        }
      };
      clear_dir();
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, dir.c_str());
#else
      setenv(env::kStrataProfileDir, dir.c_str(), 1);
#endif
      const auto dense_speed = [&](uint64_t speed) {
        device(1ull << 20, 768ull << 20, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_free_vram = g_target_bytes + 8 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) -
                      (32ull << 20);
        g_est_runtime = true;
        g_est_session_less = 64ull << 20;
        g_speed_bytes = speed;
        Engine e;
        err.clear();
        const bool loaded = e.load(model, options(), &err);
        return std::tuple{loaded, int(g_used_layers) - 1, g_open_calls, g_open_speed, err};
      };
      // 1) Refit 6 -> 5 layers with 384 MiB untrimmed mi.speed on the 5-layer open: cache keeps 64 MiB, not 448 MiB.
      const auto r1 = dense_speed(384ull << 20);
      const auto c1 = read_cached();
      check(std::get<0>(r1) && std::get<1>(r1) == 5 && std::get<2>(r1) == 2 && std::get<3>(r1) == (384ull << 20) &&
                c1 && *c1 == (64ull << 20),
            "refit with untrimmed mi.speed keeps 64 MiB in cache (" + std::to_string(std::get<1>(r1)) + " layers, " +
                std::to_string(std::get<2>(r1)) + " opens, speed " + std::to_string(std::get<3>(r1) >> 20) +
                " MiB, cached " + (c1 ? std::to_string(*c1 >> 20) : "none") + " MiB): " + std::get<4>(r1));
      const auto r2 = dense_speed(384ull << 20);
      const auto c2 = read_cached();
      check(std::get<0>(r2) && std::get<1>(r2) == 5 && std::get<2>(r2) == 1 && c2 && *c2 == (64ull << 20),
            "next load with untrimmed mi.speed opens once at 5 layers without ratcheting (cached " +
                (c2 ? std::to_string(*c2 >> 20) : "none") + " MiB): " + std::get<4>(r2));
      // 2) Stale 1 GiB record with 768 MiB untrimmed mi.speed on the 4-layer open heals to 64 MiB (not 832 MiB),
      // so the following load recovers 5 layers in one open.
      set_cached(1ull << 30);
      const auto stale = dense_speed(768ull << 20);
      const auto c_healed = read_cached();
      check(std::get<0>(stale) && std::get<1>(stale) == 4 && std::get<2>(stale) == 1 &&
                std::get<3>(stale) == (768ull << 20) && c_healed && *c_healed == (64ull << 20),
            "stale 1 GiB record heals to 64 MiB despite 768 MiB untrimmed mi.speed (" +
                std::to_string(std::get<1>(stale)) + " layers, cached " +
                (c_healed ? std::to_string(*c_healed >> 20) : "none") + " MiB): " + std::get<4>(stale));
      const auto recovered = dense_speed(384ull << 20);
      check(std::get<0>(recovered) && std::get<1>(recovered) == 5 && std::get<2>(recovered) == 1,
            "load after stale-record heal recovers 5 layers in one open (" + std::to_string(std::get<1>(recovered)) +
                " layers, opens " + std::to_string(std::get<2>(recovered)) + "): " + std::get<4>(recovered));
      // 3) Context trade with 128 MiB untrimmed mi.speed (speed_in_the_way() is false: whole_bytes - sessions_room
      // = 160 MiB > 128 MiB): cache keeps 64 MiB, not 192 MiB.
      clear_dir();
      const auto trade_speed = [&] {
        device(256ull << 10, 0, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_seq_per_ctx_bytes = g_kv_row_bytes = 32ull << 10;
        g_seq_fixed_bytes = 64ull << 20;
        g_host_staging_bytes = 256ull << 20;
        g_est_runtime = true;
        g_est_session = g_seq_fixed_bytes + g_host_staging_bytes - (64ull << 20);
        g_free_vram = g_target_bytes + 6 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) +
                      256 * g_ws_per_row + g_est_session + (32ull << 20);
        g_speed_bytes = 128ull << 20;
        EngineOptions eo = options();
        eo.max_ctx = 8192;
        eo.ctx_given = false;
        eo.kv_ram = int64_t(4ull << 30);
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        return std::tuple{loaded, int(g_used_layers) - 1, g_open_calls, loaded ? e.options().max_ctx : 0, err};
      };
      const auto t1 = trade_speed();
      const auto ct = read_cached();
      check(std::get<0>(t1) && std::get<1>(t1) == 5 && std::get<2>(t1) == 2 && std::get<3>(t1) == 8192 && ct &&
                *ct == (64ull << 20),
            "context trade with untrimmed mi.speed keeps 64 MiB in cache (cached " +
                (ct ? std::to_string(*ct >> 20) : "none") + " MiB): " + std::get<4>(t1));
      const auto t2 = trade_speed();
      check(std::get<0>(t2) && std::get<1>(t2) == 5 && std::get<2>(t2) == 1 && std::get<3>(t2) == 8192,
            "next load after context trade with mi.speed opens once at 5 layers: " + std::get<4>(t2));
      // 4) Failed context trade (0 resident layers: fit_weights cannot trade further) does not write room_kept.
      clear_dir();
      {
        device(256ull << 10, 0, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_seq_per_ctx_bytes = g_kv_row_bytes = 32ull << 10;
        g_seq_fixed_bytes = 64ull << 20;
        g_host_staging_bytes = 256ull << 20;
        g_est_runtime = true;
        g_est_session = g_seq_fixed_bytes + g_host_staging_bytes - (64ull << 20);
        g_free_vram = g_target_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) +
                      256 * g_ws_per_row + g_est_session + (32ull << 20);
        EngineOptions eo = options();
        eo.max_ctx = 8192;
        eo.ctx_given = false;
        eo.kv_ram = int64_t(4ull << 30);
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        const auto c_none = read_cached();
        check(loaded && int(g_used_layers) - 1 == 0 && g_open_calls == 1 && !c_none.has_value(),
              "failed context trade at 0 resident layers writes no session-room record (cached " +
                  (c_none ? std::to_string(*c_none >> 20) : "none") + " MiB): " + err);
      }
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, "");
#else
      unsetenv(env::kStrataProfileDir);
#endif
      clear_dir();
    }
    // Concurrent writes to the same session-room record from two processes must never corrupt the published file,
    // leave temp files behind, or collide on a fixed ".part" name (a pre-existing read-only ".part" file beside the
    // record must be left untouched while the record still updates).
    {
      const std::string dir = (std::filesystem::temp_directory_path() / "flyx-elastic-concurrent-room").string();
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
      const std::string exe = argv0;
      // Seed one record so the target path is known before both child processes hammer it concurrently.
      check(run_process(exe, {"--room-writer", model, dir, "1", "64", probe_eo.backend}) == 0,
            "concurrent room cache: seed writer succeeds");
      std::filesystem::path record_path;
      for (const auto& f : std::filesystem::directory_iterator(dir, ec))
        if (f.is_regular_file()) record_path = f.path();
      check(!record_path.empty(), "concurrent room cache: seed created a session-room record");
      std::atomic<bool> done{false};
      int corrupt_reads = 0;
      std::string bad_sample;
      std::atomic<int> rc1{-1}, rc2{-1};
      std::thread t1([&] { rc1.store(run_process(exe, {"--room-writer", model, dir, "25", "64", probe_eo.backend})); });
      std::thread t2([&] { rc2.store(run_process(exe, {"--room-writer", model, dir, "25", "640", probe_eo.backend})); });
      while (!done.load()) {
        std::ifstream in(record_path, std::ios::binary);
        if (in) {
          std::string key, val_line;
          if (!std::getline(in, key) || !std::getline(in, val_line) || key.empty()) {
            ++corrupt_reads;
            if (bad_sample.empty()) bad_sample = "truncated(key='" + key + "', val='" + val_line + "')";
          } else {
            uint64_t bytes = 0;
            std::istringstream iss(val_line);
            if (!(iss >> bytes) || !iss.eof() || (bytes != (64ull << 20) && bytes != (640ull << 20))) {
              ++corrupt_reads;
              if (bad_sample.empty()) bad_sample = "unexpected_val('" + val_line + "')";
            }
          }
        }
        if (rc1.load() != -1 && rc2.load() != -1) done.store(true);
      }
      t1.join();
      t2.join();
      int file_count = 0;
      for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
        (void)f;
        ++file_count;
      }
      check(rc1.load() == 0 && rc2.load() == 0,
            "concurrent room cache: both writer processes exit 0 (rc1=" + std::to_string(rc1.load()) +
                ", rc2=" + std::to_string(rc2.load()) + ")");
      check(corrupt_reads == 0, "concurrent room cache: no truncated or corrupt reads (" +
                                    std::to_string(corrupt_reads) + " bad: " + bad_sample + ")");
      check(file_count == 1, "concurrent room cache: no leftover temp files after writers exit (" +
                                 std::to_string(file_count) + " files in dir)");
      // A pre-existing read-only "<record>.part" file must neither block updates nor be truncated/removed.
      const std::filesystem::path fixed_part = record_path.string() + ".part";
      {
        std::ofstream pf(fixed_part, std::ios::binary | std::ios::trunc);
        pf << "sentinel";
      }
      std::filesystem::permissions(fixed_part, std::filesystem::perms::owner_read | std::filesystem::perms::group_read |
                                                   std::filesystem::perms::others_read,
                                   std::filesystem::perm_options::replace, ec);
      // Force an update from 64 MiB -> 640 MiB (or 640 -> 64) and verify the record changed while ".part" stayed intact.
      uint64_t before_val = 0;
      {
        std::ifstream in(record_path, std::ios::binary);
        std::string key;
        if (std::getline(in, key)) in >> before_val;
      }
      const uint64_t want_mib = before_val == (640ull << 20) ? 64 : 640;
      check(run_process(exe, {"--room-writer", model, dir, "1", std::to_string(want_mib), probe_eo.backend}) == 0,
            "concurrent room cache: writer with pre-existing read-only .part succeeds");
      uint64_t after_val = 0;
      {
        std::ifstream in(record_path, std::ios::binary);
        std::string key;
        if (std::getline(in, key)) in >> after_val;
      }
      std::string part_text;
      {
        std::ifstream pf(fixed_part, std::ios::binary);
        std::getline(pf, part_text);
      }
      check(after_val == (want_mib << 20), "concurrent room cache: record updated despite read-only .part (got " +
                                               std::to_string(after_val >> 20) + " MiB, want " +
                                               std::to_string(want_mib) + " MiB)");
      check(part_text == "sentinel",
            "concurrent room cache: pre-existing .part file left untouched (got '" + part_text + "')");
      std::filesystem::permissions(fixed_part, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace,
                                   ec);
      std::filesystem::remove_all(dir, ec);
    }
    // Session-room cache stability, trimmable draft heads, external-VRAM immunity, and drafter key isolation:
    //  1) Small split jitter (64 MiB at 6L, 52 MiB at 5L -> 12 MiB <= 2 * 8 MiB granularity deadband) does not
    //     oscillate across loads, while a sub-layer stale record (200 MiB vs 52 MiB, 148 MiB < 512 MiB layer) heals
    //     immediately, and changing mi.granularity (2 MiB -> 4 MiB deadband) proves the deadband is backend-driven.
    //  2) room_final is measured BEFORE widen_prefill so non-linear widened workspace never inflates the cached record.
    //  3) External VRAM allocated (+200 MiB) or freed (+1 GiB) during open never inflates or lowers the cached record.
    //  3b) Untrimmed draft-head copies (mi.trimmable steps 3-4: 715 MiB, mi.speed == 0) never inflate the cache and are
    //      never trimmed by speed_in_the_way().
    //  4) Drafter changes mid-load (step_down and recommended-list advance) rebuild room_key at canonical caller caps
    //     after restart_fit resets resident_layers, isolating per-drafter cache state.
    {
      const std::string dir = (std::filesystem::temp_directory_path() / "flyx-elastic-room-stability").string();
      const auto clear_dir = [&] {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
      };
      const auto read_all_cached = [&]() -> std::vector<std::pair<std::string, uint64_t>> {
        std::vector<std::pair<std::string, uint64_t>> out;
        std::error_code ec;
        for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
          if (!f.is_regular_file()) continue;
          std::ifstream in(f.path(), std::ios::binary);
          std::string key;
          uint64_t v = 0;
          if (std::getline(in, key) && (in >> v)) out.emplace_back(key, v);
        }
        return out;
      };
      const auto read_cached = [&]() -> std::optional<uint64_t> {
        const auto all = read_all_cached();
        return all.size() == 1 ? std::optional<uint64_t>(all[0].second) : std::nullopt;
      };
      const auto set_cached = [&](uint64_t bytes) {
        std::error_code ec;
        for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
          if (!f.is_regular_file()) continue;
          std::string key;
          {
            std::ifstream in(f.path(), std::ios::binary);
            std::getline(in, key);
          }
          std::ofstream out(f.path(), std::ios::binary | std::ios::trunc);
          out << key << "\n" << bytes << "\n";
        }
      };
      clear_dir();
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, dir.c_str());
#else
      setenv(env::kStrataProfileDir, dir.c_str(), 1);
#endif
      // 1) Granularity deadband (2 * mi.granularity): 12 MiB jitter (64 -> 52 MiB) stays stable at 8 MiB granularity
      //    (16 MiB deadband); stale 200 MiB (< 512 MiB layer) heals to 52 MiB; 2 MiB granularity (4 MiB deadband)
      //    lowers 64 -> 52 MiB.
      const auto run_split_dep = [&](uint64_t gran) {
        device(256ull << 10, 640ull << 20, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_est_runtime = true;
        g_est_session_less = 64ull << 20;
        g_granularity = gran;
        g_extra_fn = [](int kept, bool, bool) -> uint64_t { return kept >= 6 ? (64ull << 20) : (52ull << 20); };
        g_free_vram = g_target_bytes + 6 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) +
                      256 * g_ws_per_row + (g_session_bytes - g_est_session_less) + (40ull << 20);
        EngineOptions eo = options();
        eo.ram_reserve = 0;
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        return std::tuple{loaded, int(g_used_layers) - 1, g_open_calls, err};
      };
      const auto s1 = run_split_dep(8ull << 20);
      const auto sc1 = read_cached();
      check(std::get<0>(s1) && std::get<1>(s1) == 5 && std::get<2>(s1) == 2 && sc1 && *sc1 == (64ull << 20),
            "granularity deadband load 1 refits 6->5L and caches 64 MiB (layers " + std::to_string(std::get<1>(s1)) +
                ", opens " + std::to_string(std::get<2>(s1)) + ", cached " +
                (sc1 ? std::to_string(*sc1 >> 20) : "none") + " MiB): " + std::get<3>(s1));
      for (int load_n : {2, 3, 4}) {
        const auto sn = run_split_dep(8ull << 20);
        const auto scn = read_cached();
        check(std::get<0>(sn) && std::get<1>(sn) == 5 && std::get<2>(sn) == 1 && scn && *scn == (64ull << 20),
              "granularity deadband load " + std::to_string(load_n) +
                  " absorbs 12 MiB jitter (<= 16 MiB deadband) in 1 open (layers " +
                  std::to_string(std::get<1>(sn)) + ", opens " + std::to_string(std::get<2>(sn)) + ", cached " +
                  (scn ? std::to_string(*scn >> 20) : "none") + " MiB): " + std::get<3>(sn));
      }
      // Sub-layer stale value (200 MiB vs 52 MiB: 148 MiB < 512 MiB layer, > 16 MiB deadband) must heal immediately.
      set_cached(200ull << 20);
      const auto s_sub = run_split_dep(8ull << 20);
      const auto sc_sub = read_cached();
      check(std::get<0>(s_sub) && std::get<1>(s_sub) == 5 && std::get<2>(s_sub) == 1 && sc_sub &&
                *sc_sub == (52ull << 20),
            "sub-layer stale 200 MiB record heals to 52 MiB (drop 148 MiB < 512 MiB layer, > 16 MiB deadband; cached " +
                (sc_sub ? std::to_string(*sc_sub >> 20) : "none") + " MiB): " + std::get<3>(s_sub));
      // Backend-reported granularity (2 MiB -> 4 MiB deadband) lowers a 12 MiB drop (64 -> 52 MiB) that 8 MiB kept.
      set_cached(64ull << 20);
      const auto s_small_g = run_split_dep(2ull << 20);
      const auto sc_small_g = read_cached();
      check(std::get<0>(s_small_g) && std::get<1>(s_small_g) == 5 && std::get<2>(s_small_g) == 1 && sc_small_g &&
                *sc_small_g == (52ull << 20),
            "deadband scales with backend mi.granularity (2 MiB -> 4 MiB deadband lowers 64->52 MiB; cached " +
                (sc_small_g ? std::to_string(*sc_small_g >> 20) : "none") + " MiB): " + std::get<3>(s_small_g));

      // 2) Pre-widen_prefill measurement: widening past 256 rows adds 200 MiB non-linear workspace, must not inflate cache.
      clear_dir();
      const auto run_widen = [&] {
        device(256ull << 10, 640ull << 20, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_est_runtime = true;
        g_est_session_less = 64ull << 20;
        g_widen_extra_ws = 200ull << 20;
        g_free_vram = g_target_bytes + 6 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) +
                      256 * g_ws_per_row + (g_session_bytes - g_est_session_less) + (32ull << 20);
        EngineOptions eo = options();
        eo.ram_reserve = 0;
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        return std::tuple{loaded, int(g_used_layers) - 1, g_open_calls, loaded ? e.prefill_chunk() : 0, err};
      };
      const auto w1 = run_widen();
      const auto wc1 = read_cached();
      check(std::get<0>(w1) && std::get<1>(w1) == 5 && std::get<2>(w1) == 2 && std::get<3>(w1) > 256 && wc1 &&
                *wc1 == (64ull << 20),
            "pre-widen room_final load 1 widens (" + std::to_string(std::get<3>(w1)) +
                " rows) yet caches pre-widen 64 MiB (cached " + (wc1 ? std::to_string(*wc1 >> 20) : "none") +
                " MiB): " + std::get<4>(w1));
      const auto w2 = run_widen();
      const auto wc2 = read_cached();
      check(std::get<0>(w2) && std::get<1>(w2) == 5 && std::get<2>(w2) == 1 && std::get<3>(w2) > 256 && wc2 &&
                *wc2 == (64ull << 20),
            "pre-widen room_final load 2 widens (" + std::to_string(std::get<3>(w2)) +
                " rows) in 1 open and keeps 64 MiB (cached " + (wc2 ? std::to_string(*wc2 >> 20) : "none") +
                " MiB): " + std::get<4>(w2));

      // 3) External VRAM allocated (+200 MiB) or freed (+1 GiB) during open must neither inflate nor lower the cache.
      const auto run_ext_vram = [&](uint64_t ext_alloc, uint64_t ext_free, uint64_t unest_fixed) {
        device(256ull << 10, 640ull << 20, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_est_runtime = true;
        g_est_session_less = 64ull << 20;
        g_unestimated_fixed_bytes = unest_fixed;
        g_external_alloc_on_open = ext_alloc;
        g_external_free_on_open = ext_free;
        g_free_vram = g_target_bytes + 6 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) +
                      256 * g_ws_per_row + (g_session_bytes - g_est_session_less) + (32ull << 20);
        EngineOptions eo = options();
        eo.ram_reserve = 0;
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        return std::tuple{loaded, g_open_calls, err};
      };
      // Warm cache is 64 MiB from run_widen; external +200 MiB allocation during open must NOT raise cache to 264 MiB.
      const auto ea = run_ext_vram(200ull << 20, 0, 0);
      const auto eac = read_cached();
      check(std::get<0>(ea) && std::get<1>(ea) == 1 && eac && *eac == (64ull << 20),
            "external 200 MiB VRAM alloc during open does not inflate cached 64 MiB record (cached " +
                (eac ? std::to_string(*eac >> 20) : "none") + " MiB): " + std::get<2>(ea));
      // True extra is 64 MiB session + 100 MiB unestimated fixed weights = 164 MiB; external 1 GiB free must NOT lower it.
      set_cached(164ull << 20);
      const auto ef1 = run_ext_vram(0, 1ull << 30, 100ull << 20);
      const auto efc1 = read_cached();
      check(std::get<0>(ef1) && std::get<1>(ef1) == 1 && efc1 && *efc1 == (164ull << 20),
            "external 1 GiB VRAM free during open does not lower genuine 164 MiB record (cached " +
                (efc1 ? std::to_string(*efc1 >> 20) : "none") + " MiB): " + std::get<2>(ef1));
      // Genuine stale 640 MiB record with 64 MiB true extra lowers to 64 MiB regardless of external free.
      set_cached(640ull << 20);
      const auto ef2 = run_ext_vram(0, 0, 0);
      const auto efc2 = read_cached();
      check(std::get<0>(ef2) && std::get<1>(ef2) == 1 && efc2 && *efc2 == (64ull << 20),
            "genuine 640 MiB stale record lowers to 64 MiB (cached " +
                (efc2 ? std::to_string(*efc2 >> 20) : "none") + " MiB): " + std::get<2>(ef2));

      // 3b) Drafted dense model with untrimmed draft-head copies (mi.trimmable steps 3-4: 715 MiB h.draft, mi.speed == 0):
      //     cache must NOT ratchet by 715 MiB, speed_in_the_way() must NOT trim the draft head, and stale records heal.
      clear_dir();
      const auto run_draft_head = [&](uint64_t draft_head_bytes) {
        device(256ull << 10, 640ull << 20, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_est_runtime = true;
        g_est_session_less = 64ull << 20;
        g_speed_bytes = 0;
        g_draft_speed_bytes = draft_head_bytes;
        g_free_vram = g_target_bytes + 6 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) +
                      256 * g_ws_per_row + (g_session_bytes - g_est_session_less) + (32ull << 20);
        EngineOptions eo = options();
        eo.ram_reserve = 0;
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        return std::tuple{loaded, int(g_used_layers) - 1, g_open_calls, g_open_draft_speed, err};
      };
      // Use 384 MiB draft head that fits beside 5L (and leave enough room on 5L so it stays untrimmed), plus verify
      // 715 MiB untrimmed draft head on a roomier 4L stale-heal open.
      const auto dh1 = run_draft_head(384ull << 20);
      const auto dhc1 = read_cached();
      check(std::get<0>(dh1) && std::get<1>(dh1) == 5 && std::get<2>(dh1) == 2 &&
                std::get<3>(dh1) == (384ull << 20) && dhc1 && *dhc1 == (64ull << 20),
            "draft-head copy load 1 keeps untrimmed 384 MiB draft head and caches 64 MiB (layers " +
                std::to_string(std::get<1>(dh1)) + ", opens " + std::to_string(std::get<2>(dh1)) + ", draft_head " +
                std::to_string(std::get<3>(dh1) >> 20) + " MiB, cached " +
                (dhc1 ? std::to_string(*dhc1 >> 20) : "none") + " MiB): " + std::get<4>(dh1));
      for (int load_n : {2, 3}) {
        const auto dhn = run_draft_head(384ull << 20);
        const auto dhcn = read_cached();
        check(std::get<0>(dhn) && std::get<1>(dhn) == 5 && std::get<2>(dhn) == 1 &&
                  std::get<3>(dhn) == (384ull << 20) && dhcn && *dhcn == (64ull << 20),
              "draft-head copy load " + std::to_string(load_n) +
                  " opens once without ratcheting cache or trimming draft head (opens " +
                  std::to_string(std::get<2>(dhn)) + ", draft_head " + std::to_string(std::get<3>(dhn) >> 20) +
                  " MiB, cached " + (dhcn ? std::to_string(*dhcn >> 20) : "none") + " MiB): " + std::get<4>(dhn));
      }
      set_cached(768ull << 20);
      const auto dh_stale = run_draft_head(715ull << 20);
      const auto dhc_healed = read_cached();
      check(std::get<0>(dh_stale) && std::get<1>(dh_stale) == 4 && std::get<2>(dh_stale) == 1 &&
                std::get<3>(dh_stale) == (715ull << 20) && dhc_healed && *dhc_healed == (64ull << 20),
            "stale 768 MiB record heals to 64 MiB despite untrimmed 715 MiB draft head (draft_head " +
                std::to_string(std::get<3>(dh_stale) >> 20) + " MiB, cached " +
                (dhc_healed ? std::to_string(*dhc_healed >> 20) : "none") + " MiB): " + std::get<4>(dh_stale));

      // 4a) Drafter step_down (auto mtp+dflash2 -> mtp): rebuilds room_key so mtp's 20 MiB never overwrites auto's
      // 600 MiB record.
      clear_dir();
      const auto run_step_down_drafter = [&] {
        device(256ull << 10, 640ull << 20, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_dflash_bytes = 256ull << 20;
        g_dflash_savings = 0;
        g_mtp_bytes = 128ull << 20;
        g_est_runtime = true;
        g_est_session_less = 64ull << 20;
        g_extra_fn = [](int, bool has_df, bool has_mtp) -> uint64_t {
          return (has_df && has_mtp) ? (600ull << 20) : (20ull << 20);
        };
        g_free_vram = g_target_bytes + 8 * g_expert_bytes + g_dflash_bytes + g_mtp_bytes +
                      plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + 256 * g_ws_per_row +
                      (g_session_bytes - g_est_session_less) + (40ull << 20);
        EngineOptions eo = options();
        eo.speculative = true;
        eo.drafter = "all";
        eo.ram_reserve = 0;
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        return std::tuple{loaded, loaded ? std::string(e.drafter()) : std::string(), g_open_calls, err};
      };
      const auto sd1 = run_step_down_drafter();
      const auto sdc1 = read_all_cached();
      check(std::get<0>(sd1) && std::get<1>(sd1) == "mtp" && std::get<2>(sd1) == 2 && sdc1.size() == 1 &&
                sdc1[0].second == (600ull << 20),
            "step_down load 1 refits all->mtp and saves all's 600 MiB record (drafter=" + std::get<1>(sd1) +
                ", opens=" + std::to_string(std::get<2>(sd1)) + ", files=" + std::to_string(sdc1.size()) +
                (sdc1.empty() ? "" : ", val=" + std::to_string(sdc1[0].second >> 20) + " MiB") + "): " +
                std::get<3>(sd1));
      for (int load_n : {2, 3}) {
        const auto sdn = run_step_down_drafter();
        const auto sdcn = read_all_cached();
        check(std::get<0>(sdn) && std::get<1>(sdn) == "mtp" && std::get<2>(sdn) == 1 && sdcn.size() == 1 &&
                  sdcn[0].second == (600ull << 20),
              "step_down load " + std::to_string(load_n) +
                  " steps down pre-open in 1 open without overwriting all's 600 MiB record (drafter=" +
                  std::get<1>(sdn) + ", opens=" + std::to_string(std::get<2>(sdn)) +
                  (sdcn.empty() ? "" : ", val=" + std::to_string(sdcn[0].second >> 20) + " MiB") + "): " +
                  std::get<3>(sdn));
      }

      // 4b) Recommended-list advance (["dflash2", "mtp"]): dflash2's 600 MiB extra neither leaks into mtp's fit (which
      // would cost mtp a layer: 7L instead of 8L) nor gets overwritten by mtp's 20 MiB on load 2; furthermore
      // advance() resets resident_layers = caps_layers BEFORE calling init_room_cache() so mtp's cache key matches a
      // canonical caps_layers query even when estimate_load varies session_bytes with gpu_layers.
      clear_dir();
      const std::string packed_adv =
          (std::filesystem::temp_directory_path() /
           ("elastic_load_room_adv-" + std::to_string(os::process_id()) + ".flyx"))
              .string();
      {
        const auto assets = std::filesystem::path(model).parent_path();
        ModelFile two;
        std::string werr;
        check(two.open((assets / "tiny_gguf.gguf").string(), &werr) &&
                  two.add((assets / "tiny_draft_q8.gguf").string(), &werr, {}, ModelFile::CompanionRole::Drafter) &&
                  modelfile::write_packed(two, {{"recommended", {{"drafter", {"dflash2", "mtp"}}}}}, packed_adv,
                                          &werr),
              "write packed model for advance room-key test: " + werr);
      }
      const auto run_advance_drafter = [&](const std::string& force_drafter, uint64_t mtp_extra,
                                           uint64_t capped_delta, uint64_t est_session = 64ull << 20) {
        device(256ull << 10, 0, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_dflash_bytes = 4200ull << 20;
        g_dflash_savings = 0;
        g_mtp_bytes = 128ull << 20;
        g_seq_per_ctx_bytes = g_kv_row_bytes = 64ull << 10;
        g_seq_fixed_bytes = 64ull << 20;
        g_est_runtime = true;
        g_est_session = est_session;
        g_est_session_capped_delta = capped_delta;
        g_extra_fn = [mtp_extra](int, bool has_df, bool) -> uint64_t {
          return has_df ? (600ull << 20) : mtp_extra;
        };
        g_free_vram = g_target_bytes + 8 * g_expert_bytes + g_mtp_bytes +
                      plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + 256 * g_ws_per_row +
                      (64ull << 20) + (512ull << 20) + (80ull << 20);
        EngineOptions eo = options();
        eo.speculative = true;
        eo.drafter = force_drafter;
        eo.prefill_chunk = 256;
        eo.max_ctx = 8192;
        eo.ctx_given = true;
        eo.kv_ram = 0;
        eo.ram_reserve = 0;
        Engine e;
        err.clear();
        const bool loaded = e.load(packed_adv, eo, &err);
        const int layers = g_used_layers ? int(g_used_layers) - 1 : 8;
        return std::tuple{loaded, loaded ? std::string(e.drafter()) : std::string(), layers,
                          loaded ? e.options().max_ctx : 0, g_open_calls, err};
      };
      const auto adv1 = run_advance_drafter("", 20ull << 20, 0);
      const auto advc1 = read_all_cached();
      check(std::get<0>(adv1) && std::get<1>(adv1) == "mtp" && std::get<2>(adv1) == 8 && std::get<3>(adv1) == 8192 &&
                std::get<4>(adv1) == 3 && advc1.size() == 1 && advc1[0].second == (600ull << 20),
            "advance load 1 isolates dflash2's 600 MiB extra from mtp (drafter=" + std::get<1>(adv1) + ", layers=" +
                std::to_string(std::get<2>(adv1)) + ", ctx=" + std::to_string(std::get<3>(adv1)) + ", opens=" +
                std::to_string(std::get<4>(adv1)) + ", files=" + std::to_string(advc1.size()) +
                (advc1.empty() ? "" : ", val=" + std::to_string(advc1[0].second >> 20) + " MiB") + "): " +
                std::get<5>(adv1));
      for (int load_n : {2, 3}) {
        const auto advn = run_advance_drafter("", 20ull << 20, 0);
        const auto advcn = read_all_cached();
        check(std::get<0>(advn) && std::get<1>(advn) == "mtp" && std::get<2>(advn) == 8 && std::get<3>(advn) == 8192 &&
                  std::get<4>(advn) == 2 && advcn.size() == 1 && advcn[0].second == (600ull << 20),
              "advance load " + std::to_string(load_n) +
                  " skips dflash2 refit (2 opens) and preserves dflash2's 600 MiB record (drafter=" +
                  std::get<1>(advn) + ", layers=" + std::to_string(std::get<2>(advn)) + ", ctx=" +
                  std::to_string(std::get<3>(advn)) + ", opens=" + std::to_string(std::get<4>(advn)) +
                  (advcn.empty() ? "" : ", val=" + std::to_string(advcn[0].second >> 20) + " MiB") + "): " +
                  std::get<5>(advn));
      }
      // 4c) Canonical caps key after restart_fit in advance(): dflash2 lowers resident_layers to 0 before failing open
      //     and advancing to mtp, and mtp refits 8->7L for 128 MiB extra. With capped_delta = 16 MiB, mtp's saved key
      //     must match a fresh canonical mtp load (gpu_layers_plus_one == 0), so a direct --drafter mtp load hits
      //     mtp's cache and drops to 7L pre-open in 1 open.
      clear_dir();
      const auto run_advance_canonical = [&](const std::string& force_drafter) {
        ScopedFakeClock fake_clock;
        device(256ull << 10, 640ull << 20, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_dflash_bytes = 3584ull << 20;
        g_dflash_savings = 0;
        g_oom_any_dflash = true;
        g_mtp_bytes = 128ull << 20;
        g_est_runtime = true;
        g_est_session = 512ull << 20;
        g_est_session_capped_delta = 16ull << 20;
        g_extra_fn = [](int, bool, bool) -> uint64_t { return 128ull << 20; };
        // Keep recommended mtp faster than plain decoding while offloaded at 7L so offload calibration does not
        // auto-disable mtp and reclaim layer 8 before the canonical cache-key check.
        g_round_delay_us_fn = [](int dk, int w, bool) { return (dk == 0 && w == 0) ? 20000 : 100; };
        g_free_vram = g_target_bytes + 8 * g_expert_bytes + g_mtp_bytes +
                      plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + 256 * g_ws_per_row +
                      g_est_session + (80ull << 20);
        EngineOptions eo = options();
        eo.speculative = true;
        eo.drafter = force_drafter;
        eo.prefill_chunk = 256;
        eo.ram_reserve = 0;
        Engine e;
        err.clear();
        const bool loaded = e.load(packed_adv, eo, &err);
        const int layers = g_used_layers ? int(g_used_layers) - 1 : 8;
        return std::tuple{loaded, loaded ? std::string(e.drafter()) : std::string(), layers, g_open_calls, err};
      };
      const auto adv_cap = run_advance_canonical("");
      const auto adv_cap_files = read_all_cached();
      check(std::get<0>(adv_cap) && std::get<1>(adv_cap) == "mtp" && std::get<2>(adv_cap) == 7 &&
                adv_cap_files.size() == 1,
            "advance() after dflash2 OOM at 0L saves canonical mtp record (drafter=" + std::get<1>(adv_cap) +
                ", layers=" + std::to_string(std::get<2>(adv_cap)) + ", files=" +
                std::to_string(adv_cap_files.size()) + "): " + std::get<4>(adv_cap));
      const auto direct_mtp = run_advance_canonical("mtp");
      check(std::get<0>(direct_mtp) && std::get<1>(direct_mtp) == "mtp" && std::get<2>(direct_mtp) == 7 &&
                std::get<3>(direct_mtp) == 1,
            "direct mtp load hits cache record written after advance() restart_fit in 1 open (layers=" +
                std::to_string(std::get<2>(direct_mtp)) + ", opens=" + std::to_string(std::get<3>(direct_mtp)) +
                "): " + std::get<4>(direct_mtp));
      {
        std::error_code ec;
        std::filesystem::remove(packed_adv, ec);
      }

      // 5) strata_profile=off and strata_profile=nocache disable both session-room reads and writes; last-wins
      // strata_profile=off,strata_profile=auto re-enables them.
      clear_dir();
      const auto run_room_mode = [&](const std::string& bopt) {
        device(256ull << 10, 640ull << 20, 0);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_est_runtime = true;
        g_est_session_less = 64ull << 20;
        g_free_vram = g_target_bytes + 6 * g_expert_bytes + plan::device_reserve(g_total_vram, os::gpu_memory_paged()) +
                      256 * g_ws_per_row + (g_session_bytes - g_est_session_less) + (32ull << 20);
        EngineOptions eo = options();
        eo.ram_reserve = 0;
        eo.backend_options = bopt;
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        return std::tuple{loaded, int(g_used_layers) - 1, g_open_calls, err};
      };
      for (const std::string mode : {"strata_profile=off", "strata_profile=nocache"}) {
        const auto m1 = run_room_mode(mode);
        const auto mc1 = read_all_cached();
        check(std::get<0>(m1) && std::get<1>(m1) == 5 && std::get<2>(m1) == 2 && mc1.empty(),
              "session-room " + mode + " (empty dir): refits in 2 opens without writing disk (files=" +
                  std::to_string(mc1.size()) + "): " + std::get<3>(m1));
      }
      // Seed the cache with auto (writes 64 MiB), then verify off/nocache neither read nor alter it, while
      // strata_profile=off,strata_profile=auto reads it in 1 open.
      {
        const auto seed = run_room_mode("strata_profile=auto");
        const auto sc = read_cached();
        check(std::get<0>(seed) && std::get<1>(seed) == 5 && std::get<2>(seed) == 2 && sc && *sc == (64ull << 20),
              "session-room strata_profile=auto seeds 64 MiB record: " + std::get<3>(seed));
      }
      for (const std::string mode : {"strata_profile=off", "strata_profile=nocache"}) {
        const auto m2 = run_room_mode(mode);
        const auto mc2 = read_cached();
        check(std::get<0>(m2) && std::get<1>(m2) == 5 && std::get<2>(m2) == 2 && mc2 && *mc2 == (64ull << 20),
              "session-room " + mode + " (warm dir): ignores cached 64 MiB (2 opens) and leaves file untouched: " +
                  std::get<3>(m2));
      }
      clear_dir();
      {
        const auto lw1 = run_room_mode("strata_profile=off,strata_profile=auto");
        const auto lwc = read_cached();
        check(std::get<0>(lw1) && std::get<1>(lw1) == 5 && std::get<2>(lw1) == 2 && lwc && *lwc == (64ull << 20),
              "session-room strata_profile=off,strata_profile=auto load 1: last-wins enables cache write: " +
                  std::get<3>(lw1));
        const auto lw2 = run_room_mode("strata_profile=off,strata_profile=auto");
        check(std::get<0>(lw2) && std::get<1>(lw2) == 5 && std::get<2>(lw2) == 1,
              "session-room strata_profile=off,strata_profile=auto load 2: last-wins hits cached 64 MiB in 1 open: " +
                  std::get<3>(lw2));
      }
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, "");
#else
      unsetenv(env::kStrataProfileDir);
#endif
      clear_dir();
    }
    // The same streamed layers beside a session the placer gives the room the split freed: 640 MiB of fixed state (a
    // gated delta net's) and 128 MiB a 1,024 positions of K/V on the GPU, the rest in host memory; 512 KiB of pass
    // buffers a row.  The passes halve to 256 rows, the session's fixed state still short, a layer more streams, and
    // the session then takes 2,048 positions on the GPU, leaving no spare room (Qwen3.8-27B Q4_K_M at --ctx 4096, 58
    // layers: 256-row passes beside 2,048 positions, where --gpu-layers 58 loads 1,024-row passes).  With the switch at
    // 1,024 the positions past it cost a round nothing (it reads the copy there): the passes take that room back,
    // 512 rows beside 1,024 positions, a request filling the context priced (fewer passes streaming the layer left in
    // host memory, no more read by its rounds); 768 rows would leave no position on the GPU, and the rounds reading
    // 1,024 more over the link cost more than the two passes it saves.  Every position read exactly (the switch at the
    // context): each position given up is read every round, the passes stay.  The switch is the load's (a backend
    // option here) and the tokens those of the same split at its own 256-row passes.  Before: 256 rows and 2,048
    // positions both times.
    for (const int at : {1024, 4096}) {
      const auto streamed = [&] {
        device(512ull << 10, 0, 600ull << 20);
        g_expert_caps = g_mapped_experts = false;
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_free_vram = g_target_bytes + 8 * g_expert_bytes +
                      plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + (600ull << 20);
        g_seq_per_ctx_bytes = g_kv_row_bytes = 128ull << 10;
        g_seq_fixed_bytes = 640ull << 20;
        g_strata = true;
        EngineOptions eo = options();
        eo.kv_ram = int64_t(4ull << 30);
        eo.backend_options = "strata_from=" + std::to_string(at);
        return eo;
      };
      const EngineOptions eo = streamed();
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      const int layers = int(g_used_layers) - 1, positions = loaded ? e.kv_layout().device_positions : -1;
      const std::string what = std::to_string(e.prefill_chunk()) + " rows, " + std::to_string(positions) +
                               " positions on the GPU, " + std::to_string(layers) + " layers, opens " +
                               std::to_string(g_open_calls) + "): " + err;
      if (at < 4096)
        check(loaded && layers == 7 && e.prefill_chunk() == 512 && positions == 1024,
              "passes the ladder shortened take back the session's positions past the switch (" + what);
      else
        check(loaded && layers == 7 && e.prefill_chunk() == 256 && positions == 2048,
              "every position read exactly: the session's positions on the GPU outprice wider passes (" + what);
      if (!loaded || at == 4096) continue;
      const auto restored = tokens(e, 300);
      EngineOptions given = streamed();
      given.gpu_layers = 7;
      given.prefill_chunk = 256;
      Engine same;
      err.clear();
      check(same.load(model, given, &err) && same.prefill_chunk() == 256 && !restored.empty() &&
                tokens(same, 300) == restored,
            "the restored passes give the tokens of the same split at its own 256-row passes: " + err);
      // A QSA model's prompt rows read its QSA layers' groups from host memory past the positions on the GPU (here 16 MiB
      // a row, no round's reads): the 1,024 positions wider passes give up cost their prompts more than the passes
      // save, 256 rows beside 2,048 positions.  Before: the restore's price took the round's bytes for PlanPoint::rows
      // and the prompt's for a round's (positional fields past `rows`), so it priced no prompt read and widened.
      const EngineOptions eo_qsa = streamed();
      g_seq_qsa_prompt_bytes = 16ull << 20;
      Engine q;
      err.clear();
      const bool q_loaded = q.load(model, eo_qsa, &err);
      check(q_loaded && int(g_used_layers) - 1 == 7 && q.prefill_chunk() == 256 &&
                q.kv_layout().device_positions == 2048,
            "a QSA prompt's reads in the restore's price: 256 rows beside 2,048 positions (" +
                std::to_string(q_loaded ? q.prefill_chunk() : -1) + " rows, " +
                std::to_string(q_loaded ? q.kv_layout().device_positions : -1) + " positions): " + err);
    }
    // The estimate sizing the session (640 MiB of fixed state, its K/V in host memory) and the passes: the fit streams a
    // layer (7 of 8) or maps an expert a layer (7 of 8, mapped), and what the split leaves past the least session is
    // less than a layer or an expert, here 400 or 380 MiB, the automatic 1,024-row passes 384 MiB more than 256 rows':
    // they fit beside it in one, not in the other.  Either way the load opens at 256 rows and the restore prices wider
    // passes against the session's positions on the GPU, so both load alike.  Before: in the first, 1,024-row passes
    // taken unpriced and the positions the session then found room for (Qwen3.8-27B Q4_K_M at --ctx 32768, 59 of 64
    // layers: 1,024-row passes and 14 of 16 layers' copies in host memory, or 256-row passes with every copy and 2,048
    // positions on the GPU, by a few MB).
    for (const bool experts : {false, true})
      for (const int at : {1024, 4096}) {
        const std::string split = experts ? "mapped experts" : "streamed layers";
        int rows[2] = {}, positions[2] = {};
        for (const uint64_t over : {400ull << 20, 380ull << 20}) {
          device(512ull << 10, 0, 0);
          g_expert_caps = g_mapped_experts = experts;
          g_layer_caps = !experts;
          g_expert_bytes = 512ull << 20;
          g_seq_per_ctx_bytes = g_kv_row_bytes = 160ull << 10;  // positions in steps of 1,024: 160 MiB
          g_seq_fixed_bytes = 640ull << 20;
          g_est_runtime = true;
          g_est_session = g_seq_fixed_bytes;
          g_strata = true;
          // 7 layers' (experts') weights and the least session beside 256-row passes, and `over` past them.
          g_free_vram = g_target_bytes + 7 * g_expert_bytes +
                        plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_seq_fixed_bytes +
                        256 * g_ws_per_row + over;
          EngineOptions eo = options();
          eo.kv_ram = int64_t(4ull << 30);
          eo.backend_options = "strata_from=" + std::to_string(at);
          Engine e;
          err.clear();
          const bool loaded = e.load(model, eo, &err);
          const int i = over == (400ull << 20) ? 0 : 1, kept = int(experts ? g_used_experts : g_used_layers) - 1;
          rows[i] = loaded ? e.prefill_chunk() : -1;
          positions[i] = loaded ? e.kv_layout().device_positions : -1;
          check(loaded && kept == 7 && g_open_calls == 1,
                split + ", the estimate's session (switch " + std::to_string(at) + ", " + std::to_string(over >> 20) +
                    " MiB past the least): 7 kept, one open (" + std::to_string(kept) + ", opens " +
                    std::to_string(g_open_calls) + ", " + std::to_string(rows[i]) + " rows, " +
                    std::to_string(positions[i]) + " positions): " + err);
        }
        check(rows[0] == rows[1] && rows[0] < 1024 && positions[0] == positions[1],
              split + ": the passes priced against the session's positions whether the automatic ones fit beside the "
                      "split or not (switch " + std::to_string(at) + ": " + std::to_string(rows[0]) + " rows beside " +
                  std::to_string(positions[0]) + " positions, " + std::to_string(rows[1]) + " beside " +
                  std::to_string(positions[1]) + ")");
      }
    // Fully resident loads: the same consistency across the 400 vs 380 MiB threshold (every layer resident on the GPU,
    // no offload), plus compute-vs-K/V trade with measured pass compute C(rows) (Load 1 == Load 2).
    for (const int at : {1024, 4096}) {
      int rows[2] = {}, positions[2] = {};
      for (const uint64_t over : {400ull << 20, 380ull << 20}) {
        device(512ull << 10, 0, 0);
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_seq_per_ctx_bytes = g_kv_row_bytes = 160ull << 10;
        g_seq_fixed_bytes = 640ull << 20;
        g_est_runtime = true;
        g_est_session = g_seq_fixed_bytes;
        g_strata = true;
        // All 8 layers resident + least session beside 256-row passes + `over` past them.
        g_free_vram = g_target_bytes + 8 * g_expert_bytes +
                      plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_seq_fixed_bytes +
                      256 * g_ws_per_row + over;
        EngineOptions eo = options();
        eo.kv_ram = int64_t(4ull << 30);
        eo.backend_options = "strata_from=" + std::to_string(at);
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        const int i = over == (400ull << 20) ? 0 : 1;
        rows[i] = loaded ? e.prefill_chunk() : -1;
        positions[i] = loaded ? e.kv_layout().device_positions : -1;
        check(loaded && g_used_layers == 0 && g_open_calls == 1,
              "fully resident, the estimate's session (switch " + std::to_string(at) + ", " +
                  std::to_string(over >> 20) + " MiB past the least): all resident, one open (cap " +
                  std::to_string(g_used_layers) + ", opens " + std::to_string(g_open_calls) + ", " +
                  std::to_string(rows[i]) + " rows, " + std::to_string(positions[i]) + " positions): " + err);
      }
      check(rows[0] == rows[1] && rows[0] < 1024 && positions[0] == positions[1],
            "fully resident: passes priced against the session's positions whether the automatic ones fit or not "
            "(switch " + std::to_string(at) + ": " + std::to_string(rows[0]) + " rows beside " +
                std::to_string(positions[0]) + " positions, " + std::to_string(rows[1]) + " beside " +
                std::to_string(positions[1]) + ")");
    }
    // A fully resident load with measured pass compute can trade GPU K/V positions for wider passes on its original
    // open. A flat compute curve keeps narrow passes and more GPU K/V positions.
    {
      ScopedFakeClock clock;
      const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
      const std::string dir = (std::filesystem::temp_directory_path() / "flyx-resident-compute-test").string();
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, dir.c_str());
#else
      setenv(env::kStrataProfileDir, dir.c_str(), 1);
#endif
      delegated.link_rate = hook_link_rate;
      auto run_res = [&](const std::string& bopt, const std::vector<std::pair<int, int>>& curve) {
        device(512ull << 10, 0, 0);
        g_layer_caps = true;
        g_expert_bytes = 512ull << 20;
        g_seq_per_ctx_bytes = g_kv_row_bytes = 160ull << 10;
        g_seq_fixed_bytes = 640ull << 20;
        g_est_runtime = true;
        g_est_session = g_seq_fixed_bytes;
        g_strata = true;
        g_free_vram = g_target_bytes + 8 * g_expert_bytes +
                      plan::device_reserve(g_total_vram, os::gpu_memory_paged()) + g_seq_fixed_bytes +
                      256 * g_ws_per_row + (400ull << 20);
        g_link_rate_bytes_per_ms = 50e6;  // 50 GB/s (PCIe 5.0 x16)
        g_pass_ms = curve;
        g_pass_ms_mock = true;
        EngineOptions eo = options();
        eo.kv_ram = int64_t(4ull << 30);
        eo.backend_options = "strata_from=1024," + bopt;
        Engine e;
        err.clear();
        const bool loaded = e.load(model, eo, &err);
        g_pass_ms_mock = false;
        g_pass_ms.clear();
        const int rows = loaded ? e.prefill_chunk() : -1;
        const int pos = loaded ? e.kv_layout().device_positions : -1;
        const int opens = g_open_calls;
        int timed = 0;
        for (const int n : g_pass_rows)
          if (n >= 256) ++timed;
        return std::tuple{loaded, rows, pos, opens, timed, err};
      };
      const std::vector<std::pair<int, int>> nonlinear = {{256, 150}, {512, 160}, {1024, 170}};
      const auto nl_cold = run_res("moe_nvfp4=2", nonlinear);
      const auto nl_warm = run_res("moe_nvfp4=2", nonlinear);
      check(std::get<0>(nl_cold) && std::get<1>(nl_cold) > 256 && std::get<3>(nl_cold) == 1 &&
                std::get<4>(nl_cold) >= 9,
            "fully resident compute (non-linear, cold): widens past 256 rows on the original open (" +
                std::to_string(std::get<1>(nl_cold)) + " rows, " + std::to_string(std::get<2>(nl_cold)) +
                " positions, opens " + std::to_string(std::get<3>(nl_cold)) + ", timed " +
                std::to_string(std::get<4>(nl_cold)) + "): " + std::get<5>(nl_cold));
      check(std::get<0>(nl_warm) && std::get<1>(nl_warm) == std::get<1>(nl_cold) &&
                std::get<2>(nl_warm) == std::get<2>(nl_cold) && std::get<3>(nl_warm) == 1 && std::get<4>(nl_warm) == 0,
            "fully resident compute (non-linear, warm): matches cold load in 1 open (" +
                std::to_string(std::get<1>(nl_warm)) + " rows, " + std::to_string(std::get<2>(nl_warm)) +
                " positions, opens " + std::to_string(std::get<3>(nl_warm)) + ", timed " +
                std::to_string(std::get<4>(nl_warm)) + "): " + std::get<5>(nl_warm));
      const std::vector<std::pair<int, int>> linear = {{256, 0}, {512, 0}, {1024, 0}};
      const auto lin_cold = run_res("moe_nvfp4=1", linear);
      const auto lin_warm = run_res("moe_nvfp4=1", linear);
      check(std::get<0>(lin_cold) && std::get<1>(lin_cold) == 256 &&
                std::get<2>(lin_cold) > std::get<2>(nl_cold) && std::get<3>(lin_cold) == 1 &&
                std::get<4>(lin_cold) >= 9,
            "fully resident compute (flat/fast, cold): keeps 256-row passes and more GPU K/V (" +
                std::to_string(std::get<1>(lin_cold)) + " rows vs " + std::to_string(std::get<1>(nl_cold)) + ", " +
                std::to_string(std::get<2>(lin_cold)) + " positions vs " + std::to_string(std::get<2>(nl_cold)) +
                ", opens " + std::to_string(std::get<3>(lin_cold)) + "): " + std::get<5>(lin_cold));
      check(std::get<0>(lin_warm) && std::get<1>(lin_warm) == std::get<1>(lin_cold) &&
                std::get<2>(lin_warm) == std::get<2>(lin_cold) && std::get<3>(lin_warm) == 1 &&
                std::get<4>(lin_warm) == 0,
            "fully resident compute (linear, warm): matches cold load in 1 open (" +
                std::to_string(std::get<1>(lin_warm)) + " rows, " + std::to_string(std::get<2>(lin_warm)) +
                " positions, opens " + std::to_string(std::get<3>(lin_warm)) + "): " + std::get<5>(lin_warm));
      delegated.link_rate = nullptr;
#if defined(_WIN32)
      _putenv_s(env::kStrataProfileDir, saved_dir.c_str());
#else
      if (saved_dir.empty()) unsetenv(env::kStrataProfileDir);
      else setenv(env::kStrataProfileDir, saved_dir.c_str(), 1);
#endif
      std::filesystem::remove_all(dir, ec);
    }
    // The default context (8,192; the GPU cuts it to 5,120 beside every expert, 132 MiB short of all of it): an expert
    // fewer and the whole context, one reload.  Before: 5,120 tokens.  --ctx max, the model's whole context gigabytes
    // short, more than every expert holds: the shorter context stays, every expert with it.
    for (const bool far : {false, true}) {
      device(256ull << 10, 0, 700ull << 20);
      g_seq_per_ctx_bytes = 64ull << 10;
      EngineOptions eo = options();
      eo.ctx_given = far;
      eo.ctx_max = far;
      eo.max_ctx = 8192;
      Engine e;
      err.clear();
      const bool loaded = e.load(model, eo, &err);
      if (!far)
        check(loaded && e.options().max_ctx == 8192 && int(g_used_experts) - 1 == 7 && g_open_calls == 2,
              "a context the GPU cut short: an expert fewer holds all of it (" + std::to_string(e.options().max_ctx) +
                  " tokens, " + std::to_string(int(g_used_experts) - 1) + " experts, opens " +
                  std::to_string(g_open_calls) + "): " + err);
      else
        check(loaded && e.options().max_ctx < 8192 && g_used_experts == 0,
              "more than every expert holds: the shorter context stays (" + std::to_string(e.options().max_ctx) +
                  " tokens, cap " + std::to_string(g_used_experts) + "): " + err);
    }
    // Verify Engine passes expected round_rows to open_options: 1 for plain and lookup-only, median+1 for adaptive
    // drafter, and width+1 for pinned drafter width.
    {
      const auto assets = std::filesystem::path(model).parent_path();
      const std::string qwen3 = (assets / "tiny_qwen3.flyx").string();
      const std::string dspark = (assets / "tiny_dspark_qwen3.flyx").string();
      auto run_rows = [&](bool spec, bool lookup, const char* drafter, int width) {
        reset_hooks();
        g_total_vram = 16ull << 30;
        g_free_vram = 14ull << 30;
        g_dflash_bytes = 0;
        g_dflash_savings = 0;
        EngineOptions eo;
        eo.backend = "test-host-kv";
        eo.prefill_chunk = 128;
        eo.max_ctx = 512;
        eo.speculative = spec;
        eo.lookup = lookup;
        eo.drafter = drafter;
        eo.width = width;
        if (std::string_view(drafter) == "dspark") eo.drafter_files = {dspark};
        Engine e;
        std::string rerr;
        const bool ok = e.load(qwen3, eo, &rerr);
        return std::pair{ok, g_open_round_rows};
      };
      const auto r_plain = run_rows(false, false, "none", -1);
      const auto r_lookup = run_rows(true, true, "none", -1);
      const auto r_adapt = run_rows(true, false, "dspark", -1);
      const auto r_w3 = run_rows(true, false, "dspark", 3);
      check(r_plain.first && r_plain.second == 1,
            "round_rows plain == 1 (got " + std::to_string(r_plain.second) + ")");
      check(r_lookup.first && r_lookup.second == 1,
            "round_rows lookup-only == 1 (got " + std::to_string(r_lookup.second) + ")");
      check(r_adapt.first && r_adapt.second > 1,
            "round_rows adaptive dspark > 1 (got " + std::to_string(r_adapt.second) + ")");
      check(r_w3.first && r_w3.second == 4,
            "round_rows pinned dspark width=3 == 4 (got " + std::to_string(r_w3.second) + ")");
      // H1: every estimate_load call must pass the estimated model's own round_rows across:
      // (1) single-drafter fallback (candidate model vs combined incumbent),
      // (2) target-only fitting beside an active drafter, and
      // (3) drafter joint fit (routing rows = 1 vs backend round_rows = drafter width + 1).
      {
        // (1) Single-drafter fallback on `model` (dflash2 + mtp): force OOM on dflash2 so fallback prices candidates.
        reset_hooks();
        g_total_vram = 12ull << 30;
        g_free_vram = 10ull << 30;
        g_target_bytes = 8ull << 30;
        g_dflash_bytes = 4ull << 30;
        g_dflash_savings = 0;
        g_mtp_bytes = 300ull << 20;
        g_oom_any_dflash = true;
        EngineOptions eo;
        eo.backend = "test-host-kv";
        eo.prefill_chunk = 128;
        eo.max_ctx = 512;
        eo.speculative = true;
        eo.drafter = "all";
        eo.width = -1;
        Engine e;
        std::string ferr;
        const bool ok = e.load(model, eo, &ferr);
        check(ok && e.options().drafter == "mtp", "H1 fallback loads mtp: " + ferr);
        int mtp_only_est = 0, mtp_only_bad = 0, combined_est = 0, combined_rows = 0;
        for (const auto& c : g_est_calls) {
          if (c.has_mtp && !c.has_df) {
            ++mtp_only_est;
            if (c.round_rows != g_open_round_rows) ++mtp_only_bad;
          } else if (c.has_mtp && c.has_df) {
            ++combined_est;
            combined_rows = c.round_rows;
          }
        }
        check(mtp_only_est > 0 && mtp_only_bad == 0 && combined_est > 0 && g_open_round_rows > 1 &&
                  combined_rows > g_open_round_rows,
              "H1 fallback prices mtp-only candidate at mtp's own rows, not combined (seen=" +
                  std::to_string(mtp_only_est) + ", bad=" + std::to_string(mtp_only_bad) +
                  ", mtp_open=" + std::to_string(g_open_round_rows) +
                  ", combined=" + std::to_string(combined_rows) + ")");
      }
      {
        // (2) Target-only fitting inside fit_weights beside an active DSpark (width=3 -> 4r), plus
        // (3) Drafter joint fit (`joint_fit_of(*model_, 1, ...)`): plain target estimates must pass 1r,
        // while drafted estimates (including joint_fit_of's cap probes) must pass 4r.
        for (const bool cpu_flag : {true, false}) {
          reset_hooks();
          g_total_vram = 10ull << 30;
          g_free_vram = 9ull << 30;
          g_target_bytes = 8ull << 30;
          g_dspark_bytes = 256ull << 20;
          g_dflash_bytes = 256ull << 20;
          g_expert_caps = true;
          g_mapped_experts = true;
          g_cpu_experts = cpu_flag;
          g_round_rows_crossover = true;
          g_expert_bytes = 256ull << 20;
          g_kv_row_bytes = 256ull << 10;
          g_strata = true;
          EngineOptions eo;
          eo.backend = "test-host-kv";
          eo.prefill_chunk = 128;
          eo.max_ctx = 2048;
          eo.speculative = true;
          eo.drafter = "dspark";
          eo.drafter_files = {dspark};
          eo.width = 3;
          Engine e;
          std::string ferr;
          const bool ok = e.load(qwen3, eo, &ferr);
          check(ok, std::string("H1 expert fit/joint_fit loads (cpu=") + (cpu_flag ? "1" : "0") + "): " + ferr);
          int plain_est = 0, plain_bad = 0, draft_est = 0, draft_bad = 0, draft_capped = 0;
          for (const auto& c : g_est_calls) {
            if (!c.has_dspark && !c.has_df && !c.has_mtp) {
              ++plain_est;
              if (c.round_rows != 1) ++plain_bad;
            } else if (c.has_dspark || c.has_df) {
              ++draft_est;
              if (c.exp_cap != 0) ++draft_capped;
              if (c.round_rows != 4) ++draft_bad;
            }
          }
          check(plain_est > 0 && plain_bad == 0 && draft_est > 0 && draft_bad == 0 && draft_capped > 0 &&
                    g_open_round_rows == 4,
                std::string("H1 plain vs drafted round_rows parity (cpu=") + (cpu_flag ? "1" : "0") +
                    ", plain=" + std::to_string(plain_est) + "/" + std::to_string(plain_bad) +
                    ", draft=" + std::to_string(draft_est) + "/" + std::to_string(draft_bad) +
                    ", capped=" + std::to_string(draft_capped) + ", open=" + std::to_string(g_open_round_rows) + ")");
        }
      }
      // M8: cost_fit warm-record cache key is versioned (v2) and separates drafter loads by round_rows/width/adaptive
      // while preserving plain decoding's shared switch key.
      {
        const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
        const std::string dir = (std::filesystem::temp_directory_path() / "flyx-m8-costfit-width-test").string();
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        auto* facts_before = delegated.plan_facts;
        struct RestoreM8 {
          std::string saved;
          std::string dir;
          flyx_backend_api* api;
          decltype(delegated.plan_facts) prev_facts;
          ~RestoreM8() {
            api->plan_facts = prev_facts;
            std::error_code e;
            std::filesystem::remove_all(dir, e);
            set_profile_dir(saved);
          }
        } restore_m8{saved_dir, dir, &delegated, facts_before};
        set_profile_dir(dir);
        delegated.plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) {
          *out = {};
          out->choice = 1;
          out->path = 3;
          out->link = 16.0;
          out->cpu_dot[0] = 10.0;
          out->cpu_dot[1] = 10.0;
          out->resident = double(g_used_experts ? int(g_used_experts) - 1 : g_model_experts);
          return 0;
        };
        auto read_costfit_files = [&] {
          std::vector<std::pair<std::filesystem::path, std::string>> out;
          std::error_code e;
          if (!std::filesystem::exists(dir, e)) return out;
          for (const auto& f : std::filesystem::directory_iterator(dir, e)) {
            const std::string name = f.path().filename().string();
            if (name.rfind("costfit-", 0) != 0) continue;
            std::ifstream in(f.path(), std::ios::binary);
            std::string key;
            if (std::getline(in, key)) {
              if (!key.empty() && key.back() == '\r') key.pop_back();
              out.emplace_back(f.path(), key);
            }
          }
          return out;
        };
        auto run_costfit = [&](int width, bool adaptive) {
          reset_hooks();
          g_total_vram = 10ull << 30;
          g_free_vram = 8ull << 30;
          g_target_bytes = 6ull << 30;
          g_dspark_bytes = 128ull << 20;
          g_dflash_bytes = 128ull << 20;
          g_expert_caps = true;
          g_mapped_experts = true;
          g_strata = true;
          g_auto_switch = 1024;
          g_expert_bytes = 256ull << 20;
          g_kv_row_bytes = g_seq_per_ctx_bytes = 256ull << 10;
          EngineOptions eo;
          eo.backend = "test-host-kv";
          eo.backend_options = "cost_fit=on,cost_switch=on";
          eo.prefill_chunk = 0;
          eo.max_ctx = 4096;
          eo.kv_ram = int64_t(4ull << 30);
          eo.speculative = true;
          eo.drafter = "dspark";
          eo.drafter_files = {dspark};
          eo.width = width;
          eo.adaptive = adaptive;
          Engine e;
          std::string cerr;
          const bool ok = e.load(qwen3, eo, &cerr);
          bool rec_own = false;
          for (const auto& a : e.load_adjustments()) {
            if ((a.kind == "gpu_experts" || a.kind == "prefill_chunk") &&
                a.detail.find("(the cost fit, as recorded)") != std::string::npos)
              rec_own = true;
          }
          const int exp = ok ? int(g_used_experts ? g_used_experts - 1 : g_model_experts) : -1;
          const int pf = ok ? e.prefill_chunk() : -1;
          return std::tuple{ok, g_open_round_rows, exp, pf, rec_own, cerr};
        };
        const auto w1_cold = run_costfit(1, false);
        const auto files_w1 = read_costfit_files();
        check(std::get<0>(w1_cold) && std::get<1>(w1_cold) == 2 && files_w1.size() == 2,
              "M8 cold width=1 writes plain + width=1 v5 costfit records (files=" + std::to_string(files_w1.size()) +
                  ", rows=" + std::to_string(std::get<1>(w1_cold)) + "): " + std::get<5>(w1_cold));
        std::filesystem::path w1_file;
        bool saw_plain_key = false, saw_w1_key = false;
        for (const auto& [p, k] : files_w1) {
          if (k.rfind("flyx cost fit 5|", 0) != 0) continue;
          if (k.find("|drafter ") == std::string::npos && k.find("|rows ") == std::string::npos)
            saw_plain_key = true;
          if (k.find("|rows 2|width 1|adapt 0") != std::string::npos) {
            saw_w1_key = true;
            w1_file = p;
          }
        }
        check(saw_plain_key && saw_w1_key && !w1_file.empty(),
              "M8 costfit keys use v5 header and encode rows/width/adapt only on drafter key");
        // Mutate width=1's own record to a picked split (2 experts, 512 rows) so a cross-width replay is unmistakable.
        if (!w1_file.empty()) {
          std::string key;
          {
            std::ifstream in(w1_file, std::ios::binary);
            std::getline(in, key);
            if (!key.empty() && key.back() == '\r') key.pop_back();
          }
          std::ofstream(w1_file, std::ios::binary | std::ios::trunc) << key << "\n1 2 512 1024\n";
        }
        const auto w1_warm = run_costfit(1, false);
        check(std::get<0>(w1_warm) && std::get<1>(w1_warm) == 2 && std::get<2>(w1_warm) == 2 &&
                  std::get<3>(w1_warm) == 512 && std::get<4>(w1_warm),
              "M8 warm width=1 replays its own recorded split (exp=" + std::to_string(std::get<2>(w1_warm)) +
                  ", pf=" + std::to_string(std::get<3>(w1_warm)) + ", rec=" + std::to_string(std::get<4>(w1_warm)) +
                  "): " + std::get<5>(w1_warm));
        const auto w3_load = run_costfit(3, false);
        const auto files_w3 = read_costfit_files();
        bool saw_w3_key = false;
        for (const auto& [p, k] : files_w3) {
          if (k.find("|rows 4|width 3|adapt 0") != std::string::npos) saw_w3_key = true;
        }
        check(std::get<0>(w3_load) && std::get<1>(w3_load) == 4 && !std::get<4>(w3_load) &&
                  std::get<2>(w3_load) != 2 && std::get<3>(w3_load) != 512 && files_w3.size() == 3 && saw_w3_key,
              "M8 width=3 ignores width=1's recorded split and stores its own key (exp=" +
                  std::to_string(std::get<2>(w3_load)) + ", pf=" + std::to_string(std::get<3>(w3_load)) +
                  ", rec=" + std::to_string(std::get<4>(w3_load)) + ", files=" + std::to_string(files_w3.size()) +
                  "): " + std::get<5>(w3_load));
        const auto adapt_load = run_costfit(-1, true);
        const auto files_ad = read_costfit_files();
        bool saw_adapt_key = false;
        for (const auto& [p, k] : files_ad) {
          if (k.find("|width -1|adapt 1") != std::string::npos) saw_adapt_key = true;
        }
        check(std::get<0>(adapt_load) && !std::get<4>(adapt_load) && files_ad.size() == 4 && saw_adapt_key,
              "M8 adaptive drafter gets its own key while still sharing plain switch record (files=" +
                  std::to_string(files_ad.size()) + "): " + std::get<5>(adapt_load));
      }
      // R2-M6: when a first drafter candidate fails and is replaced (via recommended-list advance() or step_down()),
      // cost_key_own and per-candidate cost-fit state must be refreshed so the replacement candidate's fit is stored
      // under its own key and cannot pollute a subsequent load where the first candidate is viable.
      {
        const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
        const std::string dir = (std::filesystem::temp_directory_path() / "flyx-r2-m6-costfit-replace-test").string();
        const std::string packed_r2_m6 =
            (std::filesystem::temp_directory_path() /
             ("elastic_load_r2_m6_adv-" + std::to_string(os::process_id()) + ".flyx"))
                .string();
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::remove(packed_r2_m6, ec);
        auto* facts_before = delegated.plan_facts;
        struct RestoreR2M6 {
          std::string saved, dir, packed;
          flyx_backend_api* api;
          decltype(delegated.plan_facts) prev_facts;
          ~RestoreR2M6() {
            api->plan_facts = prev_facts;
            std::error_code e;
            std::filesystem::remove_all(dir, e);
            std::filesystem::remove(packed, e);
            set_profile_dir(saved);
          }
        } restore_r2_m6{saved_dir, dir, packed_r2_m6, &delegated, facts_before};
        set_profile_dir(dir);
        {
          const auto assets = std::filesystem::path(model).parent_path();
          ModelFile two;
          std::string werr;
          check(two.open((assets / "tiny_gguf.gguf").string(), &werr) &&
                    two.add((assets / "tiny_draft_q8.gguf").string(), &werr, {}, ModelFile::CompanionRole::Drafter) &&
                    modelfile::write_packed(two, {{"recommended", {{"drafter", {"dflash2", "mtp"}}}}}, packed_r2_m6,
                                            &werr),
                "R2-M6: write packed model recommending [dflash2, mtp]: " + werr);
        }
        delegated.plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) {
          *out = {};
          out->choice = 1;
          out->path = 3;
          out->link = 16.0;
          out->cpu_dot[0] = 10.0;
          out->cpu_dot[1] = 10.0;
          out->resident = double(g_used_experts ? int(g_used_experts) - 1 : g_model_experts);
          return 0;
        };
        auto read_costfit_files = [&] {
          std::vector<std::pair<std::filesystem::path, std::string>> out;
          std::error_code e;
          if (!std::filesystem::exists(dir, e)) return out;
          for (const auto& f : std::filesystem::directory_iterator(dir, e)) {
            const std::string name = f.path().filename().string();
            if (name.rfind("costfit-", 0) != 0) continue;
            std::ifstream in(f.path(), std::ios::binary);
            std::string key;
            if (std::getline(in, key)) {
              if (!key.empty() && key.back() == '\r') key.pop_back();
              out.emplace_back(f.path(), key);
            }
          }
          return out;
        };
        auto run_replace = [&](const std::string& path_in, const std::string& req_drafter, bool fail_dflash) {
          reset_hooks();
          g_total_vram = 12ull << 30;
          g_free_vram = 10ull << 30;
          g_target_bytes = 6ull << 30;
          g_dflash_bytes = 128ull << 20;
          g_dflash_savings = 0;
          g_mtp_bytes = 64ull << 20;
          g_oom_any_dflash = fail_dflash;
          g_expert_caps = true;
          g_mapped_experts = true;
          g_strata = true;
          g_auto_switch = 1024;
          g_expert_bytes = 256ull << 20;
          g_kv_row_bytes = g_seq_per_ctx_bytes = 256ull << 10;
          EngineOptions eo;
          eo.backend = "test-host-kv";
          eo.backend_options = "cost_fit=on,cost_switch=on";
          eo.prefill_chunk = 0;
          eo.max_ctx = 4096;
          eo.kv_ram = int64_t(4ull << 30);
          eo.speculative = true;
          eo.drafter = req_drafter;
          Engine e;
          std::string cerr;
          const bool ok = e.load(path_in, eo, &cerr);
          bool rec_own = false;
          for (const auto& a : e.load_adjustments()) {
            if ((a.kind == "gpu_experts" || a.kind == "prefill_chunk") &&
                a.detail.find("(the cost fit, as recorded)") != std::string::npos)
              rec_own = true;
          }
          const int exp = ok ? int(g_used_experts ? g_used_experts - 1 : g_model_experts) : -1;
          const int pf = ok ? e.prefill_chunk() : -1;
          const std::string active = ok ? std::string(e.drafter()) : std::string();
          return std::tuple{ok, active, exp, pf, rec_own, cerr};
        };

        // (1) Recommended-list advance: candidate 1 (dflash2) fails open, advances to candidate 2 (mtp).
        const auto adv_fail = run_replace(packed_r2_m6, "", true);
        const auto files_adv1 = read_costfit_files();
        std::filesystem::path mtp_file;
        bool saw_dflash_key = false, saw_mtp_key = false;
        for (const auto& [p, k] : files_adv1) {
          if (k.find("|drafter dflash2 ") != std::string::npos) saw_dflash_key = true;
          if (k.find("|drafter mtp ") != std::string::npos) {
            saw_mtp_key = true;
            mtp_file = p;
          }
        }
        check(std::get<0>(adv_fail) && std::get<1>(adv_fail) == "mtp" && saw_mtp_key && !saw_dflash_key,
              "R2-M6 advance: replacement mtp writes under mtp's key, not failed dflash2's (active=" +
                  std::get<1>(adv_fail) + ", saw_mtp=" + std::to_string(saw_mtp_key) +
                  ", saw_dflash=" + std::to_string(saw_dflash_key) + "): " + std::get<5>(adv_fail));
        // Poison the recorded mtp split (2 experts, 512 rows) so any erroneous reuse by dflash2 is caught immediately.
        if (!mtp_file.empty()) {
          std::string key;
          {
            std::ifstream in(mtp_file, std::ios::binary);
            std::getline(in, key);
            if (!key.empty() && key.back() == '\r') key.pop_back();
          }
          std::ofstream(mtp_file, std::ios::binary | std::ios::trunc) << key << "\n1 2 512 1024\n";
        }
        // Subsequent load where candidate 1 (dflash2) IS viable must not reuse mtp's record.
        const auto adv_ok = run_replace(packed_r2_m6, "", false);
        const auto files_adv2 = read_costfit_files();
        bool saw_dflash_key_after = false;
        for (const auto& [p, k] : files_adv2)
          if (k.find("|drafter dflash2 ") != std::string::npos) saw_dflash_key_after = true;
        check(std::get<0>(adv_ok) && std::get<1>(adv_ok) == "dflash2" && !std::get<4>(adv_ok) &&
                  std::get<2>(adv_ok) != 2 && std::get<3>(adv_ok) != 512 && saw_dflash_key_after,
              "R2-M6 advance: fresh viable dflash2 ignores mtp's record and stores its own key (active=" +
                  std::get<1>(adv_ok) + ", exp=" + std::to_string(std::get<2>(adv_ok)) +
                  ", pf=" + std::to_string(std::get<3>(adv_ok)) + ", rec=" + std::to_string(std::get<4>(adv_ok)) +
                  "): " + std::get<5>(adv_ok));

        // (2) step_down replacement (all mtp+dflash2 -> mtp): replacement writes under mtp's key, not all's.
        std::filesystem::remove_all(dir, ec);
        const auto sd_fail = run_replace(model, "all", true);
        const auto files_sd1 = read_costfit_files();
        std::filesystem::path sd_mtp_file;
        bool saw_dual_key = false, saw_sd_mtp_key = false;
        for (const auto& [p, k] : files_sd1) {
          if (k.find("|drafter all 2|") != std::string::npos) saw_dual_key = true;
          if (k.find("|drafter mtp 1|") != std::string::npos) {
            saw_sd_mtp_key = true;
            sd_mtp_file = p;
          }
        }
        check(std::get<0>(sd_fail) && std::get<1>(sd_fail) == "mtp" && saw_sd_mtp_key && !saw_dual_key,
              "R2-M6 step_down: replacement mtp writes under mtp's key, not all dual-drafter's (active=" +
                  std::get<1>(sd_fail) + ", saw_mtp=" + std::to_string(saw_sd_mtp_key) +
                  ", saw_all=" + std::to_string(saw_dual_key) + "): " + std::get<5>(sd_fail));
        if (!sd_mtp_file.empty()) {
          std::string key;
          {
            std::ifstream in(sd_mtp_file, std::ios::binary);
            std::getline(in, key);
            if (!key.empty() && key.back() == '\r') key.pop_back();
          }
          std::ofstream(sd_mtp_file, std::ios::binary | std::ios::trunc) << key << "\n1 2 512 1024\n";
        }
        const auto sd_ok = run_replace(model, "all", false);
        check(std::get<0>(sd_ok) && std::get<1>(sd_ok) == "mtp+dflash2" && !std::get<4>(sd_ok) &&
                  std::get<2>(sd_ok) != 2 && std::get<3>(sd_ok) != 512,
              "R2-M6 step_down: subsequent viable mtp+dflash2 ignores replacement mtp's record (active=" +
                  std::get<1>(sd_ok) + ", exp=" + std::to_string(std::get<2>(sd_ok)) +
                  ", pf=" + std::to_string(std::get<3>(sd_ok)) + ", rec=" + std::to_string(std::get<4>(sd_ok)) +
                  "): " + std::get<5>(sd_ok));
      }
    }
  }

  if (run_trailing_cpu_tests) *run_trailing_cpu_tests = true;
  return 0;
}
