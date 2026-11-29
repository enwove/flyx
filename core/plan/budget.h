// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Device memory accounting for one engine: the budget, the leases of the
// weights and the kernels' workspace, and what one session will lease.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/resources/ledger.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

// What holds the GPU besides the model's weights and workspace, as the budget found it: other programs with the
// driver, and the process's own runtime (its CUDA context, its kernels' modules; a second model's memory, did the
// process hold two).  Where the system counts a process's share (flyx_memory_info::process) the two are told apart;
// where it does not, the runtime is in `others` and runtime_known false.
struct GpuHeld {
  uint64_t total = 0;  // the GPU's memory (0: the backend reports none)
  uint64_t others = 0, runtime = 0;
  bool runtime_known = false;
};

// A context shorter than the one wanted, where account() fitted it to memory: what a longer one did not fit in,
// the GPU or the host memory K/V may take.
enum class CtxLimit { kNone, kGpu, kHost };

// One immutable layout and its complete sequence bill, including future checkpoints and round graphs.
struct SessionPlan {
  flyx_seq_layout layout{};
  flyx_seq_size size{};
};

// Project the loaded placement onto a shorter capacity; the device boundary, copy policy, precision and
// logical AUTO switch are fixed by the load. Fall back to the verified full layout if the projection differs.
SessionPlan plan_for_capacity(const flyx_backend_api* api, flyx_bmodel* bm, const SessionPlan& full, int capacity,
                              uint64_t device_room, uint64_t host_room);

struct Budget {
  Lease weights, workspace;
  uint64_t session_bytes = 0;  // one session's device memory at the engine's context
  uint64_t whole_bytes = 0;    // ... a session of the context asked for with every K/V position on the GPU
  uint64_t sessions_room = 0;  // of the budget after the weights and the workspace: what the sessions share
  uint64_t device_reserve = 0;  // effective device VRAM reserve held back outside the ledger
  GpuHeld held;
  CtxLimit ctx_limit = CtxLimit::kNone;
  uint64_t ctx_need_more = 0;  // extra bytes on ctx_limit's side needed to reach the wanted context (0: unknown/none)
  // Where a session's K/V caches go, the host memory that takes, and how much may be taken.
  flyx_seq_layout layout{0, INT32_MAX, FLYX_KV_READ_ALL, 0, 0};
  uint64_t session_host_bytes = 0, host_budget = 0;
  // Of session_host_bytes: what is mapped for the device only, in no process memory figure (flyx_seq_size.host_mapped).
  uint64_t session_host_mapped = 0;
  std::string tier_note;  // why K/V that did not fit (or past tiers.gpu) stayed on the GPU
  // FLYX_KV_AUTO placed with every position exact: its copy did not fit beside the K/V (why: copy_note).
  bool auto_exact = false;
  std::string copy_note;
  int declined_pair_host_rows = 0;  // exact host rows before AUTO's switch in a feasible but declined pair
  int declined_pair_copies = 0;     // low-bit copies more in host memory in a feasible but declined pair
  // True when account() returned false due to insufficient device memory (not a non-OOM backend error).
  bool oom = false;
};

// The tiers a session's K/V caches may use (EngineOptions::kv_gpu, kv_ram): positions on the GPU at most (-1: as
// many as fit), bytes of host memory (-1: what the machine can spare, less `reserved`; 0: none).  copy_gpu
// (EngineOptions::kv_copy_gpu): the layers whose low-bit copy stays on the GPU at most, the others' in host memory
// (-1: as many as fit).  vram_reserve / ram_reserve: opt-in byte reserves overriding device_reserve() / host_keep()
// (-1: automatic defaults).
struct KvTiers {
  int gpu = -1;
  int64_t ram = -1;
  int copy_gpu = -1;
  uint64_t reserved = 0;
  int64_t vram_reserve = -1;
  uint64_t min_vram_reserve = 0;  // floor enforced even when vram_reserve >= 0 (backend reserve_floor)
  int64_t ram_reserve = -1;
  int method = FLYX_KV_READ_ALL, method_arg = 0;  // how rounds read the K/V (flyx_seq_layout)
  bool gpu_paged = false;  // Windows pages the GPU's memory unseen (os::gpu_memory_paged, WSL2): reserve 832 MiB
  bool allow_auto_exact = true;  // a locked AUTO switch must survive placement and retries
};

// The host memory kv_ram's auto leaves to the system and other programs, of a machine with `total_ram` bytes: a
// sixteenth of it, at least 2 GiB (32 GB: 2 GiB; 64 GB: 4; 128 GB: 8).  The K/V's host memory is page-locked, so
// nothing else can have it back while the model is served.
uint64_t host_keep(uint64_t total_ram);
uint64_t host_budget(const KvTiers& tiers);

// Device VRAM held back for the CUDA context, fragmentation, and desktop stability: max(384 MiB, total / 40), at least
// 832 MiB where Windows pages the GPU's memory out of the backend's sight (WSL2).
uint64_t device_reserve(uint64_t total_vram, bool gpu_paged);

// Effective device VRAM reserve after applying an opt-in override (>= 0) and platform floor (min_floor).
uint64_t effective_device_reserve(uint64_t total_vram, bool gpu_paged, int64_t override_bytes,
                                  uint64_t min_floor = 0);

// What holds the GPU besides the model (weights + workspace) from a backend memory reading.
GpuHeld held_of(const flyx_memory_info& mi);

// Sets the ledger's budget (what the device has now plus what the model already
// took, less a reserve for the CUDA context, fragmentation and other programs;
// a session's round graphs are in seq_bytes), leases
// the weights and workspace, and sizes a session at `*max_ctx`.  When that
// session's K/V caches do not fit the GPU, their positions past the ones that do
// go to host memory, as `tiers` allow; when they do not fit there
// either and `min_ctx` > 0, *max_ctx shrinks to the longest context that fits the
// GPU, a multiple of 1024 of at least min_ctx. `longest` (--ctx
// max): when *max_ctx does not fit with its K/V in tiers either, *max_ctx becomes the
// longest context the GPU and host memory hold together, a multiple of 1024.
// false, with the options that would fit in *err (no drafter among them when
// `has_drafter`; NVFP4 weights when the matrices are `mostly_bf16`, else a
// smaller quantization; closing other programs when they hold enough of the GPU to matter), when not even one
// session fits (then *err says what the shortest session there is keeps on the GPU and how much is missing),
// or the budget has no room for the weights themselves.  A second call (after the
// backend gave memory back, the ABI's trim) starts from *out's leases given back.
// Where *max_ctx came out shorter than asked, out->ctx_limit says what a longer one did not fit in.
bool account(const flyx_backend_api* api, flyx_bmodel* bm, bool has_drafter, bool mostly_bf16, int* max_ctx,
             int min_ctx, const KvTiers& tiers, ResourceLedger* ledger, Budget* out, std::string* err,
             bool longest = false);

// What holds the GPU besides the model, in words ("other programs and the driver hold 3.77 GB of its 17.09 GB,
// flyx's own runtime 0.54 GB"); "" when nothing does or the backend reports no memory.
std::string held_note(const GpuHeld& h);
// Whether closing other programs is worth naming: they hold a quarter of a gigabyte or more, a gigabyte where the
// process's own runtime (a few hundred megabytes) cannot be told from them.
bool closable(const GpuHeld& h);
// Actionable suffix appended to VRAM OOM diagnostics.
std::string oom_fix_advice(bool has_others, bool has_drafter);
// Why the context is no longer (b.ctx_limit) and what would give more, for the load's log; "" when nothing cut it.
std::string ctx_limit_note(const Budget& b);

// The 32-bit words of a position's low-bit codes of one KV head (K's, and as many of V's), `bits` bits a value, as the
// CUDA backend packs them (StrataLayout, kernels.cuh): K's pairs in groups of 16 / bits a word, a remainder shared
// across lanes, V's alike; 0 for bits outside 2 to 4.  3 bits pad: 26 words at head dim 256, 16 at 128, 4 at 32
// (strata_copy_bytes_cuda holds the two to each other).
int copy_words(int head_dim, int bits);

// The bytes one position of one layer's low-bit copy (FLYX_KV_STRATA, FLYX_KV_AUTO; `bits` bits) takes, from the
// target's full-attention K/V caches the copies are made of (not a drafter's, not a sliding window's): K's and V's
// codes of each KV head (copy_words a head each), and their binary16 (lo, step) pairs.  The CUDA backend's copies of
// 2, 3 and 4 bits hold exactly this.  0: no such cache.
uint64_t copy_position_bytes(const flyx_model_desc& model, int bits);

// Each low-bit copy a session of `model` keeps, its bytes a position (copy_position_bytes' layout), in the order of
// the model's states: one for each cache in tiers, the target's full-attention K/V of one layer that two or more caches
// of its row's size share (as the CUDA backend tiers them: not a drafter's, a sliding window's, or sparse attention's,
// whose indexer reads it).  Empty for bits outside 2 to 4.  A backend whose strata kernels do not take the model's
// attention keeps no copy, and reads every position exactly whatever the switch.
std::vector<uint64_t> copy_layers(const flyx_model_desc& model, int bits);

// Their bytes a position together, at most `copy_gpu` of them (--kv-copy-gpu; -1: every one): the smallest, host
// memory taking the largest first (auto_switch).
uint64_t copies_position_bytes(const flyx_model_desc& model, int bits, int copy_gpu = -1);

// FLYX_KV_AUTO's switch under automatic placement (Engine::load's auto_from): how many positions of the plain
// target's K/V (kv_bytes each) `room` bytes of the GPU hold, read exactly.  Where all `ctx` positions fit, as many as
// fit, past the context: no switch.  Where they do not, the session spills and keeps the low-bit copies of `ctx`
// positions (`layers`: copy_layers' bytes a position) on the GPU before any K/V position, as tiered() places them: every
// copy where they fit, else the fewest in host memory that leave room (the largest first: every architecture's
// copies are of one size), the rest of the room the K/V's; with --kv-copy-gpu N (copy_gpu), N copies on the GPU.  So
// the switch is where such a session's GPU part ends once its fixed state is counted (which `room` leaves out), and
// not past it: rows before the switch read every position exactly, those in host memory over the bus every round
// (Qwen3.8-27B: 33 MB a round for every 1,000 of them, ~1.3 ms on an RTX 5060 Ti's PCIe 5.0 x8).  A spilled session's
// switch is kMaxAutoSwitch at most, wherever its room would read more exactly.  INT32_MAX at most; INT32_MAX (no
// switch) where a position's K/V has no size.
int auto_switch(uint64_t room, uint64_t kv_bytes, const std::vector<uint64_t>& layers, int ctx, int copy_gpu = -1);

// The latest switch auto_switch gives a context that spills.  Past it, rows read through the copy even where every
// position's K/V is on the GPU: exact attention over that many positions is slower than the copy's scan.  Measured on
// an RTX 5090, Inkling-2-Mini at 1M: plain rounds -14% at 150k, -29% at 300k; DSpark's rounds of up to 8 rows -50% and
// -71%.  A context that fits whole keeps every position exact, however long (no copy).  --backend-opt strata_from=N,
// --kv-gpu N and --kv-method exact|strata choose their own switch.
constexpr int kMaxAutoSwitch = 131072;

// The context the switch sizes the copies at where the load may fit a shorter one than `ctx` (--ctx max, or no
// --ctx): the longest that `device` bytes of the GPU and `host` bytes of host memory hold with a K/V of kv_bytes and
// low-bit copies of copy_bytes a position, at most `ctx`; copies of positions no session will have would move the
// switch earlier for nothing.
int held_context(uint64_t device, uint64_t host, uint64_t kv_bytes, uint64_t copy_bytes, int ctx);

// A low-bit copy in host memory crosses the bus whole every round past the switch; a copy the backend keeps only for
// speed (flyx_memory_info::speed: the head's) saves a part of a round.  Whether `speed` bytes more room would keep
// fewer of budget.layout's copies in host memory, the layout placed again as account() placed it, and a copy's
// bytes a round at the full context (`copy_round`) are kCopyRoundFloor or more: more than the head's copies save.
// False where the layout hosts no copy, or the GPU's part or the copies' are the user's (tiers.gpu, tiers.copy_gpu).
constexpr uint64_t kCopyRoundFloor = 128ull << 20;
bool speed_frees_copies(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const Budget& budget,
                        uint64_t speed, uint64_t copy_round);

// Try to fit two sessions at the context and attention precision account() selected for one.
// The model and workspace are already charged to the ledger.
// With preserve_placement (sessions the engine decides, not --sessions), keep the single-session layout if the pair
// would spill more rows read before AUTO's switch (declined_pair_host_rows) or keep more layers' low-bit copies in host
// memory (declined_pair_copies): each is read over the bus every round, and a second full-context session only pays
// under two long conversations at once.
void fit_second_session(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers,
                        const ResourceLedger& ledger, Budget* budget, bool preserve_placement = false);

}  // namespace flyx::plan
