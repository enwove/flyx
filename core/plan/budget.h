// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Device memory accounting for one engine: the budget, the leases of the
// weights and the kernels' workspace, and what one session will lease.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/host_keep.h"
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

// Minimum context length (and binary-search step granule) for fitted context / OOM reporting.
inline constexpr int kLeastCtx = 1024;

// A context shorter than the one wanted, where account() fitted it to memory: what a longer one did not fit in,
// the GPU or the host memory K/V may take.
enum class CtxLimit { kNone, kGpu, kHost };

// One immutable layout and its complete sequence bill, including future checkpoints and round graphs.
struct SessionPlan {
  flyx_seq_layout layout{};
  flyx_seq_size size{};
  uint64_t sizing_epoch = 0;  // a width change can alter the bill even if the original width comes back
};

// Project the loaded placement onto a shorter capacity; the device boundary, copy policy, precision and
// logical AUTO switch are fixed by the load. Fall back to the verified full layout if the projection differs.
SessionPlan plan_for_capacity(const flyx_backend_api* api, flyx_bmodel* bm, const SessionPlan& full, int capacity,
                              uint64_t device_room, uint64_t host_room, uint64_t host_pageable_room = UINT64_MAX);

struct Budget {
  Lease weights, workspace;
  uint64_t session_bytes = 0;  // one session's device memory at the engine's context
  uint64_t whole_bytes = 0;    // ... a session of the context asked for with every K/V position on the GPU
  uint64_t sessions_room = 0;  // of the budget after the weights and the workspace: what the sessions share
  uint64_t device_reserve = 0;  // effective device VRAM reserve held back outside the ledger
  GpuHeld held;
  CtxLimit ctx_limit = CtxLimit::kNone;
  uint64_t ctx_need_more = 0;  // extra bytes on ctx_limit's side needed to reach the wanted context (0: unknown/none)
  // Where host memory cannot hold the wanted context's part past the GPU: the longest it can (ctx_need_more is then the
  // GPU's shortfall for that one); 0: the wanted context, or none.
  int ctx_host_cap = 0;
  // Where a session's K/V caches go, the host memory that takes, and how much may be taken.
  flyx_seq_layout layout{0, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  uint64_t session_host_bytes = 0, host_budget = 0;
  // Ceiling for host bytes not allocated via cuMemCreate(HOST) (s.host - s.host_mapped: checkpoints, pageable K/V,
  // host Strata copies, SnapshotStore).  Default UINT64_MAX keeps direct test fixtures bounded by host_budget alone.
  uint64_t host_pageable_budget = UINT64_MAX;
  // Of session_host_bytes: what is mapped for the device only, in no process memory figure (flyx_seq_size.host_mapped).
  uint64_t session_host_mapped = 0;
  std::string tier_note;  // why K/V that did not fit (or past tiers.gpu) stayed on the GPU
  // FLYX_KV_AUTO placed with every position exact: its copy did not fit beside the K/V (why: copy_note).
  bool auto_exact = false;
  std::string copy_note;
  int declined_pair_host_rows = 0;  // exact host rows before AUTO's switch in a feasible but declined pair
  int declined_pair_copies = 0;     // low-bit copies more in host memory in a feasible but declined pair
  // FLYX_KV_AUTO: where layout.strata_from, the load's switch, came from (freeze_auto_switch); "" before it.
  std::string switch_note;
  // What the backend's preparation of its advice said (prepare_strata_advice; switch_measured: it was asked and
  // answered): where the switch came from (measured, a record of an earlier load's, the rule's) and its time.
  bool switch_measured = false;
  flyx_strata_report switch_report{};
  // True when account() returned false due to insufficient device memory (not a non-OOM backend error).
  bool oom = false;
  // Whether a session that pins more than the process may still pin (flyx_seq_size::pinned_short) is host memory short:
  // the load's placement (account) counts it, as no session of it could be made; a request's own placement
  // (place_in_room) does not, as the backend counts the pins of the session it replaces as held.
  bool pinned_counted = false;
  // ctx_limit is kHost because the next longer context's session pins more than the process may still pin, not for
  // the host memory's bytes (ctx_limit_note says which).
  bool pinned_limited = false;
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
  uint64_t vram_reserve_paid = 0;  // already charged to free memory, never subtracted from the backend's live floor
  int64_t ram_reserve = -1;
  int method = FLYX_KV_READ_ALL, method_arg = 0;  // how rounds read the K/V (flyx_seq_layout)
  bool gpu_paged = false;  // Windows pages the GPU's memory unseen (os::gpu_memory_paged, WSL2): reserve 832 MiB
  bool allow_auto_exact = true;  // a locked AUTO switch must survive placement and retries
  // The switch every layout placed from these tiers takes (flyx_seq_layout::strata_from): 0 the open's, as before
  // the load freezes one; then a literal position (freeze_auto_switch), the same in every placement tried.
  int strata_from = FLYX_STRATA_INHERIT;
  // Minimum prefill workspace to reserve even if a backend released prefill-only buffers (e.g. QSA staging) during
  // round calibration before account() ran.
  uint64_t min_workspace = 0;
  // Per-machine measured host reserve profile (core/plan/host_keep.h); used when ram < 0 and ram_reserve < 0.
  HostKeepProfile host_keep_profile;
  // True when host K/V or mandatory host checkpoints do not allocate via cuMemCreate(HOST) (CPU backend or --kv-ram 0
  // checkpoints): caps host_budget() by min(pinned, pageable) so idle driver-pool headroom is never granted to
  // allocations that cannot reuse it.  GPU backends with unmapped/pageable host K/V report host_mapped < host in
  // flyx_seq_size and are bounded by host_pageable_budget without core inspecting backend options.
  bool pageable_host = false;
};

// The host memory K/V may take: explicit tiers.ram, or pinnable host/cgroup availability less host_keep() (or
// tiers.ram_reserve) and tiers.reserved, scaled for measured pinning overhead (and capped by pageable availability
// when tiers.pageable_host is true).
uint64_t host_budget(const KvTiers& tiers, const os::HostMemory& mem);
uint64_t host_budget(const KvTiers& tiers);
// Ceiling for non-cuMemCreate(HOST) host allocations (cudaHostAlloc checkpoints/copies, malloc/pageable K/V,
// SnapshotStore): explicit tiers.ram, else min(pinned, pageable) host room.
uint64_t host_pageable_budget(const KvTiers& tiers, const os::HostMemory& mem);
uint64_t host_pageable_budget(const KvTiers& tiers);

// Device VRAM held back for the CUDA context, fragmentation, and desktop stability: max(384 MiB, total / 40), at least
// 832 MiB where Windows pages the GPU's memory out of the backend's sight (WSL2).
uint64_t device_reserve(uint64_t total_vram, bool gpu_paged);

// Apply any user override and subtract the reserve already charged to free memory, then enforce the backend floor.
uint64_t effective_device_reserve(uint64_t total_vram, bool gpu_paged, int64_t override_bytes,
                                  uint64_t min_floor = 0, uint64_t paid = 0);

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

// Rebill a wider prefill plan against the loaded weights and the already chosen layout.
bool refit_workspace(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, uint64_t sessions,
                     uint64_t host_room, ResourceLedger* ledger, Budget* out,
                     uint64_t host_pageable_room = UINT64_MAX);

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

// Compatibility AUTO switch at open, using the room the target alone leaves beside its weights and runtime.
int auto_kv_switch(const flyx_load_estimate& target, uint64_t device_room);

// Where account() would place budget.layout's session had the sessions `room` device bytes (the load's joint fit: a
// split with fewer resident experts; the plan chooser's candidates), with the same method and tiers, AUTO's switch
// the backend's advice for that placement; false where it does not fit there or in the host budget.
// `host_budget`: the host memory the session may take there (the load's, less what the split's offloaded weights take
// more). An explicit pageable budget is the room at the trial split, which may exceed the incumbent's. max_ctx: the
// session's context (0: the budget's); strata_from (not FLYX_STRATA_ADVISE): this switch instead
// of the advice, as a session moved between placements keeps the one its snapshot was taken under.
bool place_in_room(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const Budget& budget,
                   uint64_t room, uint64_t host_budget, flyx_seq_layout* layout, flyx_seq_size* size, int max_ctx = 0,
                   int32_t strata_from = FLYX_STRATA_ADVISE,
                   std::optional<uint64_t> host_pageable_budget = std::nullopt);

// A low-bit copy in host memory crosses the bus whole every round past the switch; a copy the backend keeps only for
// speed (flyx_memory_info::speed: the head's) saves a part of a round.  Whether `speed` bytes more room would keep
// fewer of budget.layout's copies in host memory, the layout placed again as account() placed it, and a copy's
// bytes a round at the full context (`copy_round`) are kCopyRoundFloor or more: more than the head's copies save.
// False where the layout hosts no copy, or the GPU's part or the copies' are the user's (tiers.gpu, tiers.copy_gpu).
constexpr uint64_t kCopyRoundFloor = 128ull << 20;
bool speed_frees_copies(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const Budget& budget,
                        uint64_t speed, uint64_t copy_round);

// FLYX_KV_AUTO's switch for the load: one position, frozen in budget->layout.strata_from (and tiers->strata_from, for
// the placements tried after it) before any session or second session, so that every session of the load, plain,
// drafted, short or restored, reads the same rows exactly.  account() placed the session with the switch the open
// set (the engine's compatibility estimate): that placement is kept where the user set the GPU's part (tiers.gpu) or
// no K/V may go to host memory, and where it is wholly exact on the GPU unless the backend measures.  Else the
// session's placement with the copy (any switch before the context) is asked of the backend: with `measure` (the
// load's rounds) and a backend that measures, prepare_strata_advice first, once (budget->switch_report says what it
// did); then FLYX_STRATA_ADVISE, which recommends a switch for it.  That switch is placed as a fixed position, and the
// backend asked again for the placement it gave: the same answer is the switch.  Another answer is placed once more;
// a second miss, or a placement that does not fit the budget, keeps account()'s.  A session wholly exact on the GPU
// takes the copy only where the recommended switch is before its end, the copies cost none of its positions on the
// GPU, and, with `ledger` and a `session_limit` that seats a second session (0: the engine decides, 2: asked for),
// the pair fit_second_session would seat does no worse than the exact session's (seated if that one is, as many of
// its positions on the GPU, no more of its bytes in host memory).  A placement other than the one the backend
// prepared its advice for is frozen with the backend told to forget the measurements (budget->switch_report then
// says the switch is not theirs).  Only placements are tried: no lease moves.
void freeze_auto_switch(const flyx_backend_api* api, flyx_bmodel* bm, KvTiers* tiers, Budget* budget,
                        const flyx_strata_request* measure = nullptr, const ResourceLedger* ledger = nullptr,
                        int session_limit = 1);

// Where account() would place budget.layout's session had the sessions `room` device bytes (the plan chooser's
// candidates: another cold-expert path's weights, the drafter's memory given back, a wider prompt pass's workspace),
// with the same context, method and tiers; false where it does not fit there or in the host budget.
bool place_in_room(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const Budget& budget,
                   uint64_t room, flyx_seq_layout* layout, flyx_seq_size* size);

// Try to fit two sessions at the context, attention precision and switch account() and freeze_auto_switch selected
// for one.  The model and workspace are already charged to the ledger.  With preserve_placement (sessions the
// engine decides, not --sessions), keep the single-session layout if the pair would read more positions before AUTO's
// switch past its GPU part, over the bus (declined_pair_host_rows), or keep more layers' low-bit copies in host
// memory (declined_pair_copies): each crosses the bus every round, and a second full-context session only pays under
// two long conversations at once.
// A switch measured for the one session's placement (budget->switch_report) is kept only for a pair placed as it
// is; a pair placed otherwise takes the backend's switch for that placement without the measurements (the backend
// told to forget them), placed again at it, and the report says so.
void fit_second_session(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers,
                        const ResourceLedger& ledger, Budget* budget, bool preserve_placement = false);

}  // namespace flyx::plan
