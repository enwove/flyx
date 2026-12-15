// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure device/host memory accounting types and formulas (no backend calls; backend placement lives in core/exec/budget.h).
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "core/plan/host_keep.h"
#include "core/resources/ledger.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

struct GpuHeld {
  uint64_t total = 0;  // the GPU's memory (0: the backend reports none)
  uint64_t others = 0, runtime = 0;
  bool runtime_known = false;
};

inline constexpr int kLeastCtx = 1024;

enum class CtxLimit { kNone, kGpu, kHost };

struct SessionPlan {
  flyx_seq_layout layout{};
  flyx_seq_size size{};
  uint64_t sizing_epoch = 0;  // a width change can alter the bill even if the original width comes back
};

struct Budget {
  Lease weights, workspace;
  uint64_t session_bytes = 0;
  uint64_t whole_bytes = 0;
  uint64_t sessions_room = 0;
  uint64_t device_reserve = 0;
  GpuHeld held;
  CtxLimit ctx_limit = CtxLimit::kNone;
  uint64_t ctx_need_more = 0;
  int ctx_host_cap = 0;
  flyx_seq_layout layout{0, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  uint64_t session_host_bytes = 0, host_budget = 0;
  uint64_t host_pageable_budget = UINT64_MAX;
  uint64_t session_host_mapped = 0;
  std::string tier_note;
  bool auto_exact = false;
  std::string copy_note;
  int declined_pair_host_rows = 0;
  int declined_pair_copies = 0;
  std::string switch_note;
  bool oom = false;
  bool pinned_counted = false;
  bool pinned_limited = false;
};

struct KvTiers {
  int gpu = -1;
  int64_t ram = -1;
  int copy_gpu = -1;
  uint64_t reserved = 0;
  int64_t vram_reserve = -1;
  uint64_t min_vram_reserve = 0;
  uint64_t vram_reserve_paid = 0;
  int64_t ram_reserve = -1;
  int method = FLYX_KV_READ_ALL, method_arg = 0;
  bool gpu_paged = false;
  bool allow_auto_exact = true;
  int strata_from = FLYX_STRATA_INHERIT;
  uint64_t min_workspace = 0;
  HostKeepProfile host_keep_profile;
  bool pageable_host = false;
};

uint64_t host_budget(const KvTiers& tiers, const os::HostMemory& mem);
uint64_t host_budget(const KvTiers& tiers);
uint64_t host_pageable_budget(const KvTiers& tiers, const os::HostMemory& mem);
uint64_t host_pageable_budget(const KvTiers& tiers);

uint64_t device_reserve(uint64_t total_vram, bool gpu_paged);
uint64_t effective_device_reserve(uint64_t total_vram, bool gpu_paged, int64_t override_bytes,
                                  uint64_t min_floor = 0, uint64_t paid = 0);
// Device bytes a new allocation may take now: free memory less the live reserve. Negative where the reserve exceeds
// free memory (an overcommitted system budget, or a reserve larger than what is free): a residency change must
// release that many backed bytes before any of its releases is room, as each released byte adds one to free memory.
int64_t signed_device_room(uint64_t free, uint64_t reserve);

// Steady-state headroom kept beside the pending sessions, as a gap over what the reserve already keeps. The dynamic
// part (512 MiB for a decode shape, 256 MiB for a prefill shape) covers the allocations between a budget and the next
// session/graph allocation (gather scratch, CUDA graphs, retained prefill mappings, a session's arena), which the
// reserve's source (--vram-reserve or automatic) does not change and which happen on every platform: a headless
// Linux GPU without it let the load's decode walk fill its budget exactly, and the tail session-room check then
// refused the load. On paged/WDDM GPU memory cudaMalloc also enforces a 768 MiB floor on every allocation while the
// reported reserve floor can be the 256 MiB VMM pieces floor, so only what `kept_reserve` lacks of that floor is added
// there. Saturates, never wraps. The reserve itself stays the larger of --vram-reserve and the device floor
// (effective_device_reserve): this pad is priced beside the sessions, never inside that bound.
uint64_t steady_headroom_pad(uint64_t kept_reserve, bool gpu_paged, bool decode_shape);

// Additional device room for a new prefill plan, after releasing the previous temporary workspace.
// A plan already live in device memory needs no reservation, including the remapping pad.
uint64_t prefill_workspace_growth(uint64_t requested, uint64_t released, bool gpu_paged, bool has_live_floor);

// The device bytes one session leases (Engine::reserve_session): once the unified resource manifest is published, a
// sequence whose K/V lives in PagedRuntime's pool takes only what it allocates outside that pool (unpaged_device,
// ABI 106); before, or where the backend reports no such part, its whole device bill.
uint64_t session_device_bill(const flyx_seq_size& size, bool manifest_ready);

// Saturating bytes still pending for `committed` sessions, reusable per tier (device, pinned, host) with that tier's
// `first_bytes` and `additional_bytes`: only the first session can be paged, a later one may cost far more than the
// first.  With N = max(1, committed) and pending r = max(0, N - max(0, allocated)): r == 0 pays 0, `owner_taken`
// pays r * additional_bytes, otherwise first_bytes + (r - 1) * additional_bytes.  `allocated` counts only sessions
// already reflected in the caller's live free figure (for the device, live.free): a session merely leased or in
// flight is not in that figure, stays pending, and must not be passed as allocated.  Saturates, never wraps.
uint64_t pending_session_bytes(int committed, int allocated, bool owner_taken, uint64_t first_bytes,
                               uint64_t additional_bytes);

// The device room a load leaves its committed sessions, from one live memory report read after the load's last device
// growth.  `free` already excludes all that holds the device then (the model's weights and workspace, the runtime and
// its warm-up graphs, the paged pool, other programs): nothing is taken from it again, and bytes held or reclaimable
// count only once released, when they are in `free`.  It binds that report only: memory another program takes later
// is the allocator's to refuse.
struct SessionRoomInputs {
  uint64_t total = 0;         // the device's memory (0: unknown, no device budget: nothing binds)
  uint64_t free = 0;          // free now
  uint64_t reserve = 0;       // kept free: --vram-reserve and the live floor as one bound (their larger, never a sum)
  uint64_t leased = 0;        // what the device ledger leases now (the model's weights and workspace)
  uint64_t session_bill = 0;  // one session's device bytes (session_device_bill)
  int sessions = 1;           // the sessions the load committed (below 1: one)
  std::optional<uint64_t> additional_session_bill;  // each session after the first (only the first can be paged, so
                                                    // Bn may far exceed B1); nullopt: session_bill for all, as before.
                                                    // An explicit 0 is a real price, not "not provided".
};
struct SessionRoom {
  bool known = false;          // the device reported its memory
  uint64_t room = 0;           // free less the reserve (0 where the reserve exceeds free)
  uint64_t need = 0;           // the committed sessions' device bytes
  uint64_t shortfall = 0;      // what need lacks of room (0: they fit, or nothing is known)
  uint64_t ledger_budget = 0;  // leased + room: a ledger budget whose available() is `room` (0 only where unknown:
                               // a known room of nothing beside no lease is 1 byte, as a ledger budget of 0 grants all)
  bool fits() const { return shortfall == 0; }
};
SessionRoom session_room(const SessionRoomInputs& in);

GpuHeld held_of(const flyx_memory_info& mi);
std::string held_note(const GpuHeld& h);
bool closable(const GpuHeld& h);
std::string oom_fix_advice(bool has_others, bool has_drafter);
std::string ctx_limit_note(const Budget& b);

int copy_words(int head_dim, int bits);
uint64_t copy_position_bytes(const flyx_model_desc& model, int bits);
int auto_kv_switch(const flyx_load_estimate& target, uint64_t device_room);

}  // namespace flyx::plan
