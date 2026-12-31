// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure device/host memory accounting types and formulas (no backend calls; backend placement lives in core/exec/budget.h).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "core/plan/host_keep.h"
#include "core/resources/ledger.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

struct GpuHeld {
  uint64_t total = 0;  // the GPU's memory (0: the backend reports none)
  uint64_t others = 0, runtime = 0;
  bool runtime_known = false;
};

enum class CtxLimit { kNone, kGpu, kHost };

// Whether a context fits the memory there is for it.  Short of memory, a shorter one may fit; where it could not be
// sized (an unknown size, an invalid manifest, a backend error) no other context is tried.
struct ContextFit {
  enum class State { fits, short_of_memory, unknown };
  State state = State::fits;
  CtxLimit limit = CtxLimit::kNone;  // short_of_memory: whose
  std::string why;                   // of either refusal

  bool fits() const { return state == State::fits; }
  static ContextFit unsized(std::string why) { return {State::unknown, CtxLimit::kNone, std::move(why)}; }
  static ContextFit shortage(CtxLimit limit, std::string why) {
    return {State::short_of_memory, limit, std::move(why)};
  }
  static ContextFit shortage(CtxLimit limit, const char* resource, uint64_t need, uint64_t room) {
    return shortage(limit, std::string(resource) + " requires " + std::to_string(need) + " bytes, only " +
                               std::to_string(room) + " available");
  }
};

struct SessionPlan {
  flyx_seq_layout layout{};
  flyx_seq_size size{};
  uint64_t sizing_epoch = 0;  // a width change can alter the bill even if the original width comes back
};

struct Budget {
  Lease weights, workspace;
  uint64_t session_bytes = 0;
  uint64_t sessions_room = 0;
  uint64_t device_reserve = 0;
  uint64_t paged_device = 0;
  GpuHeld held;
  CtxLimit ctx_limit = CtxLimit::kNone;
  flyx_seq_layout layout{0, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  uint64_t session_host_bytes = 0, host_budget = 0;
  uint64_t session_host_mapped = 0;
};

// The automatic reserve (--vram-reserve auto): a fortieth of the device's memory, at least 384 MiB.  On WDDM memory
// (wddm_device_memory: gpu_paged, or a live allocator floor) it has no ceiling and under WSL2 is at least 832 MiB; on
// a Linux GPU (neither) at most 1 GiB, which every card of 40 GiB or more keeps.  `live_floor`: the backend's floor
// (flyx_memory_info::reserve_floor, the probe's flyx_device_info one), 0 where it reports none.
uint64_t device_reserve(uint64_t total_vram, bool gpu_paged, uint64_t live_floor = 0);
// The reserve kept: --vram-reserve's bytes (override_bytes >= 0) or device_reserve's, and at least min_floor, the
// backend's live floor (which device_reserve reads too, as the mark of native WDDM memory).
uint64_t effective_device_reserve(uint64_t total_vram, bool gpu_paged, int64_t override_bytes,
                                  uint64_t min_floor = 0);
// Whether the device's memory is Windows' WDDM: under WSL2 (gpu_paged: os::gpu_memory_paged) or natively, where the
// backend reports a live allocator floor (flyx_memory_info::reserve_floor, the probe's flyx_device_info one) and
// gpu_paged is false.  Both page an allocation past the floor to host memory instead of refusing it, so every session
// budget below keeps the same floor on both; a Linux GPU has neither (no live floor, not paged).  `live_floor` is the
// larger of the live and the probe's floor, as the reserve takes them.
bool wddm_device_memory(bool gpu_paged, uint64_t live_floor);

// The device bytes session-room accounting (the load's tail check and the session ledger budget) keeps free: on WDDM
// memory at least the 768 MiB single-allocation floor (cudaMalloc's under WSL2, device_room's kPagedFloor natively),
// so sessions nobody budgeted cannot take the floor steady_headroom_pad keeps; elsewhere the kept reserve unchanged.
// One bound, never a sum: an explicit --vram-reserve or a live (DXGI) floor above 768 MiB is kept as it is.  `asked`:
// the reserve is an explicit --vram-reserve, kept as given down to the 256 MiB that memory mapped in small pieces needs
// free there (device_room's kPiecesFloor): what the sessions and the pools allocate beside a load is made of them.
uint64_t session_room_device_reserve(uint64_t kept_reserve, bool wddm, bool asked = false);

// Steady-state headroom kept beside the pending sessions, as a gap over what the reserve already keeps: what
// session_room_device_reserve adds to `kept_reserve` (the WDDM floor gap), plus a 256 MiB dynamic part for the
// allocations between a budget and the next session/graph allocation (gather scratch, CUDA graphs, retained prefill
// mappings, pool rounding), which no reserve source removes and which happen on every platform: a headless Linux GPU
// without it let the load's decode walk fill its budget exactly, and the tail session-room check then refused the
// load.  Invariant (session_room_test): kept_reserve + pad == session_room_device_reserve(kept_reserve, wddm, asked) +
// 256 MiB, so the steady plan always keeps what the session room keeps, on native Windows and WSL alike.  Saturates,
// never wraps.
uint64_t steady_headroom_pad(uint64_t kept_reserve, bool wddm, bool asked = false);

// How far the device budget the decode layouts are solved on (`solved`) is to move for the device's memory as it is:
// `live`, the same budget off the free memory read now.  Within the pad's dynamic part, which flyx's own allocations
// take and give back, not at all; past it other programs took memory or gave some back, and the budget moves by the
// whole difference.  0 as well where either budget is unknown (0).
int64_t device_budget_move(uint64_t solved, uint64_t live);

// Additional device room for a new prefill plan, after releasing the previous temporary workspace.
// A plan already live in device memory needs no reservation, including the remapping pad (WDDM memory only:
// wddm_device_memory).
uint64_t prefill_workspace_growth(uint64_t requested, uint64_t released, bool wddm);

// The device bytes one session leases (Engine::reserve_session): once the unified resource manifest is published, a
// sequence whose K/V lives in PagedRuntime's pool takes only what it allocates outside that pool (unpaged_device,
// ABI 106); before, or where the backend reports no such part, its whole device bill.
uint64_t session_device_bill(const flyx_seq_size& size, bool manifest_ready);

// Unspent decode pool fragmentation room the pool may still grow into past `live_paged_device`.
// Bytes `live_paged_device` already holds past `decode_budget` have already reduced `live.free`.
uint64_t remaining_decode_pool_fragment_room(uint64_t frag_room, uint64_t live_paged_device,
                                             uint64_t decode_budget);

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

}  // namespace flyx::plan
