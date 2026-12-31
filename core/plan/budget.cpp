// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure device/host memory accounting formulas (no backend calls; backend placement lives in core/exec/budget.cpp).
#include "core/plan/budget.h"

#include <algorithm>
#include <cstdio>

#include "core/interfaces/memory_policy.h"
#include "core/os/os.h"

namespace flyx::plan {
namespace {
constexpr uint64_t kWddmMallocFloor = 768ull << 20;
constexpr uint64_t kWddmPiecesFloor = 256ull << 20;
constexpr uint64_t kPagedReserve = kWddmMallocFloor + (64ull << 20);
constexpr uint64_t kPrefillRemapPad = 128ull << 20;
constexpr uint64_t kDynamicHeadroom = 256ull << 20;  // steady_headroom_pad's dynamic part
constexpr uint64_t kReserveLeast = 384ull << 20;
// Off WDDM memory the device's share stops here: what the reserve absorbs on a Linux GPU (the driver's and the
// runtime's allocations past the ledger: graphs, module loads, pool rounding) does not grow with the card, so a fortieth
// of 80 to 192 GB (2 to 4.8 GB) kept that much of the card from every session.  1 GiB is the share of a 40 GiB card.
constexpr uint64_t kUnpagedReserveMost = 1ull << 30;
}  // namespace

uint64_t device_reserve(uint64_t total_vram, bool gpu_paged, uint64_t live_floor) {
  const uint64_t share = std::max<uint64_t>(kReserveLeast, total_vram / 40);
  if (!wddm_device_memory(gpu_paged, live_floor)) return std::min(share, kUnpagedReserveMost);
  return gpu_paged ? std::max(share, kPagedReserve) : share;
}

uint64_t effective_device_reserve(uint64_t total_vram, bool gpu_paged, int64_t override_bytes, uint64_t min_floor) {
  const uint64_t wanted =
      override_bytes >= 0 ? uint64_t(override_bytes) : device_reserve(total_vram, gpu_paged, min_floor);
  return std::max(wanted, min_floor);
}

bool wddm_device_memory(bool gpu_paged, uint64_t live_floor) { return gpu_paged || live_floor > 0; }

uint64_t session_room_device_reserve(uint64_t kept_reserve, bool wddm, bool asked) {
  return wddm ? std::max(kept_reserve, asked ? kWddmPiecesFloor : kWddmMallocFloor) : kept_reserve;
}

uint64_t steady_headroom_pad(uint64_t kept_reserve, bool wddm, bool asked) {
  const uint64_t floor_gap = session_room_device_reserve(kept_reserve, wddm, asked) - kept_reserve;
  // floor_gap already lifts kept_reserve to the 768 MiB WDDM floor on native Windows and WSL alike; keeping 512 MiB
  // on top of floor_gap double-counted 256 MiB of the old native-Windows bridge (256 MiB kPiecesFloor + 512 MiB =
  // 768 MiB). A uniform 256 MiB dynamic pad covers post-budget allocations (~70-140 MiB for pool rounding, gather
  // scratch, warm-up graphs, and retained prefill mappings) while leaving the full 768 MiB WDDM floor untouched.
  return floor_gap > UINT64_MAX - kDynamicHeadroom ? UINT64_MAX : floor_gap + kDynamicHeadroom;
}

int64_t device_budget_move(uint64_t solved, uint64_t live) {
  if (solved == 0 || live == 0) return 0;
  const uint64_t apart = live > solved ? live - solved : solved - live;
  if (apart <= kDynamicHeadroom || apart > uint64_t(INT64_MAX)) return 0;
  return live > solved ? int64_t(apart) : -int64_t(apart);
}

uint64_t prefill_workspace_growth(uint64_t requested, uint64_t released, bool wddm) {
  const uint64_t growth = requested - std::min(requested, released);
  // Remapping and compositor allocations can consume memory between the quote and workspace allocation.
  if (!wddm) return growth;
  return growth + std::min(UINT64_MAX - growth, kPrefillRemapPad);
}

uint64_t session_device_bill(const flyx_seq_size& size, bool manifest_ready) {
  return manifest_ready && size.unpaged_device > 0 ? size.unpaged_device : size.device;
}

uint64_t remaining_decode_pool_fragment_room(uint64_t frag_room, uint64_t live_paged_device,
                                             uint64_t decode_budget) {
  if (frag_room == 0 || decode_budget == 0 || live_paged_device <= decode_budget) return frag_room;
  const uint64_t used_past_budget = live_paged_device - decode_budget;
  return frag_room > used_past_budget ? frag_room - used_past_budget : 0;
}

uint64_t pending_session_bytes(int committed, int allocated, bool owner_taken, uint64_t first_bytes,
                               uint64_t additional_bytes) {
  const uint64_t sessions = uint64_t(std::max(1, committed));
  const uint64_t done = uint64_t(std::max(0, allocated));
  const uint64_t pending = sessions > done ? sessions - done : 0;
  if (!pending) return 0;
  const auto saturating_mul = [](uint64_t a, uint64_t b) {
    return b && a > UINT64_MAX / b ? UINT64_MAX : a * b;
  };
  if (owner_taken) return saturating_mul(pending, additional_bytes);
  const uint64_t rest = saturating_mul(pending - 1, additional_bytes);
  return first_bytes > UINT64_MAX - rest ? UINT64_MAX : first_bytes + rest;
}

SessionRoom session_room(const SessionRoomInputs& in) {
  SessionRoom r;
  if (in.total == 0) return r;
  r.known = true;
  r.room = in.free > in.reserve ? in.free - in.reserve : 0;
  // Nothing is allocated in `room` yet (live free already excludes allocated sessions): every committed session is
  // pending, the first at session_bill and each later at additional_session_bill (session_bill when not provided).
  r.need = pending_session_bytes(in.sessions, 0, false, in.session_bill,
                                   in.additional_session_bill.value_or(in.session_bill));
  r.shortfall = r.need > r.room ? r.need - r.room : 0;
  r.ledger_budget = std::max<uint64_t>(1, in.leased > UINT64_MAX - r.room ? UINT64_MAX : in.leased + r.room);
  return r;
}

GpuHeld held_of(const flyx_memory_info& mi) {
  GpuHeld h;
  h.total = mi.total;
  const uint64_t model = mi.weights + mi.workspace;
  if (mi.process > 0 && mi.process >= model && mi.total >= mi.free + mi.process) {
    h.runtime_known = true;
    h.runtime = mi.process - model;
    h.others = mi.total - mi.free - mi.process;
  } else if (mi.total > mi.free + model) {
    h.others = mi.total - mi.free - model;
  }
  return h;
}

std::string held_note(const GpuHeld& h) {
  if (!h.total || !h.others) return "";
  if (!h.runtime_known)
    return "other programs, the driver and flyx's own runtime hold " + gb(h.others) + " of its " + gb(h.total);
  return "other programs and the driver hold " + gb(h.others) + " of its " + gb(h.total) +
         (h.runtime ? ", flyx's own runtime " + gb(h.runtime) : "");
}

bool closable(const GpuHeld& h) {
  return h.others >= (h.runtime_known ? interfaces::kClosableOthersKnownBytes : interfaces::kClosableOthersUnknownBytes);
}

}  // namespace flyx::plan
