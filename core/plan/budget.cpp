// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure device/host memory accounting formulas (no backend calls; backend placement lives in core/exec/budget.cpp).
#include "core/plan/budget.h"

#include <algorithm>
#include <cstdio>
#include <limits>

#include "core/interfaces/memory_policy.h"
#include "core/os/os.h"
#include "flyx/kv_storage.h"

namespace flyx::plan {
namespace {
constexpr uint64_t kWddmMallocFloor = 768ull << 20;
constexpr uint64_t kPagedReserve = kWddmMallocFloor + (64ull << 20);
constexpr uint64_t kPrefillRemapPad = 128ull << 20;
}  // namespace

uint64_t device_reserve(uint64_t total_vram, bool gpu_paged) {
  const uint64_t base = std::max<uint64_t>(384ull << 20, total_vram / 40);
  return gpu_paged ? std::max(base, kPagedReserve) : base;
}

uint64_t effective_device_reserve(uint64_t total_vram, bool gpu_paged, int64_t override_bytes, uint64_t min_floor,
                                  uint64_t paid) {
  const uint64_t wanted = override_bytes >= 0 ? uint64_t(override_bytes) : device_reserve(total_vram, gpu_paged);
  return std::max(wanted - std::min(wanted, paid), min_floor);
}

int64_t signed_device_room(uint64_t free, uint64_t reserve) {
  constexpr uint64_t kMax = uint64_t(std::numeric_limits<int64_t>::max());
  return free >= reserve ? int64_t(std::min(free - reserve, kMax)) : -int64_t(std::min(reserve - free, kMax));
}

uint64_t steady_headroom_pad(uint64_t kept_reserve, bool gpu_paged, bool has_live_floor, bool decode_shape) {
  if (!gpu_paged && !has_live_floor) return 0;
  const uint64_t floor_gap = (gpu_paged && kept_reserve < kWddmMallocFloor) ? (kWddmMallocFloor - kept_reserve) : 0;
  const uint64_t dynamic_headroom = decode_shape ? (512ull << 20) : (256ull << 20);
  return floor_gap > UINT64_MAX - dynamic_headroom ? UINT64_MAX : floor_gap + dynamic_headroom;
}

uint64_t prefill_workspace_growth(uint64_t requested, uint64_t released, bool gpu_paged, bool has_live_floor) {
  const uint64_t growth = requested - std::min(requested, released);
  // Remapping and compositor allocations can consume memory between the quote and workspace allocation.
  if (!gpu_paged && !has_live_floor) return growth;
  return growth + std::min(UINT64_MAX - growth, kPrefillRemapPad);
}

uint64_t session_device_bill(const flyx_seq_size& size, bool manifest_ready) {
  return manifest_ready && size.unpaged_device > 0 ? size.unpaged_device : size.device;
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

uint64_t host_budget(const KvTiers& tiers, const os::HostMemory& mem) {
  if (tiers.ram >= 0) return uint64_t(tiers.ram);
  const uint64_t pinned =
      host_room_for(mem, tiers.reserved, tiers.ram_reserve, tiers.host_keep_profile, /*for_pinned=*/true);
  if (!tiers.pageable_host) return pinned;
  const uint64_t pageable =
      host_room_for(mem, tiers.reserved, tiers.ram_reserve, tiers.host_keep_profile, /*for_pinned=*/false);
  return std::min(pinned, pageable);
}

uint64_t host_budget(const KvTiers& tiers) {
  if (tiers.ram >= 0) return uint64_t(tiers.ram);
  return host_budget(tiers, os::host_memory());
}

uint64_t host_pageable_budget(const KvTiers& tiers, const os::HostMemory& mem) {
  if (tiers.ram >= 0) return uint64_t(tiers.ram);
  const uint64_t pinned =
      host_room_for(mem, tiers.reserved, tiers.ram_reserve, tiers.host_keep_profile, /*for_pinned=*/true);
  const uint64_t pageable =
      host_room_for(mem, tiers.reserved, tiers.ram_reserve, tiers.host_keep_profile, /*for_pinned=*/false);
  return std::min(pinned, pageable);
}

uint64_t host_pageable_budget(const KvTiers& tiers) {
  if (tiers.ram >= 0) return uint64_t(tiers.ram);
  return host_pageable_budget(tiers, os::host_memory());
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

std::string oom_fix_advice(bool has_others, bool has_drafter) {
  if (has_others) {
    return std::string("Close other apps") + (has_drafter ? ", disable speculative decoding" : "") +
           ", or use a smaller quantization.";
  }
  return has_drafter ? "Disable speculative decoding or use a smaller quantization." : "Use a smaller quantization.";
}

std::string ctx_limit_note(const Budget& b) {
  if (b.ctx_limit == CtxLimit::kHost && b.pinned_limited)
    return "the host memory the process may pin limits the context to " + std::to_string(b.layout.max_ctx) +
           " tokens: a longer one's session pins more than the pinned host memory budget leaves beside the offloaded "
           "weights (on Windows about half the RAM)" +
           (b.ctx_need_more ? " (" + gb(b.ctx_need_more) + " more of it needed for max context)" : "");
  if (b.ctx_limit == CtxLimit::kHost)
    return "host memory limits the context to " + std::to_string(b.layout.max_ctx) +
           " tokens: a longer one does not fit the " + gb(b.host_budget) +
           " of it that can be spared for K/V (--kv-ram GB gives more)" +
           (b.ctx_need_more ? " (" + gb(b.ctx_need_more) + " more RAM needed for max context)" : "");
  if (b.ctx_limit != CtxLimit::kGpu) return "";
  const std::string others = held_note(b.held);
  const std::string more =
      !b.ctx_need_more  ? ""
      : b.ctx_host_cap ? "; " + gb(b.ctx_need_more) + " more VRAM needed for " + std::to_string(b.ctx_host_cap) +
                             " tokens, the longest host memory holds"
                        : "; " + gb(b.ctx_need_more) + " more VRAM needed for max context";
  return "a longer context does not fit the GPU: the sessions have " + gb(b.sessions_room) +
         " of it after the weights" + (others.empty() ? "" : "; " + others) + more +
         (closable(b.held) ? " (closing other programs gives a longer context)" : "");
}

int copy_words(int head_dim, int bits) {
  if (bits < 2 || bits > 4 || head_dim <= 0) return 0;
  const int per = 16 / bits;
  auto words = [per](int pairs, int lanes) {
    const int own = pairs / per, left = pairs - own * per;
    const int share = left ? per / left : 1;
    return lanes * own + (left ? (lanes + share - 1) / share : 0);
  };
  return std::max(words(head_dim / 8, 4), words(head_dim / 16, 8));
}

namespace {

uint64_t layer_copy_bytes(const flyx_state& st, int bits) {
  const uint64_t words = uint64_t(copy_words(st.head_dim, bits));
  return uint64_t(st.n_kv) * (2 * words * sizeof(uint32_t) + 2 * 2 * sizeof(uint16_t));
}

}  // namespace

uint64_t copy_position_bytes(const flyx_model_desc& model, int bits) {
  if (bits < 2 || bits > 4) return 0;
  for (int i = 0; i < model.n_states; ++i) {
    const flyx_state& st = model.states[i];
    if (st.kind != FLYX_STATE_KV || st.draft || st.layers != 1 || st.window > 0 || st.n_kv <= 0 || st.head_dim <= 0)
      continue;
    // A cache of wider heads is never in tiers (kv_storage::tier_candidate), and only a cache in tiers has a copy.
    if (st.head_dim > kv_storage::kTierHeadDimMost) continue;
    return layer_copy_bytes(st, bits);
  }
  return 0;
}

int auto_kv_switch(const flyx_load_estimate& target, uint64_t device_room) {
  for (uint64_t held : {target.weights_bytes, target.min_runtime_bytes}) device_room -= std::min(device_room, held);
  const uint64_t row = target.target_kv_bytes_per_position + target.window_kv_bytes_per_position;
  return row ? int(std::min<uint64_t>(INT32_MAX, device_room / row)) : INT32_MAX;
}

}  // namespace flyx::plan
