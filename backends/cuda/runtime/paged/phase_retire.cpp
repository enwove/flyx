// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What leaves the device in a phase switch, saved to host memory before its pages go (PhaseSwitch::Retirement), and the
// pool residents that take another place there (the relocations): copied on the device where the pool stays mapped,
// through host memory where it does not.
#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/phase_switch_parts.h"

#include <tuple>

namespace flyx::cuda::paged {

namespace {

using namespace phase_switch_detail;

void ensure_host_backing_list(ObjectTable& table, const HostBatch& batch, HostTier tier, VmmStats* stats) {
  if (batch.size() > 1) table.ensure_host_backing_batch(batch, tier, stats);
  else if (batch.size() == 1) table.ensure_host_backing_range(batch[0].first, 0, batch[0].second, tier, stats);
}

// Where [off, off + len) of object tid is on the device, its pages or the arena's high zone (null: nowhere).
const uint8_t* live_device_src(const ObjectTable& table, const TranslatedPlan& tp, int tid, size_t off, size_t len) {
  if (table.device_range_resident_or_bound(tid, off, len)) return table.current_device_ptr(tid, off, len);
  const auto hz_it = tp.prev_high_zone_single_copy.find(tid);
  if (hz_it != tp.prev_high_zone_single_copy.end() && off <= hz_it->second.bytes &&
      len <= hz_it->second.bytes - off && table.arena().ptr() &&
      hz_it->second.offset + off + len <= tp.prev_arena_mapped) {
    return table.arena().ptr() + hz_it->second.offset + off;
  }
  return nullptr;
}

// The pass's writes into the arena, by step: the carried buffers and first pulls at step 0, then each step's
// workspace, allocations, and pulls.
template <class ActiveFn>
std::vector<StepSpan> collect_arena_writes(const TranslatedPlan& tp, ActiveFn&& is_active_fn) {
  std::vector<StepSpan> writes;
  auto add_pieces = [&](const std::vector<StepPiece>& ps, int step) {
    for (const auto& p : ps) {
      if (p.bytes > 0 && p.arena_offset != kNoArenaOffset && is_active_fn(p.object)) {
        writes.push_back({p.arena_offset, p.arena_offset + p.bytes, step});
      }
    }
  };
  if (tp.carried_bytes > 0) writes.push_back({tp.arena_begin, tp.arena_begin + tp.carried_bytes, 0});
  add_pieces(tp.lists.pull_before_first, 0);
  for (size_t si = 0; si < tp.lists.steps.size(); ++si) {
    const auto& st = tp.lists.steps[si];
    if (tp.ws_active && st.has_workspace()) {
      writes.push_back({st.workspace_arena_offset, st.workspace_arena_offset + st.workspace_bytes, int(si)});
    }
    add_pieces(st.allocate, int(si));
    add_pieces(st.pull_for_next, int(si));
  }
  return writes;
}

// The objects the pass's steps stage from host memory.
TidFlags staged_objects(const StepLists& lists, size_t table_size) {
  TidFlags staged(table_size);
  auto add = [&](const std::vector<StepPiece>& pieces) {
    for (const StepPiece& p : pieces)
      if (p.bytes > 0 && p.object >= 0) staged.insert(p.object);
  };
  add(lists.stage_before_first);
  for (const auto& st : lists.steps) add(st.stage);
  return staged;
}

// Pack host backing in forward (layer, part, expert_first) order so StepExecutor's forward-layer pulls coalesce
// adjacent experts into large striped staging runs instead of fragmenting by reverse evict order.
void sort_forward_object_order(const ObjectTable& table, HostBatch& batch) {
  std::sort(batch.begin(), batch.end(), [&](const std::pair<int, size_t>& a, const std::pair<int, size_t>& b) {
    const auto& ra = table.get(a.first);
    const auto& rb = table.get(b.first);
    return std::tie(ra.owner_kind, ra.owner_index, ra.part, ra.expert_first, a.first) <
           std::tie(rb.owner_kind, rb.owner_index, rb.part, rb.expert_first, b.first);
  });
}

}  // namespace

class PhaseSwitch::Retirement {
 public:
  Retirement(PhaseSwitch& sw, ReservePlan& rp)
      : sw_(sw), rt_(sw.rt_), tp_(sw.tp_), table_(sw.rt_.table_), rp_(rp), tier_(table_.size(), HostTier::none) {}

  void run() {
    evict_during_pass();
    // The pinned memory the saves below may take: the ring of the coming pass and the transfer buffers are out of it.
    pinned_cap_ = sw_.host_pool_live_cap();
    back_weights();
    for (const StepPiece& old : rp_.retired_from_residency)
      if (!rp_.async_evict_flags.contains(old.object)) save(old);
    if (sw_.preserve_resident_kv_)
      for (const StepPiece& sp : rp_.to_retire) save_part(sp);
    if (any_async_) rt_.lanes().sync(kD2h);
  }

 private:
  // Evictions that run beside the prompt pass being published, by what decides their host tier.
  struct Evictions {
    std::vector<EvictClobber> pinned, pageable, flexible;  // flexible: pinned while there is room
    size_t pinned_bytes = 0;
  };
  // One object's save: `lo` to `hi` are its bytes on the device.
  struct Saving {
    int tid;
    HostTier tier;
    size_t lo, hi;
    bool at_once;    // a refused pinned request goes to pageable memory without a reclaim
    bool may_spill;  // it may go there at all
  };

  // Weights with their one copy in the pool that the pass overwrites (core's clobbers[]) leave while it runs: each from
  // the slot bytes it holds, in the order of the first step that writes there (evict_schedule.h).  Their host memory is
  // taken here, before anything is committed.
  void evict_during_pass();
  Evictions evictable_during_pass() const;
  size_t flexible_pinned_room(size_t pinned_bytes) const;
  void back_segments(const std::vector<EvictSegment>& segs);

  // The pool slot a wave of the in-place swaps (PoolSwaps) evicts `old` from; null: it is saved here.
  const PagedRuntime::PoolSlot* wave_slot(const StepPiece& old, const ObjectRecord& rec, HostTier tier) const;
  // Backs the retiring weights in one batch a tier, pinned while the cap holds them, the ones the pass pulls from there
  // first.  Each one's tier goes to tier_.
  void back_weights();
  void back_pinned(HostBatch pinned, size_t must, HostBatch& pageable);

  void save(const StepPiece& old);
  void save_part(const StepPiece& sp);
  void save_span(Saving& s, size_t lo, size_t hi);

  PhaseSwitch& sw_;
  PagedRuntime& rt_;
  const TranslatedPlan& tp_;
  ObjectTable& table_;
  ReservePlan& rp_;
  std::vector<HostTier> tier_;  // by table id, of the weights back_weights placed (none: the others)
  size_t pinned_cap_ = kNoCap;
  bool any_async_ = false;
};

PhaseSwitch::Retirement::Evictions PhaseSwitch::Retirement::evictable_during_pass() const {
  Evictions out;
  const TidFlags staged = staged_objects(tp_.lists, table_.size());
  const size_t preserved_end = std::min(tp_.prev_arena_mapped, tp_.arena_mapped_target);
  std::vector<SpanRange> next_slots;
  next_slots.reserve(tp_.pool_slots.size());
  for (const auto& slot : tp_.pool_slots) next_slots.push_back({slot.offset, slot.offset + slot.bytes});
  const SpanAnyIndex next_slot_index(next_slots);

  for (const StepPiece& old : rp_.retired_from_residency) {
    const int tid = old.object;
    if (old.offset != 0 || old.bytes == 0) continue;
    if (tp_.host_read_tids.count(tid) != 0 || tp_.clobbered_tids.count(tid) == 0) continue;
    const auto slot = tp_.prev_pool_by_tid.find(tid);
    if (slot == tp_.prev_pool_by_tid.end() || old.bytes > slot->second.bytes) continue;
    const size_t lo = slot->second.offset, hi = lo + old.bytes;
    if (hi > preserved_end || next_slot_index.any(lo, hi)) continue;
    const ObjectRecord& rec = table_.get(tid);
    if (!is_single_copy_weight(rec) || rec.has_host_backing()) continue;
    if (!live_device_src(table_, tp_, tid, 0, old.bytes)) continue;

    const bool must_be_pinned =
        rp_.is_streamed_pinned_retire(tid, rec) || (rp_.pulled_ranges(tid) != nullptr && !staged.contains(tid));
    const bool goes_pageable = rec.planned_host_tier == HostTier::pageable && !must_be_pinned;
    // During an exchange the promotions must free their pins before the retiring weights can borrow them. Only
    // independent pageable evictions can run ahead without spending those pins or forcing a new spill.
    if (rp_.has_pinned_promote && !goes_pageable) continue;
    if (goes_pageable) {
      out.pageable.push_back({tid, lo, old.bytes, 0, EvictTier::pageable});
    } else if (must_be_pinned) {
      out.pinned.push_back({tid, lo, old.bytes, 0, EvictTier::pinned});
      out.pinned_bytes += align_up_256(std::max<size_t>(rec.logical_bytes, old.bytes));
    } else {
      out.flexible.push_back({tid, lo, old.bytes});
    }
  }
  return out;
}

size_t PhaseSwitch::Retirement::flexible_pinned_room(size_t pinned_bytes) const {
  const size_t cap = sw_.host_pool_live_cap();  // the pass's stage ring and today's transfer buffers are out of it
  if (cap == kNoCap) return kNoCap;
  const size_t lent = rt_.active_host_lent_bytes(), idle = table_.host_arena(HostTier::pinned).free_bytes();
  const size_t ring_need =
      std::min(size_t(D2hRing::kSlots) * D2hRing::kSlotBytes - rt_.transfer_engine_.d2h_ring().bytes(),
               rt_.transfer_engine_.transient_headroom());
  const size_t pass_need = tp_.sim_host_peak + ring_need;
  const size_t room = cap > lent + pass_need ? cap - lent - pass_need + idle : sat_sub(idle, pass_need);
  return sat_sub(room, pinned_bytes);
}

void PhaseSwitch::Retirement::back_segments(const std::vector<EvictSegment>& segs) {
  auto& diag = rt_.last_load_diag_;
  HostBatch pinned, pageable;
  for (const EvictSegment& seg : segs) {
    const bool pin = seg.dst_tier == EvictTier::pinned;
    (pin ? diag.async_evict_pinned_count : diag.async_evict_pageable_count) += seg.items.size();
    (pin ? diag.async_evict_pinned_bytes : diag.async_evict_pageable_bytes) += seg.bytes;
    diag.async_evict_count += seg.items.size();
    diag.async_evict_bytes += seg.bytes;
    for (const EvictClobber& item : seg.items) {
      (pin ? pinned : pageable).emplace_back(item.object_id, item.slot_bytes);
      rp_.async_evict_flags.insert(item.object_id);
    }
  }
  diag.async_evict_segments = segs.size();
  sort_forward_object_order(table_, pinned);
  sort_forward_object_order(table_, pageable);
  try {
    if (!pinned.empty()) {
      retry_after_reclaim(
          [&] { ensure_host_backing_list(table_, pinned, HostTier::pinned, &rt_.load_vmm_stats_); },
          [&] { return sw_.reclaim_pinned_for_batch(pinned); });
    }
    ensure_host_backing_list(table_, pageable, HostTier::pageable, &rt_.load_vmm_stats_);
  } catch (...) {
    for (const HostBatch* batch : {&pinned, &pageable})
      for (const auto& item : *batch) ignore_errors([&] { table_.release_host_backing(item.first, nullptr); });
    throw;
  }
}

void PhaseSwitch::Retirement::evict_during_pass() {
  sw_.pending_async_evict_segments_.clear();
  if (rp_.phase != 0u || tp_.clobbered_tids.empty() || tp_.lists.steps.empty() || !rp_.can_use_arena_inplace) return;
  Evictions ev = evictable_during_pass();
  if (ev.pinned.empty() && ev.pageable.empty() && ev.flexible.empty()) return;

  const std::vector<StepSpan> writes = collect_arena_writes(tp_, [this](int tid) { return sw_.is_active(tid); });
  for (auto* group : {&ev.pinned, &ev.pageable, &ev.flexible})
    set_first_write_steps(group, writes, int(tp_.lists.steps.size()));
  if (!ev.flexible.empty()) (void)assign_evict_tiers(&ev.flexible, flexible_pinned_room(ev.pinned_bytes));

  std::vector<EvictClobber> all = std::move(ev.pinned);
  all.insert(all.end(), ev.pageable.begin(), ev.pageable.end());
  all.insert(all.end(), ev.flexible.begin(), ev.flexible.end());
  std::vector<EvictSegment> segs = build_evict_segments(all);
  back_segments(segs);
  sw_.pending_async_evict_segments_ = std::move(segs);
}

const PagedRuntime::PoolSlot* PhaseSwitch::Retirement::wave_slot(const StepPiece& old, const ObjectRecord& rec,
                                                                  HostTier tier) const {
  if (!rp_.can_use_arena_inplace || !rp_.has_pinned_promote || tier != HostTier::pinned || old.offset != 0 ||
      old.bytes == 0 || rec.has_host_backing()) {
    return nullptr;
  }
  const auto slot = tp_.prev_pool_by_tid.find(old.object);
  if (slot == tp_.prev_pool_by_tid.end() || old.bytes > slot->second.bytes) return nullptr;
  return live_device_src(table_, tp_, old.object, 0, old.bytes) ? &slot->second : nullptr;
}

void PhaseSwitch::Retirement::back_weights() {
  HostBatch pinned, pageable;
  size_t pinned_bytes = 0, must = 0;
  for (const bool pulled_pinned : {true, false}) {
    for (const StepPiece& old : rp_.retired_from_residency) {
      if (old.offset != 0 || old.bytes == 0 || rp_.async_evict_flags.contains(old.object)) continue;
      const ObjectRecord& rec = table_.get(old.object);
      if (!is_single_copy_weight(rec) || rec.has_host_backing()) continue;
      if (!live_device_src(table_, tp_, old.object, 0, old.bytes)) continue;
      if (rp_.is_streamed_pinned_retire(old.object, rec) != pulled_pinned) continue;
      HostTier tier = resolve_retire_host_tier(rec, tp_.host_read_tids.count(old.object) != 0);
      if (wave_slot(old, rec, tier)) continue;
      const size_t with = pinned_bytes + align_up_256(std::max<size_t>(rec.logical_bytes, old.bytes));
      if (tier == HostTier::pinned && rp_.may_spill(old.object, rec) && sw_.over_pinned_cap(with, pinned_cap_))
        tier = HostTier::pageable;
      if (tier == HostTier::pinned) {
        pinned.emplace_back(old.object, old.bytes);
        pinned_bytes = with;
      } else {
        pageable.emplace_back(old.object, old.bytes);
      }
      tier_[size_t(old.object)] = tier;
    }
    if (pulled_pinned && !rp_.has_stepc_pinned_release) must = pinned.size();
  }
  if (pinned.size() > 1) back_pinned(std::move(pinned), must, pageable);
  if (pageable.size() > 1) table_.ensure_host_backing_batch(pageable, HostTier::pageable, &rt_.load_vmm_stats_);
}

// Backs `pinned`; where the driver refuses, all but the first `must` go to `pageable`, and those too where it refuses
// them alone: pinned memory running out never fails a publish.
void PhaseSwitch::Retirement::back_pinned(HostBatch pinned, size_t must, HostBatch& pageable) {
  VmmStats* const stats = &rt_.load_vmm_stats_;
  if (pinned_after_reclaim([&] { table_.ensure_host_backing_batch(pinned, HostTier::pinned, stats); },
                           [&] {
                             (void)cudaGetLastError();
                             release_recreatable_pinned(rt_, stats, /*drop_stage_ring=*/true);
                             return true;
                           }))
    return;
  auto spill = [&](const std::pair<int, size_t>& item) {
    pageable.push_back(item);
    tier_[size_t(item.first)] = HostTier::pageable;
  };
  for (size_t i = must; i < pinned.size(); ++i) spill(pinned[i]);
  pinned.resize(must);
  if (pinned.empty() || pinned_after_reclaim([&] { ensure_host_backing_list(table_, pinned, HostTier::pinned, stats); },
                                             [&] { return sw_.reclaim_pinned_for_batch(pinned); }))
    return;
  rt_.note_pinned_oom();
  for (const auto& item : pinned) spill(item);
}

// Saves a resident the next plan keeps no pages for: a weight's one copy and, where they outlive the switch, K/V and
// state as a whole; of anything else persistent the ranges the coming pass pulls.
void PhaseSwitch::Retirement::save(const StepPiece& old) {
  const int tid = old.object;
  const ObjectRecord& rec = table_.get(tid);
  const bool weight = is_single_copy_weight(rec), state = is_persistent_kv_or_state(rec.kind);
  if (!rec.persistent && !weight) return;
  const bool to_host_read = tp_.host_read_tids.count(tid) != 0 && (state || weight);
  const bool whole = weight || (state && (sw_.preserve_resident_kv_ || to_host_read));
  const auto* const pulled = rp_.pulled_ranges(tid);
  if (!pulled && !whole) return;

  HostTier tier = tier_[size_t(tid)];
  if (tier == HostTier::none) tier = resolve_retire_host_tier(rec, to_host_read);
  const bool at_once = weight && rp_.may_spill(tid, rec);
  if (weight) {
    if (const auto* slot = wave_slot(old, rec, tier)) {
      rp_.wave_evict.push_back({tid, slot->offset, old.bytes});
      return;
    }
    if (at_once && tier == HostTier::pinned && !rec.has_host_backing() && sw_.over_pinned_cap(old.bytes, pinned_cap_))
      tier = HostTier::pageable;
  }
  Saving s{tid, tier, old.offset, old.offset + old.bytes, at_once, weight || is_kv_or_state_kind(rec.kind)};
  // K/V and state at fixed addresses hold whole granules: what a neighbour range left in them goes along.
  const size_t gran = rt_.dev_pool_.granule();
  if (!rec.is_pool_resident() && is_kv_or_state_kind(rec.kind) && gran > 0) {
    s.lo = s.lo / gran * gran;
    s.hi = std::min(rec.va_bytes, vmm::round_up(s.hi, gran));
  }
  if (whole) save_span(s, s.lo, s.hi);
  else for (const auto& [lo, hi] : *pulled) save_span(s, lo, hi);
  rt_.runtime_populated_.erase(tid);
}

// Saves a part of K/V or state that leaves while the rest of the object stays resident.
void PhaseSwitch::Retirement::save_part(const StepPiece& sp) {
  if (!rp_.next_res_tids.contains(sp.object) || sp.bytes == 0) return;
  const ObjectRecord& rec = table_.get(sp.object);
  if (!rec.persistent || !is_persistent_kv_or_state(rec.kind)) return;
  if (!table_.device_range_resident_or_bound(sp.object, sp.offset, sp.bytes)) return;
  Saving s{sp.object, resolve_retire_host_tier(rec, /*demoting_to_host_read=*/false), sp.offset, sp.offset + sp.bytes,
           /*at_once=*/false, /*may_spill=*/true};
  save_span(s, s.lo, s.hi);
}

// Queues what the device holds of [lo, hi) to host memory in s.tier, which becomes pageable where that is refused.
void PhaseSwitch::Retirement::save_span(Saving& s, size_t lo, size_t hi) {
  lo = std::max(lo, s.lo), hi = std::min(hi, s.hi);
  if (hi <= lo) return;
  const size_t len = hi - lo;
  const uint8_t* const src = live_device_src(table_, tp_, s.tid, lo, len);
  if (!src) return;
  VmmStats* const stats = &rt_.load_vmm_stats_;
  if (const ObjectRecord& rec = table_.get(s.tid); rec.has_host_backing() && rec.host_tier != s.tier) {
    const auto reclaim = [&] {
      if (s.tier != HostTier::pinned) return false;
      sw_.reclaim_pinned_for_prefill(len, /*post_commit=*/false, {s.tid});
      return true;
    };
    if (s.may_spill) s.tier = retier_or_spill(sw_.load_spill(), s.tid, s.tier, reclaim);
    else retry_after_reclaim([&] { table_.retier_host_backing(s.tid, s.tier, stats); }, reclaim);
  }
  const auto reclaim = [&] { return s.tier == HostTier::pinned && sw_.reclaim_pinned_in_prefill(len, s.tid); };
  if (s.at_once) s.tier = ensure_backing_immediate_spill(rt_, stats, s.tid, lo, len, s.tier);
  else if (s.may_spill) s.tier = ensure_backing_or_spill(sw_.load_spill(), s.tid, lo, len, s.tier, reclaim);
  else retry_after_reclaim([&] { table_.ensure_host_backing_range(s.tid, lo, len, s.tier, stats); }, reclaim);
  enqueue_d2h_save(rt_, s.tid, lo, len, src, &any_async_);
}

void PhaseSwitch::retire(ReservePlan& rp) {
  const phase_switch_detail::ScopedAddMs timer(rt_.last_load_diag_.retire_d2h_ms);
  Retirement(*this, rp).run();
  rt_.last_load_diag_.retire_count = rp.retired_from_residency.size();
}

void PhaseSwitch::plan_relocations(ReservePlan& rp) {
  using PoolSlot = PagedRuntime::PoolSlot;
  std::vector<PoolSlot> next_slots(tp_.pool_slots.empty() ? 0 : rt_.table_.size());  // by table id (tid < 0: none)
  for (const auto& slot : tp_.pool_slots) next_slots.at(size_t(slot.tid)) = slot;
  auto next_slot = [&](int tid) {
    return tid >= 0 && size_t(tid) < next_slots.size() && next_slots[size_t(tid)].tid >= 0 ? &next_slots[size_t(tid)]
                                                                                          : nullptr;
  };

  // A weight a pass streamed has no slot of the plan before, but the arena still holds the bytes its last step gave
  // back: they fill its slot once, as a resident held twice moves.  Where a cycle of moves drops it, its host copy
  // does.
  const auto returned = rt_.executor_.take_return_sources();
  if (rp.can_use_arena_inplace && rt_.has_plan() && rt_.plan_phase() == 0u && rp.phase == 1u && !tp_.weights_stay) {
    for (const auto& src : returned) {
      PoolSlot* const dst = next_slot(src.object);
      if (!dst || tp_.prev_pool_by_tid.count(src.object) || dst->bytes != src.bytes || dst->offset == src.offset ||
          src.offset > tp_.prev_arena_mapped || src.bytes > tp_.prev_arena_mapped - src.offset ||
          has_valid_pool_slot(src.object, dst->offset, dst->bytes))
        continue;
      const auto& rec = rt_.table_.get(src.object);
      if (!is_weight_object_kind(rec.kind) || rec.release_host_on_move || rec.logical_bytes != src.bytes ||
          !rec.host_range_valid(0, src.bytes))
        continue;
      rp.d2d_reloc.push_back({src.object, src.offset, dst->offset, src.bytes, false, true});
      dst->tid = -1;  // two live copies can be released on the same step, but only one can supply the slot
    }
  }

  // Every slot that moves within the pool is copied there on the device.  A weight held twice is copied only where all
  // of it is valid at its previous slot in the pool's mapped range; elsewhere, and where the relocation below finds its
  // destination taken and no free range to set it aside in, it is dropped and copied from host memory again.
  for (const auto& sp : tp_.resident) {
    const auto& rec = rt_.table_.get(sp.object);
    const bool state = rec.persistent && is_kv_or_state_kind(rec.kind), weight = is_weight_object_kind(rec.kind);
    if (!state && !weight) continue;
    const bool held_twice = weight && rec.has_host_copy();
    const auto prev = tp_.prev_pool_by_tid.find(sp.object);
    if (prev == tp_.prev_pool_by_tid.end() || prev->second.bytes == 0) continue;
    const PoolSlot* const next = next_slot(sp.object);
    if (next && next->offset == prev->second.offset && next->bytes >= prev->second.bytes) continue;

    const size_t len = std::min(sp.bytes, prev->second.bytes);
    if (rp.can_use_arena_inplace && next && next->bytes >= len && live_device_src(rt_.table_, tp_, sp.object, 0, len)) {
      if (held_twice && (len != sp.bytes || !has_valid_pool_slot(sp.object, prev->second.offset, len))) continue;
      rp.d2d_reloc.push_back({sp.object, prev->second.offset, next->offset, len, state, held_twice});
    } else if (!held_twice) {
      rp.relocated_persistent.push_back({sp.object, 0, len, 0});
    }
  }
}

void PhaseSwitch::save_relocated(const ReservePlan& rp) {
  if (rp.relocated_persistent.empty()) return;
  auto& diag = rt_.last_load_diag_;
  const ScopedAddMs timer(diag.reloc_d2h_ms);
  diag.reloc_count += rp.relocated_persistent.size();
  bool any_async = false;
  for (const auto& item : rp.relocated_persistent) {
    diag.reloc_bytes += item.bytes;
    const uint8_t* src = live_device_src(rt_.table_, tp_, item.object, 0, item.bytes);
    if (!src) continue;
    const auto& rec = rt_.table_.get(item.object);
    if (is_weight_object_kind(rec.kind) && !rec.has_host_backing()) {
      rt_.table_.ensure_host_backing_range(item.object, 0, item.bytes, HostTier::pageable, &rt_.load_vmm_stats_);
    } else {
      ensure_backing_or_spill(load_spill(), item.object, 0, item.bytes,
                              rec.has_host_backing() ? rec.host_tier : HostTier::pinned,
                              [&] { return reclaim_pinned_in_prefill(item.bytes, item.object); });
    }
    enqueue_d2h_save(rt_, item.object, 0, item.bytes, src, &any_async);
  }
  if (any_async) rt_.lanes().sync(kD2h);
}

void PhaseSwitch::restore_relocated(const ReservePlan& rp) {
  if (rp.relocated_persistent.empty()) return;
  bool any_async = false;
  for (const auto& item : rp.relocated_persistent) {
    if (!rt_.table_.device_range_resident_or_bound(item.object, 0, item.bytes)) continue;
    const auto& rec = rt_.table_.get(item.object);
    if (!rec.has_host_backing() || (is_weight_object_kind(rec.kind) && rec.release_host_on_move)) continue;
    if (rec.is_pool_resident()) wrote(rec.resident_pool_offset, item.bytes);
    enqueue_h2d_copy(rt_, item.object, 0, item.bytes, rec.host_ptr(), rec.host_tier, &any_async);
  }
  if (any_async) rt_.lanes().sync(kH2d);
  for (const auto& item : rp.relocated_persistent) {
    if (is_kv_or_state_kind(rt_.table_.get(item.object).kind)) rt_.table_.clear_host_valid(item.object);
  }
}

}  // namespace flyx::cuda::paged
