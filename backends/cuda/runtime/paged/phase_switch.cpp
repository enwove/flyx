// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/phase_switch.h"
#include "backends/cuda/runtime/checked_size.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/flat_key_set.h"
#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/paged_home.h"
#include "backends/cuda/runtime/paged/span_overlap.h"
#include "backends/cuda/runtime/paged/transfer_schedule.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "backends/cuda/runtime/working_set.h"

#include <algorithm>
#include <deque>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

namespace {

bool host_ram_pressure_high(size_t active_pageable_bytes) noexcept {
  const ProcessMemorySample pm = sample_process_memory();
  if (pm.total_phys_bytes > 0) {
    const size_t quarter = size_t(pm.total_phys_bytes) / 4u;
    return size_t(pm.avail_phys_bytes) < quarter || active_pageable_bytes > quarter;
  }
  return active_pageable_bytes > (size_t(8) << 30);
}

// Host work an in-place swap batch makes possible once its copies completed (CopyLaneHazards defers it).
struct SwapHostWork {
  enum class Kind : uint8_t { publish_evicted, release_promoted };
  Kind kind = Kind::publish_evicted;
  int tid = -1;
  size_t bytes = 0;
};

// The in-place swap's two copy lanes (h2d: promotions, relocations, bounces; d2h: evictions): one event per closed
// batch, a cross-lane event wait only before a batch that conflicts with a pending one, and each batch's host work
// run once its event completed, instead of draining both streams after every wave.
class SwapLanes {
 public:
  using Hazards = CopyLaneHazards<SwapHostWork>;

  SwapLanes(cudaStream_t h2d, cudaStream_t d2h) : streams_{h2d, d2h} {}

  cudaStream_t stream(CopyLane lane) const { return streams_[size_t(lane)]; }
  int issued(CopyLane lane) const { return hazards_.issued(lane); }
  int deferred_through(CopyLane lane, int seq) const { return hazards_.deferred_through(lane, seq); }

  // Before queueing copies touching `accesses` on `lane`.
  void order(CopyLane lane, const std::vector<ArenaAccess>& accesses) {
    const int seq = hazards_.require(lane, accesses);
    if (seq > 0) CK(cudaStreamWaitEvent(stream(lane), event_of(other_lane(lane), seq), 0));
  }

  // After queueing them: the batch's ticket, its event recorded behind them.
  LaneTicket close(CopyLane lane, const std::vector<ArenaAccess>& accesses) {
    CudaEvent ev = take_event(lane);
    CK(cudaEventRecord(ev, stream(lane)));
    const LaneTicket t = hazards_.close(lane, accesses);
    events_[size_t(lane)].emplace_back(t.seq, std::move(ev));
    return t;
  }

  void defer(LaneTicket t, SwapHostWork work) {
    if (!hazards_.defer(t, work)) throw std::logic_error("paged PhaseSwitch: swap work deferred to a retired batch");
  }

  // Retires the batches whose events already completed, without blocking.
  template <class Run>
  void poll(Run&& run) {
    for (const CopyLane lane : {CopyLane::h2d, CopyLane::d2h}) {
      int last = 0;
      for (const auto& [seq, ev] : events_[size_t(lane)]) {
        const cudaError_t q = cudaEventQuery(ev);
        if (q == cudaErrorNotReady) break;
        CK(q);
        last = seq;
      }
      retire(lane, last, run);
    }
  }

  // Blocks until batch `seq` of `lane` completed (no wait for the lane's later batches), then retires through it.
  template <class Run>
  void wait(CopyLane lane, int seq, Run&& run) {
    if (seq <= hazards_.completed(lane)) return;
    CK(cudaEventSynchronize(event_of(lane, seq)));
    retire(lane, seq, run);
  }

  // Drains `lane`'s stream (a bounce buffer or host staging is reused next) and retires all its batches.
  template <class Run>
  void sync(CopyLane lane, Run&& run) {
    CK(cudaStreamSynchronize(stream(lane)));
    retire(lane, hazards_.issued(lane), run);
  }

  template <class Run>
  void settle(Run&& run) {
    sync(CopyLane::h2d, run);
    sync(CopyLane::d2h, run);
  }

  // After a failure, with both streams drained: runs the work of the batches whose events report success and drops
  // the rest (a batch whose copies did not verifiably finish publishes nothing).  Never throws.
  template <class Run>
  void recover(Run&& run) noexcept {
    for (const CopyLane lane : {CopyLane::h2d, CopyLane::d2h}) {
      int last = 0;
      for (const auto& [seq, ev] : events_[size_t(lane)]) {
        if (cudaEventQuery(ev) != cudaSuccess) break;
        last = seq;
      }
      try {
        for (SwapHostWork& w : hazards_.complete(hazards_.ticket(lane, last))) {
          try {
            run(w);
          } catch (...) {
          }
        }
      } catch (...) {
      }
    }
    (void)cudaGetLastError();
    try {
      (void)hazards_.reset();
    } catch (...) {
    }
  }

 private:
  CudaEvent take_event(CopyLane lane) {
    auto& free_events = free_[size_t(lane)];
    if (!free_events.empty()) {
      CudaEvent ev(std::move(free_events.back()));
      free_events.pop_back();
      return ev;
    }
    CudaEvent ev;
    ev.create();
    return ev;
  }

  cudaEvent_t event_of(CopyLane lane, int seq) const {
    for (const auto& [s, ev] : events_[size_t(lane)]) {
      if (s == seq) return ev;
    }
    throw std::logic_error("paged PhaseSwitch: no event for a pending swap batch");
  }

  template <class Run>
  void retire(CopyLane lane, int seq, Run& run) {
    if (seq <= hazards_.completed(lane)) return;
    auto& events = events_[size_t(lane)];
    while (!events.empty() && events.front().first <= seq) {
      free_[size_t(lane)].push_back(std::move(events.front().second));
      events.pop_front();
    }
    for (SwapHostWork& w : hazards_.complete(hazards_.ticket(lane, seq))) run(w);
  }

  cudaStream_t streams_[2];
  Hazards hazards_;
  std::deque<std::pair<int, CudaEvent>> events_[2];
  std::vector<CudaEvent> free_[2];
};

}  // namespace

void preserve_and_release_direct_holds(PagedRuntime& rt, bool preserve_resident_kv) {
  if (preserve_resident_kv && !rt.direct_holds_.empty()) {
    cudaStream_t save_st = nullptr;
    try {
      for (const PagedObjectRange& held : paged_direct_ranges(rt.direct_held_end_, rt.direct_span_held_end_)) {
        const int tid = held.object;
        const ObjectRecord& rec = rt.table_.get(tid);
        if (!rec.persistent || !rec.device_ptr()) continue;
        if (rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::recurrent_state) continue;
        const size_t lo = held.lo, hi = std::min(held.hi, rec.va_bytes);
        if (hi <= lo || !rec.device_range_mapped(lo, hi - lo)) continue;
        const size_t len = hi - lo;
        const HostTier save_tier = rec.has_host_backing() ? rec.host_tier : HostTier::pinned;
        try {
          rt.table_.ensure_host_backing_range(tid, lo, len, save_tier, &rt.load_vmm_stats_);
        } catch (const OutOfHostMemory&) {
          if (save_tier != HostTier::pinned) throw;
          rt.reclaim_emergency_pinned_memory(len + (size_t(128) << 20));
          try {
            rt.table_.ensure_host_backing_range(tid, lo, len, HostTier::pinned, &rt.load_vmm_stats_);
          } catch (const OutOfHostMemory&) {
            (void)cudaGetLastError();
            if (rt.table_.get(tid).has_host_backing() && rt.table_.get(tid).host_tier != HostTier::pageable) {
              rt.table_.retier_host_backing(tid, HostTier::pageable, &rt.load_vmm_stats_);
            }
            rt.table_.ensure_host_backing_range(tid, lo, len, HostTier::pageable, &rt.load_vmm_stats_);
          }
        }
        if (!save_st) CK(cudaStreamCreateWithFlags(&save_st, cudaStreamNonBlocking));
        const auto& saved_rec = rt.table_.get(tid);
        copy_d2h_host_aware(rt.transfer_engine_, saved_rec.host_ptr() + lo, saved_rec.host_tier,
                            rec.device_ptr() + lo, len, save_st);
        rt.table_.add_host_valid_range(tid, lo, len);
      }
      if (save_st) {
        CK(cudaStreamSynchronize(save_st));
        CK(cudaStreamDestroy(save_st));
      }
    } catch (...) {
      if (save_st) (void)cudaStreamDestroy(save_st);
      throw;
    }
  }
  rt.release_direct_kv_holds();
}

void clear_active_plan(PagedRuntime& rt) {
  rt.retire_resident_holds();
  rt.last_decode_resident_holds_.clear();
  rt.host_read_tids_.clear();
  rt.kv_draft_epoch_.clear();
  rt.session_resident_tids_.clear();
  rt.first_pack_candidates_.clear();
  rt.first_pack_planned_slots_.clear();
  rt.first_pack_pool_tids_.clear();
  rt.dual_copy_host_tids_.clear();
  rt.load_arena_bytes_ = 0;
  rt.decode_resident_specs_.clear();
  rt.decode_resident_tids_.clear();
  rt.decode_pool_layout_.clear();
  rt.decode_pool_end_bytes_ = 0;
  rt.prefill_pool_end_bytes_ = 0;
  rt.prefill_arena_end_bytes_ = 0;
  rt.carried_prefill_bytes_ = 0;
  rt.pool_valid_va_base_ = 0;
  rt.clear_pool_valid_contents();
  rt.last_promoted_tids_.clear();
  rt.runtime_populated_.clear();
  rt.shared_phase_pool_enabled_ = false;
  rt.has_seen_phase2_ = false;
  rt.table_.free_transient_host_spans();
  (void)rt.table_.trim_host_span_pool(HostTier::pinned, 0, nullptr);
  (void)rt.table_.trim_host_span_pool(HostTier::pageable, 0);
  rt.executor_.release_stage_ring();
  rt.executor_.clear_high_zone_sources();
  rt.reserved_host_pool_bytes_ = 0;
  rt.observed_pinned_ceiling_ = std::numeric_limits<size_t>::max();
  rt.lists_ = {};
  rt.manifest_to_table_.clear();
  rt.has_plan_ = false;
}

size_t prefill_warm_trim_target(size_t created_bytes, size_t lent_bytes, size_t free_bytes, size_t total_dev_target,
                                size_t gran, size_t live_free_vram, size_t wddm_floor) noexcept {
  if (created_bytes <= total_dev_target || live_free_vram >= wddm_floor) return free_bytes;
  const size_t min_idle = total_dev_target > lent_bytes ? (total_dev_target - lent_bytes) : 0;
  if (free_bytes <= min_idle) return free_bytes;
  const size_t raw_deficit = wddm_floor - live_free_vram;
  const size_t deficit = gran > 0 ? vmm::round_up(raw_deficit, gran) : raw_deficit;
  return free_bytes > deficit ? std::max(min_idle, free_bytes - deficit) : min_idle;
}

PhaseSwitch::PhaseSwitch(PagedRuntime& rt, const PlanInput& plan, TranslatedPlan& tp, bool preserve_resident_kv,
                         size_t live_pinned_ceiling)
    : rt_(rt),
      plan_(plan),
      tp_(tp),
      preserve_resident_kv_(preserve_resident_kv),
      live_pinned_ceiling_(live_pinned_ceiling) {}

bool PhaseSwitch::is_active(int tid) const {
  if (tid < 0) return false;
  const auto owner = rt_.session_of_.find(tid);
  if (owner != rt_.session_of_.end() && owner->second != plan_.session_id) return false;
  return (rt_.active_classes_mask_ & object_class_bit(rt_.table_.get(tid).kind)) != 0;
}

size_t PhaseSwitch::host_pool_live_cap() const noexcept {
  // live_pinned_ceiling_ bounds (host_pool_ + transfer_engine_) combined; subtract all currently allocated
  // transfer_engine_ buffers plus the upcoming prefill stage ring so host_pool_ growth never overruns WDDM.
  const size_t hard = rt_.host_pool_.cap_bytes();
  const size_t total_out = rt_.transfer_engine_.total_accounted_pinned_bytes();
  const size_t cur_ring = rt_.executor_.stage_ring_bytes();
  const size_t outside_other = total_out >= cur_ring ? (total_out - cur_ring) : 0;
  const size_t reserve_ring = (plan_.phase == 0u) ? std::max(cur_ring, tp_.sim_stage_ring_bytes) : cur_ring;
  const size_t reserve_outside = outside_other + reserve_ring;
  const size_t live_pool =
      (live_pinned_ceiling_ < std::numeric_limits<size_t>::max())
          ? (live_pinned_ceiling_ > reserve_outside ? (live_pinned_ceiling_ - reserve_outside) : 0)
          : std::numeric_limits<size_t>::max();
  const size_t hard_pool =
      (plan_.phase == 0u && hard < std::numeric_limits<size_t>::max())
          ? (hard > tp_.sim_stage_ring_bytes ? (hard - tp_.sim_stage_ring_bytes) : 0)
          : hard;
  return std::min(hard_pool, live_pool);
}

bool PhaseSwitch::reclaim_pinned_for_prefill(size_t need_bytes, bool post_commit,
                                             const std::vector<int>& extra_keep_tids, bool record_oom) {
  (void)cudaGetLastError();
  if (record_oom) rt_.note_pinned_oom();
  rt_.drain_transition_copies();
  const size_t total_before =
      rt_.host_pool_.created_bytes() + rt_.transfer_engine_.total_accounted_pinned_bytes();
  if (!post_commit) {
    rt_.executor_.release_stage_ring();
  }
  rt_.transfer_engine_.release_transient_bounces();
  rt_.transfer_engine_.release_wc_ring();
  rt_.transfer_engine_.release_d2h_ring();
  rt_.transfer_engine_.release_wb_bounce();
  rt_.trim_host_pool_reclaiming(0, &rt_.load_vmm_stats_);
  auto freed_phys = [&]() noexcept -> size_t {
    const size_t now = rt_.host_pool_.created_bytes() + rt_.transfer_engine_.total_accounted_pinned_bytes();
    return total_before > now ? (total_before - now) : 0;
  };
  bool reclaimed = freed_phys() > 0;
  if (plan_.phase != 0u) return reclaimed;

  // Target actual physical pinned headroom (adding 128 MiB after an OOM for WDDM command buffers/events/memcpy)
  // rather than logical demoted bytes, sorting candidates by host_ptr() so adjacent objects in the same
  // HostSpanPool slab coalesce into whole freed 2 MiB VMM granules on the first retry.
  const size_t phys_goal = need_bytes + (record_oom ? (size_t(128) << 20) : size_t(0));
  if (freed_phys() >= phys_goal) return true;

  TidFlags hard_keep(rt_.table_.size());
  for (int tid : extra_keep_tids) {
    if (tid >= 0) hard_keep.insert(tid);
  }
  // Protect only the incoming phase's host_read objects (old phase kernels have already drained;
  // after commit rt_.host_read_tids_ == tp_.host_read_tids).
  for (int tid : tp_.host_read_tids) {
    if (tid >= 0) hard_keep.insert(tid);
  }
  TidFlags streamed_pinned(rt_.table_.size());
  auto mark_streamed_pinned = [&](const StepLists& lists) {
    for (const auto& p : lists.pull_before_first) {
      if (p.bytes > 0 && p.object >= 0 && rt_.table_.get(p.object).planned_host_pageable != 1) {
        streamed_pinned.insert(p.object);
      }
    }
    for (const auto& st : lists.steps) {
      for (const auto& p : st.pull_for_next) {
        if (p.bytes > 0 && p.object >= 0 && rt_.table_.get(p.object).planned_host_pageable != 1) {
          streamed_pinned.insert(p.object);
        }
      }
    }
  };
  mark_streamed_pinned(tp_.lists);
  if (post_commit) mark_streamed_pinned(rt_.lists_);

  TidFlags resident_tids(rt_.table_.size());
  for (const auto& sp : rt_.resident_holds_) {
    if (sp.object >= 0) resident_tids.insert(sp.object);
  }
  for (const auto& sp : tp_.resident) {
    if (sp.object >= 0) resident_tids.insert(sp.object);
  }

  // Demotion order:
  //   tier 0: non-resident, non-streamed pinned weights
  //   tier 1: resident dual-copy, non-streamed pinned weights
  //   tier 2: streamed pinned weights (fallback when tiers 0-1 are empty, e.g., single-copy MoE;
  //           StepExecutor streams them bit-exact via pageable_direct and fill_live_host_tier syncs PlanAllocator)
  std::vector<int> tier_cands[3];
  for (size_t i = 0; i < rt_.table_.size(); ++i) {
    const int tid = int(i);
    if (hard_keep.contains(tid) || rt_.has_pending_eviction_for_object(tid)) continue;
    const auto& rec = rt_.table_.get(tid);
    if (!is_weight_object_class(rec.kind) || rec.external_host || rec.host_tier != HostTier::pinned) continue;
    if (rec.logical_bytes == 0 || !rec.host_range_valid(0, rec.logical_bytes)) continue;
    const int tier = streamed_pinned.contains(tid) ? 2 : (resident_tids.contains(tid) ? 1 : 0);
    tier_cands[tier].push_back(tid);
  }
  auto by_host_ptr = [this](int a, int b) {
    const auto& ra = rt_.table_.get(a);
    const auto& rb = rt_.table_.get(b);
    const int pa_pri = (ra.kind == ObjectClass::expert_group) ? 0 : (ra.kind == ObjectClass::embed_weights ? 2 : 1);
    const int pb_pri = (rb.kind == ObjectClass::expert_group) ? 0 : (rb.kind == ObjectClass::embed_weights ? 2 : 1);
    if (pa_pri != pb_pri) return pa_pri < pb_pri;
    const uint8_t* pa = ra.host_ptr();
    const uint8_t* pb = rb.host_ptr();
    if (pa != pb) return pa < pb;
    return a < b;
  };
  for (int t = 0; t < 3; ++t) {
    std::sort(tier_cands[t].begin(), tier_cands[t].end(), by_host_ptr);
  }

  auto batch_copy = [this](const ObjectTable::HostCopySpan* spans, size_t count) {
    std::vector<HostTransferEngine::CopySpan> tmp(count);
    for (size_t i = 0; i < count; ++i) tmp[i] = {spans[i].dst, spans[i].src, spans[i].bytes};
    rt_.transfer_engine_.parallel_memcpy_batch(tmp.data(), tmp.size());
  };
  const size_t wave_goal = std::max(need_bytes, size_t(64) << 20);
  for (int tier = 0; tier < 3 && freed_phys() < phys_goal; ++tier) {
    const auto& list = tier_cands[tier];
    size_t cursor = 0;
    while (cursor < list.size() && freed_phys() < phys_goal) {
      std::vector<int> wave;
      size_t wave_bytes = 0;
      while (cursor < list.size() && (wave.empty() || wave_bytes < wave_goal)) {
        const int tid = list[cursor++];
        wave.push_back(tid);
        wave_bytes += rt_.table_.get(tid).logical_bytes;
      }
      rt_.table_.retier_host_backing_batch(wave, HostTier::pageable, &rt_.load_vmm_stats_, batch_copy);
      rt_.trim_host_pool_reclaiming(0, &rt_.load_vmm_stats_);
      reclaimed = true;
    }
  }
  return reclaimed;
}

void PhaseSwitch::execute() {
  rt_.last_load_diag_ = {};
  rt_.last_load_diag_.high_zone_surviving_count = tp_.high_zone_surviving_count;
  rt_.last_load_diag_.high_zone_surviving_bytes = tp_.high_zone_surviving_bytes;
  reserve_and_evict();
  commit_bindings();
  issue_post_commit_copies();
  rt_.fill_live_host_tier(plan_.objects, plan_.n_objects, plan_.out_object_host_tier);
}

void PhaseSwitch::reserve_and_evict() {
  using PoolSlot = PagedRuntime::PoolSlot;
  const size_t gran = rt_.dev_pool_.granule();
  if (tp_.is_load_va_phase && plan_.stream_arena_bytes > 0 && rt_.table_.stream_arena_mapped_bytes() == 0) {
    rt_.table_.reserve_stream_arena_va(size_t(plan_.stream_arena_bytes));
  }
  if (tp_.keep_resident_holds) return;

  struct PendingShrink {
    int object = -1;
    size_t offset = 0;
    size_t bytes = 0;
    StepPiece old_piece;
  };
  std::vector<StepPiece> to_acquire;
  std::vector<StepPiece> to_retire;
  std::vector<PendingShrink> to_shrink;

  auto merge_granule_disjoint = [&](int /*tid*/, std::vector<StepPiece>& spans) {
    if (spans.size() <= 1) return;
    std::sort(spans.begin(), spans.end(), [](const StepPiece& a, const StepPiece& b) {
      return a.offset != b.offset ? a.offset < b.offset : a.bytes < b.bytes;
    });
    std::vector<StepPiece> out;
    for (const StepPiece& sp : spans) {
      if (sp.bytes == 0) continue;
      if (!out.empty()) {
        const size_t prev_g1 = (out.back().offset + out.back().bytes + gran - 1) / gran;
        const size_t cur_g0 = sp.offset / gran;
        if (cur_g0 < prev_g1) {
          const size_t end = std::max(out.back().offset + out.back().bytes, sp.offset + sp.bytes);
          out.back().bytes = end - out.back().offset;
          continue;
        }
      }
      out.push_back(sp);
    }
    spans = std::move(out);
  };

  std::unordered_map<int, std::vector<StepPiece>> old_fixed_by_tid;
  for (const auto& sp : rt_.fixed_resident_holds_) {
    if (sp.object < 0 || sp.bytes == 0) continue;
    if (!is_active(sp.object)) {
      planned_fixed_holds_.push_back(sp);
    } else {
      old_fixed_by_tid[sp.object].push_back(sp);
    }
  }
  std::unordered_map<int, std::vector<StepPiece>> new_fixed_by_tid;
  for (const auto& sp : tp_.fixed_resident) {
    if (sp.object < 0 || sp.bytes == 0) continue;
    if (rt_.table_.get(sp.object).map_mode == DeviceMapMode::whole_prefix) {
      throw std::logic_error("paged PagedRuntime::load_plan: cannot pin object '" + rt_.table_.get(sp.object).name +
                             "' while mapped in whole_prefix mode");
    }
    new_fixed_by_tid[sp.object].push_back(sp);
  }
  std::unordered_set<int> all_fixed_tids;
  for (const auto& [tid, _] : old_fixed_by_tid) all_fixed_tids.insert(tid);
  for (const auto& [tid, _] : new_fixed_by_tid) all_fixed_tids.insert(tid);

  for (int tid : all_fixed_tids) {
    const size_t va_b = rt_.table_.get(tid).va_bytes;
    const size_t n_gran = (va_b + gran - 1) / gran;
    std::vector<uint8_t> old_g(n_gran, 0), new_g(n_gran, 0);
    auto oit = old_fixed_by_tid.find(tid);
    if (oit != old_fixed_by_tid.end()) {
      for (const auto& sp : oit->second) {
        const size_t g0 = sp.offset / gran;
        const size_t g1 = std::min(n_gran, (sp.offset + sp.bytes + gran - 1) / gran);
        for (size_t g = g0; g < g1; ++g) old_g[g] = 1;
      }
    }
    auto nit = new_fixed_by_tid.find(tid);
    if (nit != new_fixed_by_tid.end()) {
      merge_granule_disjoint(tid, nit->second);
      for (const auto& sp : nit->second) {
        planned_fixed_holds_.push_back(sp);
        const size_t g0 = sp.offset / gran;
        const size_t g1 = std::min(n_gran, (sp.offset + sp.bytes + gran - 1) / gran);
        for (size_t g = g0; g < g1; ++g) new_g[g] = 1;
      }
    }
    for (size_t g = 0; g < n_gran;) {
      if (!(old_g[g] && !new_g[g])) {
        ++g;
        continue;
      }
      const size_t r0 = g;
      while (g < n_gran && old_g[g] && !new_g[g]) ++g;
      const size_t lo = r0 * gran;
      const size_t hi = std::min(g * gran, va_b);
      if (hi > lo) {
        to_retire.push_back({tid, 0, hi - lo, lo});
        retired_fixed_tids_.insert(tid);
      }
    }
    for (size_t g = 0; g < n_gran;) {
      if (!(new_g[g] && !old_g[g])) {
        ++g;
        continue;
      }
      const size_t r0 = g;
      while (g < n_gran && new_g[g] && !old_g[g]) ++g;
      const size_t lo = r0 * gran;
      const size_t hi = std::min(g * gran, va_b);
      if (hi > lo) to_acquire.push_back({tid, 0, hi - lo, lo});
    }
  }

  planned_resident_holds_.clear();
  for (const auto& sp : planned_fixed_holds_) {
    if (is_active(sp.object)) planned_resident_holds_.push_back(sp);
  }
  for (const auto& slot : tp_.pool_slots) {
    planned_resident_holds_.push_back({slot.tid, 0, slot.bytes, 0});
  }
  TidFlags next_res_tids(rt_.table_.size());
  for (const auto& p : planned_resident_holds_) next_res_tids.insert(p.object);
  std::vector<StepPiece> retired_from_residency;
  for (const auto& old : rt_.resident_holds_) {
    if (next_res_tids.contains(old.object)) continue;
    if (!is_active(old.object)) {
      planned_resident_holds_.push_back(old);
    } else if (tp_.high_zone_surviving.count(old.object) == 0) {
      retired_from_residency.push_back(old);
    }
  }
  for (const auto& [tid, slot] : tp_.prev_high_zone_single_copy) {
    if (!next_res_tids.contains(tid) && tp_.high_zone_surviving.count(tid) == 0) {
      retired_from_residency.push_back({tid, 0, slot.bytes, 0});
    }
  }

  const bool can_use_arena_inplace =
      tp_.next_shared_pool_enabled && rt_.table_.stream_arena_ptr() != nullptr && tp_.prev_arena_mapped > 0 &&
      (!tp_.simulate_pools || tp_.arena_mapped_target <= rt_.table_.stream_arena_va_bytes());
  auto live_device_src = [&](int tid, size_t off, size_t len) -> const uint8_t* {
    if (rt_.table_.device_range_resident_or_bound(tid, off, len)) {
      return rt_.table_.current_device_ptr(tid, off, len);
    }
    const auto hz_it = tp_.prev_high_zone_single_copy.find(tid);
    if (hz_it != tp_.prev_high_zone_single_copy.end() && off <= hz_it->second.bytes &&
        len <= hz_it->second.bytes - off && rt_.table_.stream_arena_ptr() &&
        hz_it->second.offset + off + len <= tp_.prev_arena_mapped) {
      return rt_.table_.stream_arena_ptr() + hz_it->second.offset + off;
    }
    return nullptr;
  };
  // Each next pool slot by table id (has_next_pool == 0: none).
  std::vector<PoolSlot> next_pool_by_tid(rt_.table_.size());
  std::vector<uint8_t> has_next_pool(rt_.table_.size(), 0);
  for (const auto& slot : tp_.pool_slots) {
    if (size_t(slot.tid) >= next_pool_by_tid.size()) {
      next_pool_by_tid.resize(size_t(slot.tid) + 1u);
      has_next_pool.resize(size_t(slot.tid) + 1u, 0);
    }
    next_pool_by_tid[size_t(slot.tid)] = slot;
    has_next_pool[size_t(slot.tid)] = 1;
  }

  struct PoolWaveEvict {
    int tid = -1;
    size_t old_off = 0;
    size_t bytes = 0;
  };
  struct PoolWavePromote {
    int tid = -1;
    size_t new_off = 0;
    size_t bytes = 0;
  };
  struct PoolD2dReloc {
    int tid = -1;
    size_t old_off = 0;
    size_t new_off = 0;
    size_t bytes = 0;
    bool is_kv = false;
    bool has_host_copy = false;
    bool scratch_used = false;
  };
  std::vector<PoolWavePromote> wave_promote;
  if (can_use_arena_inplace) {
    const uintptr_t cur_va = uintptr_t(rt_.table_.stream_arena_ptr());
    for (const auto& slot : tp_.pool_slots) {
      if (tp_.prev_pool_by_tid.count(slot.tid) != 0) continue;
      const auto& rec = rt_.table_.get(slot.tid);
      if (!is_weight_object_class(rec.kind) || !rec.release_host_on_move || !rec.has_host_backing() ||
          rec.external_host || rec.host_tier != HostTier::pinned) {
        continue;
      }
      const size_t len = rec.logical_bytes > 0 ? rec.logical_bytes : slot.bytes;
      if (len == 0 || len > slot.bytes || !rec.host_range_valid(0, len)) continue;
      if (cur_va == rt_.pool_valid_va_base_) {
        const auto vit = rt_.pool_valid_contents_.find(slot.tid);
        if (vit != rt_.pool_valid_contents_.end() && vit->second.offset == slot.offset && vit->second.bytes == len) {
          continue;
        }
      }
      wave_promote.push_back({slot.tid, slot.offset, len});
    }
  }
  const bool has_pinned_promote = !wave_promote.empty();
  std::vector<PoolWaveEvict> wave_evict;
  std::vector<PoolD2dReloc> d2d_reloc;
  // The object ranges this plan's pulls bring in, by table id (empty: not pulled), in pull order.
  std::vector<std::vector<std::pair<size_t, size_t>>> incoming_pulls(rt_.table_.size());
  auto pulled_ranges = [&](int tid) -> const std::vector<std::pair<size_t, size_t>>* {
    if (tid < 0 || size_t(tid) >= incoming_pulls.size() || incoming_pulls[size_t(tid)].empty()) return nullptr;
    return &incoming_pulls[size_t(tid)];
  };
  {
    auto record_pulls = [&](const std::vector<StepPiece>& ps) {
      for (const auto& p : ps) {
        if (p.bytes > 0 && p.object >= 0) {
          if (size_t(p.object) >= incoming_pulls.size()) incoming_pulls.resize(size_t(p.object) + 1u);
          incoming_pulls[size_t(p.object)].push_back({p.offset, p.offset + p.bytes});
        }
      }
    };
    record_pulls(tp_.lists.pull_before_first);
    for (const auto& st : tp_.lists.steps) record_pulls(st.pull_for_next);
  }
  bool has_stepc_pinned_release = false;
  for (const auto& sp : planned_resident_holds_) {
    if (sp.object < 0 || sp.bytes == 0) continue;
    const auto& srec = rt_.table_.get(sp.object);
    if (is_weight_object_class(srec.kind) && srec.release_host_on_move && !srec.external_host &&
        srec.host_tier == HostTier::pinned && srec.has_host_backing()) {
      has_stepc_pinned_release = true;
      break;
    }
  }
  auto is_streamed_pinned_retire = [&](int tid, const ObjectRecord& rec) -> bool {
    return plan_.phase == 0u && pulled_ranges(tid) != nullptr && rec.planned_host_pageable == 0;
  };

  {
    if (plan_.phase == 1u && !tp_.host_read_kv_tids.empty()) {
      rt_.table_.free_transient_host_spans();
      bool any_pinned_kv = false;
      for (int tid : tp_.host_read_kv_tids) {
        if (rt_.table_.get(tid).planned_host_pageable != 1) {
          any_pinned_kv = true;
          break;
        }
      }
      if (any_pinned_kv) {
        const auto t_sr0 = vmm::Clock::now();
        rt_.executor_.release_stage_ring();
        rt_.last_load_diag_.stage_ring_ms += vmm::elapsed_ms(t_sr0);
      }
    }

    if (plan_.phase == 0u) {
      for (size_t i = 0; i < rt_.table_.size(); ++i) {
        const int tid = int(i);
        const auto& rec = rt_.table_.get(tid);
        if (!is_active(tid) || rec.external_host || rec.host_tier != HostTier::pinned) continue;
        if (rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::kv_draft) continue;
        if (tp_.host_read_tids.count(tid) != 0) continue;
        const bool incoming_pinned_wb =
            (rec.kind == ObjectClass::kv_exact && rec.planned_host_pageable != 1 &&
             tp_.pers_wb_ranges.count(tid) != 0 &&
             (preserve_resident_kv_ || rec.host_mapped_bytes <= (size_t(64) << 20)));
        if (incoming_pinned_wb) continue;
        if (rec.kind == ObjectClass::kv_draft || !preserve_resident_kv_) {
          rt_.table_.release_host_backing(tid, &rt_.load_vmm_stats_);
        } else if (rec.planned_host_pageable == 1) {
          rt_.table_.retier_host_backing(tid, HostTier::pageable, &rt_.load_vmm_stats_);
        }
      }
    }

    const auto t_ret0 = vmm::Clock::now();
    const size_t eff_host_cap = host_pool_live_cap();

    // Cut 3b/3c: async reverse-layer eviction for clobbered single-copy pool weights on enter_prefill.
    // Core's clobbers[] gives each clobbered decode weight's first_write_step; we route pinned-first under
    // remaining pinned headroom and direct to PageablePool via the 4 x 16 MiB cached D2H ring when tight,
    // validate fence ordering against tp_.lists BEFORE mutating anything, and reserve host spans atomically
    // (M-7) with ZERO upfront cudaStreamSynchronize.
    // async_evict_tids keeps its iteration order for the rollback below; lookups go to the flat mirror.
    std::unordered_set<int> async_evict_tids;
    TidFlags async_evict_flags(rt_.table_.size());
    pending_async_evict_segments_.clear();
    if (plan_.phase == 0u && !tp_.clobbers.empty() && !tp_.lists.steps.empty() && can_use_arena_inplace) {
      std::unordered_map<int, int> clobber_step_by_tid;
      clobber_step_by_tid.reserve(tp_.clobbers.size());
      for (const EvictClobber& ec : tp_.clobbers) {
        auto [it, ins] = clobber_step_by_tid.emplace(ec.object_id, ec.first_write_step);
        if (!ins && ec.first_write_step < it->second) it->second = ec.first_write_step;
      }
      std::unordered_set<int> staged_tids;
      for (const auto& p : tp_.lists.stage_before_first) {
        if (p.bytes > 0 && p.object >= 0) staged_tids.insert(p.object);
      }
      for (const auto& st : tp_.lists.steps) {
        for (const auto& p : st.stage) {
          if (p.bytes > 0 && p.object >= 0) staged_tids.insert(p.object);
        }
      }
      const size_t preserved_end = std::min(tp_.prev_arena_mapped, tp_.arena_mapped_target);
      std::vector<SpanRange> next_pool_spans;
      next_pool_spans.reserve(tp_.pool_slots.size());
      for (const auto& slot : tp_.pool_slots) next_pool_spans.push_back({slot.offset, slot.offset + slot.bytes});
      const SpanAnyIndex next_pool_index(next_pool_spans);
      auto overlaps_next_pool = [&](size_t lo, size_t hi) -> bool { return next_pool_index.any(lo, hi); };
      std::vector<EvictClobber> forced_pinned;
      std::vector<EvictClobber> forced_pageable;
      std::vector<EvictClobber> flexible;
      size_t forced_pinned_aligned = 0;
      for (const auto& old : retired_from_residency) {
        if (old.offset != 0 || old.bytes == 0) continue;
        if (tp_.host_read_tids.count(old.object) != 0) continue;
        const auto clit = clobber_step_by_tid.find(old.object);
        if (clit == clobber_step_by_tid.end()) continue;
        const auto pit = tp_.prev_pool_by_tid.find(old.object);
        if (pit == tp_.prev_pool_by_tid.end() || old.bytes > pit->second.bytes) continue;
        const size_t slot_lo = pit->second.offset;
        const size_t slot_hi = slot_lo + old.bytes;
        if (slot_hi > preserved_end || overlaps_next_pool(slot_lo, slot_hi)) continue;
        const ObjectRecord& rec = rt_.table_.get(old.object);
        if (!is_weight_object_class(rec.kind) || rec.has_host_copy() || rec.external_host || rec.has_host_backing()) {
          continue;
        }
        if (!live_device_src(old.object, 0, old.bytes)) continue;
        EvictClobber ec;
        ec.object_id = old.object;
        ec.slot_offset = slot_lo;
        ec.slot_bytes = old.bytes;
        ec.first_write_step = std::max(0, clit->second);
        ec.is_evict = true;
        const bool is_pulled = (pulled_ranges(old.object) != nullptr);
        const bool must_be_pinned =
            is_streamed_pinned_retire(old.object, rec) || (is_pulled && staged_tids.count(old.object) == 0);
        // During an exchange the promotions must free their pins before the
        // retiring weights can borrow them. Only independent pageable evictions
        // can run ahead without spending those pins or forcing a new spill.
        if (has_pinned_promote && (rec.planned_host_pageable != 1 || must_be_pinned)) continue;
        if (rec.planned_host_pageable == 1 && !must_be_pinned) {
          ec.dst_tier = EvictTier::pageable;
          forced_pageable.push_back(ec);
        } else if (must_be_pinned) {
          ec.dst_tier = EvictTier::pinned;
          forced_pinned.push_back(ec);
          forced_pinned_aligned += vmm::round_up(std::max<size_t>(rec.logical_bytes, old.bytes), size_t(256));
        } else {
          flexible.push_back(ec);
        }
      }
      if (!forced_pinned.empty() || !forced_pageable.empty() || !flexible.empty()) {
        if (!flexible.empty()) {
          size_t flex_pinned_room = std::numeric_limits<size_t>::max();
          if (eff_host_cap < std::numeric_limits<size_t>::max()) {
            const size_t active_lent = rt_.active_host_lent_bytes();
            const size_t free_backed = rt_.table_.pinned_span_free_bytes();
            const size_t d2h_ring_need =
                (size_t(HostTransferEngine::kD2hRingSlots) * HostTransferEngine::kD2hRingChunkBytes >
                 rt_.transfer_engine_.d2h_ring_bytes())
                    ? (size_t(HostTransferEngine::kD2hRingSlots) * HostTransferEngine::kD2hRingChunkBytes -
                       rt_.transfer_engine_.d2h_ring_bytes())
                    : 0;
            // host_pool_live_cap() already deducted sim_stage_ring_bytes and current transfer_engine_ rings.
            const size_t reserve_for_pass = tp_.sim_host_peak + d2h_ring_need;
            const size_t gross_room =
                eff_host_cap > (active_lent + reserve_for_pass)
                    ? (eff_host_cap - active_lent - reserve_for_pass + free_backed)
                    : (free_backed > reserve_for_pass ? (free_backed - reserve_for_pass) : 0);
            flex_pinned_room = gross_room > forced_pinned_aligned ? (gross_room - forced_pinned_aligned) : 0;
          }
          (void)assign_evict_tiers(&flexible, flex_pinned_room);
        }
        std::vector<EvictClobber> all_async;
        all_async.reserve(forced_pinned.size() + forced_pageable.size() + flexible.size());
        all_async.insert(all_async.end(), forced_pinned.begin(), forced_pinned.end());
        all_async.insert(all_async.end(), forced_pageable.begin(), forced_pageable.end());
        all_async.insert(all_async.end(), flexible.begin(), flexible.end());

        std::vector<EvictSegment> segs = build_evict_segments(all_async);

        // Translate-time fence validation (evict_schedule.h): verify every arena write in tp_.lists respects
        // its overlapping segment's fence_step before allocating host spans or mutating pool bindings.
        std::vector<EvictAccess> accesses;
        if (tp_.carried_bytes > 0) {
          accesses.push_back({EvictAccessKind::step_write, 0, 0, tp_.carried_bytes, -1, {}});
        }
        for (const auto& p : tp_.lists.pull_before_first) {
          if (p.bytes > 0 && p.arena_offset != kNoArenaOffset && is_active(p.object)) {
            accesses.push_back({EvictAccessKind::step_write, 0, p.arena_offset, p.arena_offset + p.bytes, -1, {}});
          }
        }
        for (size_t si = 0; si < tp_.lists.steps.size(); ++si) {
          const auto& st = tp_.lists.steps[si];
          if (tp_.ws_active && st.workspace_bytes > 0 && st.workspace_arena_offset != kNoArenaOffset) {
            accesses.push_back({EvictAccessKind::step_write, int(si), st.workspace_arena_offset,
                                st.workspace_arena_offset + st.workspace_bytes, -1, {}});
          }
          for (const auto& p : st.allocate) {
            if (p.bytes > 0 && p.arena_offset != kNoArenaOffset && is_active(p.object)) {
              accesses.push_back(
                  {EvictAccessKind::step_write, int(si), p.arena_offset, p.arena_offset + p.bytes, -1, {}});
            }
          }
          for (const auto& p : st.pull_for_next) {
            if (p.bytes > 0 && p.arena_offset != kNoArenaOffset && is_active(p.object)) {
              accesses.push_back(
                  {EvictAccessKind::step_write, int(si), p.arena_offset, p.arena_offset + p.bytes, -1, {}});
            }
          }
        }
        const auto violations = validate_evict_fences(segs, accesses);
        if (!violations.empty()) {
          const auto& v = violations.front();
          throw std::logic_error("paged PhaseSwitch: eviction fence violation (err=" +
                                 std::to_string(int(v.error)) + ", step=" + std::to_string(v.step) + ", seg=" +
                                 std::to_string(v.segment_index) + ", range=[" + std::to_string(v.lo) + ", " +
                                 std::to_string(v.hi) + "))");
        }

        // Pre-allocate host spans in contiguous pinned/pageable batches (M-7 fallible reserve before commit).
        std::vector<std::pair<int, size_t>> pinned_async_batch;
        std::vector<std::pair<int, size_t>> pageable_async_batch;
        for (const EvictSegment& seg : segs) {
          for (const EvictClobber& item : seg.items) {
            if (seg.dst_tier == EvictTier::pinned) {
              pinned_async_batch.emplace_back(item.object_id, item.slot_bytes);
              ++rt_.last_load_diag_.async_evict_pinned_count;
              rt_.last_load_diag_.async_evict_pinned_bytes += item.slot_bytes;
            } else {
              pageable_async_batch.emplace_back(item.object_id, item.slot_bytes);
              ++rt_.last_load_diag_.async_evict_pageable_count;
              rt_.last_load_diag_.async_evict_pageable_bytes += item.slot_bytes;
            }
            ++rt_.last_load_diag_.async_evict_count;
            rt_.last_load_diag_.async_evict_bytes += item.slot_bytes;
            async_evict_tids.insert(item.object_id);
            async_evict_flags.insert(item.object_id);
          }
        }
        rt_.last_load_diag_.async_evict_segments = segs.size();
        // Pack host backing in forward (layer, part, expert_first) order so StepExecutor's forward-layer pulls
        // coalesce adjacent experts into large striped staging runs instead of fragmenting by reverse evict order.
        auto forward_order = [this](const std::pair<int, size_t>& a, const std::pair<int, size_t>& b) {
          const auto& ra = rt_.table_.get(a.first);
          const auto& rb = rt_.table_.get(b.first);
          if (ra.owner_kind != rb.owner_kind) return ra.owner_kind < rb.owner_kind;
          if (ra.owner_index != rb.owner_index) return ra.owner_index < rb.owner_index;
          if (ra.part != rb.part) return ra.part < rb.part;
          if (ra.expert_first != rb.expert_first) return ra.expert_first < rb.expert_first;
          return a.first < b.first;
        };
        std::sort(pinned_async_batch.begin(), pinned_async_batch.end(), forward_order);
        std::sort(pageable_async_batch.begin(), pageable_async_batch.end(), forward_order);
        try {
          if (!pinned_async_batch.empty()) {
            auto alloc_async_pinned = [&] {
              if (pinned_async_batch.size() > 1) {
                rt_.table_.ensure_host_backing_batch(pinned_async_batch, HostTier::pinned, &rt_.load_vmm_stats_);
              } else {
                rt_.table_.ensure_host_backing_range(pinned_async_batch[0].first, 0, pinned_async_batch[0].second,
                                                     HostTier::pinned, &rt_.load_vmm_stats_);
              }
            };
            try {
              alloc_async_pinned();
            } catch (const OutOfHostMemory&) {
              std::vector<int> keep_ids;
              keep_ids.reserve(pinned_async_batch.size());
              size_t need = 0;
              for (const auto& [tid, len] : pinned_async_batch) {
                keep_ids.push_back(tid);
                need += len;
              }
              reclaim_pinned_for_prefill(need, /*post_commit=*/false, keep_ids);
              alloc_async_pinned();
            }
          }
          if (pageable_async_batch.size() > 1) {
            rt_.table_.ensure_host_backing_batch(pageable_async_batch, HostTier::pageable, &rt_.load_vmm_stats_);
          } else if (pageable_async_batch.size() == 1) {
            rt_.table_.ensure_host_backing_range(pageable_async_batch[0].first, 0, pageable_async_batch[0].second,
                                                 HostTier::pageable, &rt_.load_vmm_stats_);
          }
        } catch (...) {
          for (int tid : async_evict_tids) {
            try {
              rt_.table_.release_host_backing(tid, nullptr);
            } catch (...) {
            }
          }
          throw;
        }
        pending_async_evict_segments_ = std::move(segs);
      }
    }

    // The host tier each batched retirement was given, by table id (-1: not batched).
    // host_pool_live_cap() already reserves sim_stage_ring_bytes and transfer_engine_ rings out of live_pinned_ceiling_.
    const size_t retire_pinned_cap = host_pool_live_cap();
    std::vector<int8_t> batched_retire_tier(rt_.table_.size(), int8_t(-1));
    {
      std::vector<std::pair<int, size_t>> pinned_batch;
      std::vector<uint8_t> pinned_batch_spillable;
      std::vector<std::pair<int, size_t>> pageable_batch;
      const size_t est_pinned_base = rt_.active_host_lent_bytes();
      const size_t free_backed = rt_.table_.pinned_span_free_bytes();
      size_t batch_pinned_raw = 0;
      for (int pass = 0; pass < 2; ++pass) {
        for (const auto& old : retired_from_residency) {
          if (old.offset != 0 || old.bytes == 0) continue;
          if (async_evict_flags.contains(old.object)) continue;
          const ObjectRecord& rec = rt_.table_.get(old.object);
          if (!is_weight_object_class(rec.kind) || rec.has_host_copy() || rec.external_host || rec.has_host_backing())
            continue;
          if (!live_device_src(old.object, 0, old.bytes)) continue;
          const bool streamed_pin = is_streamed_pinned_retire(old.object, rec);
          if ((pass == 0) != streamed_pin) continue;
          const bool demoting_to_host_read = (tp_.host_read_tids.count(old.object) != 0);
          HostTier t = resolve_retire_host_tier(rec, demoting_to_host_read);
          if (can_use_arena_inplace && has_pinned_promote && t == HostTier::pinned) {
            const auto pit = tp_.prev_pool_by_tid.find(old.object);
            if (pit != tp_.prev_pool_by_tid.end() && old.bytes <= pit->second.bytes) continue;
          }
          const size_t aligned = vmm::round_up(std::max<size_t>(rec.logical_bytes, old.bytes), size_t(256));
          const size_t next_raw = batch_pinned_raw + aligned;
          const size_t net_new = next_raw > free_backed ? (next_raw - free_backed) : 0;
          const bool may_spill_pageable = !streamed_pin || has_stepc_pinned_release;
          if (t == HostTier::pinned && may_spill_pageable && retire_pinned_cap < std::numeric_limits<size_t>::max() &&
              est_pinned_base + vmm::round_up(net_new, gran) > retire_pinned_cap) {
            t = HostTier::pageable;
          }
          if (t == HostTier::pinned) {
            pinned_batch.emplace_back(old.object, old.bytes);
            pinned_batch_spillable.push_back(may_spill_pageable ? uint8_t(1) : uint8_t(0));
            batch_pinned_raw = next_raw;
          } else {
            pageable_batch.emplace_back(old.object, old.bytes);
          }
          if (size_t(old.object) >= batched_retire_tier.size()) {
            batched_retire_tier.resize(size_t(old.object) + 1u, int8_t(-1));
          }
          batched_retire_tier[size_t(old.object)] = int8_t(t);
        }
      }
      if (pinned_batch.size() > 1) {
        try {
          rt_.table_.ensure_host_backing_batch(pinned_batch, HostTier::pinned, &rt_.load_vmm_stats_);
        } catch (const OutOfHostMemory&) {
          (void)cudaGetLastError();
          rt_.executor_.release_stage_ring();
          rt_.transfer_engine_.release_transient_bounces();
          rt_.transfer_engine_.release_wc_ring();
          rt_.transfer_engine_.release_d2h_ring();
          rt_.transfer_engine_.release_wb_bounce();
          rt_.trim_host_pool_reclaiming(0, &rt_.load_vmm_stats_);
          try {
            rt_.table_.ensure_host_backing_batch(pinned_batch, HostTier::pinned, &rt_.load_vmm_stats_);
          } catch (const OutOfHostMemory&) {
            (void)cudaGetLastError();
            // Spill non-mandatory retiring weights to PageablePool so WDDM pinned pressure never fails a publish.
            std::vector<std::pair<int, size_t>> must_pinned;
            for (size_t bi = 0; bi < pinned_batch.size(); ++bi) {
              if (pinned_batch_spillable[bi]) {
                pageable_batch.push_back(pinned_batch[bi]);
                batched_retire_tier[size_t(pinned_batch[bi].first)] = int8_t(HostTier::pageable);
              } else {
                must_pinned.push_back(pinned_batch[bi]);
              }
            }
            if (!must_pinned.empty()) {
              auto alloc_must_pinned = [&] {
                if (must_pinned.size() > 1) {
                  rt_.table_.ensure_host_backing_batch(must_pinned, HostTier::pinned, &rt_.load_vmm_stats_);
                } else {
                  rt_.table_.ensure_host_backing_range(must_pinned[0].first, 0, must_pinned[0].second,
                                                       HostTier::pinned, &rt_.load_vmm_stats_);
                }
              };
              try {
                alloc_must_pinned();
              } catch (const OutOfHostMemory&) {
                std::vector<int> keep_ids;
                keep_ids.reserve(must_pinned.size());
                size_t need = 0;
                for (const auto& [tid, len] : must_pinned) {
                  keep_ids.push_back(tid);
                  need += len;
                }
                reclaim_pinned_for_prefill(need, /*post_commit=*/false, keep_ids);
                try {
                  alloc_must_pinned();
                } catch (const OutOfHostMemory&) {
                  (void)cudaGetLastError();
                  rt_.note_pinned_oom();
                  for (const auto& mp : must_pinned) {
                    pageable_batch.push_back(mp);
                    batched_retire_tier[size_t(mp.first)] = int8_t(HostTier::pageable);
                  }
                }
              }
            }
          }
        }
      }
      if (pageable_batch.size() > 1) {
        rt_.table_.ensure_host_backing_batch(pageable_batch, HostTier::pageable, &rt_.load_vmm_stats_);
      }
    }
    bool any_d2h_async = false;
    for (const auto& old : retired_from_residency) {
      if (async_evict_flags.contains(old.object)) continue;
      const ObjectRecord& rec = rt_.table_.get(old.object);
      const bool single_copy_weight = is_weight_object_class(rec.kind) && !rec.has_host_copy() && !rec.external_host;
      if (!rec.persistent && !single_copy_weight) continue;
      const auto* const pulled = pulled_ranges(old.object);
      const bool demoting_to_host_read =
          (tp_.host_read_tids.count(old.object) != 0) &&
          (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state || single_copy_weight);
      const bool save_whole =
          single_copy_weight ||
          ((preserve_resident_kv_ || demoting_to_host_read) &&
           (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state));
      if (!pulled && !save_whole) continue;
      HostTier target_tier = resolve_retire_host_tier(rec, demoting_to_host_read);
      if (old.object >= 0 && size_t(old.object) < batched_retire_tier.size() &&
          batched_retire_tier[size_t(old.object)] >= 0) {
        target_tier = HostTier(batched_retire_tier[size_t(old.object)]);
      }
      if (can_use_arena_inplace && has_pinned_promote && single_copy_weight && target_tier == HostTier::pinned &&
          old.offset == 0 && !rec.has_host_backing()) {
        const auto pit = tp_.prev_pool_by_tid.find(old.object);
        if (pit != tp_.prev_pool_by_tid.end() && old.bytes > 0 && old.bytes <= pit->second.bytes &&
            live_device_src(old.object, 0, old.bytes) != nullptr) {
          wave_evict.push_back({old.object, pit->second.offset, old.bytes});
          continue;
        }
      }
      const bool may_spill_unbatched = !is_streamed_pinned_retire(old.object, rec) || has_stepc_pinned_release;
      const size_t unbatched_free_backed = rt_.table_.pinned_span_free_bytes();
      const size_t unbatched_net = old.bytes > unbatched_free_backed ? (old.bytes - unbatched_free_backed) : 0;
      if (single_copy_weight && !rec.has_host_backing() && target_tier == HostTier::pinned && may_spill_unbatched &&
          retire_pinned_cap < std::numeric_limits<size_t>::max() &&
          rt_.active_host_lent_bytes() + vmm::round_up(unbatched_net, gran) > retire_pinned_cap) {
        target_tier = HostTier::pageable;
      }
      const bool fixed_kv_gran = !rec.is_pool_resident() && is_kv_or_state_kind(rec.kind) && gran > 0;
      const size_t mapped_lo = fixed_kv_gran ? (old.offset / gran) * gran : old.offset;
      const size_t mapped_hi = fixed_kv_gran
                                   ? std::min(rec.va_bytes, ((old.offset + old.bytes + gran - 1) / gran) * gran)
                                   : (old.offset + old.bytes);
      auto save_span = [&](size_t lo, size_t hi) {
        const size_t clamped_lo = std::max(lo, mapped_lo);
        const size_t clamped_hi = std::min(hi, mapped_hi);
        if (clamped_hi <= clamped_lo) return;
        const size_t len = clamped_hi - clamped_lo;
        const uint8_t* dev_src = live_device_src(old.object, clamped_lo, len);
        if (!dev_src) return;
        if (rt_.table_.get(old.object).has_host_backing() && !rt_.table_.get(old.object).external_host &&
            rt_.table_.get(old.object).host_tier != target_tier) {
          try {
            rt_.table_.retier_host_backing(old.object, target_tier, &rt_.load_vmm_stats_);
          } catch (const OutOfHostMemory&) {
            if (target_tier != HostTier::pinned) throw;
            reclaim_pinned_for_prefill(len, /*post_commit=*/false, {old.object});
            try {
              rt_.table_.retier_host_backing(old.object, target_tier, &rt_.load_vmm_stats_);
            } catch (const OutOfHostMemory&) {
              const bool os_pin_refusal = rt_.host_pool_.cap_bytes() == std::numeric_limits<size_t>::max() ||
                                          rt_.host_pool_.created_bytes() + gran <= rt_.host_pool_.cap_bytes();
              if (!single_copy_weight && !(os_pin_refusal && is_kv_or_state_kind(rec.kind))) throw;
              (void)cudaGetLastError();
              rt_.note_pinned_oom();
              target_tier = HostTier::pageable;
            }
          }
        }
        try {
          rt_.table_.ensure_host_backing_range(old.object, clamped_lo, len, target_tier, &rt_.load_vmm_stats_);
        } catch (const OutOfHostMemory&) {
          if (single_copy_weight && target_tier == HostTier::pinned && may_spill_unbatched) {
            (void)cudaGetLastError();
            rt_.note_pinned_oom();
            target_tier = HostTier::pageable;
            rt_.table_.ensure_host_backing_range(old.object, clamped_lo, len, HostTier::pageable, &rt_.load_vmm_stats_);
          } else if (target_tier == HostTier::pinned && plan_.phase == 0u) {
            reclaim_pinned_for_prefill(len, /*post_commit=*/false, {old.object});
            try {
              rt_.table_.ensure_host_backing_range(old.object, clamped_lo, len, target_tier, &rt_.load_vmm_stats_);
            } catch (const OutOfHostMemory&) {
              const bool os_pin_refusal = rt_.host_pool_.cap_bytes() == std::numeric_limits<size_t>::max() ||
                                          rt_.host_pool_.created_bytes() + gran <= rt_.host_pool_.cap_bytes();
              if (!single_copy_weight && !(os_pin_refusal && is_kv_or_state_kind(rec.kind))) throw;
              (void)cudaGetLastError();
              rt_.note_pinned_oom();
              target_tier = HostTier::pageable;
              if (rt_.table_.get(old.object).has_host_backing() &&
                  rt_.table_.get(old.object).host_tier != HostTier::pageable) {
                rt_.table_.retier_host_backing(old.object, HostTier::pageable, &rt_.load_vmm_stats_);
              }
              rt_.table_.ensure_host_backing_range(old.object, clamped_lo, len, HostTier::pageable,
                                                   &rt_.load_vmm_stats_);
            }
          } else {
            throw;
          }
        }
        rt_.ensure_transition_streams();
        const auto& drec = rt_.table_.get(old.object);
        const auto copy = copy_d2h_host_aware(rt_.transfer_engine_, drec.host_ptr() + clamped_lo, drec.host_tier, dev_src, len,
                                              rt_.d2h_stream_);
        if (!copy.destination_ready) any_d2h_async = true;
        rt_.table_.add_host_valid_range(old.object, clamped_lo, len);
      };
      if (save_whole) {
        save_span(mapped_lo, mapped_hi);
      } else {
        for (const auto& [lo, hi] : *pulled) save_span(lo, hi);
      }
      rt_.runtime_populated_.erase(old.object);
    }
    if (preserve_resident_kv_) {
      for (const auto& sp : to_retire) {
        if (!next_res_tids.contains(sp.object) || sp.bytes == 0) continue;
        const ObjectRecord& rec = rt_.table_.get(sp.object);
        if (!rec.persistent || (rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::recurrent_state)) continue;
        if (!rt_.table_.device_range_resident_or_bound(sp.object, sp.offset, sp.bytes)) continue;
        HostTier target_tier = resolve_retire_host_tier(rec, /*demoting_to_host_read=*/false);
        if (rec.has_host_backing() && !rec.external_host && rec.host_tier != target_tier) {
          try {
            rt_.table_.retier_host_backing(sp.object, target_tier, &rt_.load_vmm_stats_);
          } catch (const OutOfHostMemory&) {
            if (target_tier != HostTier::pinned || plan_.phase != 0u) throw;
            reclaim_pinned_for_prefill(sp.bytes, /*post_commit=*/false, {sp.object});
            try {
              rt_.table_.retier_host_backing(sp.object, target_tier, &rt_.load_vmm_stats_);
            } catch (const OutOfHostMemory&) {
              (void)cudaGetLastError();
              rt_.note_pinned_oom();
              target_tier = HostTier::pageable;
              if (rt_.table_.get(sp.object).host_tier != HostTier::pageable) {
                rt_.table_.retier_host_backing(sp.object, HostTier::pageable, &rt_.load_vmm_stats_);
              }
            }
          }
        }
        try {
          rt_.table_.ensure_host_backing_range(sp.object, sp.offset, sp.bytes, target_tier, &rt_.load_vmm_stats_);
        } catch (const OutOfHostMemory&) {
          if (target_tier != HostTier::pinned || plan_.phase != 0u) throw;
          reclaim_pinned_for_prefill(sp.bytes, /*post_commit=*/false, {sp.object});
          try {
            rt_.table_.ensure_host_backing_range(sp.object, sp.offset, sp.bytes, target_tier, &rt_.load_vmm_stats_);
          } catch (const OutOfHostMemory&) {
            (void)cudaGetLastError();
            rt_.note_pinned_oom();
            target_tier = HostTier::pageable;
            if (rt_.table_.get(sp.object).has_host_backing() &&
                rt_.table_.get(sp.object).host_tier != HostTier::pageable) {
              rt_.table_.retier_host_backing(sp.object, HostTier::pageable, &rt_.load_vmm_stats_);
            }
            rt_.table_.ensure_host_backing_range(sp.object, sp.offset, sp.bytes, HostTier::pageable,
                                                 &rt_.load_vmm_stats_);
          }
        }
        rt_.ensure_transition_streams();
        const auto& drec = rt_.table_.get(sp.object);
        const auto copy = copy_d2h_host_aware(rt_.transfer_engine_, drec.host_ptr() + sp.offset, drec.host_tier,
                                                rt_.table_.current_device_ptr(sp.object, sp.offset, sp.bytes), sp.bytes,
                                              rt_.d2h_stream_);
        if (!copy.destination_ready) any_d2h_async = true;
        rt_.table_.add_host_valid_range(sp.object, sp.offset, sp.bytes);
      }
    }
    if (any_d2h_async && rt_.d2h_stream_) {
      CK(cudaStreamSynchronize(rt_.d2h_stream_));
    }
    rt_.last_load_diag_.retire_count = retired_from_residency.size();
    rt_.last_load_diag_.retire_d2h_ms = vmm::elapsed_ms(t_ret0);
  }

  std::vector<StepPiece> relocated_persistent;
  std::vector<PoolD2dReloc> dual_copy_d2d;
  size_t single_d2d_bytes = 0;
  size_t dual_d2d_bytes = 0;
  const bool arena_va_valid =
      (rt_.table_.stream_arena_ptr() != nullptr && uintptr_t(rt_.table_.stream_arena_ptr()) == rt_.pool_valid_va_base_);
  for (const auto& sp : tp_.resident) {
    const auto& rec = rt_.table_.get(sp.object);
    const bool single_copy_weight = is_weight_object_class(rec.kind) && !rec.has_host_copy() && !rec.external_host;
    const bool kv_state = (rec.persistent && is_kv_or_state_kind(rec.kind));
    const bool dual_copy_weight = is_weight_object_class(rec.kind) && !single_copy_weight;
    if (!kv_state && !single_copy_weight && !dual_copy_weight) continue;
    const auto pit = tp_.prev_pool_by_tid.find(sp.object);
    if (pit == tp_.prev_pool_by_tid.end()) continue;
    const bool has_next =
        sp.object >= 0 && size_t(sp.object) < has_next_pool.size() && has_next_pool[size_t(sp.object)] != 0;
    const PoolSlot* const nslot = has_next ? &next_pool_by_tid[size_t(sp.object)] : nullptr;
    const bool same_slot = (nslot && nslot->offset == pit->second.offset && nslot->bytes >= pit->second.bytes);
    if (!same_slot && pit->second.bytes > 0) {
      const size_t move_len = std::min(sp.bytes, pit->second.bytes);
      if (can_use_arena_inplace && nslot && nslot->bytes >= move_len &&
          live_device_src(sp.object, 0, move_len) != nullptr) {
        if (dual_copy_weight) {
          const auto vit = rt_.pool_valid_contents_.find(sp.object);
          if (!arena_va_valid || move_len != sp.bytes || vit == rt_.pool_valid_contents_.end() ||
              vit->second.offset != pit->second.offset || vit->second.bytes != move_len) {
            continue;
          }
          dual_copy_d2d.push_back({sp.object, pit->second.offset, nslot->offset, move_len, false, true});
          dual_d2d_bytes += move_len;
        } else {
          d2d_reloc.push_back({sp.object, pit->second.offset, nslot->offset, move_len, kv_state, false});
          single_d2d_bytes += move_len;
        }
      } else if (kv_state || single_copy_weight) {
        relocated_persistent.push_back({sp.object, 0, move_len, 0});
      }
    }
  }
  if (!dual_copy_d2d.empty() && single_d2d_bytes + dual_d2d_bytes <= tp_.prev_arena_mapped / 2u) {
    d2d_reloc.insert(d2d_reloc.end(), dual_copy_d2d.begin(), dual_copy_d2d.end());
  }
  if (!relocated_persistent.empty()) {
    const auto t_rel0 = vmm::Clock::now();
    rt_.last_load_diag_.reloc_count += relocated_persistent.size();
    for (const auto& rp : relocated_persistent) rt_.last_load_diag_.reloc_bytes += rp.bytes;
    bool any_reloc_d2h = false;
    for (const auto& rp : relocated_persistent) {
      const uint8_t* dev_src = live_device_src(rp.object, 0, rp.bytes);
      if (!dev_src) continue;
      const auto& pre_rec = rt_.table_.get(rp.object);
      if (is_weight_object_class(pre_rec.kind) && !pre_rec.has_host_backing() && !pre_rec.external_host) {
        rt_.table_.ensure_host_backing_range(rp.object, 0, rp.bytes, HostTier::pageable, &rt_.load_vmm_stats_);
      } else {
        const HostTier reloc_tier = pre_rec.has_host_backing() ? pre_rec.host_tier : HostTier::pinned;
        try {
          rt_.table_.ensure_host_backing_range(rp.object, 0, rp.bytes, reloc_tier, &rt_.load_vmm_stats_);
        } catch (const OutOfHostMemory&) {
          if (reloc_tier != HostTier::pinned || plan_.phase != 0u) throw;
          reclaim_pinned_for_prefill(rp.bytes, /*post_commit=*/false, {rp.object});
          try {
            rt_.table_.ensure_host_backing_range(rp.object, 0, rp.bytes, HostTier::pinned, &rt_.load_vmm_stats_);
          } catch (const OutOfHostMemory&) {
            (void)cudaGetLastError();
            rt_.note_pinned_oom();
            if (rt_.table_.get(rp.object).has_host_backing() &&
                rt_.table_.get(rp.object).host_tier != HostTier::pageable) {
              rt_.table_.retier_host_backing(rp.object, HostTier::pageable, &rt_.load_vmm_stats_);
            }
            rt_.table_.ensure_host_backing_range(rp.object, 0, rp.bytes, HostTier::pageable, &rt_.load_vmm_stats_);
          }
        }
      }
      rt_.ensure_transition_streams();
      const auto& rrec = rt_.table_.get(rp.object);
      const auto copy = copy_d2h_host_aware(rt_.transfer_engine_, rrec.host_ptr(), rrec.host_tier, dev_src, rp.bytes,
                                            rt_.d2h_stream_);
      if (!copy.destination_ready) any_reloc_d2h = true;
      rt_.table_.add_host_valid_range(rp.object, 0, rp.bytes);
    }
    if (any_reloc_d2h && rt_.d2h_stream_) CK(cudaStreamSynchronize(rt_.d2h_stream_));
    rt_.last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_rel0);
  }

  const bool run_inplace_pool_ops = can_use_arena_inplace && (!d2d_reloc.empty() || !wave_evict.empty());
  if (!run_inplace_pool_ops) wave_promote.clear();

  std::vector<StepPiece> retired_before;
  std::vector<PendingShrink> shrunk_before;
  std::vector<StepPiece> rollback_acquired;
  size_t arena_mapped_floor = tp_.prev_arena_mapped;
  // Lives past the try: a failure publishes only the swap batches whose copies verifiably completed.
  std::optional<SwapLanes> lanes;
  auto run_swap_work = [this](const SwapHostWork& w) {
    if (w.kind == SwapHostWork::Kind::publish_evicted) {
      rt_.table_.add_host_valid_range(w.tid, 0, w.bytes);
      rt_.runtime_populated_.erase(w.tid);
    } else {
      rt_.table_.release_host_backing(w.tid, &rt_.load_vmm_stats_);
    }
  };
  try {
    for (const auto& old : to_retire) {
      rt_.table_.release_device_range(old.object, old.offset, old.bytes, &rt_.load_vmm_stats_);
      rt_.runtime_populated_.erase(old.object);
      retired_before.push_back(old);
    }
    for (const auto& shrink : to_shrink) {
      rt_.table_.release_device_range(shrink.object, shrink.offset, shrink.bytes, &rt_.load_vmm_stats_);
      rt_.runtime_populated_.erase(shrink.object);
      shrunk_before.push_back(shrink);
    }
    rt_.table_.clear_all_resident_pool_bindings();
    if (!tp_.next_shared_pool_enabled && plan_.phase == 1u && tp_.needed_arena_bytes == 0 &&
        tp_.prev_arena_mapped > 0) {
      rt_.table_.unmap_stream_arena_tail(0, &rt_.load_vmm_stats_);
      arena_mapped_floor = std::min(arena_mapped_floor, rt_.table_.stream_arena_mapped_bytes());
    } else if (tp_.simulate_pools && tp_.arena_mapped_target > tp_.prev_arena_mapped) {
      rt_.table_.ensure_stream_arena(tp_.arena_mapped_target, &rt_.load_vmm_stats_);
    } else if (tp_.simulate_pools && tp_.arena_mapped_target < tp_.prev_arena_mapped && !run_inplace_pool_ops) {
      rt_.table_.unmap_stream_arena_tail(tp_.arena_mapped_target, &rt_.load_vmm_stats_);
      arena_mapped_floor = std::min(arena_mapped_floor, rt_.table_.stream_arena_mapped_bytes());
    }
    for (const auto& acq : to_acquire) {
      rt_.table_.acquire_device_range(acq.object, acq.offset, acq.bytes, &rt_.load_vmm_stats_);
      rollback_acquired.push_back(acq);
    }

    if (run_inplace_pool_ops) {
      const auto t_wave0 = vmm::Clock::now();
      rt_.ensure_transition_streams();
      lanes.emplace(rt_.h2d_stream_, rt_.d2h_stream_);
      constexpr CopyLane kH2d = CopyLane::h2d;
      constexpr CopyLane kD2h = CopyLane::d2h;
      uint8_t* const arena_base = rt_.table_.stream_arena_ptr();
      const size_t arena_mapped = rt_.table_.stream_arena_mapped_bytes();

      auto ranges_overlap = [](size_t a0, size_t alen, size_t b0, size_t blen) noexcept {
        return a0 < b0 + blen && b0 < a0 + alen;
      };
      struct SrcSpan {
        size_t lo = 0;
        size_t hi = 0;
        int tid = -1;
        bool removed = false;
      };
      std::vector<SrcSpan> active_src;
      std::unordered_map<int, size_t> src_idx_by_tid;
      auto rebuild_active_src = [&]() {
        active_src.clear();
        active_src.reserve(wave_evict.size() + d2d_reloc.size());
        for (const auto& ev : wave_evict) active_src.push_back({ev.old_off, ev.old_off + ev.bytes, -1, false});
        for (const auto& d : d2d_reloc) active_src.push_back({d.old_off, d.old_off + d.bytes, d.tid, false});
        std::sort(active_src.begin(), active_src.end(), [](const SrcSpan& a, const SrcSpan& b) { return a.lo < b.lo; });
        src_idx_by_tid.clear();
        src_idx_by_tid.reserve(d2d_reloc.size());
        for (size_t i = 0; i < active_src.size(); ++i) {
          if (active_src[i].tid >= 0) src_idx_by_tid[active_src[i].tid] = i;
        }
      };
      auto dst_blocked_fast = [&](size_t off, size_t len, int ignore_tid = -1) noexcept -> bool {
        const size_t end = off + len;
        auto it = std::upper_bound(active_src.begin(), active_src.end(), off,
                                   [](size_t val, const SrcSpan& s) { return val < s.hi; });
        for (; it != active_src.end() && it->lo < end; ++it) {
          if (!it->removed && !(ignore_tid >= 0 && it->tid == ignore_tid)) return true;
        }
        return false;
      };
      std::vector<std::pair<size_t, size_t>> stationary_live;
      stationary_live.reserve(tp_.pool_slots.size() + tp_.high_zone_surviving.size());
      {
        const uintptr_t cur_va = uintptr_t(arena_base);
        for (const auto& slot : tp_.pool_slots) {
          const auto pit = tp_.prev_pool_by_tid.find(slot.tid);
          const bool same_prev =
              (pit != tp_.prev_pool_by_tid.end() && pit->second.offset == slot.offset && pit->second.bytes == slot.bytes);
          bool valid_prev = false;
          if (!same_prev && cur_va == rt_.pool_valid_va_base_) {
            const auto vit = rt_.pool_valid_contents_.find(slot.tid);
            valid_prev = (vit != rt_.pool_valid_contents_.end() && vit->second.offset == slot.offset &&
                          vit->second.bytes == slot.bytes);
          }
          if (same_prev || valid_prev) stationary_live.push_back({slot.offset, slot.offset + slot.bytes});
        }
        for (const auto& [hz_tid, hz_slot] : tp_.high_zone_surviving) {
          (void)hz_tid;
          stationary_live.push_back({hz_slot.offset, hz_slot.offset + hz_slot.bytes});
        }
        for (const auto& seg : pending_async_evict_segments_) {
          for (const auto& r : seg.runs) stationary_live.push_back({r.lo, r.hi});
        }
      }
      auto build_free_gaps = [&]() -> std::vector<std::pair<size_t, size_t>> {
        std::vector<std::pair<size_t, size_t>> busy = stationary_live;
        busy.reserve(stationary_live.size() + inplace_valid_pool_slots_.size() + wave_evict.size() + d2d_reloc.size());
        for (const auto& s : inplace_valid_pool_slots_) busy.push_back({s.offset, s.offset + s.bytes});
        for (const auto& ev : wave_evict) busy.push_back({ev.old_off, ev.old_off + ev.bytes});
        for (const auto& d : d2d_reloc) busy.push_back({d.old_off, d.old_off + d.bytes});
        std::sort(busy.begin(), busy.end());
        std::vector<std::pair<size_t, size_t>> free_gaps;
        size_t cur = 0;
        for (const auto& [lo, hi] : busy) {
          const size_t alo = (cur + 255u) & ~size_t(255u);
          if (lo > alo) free_gaps.push_back({alo, lo});
          if (hi > cur) cur = hi;
        }
        const size_t tail_lo = (cur + 255u) & ~size_t(255u);
        if (arena_mapped > tail_lo) free_gaps.push_back({tail_lo, arena_mapped});
        return free_gaps;
      };

      struct StagedD2d {
        PoolD2dReloc item;
        bool in_wave_bounce = false;
        std::vector<uint8_t> buf;
      };
      std::vector<StagedD2d> staged_d2d;
      // Only a relocation cycle with no free VRAM gap gets here. It can span
      // multiple iterations, so keep its lease through the last H2D completion.
      std::optional<HostTransferEngine::StagingLease> cycle;
      bool bounce_in_use = false;
      size_t wave_bounce_cap = 0;
      uint8_t* wave_bounce = nullptr;
      constexpr size_t kWaveBytes = size_t(32) << 20;
      constexpr size_t kMinSelfOverlapChunk = size_t(64) << 10;
      bool h2d_d2d_pending = false;

      if (!d2d_reloc.empty()) {
        rt_.last_load_diag_.reloc_count += d2d_reloc.size();
        for (const auto& d : d2d_reloc) rt_.last_load_diag_.reloc_bytes += d.bytes;
      }

      while (!d2d_reloc.empty() || !wave_evict.empty() || !wave_promote.empty() || !staged_d2d.empty()) {
        lanes->poll(run_swap_work);
        rebuild_active_src();
        bool d2d_progressed = true;
        int scan_dir = 0;
        while (d2d_progressed) {
          d2d_progressed = false;
          std::vector<PoolD2dReloc> ready_d2d;
          if (!d2d_reloc.empty()) {
            std::vector<uint8_t> taken(d2d_reloc.size(), 0);
            const size_t n_rel = d2d_reloc.size();
            for (size_t step = 0; step < n_rel; ++step) {
              const size_t i = (scan_dir & 1) ? (n_rel - 1u - step) : step;
              const PoolD2dReloc& cand = d2d_reloc[i];
              if (!dst_blocked_fast(cand.new_off, cand.bytes, cand.tid)) {
                const bool self_ov = ranges_overlap(cand.new_off, cand.bytes, cand.old_off, cand.bytes);
                const size_t delta =
                    cand.new_off < cand.old_off ? (cand.old_off - cand.new_off) : (cand.new_off - cand.old_off);
                if (!self_ov || delta >= kMinSelfOverlapChunk) {
                  ready_d2d.push_back(cand);
                  taken[i] = 1;
                  const auto sit = src_idx_by_tid.find(cand.tid);
                  if (sit != src_idx_by_tid.end()) active_src[sit->second].removed = true;
                }
              }
            }
            if (!ready_d2d.empty()) {
              size_t w = 0;
              for (size_t i = 0; i < n_rel; ++i) {
                if (!taken[i]) {
                  if (w != i) d2d_reloc[w] = d2d_reloc[i];
                  ++w;
                }
              }
              d2d_reloc.resize(w);
            }
            ++scan_dir;
          }
          if (!ready_d2d.empty()) {
            const auto t_d0 = vmm::Clock::now();
            // A destination may hold an eviction source whose D2H is still reading: rebuild_active_src no longer
            // lists sources of evictions already queued.
            std::vector<ArenaAccess> acc;
            acc.reserve(2 * ready_d2d.size());
            for (const auto& d : ready_d2d) {
              acc.push_back({d.old_off, d.bytes, false});
              acc.push_back({d.new_off, d.bytes, true});
            }
            lanes->order(kH2d, acc);
            for (const auto& d : ready_d2d) {
              if (!ranges_overlap(d.new_off, d.bytes, d.old_off, d.bytes)) {
                CK(cudaMemcpyAsync(arena_base + d.new_off, arena_base + d.old_off, d.bytes, cudaMemcpyDeviceToDevice,
                                   rt_.h2d_stream_));
              } else if (d.new_off < d.old_off) {
                const size_t delta = d.old_off - d.new_off;
                for (size_t off = 0; off < d.bytes; off += delta) {
                  const size_t chunk = std::min(delta, d.bytes - off);
                  CK(cudaMemcpyAsync(arena_base + d.new_off + off, arena_base + d.old_off + off, chunk,
                                     cudaMemcpyDeviceToDevice, rt_.h2d_stream_));
                }
              } else {
                const size_t delta = d.new_off - d.old_off;
                for (size_t rem = d.bytes; rem > 0;) {
                  const size_t chunk = std::min(delta, rem);
                  rem -= chunk;
                  CK(cudaMemcpyAsync(arena_base + d.new_off + rem, arena_base + d.old_off + rem, chunk,
                                     cudaMemcpyDeviceToDevice, rt_.h2d_stream_));
                }
              }
            }
            (void)lanes->close(kH2d, acc);
            h2d_d2d_pending = true;
            rt_.last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_d0);
            for (const auto& d : ready_d2d) {
              if (d.is_kv) rt_.table_.clear_host_valid(d.tid);
              inplace_valid_pool_slots_.push_back({d.tid, d.new_off, d.bytes});
            }
            d2d_progressed = true;
          }
          for (size_t i = 0; i < staged_d2d.size();) {
            if (!dst_blocked_fast(staged_d2d[i].item.new_off, staged_d2d[i].item.bytes)) {
              const auto t_d0 = vmm::Clock::now();
              const auto& d = staged_d2d[i].item;
              const std::vector<ArenaAccess> acc = {{d.new_off, d.bytes, true}};
              if (staged_d2d[i].in_wave_bounce) {
                lanes->order(kH2d, acc);
                CK(cudaMemcpyAsync(arena_base + d.new_off, wave_bounce, d.bytes, cudaMemcpyHostToDevice,
                                   rt_.h2d_stream_));
                (void)lanes->close(kH2d, acc);
                h2d_d2d_pending = true;
                bounce_in_use = false;
              } else {
                if (h2d_d2d_pending) {
                  lanes->sync(kH2d, run_swap_work);
                  h2d_d2d_pending = false;
                }
                const size_t b_off = bounce_in_use ? (wave_bounce_cap / 2u) : 0u;
                const size_t b_cap = wave_bounce_cap - b_off;
                lanes->order(kH2d, acc);
                host_copy::copy_staged<cudaMemcpyHostToDevice>(
                    arena_base + d.new_off, staged_d2d[i].buf.data(), d.bytes, rt_.h2d_stream_,
                    wave_bounce ? wave_bounce + b_off : nullptr, b_cap, {});
                (void)lanes->close(kH2d, acc);
                h2d_d2d_pending = false;
              }
              rt_.last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_d0);
              if (d.is_kv) rt_.table_.clear_host_valid(d.tid);
              inplace_valid_pool_slots_.push_back({d.tid, d.new_off, d.bytes});
              staged_d2d.erase(staged_d2d.begin() + ptrdiff_t(i));
              d2d_progressed = true;
            } else {
              ++i;
            }
          }
        }

        std::vector<PoolWavePromote> cur_promotes;
        size_t promote_bytes = 0;
        if (!wave_promote.empty()) {
          const size_t promote_limit =
              (wave_evict.empty() && d2d_reloc.empty() && staged_d2d.empty()) ? std::numeric_limits<size_t>::max()
                                                                              : kWaveBytes;
          std::vector<uint8_t> taken(wave_promote.size(), 0);
          for (size_t i = 0; i < wave_promote.size() && promote_bytes < promote_limit; ++i) {
            if (!dst_blocked_fast(wave_promote[i].new_off, wave_promote[i].bytes)) {
              promote_bytes += wave_promote[i].bytes;
              cur_promotes.push_back(wave_promote[i]);
              taken[i] = 1;
            }
          }
          if (!cur_promotes.empty()) {
            size_t w = 0;
            for (size_t i = 0; i < wave_promote.size(); ++i) {
              if (!taken[i]) {
                if (w != i) wave_promote[w] = wave_promote[i];
                ++w;
              }
            }
            wave_promote.resize(w);
          }
        }

        std::vector<PoolWaveEvict> cur_evicts;
        size_t evict_bytes = 0;
        if (!wave_evict.empty()) {
          std::vector<std::pair<size_t, size_t>> pending_dsts;
          pending_dsts.reserve(wave_promote.size() + d2d_reloc.size());
          for (const auto& pr : wave_promote) pending_dsts.push_back({pr.new_off, pr.new_off + pr.bytes});
          for (const auto& d : d2d_reloc) pending_dsts.push_back({d.new_off, d.new_off + d.bytes});
          std::sort(pending_dsts.begin(), pending_dsts.end());
          auto overlaps_pending_dst = [&](const PoolWaveEvict& ev) noexcept -> bool {
            const size_t end = ev.old_off + ev.bytes;
            auto it = std::upper_bound(pending_dsts.begin(), pending_dsts.end(), ev.old_off,
                                       [](size_t val, const std::pair<size_t, size_t>& r) { return val < r.second; });
            return it != pending_dsts.end() && it->first < end;
          };
          std::vector<uint8_t> taken(wave_evict.size(), 0);
          for (int pass = 0; pass < 2 && evict_bytes < kWaveBytes; ++pass) {
            for (size_t i = 0; i < wave_evict.size() && evict_bytes < kWaveBytes; ++i) {
              if (taken[i]) continue;
              if (pass == 0 && !overlaps_pending_dst(wave_evict[i])) continue;
              if (!cur_evicts.empty() && evict_bytes + wave_evict[i].bytes > kWaveBytes) continue;
              evict_bytes += wave_evict[i].bytes;
              cur_evicts.push_back(wave_evict[i]);
              taken[i] = 1;
            }
          }
          if (!cur_evicts.empty()) {
            size_t w = 0;
            for (size_t i = 0; i < wave_evict.size(); ++i) {
              if (!taken[i]) {
                if (w != i) wave_evict[w] = wave_evict[i];
                ++w;
              }
            }
            wave_evict.resize(w);
          }
        }

        if (!cur_evicts.empty() || !cur_promotes.empty()) {
          // dst_blocked_fast excluded all live sources, including this wave's evictions; a promotion still waits
          // for an earlier wave's D2H reading its destination (the slot's sole copy leaves before it is
          // overwritten).  Start the independent H2Ds before the CPU can block on backing allocation or the
          // pageable half of a D2H.  No wave drains the streams: each batch waits only for the copies it
          // conflicts with, and its host work (a promotion's pinned source freed, an eviction's host copy
          // published) runs once its own event completed.
          const int h2d_before_wave = lanes->issued(kH2d);
          if (!cur_promotes.empty()) {
            std::vector<ArenaAccess> acc;
            acc.reserve(cur_promotes.size());
            for (const auto& pr : cur_promotes) acc.push_back({pr.new_off, pr.bytes, true});
            lanes->order(kH2d, acc);
            for (const auto& pr : cur_promotes) {
              const auto& prec = rt_.table_.get(pr.tid);
              CK(cudaMemcpyAsync(arena_base + pr.new_off, prec.host_ptr(), pr.bytes, cudaMemcpyHostToDevice,
                                 rt_.h2d_stream_));
            }
            const LaneTicket promoted = lanes->close(kH2d, acc);
            for (const auto& pr : cur_promotes) {
              // The destination is claimed now (build_free_gaps keeps scratch out of it); its pinned source is
              // freed only after the H2D read it.
              inplace_valid_pool_slots_.push_back({pr.tid, pr.new_off, pr.bytes});
              lanes->defer(promoted, {SwapHostWork::Kind::release_promoted, pr.tid, pr.bytes});
              ++rt_.last_load_diag_.stepc_count;
              rt_.last_load_diag_.stepc_bytes += pr.bytes;
            }
          }
          if (!cur_evicts.empty()) {
            // Earlier waves' promotions free their pinned sources before this wave's evictions are placed, as
            // when every wave drained both streams: the same pinned room decides each eviction's tier.  This
            // wave's own promotions keep running.
            lanes->wait(kH2d, lanes->deferred_through(kH2d, h2d_before_wave), run_swap_work);
            std::vector<ArenaAccess> acc;
            acc.reserve(cur_evicts.size());
            for (const auto& ev : cur_evicts) acc.push_back({ev.old_off, ev.bytes, false});
            lanes->order(kD2h, acc);
            for (const auto& ev : cur_evicts) {
              HostTier dst_tier = HostTier::pinned;
              const auto& erec = rt_.table_.get(ev.tid);
              const bool may_spill_wave = !is_streamed_pinned_retire(ev.tid, erec) || has_stepc_pinned_release;
              const size_t wave_host_cap = host_pool_live_cap();
              const size_t wave_free_backed = rt_.table_.pinned_span_free_bytes();
              const size_t wave_net = ev.bytes > wave_free_backed ? (ev.bytes - wave_free_backed) : 0;
              if (may_spill_wave && wave_host_cap < std::numeric_limits<size_t>::max() &&
                  rt_.active_host_lent_bytes() + vmm::round_up(wave_net, gran) > wave_host_cap) {
                dst_tier = HostTier::pageable;
              }
              try {
                rt_.table_.ensure_host_backing_range(ev.tid, 0, ev.bytes, dst_tier, &rt_.load_vmm_stats_);
              } catch (const OutOfHostMemory&) {
                if (dst_tier != HostTier::pinned) throw;
                if (may_spill_wave) {
                  (void)cudaGetLastError();
                  rt_.note_pinned_oom();
                  dst_tier = HostTier::pageable;
                  rt_.table_.ensure_host_backing_range(ev.tid, 0, ev.bytes, HostTier::pageable, &rt_.load_vmm_stats_);
                } else {
                  // Reclaim drains both streams and demotes host-valid pinned weights: publish the earlier
                  // waves' evictions first, as their drained waves had.
                  lanes->sync(kD2h, run_swap_work);
                  reclaim_pinned_for_prefill(ev.bytes, /*post_commit=*/false, {ev.tid});
                  try {
                    rt_.table_.ensure_host_backing_range(ev.tid, 0, ev.bytes, dst_tier, &rt_.load_vmm_stats_);
                  } catch (const OutOfHostMemory&) {
                    (void)cudaGetLastError();
                    rt_.note_pinned_oom();
                    dst_tier = HostTier::pageable;
                    rt_.table_.ensure_host_backing_range(ev.tid, 0, ev.bytes, HostTier::pageable,
                                                         &rt_.load_vmm_stats_);
                  }
                }
              }
              const auto& drec = rt_.table_.get(ev.tid);
              (void)copy_d2h_host_aware(rt_.transfer_engine_, drec.host_ptr(), drec.host_tier,
                                        arena_base + ev.old_off, ev.bytes, rt_.d2h_stream_);
            }
            const LaneTicket evicted = lanes->close(kD2h, acc);
            for (const auto& ev : cur_evicts) {
              lanes->defer(evicted, {SwapHostWork::Kind::publish_evicted, ev.tid, ev.bytes});
            }
          }
          continue;
        }

        if (!d2d_reloc.empty()) {
          auto free_gaps = build_free_gaps();
          size_t batched_vram = 0;
          std::vector<ArenaAccess> scratch_acc;
          const auto t_d0 = vmm::Clock::now();
          for (int pass = 0; pass < 2 && batched_vram < 32u && !free_gaps.empty(); ++pass) {
            if (pass == 1 && batched_vram > 0) break;
            for (size_t i = 0; i < d2d_reloc.size() && batched_vram < 32u && !free_gaps.empty(); ++i) {
              PoolD2dReloc& d = d2d_reloc[i];
              if (d.scratch_used) continue;
              const bool blocked = dst_blocked_fast(d.new_off, d.bytes, d.tid);
              if (pass == 0 && blocked) continue;
              if (pass == 1 && batched_vram > 0) break;
              size_t pick_gap = free_gaps.size();
              for (size_t gi = 0; gi < free_gaps.size(); ++gi) {
                const size_t glo = free_gaps[gi].first;
                const size_t ghi = free_gaps[gi].second;
                if (ghi - glo < d.bytes) continue;
                if (ranges_overlap(glo, d.bytes, d.old_off, d.bytes) ||
                    ranges_overlap(glo, d.bytes, d.new_off, d.bytes)) {
                  continue;
                }
                pick_gap = gi;
                break;
              }
              if (pick_gap == free_gaps.size()) continue;
              const size_t scratch_off = free_gaps[pick_gap].first;
              const size_t next_lo = (scratch_off + d.bytes + 255u) & ~size_t(255u);
              if (next_lo < free_gaps[pick_gap].second) free_gaps[pick_gap].first = next_lo;
              else free_gaps.erase(free_gaps.begin() + ptrdiff_t(pick_gap));
              // A free gap can be an eviction source whose D2H is still reading.
              scratch_acc.push_back({d.old_off, d.bytes, false});
              scratch_acc.push_back({scratch_off, d.bytes, true});
              lanes->order(kH2d, std::vector<ArenaAccess>(scratch_acc.end() - 2, scratch_acc.end()));
              CK(cudaMemcpyAsync(arena_base + scratch_off, arena_base + d.old_off, d.bytes, cudaMemcpyDeviceToDevice,
                                 rt_.h2d_stream_));
              h2d_d2d_pending = true;
              inplace_scratch_ranges_.push_back({scratch_off, scratch_off + d.bytes});
              d.old_off = scratch_off;
              d.scratch_used = true;
              ++batched_vram;
            }
          }
          if (batched_vram > 0) {
            (void)lanes->close(kH2d, scratch_acc);
            rt_.last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_d0);
            continue;
          }
          size_t pick = d2d_reloc.size();
          for (size_t i = 0; i < d2d_reloc.size(); ++i) {
            if (!dst_blocked_fast(d2d_reloc[i].new_off, d2d_reloc[i].bytes, d2d_reloc[i].tid)) {
              if (pick == d2d_reloc.size() || d2d_reloc[i].bytes < d2d_reloc[pick].bytes) pick = i;
            }
          }
          const bool pick_unblocked = (pick < d2d_reloc.size());
          if (!pick_unblocked) {
            pick = d2d_reloc.size();
            for (size_t i = 0; i < d2d_reloc.size(); ++i) {
              if (!d2d_reloc[i].has_host_copy) continue;
              if (pick == d2d_reloc.size() || d2d_reloc[i].bytes < d2d_reloc[pick].bytes) pick = i;
            }
            if (pick == d2d_reloc.size()) {
              pick = 0;
              for (size_t i = 1; i < d2d_reloc.size(); ++i) {
                if (d2d_reloc[i].bytes < d2d_reloc[pick].bytes) pick = i;
              }
            }
          }
          PoolD2dReloc d = d2d_reloc[pick];
          d2d_reloc.erase(d2d_reloc.begin() + ptrdiff_t(pick));
          if (d.has_host_copy) {
            dropped_d2d_tids_.push_back(d.tid);
            continue;
          }
          const auto t_h0 = vmm::Clock::now();
          if (!cycle) {
            cycle.emplace(rt_.transfer_engine_.lease_staging(size_t(16) << 20));
            wave_bounce = cycle->data();
            wave_bounce_cap = cycle->bytes();
          }
          if (pick_unblocked && !bounce_in_use && d.bytes <= wave_bounce_cap) {
            const std::vector<ArenaAccess> acc = {{d.old_off, d.bytes, false}, {d.new_off, d.bytes, true}};
            lanes->order(kH2d, acc);
            CK(cudaMemcpyAsync(wave_bounce, arena_base + d.old_off, d.bytes, cudaMemcpyDeviceToHost, rt_.h2d_stream_));
            CK(cudaMemcpyAsync(arena_base + d.new_off, wave_bounce, d.bytes, cudaMemcpyHostToDevice, rt_.h2d_stream_));
            (void)lanes->close(kH2d, acc);
            h2d_d2d_pending = true;
            if (d.is_kv) rt_.table_.clear_host_valid(d.tid);
            inplace_valid_pool_slots_.push_back({d.tid, d.new_off, d.bytes});
            rt_.last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_h0);
            continue;
          }
          if (!bounce_in_use && d.bytes <= (wave_bounce_cap / 2u)) {
            const std::vector<ArenaAccess> acc = {{d.old_off, d.bytes, false}};
            lanes->order(kH2d, acc);
            CK(cudaMemcpyAsync(wave_bounce, arena_base + d.old_off, d.bytes, cudaMemcpyDeviceToHost, rt_.h2d_stream_));
            (void)lanes->close(kH2d, acc);
            h2d_d2d_pending = true;
            bounce_in_use = true;
            StagedD2d stg;
            stg.item = d;
            stg.in_wave_bounce = true;
            rt_.last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_h0);
            staged_d2d.push_back(std::move(stg));
            continue;
          }
          if (h2d_d2d_pending) {
            lanes->sync(kH2d, run_swap_work);
            h2d_d2d_pending = false;
          }
          const size_t b_off = bounce_in_use ? (wave_bounce_cap / 2u) : 0u;
          const size_t b_cap = wave_bounce_cap - b_off;
          StagedD2d stg;
          stg.item = d;
          stg.buf.resize(d.bytes);
          const std::vector<ArenaAccess> acc = {{d.old_off, d.bytes, false}};
          lanes->order(kD2h, acc);
          host_copy::copy_staged<cudaMemcpyDeviceToHost>(
              stg.buf.data(), arena_base + d.old_off, d.bytes, rt_.d2h_stream_,
              wave_bounce ? wave_bounce + b_off : nullptr, b_cap, {});
          (void)lanes->close(kD2h, acc);
          rt_.last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_h0);
          staged_d2d.push_back(std::move(stg));
          continue;
        }
        break;
      }
      {
        // Every copy completes and its host work runs before the bindings change.
        const auto t_d0 = vmm::Clock::now();
        lanes->settle(run_swap_work);
        lanes.reset();
        rt_.last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_d0);
      }
      rt_.last_load_diag_.retire_d2h_ms += vmm::elapsed_ms(t_wave0);
      if (tp_.simulate_pools && tp_.arena_mapped_target < tp_.prev_arena_mapped) {
        rt_.table_.unmap_stream_arena_tail(tp_.arena_mapped_target, &rt_.load_vmm_stats_);
        arena_mapped_floor = std::min(arena_mapped_floor, rt_.table_.stream_arena_mapped_bytes());
      }
    }

    for (const auto& slot : tp_.pool_slots) {
      rt_.table_.bind_resident_pool_range(slot.tid, slot.offset, slot.bytes);
    }
    if (!relocated_persistent.empty()) {
      bool any_restore_h2d = false;
      for (const auto& rp : relocated_persistent) {
        if (!rt_.table_.device_range_resident_or_bound(rp.object, 0, rp.bytes)) continue;
        const auto& rrec = rt_.table_.get(rp.object);
        if (!rrec.has_host_backing()) continue;
        if (is_weight_object_class(rrec.kind) && rrec.release_host_on_move && !rrec.external_host) continue;
        rt_.ensure_transition_streams();
        const auto copy = copy_h2d_host_aware(rt_.transfer_engine_, rt_.table_.current_device_ptr(rp.object, 0, rp.bytes),
                                             rrec.host_ptr(), rrec.host_tier, rp.bytes, rt_.h2d_stream_);
        if (!copy.destination_ready) any_restore_h2d = true;
      }
      if (any_restore_h2d && rt_.h2d_stream_) CK(cudaStreamSynchronize(rt_.h2d_stream_));
      for (const auto& rp : relocated_persistent) {
        const auto& rrec = rt_.table_.get(rp.object);
        if (is_kv_or_state_kind(rrec.kind)) rt_.table_.clear_host_valid(rp.object);
      }
    }
  } catch (...) {
    // Promotions may already be reading pinned sources when a later eviction
    // fails. Retire both queues before undoing any physical binding.
    rt_.drain_transition_copies();
    if (lanes) {
      // An eviction whose D2H verifiably completed has its latest copy on the host: publish it.  A promotion keeps
      // its pinned source: the pool bindings roll back, so the host copy stays the one to keep.
      lanes->recover([&](const SwapHostWork& w) {
        if (w.kind == SwapHostWork::Kind::publish_evicted) run_swap_work(w);
      });
      lanes.reset();
    }
    rt_.table_.clear_all_resident_pool_bindings();
    for (auto it = rollback_acquired.rbegin(); it != rollback_acquired.rend(); ++it) {
      try {
        rt_.table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
        rt_.runtime_populated_.erase(it->object);
      } catch (...) {
      }
    }
    rt_.drop_pool_validity_past(std::min(arena_mapped_floor, rt_.table_.stream_arena_mapped_bytes()));
    try {
      if (rt_.table_.stream_arena_mapped_bytes() > tp_.prev_arena_mapped) {
        rt_.table_.unmap_stream_arena_tail(tp_.prev_arena_mapped);
      } else if (rt_.table_.stream_arena_mapped_bytes() < tp_.prev_arena_mapped) {
        rt_.table_.ensure_stream_arena(tp_.prev_arena_mapped, nullptr);
      }
    } catch (...) {
    }
    for (auto it = shrunk_before.rbegin(); it != shrunk_before.rend(); ++it) {
      try {
        rt_.table_.acquire_device_range(it->object, it->offset, it->bytes, nullptr);
      } catch (...) {
      }
    }
    for (auto it = retired_before.rbegin(); it != retired_before.rend(); ++it) {
      try {
        rt_.table_.acquire_device_range(it->object, it->offset, it->bytes, nullptr);
      } catch (...) {
      }
    }
    for (const auto& prev : tp_.prev_pool_bindings) {
      try {
        rt_.table_.bind_resident_pool_range(prev.tid, prev.offset, prev.bytes);
      } catch (...) {
      }
    }
    for (const EvictSegment& seg : pending_async_evict_segments_) {
      for (const EvictClobber& item : seg.items) {
        try {
          rt_.table_.release_host_backing(item.object_id, nullptr);
        } catch (...) {
        }
      }
    }
    pending_async_evict_segments_.clear();
    throw;
  }
}

void PhaseSwitch::commit_bindings() {
  using PoolSlot = PagedRuntime::PoolSlot;
  rt_.manifest_to_table_.swap(tp_.manifest_to_table);
  rt_.lists_ = std::move(tp_.lists);
  rt_.pull_ahead_ = tp_.pull_ahead;
  rt_.peak_bytes_ = plan_.peak_bytes;
  if (tp_.simulate_pools) rt_.simulated_peak_dev_bytes_ = tp_.peak_dev_bytes;
  if (plan_.phase == 2u) {
    rt_.reserved_host_pool_bytes_ = size_t(plan_.host_peak_bytes);
  } else if (plan_.host_peak_bytes > rt_.reserved_host_pool_bytes_) {
    rt_.reserved_host_pool_bytes_ = size_t(plan_.host_peak_bytes);
  }
  rt_.plan_rows_ = plan_.rows;
  rt_.plan_sub_rows_ = plan_.sub_rows;
  rt_.plan_order_ = plan_.order;
  rt_.plan_phase_ = plan_.phase;
  rt_.workspace_in_arena_ =
      (!tp_.is_load_va_phase && tp_.ws_active && tp_.saw_ws_in_arena && !tp_.saw_ws_outside_arena &&
       rt_.workspace_id_ >= 0 && tp_.needed_arena_bytes > 0);
  rt_.carried_prefill_bytes_ = (!tp_.is_load_va_phase && plan_.phase == 0u) ? tp_.carried_bytes : 0;
  rt_.has_plan_ = true;
  rt_.active_session_ = plan_.session_id;
  if (!tp_.keep_resident_holds) {
    std::unordered_map<int, size_t> prev_fixed_draft_bytes;
    for (const auto& sp : rt_.fixed_resident_holds_) {
      if (sp.object >= 0 && rt_.table_.get(sp.object).kind == ObjectClass::kv_draft) {
        prev_fixed_draft_bytes[sp.object] += sp.bytes;
      }
    }
    const auto prev_host_read_tids = std::move(rt_.host_read_tids_);
    rt_.host_read_tids_ = std::move(tp_.host_read_tids);

    rt_.resident_holds_ = std::move(planned_resident_holds_);
    rt_.rebuild_resident_bytes_index();
    rt_.fixed_resident_holds_ = std::move(planned_fixed_holds_);
    rt_.shared_phase_pool_enabled_ = tp_.next_shared_pool_enabled;
    if (tp_.decode_layout_changed) rt_.decode_pool_layout_ = std::move(tp_.next_decode_layout);
    rt_.decode_pool_end_bytes_ = tp_.next_decode_pool_end;
    rt_.prefill_pool_end_bytes_ = tp_.next_prefill_pool_end;
    if (plan_.phase == 0u) rt_.prefill_arena_end_bytes_ = tp_.needed_arena_bytes;

    const uintptr_t cur_va = uintptr_t(rt_.table_.stream_arena_ptr());
    if (cur_va != rt_.pool_valid_va_base_) {
      rt_.clear_pool_valid_contents();
      rt_.pool_valid_va_base_ = cur_va;
    }
    rt_.drop_pool_validity_past(rt_.table_.stream_arena_mapped_bytes());
    if (plan_.phase == 0u) {
      // A valid slot survives unless the arena or another pool slot (any slot but its own, same place and size)
      // overlaps it.
      std::vector<KeyedSpanOverlapExcept::Item> slot_items;
      slot_items.reserve(tp_.pool_slots.size());
      for (const PoolSlot& slot : tp_.pool_slots) {
        slot_items.push_back({int64_t(slot.tid), slot.offset, slot.offset + slot.bytes});
      }
      const KeyedSpanOverlapExcept slot_index(std::move(slot_items));
      for (auto it = rt_.pool_valid_contents_.begin(); it != rt_.pool_valid_contents_.end();) {
        const size_t lo = it->second.offset;
        const size_t hi = lo + it->second.bytes;
        const size_t bytes = it->second.bytes;
        bool clobbered = (lo < tp_.needed_arena_bytes);
        if (!clobbered) {
          // Slot spans carry hi = offset + bytes, so hi - lo gives a slot's bytes back exactly.
          clobbered = slot_index.any_other(int64_t(it->first), lo, hi, [&](const KeyedSpanOverlapExcept::Item& s) {
            return s.lo == lo && s.hi - s.lo == bytes;
          });
        }
        if (clobbered) it = rt_.erase_pool_valid_it(it);
        else ++it;
      }
    } else if (plan_.phase == 1u) {
      for (auto it = rt_.pool_valid_contents_.begin(); it != rt_.pool_valid_contents_.end();) {
        const auto dit = rt_.decode_pool_layout_.find(it->first);
        if (dit == rt_.decode_pool_layout_.end() || dit->second.offset != it->second.offset ||
            dit->second.bytes != it->second.bytes) {
          it = rt_.erase_pool_valid_it(it);
        } else {
          ++it;
        }
      }
    }
    if (!inplace_scratch_ranges_.empty()) {
      for (auto it = rt_.pool_valid_contents_.begin(); it != rt_.pool_valid_contents_.end();) {
        const size_t lo = it->second.offset;
        const size_t hi = lo + it->second.bytes;
        bool clobbered = false;
        for (const auto& [slo, shi] : inplace_scratch_ranges_) {
          if (lo < shi && slo < hi) {
            clobbered = true;
            break;
          }
        }
        if (clobbered) it = rt_.erase_pool_valid_it(it);
        else ++it;
      }
    }
    for (int tid : dropped_d2d_tids_) rt_.erase_pool_valid_tid(tid);
    for (const auto& slot : inplace_valid_pool_slots_) rt_.mark_pool_contents_valid(slot.tid, slot.offset, slot.bytes);
    if (plan_.phase == 1u && !rt_.last_promoted_tids_.empty()) {
      for (int tid : rt_.last_promoted_tids_) {
        const auto vit = rt_.pool_valid_contents_.find(tid);
        if (vit != rt_.pool_valid_contents_.end()) {
          ++rt_.last_load_diag_.promoted_in_place_count;
          rt_.last_load_diag_.promoted_in_place_bytes += vit->second.bytes;
        }
      }
    }
    rt_.last_promoted_tids_.clear();
    if (plan_.phase == 0u && !tp_.high_zone_surviving.empty()) {
      std::unordered_map<int, StepExecutor::HighZoneSource> hz_sources;
      hz_sources.reserve(tp_.high_zone_surviving.size());
      for (const auto& [tid, slot] : tp_.high_zone_surviving) hz_sources[tid] = {slot.offset, slot.bytes};
      rt_.executor_.set_high_zone_sources(std::move(hz_sources));
    } else {
      rt_.executor_.clear_high_zone_sources();
    }

    std::unordered_map<int, size_t> cur_fixed_draft_bytes;
    for (const auto& sp : rt_.fixed_resident_holds_) {
      if (sp.object >= 0 && rt_.table_.get(sp.object).kind == ObjectClass::kv_draft) {
        cur_fixed_draft_bytes[sp.object] += sp.bytes;
      }
    }
    for (size_t i = 0; i < rt_.table_.size(); ++i) {
      const int tid = int(i);
      const auto& rec = rt_.table_.get(tid);
      if (rec.kind != ObjectClass::kv_draft) continue;
      const bool kept_fixed =
          cur_fixed_draft_bytes.count(tid) != 0 && prev_fixed_draft_bytes.count(tid) != 0 &&
          retired_fixed_tids_.count(tid) == 0 && cur_fixed_draft_bytes[tid] >= prev_fixed_draft_bytes[tid];
      const bool kept_pool = rec.is_pool_resident() && rt_.pool_valid_contents_.count(tid) != 0;
      const bool kept_host = rt_.host_read_tids_.count(tid) != 0 && prev_host_read_tids.count(tid) != 0;
      if (!kept_fixed && !kept_pool && !kept_host) {
        rt_.kv_draft_epoch_[tid] = rt_.next_kv_draft_epoch_++;
      }
    }
  }
  if (plan_.phase == 1u) {
    rt_.decode_resident_specs_ = rt_.resident_holds_;
    rt_.decode_resident_tids_.clear();
    rt_.last_decode_resident_holds_.clear();
    for (const auto& p : rt_.resident_holds_) {
      if (p.object < 0 || p.bytes == 0) continue;
      rt_.decode_resident_tids_.insert(p.object);
      if (is_weight_object_class(rt_.table_.get(p.object).kind)) {
        rt_.last_decode_resident_holds_.push_back(p);
      }
    }
  }
  if (!pending_async_evict_segments_.empty()) {
    const auto t_arm0 = vmm::Clock::now();
    rt_.arm_async_evictions(std::move(pending_async_evict_segments_));
    rt_.last_load_diag_.async_evict_arm_ms = vmm::elapsed_ms(t_arm0);
    pending_async_evict_segments_.clear();
  }
}

void PhaseSwitch::issue_post_commit_copies() {
  if (!tp_.simulate_pools) return;
  const size_t gran = rt_.dev_pool_.granule();
  const bool rows_paged = (rt_.active_classes_mask_ & object_class_bit(ObjectClass::row_result)) != 0u;
  const bool warm = plan_.phase == 0u && (rows_paged || (tp_.ws_active && tp_.next_shared_pool_enabled));
  const auto pool = rt_.dev_pool_.usage();
  const size_t mapped = rt_.table_.total_mapped_device_bytes();
  const size_t peers = rt_.other_session_device_bytes(plan_.session_id);
  const size_t active = std::min(pool.lent, mapped - std::min(mapped, peers));
  size_t keep = tp_.device.idle_target(active, tp_.arena_mapped_target, pool.idle, gran, warm);
  if (keep > pool.idle) {
    rt_.dev_pool_.prewarm(size_add(pool.lent, keep));
  } else {
#if defined(_WIN32)
    // Desktop pressure can increase even between translation and commit.
    const size_t required = tp_.device.idle_target(active, tp_.arena_mapped_target, pool.idle, gran, false);
    size_t fr = 0, tot = 0;
    if (keep > required && gpu_memory(&fr, &tot))
      keep = std::min(keep, prefill_warm_trim_target(pool.created(), pool.lent, pool.idle, pool.lent + required,
                                                    gran, fr, wddm_budget_reserve(fr, kPagedFloor)));
#endif
    if (keep < pool.idle) rt_.dev_pool_.trim(keep);
  }
  const size_t host_cap = rt_.host_pool_.cap_bytes();
  const size_t host_pool_cap_after_stage =
      (host_cap < std::numeric_limits<size_t>::max() && host_cap > tp_.sim_stage_ring_bytes)
          ? (host_cap - tp_.sim_stage_ring_bytes)
          : host_cap;
  rt_.table_.free_transient_host_spans();
  // When entering decode (phase=1), the prior prefill stage_ring is no longer needed; release it before stepC
  // allocates the WC bounce ring when live pinned usage is close to the ceiling.
  if (plan_.phase == 1u && rt_.executor_.stage_ring_bytes() > 0 &&
      live_pinned_ceiling_ < std::numeric_limits<size_t>::max()) {
    const size_t cur_pin =
        rt_.host_pool_.created_bytes() + rt_.transfer_engine_.total_accounted_pinned_bytes();
    if (cur_pin + (size_t(64) << 20) > live_pinned_ceiling_) {
      const auto t_sr0 = vmm::Clock::now();
      rt_.executor_.release_stage_ring();
      rt_.last_load_diag_.stage_ring_ms += vmm::elapsed_ms(t_sr0);
    }
  }
  try {
    if (!tp_.keep_resident_holds) {
      const auto t_sc0 = vmm::Clock::now();
      std::vector<int> to_release_host;
      bool any_h2d_async = false;
      bool used_wc_ring = false;
      for (const auto& sp : rt_.resident_holds_) {
        const int tid = sp.object;
        if (tid < 0 || sp.bytes == 0) continue;
        const auto& rec = rt_.table_.get(tid);
        if (!is_weight_object_class(rec.kind) || !rec.release_host_on_move || !rec.has_host_backing() ||
            rec.external_host) {
          continue;
        }
        const size_t len = rec.logical_bytes > 0 ? rec.logical_bytes : sp.bytes;
        if (len == 0 || !rec.host_range_valid(0, len)) continue;
        const bool already_valid =
            rec.is_pool_resident() ? rt_.is_pool_contents_valid(tid, len) : rt_.is_runtime_populated(tid, len);
        if (!already_valid) {
          if (!rt_.table_.device_range_resident_or_bound(tid, 0, len)) continue;
          rt_.ensure_transition_streams();
          uint8_t* dev_dst = rt_.table_.current_device_ptr(tid, 0, len);
          if (rec.host_tier == HostTier::pageable) {
            try {
              rt_.transfer_engine_.copy_pageable_h2d(dev_dst, rec.host_ptr(), len, rt_.h2d_stream_, /*parallel=*/true);
            } catch (const OutOfHostMemory&) {
              (void)cudaGetLastError();
              rt_.note_pinned_oom();
              if (plan_.phase == 1u && rt_.executor_.stage_ring_bytes() > 0) {
                const auto t_sr0 = vmm::Clock::now();
                rt_.executor_.release_stage_ring();
                rt_.last_load_diag_.stage_ring_ms += vmm::elapsed_ms(t_sr0);
              }
              rt_.transfer_engine_.release_transient_bounces();
              rt_.transfer_engine_.release_d2h_ring();
              rt_.transfer_engine_.release_wb_bounce();
              rt_.trim_host_pool_reclaiming(0, &rt_.load_vmm_stats_);
              rt_.transfer_engine_.copy_pageable_h2d(dev_dst, rec.host_ptr(), len, rt_.h2d_stream_, /*parallel=*/true);
            }
            used_wc_ring = true;
            any_h2d_async = true;
          } else {
            CK(cudaMemcpyAsync(dev_dst, rec.host_ptr(), len, cudaMemcpyHostToDevice, rt_.h2d_stream_));
            any_h2d_async = true;
          }
          if (rec.is_pool_resident()) {
            rt_.mark_pool_contents_valid(tid, rec.resident_pool_offset, len);
          } else {
            rt_.mark_runtime_populated(tid, len);
          }
          ++rt_.last_load_diag_.stepc_count;
          rt_.last_load_diag_.stepc_bytes += len;
        }
        to_release_host.push_back(tid);
      }
      if (any_h2d_async && rt_.h2d_stream_) {
        CK(cudaStreamSynchronize(rt_.h2d_stream_));
        if (used_wc_ring) rt_.transfer_engine_.clear_wc_ring_pending();
      }
      rt_.last_load_diag_.stepc_h2d_ms = vmm::elapsed_ms(t_sc0);
      {
        for (int tid : to_release_host) {
          rt_.table_.release_host_backing(tid, &rt_.load_vmm_stats_);
        }
        const auto t_rt0 = vmm::Clock::now();
        TidFlags cur_res_tids(rt_.table_.size());
        for (const auto& sp : rt_.resident_holds_) cur_res_tids.insert(sp.object);
        std::vector<int> demote_ids;
        for (size_t i = 0; i < rt_.table_.size(); ++i) {
          const int tid = int(i);
          if (cur_res_tids.contains(tid) || rt_.has_pending_eviction_for_object(tid)) continue;
          const auto& rec = rt_.table_.get(tid);
          if (!is_weight_object_class(rec.kind) || rec.external_host) continue;
          if (rec.host_tier == HostTier::pinned && rec.planned_host_pageable == 1) {
            demote_ids.push_back(tid);
          }
        }
        auto batch_copy = [this](const ObjectTable::HostCopySpan* spans, size_t count) {
          std::vector<HostTransferEngine::CopySpan> tmp(count);
          for (size_t i = 0; i < count; ++i) tmp[i] = {spans[i].dst, spans[i].src, spans[i].bytes};
          rt_.transfer_engine_.parallel_memcpy_batch(tmp.data(), tmp.size());
        };
        if (!demote_ids.empty()) {
          rt_.table_.retier_host_backing_batch(demote_ids, HostTier::pageable, &rt_.load_vmm_stats_, batch_copy);
        }
        std::vector<int> required_promote_ids;
        std::vector<int> optional_promote_ids;
        TidFlags seen_promote(rt_.table_.size());
        const size_t hard_promote_cap = rt_.host_pool_.cap_bytes();
        const size_t eff_promote_cap = host_pool_live_cap();
        const size_t promote_base_lent = rt_.active_host_lent_bytes();
        const size_t promote_free_backed = rt_.table_.pinned_span_free_bytes();
        size_t promote_raw = 0;
        auto consider_promote = [&](int tid, bool required_streamed_pinned) {
          if (tid < 0 || !seen_promote.insert(tid)) return;
          if (cur_res_tids.contains(tid) || rt_.has_pending_eviction_for_object(tid)) return;
          const auto& rec = rt_.table_.get(tid);
          if (!is_weight_object_class(rec.kind) || rec.external_host) return;
          if (rec.host_tier == HostTier::pageable && rec.planned_host_pageable == 0) {
            const size_t aligned = vmm::round_up(rec.logical_bytes, size_t(256));
            const size_t next_raw = promote_raw + aligned;
            const size_t net_new = next_raw > promote_free_backed ? (next_raw - promote_free_backed) : 0;
            const size_t cap = required_streamed_pinned ? hard_promote_cap : eff_promote_cap;
            if (rec.kind == ObjectClass::expert_group && cap < std::numeric_limits<size_t>::max() &&
                promote_base_lent + vmm::round_up(net_new, gran) > cap) {
              return;
            }
            promote_raw = next_raw;
            if (required_streamed_pinned) required_promote_ids.push_back(tid);
            else optional_promote_ids.push_back(tid);
          }
        };
        if (plan_.phase == 0u) {
          for (const auto& p : rt_.lists_.pull_before_first) {
            if (p.bytes > 0) consider_promote(p.object, /*required_streamed_pinned=*/true);
          }
          for (const auto& st : rt_.lists_.steps) {
            for (const auto& p : st.pull_for_next) {
              if (p.bytes > 0) consider_promote(p.object, /*required_streamed_pinned=*/true);
            }
          }
        }
        for (int tid : rt_.host_read_tids_) {
          consider_promote(tid, /*required_streamed_pinned=*/false);
        }
        if (!required_promote_ids.empty()) {
          try {
            rt_.table_.retier_host_backing_batch(required_promote_ids, HostTier::pinned, &rt_.load_vmm_stats_,
                                                 batch_copy);
          } catch (const OutOfHostMemory&) {
            size_t rem_bytes = 0;
            std::vector<int> remaining_ids;
            for (int tid : required_promote_ids) {
              const auto& r = rt_.table_.get(tid);
              if (r.host_tier == HostTier::pageable) {
                remaining_ids.push_back(tid);
                rem_bytes += r.logical_bytes;
              }
            }
            if (!remaining_ids.empty()) {
              reclaim_pinned_for_prefill(rem_bytes, /*post_commit=*/true, remaining_ids);
              try {
                rt_.table_.retier_host_backing_batch(remaining_ids, HostTier::pinned, &rt_.load_vmm_stats_,
                                                     batch_copy);
              } catch (const OutOfHostMemory&) {
                // StepExecutor::issue_pull streams runtime-spilled HostTier::pageable weights bit-identically via
                // copy_h2d_host_aware (pageable_direct), and fill_live_host_tier reports their true tier to
                // PlanAllocator for the next plan.
                (void)cudaGetLastError();
                rt_.note_pinned_oom();
              }
            }
          }
        }
        if (!optional_promote_ids.empty()) {
          try {
            rt_.table_.retier_host_backing_batch(optional_promote_ids, HostTier::pinned, &rt_.load_vmm_stats_,
                                                 batch_copy);
          } catch (const OutOfHostMemory&) {
            // Optional host_read promotions can safely remain pageable; fill_live_host_tier reports the live tier.
            (void)cudaGetLastError();
          }
        }
        const size_t idle_pg = rt_.table_.pageable_span_idle_bytes();
        if (idle_pg > 0) {
          const ProcessMemorySample pm = sample_process_memory();
          size_t keep_lim = size_t(6) << 30;
          if (pm.total_phys_bytes > 0) {
            keep_lim = std::min(size_t(pm.avail_phys_bytes) / 2u, size_t(pm.total_phys_bytes) / 4u);
          } else if (rt_.table_.weight_pageable_host_bytes() > (size_t(8) << 30)) {
            keep_lim = size_t(1) << 30;
          }
          if (idle_pg > keep_lim) {
            (void)rt_.table_.reclaim_host_span_pool(HostTier::pageable, idle_pg - keep_lim);
          }
        }
        rt_.last_load_diag_.retier_ms += vmm::elapsed_ms(t_rt0);
      }
    }
    const size_t live_weight_pinned = rt_.table_.weight_pinned_host_bytes();
    const size_t desired_pool = std::max(live_weight_pinned + tp_.sim_host_peak,
                                         live_weight_pinned + tp_.pers_host_total + tp_.non_pers_host_peak);
    const size_t eff_host_cap = std::min(host_cap, live_pinned_ceiling_);
    const size_t plan_pin_cap =
        (plan_.host_peak_bytes > 0) ? size_t(plan_.host_peak_bytes) : std::numeric_limits<size_t>::max();
    const size_t warm_pin_cap =
        (plan_pin_cap < std::numeric_limits<size_t>::max())
            ? std::max(plan_pin_cap, rt_.reserved_host_pool_bytes_)
            : std::numeric_limits<size_t>::max();
    const size_t tight_pin_cap = std::min(eff_host_cap, warm_pin_cap);
    if (plan_.phase == 0u && tp_.sim_stage_ring_bytes > 0) {
      const size_t cur_ring = rt_.executor_.stage_ring_bytes();
      const bool ring_fits_cap =
          (tight_pin_cap == std::numeric_limits<size_t>::max()) || (desired_pool + cur_ring <= tight_pin_cap);
      const bool need_realloc_ring =
          (cur_ring < tp_.sim_stage_ring_bytes) || (cur_ring > tp_.sim_stage_ring_bytes && !ring_fits_cap);
      if (need_realloc_ring) {
        rt_.transfer_engine_.release_transient_bounces();
        const auto t_sr0 = vmm::Clock::now();
        rt_.executor_.release_stage_ring();
        rt_.last_load_diag_.stage_ring_ms += vmm::elapsed_ms(t_sr0);
        const size_t created = rt_.host_pool_.created_bytes();
        const size_t lent = rt_.active_host_lent_bytes();
        const size_t unlent = created > lent ? (created - lent) : 0;
        const size_t trim_cap =
            (tight_pin_cap < std::numeric_limits<size_t>::max() && tight_pin_cap > tp_.sim_stage_ring_bytes)
                ? std::min(host_pool_cap_after_stage, tight_pin_cap - tp_.sim_stage_ring_bytes)
                : host_pool_cap_after_stage;
        if (trim_cap < std::numeric_limits<size_t>::max()) {
          if (created > trim_cap) {
            rt_.trim_host_pool_reclaiming(trim_cap > lent ? (trim_cap - lent) : 0, &rt_.load_vmm_stats_);
          }
        } else if (unlent > 0) {
          const size_t keep_idle =
              host_ram_pressure_high(rt_.active_pageable_lent_bytes())
                  ? (desired_pool > lent ? (desired_pool - lent) : 0)
                  : (unlent > tp_.sim_stage_ring_bytes ? (unlent - tp_.sim_stage_ring_bytes) : 0);
          rt_.trim_host_pool_reclaiming(keep_idle, &rt_.load_vmm_stats_);
        }
      }
      // Enforce live_pinned_ceiling_ BEFORE cudaHostAlloc(stage_ring) so host_pool + stage_ring never
      // exhausts WDDM driver command-buffer headroom needed by subsequent bind copies and events.
      if (live_pinned_ceiling_ < std::numeric_limits<size_t>::max()) {
        const size_t cur_pin =
            rt_.host_pool_.created_bytes() + rt_.transfer_engine_.total_accounted_pinned_bytes();
        const size_t cur_ring_now = rt_.executor_.stage_ring_bytes();
        const size_t ring_delta =
            tp_.sim_stage_ring_bytes > cur_ring_now ? (tp_.sim_stage_ring_bytes - cur_ring_now) : 0;
        if (ring_delta > 0 && cur_pin + ring_delta > live_pinned_ceiling_) {
          reclaim_pinned_for_prefill(cur_pin + ring_delta - live_pinned_ceiling_, /*post_commit=*/true, {},
                                     /*record_oom=*/false);
        }
      }
      const size_t post_reclaim_pin =
          rt_.host_pool_.created_bytes() + rt_.transfer_engine_.total_accounted_pinned_bytes();
      const size_t cur_ring_after = rt_.executor_.stage_ring_bytes();
      const size_t non_ring_pin = post_reclaim_pin > cur_ring_after ? (post_reclaim_pin - cur_ring_after) : 0;
      const size_t live_ring_room =
          (live_pinned_ceiling_ < std::numeric_limits<size_t>::max())
              ? (live_pinned_ceiling_ > non_ring_pin ? std::max(tp_.sim_stage_ring_bytes, live_pinned_ceiling_ - non_ring_pin)
                                                     : tp_.sim_stage_ring_bytes)
              : std::numeric_limits<size_t>::max();
      const size_t plan_ring_room =
          (tight_pin_cap < std::numeric_limits<size_t>::max())
              ? (tight_pin_cap > desired_pool ? std::max(tp_.sim_stage_ring_bytes, tight_pin_cap - desired_pool)
                                              : tp_.sim_stage_ring_bytes)
              : std::numeric_limits<size_t>::max();
      const size_t ring_max = std::min(live_ring_room, plan_ring_room);
      const auto t_sr1 = vmm::Clock::now();
      try {
        rt_.executor_.preallocate_stage_ring(rt_.lists_, ring_max);
      } catch (...) {
        (void)cudaGetLastError();
        // Reclaim every recreatable pinned transfer buffer and idle host pool page before retrying at exact need.
        try {
          rt_.drain_evictions();
        } catch (...) {
        }
        rt_.transfer_engine_.release_transient_bounces();
        rt_.transfer_engine_.release_wc_ring();
        rt_.transfer_engine_.release_d2h_ring();
        rt_.transfer_engine_.release_wb_bounce();
        rt_.trim_host_pool_reclaiming(0, &rt_.load_vmm_stats_);
        try {
          rt_.executor_.preallocate_stage_ring(rt_.lists_, tp_.sim_stage_ring_bytes);
        } catch (...) {
          reclaim_pinned_for_prefill(tp_.sim_stage_ring_bytes, /*post_commit=*/true);
          rt_.executor_.preallocate_stage_ring(rt_.lists_, tp_.sim_stage_ring_bytes);
        }
      }
      rt_.last_load_diag_.stage_ring_ms += vmm::elapsed_ms(t_sr1);
    } else if (rt_.executor_.stage_ring_bytes() > 0 &&
               ((plan_.phase == 1u &&
                 std::any_of(tp_.host_read_kv_tids.begin(), tp_.host_read_kv_tids.end(),
                             [&](int tid) { return rt_.table_.get(tid).planned_host_pageable != 1; })) ||
                (tight_pin_cap < std::numeric_limits<size_t>::max() &&
                 desired_pool + rt_.executor_.stage_ring_bytes() > tight_pin_cap))) {
      const auto t_sr0 = vmm::Clock::now();
      rt_.executor_.release_stage_ring();
      rt_.last_load_diag_.stage_ring_ms += vmm::elapsed_ms(t_sr0);
    }
    if (rt_.transfer_engine_.transient_bounce_bytes() > 0 && tight_pin_cap < std::numeric_limits<size_t>::max() &&
        desired_pool + rt_.executor_.stage_ring_bytes() + rt_.transfer_engine_.transient_bounce_bytes() >
            tight_pin_cap) {
      rt_.transfer_engine_.release_transient_bounces();
    }
    const size_t cur_outside_pin = rt_.transfer_engine_.total_accounted_pinned_bytes();
    const size_t tight_pool_cap =
        (tight_pin_cap < std::numeric_limits<size_t>::max())
            ? (tight_pin_cap > cur_outside_pin ? (tight_pin_cap - cur_outside_pin) : 0)
            : host_pool_cap_after_stage;
    const size_t eff_prewarm_cap = std::min(host_pool_cap_after_stage, tight_pool_cap);
    const size_t prewarm_target = std::min(desired_pool, eff_prewarm_cap);
    if (prewarm_target > rt_.host_pool_.created_bytes()) {
      try {
        rt_.host_pool_.prewarm(prewarm_target, &rt_.load_vmm_stats_);
      } catch (const OutOfHostMemory&) {
        (void)cudaGetLastError();
      }
    } else if (tight_pool_cap < std::numeric_limits<size_t>::max() && rt_.host_pool_.created_bytes() > tight_pool_cap) {
      const size_t lent = rt_.active_host_lent_bytes();
      const size_t keep_idle = tight_pool_cap > lent ? (tight_pool_cap - lent) : 0;
      rt_.trim_host_pool_reclaiming(keep_idle, &rt_.load_vmm_stats_);
    } else if ((plan_.phase == 0u || plan_.phase == 1u) && host_ram_pressure_high(rt_.active_pageable_lent_bytes())) {
      const size_t lent = rt_.active_host_lent_bytes();
      const size_t keep_idle = prewarm_target > lent ? (prewarm_target - lent) : 0;
      if (rt_.host_pool_.created_bytes() > lent + keep_idle + (size_t(256) << 20)) {
        rt_.trim_host_pool_reclaiming(keep_idle, &rt_.load_vmm_stats_);
      }
    }
    for (int tid : tp_.host_read_kv_tids) {
      const auto& rec = rt_.table_.get(tid);
      if (!rec.external_host && rec.logical_bytes > 0) {
        const HostTier dst_tier = (rec.planned_host_pageable == 1) ? HostTier::pageable : HostTier::pinned;
        const auto sit = tp_.active_spans_by_tid.find(tid);
        const bool has_sparse = (sit != tp_.active_spans_by_tid.end() && !sit->second.empty());
        auto setup_host_read_kv = [&] {
          const auto& cur = rt_.table_.get(tid);
          if (has_sparse && !preserve_resident_kv_ && cur.has_host_backing()) {
            size_t want_gran = 0;
            for (const StepPiece& sp : sit->second) want_gran += vmm::round_up(sp.bytes, gran);
            if (cur.host_mapped_bytes > want_gran + gran) {
              rt_.table_.release_host_backing(tid, &rt_.load_vmm_stats_);
            }
          }
          if (rt_.table_.get(tid).host_tier != HostTier::none && rt_.table_.get(tid).host_tier != dst_tier) {
            rt_.table_.retier_host_backing(tid, dst_tier, &rt_.load_vmm_stats_);
          }
          if (has_sparse) {
            for (const StepPiece& sp : sit->second) {
              rt_.table_.ensure_host_backing_range(tid, sp.offset, sp.bytes, dst_tier, &rt_.load_vmm_stats_);
              if (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state) {
                rt_.table_.add_host_valid_range(tid, sp.offset, sp.bytes);
              }
            }
          } else {
            rt_.table_.ensure_host_backing_range(tid, 0, rec.logical_bytes, dst_tier, &rt_.load_vmm_stats_);
            if (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state) {
              rt_.table_.add_host_valid_range(tid, 0, rec.logical_bytes);
            }
          }
        };
        try {
          try {
            setup_host_read_kv();
          } catch (const OutOfHostMemory&) {
            if (dst_tier != HostTier::pinned) throw;
            size_t want_bytes = rec.logical_bytes;
            if (has_sparse) {
              want_bytes = 0;
              for (const StepPiece& sp : sit->second) want_bytes += vmm::round_up(sp.bytes, gran);
            }
            if (plan_.phase == 0u) {
              reclaim_pinned_for_prefill(want_bytes, /*post_commit=*/true, tp_.host_read_kv_tids);
            } else {
              rt_.reclaim_emergency_pinned_memory(want_bytes + (size_t(128) << 20), /*release_stage_ring=*/true);
            }
            setup_host_read_kv();
          }
        } catch (const std::exception& e) {
          throw std::runtime_error(std::string(e.what()) + " [host_read_kv=" + rec.name +
                                   " tier=" + (dst_tier == HostTier::pageable ? "pageable" : "pinned") +
                                   " n_kv_tids=" + std::to_string(tp_.host_read_kv_tids.size()) +
                                   " host_lent=" + std::to_string(rt_.host_pool_.lent_bytes() >> 20) + "MiB" +
                                   " host_created=" + std::to_string(rt_.host_pool_.created_bytes() >> 20) + "MiB" +
                                   " w_pin=" + std::to_string(rt_.table_.weight_pinned_host_bytes() >> 20) + "MiB" +
                                   " w_pg=" + std::to_string(rt_.table_.weight_pageable_host_bytes() >> 20) + "MiB]");
        }
      }
    }
    if (plan_.phase == 0u) {
      const auto t_swb0 = vmm::Clock::now();
      for (const auto& [tid, max_end] : tp_.non_pers_max_wb) rt_.table_.set_host_scratch_hint(tid, max_end);
      const size_t scratch_cap = std::min(host_pool_cap_after_stage, tight_pool_cap);
      if (tp_.non_pers_host_peak > 0 && live_weight_pinned + tp_.pers_host_total < scratch_cap) {
        const size_t scratch_target =
            std::min(tp_.non_pers_host_peak, scratch_cap - (live_weight_pinned + tp_.pers_host_total));
        if (scratch_target > 0) {
          try {
            rt_.table_.prewarm_transient_pinned_scratch(scratch_target, nullptr);
          } catch (const OutOfHostMemory&) {
            (void)cudaGetLastError();
          }
        }
      }
      for (const auto& [tid, ranges] : tp_.pers_wb_ranges) {
        const auto& prec = rt_.table_.get(tid);
        HostTier wb_tier = (prec.planned_host_pageable == 1) ? HostTier::pageable : HostTier::pinned;
        if (prec.has_host_backing() && !prec.external_host && prec.host_tier != wb_tier) {
          if (wb_tier == HostTier::pageable) {
            rt_.table_.retier_host_backing(tid, HostTier::pageable, &rt_.load_vmm_stats_);
          } else {
            // Keep already-pageable persistent write-back state in pageable instead of colliding on tier mismatch.
            wb_tier = prec.host_tier;
          }
        }
        for (const auto& [lo, hi] : ranges) {
          if (hi <= lo) continue;
          try {
            rt_.table_.ensure_host_backing_range(tid, lo, hi - lo, wb_tier, nullptr);
          } catch (const OutOfHostMemory&) {
            if (wb_tier != HostTier::pinned) throw;
            reclaim_pinned_for_prefill(hi - lo, /*post_commit=*/true, {tid});
            try {
              rt_.table_.ensure_host_backing_range(tid, lo, hi - lo, wb_tier, nullptr);
            } catch (const OutOfHostMemory&) {
              (void)cudaGetLastError();
              rt_.note_pinned_oom();
              wb_tier = HostTier::pageable;
              if (rt_.table_.get(tid).has_host_backing() &&
                  rt_.table_.get(tid).host_tier != HostTier::pageable) {
                rt_.table_.retier_host_backing(tid, HostTier::pageable, &rt_.load_vmm_stats_);
              }
              rt_.table_.ensure_host_backing_range(tid, lo, hi - lo, wb_tier, nullptr);
            }
          }
        }
      }
      rt_.last_load_diag_.scratch_wb_ms += vmm::elapsed_ms(t_swb0);
    }
  } catch (...) {
    rt_.reclaim_transient_pinned_memory();
    throw;
  }
}

}  // namespace flyx::cuda::paged
