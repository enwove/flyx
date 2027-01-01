// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/phase_switch.h"
#include "backends/cuda/runtime/checked_size.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/flat_key_set.h"
#include "backends/cuda/runtime/paged/granule_runs.h"
#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/paged_home.h"
#include "backends/cuda/runtime/paged/span_overlap.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "backends/cuda/runtime/working_set.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

namespace flyx::cuda::paged {

// Named detail namespace for types embedded in PhaseSwitch's private nested structs (avoids -Wsubobject-linkage).
namespace phase_switch_detail {

struct PoolWaveEvict {
  int tid = -1;
  size_t old_off = 0, bytes = 0;
};
struct PoolWavePromote {
  int tid = -1;
  size_t new_off = 0, bytes = 0;
};
struct PoolD2dReloc {
  int tid = -1;
  size_t old_off = 0, new_off = 0, bytes = 0;
  bool is_kv = false, has_host_copy = false, scratch_used = false;
};
struct StagedD2d {
  PoolD2dReloc item;
  bool in_wave_bounce = false;
  std::vector<uint8_t> buf;
};

// Sorted index of pairwise-disjoint live source spans in the shared phase pool, used during in-place swaps to test
// whether a candidate destination overlaps any unread eviction or relocation source.
class ActiveSourceIndex {
 public:
  void rebuild(const std::vector<PoolWaveEvict>& wave_evict, const std::vector<PoolD2dReloc>& d2d_reloc) {
    active_src_.clear();
    active_src_.reserve(wave_evict.size() + d2d_reloc.size());
    for (const auto& ev : wave_evict) active_src_.push_back({ev.old_off, ev.old_off + ev.bytes, -1, false});
    for (const auto& d : d2d_reloc) active_src_.push_back({d.old_off, d.old_off + d.bytes, d.tid, false});
    std::sort(active_src_.begin(), active_src_.end(), [](const SrcSpan& a, const SrcSpan& b) { return a.lo < b.lo; });
    src_idx_by_tid_.clear();
    src_idx_by_tid_.reserve(d2d_reloc.size());
    for (size_t i = 0; i < active_src_.size(); ++i) {
      if (active_src_[i].tid >= 0) src_idx_by_tid_[active_src_[i].tid] = i;
    }
  }
  void mark_removed(int tid) noexcept {
    if (const auto sit = src_idx_by_tid_.find(tid); sit != src_idx_by_tid_.end()) active_src_[sit->second].removed = true;
  }
  bool blocked(size_t off, size_t len, int ignore_tid = -1) const noexcept {
    const size_t end = off + len;
    auto it = std::upper_bound(active_src_.begin(), active_src_.end(), off,
                               [](size_t val, const SrcSpan& s) { return val < s.hi; });
    for (; it != active_src_.end() && it->lo < end; ++it) {
      if (!it->removed && !(ignore_tid >= 0 && it->tid == ignore_tid)) return true;
    }
    return false;
  }

 private:
  struct SrcSpan {
    size_t lo = 0, hi = 0;
    int tid = -1;
    bool removed = false;
  };
  std::vector<SrcSpan> active_src_;
  std::unordered_map<int, size_t> src_idx_by_tid_;
};

}  // namespace phase_switch_detail

namespace {

using namespace phase_switch_detail;

constexpr size_t kNoCap = std::numeric_limits<size_t>::max();
constexpr size_t kAlign256 = 256u;
constexpr size_t kWaveBytes = size_t(32) << 20;
constexpr size_t kMinSelfOverlapChunk = size_t(64) << 10;
constexpr FenceStream kH2d = FenceStream::kH2DCritical;
constexpr FenceStream kD2h = FenceStream::kD2H;

constexpr size_t sat_sub(size_t a, size_t b) noexcept { return a > b ? (a - b) : 0; }
constexpr size_t align_up_256(size_t n) noexcept { return (n + (kAlign256 - 1u)) & ~(kAlign256 - 1u); }
inline bool ranges_overlap(size_t a0, size_t alen, size_t b0, size_t blen) noexcept {
  return spans_overlap(a0, a0 + alen, b0, b0 + blen);
}
bool overlaps_any_range(const std::vector<std::pair<size_t, size_t>>& ranges, size_t lo, size_t hi) noexcept {
  return std::any_of(ranges.begin(), ranges.end(),
                     [&](const auto& r) { return spans_overlap(lo, hi, r.first, r.second); });
}
bool exceeds_pinned_cap(size_t active_lent, size_t raw_bytes, size_t free_backed, size_t gran, size_t cap) noexcept {
  return cap < kNoCap && active_lent + vmm::round_up(sat_sub(raw_bytes, free_backed), gran) > cap;
}
bool is_persistent_kv_or_state(ObjectClass k) noexcept {
  return k == ObjectClass::kv_exact || k == ObjectClass::recurrent_state;
}
bool is_releasable_pinned_weight(const ObjectRecord& rec) noexcept {
  return is_weight_object_kind(rec.kind) && rec.release_host_on_move && rec.has_host_backing() &&
         rec.host_tier == HostTier::pinned;
}
HostTier planned_or_pinned_tier(const ObjectRecord& rec) noexcept {
  return rec.planned_host_tier == HostTier::pageable ? HostTier::pageable : HostTier::pinned;
}

template <class Fn>
void ignore_errors(Fn&& fn) noexcept {
  try {
    fn();
  } catch (...) {
  }
}

template <class Fn>
void ignore_host_oom(Fn&& fn) {
  try {
    fn();
  } catch (const OutOfHostMemory&) {
    (void)cudaGetLastError();
  }
}

struct ScopedAddMs {
  double& dst;
  vmm::Clock::time_point t0 = vmm::Clock::now();
  explicit ScopedAddMs(double& target) noexcept : dst(target) {}
  ~ScopedAddMs() { dst += vmm::elapsed_ms(t0); }
};

template <class T>
void compact_untaken(std::vector<T>& vec, const std::vector<uint8_t>& taken) {
  size_t w = 0;
  for (size_t i = 0; i < vec.size(); ++i) {
    if (!taken[i]) {
      if (w != i) vec[w] = std::move(vec[i]);
      ++w;
    }
  }
  vec.resize(w);
}

template <class Fn>
void for_each_pull(const StepLists& lists, Fn&& fn) {
  for (const auto& p : lists.pull_before_first) fn(p);
  for (const auto& st : lists.steps)
    for (const auto& p : st.pull_for_next) fn(p);
}

template <class Fn>
void for_each_hold(const std::vector<StepPiece>& a, const std::vector<StepPiece>& b, Fn&& fn) {
  for (const auto& sp : a) fn(sp);
  for (const auto& sp : b) fn(sp);
}

template <class Fn>
FenceRef run_arena_batch(TransferEngine& lanes, FenceStream lane, const std::vector<ArenaAccess>& acc, Fn&& body) {
  lanes.order_batch(lane, acc);
  body();
  return lanes.close_batch(lane, acc);
}

bool host_ram_pressure_high(size_t active_pageable_bytes) noexcept {
  const ProcessMemorySample pm = sample_process_memory();
  if (pm.total_phys_bytes > 0) {
    const size_t quarter = size_t(pm.total_phys_bytes) / 4u;
    return size_t(pm.avail_phys_bytes) < quarter || active_pageable_bytes > quarter;
  }
  return active_pageable_bytes > (size_t(8) << 30);
}

size_t total_live_pinned(const PagedRuntime& rt) noexcept {
  return rt.host_pool().created_bytes() + rt.transfer_engine().total_accounted_pinned_bytes();
}

void release_recreatable_pinned(PagedRuntime& rt, VmmStats* stats, bool drop_stage_ring) {
  if (drop_stage_ring) rt.executor().release_stage_ring();
  rt.transfer_engine().release_transient_buffers();
  rt.trim_host_pool_reclaiming(0, stats);
}

void ensure_host_backing_list(ObjectTable& table, const std::vector<std::pair<int, size_t>>& batch, HostTier tier,
                              VmmStats* stats) {
  if (batch.size() > 1) table.ensure_host_backing_batch(batch, tier, stats);
  else if (batch.size() == 1) table.ensure_host_backing_range(batch[0].first, 0, batch[0].second, tier, stats);
}

HostTier ensure_backing_immediate_spill(PagedRuntime& rt, VmmStats* stats, int tid, size_t lo, size_t len,
                                        HostTier tier) {
  if (tier == HostTier::pinned) {
    try {
      rt.objects().ensure_host_backing_range(tid, lo, len, HostTier::pinned, stats);
      return HostTier::pinned;
    } catch (const OutOfHostMemory&) {
      (void)cudaGetLastError();
      rt.note_pinned_oom();
      tier = HostTier::pageable;
    }
  }
  rt.objects().ensure_host_backing_range(tid, lo, len, tier, stats);
  return tier;
}

void enqueue_d2h_save(PagedRuntime& rt, int tid, size_t lo, size_t len, const uint8_t* dev_src, bool* any_async,
                      bool* any_issued = nullptr) {
  const auto& drec = rt.objects().get(tid);
  (void)rt.lanes().d2h([&](cudaStream_t lane) {
    const auto copy = copy_d2h_host_aware(rt.transfer_engine(), drec.host_ptr() + lo, drec.host_tier, dev_src, len, lane);
    if (any_async && !copy.destination_ready) *any_async = true;
  });
  if (any_issued) *any_issued = true;
  rt.objects().add_host_valid_range(tid, lo, len);
}

void enqueue_h2d_copy(PagedRuntime& rt, int tid, size_t lo, size_t len, const uint8_t* host_src, HostTier host_tier,
                      bool* any_async) {
  (void)rt.lanes().h2d([&](cudaStream_t lane) {
    const auto copy = copy_h2d_host_aware(rt.transfer_engine(), rt.objects().current_device_ptr(tid, lo, len),
                                          host_src, host_tier, len, lane);
    if (any_async && !copy.destination_ready) *any_async = true;
  });
}

bool has_pinned_host_read_kv(const ObjectTable& table, const std::vector<int>& host_read_kv_tids) {
  return std::any_of(host_read_kv_tids.begin(), host_read_kv_tids.end(),
                     [&](int tid) { return table.get(tid).planned_host_tier != HostTier::pageable; });
}

std::unordered_map<int, size_t> fixed_draft_bytes_by_tid(const ObjectTable& table,
                                                         const std::vector<StepPiece>& holds) {
  std::unordered_map<int, size_t> by_tid;
  for (const auto& sp : holds) {
    if (sp.object >= 0 && table.get(sp.object).kind == ObjectClass::kv_draft) by_tid[sp.object] += sp.bytes;
  }
  return by_tid;
}

const uint8_t* live_device_src(const ObjectTable& table, const TranslatedPlan& tp, int tid, size_t off, size_t len) {
  if (table.device_range_resident_or_bound(tid, off, len)) return table.current_device_ptr(tid, off, len);
  const auto hz_it = tp.prev_high_zone_single_copy.find(tid);
  if (hz_it != tp.prev_high_zone_single_copy.end() && off <= hz_it->second.bytes &&
      len <= hz_it->second.bytes - off && table.stream_arena_ptr() &&
      hz_it->second.offset + off + len <= tp.prev_arena_mapped) {
    return table.stream_arena_ptr() + hz_it->second.offset + off;
  }
  return nullptr;
}

void merge_granule_disjoint(std::vector<StepPiece>& spans, size_t gran) {
  if (spans.size() <= 1) return;
  std::sort(spans.begin(), spans.end(), [](const StepPiece& a, const StepPiece& b) {
    return a.offset != b.offset ? a.offset < b.offset : a.bytes < b.bytes;
  });
  std::vector<StepPiece> out;
  for (const StepPiece& sp : spans) {
    if (sp.bytes == 0) continue;
    if (!out.empty() && sp.offset / gran < (out.back().offset + out.back().bytes + gran - 1) / gran) {
      out.back().bytes = std::max(out.back().offset + out.back().bytes, sp.offset + sp.bytes) - out.back().offset;
      continue;
    }
    out.push_back(sp);
  }
  spans = std::move(out);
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
    if (tp.ws_active && st.workspace_bytes > 0 && st.workspace_arena_offset != kNoArenaOffset) {
      writes.push_back({st.workspace_arena_offset, st.workspace_arena_offset + st.workspace_bytes, int(si)});
    }
    add_pieces(st.allocate, int(si));
    add_pieces(st.pull_for_next, int(si));
  }
  return writes;
}

// Pack host backing in forward (layer, part, expert_first) order so StepExecutor's forward-layer pulls coalesce
// adjacent experts into large striped staging runs instead of fragmenting by reverse evict order.
void sort_forward_object_order(const ObjectTable& table, std::vector<std::pair<int, size_t>>& batch) {
  std::sort(batch.begin(), batch.end(), [&](const std::pair<int, size_t>& a, const std::pair<int, size_t>& b) {
    const auto& ra = table.get(a.first);
    const auto& rb = table.get(b.first);
    return std::tie(ra.owner_kind, ra.owner_index, ra.part, ra.expert_first, a.first) <
           std::tie(rb.owner_kind, rb.owner_index, rb.part, rb.expert_first, b.first);
  });
}

size_t unmapped_acquire_bytes(const ObjectTable& table, const std::vector<StepPiece>& to_acquire, size_t gran) {
  size_t hold_bytes = 0;
  std::unordered_map<int, std::vector<uint8_t>> counted;
  for (const auto& acq : to_acquire) {
    const std::vector<uint64_t>& mapped = table.get(acq.object).device_granules;
    std::vector<uint8_t>& seen = counted[acq.object];
    seen.resize(mapped.size(), 0);
    const size_t end_g = std::min(mapped.size(), (acq.offset + acq.bytes + gran - 1) / gran);
    for (size_t g = acq.offset / gran; g < end_g; ++g) {
      if (!mapped[g] && !seen[g]) {
        seen[g] = 1;
        hold_bytes += gran;
      }
    }
  }
  return hold_bytes;
}

// Overlap-safe device-to-device move inside the shared arena: a single copy when disjoint, else forward/backward
// non-overlapping chunks of |dst_off - src_off|.
void copy_arena_d2d(uint8_t* arena_base, size_t dst_off, size_t src_off, size_t bytes, cudaStream_t stream) {
  if (bytes == 0 || dst_off == src_off) return;
  const bool overlap = ranges_overlap(dst_off, bytes, src_off, bytes);
  const bool backward = overlap && dst_off > src_off;
  const size_t step = overlap ? (dst_off < src_off ? (src_off - dst_off) : (dst_off - src_off)) : bytes;
  for (size_t done = 0; done < bytes;) {
    const size_t chunk = std::min(step, bytes - done);
    const size_t off = backward ? (bytes - done - chunk) : done;
    CK(cudaMemcpyAsync(arena_base + dst_off + off, arena_base + src_off + off, chunk, cudaMemcpyDeviceToDevice,
                       stream));
    done += chunk;
  }
}

std::vector<std::pair<size_t, size_t>> build_free_arena_gaps(
    const std::vector<std::pair<size_t, size_t>>& stationary_live,
    const std::vector<PagedRuntime::PoolSlot>& inplace_valid, const std::vector<PoolWaveEvict>& wave_evict,
    const std::vector<PoolD2dReloc>& d2d_reloc, size_t arena_mapped) {
  std::vector<std::pair<size_t, size_t>> busy = stationary_live;
  busy.reserve(stationary_live.size() + inplace_valid.size() + wave_evict.size() + d2d_reloc.size());
  for (const auto& s : inplace_valid) busy.push_back({s.offset, s.offset + s.bytes});
  for (const auto& ev : wave_evict) busy.push_back({ev.old_off, ev.old_off + ev.bytes});
  for (const auto& d : d2d_reloc) busy.push_back({d.old_off, d.old_off + d.bytes});
  std::sort(busy.begin(), busy.end());
  std::vector<std::pair<size_t, size_t>> free_gaps;
  size_t cur = 0;
  for (const auto& [lo, hi] : busy) {
    if (const size_t alo = align_up_256(cur); lo > alo) free_gaps.push_back({alo, lo});
    if (hi > cur) cur = hi;
  }
  if (const size_t tail_lo = align_up_256(cur); arena_mapped > tail_lo) free_gaps.push_back({tail_lo, arena_mapped});
  return free_gaps;
}

std::vector<PoolD2dReloc> take_ready_d2d(std::vector<PoolD2dReloc>& d2d_reloc, ActiveSourceIndex& src_index,
                                         int scan_dir) {
  std::vector<PoolD2dReloc> ready;
  const size_t n_rel = d2d_reloc.size();
  std::vector<uint8_t> taken(n_rel, 0);
  for (size_t step = 0; step < n_rel; ++step) {
    const size_t i = (scan_dir & 1) ? (n_rel - 1u - step) : step;
    const PoolD2dReloc& cand = d2d_reloc[i];
    if (src_index.blocked(cand.new_off, cand.bytes, cand.tid)) continue;
    const bool self_ov = ranges_overlap(cand.new_off, cand.bytes, cand.old_off, cand.bytes);
    const size_t delta = cand.new_off < cand.old_off ? (cand.old_off - cand.new_off) : (cand.new_off - cand.old_off);
    if (!self_ov || delta >= kMinSelfOverlapChunk) {
      ready.push_back(cand);
      taken[i] = 1;
      src_index.mark_removed(cand.tid);
    }
  }
  if (!ready.empty()) compact_untaken(d2d_reloc, taken);
  return ready;
}

std::vector<PoolWavePromote> select_promote_wave(std::vector<PoolWavePromote>& wave_promote,
                                                 const ActiveSourceIndex& src_index, size_t limit) {
  std::vector<PoolWavePromote> chosen;
  size_t promote_bytes = 0, w = 0;
  for (size_t i = 0; i < wave_promote.size(); ++i) {
    if (promote_bytes < limit && !src_index.blocked(wave_promote[i].new_off, wave_promote[i].bytes)) {
      promote_bytes += wave_promote[i].bytes;
      chosen.push_back(wave_promote[i]);
    } else {
      if (w != i) wave_promote[w] = wave_promote[i];
      ++w;
    }
  }
  wave_promote.resize(w);
  return chosen;
}

std::vector<PoolWaveEvict> select_evict_wave(std::vector<PoolWaveEvict>& wave_evict,
                                             const std::vector<PoolWavePromote>& wave_promote,
                                             const std::vector<PoolD2dReloc>& d2d_reloc) {
  std::vector<PoolWaveEvict> chosen;
  if (wave_evict.empty()) return chosen;
  std::vector<SpanRange> pending_dsts;
  pending_dsts.reserve(wave_promote.size() + d2d_reloc.size());
  for (const auto& pr : wave_promote) pending_dsts.push_back({pr.new_off, pr.new_off + pr.bytes});
  for (const auto& d : d2d_reloc) pending_dsts.push_back({d.new_off, d.new_off + d.bytes});
  const SpanAnyIndex dst_index(pending_dsts);
  size_t evict_bytes = 0;
  std::vector<uint8_t> taken(wave_evict.size(), 0);
  for (int pass = 0; pass < 2 && evict_bytes < kWaveBytes; ++pass) {
    for (size_t i = 0; i < wave_evict.size() && evict_bytes < kWaveBytes; ++i) {
      if (taken[i] || (pass == 0 && !dst_index.any(wave_evict[i].old_off, wave_evict[i].old_off + wave_evict[i].bytes)))
        continue;
      if (!chosen.empty() && evict_bytes + wave_evict[i].bytes > kWaveBytes) continue;
      evict_bytes += wave_evict[i].bytes;
      chosen.push_back(wave_evict[i]);
      taken[i] = 1;
    }
  }
  if (!chosen.empty()) compact_untaken(wave_evict, taken);
  return chosen;
}

template <class Pred>
size_t min_bytes_index(const std::vector<PoolD2dReloc>& items, Pred&& pred) {
  size_t pick = items.size();
  for (size_t i = 0; i < items.size(); ++i) {
    if (pred(items[i]) && (pick == items.size() || items[i].bytes < items[pick].bytes)) pick = i;
  }
  return pick;
}

// Returns {index, pick_unblocked}: smallest unblocked item first, else smallest item with a host copy, else smallest.
std::pair<size_t, bool> pick_d2d_cycle_victim(const std::vector<PoolD2dReloc>& d2d_reloc,
                                              const ActiveSourceIndex& src_index) {
  size_t pick = min_bytes_index(d2d_reloc,
                                [&](const PoolD2dReloc& d) { return !src_index.blocked(d.new_off, d.bytes, d.tid); });
  const bool pick_unblocked = (pick < d2d_reloc.size());
  if (!pick_unblocked) {
    pick = min_bytes_index(d2d_reloc, [](const PoolD2dReloc& d) { return d.has_host_copy; });
    if (pick == d2d_reloc.size()) pick = min_bytes_index(d2d_reloc, [](const PoolD2dReloc&) { return true; });
  }
  return {pick, pick_unblocked};
}

void reclaim_idle_pageable_spans(ObjectTable& table) {
  const size_t idle_pg = table.pageable_span_idle_bytes();
  if (idle_pg == 0) return;
  const ProcessMemorySample pm = sample_process_memory();
  size_t keep_lim = size_t(6) << 30;
  if (pm.total_phys_bytes > 0) {
    keep_lim = std::min(size_t(pm.avail_phys_bytes) / 2u, size_t(pm.total_phys_bytes) / 4u);
  } else if (table.weight_pageable_host_bytes() > (size_t(8) << 30)) {
    keep_lim = size_t(1) << 30;
  }
  if (idle_pg > keep_lim) (void)table.reclaim_host_span_pool(HostTier::pageable, idle_pg - keep_lim);
}

std::string format_host_read_kv_error(const std::exception& e, const ObjectRecord& rec, HostTier dst_tier,
                                      size_t n_kv_tids, const PagePool& host_pool, const ObjectTable& table) {
  return std::string(e.what()) + " [host_read_kv=" + rec.name +
         " tier=" + (dst_tier == HostTier::pageable ? "pageable" : "pinned") +
         " n_kv_tids=" + std::to_string(n_kv_tids) +
         " host_lent=" + std::to_string(host_pool.lent_bytes() >> 20) + "MiB" +
         " host_created=" + std::to_string(host_pool.created_bytes() >> 20) + "MiB" +
         " w_pin=" + std::to_string(table.weight_pinned_host_bytes() >> 20) + "MiB" +
         " w_pg=" + std::to_string(table.weight_pageable_host_bytes() >> 20) + "MiB]";
}

}  // namespace

struct PhaseSwitch::ReservePlan {
  explicit ReservePlan(size_t table_size) : next_res_tids(table_size), async_evict_flags(table_size) {}
  std::vector<StepPiece> to_acquire, to_retire, retired_from_residency, relocated_persistent;
  TidFlags next_res_tids, async_evict_flags;
  bool can_use_arena_inplace = false, has_pinned_promote = false, has_stepc_pinned_release = false;
  std::vector<PoolWavePromote> wave_promote;
  std::vector<PoolWaveEvict> wave_evict;
  std::vector<PoolD2dReloc> d2d_reloc;
  std::vector<std::vector<std::pair<size_t, size_t>>> incoming_pulls;

  const std::vector<std::pair<size_t, size_t>>* pulled_ranges(int tid) const noexcept {
    if (tid < 0 || size_t(tid) >= incoming_pulls.size() || incoming_pulls[size_t(tid)].empty()) return nullptr;
    return &incoming_pulls[size_t(tid)];
  }
  bool is_streamed_pinned_retire(uint32_t phase, int tid, const ObjectRecord& rec) const noexcept {
    return phase == 0u && pulled_ranges(tid) != nullptr && rec.planned_host_tier == HostTier::pinned;
  }
};

struct PhaseSwitch::SwapState {
  SwapState(ReservePlan& rp_in, TransferEngine& lanes_in, uint8_t* base, size_t mapped)
      : rp(rp_in), lanes(lanes_in), arena_base(base), arena_mapped(mapped) {}
  ReservePlan& rp;
  TransferEngine& lanes;
  uint8_t* arena_base = nullptr;
  size_t arena_mapped = 0;
  ActiveSourceIndex src_index;
  std::vector<std::pair<size_t, size_t>> stationary_live;
  std::vector<StagedD2d> staged_d2d;
  // Only a relocation cycle with no free VRAM gap gets here. It can span multiple iterations, so keep its lease
  // through the last H2D completion.
  std::optional<HostTransferEngine::StagingLease> cycle;
  bool bounce_in_use = false, h2d_d2d_pending = false;
  size_t wave_bounce_cap = 0;
  uint8_t* wave_bounce = nullptr;

  void ensure_cycle_lease(HostTransferEngine& xfer) {
    if (!cycle) {
      cycle.emplace(xfer.lease_staging(size_t(16) << 20));
      wave_bounce = cycle->data();
      wave_bounce_cap = cycle->bytes();
    }
  }
  std::pair<uint8_t*, size_t> spare_bounce_slice() {
    if (h2d_d2d_pending) {
      lanes.sync(FenceStream::kH2DCritical);
      h2d_d2d_pending = false;
    }
    const size_t b_off = bounce_in_use ? (wave_bounce_cap / 2u) : 0u;
    return {wave_bounce ? wave_bounce + b_off : nullptr, wave_bounce_cap - b_off};
  }
};

void preserve_and_release_direct_holds(PagedRuntime& rt, bool preserve_resident_kv) {
  if (preserve_resident_kv && !rt.direct_holds_.empty()) {
    // The saves go on the runtime's D2H lane (TransferLanes::d2h), drained before the holds go.
    TransferLanes& lanes = rt.lanes();
    bool any_saved = false;
    try {
      for (const PagedObjectRange& held : paged_direct_ranges(rt.direct_held_end_, rt.direct_span_held_end_)) {
        const int tid = held.object;
        const ObjectRecord& rec = rt.table_.get(tid);
        if (!rec.persistent || !rec.device_ptr() || !is_persistent_kv_or_state(rec.kind)) continue;
        const size_t lo = held.lo, hi = std::min(held.hi, rec.va_bytes);
        if (hi <= lo || !rec.device_range_mapped(lo, hi - lo)) continue;
        const size_t len = hi - lo;
        const HostTier save_tier = rec.has_host_backing() ? rec.host_tier : HostTier::pinned;
        ensure_backing_or_spill({rt.table_, &rt.load_vmm_stats_, &rt.load_vmm_stats_}, tid, lo, len, save_tier, [&] {
          rt.reclaim_emergency_pinned_memory(len + (size_t(128) << 20));
          return true;
        });
        enqueue_d2h_save(rt, tid, lo, len, rec.device_ptr() + lo, /*any_async=*/nullptr, /*any_issued=*/&any_saved);
      }
      if (any_saved) lanes.sync(FenceStream::kD2H);
    } catch (...) {
      if (any_saved) {
        try {
          lanes.sync(FenceStream::kD2H);  // no save reads a hold released below
        } catch (...) {
          (void)cudaGetLastError();
        }
      }
      throw;
    }
  }
  rt.release_direct_kv_holds();
}

void clear_active_plan(PagedRuntime& rt) {
  rt.executor_.take_return_sources();
  rt.retire_resident_holds();
  rt.last_decode_resident_holds_.clear();
  rt.host_read_tids_.clear();
  rt.decode_streamed_tids_.clear();
  rt.kv_draft_epoch_.clear();
  rt.session_resident_tids_.clear();
  rt.first_pack_candidates_.clear();
  rt.first_pack_planned_slots_.clear();
  rt.first_pack_pool_tids_.clear();
  rt.dual_copy_host_tids_.clear();
  rt.decode_pool_layout_.clear();
  rt.decode_pool_end_bytes_ = 0;
  rt.prefill_pool_end_bytes_ = 0;
  rt.prefill_pool_reach_bytes_ = 0;
  rt.prefill_arena_begin_ = rt.prefill_arena_end_ = 0;
  rt.decode_ring_begin_ = rt.decode_ring_end_ = 0;
  rt.carried_prefill_bytes_ = 0;
  rt.pool_valid_va_base_ = 0;
  rt.clear_pool_valid_contents();
  rt.last_promoted_tids_.clear();
  rt.runtime_populated_.clear();
  rt.shared_phase_pool_enabled_ = false;
  rt.table_.free_transient_host_spans();
  (void)rt.table_.trim_host_span_pool(HostTier::pinned, 0, nullptr);
  (void)rt.table_.trim_host_span_pool(HostTier::pageable, 0);
  rt.executor_.release_stage_ring();
  rt.executor_.clear_high_zone_sources();
  rt.plan_pinned_peak_bytes_ = 0;
  rt.pass_pinned_need_ = 0;
  rt.observed_pinned_ceiling_ = kNoCap;
  rt.lists_ = {};
  rt.manifest_to_table_.clear();
  rt.has_plan_ = false;
}

size_t prefill_warm_trim_target(size_t created_bytes, size_t lent_bytes, size_t free_bytes, size_t total_dev_target,
                                size_t gran, size_t live_free_vram, size_t wddm_floor) noexcept {
  if (created_bytes <= total_dev_target || live_free_vram >= wddm_floor) return free_bytes;
  const size_t min_idle = sat_sub(total_dev_target, lent_bytes);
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
  const size_t total_out = rt_.transfer_engine_.total_accounted_pinned_bytes();
  const size_t cur_ring = rt_.executor_.stage_ring_bytes();
  const size_t reserve_ring = (plan_.phase == 0u) ? std::max(cur_ring, tp_.sim_stage_ring_bytes) : cur_ring;
  const size_t reserve_outside = sat_sub(total_out, cur_ring) + reserve_ring;
  return live_pinned_ceiling_ < kNoCap ? sat_sub(live_pinned_ceiling_, reserve_outside) : kNoCap;
}

bool PhaseSwitch::reclaim_pinned_in_prefill(size_t need_bytes, int keep_tid) {
  if (plan_.phase != 0u) return false;
  reclaim_pinned_for_prefill(need_bytes, /*post_commit=*/false, {keep_tid});
  return true;
}

bool PhaseSwitch::reclaim_pinned_for_batch(const std::vector<std::pair<int, size_t>>& batch) {
  std::vector<int> keep_ids;
  keep_ids.reserve(batch.size());
  size_t need = 0;
  for (const auto& [tid, len] : batch) {
    keep_ids.push_back(tid);
    need += len;
  }
  reclaim_pinned_for_prefill(need, /*post_commit=*/false, keep_ids);
  return true;
}

bool PhaseSwitch::reclaim_pinned_for_prefill(size_t need_bytes, bool post_commit,
                                             const std::vector<int>& extra_keep_tids, bool record_oom) {
  (void)cudaGetLastError();
  if (record_oom) rt_.note_pinned_oom();
  rt_.drain_transition_copies();
  const size_t total_before = total_live_pinned(rt_);
  release_recreatable_pinned(rt_, &rt_.load_vmm_stats_, !post_commit);
  const size_t freed = sat_sub(total_before, total_live_pinned(rt_));
  const size_t goal = need_bytes + (record_oom ? (size_t(128) << 20) : size_t(0));
  if (plan_.phase != 0u || freed >= goal) return freed != 0;
  return rt_.reclaim_pinned_weights(goal - freed, post_commit ? nullptr : &tp_, extra_keep_tids,
                                     /*allow_expert_gather=*/false) || freed != 0;
}

void PhaseSwitch::release_stage_ring_timed() {
  const ScopedAddMs timer(rt_.last_load_diag_.stage_ring_ms);
  rt_.executor_.release_stage_ring();
}

bool PhaseSwitch::has_valid_pool_slot(int tid, size_t offset, size_t bytes) const noexcept {
  if (!rt_.table_.stream_arena_ptr() || uintptr_t(rt_.table_.stream_arena_ptr()) != rt_.pool_valid_va_base_)
    return false;
  const auto vit = rt_.pool_valid_contents_.find(tid);
  return vit != rt_.pool_valid_contents_.end() && vit->second.offset == offset && vit->second.bytes == bytes;
}

template <class Pred>
void PhaseSwitch::erase_pool_valid_if(Pred&& pred) {
  for (auto it = rt_.pool_valid_contents_.begin(); it != rt_.pool_valid_contents_.end();) {
    if (pred(it->first, it->second)) it = rt_.erase_pool_valid_it(it);
    else ++it;
  }
}

void PhaseSwitch::budget_transfers() {
  // The ceiling counts the transfer buffers held when it was taken.  Where the platform's pinned count does not hold
  // them (Linux: the map-count room bounds the host pool alone), one this publish freed since (the stage ring a decode
  // drops) still sits in the ceiling while its room is free below: taken again, the freed room counts once.
  if (rt_.pinned_ceiling_ && live_pinned_ceiling_ < kNoCap) live_pinned_ceiling_ = rt_.pinned_ceiling_();
  const size_t room = sat_sub(live_pinned_ceiling_, rt_.host_pool_.created_bytes());
  const size_t limit = sat_sub(room, std::max(rt_.executor_.stage_ring_bytes(), tp_.sim_stage_ring_bytes));
  auto& xfer = rt_.transfer_engine_;
  xfer.set_transient_pin_limit(limit);
  if (xfer.transient_pinned_bytes() > limit) {
    rt_.drain_evictions();
    xfer.release_transient_buffers();
  }
}

void PhaseSwitch::execute() {
  rt_.last_load_diag_ = {};
  rt_.last_load_diag_.high_zone_surviving_count = tp_.high_zone_surviving_count;
  rt_.last_load_diag_.high_zone_surviving_bytes = tp_.high_zone_surviving_bytes;
  auto& xfer = rt_.transfer_engine_;
  const auto failures = xfer.staging_stats().pin_alloc_failures;
  budget_transfers();
  reserve_and_evict();
  commit_bindings();
  issue_post_commit_copies();
  budget_transfers();
  if (xfer.staging_stats().pin_alloc_failures > failures) rt_.note_pinned_oom();
  rt_.fill_live_host_tier(plan_.objects, plan_.n_objects, plan_.out_object_host_tier);
}

void PhaseSwitch::prepare_reserve_plan(ReservePlan& rp) {
  const size_t gran = rt_.dev_pool_.granule();
  std::unordered_map<int, std::vector<StepPiece>> old_fixed_by_tid, new_fixed_by_tid;
  std::unordered_set<int> all_fixed_tids;
  for (const auto& sp : rt_.fixed_resident_holds_) {
    if (sp.object < 0 || sp.bytes == 0) continue;
    if (!is_active(sp.object)) {
      planned_fixed_holds_.push_back(sp);
    } else {
      old_fixed_by_tid[sp.object].push_back(sp);
      all_fixed_tids.insert(sp.object);
    }
  }
  for (const auto& sp : tp_.fixed_resident) {
    if (sp.object < 0 || sp.bytes == 0) continue;
    if (rt_.table_.get(sp.object).map_mode == DeviceMapMode::whole_prefix) {
      throw std::logic_error("paged PagedRuntime::load_plan: cannot pin object '" + rt_.table_.get(sp.object).name +
                             "' while mapped in whole_prefix mode");
    }
    new_fixed_by_tid[sp.object].push_back(sp);
    all_fixed_tids.insert(sp.object);
  }

  for (int tid : all_fixed_tids) {
    const size_t va_b = rt_.table_.get(tid).va_bytes;
    const size_t n_gran = (va_b + gran - 1) / gran;
    std::vector<uint8_t> old_g(n_gran, 0), new_g(n_gran, 0);
    if (auto oit = old_fixed_by_tid.find(tid); oit != old_fixed_by_tid.end()) {
      for (const auto& sp : oit->second) mark_granules(old_g, sp.offset, sp.bytes, gran);
    }
    if (auto nit = new_fixed_by_tid.find(tid); nit != new_fixed_by_tid.end()) {
      merge_granule_disjoint(nit->second, gran);
      for (const auto& sp : nit->second) {
        planned_fixed_holds_.push_back(sp);
        mark_granules(new_g, sp.offset, sp.bytes, gran);
      }
    }
    for_each_granule_run(0, n_gran, gran, va_b, [&](size_t g) { return old_g[g] && !new_g[g]; },
                         [&](size_t lo, size_t len) {
                           rp.to_retire.push_back({tid, 0, len, lo});
                           retired_fixed_tids_.insert(tid);
                         });
    for_each_granule_run(0, n_gran, gran, va_b, [&](size_t g) { return new_g[g] && !old_g[g]; },
                         [&](size_t lo, size_t len) { rp.to_acquire.push_back({tid, 0, len, lo}); });
  }

  // Holds of objects outside this plan (another session's, an inactive class's) stay as they are: the fixed-VA ones
  // are in planned_fixed_holds_ already.
  planned_pool_holds_.clear();
  for (const auto& slot : tp_.pool_slots) planned_pool_holds_.push_back({slot.tid, 0, slot.bytes, 0});
  for_each_hold(planned_fixed_holds_, planned_pool_holds_, [&](const StepPiece& p) { rp.next_res_tids.insert(p.object); });

  for (const auto& old : rt_.fixed_resident_holds_) {
    if (!rp.next_res_tids.contains(old.object)) rp.retired_from_residency.push_back(old);
  }
  if (!tp_.weights_stay) {
    for (const auto& old : rt_.pool_resident_holds_) {
      if (rp.next_res_tids.contains(old.object)) continue;
      if (!is_active(old.object)) planned_pool_holds_.push_back(old);
      else if (tp_.high_zone_surviving.count(old.object) == 0) rp.retired_from_residency.push_back(old);
    }
  }
  for (const auto& [tid, slot] : tp_.prev_high_zone_single_copy) {
    if (!rp.next_res_tids.contains(tid) && tp_.high_zone_surviving.count(tid) == 0) {
      rp.retired_from_residency.push_back({tid, 0, slot.bytes, 0});
    }
  }

  rp.can_use_arena_inplace =
      tp_.next_shared_pool_enabled && rt_.table_.stream_arena_ptr() != nullptr && tp_.prev_arena_mapped > 0 &&
      (!tp_.simulate_pools || tp_.arena_mapped_target <= rt_.table_.stream_arena_va_bytes());
  if (rp.can_use_arena_inplace) {
    for (const auto& slot : tp_.pool_slots) {
      if (tp_.prev_pool_by_tid.count(slot.tid) != 0) continue;
      const auto& rec = rt_.table_.get(slot.tid);
      if (!is_releasable_pinned_weight(rec)) continue;
      const size_t len = rec.logical_bytes > 0 ? rec.logical_bytes : slot.bytes;
      if (len > 0 && len <= slot.bytes && rec.host_range_valid(0, len) &&
          !has_valid_pool_slot(slot.tid, slot.offset, len)) {
        rp.wave_promote.push_back({slot.tid, slot.offset, len});
      }
    }
  }
  rp.has_pinned_promote = !rp.wave_promote.empty();
  for_each_pull(tp_.lists, [&](const StepPiece& p) {
    if (p.bytes > 0 && p.object >= 0) {
      if (size_t(p.object) >= rp.incoming_pulls.size()) {
        rp.incoming_pulls.resize(std::max(size_t(p.object) + 1u, rt_.table_.size()));
      }
      rp.incoming_pulls[size_t(p.object)].push_back({p.offset, p.offset + p.bytes});
    }
  });
  for_each_hold(planned_fixed_holds_, planned_pool_holds_, [&](const StepPiece& sp) {
    if (sp.object >= 0 && sp.bytes > 0 && is_releasable_pinned_weight(rt_.table_.get(sp.object))) {
      rp.has_stepc_pinned_release = true;
    }
  });

  if (plan_.phase == 1u && !tp_.host_read_kv_tids.empty()) {
    rt_.table_.free_transient_host_spans();
    if (has_pinned_host_read_kv(rt_.table_, tp_.host_read_kv_tids)) release_stage_ring_timed();
  }
  if (plan_.phase == 0u) {
    for (int tid : rt_.table_.non_weight_objects()) {
      const auto& rec = rt_.table_.get(tid);
      if (!is_active(tid) || rec.host_tier != HostTier::pinned) continue;
      if (rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::kv_draft) continue;
      if (tp_.host_read_tids.count(tid) != 0) continue;
      const bool incoming_pinned_wb =
          (rec.kind == ObjectClass::kv_exact && rec.planned_host_tier != HostTier::pageable &&
           tp_.pers_wb_ranges.count(tid) != 0 &&
           (preserve_resident_kv_ || rec.host_mapped_bytes <= (size_t(64) << 20)));
      if (incoming_pinned_wb) continue;
      if (rec.kind == ObjectClass::kv_draft || !preserve_resident_kv_) {
        rt_.table_.release_host_backing(tid, &rt_.load_vmm_stats_);
      } else if (rec.planned_host_tier == HostTier::pageable) {
        rt_.table_.retier_host_backing(tid, HostTier::pageable, &rt_.load_vmm_stats_);
      }
    }
  }
}

void PhaseSwitch::plan_async_evictions(ReservePlan& rp) {
  // Cut 3b/3c: async reverse-layer eviction for clobbered single-copy pool weights on enter_prefill.
  // Core's clobbers[] names the decode weights the pass overwrites; each is evicted from the slot bytes it holds
  // (tp_.prev_pool_by_tid), in the order of the first step of tp_.lists that writes there.  We route pinned-first
  // under remaining pinned headroom and direct to PageablePool via the 4 x 16 MiB cached D2H ring when tight, and
  // reserve host spans atomically (M-7) with ZERO upfront stream sync.
  pending_async_evict_segments_.clear();
  if (plan_.phase != 0u || tp_.clobbered_tids.empty() || tp_.lists.steps.empty() || !rp.can_use_arena_inplace) return;

  TidFlags staged_tids(rt_.table_.size());
  for (const auto& p : tp_.lists.stage_before_first)
    if (p.bytes > 0 && p.object >= 0) staged_tids.insert(p.object);
  for (const auto& st : tp_.lists.steps)
    for (const auto& p : st.stage)
      if (p.bytes > 0 && p.object >= 0) staged_tids.insert(p.object);

  const size_t preserved_end = std::min(tp_.prev_arena_mapped, tp_.arena_mapped_target);
  std::vector<SpanRange> next_pool_spans;
  next_pool_spans.reserve(tp_.pool_slots.size());
  for (const auto& slot : tp_.pool_slots) next_pool_spans.push_back({slot.offset, slot.offset + slot.bytes});
  const SpanAnyIndex next_pool_index(next_pool_spans);

  std::vector<EvictClobber> forced_pinned, forced_pageable, flexible;
  size_t forced_pinned_aligned = 0;
  for (const auto& old : rp.retired_from_residency) {
    if (old.offset != 0 || old.bytes == 0) continue;
    if (tp_.host_read_tids.count(old.object) != 0 || tp_.clobbered_tids.count(old.object) == 0) continue;
    const auto pit = tp_.prev_pool_by_tid.find(old.object);
    if (pit == tp_.prev_pool_by_tid.end() || old.bytes > pit->second.bytes) continue;
    const size_t slot_lo = pit->second.offset, slot_hi = slot_lo + old.bytes;
    if (slot_hi > preserved_end || next_pool_index.any(slot_lo, slot_hi)) continue;
    const ObjectRecord& rec = rt_.table_.get(old.object);
    if (!is_weight_object_kind(rec.kind) || rec.has_host_copy() || rec.has_host_backing()) continue;
    if (!live_device_src(rt_.table_, tp_, old.object, 0, old.bytes)) continue;

    const bool must_be_pinned = rp.is_streamed_pinned_retire(plan_.phase, old.object, rec) ||
                                (rp.pulled_ranges(old.object) != nullptr && !staged_tids.contains(old.object));
    // During an exchange the promotions must free their pins before the retiring weights can borrow them. Only
    // independent pageable evictions can run ahead without spending those pins or forcing a new spill.
    if (rp.has_pinned_promote && (rec.planned_host_tier != HostTier::pageable || must_be_pinned)) continue;
    if (rec.planned_host_tier == HostTier::pageable && !must_be_pinned) {
      forced_pageable.push_back({old.object, slot_lo, old.bytes, 0, EvictTier::pageable});
    } else if (must_be_pinned) {
      forced_pinned.push_back({old.object, slot_lo, old.bytes, 0, EvictTier::pinned});
      forced_pinned_aligned += align_up_256(std::max<size_t>(rec.logical_bytes, old.bytes));
    } else {
      flexible.push_back({old.object, slot_lo, old.bytes});
    }
  }
  if (forced_pinned.empty() && forced_pageable.empty() && flexible.empty()) return;

  const std::vector<StepSpan> writes = collect_arena_writes(tp_, [this](int tid) { return is_active(tid); });
  const int past_last_step = int(tp_.lists.steps.size());
  for (auto* group : {&forced_pinned, &forced_pageable, &flexible}) set_first_write_steps(group, writes, past_last_step);
  if (!flexible.empty()) {
    const size_t eff_host_cap = host_pool_live_cap();
    size_t flex_pinned_room = kNoCap;
    if (eff_host_cap < kNoCap) {
      const size_t active_lent = rt_.active_host_lent_bytes();
      const size_t free_backed = rt_.table_.pinned_span_free_bytes();
      const size_t d2h_ring_full = size_t(HostTransferEngine::kD2hRingSlots) * HostTransferEngine::kD2hRingChunkBytes;
      const size_t d2h_ring_need =
          std::min(d2h_ring_full - rt_.transfer_engine_.d2h_ring_bytes(), rt_.transfer_engine_.transient_headroom());
      // host_pool_live_cap() already deducted sim_stage_ring_bytes and current transfer_engine_ rings.
      const size_t reserve_for_pass = tp_.sim_host_peak + d2h_ring_need;
      const size_t gross_room = eff_host_cap > (active_lent + reserve_for_pass)
                                    ? (eff_host_cap - active_lent - reserve_for_pass + free_backed)
                                    : sat_sub(free_backed, reserve_for_pass);
      flex_pinned_room = sat_sub(gross_room, forced_pinned_aligned);
    }
    (void)assign_evict_tiers(&flexible, flex_pinned_room);
  }

  std::vector<EvictClobber> all_async;
  all_async.reserve(forced_pinned.size() + forced_pageable.size() + flexible.size());
  for (const auto* g : {&forced_pinned, &forced_pageable, &flexible}) {
    all_async.insert(all_async.end(), g->begin(), g->end());
  }
  std::vector<EvictSegment> segs = build_evict_segments(all_async);

  // Pre-allocate host spans in contiguous pinned/pageable batches (M-7 fallible reserve before commit).
  // async_evict_tids keeps its iteration order for the rollback below; lookups go to rp.async_evict_flags.
  std::unordered_set<int> async_evict_tids;
  std::vector<std::pair<int, size_t>> pinned_async_batch, pageable_async_batch;
  for (const EvictSegment& seg : segs) {
    const bool pinned = (seg.dst_tier == EvictTier::pinned);
    auto& batch = pinned ? pinned_async_batch : pageable_async_batch;
    (pinned ? rt_.last_load_diag_.async_evict_pinned_count : rt_.last_load_diag_.async_evict_pageable_count) +=
        seg.items.size();
    (pinned ? rt_.last_load_diag_.async_evict_pinned_bytes : rt_.last_load_diag_.async_evict_pageable_bytes) +=
        seg.bytes;
    rt_.last_load_diag_.async_evict_count += seg.items.size();
    rt_.last_load_diag_.async_evict_bytes += seg.bytes;
    for (const EvictClobber& item : seg.items) {
      batch.emplace_back(item.object_id, item.slot_bytes);
      async_evict_tids.insert(item.object_id);
      rp.async_evict_flags.insert(item.object_id);
    }
  }
  rt_.last_load_diag_.async_evict_segments = segs.size();
  sort_forward_object_order(rt_.table_, pinned_async_batch);
  sort_forward_object_order(rt_.table_, pageable_async_batch);
  try {
    if (!pinned_async_batch.empty()) {
      retry_after_reclaim(
          [&] { ensure_host_backing_list(rt_.table_, pinned_async_batch, HostTier::pinned, &rt_.load_vmm_stats_); },
          [&] { return reclaim_pinned_for_batch(pinned_async_batch); });
    }
    ensure_host_backing_list(rt_.table_, pageable_async_batch, HostTier::pageable, &rt_.load_vmm_stats_);
  } catch (...) {
    for (int tid : async_evict_tids) ignore_errors([&] { rt_.table_.release_host_backing(tid, nullptr); });
    throw;
  }
  pending_async_evict_segments_ = std::move(segs);
}

void PhaseSwitch::retire_and_save_residents(ReservePlan& rp) {
  const size_t gran = rt_.dev_pool_.granule();
  // The host tier each batched retirement was given, by table id (-1: not batched).
  // host_pool_live_cap() already reserves sim_stage_ring_bytes and transfer_engine_ rings out of live_pinned_ceiling_.
  const size_t retire_pinned_cap = host_pool_live_cap();
  auto wave_evict_slot = [&](const StepPiece& old, const ObjectRecord& rec, HostTier tier) -> const PagedRuntime::PoolSlot* {
    if (!rp.can_use_arena_inplace || !rp.has_pinned_promote || tier != HostTier::pinned || old.offset != 0 ||
        old.bytes == 0 || rec.has_host_backing()) {
      return nullptr;
    }
    const auto pit = tp_.prev_pool_by_tid.find(old.object);
    if (pit == tp_.prev_pool_by_tid.end() || old.bytes > pit->second.bytes) return nullptr;
    return live_device_src(rt_.table_, tp_, old.object, 0, old.bytes) ? &pit->second : nullptr;
  };

  std::vector<int8_t> batched_retire_tier(rt_.table_.size(), int8_t(-1));
  {
    std::vector<std::pair<int, size_t>> pinned_batch, pageable_batch;
    std::vector<uint8_t> pinned_batch_spillable;
    const size_t est_pinned_base = rt_.active_host_lent_bytes();
    const size_t free_backed = rt_.table_.pinned_span_free_bytes();
    size_t batch_pinned_raw = 0;
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& old : rp.retired_from_residency) {
        if (old.offset != 0 || old.bytes == 0 || rp.async_evict_flags.contains(old.object)) continue;
        const ObjectRecord& rec = rt_.table_.get(old.object);
        if (!is_weight_object_kind(rec.kind) || rec.has_host_copy() || rec.has_host_backing()) continue;
        if (!live_device_src(rt_.table_, tp_, old.object, 0, old.bytes)) continue;
        const bool streamed_pin = rp.is_streamed_pinned_retire(plan_.phase, old.object, rec);
        if ((pass == 0) != streamed_pin) continue;
        HostTier t = resolve_retire_host_tier(rec, tp_.host_read_tids.count(old.object) != 0);
        if (wave_evict_slot(old, rec, t)) continue;
        const size_t next_raw = batch_pinned_raw + align_up_256(std::max<size_t>(rec.logical_bytes, old.bytes));
        const bool may_spill_pageable = !streamed_pin || rp.has_stepc_pinned_release;
        if (t == HostTier::pinned && may_spill_pageable &&
            exceeds_pinned_cap(est_pinned_base, next_raw, free_backed, gran, retire_pinned_cap)) {
          t = HostTier::pageable;
        }
        if (t == HostTier::pinned) {
          pinned_batch.emplace_back(old.object, old.bytes);
          pinned_batch_spillable.push_back(may_spill_pageable ? uint8_t(1) : uint8_t(0));
          batch_pinned_raw = next_raw;
        } else {
          pageable_batch.emplace_back(old.object, old.bytes);
        }
        batched_retire_tier[size_t(old.object)] = int8_t(t);
      }
    }
    const bool pinned_batch_backed = pinned_batch.size() <= 1 || pinned_after_reclaim(
        [&] { rt_.table_.ensure_host_backing_batch(pinned_batch, HostTier::pinned, &rt_.load_vmm_stats_); }, [&] {
          (void)cudaGetLastError();
          release_recreatable_pinned(rt_, &rt_.load_vmm_stats_, /*drop_stage_ring=*/true);
          return true;
        });
    if (!pinned_batch_backed) {
      // Spill non-mandatory retiring weights to PageablePool so WDDM pinned pressure never fails a publish.
      auto spill_to_pageable = [&](const std::pair<int, size_t>& item) {
        pageable_batch.push_back(item);
        batched_retire_tier[size_t(item.first)] = int8_t(HostTier::pageable);
      };
      std::vector<std::pair<int, size_t>> must_pinned;
      for (size_t bi = 0; bi < pinned_batch.size(); ++bi) {
        if (pinned_batch_spillable[bi]) spill_to_pageable(pinned_batch[bi]);
        else must_pinned.push_back(pinned_batch[bi]);
      }
      if (!must_pinned.empty() && !pinned_after_reclaim(
              [&] { ensure_host_backing_list(rt_.table_, must_pinned, HostTier::pinned, &rt_.load_vmm_stats_); },
              [&] { return reclaim_pinned_for_batch(must_pinned); })) {
        rt_.note_pinned_oom();
        for (const auto& mp : must_pinned) spill_to_pageable(mp);
      }
    }
    if (pageable_batch.size() > 1) {
      rt_.table_.ensure_host_backing_batch(pageable_batch, HostTier::pageable, &rt_.load_vmm_stats_);
    }
  }

  bool any_d2h_async = false;
  for (const auto& old : rp.retired_from_residency) {
    if (rp.async_evict_flags.contains(old.object)) continue;
    const ObjectRecord& rec = rt_.table_.get(old.object);
    const bool single_copy_weight = is_weight_object_kind(rec.kind) && !rec.has_host_copy();
    if (!rec.persistent && !single_copy_weight) continue;
    const auto* const pulled = rp.pulled_ranges(old.object);
    const bool demoting_to_host_read =
        (tp_.host_read_tids.count(old.object) != 0) && (is_persistent_kv_or_state(rec.kind) || single_copy_weight);
    const bool save_whole =
        single_copy_weight || ((preserve_resident_kv_ || demoting_to_host_read) && is_persistent_kv_or_state(rec.kind));
    if (!pulled && !save_whole) continue;

    HostTier target_tier = resolve_retire_host_tier(rec, demoting_to_host_read);
    if (old.object >= 0 && size_t(old.object) < batched_retire_tier.size() &&
        batched_retire_tier[size_t(old.object)] >= 0) {
      target_tier = HostTier(batched_retire_tier[size_t(old.object)]);
    }
    if (single_copy_weight) {
      if (const auto* slot = wave_evict_slot(old, rec, target_tier)) {
        rp.wave_evict.push_back({old.object, slot->offset, old.bytes});
        continue;
      }
    }
    const bool may_spill_unbatched =
        !rp.is_streamed_pinned_retire(plan_.phase, old.object, rec) || rp.has_stepc_pinned_release;
    if (single_copy_weight && !rec.has_host_backing() && target_tier == HostTier::pinned && may_spill_unbatched &&
        exceeds_pinned_cap(rt_.active_host_lent_bytes(), old.bytes, rt_.table_.pinned_span_free_bytes(), gran,
                           retire_pinned_cap)) {
      target_tier = HostTier::pageable;
    }
    const bool fixed_kv_gran = !rec.is_pool_resident() && is_kv_or_state_kind(rec.kind) && gran > 0;
    const size_t mapped_lo = fixed_kv_gran ? (old.offset / gran) * gran : old.offset;
    const size_t mapped_hi = fixed_kv_gran
                                 ? std::min(rec.va_bytes, ((old.offset + old.bytes + gran - 1) / gran) * gran)
                                 : (old.offset + old.bytes);
    const bool allow_spill = single_copy_weight || is_kv_or_state_kind(rec.kind);
    auto save_span = [&](size_t lo, size_t hi) {
      const size_t clamped_lo = std::max(lo, mapped_lo), clamped_hi = std::min(hi, mapped_hi);
      if (clamped_hi <= clamped_lo) return;
      const size_t len = clamped_hi - clamped_lo;
      const uint8_t* dev_src = live_device_src(rt_.table_, tp_, old.object, clamped_lo, len);
      if (!dev_src) return;
      const auto& hrec = rt_.table_.get(old.object);
      if (hrec.has_host_backing() && hrec.host_tier != target_tier) {
        const auto reclaim = [&] {
          if (target_tier != HostTier::pinned) return false;
          reclaim_pinned_for_prefill(len, /*post_commit=*/false, {old.object});
          return true;
        };
        if (allow_spill) target_tier = retier_or_spill(load_spill(), old.object, target_tier, reclaim);
        else retry_after_reclaim([&] { rt_.table_.retier_host_backing(old.object, target_tier, &rt_.load_vmm_stats_); },
                                 reclaim);
      }
      const auto ensure_reclaim = [&] {
        return target_tier == HostTier::pinned && reclaim_pinned_in_prefill(len, old.object);
      };
      if (single_copy_weight && may_spill_unbatched) {
        target_tier = ensure_backing_immediate_spill(rt_, &rt_.load_vmm_stats_, old.object, clamped_lo, len, target_tier);
      } else if (allow_spill) {
        target_tier = ensure_backing_or_spill(load_spill(), old.object, clamped_lo, len, target_tier, ensure_reclaim);
      } else {
        auto ensure = [&] {
          rt_.table_.ensure_host_backing_range(old.object, clamped_lo, len, target_tier, &rt_.load_vmm_stats_);
        };
        retry_after_reclaim(ensure, ensure_reclaim);
      }
      enqueue_d2h_save(rt_, old.object, clamped_lo, len, dev_src, &any_d2h_async);
    };
    if (save_whole) save_span(mapped_lo, mapped_hi);
    else for (const auto& [lo, hi] : *pulled) save_span(lo, hi);
    rt_.runtime_populated_.erase(old.object);
  }

  if (preserve_resident_kv_) {
    for (const auto& sp : rp.to_retire) {
      if (!rp.next_res_tids.contains(sp.object) || sp.bytes == 0) continue;
      const ObjectRecord& rec = rt_.table_.get(sp.object);
      if (!rec.persistent || !is_persistent_kv_or_state(rec.kind)) continue;
      if (!rt_.table_.device_range_resident_or_bound(sp.object, sp.offset, sp.bytes)) continue;
      HostTier target_tier = resolve_retire_host_tier(rec, /*demoting_to_host_read=*/false);
      const auto reclaim = [&] { return reclaim_pinned_in_prefill(sp.bytes, sp.object); };
      if (rec.has_host_backing() && rec.host_tier != target_tier) {
        target_tier = retier_or_spill(load_spill(), sp.object, target_tier, reclaim);
      }
      target_tier = ensure_backing_or_spill(load_spill(), sp.object, sp.offset, sp.bytes, target_tier, reclaim);
      enqueue_d2h_save(rt_, sp.object, sp.offset, sp.bytes,
                       rt_.table_.current_device_ptr(sp.object, sp.offset, sp.bytes), &any_d2h_async);
    }
  }
  if (any_d2h_async) rt_.lanes().sync(FenceStream::kD2H);
}

void PhaseSwitch::plan_and_save_relocations(ReservePlan& rp) {
  using PoolSlot = PagedRuntime::PoolSlot;
  // Each next pool slot by table id (tid < 0, or past its end: none).
  std::vector<PoolSlot> next_pool_by_tid;
  if (!tp_.pool_slots.empty()) next_pool_by_tid.resize(rt_.table_.size());
  for (const auto& slot : tp_.pool_slots) {
    if (size_t(slot.tid) >= next_pool_by_tid.size()) next_pool_by_tid.resize(size_t(slot.tid) + 1u);
    next_pool_by_tid[size_t(slot.tid)] = slot;
  }

  // A final streamed weight has no previous pool slot. Reuse the released bytes once, just like a
  // moving dual-copy resident. Its host mirror remains available if a relocation cycle drops the move.
  const auto sources = rt_.executor_.take_return_sources();
  if (rp.can_use_arena_inplace && rt_.has_plan() && rt_.plan_phase() == 0u && plan_.phase == 1u && !tp_.weights_stay) {
    for (const auto& src : sources) {
      if (size_t(src.object) >= next_pool_by_tid.size() || tp_.prev_pool_by_tid.count(src.object)) continue;
      auto& dst = next_pool_by_tid[size_t(src.object)];
      if (dst.tid < 0 || dst.bytes != src.bytes || dst.offset == src.offset ||
          src.offset > tp_.prev_arena_mapped || src.bytes > tp_.prev_arena_mapped - src.offset ||
          has_valid_pool_slot(src.object, dst.offset, dst.bytes))
        continue;
      const auto& rec = rt_.table_.get(src.object);
      if (!is_weight_object_kind(rec.kind) || rec.release_host_on_move || rec.logical_bytes != src.bytes ||
          !rec.host_range_valid(0, src.bytes))
        continue;
      rp.d2d_reloc.push_back({src.object, src.offset, dst.offset, src.bytes, false, true});
      dst.tid = -1;  // two live copies can be released on the same step, but only one can supply the slot
    }
  }

  // Every slot that moves within the pool is copied there on the device.  A weight held twice is copied only where all
  // of it is valid at its previous slot in the pool's mapped range; elsewhere, and where the relocation below finds its
  // destination taken and no free range to set it aside in, it is dropped and copied from host memory again.
  for (const auto& sp : tp_.resident) {
    const auto& rec = rt_.table_.get(sp.object);
    const bool single_copy_weight = is_weight_object_kind(rec.kind) && !rec.has_host_copy();
    const bool kv_state = (rec.persistent && is_kv_or_state_kind(rec.kind));
    const bool dual_copy_weight = is_weight_object_kind(rec.kind) && !single_copy_weight;
    if (!kv_state && !single_copy_weight && !dual_copy_weight) continue;
    const auto pit = tp_.prev_pool_by_tid.find(sp.object);
    if (pit == tp_.prev_pool_by_tid.end() || pit->second.bytes == 0) continue;
    const PoolSlot* const nslot =
        (sp.object >= 0 && size_t(sp.object) < next_pool_by_tid.size() && next_pool_by_tid[size_t(sp.object)].tid >= 0)
            ? &next_pool_by_tid[size_t(sp.object)]
            : nullptr;
    if (nslot && nslot->offset == pit->second.offset && nslot->bytes >= pit->second.bytes) continue;

    const size_t move_len = std::min(sp.bytes, pit->second.bytes);
    if (rp.can_use_arena_inplace && nslot && nslot->bytes >= move_len &&
        live_device_src(rt_.table_, tp_, sp.object, 0, move_len) != nullptr) {
      if (dual_copy_weight && (move_len != sp.bytes || !has_valid_pool_slot(sp.object, pit->second.offset, move_len))) {
        continue;
      }
      rp.d2d_reloc.push_back({sp.object, pit->second.offset, nslot->offset, move_len, kv_state, dual_copy_weight});
    } else if (kv_state || single_copy_weight) {
      rp.relocated_persistent.push_back({sp.object, 0, move_len, 0});
    }
  }

  if (rp.relocated_persistent.empty()) return;
  const ScopedAddMs timer(rt_.last_load_diag_.reloc_d2h_ms);
  rt_.last_load_diag_.reloc_count += rp.relocated_persistent.size();
  for (const auto& item : rp.relocated_persistent) rt_.last_load_diag_.reloc_bytes += item.bytes;
  bool any_reloc_d2h = false;
  for (const auto& item : rp.relocated_persistent) {
    const uint8_t* dev_src = live_device_src(rt_.table_, tp_, item.object, 0, item.bytes);
    if (!dev_src) continue;
    const auto& pre_rec = rt_.table_.get(item.object);
    if (is_weight_object_kind(pre_rec.kind) && !pre_rec.has_host_backing()) {
      rt_.table_.ensure_host_backing_range(item.object, 0, item.bytes, HostTier::pageable, &rt_.load_vmm_stats_);
    } else {
      const HostTier reloc_tier = pre_rec.has_host_backing() ? pre_rec.host_tier : HostTier::pinned;
      ensure_backing_or_spill(load_spill(), item.object, 0, item.bytes, reloc_tier,
                              [&] { return reclaim_pinned_in_prefill(item.bytes, item.object); });
    }
    enqueue_d2h_save(rt_, item.object, 0, item.bytes, dev_src, &any_reloc_d2h);
  }
  if (any_reloc_d2h) rt_.lanes().sync(FenceStream::kD2H);
}

void PhaseSwitch::restore_relocated_persistent(const std::vector<StepPiece>& relocated_persistent) {
  if (relocated_persistent.empty()) return;
  bool any_restore_h2d = false;
  for (const auto& rp : relocated_persistent) {
    if (!rt_.table_.device_range_resident_or_bound(rp.object, 0, rp.bytes)) continue;
    const auto& rrec = rt_.table_.get(rp.object);
    if (!rrec.has_host_backing() || (is_weight_object_kind(rrec.kind) && rrec.release_host_on_move)) continue;
    if (rrec.is_pool_resident()) {
      pool_written_.push_back({rrec.resident_pool_offset, rrec.resident_pool_offset + rp.bytes});
    }
    enqueue_h2d_copy(rt_, rp.object, 0, rp.bytes, rrec.host_ptr(), rrec.host_tier, &any_restore_h2d);
  }
  if (any_restore_h2d) rt_.lanes().sync(FenceStream::kH2DCritical);
  for (const auto& rp : relocated_persistent) {
    if (is_kv_or_state_kind(rt_.table_.get(rp.object).kind)) rt_.table_.clear_host_valid(rp.object);
  }
}

void PhaseSwitch::drain_ready_d2d(SwapState& st) {
  auto record_complete = [this](const PoolD2dReloc& d) {
    if (d.is_kv) rt_.table_.clear_host_valid(d.tid);
    inplace_valid_pool_slots_.push_back({d.tid, d.new_off, d.bytes});
  };
  bool d2d_progressed = true;
  int scan_dir = 0;
  while (d2d_progressed) {
    d2d_progressed = false;
    const std::vector<PoolD2dReloc> ready_d2d = take_ready_d2d(st.rp.d2d_reloc, st.src_index, scan_dir++);
    if (!ready_d2d.empty()) {
      {
        const ScopedAddMs timer(rt_.last_load_diag_.reloc_d2h_ms);
        // A destination may hold an eviction source whose D2H is still reading: ActiveSourceIndex no longer lists
        // sources of evictions already queued.
        std::vector<ArenaAccess> acc;
        acc.reserve(2 * ready_d2d.size());
        for (const auto& d : ready_d2d) {
          acc.push_back({d.old_off, d.bytes, false});
          acc.push_back({d.new_off, d.bytes, true});
        }
        (void)run_arena_batch(st.lanes, kH2d, acc, [&] {
          for (const auto& d : ready_d2d) {
            pool_written_.push_back({d.new_off, d.new_off + d.bytes});
            copy_arena_d2d(st.arena_base, d.new_off, d.old_off, d.bytes, rt_.h2d_stream_);
          }
        });
        st.h2d_d2d_pending = true;
      }
      for (const auto& d : ready_d2d) record_complete(d);
      d2d_progressed = true;
    }
    for (size_t i = 0; i < st.staged_d2d.size();) {
      const auto& d = st.staged_d2d[i].item;
      if (st.src_index.blocked(d.new_off, d.bytes)) {
        ++i;
        continue;
      }
      {
        const ScopedAddMs timer(rt_.last_load_diag_.reloc_d2h_ms);
        const bool in_bounce = st.staged_d2d[i].in_wave_bounce;
        const auto [b_ptr, b_cap] = in_bounce ? std::pair<uint8_t*, size_t>{nullptr, 0} : st.spare_bounce_slice();
        (void)run_arena_batch(st.lanes, kH2d, {{d.new_off, d.bytes, true}}, [&] {
          pool_written_.push_back({d.new_off, d.new_off + d.bytes});
          if (in_bounce) {
            CK(cudaMemcpyAsync(st.arena_base + d.new_off, st.wave_bounce, d.bytes, cudaMemcpyHostToDevice,
                               rt_.h2d_stream_));
          } else {
            host_copy::copy_staged<cudaMemcpyHostToDevice>(st.arena_base + d.new_off, st.staged_d2d[i].buf.data(),
                                                           d.bytes, rt_.h2d_stream_, b_ptr, b_cap, {});
          }
        });
        if (in_bounce) {
          st.h2d_d2d_pending = true;
          st.bounce_in_use = false;
        }
      }
      record_complete(d);
      st.staged_d2d.erase(st.staged_d2d.begin() + ptrdiff_t(i));
      d2d_progressed = true;
    }
  }
}

bool PhaseSwitch::issue_next_swap_wave(SwapState& st) {
  const size_t promote_limit =
      (st.rp.wave_evict.empty() && st.rp.d2d_reloc.empty() && st.staged_d2d.empty()) ? kNoCap : kWaveBytes;
  const std::vector<PoolWavePromote> cur_promotes = select_promote_wave(st.rp.wave_promote, st.src_index, promote_limit);
  const std::vector<PoolWaveEvict> cur_evicts =
      select_evict_wave(st.rp.wave_evict, st.rp.wave_promote, st.rp.d2d_reloc);
  if (cur_evicts.empty() && cur_promotes.empty()) return false;

  // ActiveSourceIndex excluded all live sources, including this wave's evictions; a promotion still waits for an
  // earlier wave's D2H reading its destination (the slot's sole copy leaves before it is overwritten).  Start the
  // independent H2Ds before the CPU can block on backing allocation or the pageable half of a D2H.  No wave drains
  // the streams: each batch waits only for the copies it conflicts with, and its host work runs once its own event
  // completed (evictions publish on recovery too; promotions keep their pinned source if the switch rolls back).
  const FenceRef h2d_before_wave = st.lanes.last_batch(kH2d);
  if (!cur_promotes.empty()) {
    std::vector<ArenaAccess> acc;
    acc.reserve(cur_promotes.size());
    for (const auto& pr : cur_promotes) acc.push_back({pr.new_off, pr.bytes, true});
    const FenceRef promoted = run_arena_batch(st.lanes, kH2d, acc, [&] {
      for (const auto& pr : cur_promotes) {
        pool_written_.push_back({pr.new_off, pr.new_off + pr.bytes});
        promoted_tids_.push_back(pr.tid);
        CK(cudaMemcpyAsync(st.arena_base + pr.new_off, rt_.table_.get(pr.tid).host_ptr(), pr.bytes,
                           cudaMemcpyHostToDevice, rt_.h2d_stream_));
      }
    });
    for (const auto& pr : cur_promotes) {
      // The destination is claimed now (build_free_arena_gaps keeps scratch out of it); its pinned source is freed
      // only after the H2D read it.
      inplace_valid_pool_slots_.push_back({pr.tid, pr.new_off, pr.bytes});
      st.lanes.defer(
          promoted, [this, tid = pr.tid] { rt_.table_.release_host_backing(tid, &rt_.load_vmm_stats_); }, false);
      ++rt_.last_load_diag_.stepc_count;
      rt_.last_load_diag_.stepc_bytes += pr.bytes;
    }
  }
  if (!cur_evicts.empty()) {
    // Earlier waves' promotions free their pinned sources before this wave's evictions are placed, as when every wave
    // drained both streams: the same pinned room decides each eviction's tier.  This wave's own promotions keep
    // running.
    st.lanes.wait(st.lanes.deferred_through(kH2d, h2d_before_wave));
    std::vector<ArenaAccess> acc;
    acc.reserve(cur_evicts.size());
    for (const auto& ev : cur_evicts) acc.push_back({ev.old_off, ev.bytes, false});
    const size_t gran = rt_.dev_pool_.granule();
    const FenceRef evicted = run_arena_batch(st.lanes, kD2h, acc, [&] {
      for (const auto& ev : cur_evicts) {
        HostTier dst_tier = HostTier::pinned;
        const auto& erec = rt_.table_.get(ev.tid);
        const bool may_spill_wave =
            !st.rp.is_streamed_pinned_retire(plan_.phase, ev.tid, erec) || st.rp.has_stepc_pinned_release;
        if (may_spill_wave && exceeds_pinned_cap(rt_.active_host_lent_bytes(), ev.bytes,
                                                 rt_.table_.pinned_span_free_bytes(), gran, host_pool_live_cap())) {
          dst_tier = HostTier::pageable;
        }
        if (may_spill_wave) {
          dst_tier = ensure_backing_immediate_spill(rt_, &rt_.load_vmm_stats_, ev.tid, 0, ev.bytes, dst_tier);
        } else {
          // Reclaim drains both streams and demotes host-valid pinned weights: publish earlier waves' evictions first.
          dst_tier = ensure_backing_or_spill(load_spill(), ev.tid, 0, ev.bytes, dst_tier, [&] {
            st.lanes.sync(kD2h);
            reclaim_pinned_for_prefill(ev.bytes, /*post_commit=*/false, {ev.tid});
            return true;
          });
        }
        const auto& drec = rt_.table_.get(ev.tid);
        (void)copy_d2h_host_aware(rt_.transfer_engine_, drec.host_ptr(), drec.host_tier, st.arena_base + ev.old_off,
                                  ev.bytes, rt_.d2h_stream_);
      }
    });
    for (const auto& ev : cur_evicts) {
      auto publish = [this, tid = ev.tid, bytes = ev.bytes] {
        rt_.table_.add_host_valid_range(tid, 0, bytes);
        rt_.runtime_populated_.erase(tid);
      };
      st.lanes.defer(evicted, std::move(publish), true);
    }
  }
  return true;
}

bool PhaseSwitch::stage_d2d_to_vram_scratch(SwapState& st) {
  auto free_gaps = build_free_arena_gaps(st.stationary_live, inplace_valid_pool_slots_, st.rp.wave_evict,
                                         st.rp.d2d_reloc, st.arena_mapped);
  size_t batched_vram = 0;
  std::vector<ArenaAccess> scratch_acc;
  const auto t_d0 = vmm::Clock::now();
  for (int pass = 0; pass < 2 && batched_vram < 32u && !free_gaps.empty(); ++pass) {
    if (pass == 1 && batched_vram > 0) break;
    for (size_t i = 0; i < st.rp.d2d_reloc.size() && batched_vram < 32u && !free_gaps.empty(); ++i) {
      PoolD2dReloc& d = st.rp.d2d_reloc[i];
      if (d.scratch_used || (pass == 0 && st.src_index.blocked(d.new_off, d.bytes, d.tid))) continue;
      if (pass == 1 && batched_vram > 0) break;
      const auto gap_it = std::find_if(free_gaps.begin(), free_gaps.end(), [&](const auto& g) {
        return g.second - g.first >= d.bytes && !ranges_overlap(g.first, d.bytes, d.old_off, d.bytes) &&
               !ranges_overlap(g.first, d.bytes, d.new_off, d.bytes);
      });
      if (gap_it == free_gaps.end()) continue;
      const size_t scratch_off = gap_it->first;
      if (const size_t next_lo = align_up_256(scratch_off + d.bytes); next_lo < gap_it->second) gap_it->first = next_lo;
      else free_gaps.erase(gap_it);
      // A free gap can be an eviction source whose D2H is still reading.
      scratch_acc.push_back({d.old_off, d.bytes, false});
      scratch_acc.push_back({scratch_off, d.bytes, true});
      st.lanes.order_batch(kH2d, std::vector<ArenaAccess>(scratch_acc.end() - 2, scratch_acc.end()));
      pool_written_.push_back({scratch_off, scratch_off + d.bytes});
      copy_arena_d2d(st.arena_base, scratch_off, d.old_off, d.bytes, rt_.h2d_stream_);
      st.h2d_d2d_pending = true;
      inplace_scratch_ranges_.push_back({scratch_off, scratch_off + d.bytes});
      d.old_off = scratch_off;
      d.scratch_used = true;
      ++batched_vram;
    }
  }
  if (batched_vram == 0) return false;
  (void)st.lanes.close_batch(kH2d, scratch_acc);
  rt_.last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_d0);
  return true;
}

void PhaseSwitch::break_d2d_cycle_via_host(SwapState& st) {
  const auto [pick, pick_unblocked] = pick_d2d_cycle_victim(st.rp.d2d_reloc, st.src_index);
  const PoolD2dReloc d = st.rp.d2d_reloc[pick];
  st.rp.d2d_reloc.erase(st.rp.d2d_reloc.begin() + ptrdiff_t(pick));
  if (d.has_host_copy) {
    dropped_d2d_tids_.push_back(d.tid);
    return;
  }
  const ScopedAddMs timer(rt_.last_load_diag_.reloc_d2h_ms);
  st.ensure_cycle_lease(rt_.transfer_engine_);
  if (pick_unblocked && !st.bounce_in_use && d.bytes <= st.wave_bounce_cap) {
    (void)run_arena_batch(st.lanes, kH2d, {{d.old_off, d.bytes, false}, {d.new_off, d.bytes, true}}, [&] {
      CK(cudaMemcpyAsync(st.wave_bounce, st.arena_base + d.old_off, d.bytes, cudaMemcpyDeviceToHost, rt_.h2d_stream_));
      pool_written_.push_back({d.new_off, d.new_off + d.bytes});
      CK(cudaMemcpyAsync(st.arena_base + d.new_off, st.wave_bounce, d.bytes, cudaMemcpyHostToDevice, rt_.h2d_stream_));
    });
    st.h2d_d2d_pending = true;
    if (d.is_kv) rt_.table_.clear_host_valid(d.tid);
    inplace_valid_pool_slots_.push_back({d.tid, d.new_off, d.bytes});
  } else if (!st.bounce_in_use && d.bytes <= (st.wave_bounce_cap / 2u)) {
    (void)run_arena_batch(st.lanes, kH2d, {{d.old_off, d.bytes, false}}, [&] {
      CK(cudaMemcpyAsync(st.wave_bounce, st.arena_base + d.old_off, d.bytes, cudaMemcpyDeviceToHost, rt_.h2d_stream_));
    });
    st.h2d_d2d_pending = true;
    st.bounce_in_use = true;
    st.staged_d2d.push_back({d, /*in_wave_bounce=*/true, {}});
  } else {
    const auto [b_ptr, b_cap] = st.spare_bounce_slice();
    StagedD2d stg{d, /*in_wave_bounce=*/false, std::vector<uint8_t>(d.bytes)};
    (void)run_arena_batch(st.lanes, kD2h, {{d.old_off, d.bytes, false}}, [&] {
      host_copy::copy_staged<cudaMemcpyDeviceToHost>(stg.buf.data(), st.arena_base + d.old_off, d.bytes,
                                                     rt_.d2h_stream_, b_ptr, b_cap, {});
    });
    st.staged_d2d.push_back(std::move(stg));
  }
}

void PhaseSwitch::run_inplace_pool_swaps(ReservePlan& rp) {
  {
    const ScopedAddMs wave_timer(rt_.last_load_diag_.retire_d2h_ms);
    // The in-place swap's copies are the runtime's transfer engine's online batches (kH2DCritical: promotions,
    // relocations, bounces; kD2H: evictions): a cross-lane wait only before a batch that conflicts with a pending one,
    // each batch's host work run once its copies completed, instead of draining both streams after every wave.  A
    // failure publishes only the evictions whose copies verifiably completed (TransferEngine::recover).
    SwapState st{rp, rt_.transfers(), rt_.table_.stream_arena_ptr(), rt_.table_.stream_arena_mapped_bytes()};
    st.stationary_live.reserve(tp_.pool_slots.size() + tp_.high_zone_surviving.size());
    for (const auto& slot : tp_.pool_slots) {
      const auto pit = tp_.prev_pool_by_tid.find(slot.tid);
      const bool same_prev =
          (pit != tp_.prev_pool_by_tid.end() && pit->second.offset == slot.offset && pit->second.bytes == slot.bytes);
      if (same_prev || has_valid_pool_slot(slot.tid, slot.offset, slot.bytes)) {
        st.stationary_live.push_back({slot.offset, slot.offset + slot.bytes});
      }
    }
    for (const auto& [_, hz_slot] : tp_.high_zone_surviving) {
      st.stationary_live.push_back({hz_slot.offset, hz_slot.offset + hz_slot.bytes});
    }
    for (const auto& seg : pending_async_evict_segments_) {
      for (const auto& r : seg.runs) st.stationary_live.push_back({r.lo, r.hi});
    }
    if (!rp.d2d_reloc.empty()) {
      rt_.last_load_diag_.reloc_count += rp.d2d_reloc.size();
      for (const auto& d : rp.d2d_reloc) rt_.last_load_diag_.reloc_bytes += d.bytes;
    }
    while (!rp.d2d_reloc.empty() || !rp.wave_evict.empty() || !rp.wave_promote.empty() || !st.staged_d2d.empty()) {
      st.lanes.pump();
      st.src_index.rebuild(rp.wave_evict, rp.d2d_reloc);
      drain_ready_d2d(st);
      if (issue_next_swap_wave(st)) continue;
      if (!rp.d2d_reloc.empty()) {
        if (stage_d2d_to_vram_scratch(st)) continue;
        break_d2d_cycle_via_host(st);
        continue;
      }
      break;
    }
    // Every copy completes and its host work runs before the bindings change.
    const ScopedAddMs settle_timer(rt_.last_load_diag_.reloc_d2h_ms);
    st.lanes.settle();
  }
  if (tp_.simulate_pools && tp_.arena_mapped_target < tp_.prev_arena_mapped) {
    rt_.table_.shrink_stream_arena(tp_.arena_mapped_target);
  }
}

bool PhaseSwitch::rollback_failed_reserve(bool swaps_begun, const std::vector<StepPiece>& retired_before,
                                          const std::vector<StepPiece>& rollback_acquired) {
  // Promotions may already be reading pinned sources when a later eviction fails. Retire both queues before undoing
  // any physical binding.
  rt_.drain_transition_copies();
  // An eviction whose D2H verifiably completed has its latest copy on the host: publish it.
  if (swaps_begun) rt_.transfers().recover();
  if (!tp_.weights_stay) rt_.table_.clear_all_resident_pool_bindings();
  for (auto it = rollback_acquired.rbegin(); it != rollback_acquired.rend(); ++it) {
    ignore_errors([&] {
      rt_.table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
      rt_.runtime_populated_.erase(it->object);
    });
  }
  // The pool kept its pages below this: a shrink holds the arena's tail, still mapped, an acquire that lacks granules
  // unmaps them from the tail's end, and the arena does not grow again in the switch that shrank it.
  const size_t intact_end = std::min(
      tp_.prev_arena_mapped, rt_.table_.stream_arena_mapped_bytes() + rt_.table_.stream_arena_held_bytes());
  ignore_errors([&] {
    if (rt_.table_.stream_arena_mapped_bytes() > tp_.prev_arena_mapped) {
      rt_.table_.shrink_stream_arena(tp_.prev_arena_mapped);
    } else if (rt_.table_.stream_arena_mapped_bytes() < tp_.prev_arena_mapped) {
      rt_.table_.ensure_stream_arena(tp_.prev_arena_mapped, nullptr);
    }
  });
  for (auto it = retired_before.rbegin(); it != retired_before.rend(); ++it) {
    ignore_errors([&] { rt_.table_.acquire_device_range(it->object, it->offset, it->bytes, nullptr); });
  }
  try {
    restore_remapped_state(retired_before);
  } catch (...) {
    rt_.drain_transition_copies();  // no copy it queued outlives the rollback
  }
  for (const auto& prev : tp_.prev_pool_bindings) {
    ignore_errors([&] { rt_.table_.bind_resident_pool_range(prev.tid, prev.offset, prev.bytes); });
  }
  for (const EvictSegment& seg : pending_async_evict_segments_) {
    for (const EvictClobber& item : seg.items) {
      ignore_errors([&] { rt_.table_.release_host_backing(item.object_id, nullptr); });
    }
  }
  pending_async_evict_segments_.clear();
  // The previous slots are bound again, not all over their own bytes: the copies wrote over some, and the granules
  // the arena's tail gave up return as other pages.
  return settle_overwritten_pool(intact_end);
}

void PhaseSwitch::reserve_and_evict() {
  if (plan_.loads() && plan_.stream_arena_bytes > 0 && rt_.table_.stream_arena_mapped_bytes() == 0) {
    rt_.table_.reserve_stream_arena_va(size_t(plan_.stream_arena_bytes));
  }
  if (plan_.loads()) return;

  ReservePlan rp(rt_.table_.size());
  prepare_reserve_plan(rp);
  {
    const ScopedAddMs timer(rt_.last_load_diag_.retire_d2h_ms);
    plan_async_evictions(rp);
    retire_and_save_residents(rp);
    rt_.last_load_diag_.retire_count = rp.retired_from_residency.size();
  }
  plan_and_save_relocations(rp);

  const bool run_inplace_pool_ops = rp.can_use_arena_inplace && (!rp.d2d_reloc.empty() || !rp.wave_evict.empty());
  if (!run_inplace_pool_ops) rp.wave_promote.clear();

  std::vector<StepPiece> retired_before, rollback_acquired;
  bool swaps_begun = false;
  try {
    for (const auto& old : rp.to_retire) {
      rt_.table_.release_device_range(old.object, old.offset, old.bytes, &rt_.load_vmm_stats_);
      rt_.runtime_populated_.erase(old.object);
      retired_before.push_back(old);
    }
    if (!tp_.weights_stay) rt_.table_.clear_all_resident_pool_bindings();
    if (!tp_.next_shared_pool_enabled && plan_.phase == 1u && tp_.arena_end == 0 && tp_.prev_arena_mapped > 0) {
      rt_.table_.shrink_stream_arena(0);
    } else if (tp_.simulate_pools && tp_.arena_mapped_target > tp_.prev_arena_mapped) {
      rt_.table_.ensure_stream_arena(tp_.arena_mapped_target, &rt_.load_vmm_stats_);
    } else if (tp_.simulate_pools && tp_.arena_mapped_target < tp_.prev_arena_mapped && !run_inplace_pool_ops) {
      rt_.table_.shrink_stream_arena(tp_.arena_mapped_target);
    }

    if (run_inplace_pool_ops) {
      // The in-place ops move bytes a failure cannot move back, and the new fixed holds map after them.  The granules
      // those holds need beyond what the arena's tail gives back are made idle first, where a refusal still leaves
      // the previous plan whole; the acquire after the shrink then finds every granule it maps idle.
      const size_t hold_bytes = unmapped_acquire_bytes(rt_.table_, rp.to_acquire, rt_.device_pool().granule());
      const size_t arena_now = rt_.table_.stream_arena_mapped_bytes();
      const size_t tail_back =
          tp_.simulate_pools && tp_.arena_mapped_target < tp_.prev_arena_mapped && tp_.arena_mapped_target < arena_now
              ? arena_now - tp_.arena_mapped_target
              : 0;
      if (hold_bytes > tail_back) rt_.device_pool().reserve_idle(hold_bytes - tail_back, &rt_.load_vmm_stats_);
      swaps_begun = true;
      run_inplace_pool_swaps(rp);
    }

    // The new fixed holds map once the arena has shrunk, as pins retire before they acquire: the granules the arena
    // gave back serve them, where acquiring first would create as many and leave those for the trim to release.
    // After in-place ops every granule they map is idle (reserved above), so no create can refuse them there; a
    // mapping the driver still refuses finds the pool as the copies left it (settle_overwritten_pool).
    if (rt_.late_hold_fault_) rt_.late_hold_fault_();
    for (const auto& acq : rp.to_acquire) {
      rt_.table_.acquire_device_range(acq.object, acq.offset, acq.bytes, &rt_.load_vmm_stats_);
      rollback_acquired.push_back(acq);
    }
    for (const auto& slot : tp_.pool_slots) {
      rt_.table_.bind_resident_pool_range(slot.tid, slot.offset, slot.bytes);
    }
    restore_relocated_persistent(rp.relocated_persistent);
  } catch (...) {
    if (!rollback_failed_reserve(swaps_begun, retired_before, rollback_acquired)) {
      std::string first = "an error";
      try {
        throw;
      } catch (const std::exception& e) {
        first = e.what();
      } catch (...) {
      }
      throw DeviceStateLost("paged publish: " + first + ", after the switch had left a weight with no copy to read");
    }
    throw;
  }
}

bool PhaseSwitch::settle_overwritten_pool(size_t intact_end) {
  const auto gone = [&](size_t offset, size_t bytes) noexcept {
    return offset + bytes > intact_end || overlaps_any_range(pool_written_, offset, offset + bytes);
  };
  const auto only_copy = [&](int tid) {
    const ObjectRecord& rec = rt_.table_.get(tid);
    return is_weight_object_kind(rec.kind) && !rec.has_host_copy();
  };
  bool every_copy_left = true;
  for (const PagedRuntime::PoolSlot& prev : tp_.prev_pool_bindings) {
    if (gone(prev.offset, prev.bytes) && only_copy(prev.tid)) every_copy_left = false;
  }
  // So do the weights an earlier plan left valid above the slots, which the previous plan reads where they are.
  erase_pool_valid_if([&](int tid, const PagedRuntime::PoolSlot& slot) {
    if (!gone(slot.offset, slot.bytes)) return false;
    if (only_copy(tid)) every_copy_left = false;
    return true;
  });
  // A promoted weight sits in a slot the previous plan does not bind: its host copy is the one that plan reads.
  for (int tid : promoted_tids_) {
    if (!rt_.table_.get(tid).has_host_copy()) every_copy_left = false;
  }
  return every_copy_left;
}

void PhaseSwitch::restore_remapped_state(const std::vector<StepPiece>& ranges) {
  for (const StepPiece& sp : ranges) {
    if (rt_.table_.get(sp.object).kind == ObjectClass::kv_draft) {
      rt_.kv_draft_epoch_[sp.object] = rt_.next_kv_draft_epoch_++;
    }
  }
  std::vector<StepPiece> reloaded;
  bool any_h2d_async = false;
  for (const StepPiece& sp : ranges) {
    const ObjectRecord& rec = rt_.table_.get(sp.object);
    if (!is_persistent_kv_or_state(rec.kind) || !rec.has_host_copy() || !rec.device_range_mapped(sp.offset, sp.bytes))
      continue;
    for (const auto& [begin, end] : rec.host_valid) {
      const size_t lo = std::max(begin, sp.offset), hi = std::min(end, sp.offset + sp.bytes);
      if (hi <= lo) continue;
      enqueue_h2d_copy(rt_, sp.object, lo, hi - lo, rec.host_ptr() + lo, rec.host_tier, &any_h2d_async);
      reloaded.push_back({sp.object, 0, hi - lo, lo});
    }
  }
  if (any_h2d_async) rt_.lanes().sync(FenceStream::kH2DCritical);
  for (const StepPiece& sp : reloaded) rt_.table_.clear_host_valid_range(sp.object, sp.offset, sp.bytes);
}

void PhaseSwitch::commit_bindings() {
  using PoolSlot = PagedRuntime::PoolSlot;
  rt_.manifest_to_table_.swap(tp_.manifest_to_table);
  rt_.lists_ = std::move(tp_.lists);
  rt_.pull_ahead_ = tp_.pull_ahead;
  if (tp_.simulate_pools) rt_.simulated_peak_dev_bytes_ = tp_.peak_dev_bytes;
  rt_.plan_pinned_peak_bytes_ = size_t(plan_.host_peak_bytes);
  rt_.plan_rows_ = plan_.rows;
  rt_.plan_sub_rows_ = plan_.sub_rows;
  rt_.plan_order_ = plan_.order;
  rt_.plan_phase_ = plan_.phase;
  rt_.workspace_in_arena_ =
      (!plan_.loads() && tp_.ws_active && tp_.saw_ws_in_arena && !tp_.saw_ws_outside_arena &&
       rt_.workspace_id_ >= 0 && tp_.arena_end > 0);
  rt_.carried_prefill_bytes_ = tp_.carried_bytes;
  rt_.has_plan_ = true;
  rt_.active_session_ = plan_.session_id;
  if (!plan_.loads()) {
    const auto prev_fixed_draft_bytes = fixed_draft_bytes_by_tid(rt_.table_, rt_.fixed_resident_holds_);
    const auto prev_host_read_tids = std::move(rt_.host_read_tids_);
    rt_.host_read_tids_ = std::move(tp_.host_read_tids);
    rt_.decode_streamed_tids_ = std::move(tp_.decode_streamed_tids);

    if (tp_.weights_stay) rt_.set_fixed_resident_holds(std::move(planned_fixed_holds_));
    else rt_.set_resident_holds(std::move(planned_fixed_holds_), std::move(planned_pool_holds_));
    rt_.shared_phase_pool_enabled_ = tp_.next_shared_pool_enabled;
    if (tp_.decode_layout_changed) rt_.decode_pool_layout_ = std::move(tp_.next_decode_layout);
    rt_.decode_pool_end_bytes_ = tp_.next_decode_pool_end;
    rt_.prefill_pool_end_bytes_ = tp_.next_prefill_pool_end;
    rt_.prefill_pool_reach_bytes_ = tp_.next_prefill_pool_reach;
    if (plan_.phase == 0u) {
      rt_.prefill_arena_begin_ = tp_.arena_end > 0 ? tp_.arena_begin : 0;
      rt_.prefill_arena_end_ = tp_.arena_end;
    }
    rt_.decode_ring_begin_ = plan_.phase == 1u && tp_.arena_end > 0 ? tp_.arena_begin : 0;
    rt_.decode_ring_end_ = plan_.phase == 1u ? tp_.arena_end : 0;

    const uintptr_t cur_va = uintptr_t(rt_.table_.stream_arena_ptr());
    if (cur_va != rt_.pool_valid_va_base_) {
      rt_.clear_pool_valid_contents();
      rt_.pool_valid_va_base_ = cur_va;
    }
    // Weights that stay keep their contents too: the arena and its mapped end leave every slot alone.
    if (!tp_.weights_stay) {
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
        erase_pool_valid_if([&](int tid, const PoolSlot& slot) {
          const size_t lo = slot.offset, hi = lo + slot.bytes;
          return spans_overlap(lo, hi, tp_.arena_begin, tp_.arena_end) ||
                 slot_index.any_other(int64_t(tid), lo, hi, [&](const KeyedSpanOverlapExcept::Item& s) {
                   return s.lo == lo && s.hi - s.lo == slot.bytes;
                 });
        });
      } else if (plan_.phase == 1u) {
        erase_pool_valid_if([&](int tid, const PoolSlot& slot) {
          const auto dit = rt_.decode_pool_layout_.find(tid);
          return dit == rt_.decode_pool_layout_.end() || dit->second.offset != slot.offset ||
                 dit->second.bytes != slot.bytes;
        });
      }
    }
    if (!inplace_scratch_ranges_.empty()) {
      erase_pool_valid_if([&](int, const PoolSlot& slot) {
        return overlaps_any_range(inplace_scratch_ranges_, slot.offset, slot.offset + slot.bytes);
      });
    }
    for (int tid : dropped_d2d_tids_) rt_.erase_pool_valid_tid(tid);
    for (const auto& slot : inplace_valid_pool_slots_) rt_.mark_pool_contents_valid(slot.tid, slot.offset, slot.bytes);
    if (plan_.phase == 1u) {
      for (int tid : rt_.last_promoted_tids_) {
        if (const auto vit = rt_.pool_valid_contents_.find(tid); vit != rt_.pool_valid_contents_.end()) {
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

    const auto cur_fixed_draft_bytes = fixed_draft_bytes_by_tid(rt_.table_, rt_.fixed_resident_holds_);
    for (int tid : rt_.table_.non_weight_objects()) {
      const auto& rec = rt_.table_.get(tid);
      if (rec.kind != ObjectClass::kv_draft) continue;
      const auto cit = cur_fixed_draft_bytes.find(tid), pit = prev_fixed_draft_bytes.find(tid);
      const bool kept_fixed = cit != cur_fixed_draft_bytes.end() && pit != prev_fixed_draft_bytes.end() &&
                              retired_fixed_tids_.count(tid) == 0 && cit->second >= pit->second;
      const bool kept_pool = rec.is_pool_resident() && rt_.pool_valid_contents_.count(tid) != 0;
      const bool kept_host = rt_.host_read_tids_.count(tid) != 0 && prev_host_read_tids.count(tid) != 0;
      if (!kept_fixed && !kept_pool && !kept_host) rt_.kv_draft_epoch_[tid] = rt_.next_kv_draft_epoch_++;
    }
  }
  if (plan_.phase == 1u && !tp_.weights_stay) {
    rt_.last_decode_resident_holds_.clear();
    for_each_hold(rt_.fixed_resident_holds_, rt_.pool_resident_holds_, [&](const StepPiece& p) {
      if (p.object >= 0 && p.bytes > 0 && is_weight_object_kind(rt_.table_.get(p.object).kind)) {
        rt_.last_decode_resident_holds_.push_back(p);
      }
    });
  }
  if (!pending_async_evict_segments_.empty()) {
    const ScopedAddMs timer(rt_.last_load_diag_.async_evict_arm_ms);
    rt_.arm_async_evictions(std::move(pending_async_evict_segments_));
    pending_async_evict_segments_.clear();
  }
}

void PhaseSwitch::adjust_device_pool() {
  const size_t gran = rt_.dev_pool_.granule();
  const bool rows_paged = (rt_.active_classes_mask_ & object_class_bit(ObjectClass::row_result)) != 0u;
  const bool warm = plan_.phase == 0u && (rows_paged || (tp_.ws_active && tp_.next_shared_pool_enabled));
  const auto pool = rt_.dev_pool_.usage();
  const size_t active =
      std::min(pool.lent, sat_sub(rt_.table_.total_mapped_device_bytes(), rt_.other_session_device_bytes(plan_.session_id)));
  size_t keep = tp_.device.idle_target(active, tp_.arena_mapped_target, pool.idle, gran, warm);
  if (keep > pool.idle) {
    rt_.dev_pool_.prewarm(size_add(pool.lent, keep));
    return;
  }
#if defined(_WIN32)
  // Desktop pressure can increase even between translation and commit. The pool's granules are VMM pieces, so the
  // floor is the one the driver keeps for pieces (pieces_floor, as device_reserve_floor and the pool's own growth
  // use), not the monolithic-allocation kPagedFloor that trimmed warm granules a pieces floor would have kept.
  const size_t required = tp_.device.idle_target(active, tp_.arena_mapped_target, pool.idle, gran, false);
  size_t fr = 0, tot = 0;
  if (keep > required && gpu_memory(&fr, &tot)) {
    keep = std::min(keep, prefill_warm_trim_target(pool.created(), pool.lent, pool.idle, pool.lent + required, gran,
                                                   fr, wddm_budget_reserve(fr, pieces_floor())));
  }
#endif
  // A decode plan's bind takes its dense ring and pageable expert stage from the pool right after this publish
  // (take_pageable_stage, within the device bytes the plan was admitted with): the idle pages wait for it, and what
  // it leaves past `keep` goes then (trim_device_pool_after_decode_bind): a page released here would be a driver
  // release now and a driver allocation when the bind makes it anew.
  if (keep < pool.idle) {
    if (plan_.phase == 1u) rt_.decode_device_keep_ = keep;
    else rt_.dev_pool_.trim(keep, &rt_.load_vmm_stats_);
  }
}

void PhaseSwitch::upload_resident_and_retier_weights() {
  const size_t gran = rt_.dev_pool_.granule();
  // The old pass ring can have been returned here or during reservation for host-read KV.
  // Its bytes are available to the incoming copies before the new layout is published.
  if (plan_.phase == 1u) budget_transfers();
  std::vector<int> to_release_host;
  {
    const ScopedAddMs timer(rt_.last_load_diag_.stepc_h2d_ms);
    bool any_h2d_async = false, used_wc_ring = false;
    auto fill_and_release = [&](const StepPiece& sp) {
      const int tid = sp.object;
      if (tid < 0 || sp.bytes == 0) return;
      const auto& rec = rt_.table_.get(tid);
      if (!is_weight_object_kind(rec.kind) || !rec.release_host_on_move || !rec.has_host_backing()) return;
      const size_t len = rec.logical_bytes > 0 ? rec.logical_bytes : sp.bytes;
      if (len == 0 || !rec.host_range_valid(0, len)) return;
      const bool already_valid =
          rec.is_pool_resident() ? rt_.is_pool_contents_valid(tid, len) : rt_.is_runtime_populated(tid, len);
      if (!already_valid) {
        if (!rt_.table_.device_range_resident_or_bound(tid, 0, len)) return;
        uint8_t* dev_dst = rt_.table_.current_device_ptr(tid, 0, len);
        const bool pageable = rec.host_tier == HostTier::pageable;
        (void)rt_.lanes().h2d([&](cudaStream_t lane) {
          if (pageable) rt_.transfer_engine_.copy_pageable_h2d(dev_dst, rec.host_ptr(), len, lane, /*parallel=*/true);
          else CK(cudaMemcpyAsync(dev_dst, rec.host_ptr(), len, cudaMemcpyHostToDevice, lane));
        });
        used_wc_ring = used_wc_ring || pageable;
        any_h2d_async = true;
        if (rec.is_pool_resident()) rt_.mark_pool_contents_valid(tid, rec.resident_pool_offset, len);
        else rt_.mark_runtime_populated(tid, len);
        ++rt_.last_load_diag_.stepc_count;
        rt_.last_load_diag_.stepc_bytes += len;
      }
      to_release_host.push_back(tid);
    };
    for (const auto& sp : rt_.fixed_resident_holds_) fill_and_release(sp);
    if (!tp_.weights_stay)
      for (const auto& sp : rt_.pool_resident_holds_) fill_and_release(sp);
    if (any_h2d_async) {
      rt_.lanes().sync(FenceStream::kH2DCritical);
      if (used_wc_ring) rt_.transfer_engine_.clear_wc_ring_pending();
    }
  }

  for (int tid : to_release_host) rt_.table_.release_host_backing(tid, &rt_.load_vmm_stats_);
  const ScopedAddMs retier_timer(rt_.last_load_diag_.retier_ms);
  TidFlags cur_res_tids(rt_.table_.size());
  for_each_hold(rt_.fixed_resident_holds_, rt_.pool_resident_holds_,
                [&](const StepPiece& sp) { cur_res_tids.insert(sp.object); });
  auto batch_copy = [this](const ObjectTable::HostCopySpan* spans, size_t count) {
    std::vector<HostTransferEngine::CopySpan> tmp(count);
    for (size_t i = 0; i < count; ++i) tmp[i] = {spans[i].dst, spans[i].src, spans[i].bytes};
    rt_.transfer_engine_.parallel_memcpy_batch(tmp.data(), tmp.size());
  };
  if (!tp_.weights_stay) {
    std::vector<int> demote_ids;
    for (size_t i = 0; i < rt_.table_.size(); ++i) {
      const int tid = int(i);
      if (cur_res_tids.contains(tid) || rt_.has_pending_eviction_for_object(tid)) continue;
      const auto& rec = rt_.table_.get(tid);
      if (is_weight_object_kind(rec.kind) && rec.host_tier == HostTier::pinned &&
          rec.planned_host_tier == HostTier::pageable) {
        demote_ids.push_back(tid);
      }
    }
    if (!demote_ids.empty()) {
      rt_.table_.retier_host_backing_batch(demote_ids, HostTier::pageable, &rt_.load_vmm_stats_, batch_copy);
    }
  }
  auto try_retier_pinned = [&](const std::vector<int>& ids) {
    if (ids.empty()) return;
    try {
      rt_.table_.retier_host_backing_batch(ids, HostTier::pinned, &rt_.load_vmm_stats_, batch_copy);
    } catch (const OutOfHostMemory&) {
      // bind_weights verifies any unresolved host reads and retries after emergency reclaim.
      (void)cudaGetLastError();
      rt_.note_pinned_oom();
    }
  };
  // Dense host reads have no pageable kernel. Reserve their backing before either streamed pulls or optional expert
  // gathers. The latter two have a byte-exact pageable path.
  std::vector<int> required, optional;
  TidFlags seen(rt_.table_.size());
  size_t raw = 0;
  const size_t base = rt_.active_host_lent_bytes(), backed = rt_.table_.pinned_span_free_bytes();
  const size_t cap = host_pool_live_cap();
  auto consider = [&](int tid, bool mandatory) {
    if (tid < 0 || !seen.insert(tid) || cur_res_tids.contains(tid) || rt_.has_pending_eviction_for_object(tid)) return;
    const auto& rec = rt_.table_.get(tid);
    if (!is_weight_object_kind(rec.kind) || rec.host_tier != HostTier::pageable ||
        (!mandatory && rec.planned_host_tier != HostTier::pinned)) {
      return;
    }
    const size_t next = raw + align_up_256(rec.logical_bytes);
    if (!mandatory && exceeds_pinned_cap(base, next, backed, gran, cap)) return;
    raw = next;
    (mandatory ? required : optional).push_back(tid);
  };
  for (int tid : rt_.host_read_tids_) {
    if (rt_.table_.get(tid).kind != ObjectClass::expert_group) consider(tid, true);
  }
  if (!required.empty()) {
    const size_t total = base + vmm::round_up(sat_sub(raw, backed), gran);
    if (total > cap && plan_.phase == 0u) {
      reclaim_pinned_for_prefill(total - cap, /*post_commit=*/true, required, /*record_oom=*/false);
    }
    try_retier_pinned(required);
  }
  if (plan_.phase == 0u) {
    for_each_pull(rt_.lists_, [&](const StepPiece& p) {
      if (p.bytes) consider(p.object, false);
    });
  }
  for (int tid : rt_.host_read_tids_) consider(tid, false);
  try_retier_pinned(optional);
  reclaim_idle_pageable_spans(rt_.table_);
}

size_t PhaseSwitch::size_stage_ring_and_host_pool(size_t live_weight_pinned) {
  const size_t desired_pool = std::max(live_weight_pinned + tp_.sim_host_peak,
                                       live_weight_pinned + tp_.pers_host_total + tp_.non_pers_host_peak);
  // The plan's pinned peak names what it keeps mapped past its own needs (the core prices that room against making it
  // again): the pool, the stage ring and the transfer buffers stay within it.  A prefill pass maps its write-back and
  // scratch again whatever is trimmed here: the warm cap keeps them.
  if (plan_.phase == 0u) {
    rt_.pass_pinned_need_ =
        rt_.active_host_lent_bytes() + tp_.pers_host_total + tp_.non_pers_host_peak + tp_.sim_stage_ring_bytes;
  }
  const size_t tight_pin_cap = std::min(live_pinned_ceiling_, rt_.warm_pinned_cap(plan_.host_peak_bytes));
  if (plan_.phase == 0u && tp_.sim_stage_ring_bytes > 0) {
    const size_t cur_ring = rt_.executor_.stage_ring_bytes();
    const bool ring_fits_cap = (tight_pin_cap == kNoCap) || (desired_pool + cur_ring <= tight_pin_cap);
    if (cur_ring < tp_.sim_stage_ring_bytes || (cur_ring > tp_.sim_stage_ring_bytes && !ring_fits_cap)) {
      rt_.transfer_engine_.release_transient_bounces();
      release_stage_ring_timed();
      const size_t created = rt_.host_pool_.created_bytes(), lent = rt_.active_host_lent_bytes();
      const size_t unlent = sat_sub(created, lent);
      const size_t trim_cap =
          (tight_pin_cap < kNoCap && tight_pin_cap > tp_.sim_stage_ring_bytes)
              ? (tight_pin_cap - tp_.sim_stage_ring_bytes)
              : kNoCap;
      if (trim_cap < kNoCap) {
        if (created > trim_cap) rt_.trim_host_pool_reclaiming(sat_sub(trim_cap, lent), &rt_.load_vmm_stats_);
      } else if (unlent > 0) {
        const size_t keep_idle = host_ram_pressure_high(rt_.active_pageable_lent_bytes())
                                     ? sat_sub(desired_pool, lent)
                                     : sat_sub(unlent, tp_.sim_stage_ring_bytes);
        rt_.trim_host_pool_reclaiming(keep_idle, &rt_.load_vmm_stats_);
      }
    }
    // Enforce live_pinned_ceiling_ BEFORE cudaHostAlloc(stage_ring) so host_pool + stage_ring never exhausts WDDM
    // driver command-buffer headroom needed by subsequent bind copies and events.
    if (live_pinned_ceiling_ < kNoCap) {
      const size_t cur_pin = total_live_pinned(rt_);
      const size_t ring_delta = sat_sub(tp_.sim_stage_ring_bytes, rt_.executor_.stage_ring_bytes());
      if (ring_delta > 0 && cur_pin + ring_delta > live_pinned_ceiling_) {
        reclaim_pinned_for_prefill(cur_pin + ring_delta - live_pinned_ceiling_, /*post_commit=*/true, {},
                                   /*record_oom=*/false);
      }
    }
    const ScopedAddMs timer(rt_.last_load_diag_.stage_ring_ms);
    try {
      rt_.executor_.preallocate_stage_ring(rt_.lists_);
    } catch (...) {
      (void)cudaGetLastError();
      // Reclaim every recreatable pinned transfer buffer and idle host pool page before retrying.
      ignore_errors([&] { rt_.drain_evictions(); });
      release_recreatable_pinned(rt_, &rt_.load_vmm_stats_, /*drop_stage_ring=*/false);
      try {
        rt_.executor_.preallocate_stage_ring(rt_.lists_);
      } catch (...) {
        reclaim_pinned_for_prefill(tp_.sim_stage_ring_bytes, /*post_commit=*/true);
        rt_.executor_.preallocate_stage_ring(rt_.lists_);
      }
    }
  } else if (rt_.executor_.stage_ring_bytes() > 0 &&
             ((plan_.phase == 1u && has_pinned_host_read_kv(rt_.table_, tp_.host_read_kv_tids)) ||
              (tight_pin_cap < kNoCap && desired_pool + rt_.executor_.stage_ring_bytes() > tight_pin_cap))) {
    release_stage_ring_timed();
  }
  if (rt_.transfer_engine_.transient_bounce_bytes() > 0 && tight_pin_cap < kNoCap &&
      desired_pool + rt_.executor_.stage_ring_bytes() + rt_.transfer_engine_.transient_bounce_bytes() > tight_pin_cap) {
    rt_.transfer_engine_.release_transient_bounces();
  }
  const size_t tight_pool_cap =
      tight_pin_cap < kNoCap ? sat_sub(tight_pin_cap, rt_.transfer_engine_.total_accounted_pinned_bytes()) : kNoCap;
  const size_t prewarm_target = std::min(desired_pool, tight_pool_cap);
  if (prewarm_target > rt_.host_pool_.created_bytes()) {
    ignore_host_oom([&] { rt_.host_pool_.prewarm(prewarm_target, &rt_.load_vmm_stats_); });
  } else if (tight_pool_cap < kNoCap && rt_.host_pool_.created_bytes() > tight_pool_cap) {
    rt_.trim_host_pool_reclaiming(sat_sub(tight_pool_cap, rt_.active_host_lent_bytes()), &rt_.load_vmm_stats_);
  }
  return tight_pool_cap;
}

void PhaseSwitch::prepare_host_read_kv() {
  const size_t gran = rt_.dev_pool_.granule();
  for (int tid : tp_.host_read_kv_tids) {
    const auto& rec = rt_.table_.get(tid);
    if (rec.logical_bytes == 0) continue;
    const HostTier dst_tier = planned_or_pinned_tier(rec);
    const auto sit = tp_.active_spans_by_tid.find(tid);
    const bool has_sparse = (sit != tp_.active_spans_by_tid.end() && !sit->second.empty());
    size_t sparse_gran_bytes = 0;
    if (has_sparse)
      for (const StepPiece& sp : sit->second) sparse_gran_bytes += vmm::round_up(sp.bytes, gran);
    auto setup_host_read_kv = [&] {
      const auto& cur = rt_.table_.get(tid);
      if (has_sparse && !preserve_resident_kv_ && cur.has_host_backing() &&
          cur.host_mapped_bytes > sparse_gran_bytes + gran) {
        rt_.table_.release_host_backing(tid, &rt_.load_vmm_stats_);
      }
      if (cur.host_tier != HostTier::none && cur.host_tier != dst_tier) {
        rt_.table_.retier_host_backing(tid, dst_tier, &rt_.load_vmm_stats_);
      }
      auto ensure_span = [&](size_t off, size_t len) {
        rt_.table_.ensure_host_backing_range(tid, off, len, dst_tier, &rt_.load_vmm_stats_);
        if (is_persistent_kv_or_state(rec.kind)) rt_.table_.add_host_valid_range(tid, off, len);
      };
      if (has_sparse)
        for (const StepPiece& sp : sit->second) ensure_span(sp.offset, sp.bytes);
      else
        ensure_span(0, rec.logical_bytes);
    };
    try {
      retry_after_reclaim(setup_host_read_kv, [&] {
        if (dst_tier != HostTier::pinned) return false;
        const size_t want_bytes = has_sparse ? sparse_gran_bytes : rec.logical_bytes;
        if (plan_.phase == 0u) reclaim_pinned_for_prefill(want_bytes, /*post_commit=*/true, tp_.host_read_kv_tids);
        else rt_.reclaim_emergency_pinned_memory(want_bytes + (size_t(128) << 20), /*release_stage_ring=*/true);
        return true;
      });
    } catch (const std::exception& e) {
      const std::string detail =
          format_host_read_kv_error(e, rec, dst_tier, tp_.host_read_kv_tids.size(), rt_.host_pool_, rt_.table_);
      if (dynamic_cast<const OutOfHostMemory*>(&e)) throw OutOfHostMemory(detail);
      if (dynamic_cast<const OutOfDeviceMemory*>(&e)) throw OutOfDeviceMemory(detail);
      throw std::runtime_error(detail);
    }
  }
}

void PhaseSwitch::prepare_prefill_scratch_and_writebacks(size_t live_weight_pinned, size_t tight_pool_cap) {
  if (plan_.phase != 0u) return;
  const ScopedAddMs timer(rt_.last_load_diag_.scratch_wb_ms);
  for (const auto& [tid, max_end] : tp_.non_pers_max_wb) rt_.table_.set_host_scratch_hint(tid, max_end);
  if (tp_.non_pers_host_peak > 0 && live_weight_pinned + tp_.pers_host_total < tight_pool_cap) {
    const size_t scratch_target =
        std::min(tp_.non_pers_host_peak, tight_pool_cap - (live_weight_pinned + tp_.pers_host_total));
    if (scratch_target > 0) {
      ignore_host_oom([&] { rt_.table_.prewarm_transient_pinned_scratch(scratch_target, nullptr); });
    }
  }
  for (const auto& [tid, ranges] : tp_.pers_wb_ranges) {
    const auto& prec = rt_.table_.get(tid);
    HostTier wb_tier = planned_or_pinned_tier(prec);
    if (prec.has_host_backing() && prec.host_tier != wb_tier) {
      if (wb_tier == HostTier::pageable) rt_.table_.retier_host_backing(tid, HostTier::pageable, &rt_.load_vmm_stats_);
      // Keep already-pageable persistent write-back state in pageable instead of colliding on tier mismatch.
      else wb_tier = prec.host_tier;
    }
    // Write-back backing uncounted in the load's statistics (a spill's move of what is there counted).
    const PinnedSpill wb_spill{rt_.table_, nullptr, &rt_.load_vmm_stats_, &rt_};
    for (const auto& [lo, hi] : ranges) {
      if (hi <= lo) continue;
      const size_t len = hi - lo;
      wb_tier = ensure_backing_or_spill(wb_spill, tid, lo, len, wb_tier, [&, id = tid] {
        reclaim_pinned_for_prefill(len, /*post_commit=*/true, {id});
        return true;
      });
    }
  }
}

void PhaseSwitch::issue_post_commit_copies() {
  rt_.pass_pinned_need_ = 0;
  if (!tp_.simulate_pools) return;
  adjust_device_pool();
  rt_.table_.free_transient_host_spans();
  // When entering decode (phase=1), the prior prefill stage_ring is no longer needed; release it before stepC
  // allocates the WC bounce ring when live pinned usage is close to the ceiling.
  if (plan_.phase == 1u && rt_.executor_.stage_ring_bytes() > 0 && live_pinned_ceiling_ < kNoCap) {
    constexpr size_t wc_bytes = HostTransferEngine::kWcRingSlots * HostTransferEngine::kWcRingChunkBytes;
    if (wc_bytes > sat_sub(live_pinned_ceiling_, total_live_pinned(rt_))) release_stage_ring_timed();
  }
  try {
    if (!plan_.loads()) upload_resident_and_retier_weights();
    const size_t live_weight_pinned = rt_.table_.weight_pinned_host_bytes();
    const size_t tight_pool_cap = size_stage_ring_and_host_pool(live_weight_pinned);
    prepare_host_read_kv();
    prepare_prefill_scratch_and_writebacks(live_weight_pinned, tight_pool_cap);
  } catch (...) {
    rt_.reclaim_transient_pinned_memory();
    throw;
  }
}

}  // namespace flyx::cuda::paged
