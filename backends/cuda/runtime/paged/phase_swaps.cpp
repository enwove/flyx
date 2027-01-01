// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The shared pool's changes in place: weights that enter it from pinned host memory (promotions), weights that leave it
// for host memory (evictions) and weights, K/V and state that move between two slots (relocations), all while the pool
// stays mapped.  A copy may write only bytes no copy still to come reads: PoolSwaps issues what is free to go in waves,
// and breaks a ring of moves by setting one aside, in a free range of the pool, or else in host memory.
#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/phase_switch_parts.h"

#include <optional>
#include <unordered_map>

namespace flyx::cuda::paged {

namespace {

using namespace phase_switch_detail;
using Range = std::pair<size_t, size_t>;  // [first, second)

constexpr size_t kWaveBytes = size_t(32) << 20;
constexpr size_t kBounceBytes = size_t(16) << 20;
constexpr size_t kMinSelfOverlapChunk = size_t(64) << 10;
constexpr size_t kMovesAWave = 32;  // set aside in the pool

bool ranges_overlap(size_t a0, size_t alen, size_t b0, size_t blen) noexcept {
  return spans_overlap(a0, a0 + alen, b0, b0 + blen);
}

// The bytes copies still to come read, sorted and disjoint: what no copy may write yet.
class SourceIndex {
 public:
  void rebuild(const std::vector<PoolWaveEvict>& evicts, const std::vector<PoolD2dReloc>& moves) {
    spans_.clear();
    spans_.reserve(evicts.size() + moves.size());
    for (const auto& ev : evicts) spans_.push_back({ev.old_off, ev.old_off + ev.bytes, -1, false});
    for (const auto& d : moves) spans_.push_back({d.old_off, d.old_off + d.bytes, d.tid, false});
    std::sort(spans_.begin(), spans_.end(), [](const Span& a, const Span& b) { return a.lo < b.lo; });
    by_tid_.clear();
    by_tid_.reserve(moves.size());
    for (size_t i = 0; i < spans_.size(); ++i)
      if (spans_[i].tid >= 0) by_tid_[spans_[i].tid] = i;
  }
  // The move of `tid` is issued: its source is free once the copies before it ran.
  void remove(int tid) noexcept {
    if (const auto it = by_tid_.find(tid); it != by_tid_.end()) spans_[it->second].removed = true;
  }
  bool blocked(size_t off, size_t len, int ignore_tid = -1) const noexcept {
    const size_t end = off + len;
    auto it = std::upper_bound(spans_.begin(), spans_.end(), off, [](size_t v, const Span& s) { return v < s.hi; });
    for (; it != spans_.end() && it->lo < end; ++it) {
      if (!it->removed && !(ignore_tid >= 0 && it->tid == ignore_tid)) return true;
    }
    return false;
  }
  bool blocks(const PoolD2dReloc& d) const noexcept { return blocked(d.new_off, d.bytes, d.tid); }

 private:
  struct Span {
    size_t lo = 0, hi = 0;
    int tid = -1;
    bool removed = false;
  };
  std::vector<Span> spans_;
  std::unordered_map<int, size_t> by_tid_;
};

// Takes the items whose index `take` says yes to out of `items`, asked in order; the others keep theirs.
template <class T, class Take>
std::vector<T> take_from(std::vector<T>& items, Take&& take) {
  std::vector<T> taken;
  size_t kept = 0;
  for (size_t i = 0; i < items.size(); ++i) {
    if (take(i)) taken.push_back(items[i]);
    else items[kept++] = items[i];
  }
  items.resize(kept);
  return taken;
}

// The moves that can go now, looked at from either end: one that goes frees its source for the next looked at.  A move
// onto its own bytes goes in chunks of the distance (copy_arena_d2d), so a short one waits to be set aside.
std::vector<PoolD2dReloc> take_ready(std::vector<PoolD2dReloc>& moves, SourceIndex& sources, bool from_end) {
  std::vector<PoolD2dReloc> ready;
  std::vector<uint8_t> taken(moves.size(), 0);
  for (size_t step = 0; step < moves.size(); ++step) {
    const size_t i = from_end ? moves.size() - 1u - step : step;
    const PoolD2dReloc& d = moves[i];
    if (sources.blocks(d)) continue;
    const size_t distance = d.new_off < d.old_off ? d.old_off - d.new_off : d.new_off - d.old_off;
    if (ranges_overlap(d.new_off, d.bytes, d.old_off, d.bytes) && distance < kMinSelfOverlapChunk) continue;
    ready.push_back(d);
    taken[i] = 1;
    sources.remove(d.tid);
  }
  if (!ready.empty()) (void)take_from(moves, [&](size_t i) { return taken[i] != 0; });
  return ready;
}

// Up to a wave's bytes of evictions, those in the way of a promotion or a move first.
std::vector<PoolWaveEvict> take_evictions(std::vector<PoolWaveEvict>& evicts,
                                          const std::vector<PoolWavePromote>& promotes,
                                          const std::vector<PoolD2dReloc>& moves) {
  std::vector<PoolWaveEvict> chosen;
  if (evicts.empty()) return chosen;
  std::vector<SpanRange> wanted;
  wanted.reserve(promotes.size() + moves.size());
  for (const auto& pr : promotes) wanted.push_back({pr.new_off, pr.new_off + pr.bytes});
  for (const auto& d : moves) wanted.push_back({d.new_off, d.new_off + d.bytes});
  const SpanAnyIndex wanted_index(wanted);
  size_t bytes = 0;
  std::vector<uint8_t> taken(evicts.size(), 0);
  for (const bool in_the_way : {true, false}) {
    for (size_t i = 0; i < evicts.size() && bytes < kWaveBytes; ++i) {
      const PoolWaveEvict& ev = evicts[i];
      if (taken[i] || (in_the_way && !wanted_index.any(ev.old_off, ev.old_off + ev.bytes))) continue;
      if (!chosen.empty() && bytes + ev.bytes > kWaveBytes) continue;
      bytes += ev.bytes;
      chosen.push_back(ev);
      taken[i] = 1;
    }
  }
  if (!chosen.empty()) (void)take_from(evicts, [&](size_t i) { return taken[i] != 0; });
  return chosen;
}

// The move to set aside in host memory: the smallest whose place is free, else the smallest with a host copy, else the
// smallest.  Its index, and whether its place is free.
std::pair<size_t, bool> pick_to_set_aside(const std::vector<PoolD2dReloc>& moves, const SourceIndex& sources) {
  auto smallest = [&](auto&& pred) {
    size_t pick = moves.size();
    for (size_t i = 0; i < moves.size(); ++i)
      if (pred(moves[i]) && (pick == moves.size() || moves[i].bytes < moves[pick].bytes)) pick = i;
    return pick;
  };
  size_t pick = smallest([&](const PoolD2dReloc& d) { return !sources.blocks(d); });
  if (pick < moves.size()) return {pick, true};
  pick = smallest([](const PoolD2dReloc& d) { return d.has_host_copy; });
  if (pick == moves.size()) pick = smallest([](const PoolD2dReloc&) { return true; });
  return {pick, false};
}

// The ranges of [0, mapped) outside `busy`, each from a multiple of 256.
std::vector<Range> free_ranges(std::vector<Range> busy, size_t mapped) {
  std::sort(busy.begin(), busy.end());
  std::vector<Range> out;
  size_t end = 0;
  for (const auto& [lo, hi] : busy) {
    if (const size_t from = align_up_256(end); lo > from) out.push_back({from, lo});
    end = std::max(end, hi);
  }
  if (const size_t from = align_up_256(end); mapped > from) out.push_back({from, mapped});
  return out;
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

}  // namespace

// The copies are online batches of the runtime's transfer engine (kH2DCritical: promotions, moves, bounces; kD2H:
// evictions): one waits for the other lane only where it conflicts with a pending batch, and a batch's host work runs
// once its copies completed.  After a failure only the evictions whose copies verifiably completed are published
// (TransferEngine::recover).
class PhaseSwitch::PoolSwaps {
 public:
  PoolSwaps(PhaseSwitch& sw, ReservePlan& rp)
      : sw_(sw), rt_(sw.rt_), table_(sw.rt_.table_), rp_(rp), lanes_(sw.rt_.transfers()),
        arena_(table_.stream_arena_ptr()), mapped_(table_.stream_arena_mapped_bytes()) {}

  void run() {
    find_stationary();
    auto& diag = rt_.last_load_diag_;
    diag.reloc_count += rp_.d2d_reloc.size();
    for (const auto& d : rp_.d2d_reloc) diag.reloc_bytes += d.bytes;
    while (!rp_.d2d_reloc.empty() || !rp_.wave_evict.empty() || !rp_.wave_promote.empty() || !aside_.empty()) {
      lanes_.pump();
      sources_.rebuild(rp_.wave_evict, rp_.d2d_reloc);
      move_all_ready();
      if (issue_wave()) continue;
      if (rp_.d2d_reloc.empty()) break;
      if (!set_aside_in_pool()) set_aside_in_host();
    }
    const ScopedAddMs timer(diag.reloc_d2h_ms);
    lanes_.settle();  // every copy completes and its host work runs before the bindings change
  }

 private:
  // A move set aside in host memory: in the bounce (its one tenant), or in `buf`.
  struct Aside {
    PoolD2dReloc item;
    bool in_bounce = false;
    std::vector<uint8_t> buf;
  };

  // One batch of copies on `lane`, which `body` issues, ordered after the pending ones it conflicts with.
  template <class Body>
  FenceRef batch(FenceStream lane, const std::vector<ArenaAccess>& accesses, Body&& body) {
    lanes_.order_batch(lane, accesses);
    body();
    return lanes_.close_batch(lane, accesses);
  }

  void find_stationary();
  void move_all_ready();
  bool move_ready(bool from_end);
  bool place_aside();
  bool issue_wave();
  void promote(const std::vector<PoolWavePromote>& wave);
  void evict(const std::vector<PoolWaveEvict>& wave);
  void back_eviction(const PoolWaveEvict& ev);
  bool set_aside_in_pool();
  void set_aside_in_host();

  // A move's last copy is issued: its slot holds the object, whose host bytes are K/V's no longer.
  void placed(const PoolD2dReloc& d) {
    if (d.is_kv) table_.clear_host_valid(d.tid);
    sw_.inplace_valid_pool_slots_.push_back({d.tid, d.new_off, d.bytes});
  }
  void to_bounce(const PoolD2dReloc& d) {
    CK(cudaMemcpyAsync(bounce(), arena_ + d.old_off, d.bytes, cudaMemcpyDeviceToHost, rt_.h2d_stream_));
  }
  void from_bounce(const PoolD2dReloc& d) {
    sw_.wrote(d.new_off, d.bytes);
    CK(cudaMemcpyAsync(arena_ + d.new_off, bounce(), d.bytes, cudaMemcpyHostToDevice, rt_.h2d_stream_));
  }
  uint8_t* bounce() const { return lease_ ? lease_->data() : nullptr; }
  size_t bounce_bytes() const { return lease_ ? lease_->bytes() : 0; }
  // The part of the bounce no move sits in, once the copies that used it ran.
  std::pair<uint8_t*, size_t> spare_bounce() {
    if (h2d_pending_) lanes_.sync(kH2d);
    h2d_pending_ = false;
    const size_t at = bounce_taken_ ? bounce_bytes() / 2u : 0u;
    return {lease_ ? bounce() + at : nullptr, bounce_bytes() - at};
  }

  PhaseSwitch& sw_;
  PagedRuntime& rt_;
  ObjectTable& table_;
  ReservePlan& rp_;
  TransferEngine& lanes_;
  uint8_t* const arena_;
  const size_t mapped_;
  SourceIndex sources_;
  std::vector<Range> stationary_;  // what stays where it is, or is still to be read from there by the pass
  std::vector<Aside> aside_;
  // Only a ring of moves with no free range in the pool gets here.  It can take several turns, so the lease lasts
  // through the last copy from it.
  std::optional<HostTransferEngine::StagingLease> lease_;
  bool bounce_taken_ = false;  // a move sits in the bounce (its first half)
  bool h2d_pending_ = false;   // a copy on the H2D lane may still use it
};

void PhaseSwitch::PoolSwaps::find_stationary() {
  const TranslatedPlan& tp = sw_.tp_;
  stationary_.reserve(tp.pool_slots.size() + tp.high_zone_surviving.size());
  for (const auto& slot : tp.pool_slots) {
    const auto prev = tp.prev_pool_by_tid.find(slot.tid);
    const bool stays = prev != tp.prev_pool_by_tid.end() && prev->second.offset == slot.offset &&
                       prev->second.bytes == slot.bytes;
    if (stays || sw_.has_valid_pool_slot(slot.tid, slot.offset, slot.bytes))
      stationary_.push_back({slot.offset, slot.offset + slot.bytes});
  }
  for (const auto& [_, slot] : tp.high_zone_surviving) stationary_.push_back({slot.offset, slot.offset + slot.bytes});
  for (const auto& seg : sw_.pending_async_evict_segments_)
    for (const auto& r : seg.runs) stationary_.push_back({r.lo, r.hi});
}

void PhaseSwitch::PoolSwaps::move_all_ready() {
  for (bool from_end = false;; from_end = !from_end) {
    const bool moved = move_ready(from_end), back = place_aside();
    if (!moved && !back) return;
  }
}

bool PhaseSwitch::PoolSwaps::move_ready(bool from_end) {
  const std::vector<PoolD2dReloc> ready = take_ready(rp_.d2d_reloc, sources_, from_end);
  if (ready.empty()) return false;
  const ScopedAddMs timer(rt_.last_load_diag_.reloc_d2h_ms);
  // A destination may hold an eviction source whose D2H is still reading: sources_ no longer lists the evictions
  // already queued.
  std::vector<ArenaAccess> acc;
  acc.reserve(2 * ready.size());
  for (const auto& d : ready) {
    acc.push_back({d.old_off, d.bytes, false});
    acc.push_back({d.new_off, d.bytes, true});
  }
  (void)batch(kH2d, acc, [&] {
    for (const auto& d : ready) {
      sw_.wrote(d.new_off, d.bytes);
      copy_arena_d2d(arena_, d.new_off, d.old_off, d.bytes, rt_.h2d_stream_);
    }
  });
  h2d_pending_ = true;
  for (const auto& d : ready) placed(d);
  return true;
}

// Brings back every move set aside in host memory whose place is free now.
bool PhaseSwitch::PoolSwaps::place_aside() {
  bool any = false;
  for (size_t i = 0; i < aside_.size();) {
    Aside& a = aside_[i];
    const PoolD2dReloc d = a.item;
    if (sources_.blocked(d.new_off, d.bytes)) {
      ++i;
      continue;
    }
    {
      const ScopedAddMs timer(rt_.last_load_diag_.reloc_d2h_ms);
      if (a.in_bounce) {
        (void)batch(kH2d, {{d.new_off, d.bytes, true}}, [&] { from_bounce(d); });
        h2d_pending_ = true;
        bounce_taken_ = false;
      } else {
        const auto [via, via_bytes] = spare_bounce();
        (void)batch(kH2d, {{d.new_off, d.bytes, true}}, [&] {
          sw_.wrote(d.new_off, d.bytes);
          host_copy::copy_staged<cudaMemcpyHostToDevice>(arena_ + d.new_off, a.buf.data(), d.bytes, rt_.h2d_stream_,
                                                         via, via_bytes, {});
        });
      }
    }
    placed(d);
    aside_.erase(aside_.begin() + ptrdiff_t(i));
    any = true;
  }
  return any;
}

// The next promotions and evictions; false: none can go.
bool PhaseSwitch::PoolSwaps::issue_wave() {
  const bool promotions_alone = rp_.wave_evict.empty() && rp_.d2d_reloc.empty() && aside_.empty();
  const size_t limit = promotions_alone ? kNoCap : kWaveBytes;
  size_t bytes = 0;
  const std::vector<PoolWavePromote> promotes = take_from(rp_.wave_promote, [&](size_t i) {
    const PoolWavePromote& pr = rp_.wave_promote[i];
    if (bytes >= limit || sources_.blocked(pr.new_off, pr.bytes)) return false;
    bytes += pr.bytes;
    return true;
  });
  const std::vector<PoolWaveEvict> evicts = take_evictions(rp_.wave_evict, rp_.wave_promote, rp_.d2d_reloc);
  if (promotes.empty() && evicts.empty()) return false;

  // The promotions first: their copies run while the evictions' host memory is made and their pageable half is copied.
  const FenceRef before = lanes_.last_batch(kH2d);
  if (!promotes.empty()) promote(promotes);
  if (!evicts.empty()) {
    // Earlier waves' promotions free their pinned sources before this wave's evictions are placed, as when every wave
    // drained both streams: the same pinned room decides each eviction's tier.  This wave's own promotions keep
    // running.
    lanes_.wait(lanes_.deferred_through(kH2d, before));
    evict(evicts);
  }
  return true;
}

void PhaseSwitch::PoolSwaps::promote(const std::vector<PoolWavePromote>& wave) {
  std::vector<ArenaAccess> acc;
  acc.reserve(wave.size());
  for (const auto& pr : wave) acc.push_back({pr.new_off, pr.bytes, true});
  const FenceRef promoted = batch(kH2d, acc, [&] {
    for (const auto& pr : wave) {
      sw_.wrote(pr.new_off, pr.bytes);
      sw_.promoted_tids_.push_back(pr.tid);
      CK(cudaMemcpyAsync(arena_ + pr.new_off, table_.get(pr.tid).host_ptr(), pr.bytes, cudaMemcpyHostToDevice,
                         rt_.h2d_stream_));
    }
  });
  for (const auto& pr : wave) {
    // The slot is taken now (set_aside_in_pool keeps out of it); the pinned source is freed once the copy read it, and
    // kept if the switch rolls back.
    sw_.inplace_valid_pool_slots_.push_back({pr.tid, pr.new_off, pr.bytes});
    // (Deferred work outlives this object where a later copy fails: it takes the runtime, not `this`.)
    lanes_.defer(
        promoted, [&rt = rt_, tid = pr.tid] { rt.table_.release_host_backing(tid, &rt.load_vmm_stats_); }, false);
    ++rt_.last_load_diag_.stepc_count;
    rt_.last_load_diag_.stepc_bytes += pr.bytes;
  }
}

void PhaseSwitch::PoolSwaps::evict(const std::vector<PoolWaveEvict>& wave) {
  std::vector<ArenaAccess> acc;
  acc.reserve(wave.size());
  for (const auto& ev : wave) acc.push_back({ev.old_off, ev.bytes, false});
  const FenceRef evicted = batch(kD2h, acc, [&] {
    for (const auto& ev : wave) {
      back_eviction(ev);
      const ObjectRecord& rec = table_.get(ev.tid);
      (void)copy_d2h_host_aware(rt_.transfer_engine_, rec.host_ptr(), rec.host_tier, arena_ + ev.old_off, ev.bytes,
                                rt_.d2h_stream_);
    }
  });
  for (const auto& ev : wave) {
    lanes_.defer(
        evicted,
        [&rt = rt_, tid = ev.tid, bytes = ev.bytes] {
          rt.table_.add_host_valid_range(tid, 0, bytes);
          rt.runtime_populated_.erase(tid);
        },
        true);
  }
}

void PhaseSwitch::PoolSwaps::back_eviction(const PoolWaveEvict& ev) {
  if (rp_.may_spill(ev.tid, table_.get(ev.tid))) {
    const bool over = sw_.over_pinned_cap(ev.bytes, sw_.host_pool_live_cap());
    (void)ensure_backing_immediate_spill(rt_, &rt_.load_vmm_stats_, ev.tid, 0, ev.bytes,
                                         over ? HostTier::pageable : HostTier::pinned);
    return;
  }
  (void)ensure_backing_or_spill(sw_.load_spill(), ev.tid, 0, ev.bytes, HostTier::pinned, [&] {
    // Reclaim drains both streams and demotes host-valid pinned weights: publish earlier waves' evictions first.
    lanes_.sync(kD2h);
    sw_.reclaim_pinned_for_prefill(ev.bytes, /*post_commit=*/false, {ev.tid});
    return true;
  });
}

// Takes moves to free ranges of the pool, which their way goes on from: up to kMovesAWave of those with a free place
// (too near their own bytes to go at once: take_ready), else one that is blocked.  Each is set aside there once.
bool PhaseSwitch::PoolSwaps::set_aside_in_pool() {
  std::vector<Range> busy = stationary_;
  for (const auto& s : sw_.inplace_valid_pool_slots_) busy.push_back({s.offset, s.offset + s.bytes});
  for (const auto& ev : rp_.wave_evict) busy.push_back({ev.old_off, ev.old_off + ev.bytes});
  for (const auto& d : rp_.d2d_reloc) busy.push_back({d.old_off, d.old_off + d.bytes});
  std::vector<Range> free = free_ranges(std::move(busy), mapped_);

  const auto t0 = vmm::Clock::now();
  std::vector<ArenaAccess> acc;
  size_t moved = 0;
  auto set_aside = [&](PoolD2dReloc& d) {
    const auto gap = std::find_if(free.begin(), free.end(), [&](const Range& g) {
      return g.second - g.first >= d.bytes && !ranges_overlap(g.first, d.bytes, d.old_off, d.bytes) &&
             !ranges_overlap(g.first, d.bytes, d.new_off, d.bytes);
    });
    if (gap == free.end()) return;
    const size_t to = gap->first;
    gap->first = align_up_256(to + d.bytes);
    if (gap->first >= gap->second) free.erase(gap);
    // A free range can be an eviction source whose D2H is still reading.
    acc.push_back({d.old_off, d.bytes, false});
    acc.push_back({to, d.bytes, true});
    lanes_.order_batch(kH2d, std::vector<ArenaAccess>(acc.end() - 2, acc.end()));
    sw_.wrote(to, d.bytes);
    copy_arena_d2d(arena_, to, d.old_off, d.bytes, rt_.h2d_stream_);
    sw_.inplace_scratch_ranges_.push_back({to, to + d.bytes});
    d.old_off = to;
    d.scratch_used = true;
    ++moved;
  };
  for (PoolD2dReloc& d : rp_.d2d_reloc)
    if (moved < kMovesAWave && !d.scratch_used && !sources_.blocks(d)) set_aside(d);
  for (PoolD2dReloc& d : rp_.d2d_reloc)
    if (moved == 0 && !d.scratch_used) set_aside(d);
  if (moved == 0) return false;
  h2d_pending_ = true;
  (void)lanes_.close_batch(kH2d, acc);
  rt_.last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t0);
  return true;
}

// Takes one move out of the ring: a weight held twice is dropped (its host copy fills the slot later), anything else
// goes through the bounce at once where its place is free, or waits in the bounce's first half, or in a buffer.
void PhaseSwitch::PoolSwaps::set_aside_in_host() {
  const auto [pick, place_free] = pick_to_set_aside(rp_.d2d_reloc, sources_);
  const PoolD2dReloc d = rp_.d2d_reloc[pick];
  rp_.d2d_reloc.erase(rp_.d2d_reloc.begin() + ptrdiff_t(pick));
  if (d.has_host_copy) {
    sw_.dropped_d2d_tids_.push_back(d.tid);
    return;
  }
  const ScopedAddMs timer(rt_.last_load_diag_.reloc_d2h_ms);
  if (!lease_) lease_.emplace(rt_.transfer_engine_.lease_staging(kBounceBytes));
  if (place_free && !bounce_taken_ && d.bytes <= bounce_bytes()) {
    (void)batch(kH2d, {{d.old_off, d.bytes, false}, {d.new_off, d.bytes, true}}, [&] {
      to_bounce(d);
      from_bounce(d);
    });
    h2d_pending_ = true;
    placed(d);
  } else if (!bounce_taken_ && d.bytes <= bounce_bytes() / 2u) {
    (void)batch(kH2d, {{d.old_off, d.bytes, false}}, [&] { to_bounce(d); });
    h2d_pending_ = bounce_taken_ = true;
    aside_.push_back({d, /*in_bounce=*/true, {}});
  } else {
    const auto [via, via_bytes] = spare_bounce();
    Aside a{d, /*in_bounce=*/false, std::vector<uint8_t>(d.bytes)};
    (void)batch(kD2h, {{d.old_off, d.bytes, false}}, [&] {
      host_copy::copy_staged<cudaMemcpyDeviceToHost>(a.buf.data(), arena_ + d.old_off, d.bytes, rt_.d2h_stream_, via,
                                                     via_bytes, {});
    });
    aside_.push_back(std::move(a));
  }
}

void PhaseSwitch::swap_in_place(ReservePlan& rp) {
  {
    const ScopedAddMs timer(rt_.last_load_diag_.retire_d2h_ms);
    PoolSwaps(*this, rp).run();
  }
  if (tp_.simulate_pools && tp_.arena_mapped_target < tp_.prev_arena_mapped)
    rt_.table_.shrink_stream_arena(tp_.arena_mapped_target);
}

}  // namespace flyx::cuda::paged
