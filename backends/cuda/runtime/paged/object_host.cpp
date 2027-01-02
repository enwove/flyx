// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Objects' copies in host memory: where each is, in which tier, and what of it is valid.
#include "backends/cuda/runtime/paged/object_table.h"

#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace flyx::cuda::paged {

namespace {

// K/V and recurrent state keep the granules they need, in a range of their own, so a session's parts can be mapped and
// given back without moving it; everything else is a span of an arena.
bool keeps_own_range(const ObjectRecord& rec) {
  return rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::kv_draft ||
         rec.kind == ObjectClass::recurrent_state;
}

// The span that holds `bytes` of an object: a weight's all of it, a step's scratch at least what it will grow to.
HostSpanRequest span_for(const ObjectRecord& rec, size_t bytes) {
  const bool weights = is_weight_object_kind(rec.kind);
  return {std::max(bytes, weights ? rec.logical_bytes : rec.host_scratch_hint_bytes),
          weights ? HostSpanLifetime::persistent : HostSpanLifetime::transient, uint32_t(rec.kind)};
}

// Where the last byte of a host copy may lie.
size_t host_end(const ObjectRecord& rec) {
  size_t end = rec.logical_bytes;
  for (const auto& [lo, hi] : rec.host_valid) end = std::max(end, hi);
  return end;
}

// The valid bytes of `rec`'s host copy, to `to`.
void add_copies(const ObjectRecord& rec, uint8_t* to, std::vector<HostCopySpan>* out) {
  for (const auto& [lo, hi] : rec.host_valid) out->push_back({to + lo, rec.host_ptr() + lo, hi - lo});
}

void run_copies(const std::vector<HostCopySpan>& spans, const ObjectTable::CopyHost& copy) {
  if (spans.empty()) return;
  if (copy) return copy(spans.data(), spans.size());
  for (const auto& s : spans) std::memcpy(s.dst, s.src, s.bytes);
}

}  // namespace

HostArena& ObjectTable::ready_host_arena(HostTier tier, size_t bytes) {
  HostArena& arena = host_arena(tier);
  if (arena.reserved()) return arena;
  // Addresses for every object that may lie there, and 4 GiB more.
  size_t all = 0;
  for (const ObjectRecord& rec : objects_)
    if (rec.active && !keeps_own_range(rec))
      all += vmm::round_up(std::max(rec.logical_bytes, rec.va_bytes), HostSpanPool::kAlign);
  const size_t gran = granule();
  arena.reserve(vmm::round_up(std::max(bytes, all + (size_t(4) << 30)), gran),
                vmm::round_up(std::max(bytes, size_t(1) << 30), gran));
  return arena;
}

void ObjectTable::place_host(ObjectRecord& rec, HostTier tier, const HostSpan& span) {
  rec.host_span = span;
  rec.host_base = host_arena(tier).base();
  rec.host_tier = tier;
}

void ObjectTable::forget_host(ObjectRecord& rec) noexcept {
  rec.host_span = HostSpan{};
  rec.host_base = nullptr;
  rec.host_tier = HostTier::none;
  rec.host_valid.clear();
}

void ObjectTable::ensure_host_backing_range(int id, size_t offset, size_t bytes, HostTier tier, VmmStats* stats) {
  auto& rec = change(id);
  if (bytes == 0) return;
  if (tier == HostTier::none) {
    throw std::invalid_argument("paged ObjectTable::ensure_host_backing_range: HostTier::none requested for " +
                                rec.name);
  }
  rec.check_range(offset, bytes, "ensure_host_backing_range");
  if (rec.has_host_backing() && rec.host_tier != HostTier::none && rec.host_tier != tier) {
    throw std::logic_error("paged ObjectTable::ensure_host_backing_range: object '" + rec.name +
                           "' is already backed in another host tier (call release_host_backing or "
                           "retier_host_backing first)");
  }
  if (keeps_own_range(rec)) {
    back_own_host(rec, tier, {{offset, offset + bytes}}, stats);
    rec.host_tier = tier;
    return;
  }
  const HostSpanRequest want = span_for(rec, offset + bytes);
  if (!rec.host_base) place_host(rec, tier, ready_host_arena(tier, want.bytes).alloc({want}, stats).front());
  else if (offset + bytes > rec.host_span.bytes) move_host_spans({{id, want.bytes}}, tier, stats, {});
}

void ObjectTable::ensure_host_backing_batch(const std::vector<std::pair<int, size_t>>& items, HostTier tier,
                                            VmmStats* stats, std::vector<GranuleRange>* unopened) {
  std::vector<int> ids;
  std::vector<HostSpanRequest> wanted;
  size_t total = 0;
  for (const auto& [id, bytes] : items) {
    const auto& rec = get(id);
    if (bytes == 0) continue;
    if (tier == HostTier::none || keeps_own_range(rec) || rec.has_host_backing()) {
      ensure_host_backing(id, bytes, tier, stats);
      continue;
    }
    ids.push_back(id);
    wanted.push_back(span_for(rec, bytes));
    total += vmm::round_up(wanted.back().bytes, HostSpanPool::kAlign);
  }
  if (ids.empty()) return;
  const std::vector<HostSpan> spans = ready_host_arena(tier, total).alloc(wanted, stats, unopened);
  for (size_t i = 0; i < ids.size(); ++i) place_host(change(ids[i]), tier, spans[i]);
}

void ObjectTable::move_host_spans(const std::vector<SpanMove>& moves, HostTier tier, VmmStats* stats,
                                  const CopyHost& copy) {
  std::vector<HostSpanRequest> wanted;
  size_t total = 0;
  for (const SpanMove& move : moves) {
    const HostSpan& old = get(move.id).host_span;
    wanted.push_back({move.bytes, old.lifetime, old.tag});
    total += vmm::round_up(move.bytes, HostSpanPool::kAlign);
  }
  HostArena& arena = ready_host_arena(tier, total);
  const std::vector<HostSpan> spans = arena.alloc(wanted, stats);
  std::vector<HostCopySpan> copies;
  for (size_t i = 0; i < moves.size(); ++i) add_copies(get(moves[i].id), arena.base() + spans[i].offset, &copies);
  run_copies(copies, copy);
  for (size_t i = 0; i < moves.size(); ++i) {
    auto& rec = change(moves[i].id);
    host_arena(rec.host_tier).free(rec.host_span);
    place_host(rec, tier, spans[i]);
  }
}

void ObjectTable::back_own_host(ObjectRecord& rec, HostTier tier, const Intervals& ranges, VmmStats* stats) {
  const bool pinned = tier == HostTier::pinned;
  BackedRange& own = pinned ? rec.pinned : rec.pageable;
  std::vector<size_t> missing;
  for (const auto& [lo, hi] : ranges) own.missing(granules_of(lo, hi - lo, rec.granule), &missing);
  std::sort(missing.begin(), missing.end());
  missing.erase(std::unique(missing.begin(), missing.end()), missing.end());
  if (missing.empty()) return;
  if (!own.va() && pinned) own.place(addresses_.take(rec.va_bytes), rec.va_bytes);
  if (!own.va()) own.reserve(rec.va_bytes, rec.va_bytes);
  if (pinned) {  // what the arena keeps under no span, before new memory
    const PagePool::Usage pool = host_pool_.usage();
    const size_t need = missing.size() * rec.granule;
    if (pool.idle < need) (void)pinned_arena_.reclaim(need - pool.idle, stats);
  }
  own.back(missing, stats);
}

void ObjectTable::retier_host_backing(int id, HostTier dst_tier, VmmStats* stats, const CopyHost& copy) {
  auto& rec = change(id);
  if (dst_tier == HostTier::none) return release_host_backing(id, stats);
  if (!rec.has_host_backing()) {
    const size_t bytes = rec.logical_bytes > 0 ? rec.logical_bytes : rec.va_bytes;
    return ensure_host_backing_range(id, 0, bytes, dst_tier, stats);
  }
  if (rec.host_tier == dst_tier) return;
  if (rec.host_base)
    return move_host_spans({{id, std::max(host_end(rec), rec.host_span.requested)}}, dst_tier, stats, copy);

  Intervals ranges = rec.host_valid;
  if (ranges.empty() && host_end(rec) > 0) ranges.push_back({0, host_end(rec)});
  back_own_host(rec, dst_tier, ranges, stats);
  const bool to_pinned = dst_tier == HostTier::pinned;
  BackedRange &from = to_pinned ? rec.pageable : rec.pinned, &to = to_pinned ? rec.pinned : rec.pageable;
  std::vector<HostCopySpan> copies;
  add_copies(rec, to.ptr(), &copies);
  run_copies(copies, copy);
  (void)from.unback(from.all(), stats);
  rec.host_tier = dst_tier;
}

void ObjectTable::retier_host_backing_batch(const std::vector<int>& ids, HostTier dst_tier, VmmStats* stats,
                                            const CopyHost& copy, size_t max_batch_bytes) {
  const size_t limit = std::max<size_t>(max_batch_bytes, size_t(16) << 20);
  std::vector<SpanMove> wave;
  size_t wave_bytes = 0, from_pageable = 0;
  const auto move_wave = [&] {
    if (wave.empty()) return;
    move_host_spans(wave, dst_tier, stats, copy);
    if (from_pageable > 0) (void)pageable_arena_.reclaim(from_pageable);
    wave.clear();
    wave_bytes = from_pageable = 0;
  };
  for (int id : ids) {
    const auto& rec = get(id);
    if (rec.host_tier == dst_tier) continue;
    if (!rec.host_base || dst_tier == HostTier::none) {
      move_wave();
      retier_host_backing(id, dst_tier, stats, copy);
      continue;
    }
    wave.push_back({id, std::max(host_end(rec), rec.host_span.requested)});
    wave_bytes += wave.back().bytes;
    if (rec.host_tier == HostTier::pageable) from_pageable += rec.host_span.bytes;
    if (wave_bytes >= limit) move_wave();
  }
  move_wave();
}

void ObjectTable::release_host_backing(int id, VmmStats* stats) {
  auto& rec = change(id);
  if (rec.host_base) {
    host_arena(rec.host_tier).free(rec.host_span);
  } else {
    (void)rec.pageable.unback(rec.pageable.all(), stats);
    (void)rec.pinned.unback(rec.pinned.all(), stats);
  }
  forget_host(rec);
}

void ObjectTable::release_host_granule_range(int id, size_t offset, size_t bytes, VmmStats* stats) {
  auto& rec = change(id);
  if (bytes == 0) return;
  rec.check_range(offset, bytes, "release_host_granule_range");
  if (rec.host_base) {
    if (offset == 0 && bytes >= rec.logical_bytes) release_host_backing(id, stats);
    return;
  }
  if (offset % rec.granule != 0)
    throw std::invalid_argument("paged ObjectTable::release_host_granule_range: offset must be granule-aligned");
  if (!rec.has_host_backing()) return;
  BackedRange& own = rec.host_tier == HostTier::pageable ? rec.pageable : rec.pinned;
  (void)own.unback(granules_of(offset, bytes, rec.granule), stats);
  subtract_interval(rec.host_valid, offset, offset + bytes);
  if (own.backed_bytes() == 0) rec.host_tier = HostTier::none;
}

void ObjectTable::free_transient_host_spans() noexcept {
  // Weights hold persistent spans only (span_for).
  for (int id : non_weight_ids_) {
    ObjectRecord& rec = objects_[size_t(id)];
    if (rec.is_transient_host_span()) forget_host(rec);
  }
  pinned_arena_.free_transients();
  pageable_arena_.free_transients();
}

void ObjectTable::exchange_host_places(int a, int b) {
  if (a == b) return;
  ObjectRecord &x = change(a), &y = change(b);
  for (const ObjectRecord* r : {&x, &y})
    if (r->has_host_backing() && !r->is_host_span_backed())
      throw std::logic_error("paged ObjectTable: exchange of a host copy outside the pool: " + r->name);
  if (x.kind != y.kind || x.logical_bytes != y.logical_bytes)
    throw std::logic_error("paged ObjectTable: exchange of unlike host places: " + x.name + " and " + y.name);
  std::swap(x.host_tier, y.host_tier);
  std::swap(x.host_span, y.host_span);
  std::swap(x.host_base, y.host_base);
  std::swap(x.host_valid, y.host_valid);
}

size_t ObjectTable::lock_pageable_working_set(size_t lock_budget, WorkingSetFloorResult* out_floor) {
  if (out_floor) *out_floor = {};
  if (lock_budget == 0) return 0;
  std::vector<BackedRange*> ranges;
  for (ObjectRecord& rec : objects_)
    if (rec.pageable.backed_bytes() > 0) ranges.push_back(&rec.pageable);
  ranges.push_back(&pageable_arena_.range());

  size_t floor = lock_budget + (size_t(256) << 20);
  for (const BackedRange* range : ranges) floor += range->locked_bytes();
  const WorkingSetFloorResult fl = set_working_set_floor(floor);
  if (out_floor) *out_floor = fl;
  if (!fl.ok) return 0;
  size_t locked = 0;
  for (BackedRange* range : ranges) range->lock(lock_budget, &locked);
  return locked;
}

void ObjectTable::prewarm_transient_pinned_scratch(size_t target_bytes, VmmStats* stats) {
  if (target_bytes == 0) return;
  HostArena& arena = ready_host_arena(HostTier::pinned, target_bytes);
  arena.free(arena.alloc({{target_bytes, HostSpanLifetime::transient, uint32_t(ObjectClass::row_result)}}, stats)
                 .front());
}

void ObjectTable::set_host_scratch_hint(int id, size_t bytes) { change(id).host_scratch_hint_bytes = bytes; }

void ObjectTable::add_host_valid_range(int id, size_t offset, size_t bytes) {
  auto& rec = change(id);
  rec.check_range(offset, bytes, "add_host_valid_range");
  add_interval(rec.host_valid, offset, offset + bytes);
}

void ObjectTable::clear_host_valid_range(int id, size_t offset, size_t bytes) {
  if (bytes == 0) return;
  subtract_interval(change(id).host_valid, offset, offset + bytes);
}

void ObjectTable::clear_host_valid(int id) { change(id).host_valid.clear(); }

void ObjectTable::mark_dirty_range(int id, size_t offset, size_t bytes) {
  auto& rec = change(id);
  rec.check_range(offset, bytes, "mark_dirty_range");
  add_interval(rec.dirty_ranges, offset, offset + bytes);
}

void ObjectTable::clear_dirty_range(int id, size_t offset, size_t bytes) {
  subtract_interval(change(id).dirty_ranges, offset, offset + bytes);
}

void ObjectTable::mark_dirty(int id, bool dirty) {
  auto& rec = change(id);
  if (dirty) add_interval(rec.dirty_ranges, 0, rec.logical_bytes > 0 ? rec.logical_bytes : rec.va_bytes);
  else rec.dirty_ranges.clear();
}

}  // namespace flyx::cuda::paged
