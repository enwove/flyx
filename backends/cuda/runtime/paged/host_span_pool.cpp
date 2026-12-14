// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/host_span_pool.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace flyx::cuda::paged {
namespace {

constexpr size_t round_down(size_t n, size_t unit) { return unit ? n / unit * unit : n; }

}  // namespace

HostSpanPool::HostSpanPool(HostSpanBacking backing)
    : granule_(backing.granule_bytes),
      capacity_(0),
      budget_cap_(0),
      map_chunk_(std::move(backing.map_chunk)),
      unmap_chunk_(std::move(backing.unmap_chunk)) {
  if (granule_ == 0 || granule_ % kAlign != 0) {
    throw std::invalid_argument("host span pool: granule_bytes must be a positive multiple of 256");
  }
  if (!map_chunk_ || !unmap_chunk_) throw std::invalid_argument("host span pool: map_chunk and unmap_chunk are needed");
  capacity_ = round_down(backing.va_capacity_bytes, granule_);
  budget_cap_ = std::min(round_down(backing.budget_bytes, granule_), capacity_);
}

HostSpanPool::~HostSpanPool() {
  // Whatever is still live, the range goes away with the pool: every chunk is unmapped, top down.
  while (mapped_end_ > 0) {
    mapped_end_ -= granule_;
    try {
      unmap_chunk_(mapped_end_, granule_);
    } catch (...) {
    }
  }
}

void HostSpanPool::insert_free(size_t offset, size_t bytes) {
  auto next = free_.lower_bound(offset);
  if (next != free_.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second == offset) {
      offset = prev->first;
      bytes += prev->second;
      free_.erase(prev);
    }
  }
  if (next != free_.end() && offset + bytes == next->first) {
    bytes += next->second;
    free_.erase(next);
  }
  free_[offset] = bytes;
}

void HostSpanPool::take_free(size_t offset, size_t bytes) {
  auto it = free_.upper_bound(offset);
  if (it == free_.begin()) throw std::logic_error("host span pool: carving a span outside the free list");
  --it;
  const size_t lo = it->first;
  const size_t hi = it->first + it->second;
  if (offset < lo || offset + bytes > hi) throw std::logic_error("host span pool: carving a span outside its free span");
  free_.erase(it);
  if (offset > lo) free_[lo] = offset - lo;
  if (offset + bytes < hi) free_[offset + bytes] = hi - (offset + bytes);
}

void HostSpanPool::note_marks() {
  hw_live_ = std::max(hw_live_, live_bytes_);
  hw_mapped_ = std::max(hw_mapped_, mapped_end_);
}

HostSpanStatus HostSpanPool::grow_for(size_t need) {
  size_t top_free = 0;
  if (!free_.empty()) {
    const auto& last = *free_.rbegin();
    if (last.first + last.second == mapped_end_) top_free = last.second;
  }
  const size_t missing = need > top_free ? need - top_free : 0;
  const size_t chunks = (missing + granule_ - 1) / granule_;
  if (chunks > (capacity_ - mapped_end_) / granule_) return HostSpanStatus::over_capacity;
  const size_t new_end = mapped_end_ + chunks * granule_;
  if (new_end > budget_cap_) return HostSpanStatus::over_budget;
  while (mapped_end_ < new_end) {
    ++map_calls_;
    // A throw propagates with the pool consistent: every chunk mapped so far is free and counted in mapped_end_.
    if (!map_chunk_(mapped_end_, granule_)) return HostSpanStatus::map_failed;
    insert_free(mapped_end_, granule_);
    mapped_end_ += granule_;
    note_marks();
  }
  return HostSpanStatus::ok;
}

HostSpanStatus HostSpanPool::alloc_one(const HostSpanRequest& request, HostSpan* out) {
  if (request.bytes == 0 || request.bytes > std::numeric_limits<size_t>::max() - (kAlign - 1)) {
    return HostSpanStatus::invalid_request;
  }
  const size_t need = (request.bytes + kAlign - 1) & ~(kAlign - 1);
  const bool transient = request.lifetime == HostSpanLifetime::transient;
  auto find_fit = [&](size_t* offset) {
    if (transient) {
      for (auto it = free_.rbegin(); it != free_.rend(); ++it) {
        if (it->second >= need) {
          *offset = it->first + it->second - need;
          return true;
        }
      }
      return false;
    }
    for (const auto& [lo, bytes] : free_) {
      if (bytes >= need) {
        *offset = lo;
        return true;
      }
    }
    return false;
  };
  size_t offset = 0;
  if (!find_fit(&offset)) {
    const HostSpanStatus grown = grow_for(need);
    if (grown != HostSpanStatus::ok) return grown;
    if (!find_fit(&offset)) throw std::logic_error("host span pool: grown top free span does not fit its request");
  }
  take_free(offset, need);
  HostSpan span;
  span.offset = offset;
  span.bytes = need;
  span.requested = request.bytes;
  span.lifetime = request.lifetime;
  span.tag = request.tag;
  live_.emplace(offset, span);
  live_bytes_ += need;
  requested_live_bytes_ += request.bytes;
  if (transient) {
    transient_live_bytes_ += need;
    ++transient_live_spans_;
  }
  note_marks();
  *out = span;
  return HostSpanStatus::ok;
}

void HostSpanPool::release(const HostSpan& span) {
  live_.erase(span.offset);
  live_bytes_ -= span.bytes;
  requested_live_bytes_ -= span.requested;
  if (span.lifetime == HostSpanLifetime::transient) {
    transient_live_bytes_ -= span.bytes;
    --transient_live_spans_;
  }
  insert_free(span.offset, span.bytes);
}

void HostSpanPool::unmap_top_to(size_t target, bool swallow) {
  while (mapped_end_ > target) {
    if (free_.empty()) return;
    auto top = std::prev(free_.end());
    const size_t chunk = mapped_end_ - granule_;
    if (top->first + top->second != mapped_end_ || top->first > chunk) return;  // the top chunk holds a live span
    ++unmap_calls_;
    try {
      unmap_chunk_(chunk, granule_);
    } catch (...) {
      ++unmap_failures_;
      if (swallow) return;
      throw;  // the chunk stays mapped and free: consistent
    }
    if (top->first == chunk) {
      free_.erase(top);
    } else {
      top->second -= granule_;
    }
    mapped_end_ = chunk;
  }
}

void HostSpanPool::rollback(const std::vector<HostSpan>& taken, size_t mapped_before, size_t hw_live_before) {
  for (auto it = taken.rbegin(); it != taken.rend(); ++it) release(*it);
  unmap_top_to(mapped_before, /*swallow=*/true);
  hw_live_ = hw_live_before;
}

std::vector<HostSpan> HostSpanPool::alloc_batch(const std::vector<HostSpanRequest>& requests, HostSpanStatus* status) {
  if (status) *status = HostSpanStatus::ok;
  if (requests.empty()) {
    if (status) *status = HostSpanStatus::invalid_request;
    ++failed_allocs_;
    return {};
  }
  const size_t mapped_before = mapped_end_;
  const size_t hw_live_before = hw_live_;
  std::vector<HostSpan> taken;
  taken.reserve(requests.size());
  try {
    for (const HostSpanRequest& request : requests) {
      HostSpan span;
      const HostSpanStatus st = alloc_one(request, &span);
      if (st != HostSpanStatus::ok) {
        rollback(taken, mapped_before, hw_live_before);
        ++failed_allocs_;
        if (status) *status = st;
        return {};
      }
      taken.push_back(span);
    }
  } catch (...) {
    rollback(taken, mapped_before, hw_live_before);
    ++failed_allocs_;
    throw;
  }
  return taken;
}

HostSpan HostSpanPool::alloc(size_t bytes, uint32_t tag, HostSpanLifetime lifetime, HostSpanStatus* status) {
  std::vector<HostSpan> spans = alloc_batch({HostSpanRequest{bytes, lifetime, tag}}, status);
  return spans.empty() ? HostSpan{} : spans.front();
}

bool HostSpanPool::free(const HostSpan& span) {
  if (!span.valid()) return false;
  const auto it = live_.find(span.offset);
  if (it == live_.end() || it->second.bytes != span.bytes || it->second.lifetime != span.lifetime) return false;
  release(it->second);
  return true;
}

size_t HostSpanPool::free_transients() {
  std::vector<HostSpan> transients;
  transients.reserve(transient_live_spans_);
  for (const auto& [offset, span] : live_) {
    if (span.lifetime == HostSpanLifetime::transient) transients.push_back(span);
  }
  for (const HostSpan& span : transients) release(span);
  return transients.size();
}

HostSpanTrim HostSpanPool::trim_to(size_t new_budget_bytes) {
  budget_cap_ = std::min(round_down(new_budget_bytes, granule_), capacity_);
  const size_t before = mapped_end_;
  unmap_top_to(budget_cap_, /*swallow=*/false);
  HostSpanTrim trim;
  trim.unmapped_bytes = before - mapped_end_;
  trim.mapped_bytes = mapped_end_;
  trim.over_budget = mapped_end_ > budget_cap_;
  return trim;
}

std::optional<HostSpan> HostSpanPool::lookup(size_t offset) const {
  const auto it = live_.find(offset);
  if (it == live_.end()) return std::nullopt;
  return it->second;
}

HostSpanStats HostSpanPool::stats() const {
  HostSpanStats s;
  s.live_spans = live_.size();
  s.live_bytes = live_bytes_;
  s.requested_live_bytes = requested_live_bytes_;
  s.transient_live_bytes = transient_live_bytes_;
  s.transient_live_spans = transient_live_spans_;
  s.persistent_live_bytes = live_bytes_ - transient_live_bytes_;
  s.mapped_bytes = mapped_end_;
  s.mapped_chunks = mapped_end_ / granule_;
  s.budget_bytes = budget_cap_;
  s.free_bytes = mapped_end_ - live_bytes_;
  s.free_spans = free_.size();
  for (const auto& [offset, bytes] : free_) s.largest_free_bytes = std::max(s.largest_free_bytes, bytes);
  if (!free_.empty()) {
    const auto& top = *free_.rbegin();
    if (top.first + top.second == mapped_end_) {
      const size_t first_whole = (top.first + granule_ - 1) / granule_ * granule_;
      s.trimmable_bytes = mapped_end_ > first_whole ? mapped_end_ - first_whole : 0;
    }
  }
  s.fragmentation = s.free_bytes ? 1.0 - double(s.largest_free_bytes) / double(s.free_bytes) : 0.0;
  s.high_watermark_live_bytes = hw_live_;
  s.high_watermark_mapped_bytes = hw_mapped_;
  s.map_calls = map_calls_;
  s.unmap_calls = unmap_calls_;
  s.failed_allocs = failed_allocs_;
  s.unmap_failures = unmap_failures_;
  return s;
}

bool HostSpanPool::check_invariants() const {
  if (mapped_end_ % granule_ != 0 || mapped_end_ > capacity_) return false;
  // Free and live spans, in offset order, tile [0, mapped_end_) exactly; no two free spans touch.
  auto f = free_.begin();
  auto l = live_.begin();
  size_t at = 0;
  bool last_free = false;
  size_t live_sum = 0;
  size_t transient_sum = 0;
  size_t transient_count = 0;
  while (f != free_.end() || l != live_.end()) {
    const bool take_free = l == live_.end() || (f != free_.end() && f->first < l->first);
    const size_t offset = take_free ? f->first : l->first;
    const size_t bytes = take_free ? f->second : l->second.bytes;
    if (offset != at || bytes == 0 || offset % kAlign != 0 || bytes % kAlign != 0) return false;
    if (take_free) {
      if (last_free) return false;
      ++f;
    } else {
      if (l->second.offset != offset || l->second.requested > bytes) return false;
      live_sum += bytes;
      if (l->second.lifetime == HostSpanLifetime::transient) {
        transient_sum += bytes;
        ++transient_count;
      }
      ++l;
    }
    last_free = take_free;
    at = offset + bytes;
  }
  return at == mapped_end_ && live_sum == live_bytes_ && transient_sum == transient_live_bytes_ &&
         transient_count == transient_live_spans_;
}

}  // namespace flyx::cuda::paged
