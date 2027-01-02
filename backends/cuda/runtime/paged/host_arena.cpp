// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/host_arena.h"

#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace flyx::cuda::paged {

namespace {

// A member set for the length of a call.
template <class T>
class Set {
 public:
  Set(T& what, T value) : what_(what), before_(std::exchange(what, value)) {}
  Set(const Set&) = delete;
  Set& operator=(const Set&) = delete;
  ~Set() { what_ = before_; }

 private:
  T& what_;
  T before_;
};

}  // namespace

HostArena::~HostArena() {
  pool_.reset();  // unmaps its chunks, the last first
  (void)range_.try_unback(range_.all(), nullptr);
  range_.free_addresses();
}

void HostArena::reserve(size_t bytes, size_t least) {
  range_.reserve(bytes, least);
  HostSpanBacking backing;
  backing.granule_bytes = range_.granule();
  backing.va_capacity_bytes = range_.va_bytes();
  backing.budget_bytes = range_.va_bytes();  // the driver and the system bound what is backed
  backing.map_chunk = [this](size_t offset, size_t) {
    const size_t g = offset / range_.granule();
    if (!range_.backed(g)) range_.back({g}, stats_, /*open=*/false);  // (backed: the driver refused its unmap)
    return true;
  };
  backing.unmap_chunk = [this](size_t offset, size_t bytes) {
    (void)range_.try_unback(granules_of(offset, bytes, range_.granule()), stats_);
  };
  pool_ = std::make_unique<HostSpanPool>(std::move(backing));
}

std::vector<HostSpan> HostArena::alloc(const std::vector<HostSpanRequest>& requests, VmmStats* stats,
                                       std::vector<GranuleRange>* unopened) {
  if (requests.empty()) return {};
  const Set<VmmStats*> counting(stats_, stats);
  const Set<bool> busy(busy_, true);
  const size_t mapped_before = pool_->mapped_bytes();
  HostSpanStatus status = HostSpanStatus::ok;
  std::vector<HostSpan> spans;
  try {
    spans = pool_->alloc_batch(requests, &status);
    if (status != HostSpanStatus::ok || spans.size() != requests.size()) {
      size_t bytes = 0;
      for (const HostSpanRequest& r : requests) bytes += r.bytes;
      throw std::out_of_range("paged HostArena: no room for spans of " + std::to_string(bytes) +
                              " B (status=" + std::to_string(int(status)) + ")");
    }
    back_spans(spans, stats);
    open_backed(stats, unopened);
  } catch (...) {
    for (auto it = spans.rbegin(); it != spans.rend(); ++it) (void)pool_->free(*it);
    try {
      (void)pool_->trim_to(mapped_before);
      (void)pool_->trim_to(range_.va_bytes());
    } catch (...) {
    }
    for (const GranuleRange& run : range_.take_unopened()) (void)range_.try_unback(run, stats);
    throw;
  }
  return spans;
}

// A span may lie on granules reclaim_between_spans took the memory of.
void HostArena::back_spans(const std::vector<HostSpan>& spans, VmmStats* stats) {
  std::vector<size_t> missing;
  for (const HostSpan& span : spans) range_.missing(granules_of(span.offset, span.bytes, range_.granule()), &missing);
  std::sort(missing.begin(), missing.end());
  missing.erase(std::unique(missing.begin(), missing.end()), missing.end());
  range_.back(missing, stats, /*open=*/false);
}

void HostArena::open_backed(VmmStats* stats, std::vector<GranuleRange>* unopened) {
  const std::vector<GranuleRange> runs = range_.take_unopened();
  if (unopened) {
    unopened->insert(unopened->end(), runs.begin(), runs.end());
    return;
  }
  for (size_t i = 0; i < runs.size(); ++i) {
    try {
      range_.open(runs[i], stats);
    } catch (...) {  // none stays backed that nobody may touch
      for (++i; i < runs.size(); ++i) (void)range_.try_unback(runs[i], stats);
      throw;
    }
  }
}

void HostArena::free(const HostSpan& span) noexcept {
  if (pool_ && span.valid()) (void)pool_->free(span);
}

void HostArena::free_transients() noexcept {
  if (pool_) (void)pool_->free_transients();
}

size_t HostArena::trim(size_t target, VmmStats* stats) noexcept {
  const size_t before = backed_bytes();
  if (!pool_ || before <= target) return 0;
  const Set<VmmStats*> counting(stats_, stats);
  if (!busy_) {
    const Set<bool> busy(busy_, true);
    try {
      const size_t mapped = pool_->mapped_bytes(), drop = before - target;
      (void)pool_->trim_to(mapped > drop ? mapped - drop : 0);
      (void)pool_->trim_to(range_.va_bytes());  // (the budget again)
    } catch (...) {
    }
  }
  if (backed_bytes() > target) (void)reclaim_between_spans(backed_bytes() - target, stats);
  return before - std::min(before, backed_bytes());
}

size_t HostArena::reclaim(size_t need, VmmStats* stats) noexcept {
  return need == 0 ? 0 : trim(backed_bytes() - std::min(backed_bytes(), need), stats);
}

// The highest free granules first.  Persistent spans take the lowest free span that fits, so what is taken back is what
// the allocator reaches for last, and the spans that follow land on granules still backed: an expert swap's evicted
// copies take the pinned memory the last trim kept, not the granules it unmapped and released.
size_t HostArena::reclaim_between_spans(size_t need, VmmStats* stats) noexcept {
  const size_t gran = range_.granule();
  size_t taken = 0;
  const auto& spans = pool_->free_spans();
  for (auto it = spans.rbegin(); it != spans.rend() && taken < need; ++it) {
    const size_t first = (it->first + gran - 1) / gran;
    for (size_t end = (it->first + it->second) / gran; end > first && taken < need;) {
      const size_t from = end - std::min(end - first, (need - taken + gran - 1) / gran);
      taken += range_.try_unback({from, end}, stats);
      end = from;
    }
  }
  return taken;
}

size_t HostArena::free_bytes() const noexcept {
  if (!pool_) return 0;
  const size_t gran = range_.granule();
  size_t bytes = 0;
  for (const auto& [offset, len] : pool_->free_spans()) {
    const GranuleRange over = granules_of(offset, len, gran);
    for (size_t g = over.first_g; g < over.end_g; ++g)
      if (range_.backed(g)) bytes += std::min(offset + len, (g + 1) * gran) - std::max(offset, g * gran);
  }
  return bytes;
}

size_t HostArena::idle_bytes() const noexcept {
  if (!pool_) return 0;
  const size_t gran = range_.granule();
  size_t bytes = 0;
  for (const auto& [offset, len] : pool_->free_spans())
    for (size_t g = (offset + gran - 1) / gran; g < (offset + len) / gran; ++g) bytes += range_.backed(g) ? gran : 0;
  return bytes;
}

}  // namespace flyx::cuda::paged
