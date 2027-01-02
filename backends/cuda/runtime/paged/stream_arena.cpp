// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/stream_arena.h"

#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

StreamArena::StreamArena(PagePool& device_pool, bool audited)
    : pool_(device_pool), to_audit_(audited), range_(device_pool, "the streaming arena") {
  pool_.set_holder([this](size_t need_bytes, VmmStats* stats) { give_back_held(need_bytes, stats); });
}

StreamArena::~StreamArena() {
  audit::dynamic_drop(this);
  give_back_held(std::numeric_limits<size_t>::max(), nullptr);
  pool_.drop_holder();
  (void)range_.try_unback(range_.all(), nullptr);
  range_.free_addresses();
}

void StreamArena::reserve(size_t va_bytes) {
  if (va_bytes == 0) return;
  size_t free = 0, total = 0;
  if (cudaMemGetInfo(&free, &total) != cudaSuccess) {
    (void)cudaGetLastError();
    total = 0;
  }
  const size_t want = vmm::round_up(std::max({va_bytes, total, size_t(4) << 30}), pool_.granule());
  if (want <= range_.va_bytes()) return;
  if (mapped_bytes_ > 0) {
    throw std::out_of_range("paged StreamArena::reserve: the arena stays where it is mapped, with " +
                            std::to_string(range_.va_bytes()) + " B of addresses for " + std::to_string(want) + " B");
  }
  give_back_held(std::numeric_limits<size_t>::max(), nullptr);
  if (held_bytes() > 0) throw std::runtime_error("paged StreamArena::reserve: the held granules could not be unmapped");
  range_.free_addresses();
  range_.reserve(want, want);
}

void StreamArena::ensure(size_t bytes, VmmStats* stats) {
  const size_t gran = pool_.granule(), target = vmm::round_up(bytes, gran);
  if (target == 0) return;
  if (to_audit_ && audit::on()) {
    const audit::Scope scope("stream_arena", "streaming arena");
    audit::dynamic(this, "paged_stream_arena", [this] { return mapped_bytes_; });
    to_audit_ = false;
  }
  if (target <= mapped_bytes_) return;
  {
    std::lock_guard<std::mutex> lock(held_mu_);
    const size_t take = std::min(target - mapped_bytes_, held_bytes_);
    if (take > 0) pool_.take_held(take);
    held_bytes_ -= take;
    mapped_bytes_ += take;
  }
  if (target <= mapped_bytes_) return;
  if (!range_.va()) reserve(target);
  if (target > range_.va_bytes()) {
    throw std::out_of_range("paged StreamArena::ensure: " + std::to_string(target) + " B are more than the arena's " +
                            std::to_string(range_.va_bytes()) + " B of addresses");
  }
  std::vector<size_t> slots;
  range_.missing({mapped_bytes_ / gran, target / gran}, &slots);
  range_.back(slots, stats);
  mapped_bytes_ = target;
}

void StreamArena::shrink(size_t bytes) noexcept {
  const size_t keep = vmm::round_up(bytes, pool_.granule());
  if (keep >= mapped_bytes_) return;
  std::lock_guard<std::mutex> lock(held_mu_);
  pool_.hold(mapped_bytes_ - keep);
  held_bytes_ += mapped_bytes_ - keep;
  mapped_bytes_ = keep;
}

size_t StreamArena::held_bytes() const {
  std::lock_guard<std::mutex> lock(held_mu_);
  return held_bytes_;
}

// The last held granules, at least `need_bytes` of them (all there are, if fewer): the others stay one run after the
// mapped bytes.
void StreamArena::give_back_held(size_t need_bytes, VmmStats* stats) noexcept {
  std::lock_guard<std::mutex> lock(held_mu_);
  if (held_bytes_ == 0 || need_bytes == 0) return;
  const size_t gran = pool_.granule();
  const size_t give = std::min(held_bytes_ / gran, need_bytes / gran + (need_bytes % gran != 0)) * gran;
  const size_t end = mapped_bytes_ + held_bytes_;
  pool_.unhold(give);
  const size_t given = range_.try_unback({(end - give) / gran, end / gran}, stats);
  if (given < give) pool_.hold(give - given);  // still mapped, still held
  held_bytes_ -= given;
}

void StreamArena::release(VmmStats* stats) {
  give_back_held(std::numeric_limits<size_t>::max(), stats);
  (void)range_.unback({0, mapped_bytes_ / pool_.granule()}, stats);
  mapped_bytes_ = 0;
}

StreamArena::Spans::const_iterator StreamArena::overlap(size_t begin, size_t end, int own) const {
  auto it = spans_.lower_bound(begin);
  if (it != spans_.begin() && std::prev(it)->second.end > begin) --it;
  while (it != spans_.end() && it->first < end && it->second.id == own) ++it;
  return it != spans_.end() && it->first < end ? it : spans_.end();
}

void StreamArena::add(size_t begin, const Span& span) {
  if (!spans_.emplace(begin, span).second) return;
  ++count_[span.resident];
  if (!span.resident) live_bytes_ += span.end - begin;
}

void StreamArena::remove(size_t begin) noexcept {
  const auto it = spans_.find(begin);
  if (it == spans_.end()) return;
  --count_[it->second.resident];
  if (!it->second.resident) live_bytes_ -= it->second.end - begin;
  spans_.erase(it);
}

void StreamArena::remove_all(bool resident) noexcept {
  if (count_[resident] == 0) return;
  if (count_[!resident] == 0) spans_.clear();
  else std::erase_if(spans_, [&](const auto& at) { return at.second.resident == resident; });
  count_[resident] = 0;
  if (!resident) live_bytes_ = 0;
}

}  // namespace flyx::cuda::paged
