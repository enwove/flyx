// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/backed_range.h"

#include "backends/cuda/runtime/paged/vmm.h"
#include "backends/cuda/runtime/working_set.h"

#include <algorithm>
#include <string>
#include <utility>

namespace flyx::cuda::paged {

namespace {

void check(CUresult rc, const char* doing, const char* name) {
  if (rc != CUDA_SUCCESS) vmm::check(rc, (std::string(doing) + " " + name).c_str());
}

}  // namespace

void BackedRange::place(uintptr_t va, size_t bytes) {
  slots_.assign(bytes > 0 ? bytes / granule() : 0, 0);
  rest_.clear();
  locked_.clear();
  va_ = va;
}

void BackedRange::reserve(size_t bytes, size_t least) {
  const uintptr_t va = vmm::reserve_most(&bytes, least, granule(), [&](size_t n) {
    return pageable_ ? reinterpret_cast<uintptr_t>(PageablePool::reserve_va(n)) : vmm::reserve(n);
  });
  place(va, bytes);
}

void BackedRange::free_addresses() noexcept {
  if (va_ && pageable_) PageablePool::free_va(ptr(), va_bytes());
  if (va_ && pool_) (void)vmm::driver().free_va(va_, va_bytes());
  place(0, 0);
}

bool BackedRange::backed(const GranuleRange& range) const noexcept {
  for (size_t g = range.first_g; g < range.end_g; ++g)
    if (!backed(g)) return false;
  return true;
}

void BackedRange::missing(const GranuleRange& range, std::vector<size_t>* out) const {
  for (size_t g = range.first_g; g < range.end_g; ++g)
    if (!backed(g)) out->push_back(g);
}

void BackedRange::back(const std::vector<size_t>& slots, VmmStats* stats, bool open) {
  if (slots.empty()) return;
  if (pageable_) return commit(slots);
  if (rest_.empty()) return map(slots, stats, open);
  std::vector<size_t> rested, unmapped;
  for (size_t g : slots) {
    const uint64_t handle = std::exchange(rest_[g], 0);
    if (handle && pool_->take_at_rest(handle, at(g))) {
      slots_[g] = handle;
      backed_bytes_ += granule();
      rested.push_back(g);
    } else {
      unmapped.push_back(g);
    }
  }
  if (unmapped.empty()) return;
  try {
    map(unmapped, stats, open);
  } catch (...) {
    rest(rested);
    throw;
  }
}

void BackedRange::map(const std::vector<size_t>& slots, VmmStats* stats, bool open) {
  const size_t gran = granule();
  std::vector<uint64_t> handles;
  pool_->acquire_granules(slots.size(), &handles, stats);
  const size_t unopened_before = unopened_.size();
  size_t n = 0;  // of `slots`, those mapped
  try {
    if (!open) unopened_.reserve(unopened_before + slots.size());
    while (n < slots.size()) {
      const GranuleRange from{slots[n], 0};
      do {
        const auto t0 = vmm::Clock::now();
        const auto rc = vmm::driver().map(at(slots[n]), gran, 0, handles[n], 0);
        if (rc == CUDA_ERROR_OUT_OF_MEMORY) {
          const auto detail = std::string("paged VMM: mapping ") + name_;
          if (pool_->is_host()) throw OutOfHostMemory(detail);
          throw OutOfDeviceMemory(detail);
        }
        check(rc, "mapping", name_);
        if (stats) {
          stats->map_calls += 1;
          stats->map_granules += 1;
          stats->map_ms += vmm::elapsed_ms(t0);
        }
        slots_[slots[n]] = handles[n];
        backed_bytes_ += gran;
        if (!open) unopened_.push_back(slots[n]);
        ++n;
      } while (n < slots.size() && slots[n] == slots[n - 1] + 1);
      if (open) grant({from.first_g, slots[n - 1] + 1}, stats);
    }
  } catch (...) {
    for (size_t i = 0; i < n; ++i) {
      (void)vmm::driver().unmap(at(slots[i]), gran);
      slots_[slots[i]] = 0;
      backed_bytes_ -= gran;
    }
    unopened_.resize(std::min(unopened_.size(), unopened_before));
    pool_->give_back(handles);
    throw;
  }
}

void BackedRange::grant(const GranuleRange& run, VmmStats* stats) {
  const auto t0 = vmm::Clock::now();
  vmm::access(at(run.first_g), (run.end_g - run.first_g) * granule(), pool_->device(), pool_->is_host());
  if (!stats) return;
  stats->access_calls += 1;
  stats->access_granules += run.end_g - run.first_g;
  stats->access_ms += vmm::elapsed_ms(t0);
}

std::vector<GranuleRange> BackedRange::take_unopened() {
  std::sort(unopened_.begin(), unopened_.end());
  std::vector<GranuleRange> runs;
  for (size_t g : unopened_) {
    if (!runs.empty() && runs.back().end_g == g) ++runs.back().end_g;
    else runs.push_back({g, g + 1});
  }
  unopened_.clear();
  return runs;
}

void BackedRange::open(const GranuleRange& run, VmmStats* stats) {
  try {
    grant(run, stats);
  } catch (...) {
    (void)try_unback(run, nullptr);
    throw;
  }
}

size_t BackedRange::take_back(const GranuleRange& range, VmmStats* stats, bool must) {
  const size_t end = std::min(range.end_g, slots_.size());
  size_t taken = 0;
  for (size_t g = range.first_g; g < end;) {
    GranuleRange run{g, g};
    while (run.end_g < end && slots_[run.end_g]) ++run.end_g;
    g = run.end_g + 1;
    if (run.end_g == run.first_g) continue;
    if (pageable_) decommit(run);
    else if (!unmap(run, stats, must)) continue;
    taken += (run.end_g - run.first_g) * granule();
  }
  return taken;
}

bool BackedRange::unmap(const GranuleRange& run, VmmStats* stats, bool must) {
  const auto first = slots_.begin() + ptrdiff_t(run.first_g), end = slots_.begin() + ptrdiff_t(run.end_g);
  std::vector<uint64_t> handles(first, end);
  const size_t bytes = handles.size() * granule();
  const auto t0 = vmm::Clock::now();
  const CUresult rc = vmm::driver().unmap(at(run.first_g), bytes);
  if (rc != CUDA_SUCCESS) {  // still mapped: the handles stay lent
    if (must) check(rc, "unmapping", name_);
    return false;
  }
  if (stats) {
    stats->unmap_calls += 1;
    stats->unmap_granules += handles.size();
    stats->unmap_ms += vmm::elapsed_ms(t0);
  }
  std::fill(first, end, 0);
  std::erase_if(unopened_, [&](size_t g) { return g >= run.first_g && g < run.end_g; });
  backed_bytes_ -= bytes;
  try {
    pool_->give_back(handles);
  } catch (...) {
    if (must) throw;
  }
  return true;
}

void BackedRange::commit(const std::vector<size_t>& slots) {
  size_t n = 0;  // of `slots`, those committed
  try {
    while (n < slots.size()) {
      size_t end = n + 1;
      while (end < slots.size() && slots[end] == slots[end - 1] + 1) ++end;
      pageable_->commit_range(ptr(), slots[n] * granule(), (end - n) * granule());
      backed_bytes_ += (end - n) * granule();
      for (; n < end; ++n) slots_[slots[n]] = 1;
    }
  } catch (...) {
    if (n > 0) (void)try_unback({slots[0], slots[n - 1] + 1}, nullptr);
    throw;
  }
}

void BackedRange::decommit(const GranuleRange& run) noexcept {
  const size_t gran = granule();
  for (size_t g = run.first_g; g < std::min(run.end_g, locked_.size());) {
    const size_t first = g;
    while (g < run.end_g && locked_[g]) locked_[g++] = 0;
    if (g > first) unlock_working_set_range(ptr() + first * gran, (g - first) * gran);
    else ++g;
  }
  const size_t bytes = (run.end_g - run.first_g) * gran;
  std::fill(slots_.begin() + ptrdiff_t(run.first_g), slots_.begin() + ptrdiff_t(run.end_g), 0);
  pageable_->decommit_range(ptr(), run.first_g * gran, bytes);
  backed_bytes_ -= bytes;
}

void BackedRange::rest() {
  std::vector<size_t> slots;
  for (size_t g = 0; g < slots_.size(); ++g)
    if (slots_[g]) slots.push_back(g);
  rest(slots);
}

void BackedRange::rest(const std::vector<size_t>& slots) {
  if (slots.empty()) return;
  std::vector<PagePool::Mapped> mapped;
  for (size_t g : slots) mapped.push_back({slots_[g], at(g)});
  rest_.resize(slots_.size(), 0);
  pool_->give_back_at_rest(mapped);
  for (size_t g : slots) rest_[g] = std::exchange(slots_[g], 0);
  backed_bytes_ -= slots.size() * granule();
}

void BackedRange::lock(size_t budget, size_t* locked) {
  if (backed_bytes_ == 0) return;
  const size_t gran = granule();
  locked_.resize(slots_.size(), 0);
  for (size_t g = 0; g < slots_.size() && *locked + gran <= budget;) {
    const size_t first = g;
    while (g < slots_.size() && slots_[g] && !locked_[g] && *locked + (g - first + 1) * gran <= budget) ++g;
    if (g == first) {
      ++g;
      continue;
    }
    if (!lock_working_set_range(ptr() + first * gran, (g - first) * gran)) return;
    std::fill(locked_.begin() + ptrdiff_t(first), locked_.begin() + ptrdiff_t(g), uint8_t(1));
    *locked += (g - first) * gran;
  }
}

size_t BackedRange::locked_bytes() const noexcept {
  return size_t(std::count(locked_.begin(), locked_.end(), uint8_t(1))) * granule();
}

void BackedRange::for_each_run(const std::function<void(const uint8_t* base, size_t bytes)>& fn) const {
  for_each_granule_run(0, slots_.size(), granule(), va_bytes(), [&](size_t g) { return slots_[g] != 0; },
                       [&](size_t lo, size_t bytes) { fn(ptr() + lo, bytes); });
}

}  // namespace flyx::cuda::paged
