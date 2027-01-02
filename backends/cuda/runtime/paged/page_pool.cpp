// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/page_pool.h"

#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {
namespace {
std::atomic<size_t> g_host_created_bytes{0};  // every host pool's created_bytes_, summed
}  // namespace

size_t PagePool::process_host_created_bytes() { return g_host_created_bytes.load(std::memory_order_relaxed); }

PagePool::PagePool(bool host, int device, BytesCallback on_bytes_changed)
    : host_(host), on_bytes_changed_(std::move(on_bytes_changed)) {
  if (device < 0) {
    CK(cudaGetDevice(&device_));
  } else {
    device_ = device;
  }
  granule_ = vmm::granularity(host_, device_);
}

PagePool::~PagePool() {
  std::lock_guard<std::mutex> lock(mu_);
  const auto& api = vmm::driver();
  size_t released = 0;
  for (uint64_t h : free_) {
    if (h) api.release(h);
    released += granule_;
  }
  free_.clear();
  for (const auto& [h, va] : rest_) {
    (void)api.unmap(va, granule_);
    api.release(h);
    released += granule_;
  }
  rest_.clear();
  if (!lent_handles_.empty()) {
    std::fprintf(stderr,
                 "flyx-cuda: paged PagePool (%s) destroyed with %zu handles still lent (%zu B) -- "
                 "PagePool must outlive ObjectTable\n",
                 host_ ? "host" : "device", lent_handles_.size(), lent_handles_.size() * granule_);
    for (uint64_t h : lent_handles_) {
      if (h) api.release(h);
      released += granule_;
    }
    lent_handles_.clear();
  }
  if (released > 0) {
    created_bytes_ -= std::min(created_bytes_, released);
    notify_delta_locked(-int64_t(released));
  }
  free_bytes_ = 0;
  lent_bytes_ = 0;
}

void PagePool::note_peak_lent_locked() {
  peak_lent_bytes_ = std::max(peak_lent_bytes_, lent_bytes_ - held_bytes_);  // (held bytes are idle)
}

void PagePool::notify_delta_locked(int64_t delta) {
  if (host_ && delta > 0) g_host_created_bytes.fetch_add(size_t(delta), std::memory_order_relaxed);
  if (host_ && delta < 0) g_host_created_bytes.fetch_sub(size_t(-delta), std::memory_order_relaxed);
  if (on_bytes_changed_ && delta != 0) on_bytes_changed_(delta);
}

size_t PagePool::release_idle_locked(size_t needed_bytes, VmmStats* stats) {
  const auto& api = vmm::driver();
  size_t freed = 0;
  while (!free_.empty() && freed < needed_bytes) {
    const uint64_t h = free_.back();
    free_.pop_back();
    const auto t0 = vmm::Clock::now();
    api.release(h);
    if (stats) {
      stats->release_calls += 1;
      stats->release_ms += vmm::elapsed_ms(t0);
    }
    free_bytes_ -= granule_;
    created_bytes_ -= granule_;
    freed += granule_;
  }
  while (freed < needed_bytes) {
    const uint64_t h = unmap_one_at_rest_locked(stats);
    if (!h) break;
    const auto t0 = vmm::Clock::now();
    api.release(h);
    if (stats) {
      stats->release_calls += 1;
      stats->release_ms += vmm::elapsed_ms(t0);
    }
    free_bytes_ -= granule_;
    created_bytes_ -= granule_;
    freed += granule_;
  }
  if (freed > 0) notify_delta_locked(-int64_t(freed));
  return freed;
}

uint64_t PagePool::unmap_one_at_rest_locked(VmmStats* stats) noexcept {
  for (auto it = rest_.begin(); it != rest_.end(); ++it) {
    const auto t0 = vmm::Clock::now();
    if (vmm::driver().unmap(it->second, granule_) != CUDA_SUCCESS) continue;
    if (stats) {
      stats->unmap_calls += 1;
      stats->unmap_granules += 1;
      stats->unmap_ms += vmm::elapsed_ms(t0);
    }
    const uint64_t h = it->first;
    rest_.erase(it);
    return h;
  }
  return 0;
}

void PagePool::ask_holder(size_t need_bytes, VmmStats* stats) {
  GiveBackHeld give;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (held_bytes_ == 0 || need_bytes <= free_bytes_) return;
    give = give_back_held_;
    need_bytes -= free_bytes_;
  }
  // Unlocked: the holder unmaps, then gives the handles back.
  if (give) give(need_bytes, stats);
}

uint64_t PagePool::create_one_locked(VmmStats* stats) {
  if (cap_bytes_ < std::numeric_limits<size_t>::max() && created_bytes_ + granule_ > cap_bytes_) {
    const std::string detail = "paged pool cap reached (" + std::to_string(cap_bytes_) + " B, need +" +
                               std::to_string(granule_) + " B)";
    if (host_) throw OutOfHostMemory(detail);
    throw OutOfDeviceMemory(detail);
  }
  const auto t0 = vmm::Clock::now();
  const uint64_t h = vmm::create(granule_, host_, device_);
  if (stats) {
    stats->create_calls += 1;
    stats->create_ms += vmm::elapsed_ms(t0);
  }
  created_bytes_ += granule_;
  return h;
}

void PagePool::acquire_granules(size_t count, std::vector<uint64_t>* out, VmmStats* stats) {
  if (!out) throw std::invalid_argument("paged PagePool::acquire_granules: null output");
  if (count == 0) return;

  // The holder gives back what the idle handles (free or at rest) lack, checked and taken under one lock: another
  // acquire may take the handles it gave back first, and asking again then beats creating new ones while held
  // granules stay mapped.
  std::unique_lock<std::mutex> lock(mu_);
  while (held_bytes_ > 0 && free_bytes_ < count * granule_ && give_back_held_) {
    const GiveBackHeld give = give_back_held_;
    const size_t need = count * granule_ - free_bytes_, held = held_bytes_;
    lock.unlock();
    give(need, stats);  // unlocked: the holder unmaps, then gives the handles back
    lock.lock();
    if (held_bytes_ >= held) break;  // it gave none back (an unmap failed)
  }
  std::vector<uint64_t> taken;
  taken.reserve(count);
  size_t newly_created = 0;
  try {
    // 1. Reuse already-pooled 1-granule handles.
    while (taken.size() < count && !free_.empty()) {
      const uint64_t h = free_.back();
      free_.pop_back();
      free_bytes_ -= granule_;
      taken.push_back(h);
    }

    // 2. Then granules at rest, out of the mappings they were left in.
    while (taken.size() < count) {
      const uint64_t h = unmap_one_at_rest_locked(stats);
      if (!h) break;
      free_bytes_ -= granule_;
      taken.push_back(h);
    }

    // 3. Create physical handles for any remaining granules.
    while (taken.size() < count) {
      taken.push_back(create_one_locked(stats));
      newly_created += granule_;
    }
  } catch (...) {
    for (uint64_t h : taken) {
      free_.push_back(h);
      free_bytes_ += granule_;
    }
    if (newly_created > 0) notify_delta_locked(int64_t(newly_created));
    throw;
  }

  if (newly_created > 0) notify_delta_locked(int64_t(newly_created));
  for (uint64_t h : taken) lent_handles_.insert(h);
  lent_bytes_ += count * granule_;
  note_peak_lent_locked();
  out->insert(out->end(), taken.begin(), taken.end());
}

void PagePool::give_back(uint64_t handle) {
  if (!handle) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (lent_handles_.erase(handle) == 0) {
    throw std::logic_error("paged PagePool::give_back: double or unknown handle return");
  }
  free_.push_back(handle);
  free_bytes_ += granule_;
  lent_bytes_ -= granule_;
}

void PagePool::give_back(std::vector<uint64_t>& handles) {
  if (handles.empty()) return;
  std::lock_guard<std::mutex> lock(mu_);
  // Two-phase: validate every handle before mutating free_ so a bad return leaves pool consistent.
  std::unordered_set<uint64_t> seen;
  seen.reserve(handles.size());
  for (uint64_t h : handles) {
    if (!h) continue;
    if (!seen.insert(h).second || lent_handles_.find(h) == lent_handles_.end()) {
      throw std::logic_error("paged PagePool::give_back: double or unknown handle return");
    }
  }
  for (uint64_t h : handles) {
    if (!h) continue;
    lent_handles_.erase(h);
    free_.push_back(h);
    free_bytes_ += granule_;
    lent_bytes_ -= granule_;
  }
  handles.clear();
}

void PagePool::give_back_at_rest(const std::vector<Mapped>& granules) {
  if (granules.empty()) return;
  std::lock_guard<std::mutex> lock(mu_);
  std::unordered_set<uint64_t> seen;
  seen.reserve(granules.size());
  for (const Mapped& m : granules) {
    if (!m.handle || !m.va || !seen.insert(m.handle).second || lent_handles_.find(m.handle) == lent_handles_.end()) {
      throw std::logic_error("paged PagePool::give_back_at_rest: double or unknown handle return");
    }
  }
  rest_.reserve(rest_.size() + granules.size());
  for (const Mapped& m : granules) {
    lent_handles_.erase(m.handle);
    rest_.emplace(m.handle, m.va);
    free_bytes_ += granule_;
    lent_bytes_ -= granule_;
  }
}

bool PagePool::take_at_rest(uint64_t handle, uintptr_t va) {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = rest_.find(handle);
  if (it == rest_.end() || it->second != va) return false;
  rest_.erase(it);
  lent_handles_.insert(handle);
  free_bytes_ -= granule_;
  lent_bytes_ += granule_;
  note_peak_lent_locked();
  return true;
}

void PagePool::unmap_at_rest(VmmStats* stats) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  while (const uint64_t h = unmap_one_at_rest_locked(stats)) free_.push_back(h);
}

void PagePool::prewarm(size_t bytes, VmmStats* stats) {
  const size_t want = vmm::round_up(bytes, granule_);
  if (want == 0) return;
  std::lock_guard<std::mutex> lock(mu_);
  size_t newly_created = 0;
  try {
    while (created_bytes_ < want) {
      const auto t0 = vmm::Clock::now();
      const uint64_t h = vmm::create(granule_, host_, device_);
      if (stats) {
        stats->create_calls += 1;
        stats->create_ms += vmm::elapsed_ms(t0);
      }
      free_.push_back(h);
      free_bytes_ += granule_;
      created_bytes_ += granule_;
      newly_created += granule_;
    }
  } catch (...) {
    if (newly_created > 0) notify_delta_locked(int64_t(newly_created));
    throw;
  }
  if (newly_created > 0) notify_delta_locked(int64_t(newly_created));
}

void PagePool::reserve_idle(size_t bytes, VmmStats* stats) {
  const size_t want = vmm::round_up(bytes, granule_);
  ask_holder(want, stats);  // held granules before new ones, as acquire_granules takes them
  std::lock_guard<std::mutex> lock(mu_);
  size_t newly_created = 0;
  try {
    while (free_bytes_ < want) {
      free_.push_back(create_one_locked(stats));
      free_bytes_ += granule_;
      newly_created += granule_;
    }
  } catch (...) {
    if (newly_created > 0) notify_delta_locked(int64_t(newly_created));
    throw;
  }
  if (newly_created > 0) notify_delta_locked(int64_t(newly_created));
}

void PagePool::trim(size_t target_free_bytes, VmmStats* stats, size_t max_bytes) {
  max_bytes -= max_bytes % granule_;
  if (!max_bytes) return;
  if (target_free_bytes == 0) {
    ReclaimCallback cb;
    {
      std::lock_guard<std::mutex> lock(mu_);
      cb = on_reclaim_;
    }
    if (cb) cb(max_bytes, stats);
  }
  // Check the same bound under the lock both times. Other borrowers may return
  // their pages while the holder unmaps its tail with the pool unlocked.
  const auto excess = [&] {
    const size_t idle = free_bytes_ + held_bytes_;
    return idle > target_free_bytes ? std::min(idle - target_free_bytes, max_bytes) : 0;
  };
  std::unique_lock lock(mu_);
  const size_t need = excess();
  lock.unlock();
  ask_holder(need, stats);
  lock.lock();
  if (const size_t bytes = excess()) release_idle_locked(bytes, stats);
}

void PagePool::set_cap_bytes(size_t cap_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  cap_bytes_ = cap_bytes;
}

void PagePool::set_reclaim_callback(ReclaimCallback cb) {
  std::lock_guard<std::mutex> lock(mu_);
  on_reclaim_ = std::move(cb);
}

size_t PagePool::created_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return created_bytes_;
}

size_t PagePool::lent_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return lent_bytes_ - held_bytes_;
}

size_t PagePool::free_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return free_bytes_ + held_bytes_;
}

void PagePool::set_holder(GiveBackHeld give_back) {
  std::lock_guard<std::mutex> lock(mu_);
  give_back_held_ = std::move(give_back);
}

void PagePool::drop_holder() {
  std::lock_guard<std::mutex> lock(mu_);
  if (held_bytes_ != 0) {
    std::fprintf(stderr, "flyx-cuda: paged PagePool: a holder left with %zu B held\n", held_bytes_);
    held_bytes_ = 0;
  }
  give_back_held_ = {};
}

void PagePool::hold(size_t bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  if (held_bytes_ + bytes > lent_bytes_) {
    throw std::logic_error("paged PagePool::hold: holds more than is lent (" + std::to_string(held_bytes_ + bytes) +
                           " B > " + std::to_string(lent_bytes_) + " B)");
  }
  held_bytes_ += bytes;
}

void PagePool::take_held(size_t bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  held_bytes_ -= std::min(held_bytes_, bytes);
  note_peak_lent_locked();
}

void PagePool::unhold(size_t bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  held_bytes_ -= std::min(held_bytes_, bytes);
}

size_t PagePool::peak_lent_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return peak_lent_bytes_;
}

}  // namespace flyx::cuda::paged
