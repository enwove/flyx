// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared temporary pinned allowance. Planned buffers have their own reservation.
// A zero allowance still permits direct pageable transfers.
//   - LeaseGate: exclusive use of the shared staging buffer. A thread that already holds it is refused at once (it
//     would wait for itself), another waits at most a bound, then copies unstaged: no copy waits forever for staging.
//   - StagingStats: why a copy went without staging, how many bytes, and how long callers waited.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <thread>

namespace flyx::cuda::paged {

// Why a host copy ran without its pinned staging (the bytes then go through the driver's own pageable path).
enum class StagingFallback : uint8_t {
  pin_limit = 0,     // the transient budget had no room
  pin_alloc_failed,  // the driver refused the pinned allocation
  lease_contended,   // another thread held the staging lease past the wait bound
  lease_reentrant,   // the calling thread already holds the staging lease
  kCount,
};

inline const char* staging_fallback_name(StagingFallback r) noexcept {
  switch (r) {
    case StagingFallback::pin_limit: return "pin_limit";
    case StagingFallback::pin_alloc_failed: return "pin_alloc_failed";
    case StagingFallback::lease_contended: return "lease_contended";
    case StagingFallback::lease_reentrant: return "lease_reentrant";
    default: return "?";
  }
}

struct StagingStats {
  static constexpr size_t kReasons = size_t(StagingFallback::kCount);
  std::array<uint64_t, kReasons> unstaged_bytes{};   // copied without staging, by reason
  std::array<uint64_t, kReasons> unstaged_copies{};
  uint64_t ring_redirect_bytes = 0;  // pageable H2D the ring could not take (busy or no slot), sent through the lease
  uint64_t ring_slot_waits = 0;      // ring slots whose previous DMA was still running when reused
  uint64_t lease_waits = 0;          // lease requests that found the lease held by another thread
  uint64_t lease_wait_ns = 0;
  uint64_t pin_alloc_failures = 0;
  uint64_t peak_transient_bytes = 0;

  uint64_t total_unstaged_bytes() const noexcept {
    uint64_t t = 0;
    for (const uint64_t b : unstaged_bytes) t += b;
    return t;
  }
  uint64_t unstaged(StagingFallback r) const noexcept { return unstaged_bytes[size_t(r)]; }
};

class StagingStatsCounter {
 public:
  void unstaged(StagingFallback r, size_t bytes) noexcept {
    if (r >= StagingFallback::kCount || bytes == 0) return;
    unstaged_bytes_[size_t(r)].fetch_add(bytes, std::memory_order_relaxed);
    unstaged_copies_[size_t(r)].fetch_add(1, std::memory_order_relaxed);
  }
  void ring_redirect(size_t bytes) noexcept { ring_redirect_bytes_.fetch_add(bytes, std::memory_order_relaxed); }
  void ring_slot_wait() noexcept { ring_slot_waits_.fetch_add(1, std::memory_order_relaxed); }
  void lease_wait(uint64_t ns) noexcept {
    lease_waits_.fetch_add(1, std::memory_order_relaxed);
    lease_wait_ns_.fetch_add(ns, std::memory_order_relaxed);
  }
  void pin_alloc_failure() noexcept { pin_alloc_failures_.fetch_add(1, std::memory_order_relaxed); }

  StagingStats snapshot(uint64_t peak_transient_bytes) const noexcept {
    StagingStats s;
    for (size_t i = 0; i < StagingStats::kReasons; ++i) {
      s.unstaged_bytes[i] = unstaged_bytes_[i].load(std::memory_order_relaxed);
      s.unstaged_copies[i] = unstaged_copies_[i].load(std::memory_order_relaxed);
    }
    s.ring_redirect_bytes = ring_redirect_bytes_.load(std::memory_order_relaxed);
    s.ring_slot_waits = ring_slot_waits_.load(std::memory_order_relaxed);
    s.lease_waits = lease_waits_.load(std::memory_order_relaxed);
    s.lease_wait_ns = lease_wait_ns_.load(std::memory_order_relaxed);
    s.pin_alloc_failures = pin_alloc_failures_.load(std::memory_order_relaxed);
    s.peak_transient_bytes = peak_transient_bytes;
    return s;
  }
  void reset() noexcept {
    for (auto& a : unstaged_bytes_) a.store(0, std::memory_order_relaxed);
    for (auto& a : unstaged_copies_) a.store(0, std::memory_order_relaxed);
    ring_redirect_bytes_.store(0, std::memory_order_relaxed);
    ring_slot_waits_.store(0, std::memory_order_relaxed);
    lease_waits_.store(0, std::memory_order_relaxed);
    lease_wait_ns_.store(0, std::memory_order_relaxed);
    pin_alloc_failures_.store(0, std::memory_order_relaxed);
  }

 private:
  std::array<std::atomic<uint64_t>, StagingStats::kReasons> unstaged_bytes_{};
  std::array<std::atomic<uint64_t>, StagingStats::kReasons> unstaged_copies_{};
  std::atomic<uint64_t> ring_redirect_bytes_{0};
  std::atomic<uint64_t> ring_slot_waits_{0};
  std::atomic<uint64_t> lease_waits_{0};
  std::atomic<uint64_t> lease_wait_ns_{0};
  std::atomic<uint64_t> pin_alloc_failures_{0};
};

class TransientPinBudget {
 public:
  static constexpr size_t kUnlimited = std::numeric_limits<size_t>::max();

  void set_limit(size_t bytes) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    limit_ = bytes;
  }
  size_t limit() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return limit_;
  }
  size_t used() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return used_;
  }
  size_t peak() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return peak_;
  }
  void reset_peak() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    peak_ = used_;
  }
  size_t headroom() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return used_ >= limit_ ? 0 : limit_ - used_;
  }
  bool try_reserve(size_t bytes) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (used_ > limit_ || bytes > limit_ - used_) return false;
    used_ += bytes;
    if (used_ > peak_) peak_ = used_;
    return true;
  }
  void release(size_t bytes) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    used_ = used_ >= bytes ? used_ - bytes : 0;
  }

 private:
  mutable std::mutex mu_;
  size_t limit_ = kUnlimited;
  size_t used_ = 0;
  size_t peak_ = 0;
};

// Exclusive use of one shared buffer with a bounded wait. acquire() reports `reentrant` without waiting when the
// calling thread already holds the gate, and `timed_out` when another thread held it for the whole bound.
class LeaseGate {
 public:
  enum class Result : uint8_t { acquired, reentrant, timed_out };
  static constexpr std::chrono::nanoseconds kForever = std::chrono::nanoseconds::max();

  Result acquire(std::chrono::nanoseconds bound, uint64_t* waited_ns = nullptr) {
    if (waited_ns) *waited_ns = 0;
    if (held_by_this_thread()) return Result::reentrant;
    if (!mu_.try_lock()) {
      const auto t0 = std::chrono::steady_clock::now();
      bool got = false;
      if (bound == kForever) {
        mu_.lock();
        got = true;
      } else {
        got = mu_.try_lock_for(bound);
      }
      if (waited_ns) {
        *waited_ns = uint64_t(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        if (*waited_ns == 0) *waited_ns = 1;  // a wait happened, however short
      }
      if (!got) return Result::timed_out;
    }
    owner_.store(std::this_thread::get_id(), std::memory_order_release);
    return Result::acquired;
  }
  void release() noexcept {
    owner_.store(std::thread::id(), std::memory_order_release);
    mu_.unlock();
  }
  bool held_by_this_thread() const noexcept {
    return owner_.load(std::memory_order_acquire) == std::this_thread::get_id();
  }

 private:
  std::timed_mutex mu_;
  std::atomic<std::thread::id> owner_{};
};

}  // namespace flyx::cuda::paged
