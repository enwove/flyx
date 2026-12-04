// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/cold_driver.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <utility>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace flyx::cuda {

ColdDriver::ColdDriver(const uint32_t* ticket, uint32_t* published, int spin_us, Run run)
    : ticket_(ticket), published_(published), spin_us_(std::max(0, spin_us)), run_(std::move(run)),
      thread_([this] { loop(); }) {}

ColdDriver::~ColdDriver() {
  drain();
  {
    std::lock_guard lock(mu_);
    stop_ = true;
  }
  work_.notify_all();
  thread_.join();
}

void ColdDriver::post(const Visit& v) {
  {
    std::lock_guard lock(mu_);
    queue_.push_back(v);
  }
  work_.notify_one();
}

void ColdDriver::drain() {
  std::unique_lock lock(mu_);
  while (!idle_.wait_for(lock, std::chrono::milliseconds(50), [&] { return queue_.empty() && !busy_; })) {
    // A fault ends the GPU's work, and no ticket comes for the visit the driver waits on: the draining thread looks,
    // never the driver itself.  A CUDA call there could wait behind the engine's own (a pageable copy, eager rounds of
    // a session whose K/V is in host memory, may wait for the stream; the stream waits for the driver's words).
    const bool waiting_now = waiting_ticket_.load(std::memory_order_acquire);
    const cudaStream_t stream = waiting_now ? waiting_ : nullptr;
    const uint32_t gen = waiting_gen_;
    lock.unlock();
    const cudaError_t status = stream ? cudaStreamQuery(stream) : cudaSuccess;
    lock.lock();
    if (status != cudaSuccess && status != cudaErrorNotReady) {
      dead_.store(true, std::memory_order_release);
    } else if (status == cudaSuccess && stream && waiting_ticket_.load(std::memory_order_acquire) &&
               waiting_ == stream && waiting_gen_ == gen) {
      const uint32_t seen =
          std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(ticket_)).load(std::memory_order_acquire);
      if (int32_t(seen - gen) < 0) dead_.store(true, std::memory_order_release);
    }
  }
}

void ColdDriver::forget(const flyx_seq* seq) {
  if (!seq) return;
  std::lock_guard lock(error_mu_);
  failures_.erase(
      std::remove_if(failures_.begin(), failures_.end(), [&](const auto& f) { return f.first == seq; }),
      failures_.end());
}

void ColdDriver::reset(const flyx_seq* seq) {
  drain();
  {
    std::lock_guard lock(error_mu_);
    if (seq) {
      failures_.erase(
          std::remove_if(failures_.begin(), failures_.end(), [&](const auto& f) { return f.first == seq; }),
          failures_.end());
    } else {
      failures_.clear();
    }
  }
  std::lock_guard lock(mu_);
  if (queue_.empty() && !busy_) dead_.store(false, std::memory_order_release);
}

bool ColdDriver::idle() {
  std::lock_guard lock(mu_);
  return queue_.empty() && !busy_;
}

void ColdDriver::take_error(const flyx_seq* seq) {
  auto find = [&] {
    return std::find_if(failures_.begin(), failures_.end(), [&](const auto& f) { return f.first == seq; });
  };
  {
    std::lock_guard lock(error_mu_);
    if (find() == failures_.end()) return;
  }
  // The visits of seq's rounds already queued are released uncomputed before the failure is handed over.
  drain();
  std::string message;
  {
    std::lock_guard lock(error_mu_);
    const auto it = find();
    message = std::move(it->second);
    failures_.erase(it);
  }
  throw std::runtime_error(message);
}

bool ColdDriver::has_error(const flyx_seq* seq) {
  std::lock_guard lock(error_mu_);
  return std::any_of(failures_.begin(), failures_.end(), [&](const auto& f) { return f.first == seq; });
}

bool ColdDriver::wait_ticket(const Visit& v) {
  const std::atomic_ref<uint32_t> word(*const_cast<uint32_t*>(ticket_));
  // A layer's routes come within a few hundred microseconds of the last: spin as the pool's workers do between visits
  // (spin_us), then give the core to others between looks.  A yield is a system call a look: spinning past 4,096
  // pauses through yields, the visit that followed ran its CPU work 1.5-2.7% slower (plain decode -0.8% on a Ryzen 9
  // 7950X; the engine's own wait, which it replaced, spun in the CUDA driver).  No CUDA call here (drain() watches for
  // a fault).
  const auto started = std::chrono::steady_clock::now();
  bool spinning = true;
  for (uint32_t spin = 0;; ++spin) {
    if (int32_t(word.load(std::memory_order_acquire) - v.generation) >= 0) return true;
    if (dead_.load(std::memory_order_acquire)) return false;
    if (spinning) {
      if (!(spin & 63u) && std::chrono::steady_clock::now() - started > std::chrono::microseconds(spin_us_))
        spinning = false;
#if defined(_M_X64) || defined(__x86_64__)
      _mm_pause();
#endif
      continue;
    }
    std::this_thread::yield();
  }
}

void ColdDriver::loop() {
  std::unique_lock lock(mu_);
  for (;;) {
    work_.wait(lock, [&] { return stop_ || !queue_.empty(); });
    if (queue_.empty()) return;
    const Visit v = queue_.front();
    queue_.pop_front();
    busy_ = true;
    waiting_ = v.stream;
    waiting_gen_ = v.generation;
    waiting_ticket_.store(true, std::memory_order_release);
    lock.unlock();
    const auto started = std::chrono::steady_clock::now();
    const bool arrived = wait_ticket(v);
    {
      std::lock_guard done_wait(mu_);
      waiting_ticket_.store(false, std::memory_order_release);
      waiting_ = nullptr;
    }
    const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    bool skip;
    {
      std::lock_guard failure(error_mu_);
      skip = std::any_of(failures_.begin(), failures_.end(), [&](const auto& f) { return f.first == v.seq; });
    }
    auto fail = [&](std::string what) {
      std::lock_guard failure(error_mu_);
      if (!skip) failures_.emplace_back(v.seq, std::move(what));  // the first failure stands until it is taken
    };
    if (!arrived) {
      fail("the device failed while a round's cold experts waited for its routes");
    } else if (!skip) {
      try {
        run_(v, waited);
      } catch (const std::exception& e) {
        fail(e.what());
      } catch (...) {
        fail("the CPU's cold experts failed");
      }
    }
    // Always: the sum queued on the GPU waits for at least this word.
    std::atomic_ref<uint32_t>(*published_).store(v.generation, std::memory_order_release);
    lock.lock();
    busy_ = false;
    waiting_ = nullptr;
    if (queue_.empty()) idle_.notify_all();
  }
}

}  // namespace flyx::cuda
