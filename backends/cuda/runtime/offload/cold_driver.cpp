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

ColdDriver::ColdDriver(int device, const uint32_t* ticket, uint32_t* published, Run run)
    : ticket_(ticket), published_(published), run_(std::move(run)), thread_([this, device] { loop(device); }) {}

ColdDriver::~ColdDriver() {
  {
    std::unique_lock lock(mu_);
    idle_.wait(lock, [&] { return queue_.empty() && !busy_; });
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
  idle_.wait(lock, [&] { return queue_.empty() && !busy_; });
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

bool ColdDriver::wait_ticket(const Visit& v) {
  if (dead_) return false;
  const std::atomic_ref<uint32_t> word(*const_cast<uint32_t*>(ticket_));
  // As HostHandoff::wait: spin first (a layer's routes come within a few hundred microseconds of the last); past that,
  // give the core to others between looks, and watch the stream for a fault, after which no ticket comes.
  for (uint32_t spin = 0;; ++spin) {
    if (word.load(std::memory_order_acquire) == v.generation) return true;
    if (spin < 4096) {
#if defined(_M_X64) || defined(__x86_64__)
      _mm_pause();
#endif
      continue;
    }
    if (spin % 64 == 0) {
      const cudaError_t status = cudaStreamQuery(v.stream);  // also submits WDDM's buffered work
      if (status != cudaSuccess && status != cudaErrorNotReady) {
        dead_ = true;
        return false;
      }
    }
    std::this_thread::yield();
  }
}

void ColdDriver::loop(int device) {
  cudaSetDevice(device);
  std::unique_lock lock(mu_);
  for (;;) {
    work_.wait(lock, [&] { return stop_ || !queue_.empty(); });
    if (queue_.empty()) return;
    const Visit v = queue_.front();
    queue_.pop_front();
    busy_ = true;
    lock.unlock();
    const auto started = std::chrono::steady_clock::now();
    const bool arrived = wait_ticket(v);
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
    // Always: the sum queued on the GPU waits for exactly this word.
    std::atomic_ref<uint32_t>(*published_).store(v.generation, std::memory_order_release);
    lock.lock();
    busy_ = false;
    if (queue_.empty()) idle_.notify_all();
  }
}

}  // namespace flyx::cuda
