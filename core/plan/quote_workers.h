// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The planner's helpers for independent passes of a prompt.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace flyx::plan {

// One per planner. Helpers start on demand and sleep between quotes. The caller
// can finish a short batch without waiting for a sleeping helper to wake up.
class QuoteWorkers {
 public:
  ~QuoteWorkers();

 private:
  friend class QuoteTasks;
  using Task = std::function<void(size_t)>;
  void run(size_t n, size_t helpers, const Task& task);
  void drain(std::unique_lock<std::mutex>& lock);
  void worker();

  std::mutex mutex_;
  std::condition_variable ready_, done_;
  std::vector<std::thread> workers_;
  bool stopping_ = false;
  const Task* task_ = nullptr;  // borrowed until the caller and all active helpers have finished
  size_t next_ = 0, end_ = 0;
  size_t active_ = 0, limit_ = 0;
};

// A quote's thread budget includes its caller. The planner outlives all its quotes.
class QuoteTasks {
 public:
  QuoteTasks() = default;
  QuoteTasks(QuoteWorkers& workers, int threads) : workers_(&workers), threads_(std::max(1, threads)) {}
  int threads() const { return threads_; }

  // Each index runs once. Tasks must not throw. They record failures in their own slot for the caller
  // to read in pass order.
  template <class Task>
  void run(size_t n, const Task& task) const {
    const size_t count = std::min(n, size_t(threads_));
    if (count > 1) return workers_->run(n, count - 1, std::cref(task));
    for (size_t i = 0; i < n; ++i) task(i);
  }

 private:
  QuoteWorkers* workers_ = nullptr;
  int threads_ = 1;
};

}  // namespace flyx::plan
