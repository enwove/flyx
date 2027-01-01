// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/quote_workers.h"

namespace flyx::plan {

QuoteWorkers::~QuoteWorkers() {
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  ready_.notify_all();
  for (auto& worker : workers_) worker.join();
}

void QuoteWorkers::run(size_t n, size_t helpers, const Task& task) {
  std::unique_lock lock(mutex_);
  if (task_) {
    // Concurrent or nested quotes must not wait for a callback that may depend on them.
    lock.unlock();
    for (size_t i = 0; i < n; ++i) task(i);
    return;
  }
  while (workers_.size() < helpers) {
    try {
      workers_.emplace_back(&QuoteWorkers::worker, this);
    } catch (...) {
      break;  // the caller and any helpers already available can do the whole batch
    }
  }
  next_ = 0;
  end_ = n;
  limit_ = helpers;
  task_ = &task;
  for (size_t i = 0; i < workers_.size() && i < helpers; ++i) ready_.notify_one();
  drain(lock);
  done_.wait(lock, [this] { return active_ == 0; });
  task_ = nullptr;
}

void QuoteWorkers::drain(std::unique_lock<std::mutex>& lock) {
  while (next_ != end_) {
    const size_t i = next_++;
    lock.unlock();
    (*task_)(i);
    lock.lock();
  }
}

void QuoteWorkers::worker() {
  std::unique_lock lock(mutex_);
  for (;;) {
    ready_.wait(lock, [this] { return stopping_ || (next_ != end_ && active_ < limit_); });
    if (stopping_) return;
    ++active_;
    drain(lock);
    if (--active_ == 0) done_.notify_one();
  }
}

}  // namespace flyx::plan
