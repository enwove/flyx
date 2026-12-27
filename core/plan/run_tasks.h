// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Independent parts of one solve on a few threads.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

namespace flyx::plan {

// Runs task(0) .. task(n - 1), each once, on up to `threads` threads (the caller's among them), and returns when all
// are done.  A helper that cannot be started (no thread, or no memory for its state) leaves its share to the others.
// `task` must not throw.
template <class Task>
void run_tasks(size_t n, int threads, const Task& task) {
  const size_t workers = std::min(n, size_t(std::max(threads, 1)));
  if (workers <= 1) {
    for (size_t i = 0; i < n; ++i) task(i);
    return;
  }
  std::atomic<size_t> next{0};
  const auto drain = [&] {
    for (size_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) task(i);
  };
  std::vector<std::thread> helpers;
  helpers.reserve(workers - 1);
  for (size_t w = 1; w < workers; ++w) {
    try {
      helpers.emplace_back(drain);
    } catch (...) {
      break;
    }
  }
  drain();
  for (std::thread& t : helpers) t.join();
}

}  // namespace flyx::plan
