// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The driver's loader threads (module_loading.h).
#include "backends/cuda/runtime/module_loading.h"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#endif

namespace flyx::cuda {
namespace {

constexpr char kVariable[] = "CUDA_BINARY_LOADER_THREAD_COUNT";

std::string g_loading;  // configure_module_loading's answer

void configure() {
  const std::string name = kVariable;
  if (const char* given = std::getenv("CUDA_BINARY_LOADER_THREAD_COUNT")) {  // its name spelled out: check_docs.py
    g_loading = name + "=" + given + " (the environment's)";
    return;
  }
#if defined(__linux__)
  const std::string threads = std::to_string(loader_threads(loader_cpus()));
  if (setenv(kVariable, threads.c_str(), 0) == 0) {
    g_loading = name + "=" + threads + " (set by flyx: the hardware threads this process may run on, " +
                std::to_string(kMaxLoaderThreads) + " at most)";
    return;
  }
#endif
  g_loading = name + " unset: the driver's own count";
}

}  // namespace

int loader_cpus() {
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0 && CPU_COUNT(&set) > 0) return CPU_COUNT(&set);
#endif
  return int(std::max(1u, std::thread::hardware_concurrency()));
}

const char* configure_module_loading() {
  static std::once_flag once;
  std::call_once(once, configure);
  return g_loading.c_str();
}

}  // namespace flyx::cuda
