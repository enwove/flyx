// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The driver's loader threads (module_loading.h).
#include "backends/cuda/runtime/module_loading.h"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>

#if defined(__linux__)
#include <dlfcn.h>
#include <sched.h>
#endif

namespace flyx::cuda {
namespace {

constexpr char kVariable[] = "CUDA_BINARY_LOADER_THREAD_COUNT";

std::string g_loading;  // configure_module_loading's answer
std::string g_warning;  // module_loading_warning's, empty where there is none

#if defined(__linux__)
// Whether the driver has started in this process: its library is loaded and answers a query with anything but "not
// initialized" (cuDeviceGetCount before cuInit: CUDA_ERROR_NOT_INITIALIZED, 3).  A process that has made no CUDA call
// has not loaded the library (the CUDA runtime opens it at its first call): nothing of the driver is called then.
bool driver_started() {
  constexpr int kNotInitialized = 3;
  void* lib = dlopen("libcuda.so.1", RTLD_NOLOAD | RTLD_LAZY);
  if (!lib) return false;
  using Query = int (*)(int*);
  const auto query = reinterpret_cast<Query>(dlsym(lib, "cuDeviceGetCount"));
  int devices = 0;
  const bool started = query && query(&devices) != kNotInitialized;
  dlclose(lib);
  return started;
}
#endif

void configure() {
  const std::string name = kVariable;
  if (const char* given = std::getenv("CUDA_BINARY_LOADER_THREAD_COUNT")) {  // its name spelled out: check_docs.py
    g_loading = name + "=" + given + " (the environment's)";
    return;
  }
#if defined(__linux__)
  const std::string threads = std::to_string(loader_threads(loader_cpus()));
  if (setenv(kVariable, threads.c_str(), 0) == 0) {
    // Named first, asked second: a driver that is loaded and not started is asked nothing before the variable is there.
    if (driver_started()) {
      g_loading = name + "=" + threads + " (set by flyx after CUDA had started in this process: the driver keeps the "
                  "count it started with)";
      g_warning = "CUDA had started in this process before the CUDA backend was asked for, so the NVIDIA driver loads "
                  "flyx's kernels with the thread count it started with (one unless " + name + " said otherwise): a "
                  "first load without the driver's compute cache takes longer and can leave kernels that run slower "
                  "until the process ends; name " + name + " in the process's environment before it starts "
                  "(docs/server.md, environment variables)";
      return;
    }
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

const char* module_loading_warning() {
  configure_module_loading();
  return g_warning.empty() ? nullptr : g_warning.c_str();
}

}  // namespace flyx::cuda
