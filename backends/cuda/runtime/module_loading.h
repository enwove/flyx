// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How the NVIDIA driver loads the backend's kernels in this process.
//
// CUDA loads a kernel's module (the device code of one source file) at the module's first use, and the driver then
// finalizes that code for the GPU unless its compute cache (~/.nv/ComputeCache, CUDA_CACHE_PATH) holds what an earlier
// process finalized: a process finds none of it after a driver update, as a build's first, in a fresh container, or
// once newer entries have pushed its own out (the cache holds 1 GiB unless CUDA_CACHE_MAXSIZE says otherwise, and its
// oldest entries leave first).  The driver finalizes on the calling thread unless CUDA_BINARY_LOADER_THREAD_COUNT
// names more threads, and it gives a process a limited time for finalizing in all.  A module first used past that
// time is loaded as built, is not cached, and its kernels run slower for the life of the process; a later process
// finalizes what is missing, as far as its own time reaches, and one that finds every module runs as usual.
//
// So a process finalizes on several threads where the driver finalizes whole modules as they load: they finish a
// build's modules within the driver's time where one thread may not (a dev build's line tables make its device code
// several times larger than a release build's).  Their cost is host memory, which a process that finalized on several
// threads keeps resident until it exits (more with more threads).  A driver that finalizes nothing as a module loads
// and keeps no compute cache loads alike with any count.
//
// The variable is NVIDIA's (CUDA Programming Guide, "CUDA Environment Variables"): its threads apply where the driver
// finalizes whole modules, as it does here (a module is one cache entry), and not where it finalizes function by
// function (its lazy function finalization).  The guide names no limit on the time; the driver has one.
#pragma once

namespace flyx::cuda {

// The most loader threads flyx names.  Part of a module's finalizing stays on the calling thread, so more threads
// gain less and less; sixteen leave a dev build the most room under the driver's time, at the most host memory.
inline constexpr int kMaxLoaderThreads = 16;

// The hardware threads this process may run on: its affinity on Linux (a CPU quota is not read), the machine's
// elsewhere.  Finalizing is compute-bound.
int loader_cpus();

// The count for a process that may run on `cpus` hardware threads.
constexpr int loader_threads(int cpus) { return cpus < 1 ? 1 : cpus > kMaxLoaderThreads ? kMaxLoaderThreads : cpus; }

// Names the driver's loader threads for this process, loader_threads(loader_cpus()), unless its environment already
// holds CUDA_BINARY_LOADER_THREAD_COUNT (any value, an empty one too: the user's; the driver takes an empty one as
// every hardware thread).  On Linux, where it is measured; elsewhere the driver's own count stays.  Once a process,
// before the backend's first CUDA call: the driver reads its environment as it starts.  It writes the process's
// environment (setenv): the backend calls it where a host first asks for its API, and a host with threads of its own
// reading the environment by then names the variable itself before it starts them.  Returns what the variable holds
// and whose it is, for a load's log.
const char* configure_module_loading();

// Null, or what to tell the user once: flyx named the threads after CUDA had started in this process (a host that
// used CUDA before it asked for the backend), where the driver keeps the count it started with.
const char* module_loading_warning();

}  // namespace flyx::cuda
