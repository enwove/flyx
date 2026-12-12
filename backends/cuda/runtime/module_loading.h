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
// Measured on RTX PRO 6000 Blackwell Server Editions with driver 620.70.06 on Linux, where the limit is 17 to 18 s of
// finalizing: a process on an empty compute cache against processes that found every module there, on hosts of two
// CPU speeds (the slower take one and a half times as long for the same work).
// - A dev build (line tables are seven tenths of its device code), NVFP4 Inkling-2-Mini with its DSpark drafter: 23
//   modules, 284 MB finalized.  One thread needs 15 s on the faster hosts and 25 to 28 s on the slower, where the
//   process ended with 16 of the 23 and ran its rounds of 1 / 4 / 8 rows 1.2 to 1.3 / 1.6 to 1.8 / 1.6 to 1.9% slower
//   (the NVFP4 experts' kernels 3 to 4%, argmax 44 to 59%) and attention through the copy 1.5 to 1.8 times slower.
//   Sixteen threads need 5 s and 7 s and finalize every module: loads of 8.0 to 8.3 s and 11.2 to 11.5 s where one
//   thread's took 16.5 to 17.3 s and 18.9 to 19.9 s.
// - The same build, Qwen3.8-Flash-Next (UD-Q3_K_XL, plain decoding): 26 modules, 431 MB.  One thread passes the limit
//   on every host: it finalized 23 of them on the faster hosts and 19 on the slower (the rounds' GEMMs and the shared
//   rounds' kernels, the last a load uses, among the rest), and the process served 1 / 4 / 8 streams 0.4 to 1.2 / 2.2
//   to 2.7 / 1.7 to 2.3% and 4.8 to 5.7 / 5.4 to 6.2 / 4.0 to 4.4% slower; a second process on a slower host still
//   lacked a module.  Sixteen threads finalize all 26, in 7 s and in 9 to 13.5 s, and the process serves as one that
//   found them.
// - The release presets' device code (no line tables, no tuning candidates, compressed): 79 MB for Inkling-2-Mini's
//   23 modules, 113 MB for Qwen3.8-Flash-Next's 26.  One thread finalizes all of Inkling-2-Mini's on every host (loads
//   of 11.1 s and 17.4 s, the rounds as with the cache) and all of Qwen3.8-Flash-Next's on the faster ones (20 to 21.5
//   s), but 24 of its 26 on the slower (21 to 22 s), where the process served 1 / 4 / 8 streams 0.4 to 1.2 / 2.1 to
//   2.3 / 1.7 to 2.0% slower.  Sixteen threads finalize everything: loads of 3.7 to 4.1 s and 5.3 s, 7.1 s and 9.6 s.
// - Host memory: a process that finalized on several loader threads keeps more memory resident until it exits than
//   one that found the cache or finalized on one thread: 0.1 / 0.2 / 0.25 to 0.35 / 0.4 to 0.6 GiB with 2 / 4 / 8 /
//   16 threads (0.8 GiB for Qwen3.8-Flash-Next's dev code with 16); a malloc_trim returns 0.2 to 0.3 GiB of it.
// - An RTX 5090 with driver 595.112.07 (Linux): that driver finalizes nothing as a module loads and keeps no compute
//   cache; with one thread named and with sixteen a process loads, runs its rounds and holds memory alike.
//
// The variable is NVIDIA's (CUDA Programming Guide, "CUDA Environment Variables"): its threads apply where the driver
// finalizes whole modules, as it does here (a module is one cache entry), and not where it finalizes function by
// function (its lazy function finalization).  The guide names no limit; the one above is this driver's as measured.
#pragma once

namespace flyx::cuda {

// The most loader threads flyx names.  Part of a module's finalizing stays on the calling thread, so more threads
// gain less and less: on a faster host Inkling-2-Mini's release code loads in 11.1 / 7.2 / 5.1 / 4.2 / 3.7 to 4.1 s
// with 1 / 2 / 4 / 8 / 16 of them (2.3 s from the cache), and on a slower one Qwen3.8-Flash-Next's dev code takes 15 /
// 12 / 10 s of the driver's time with 4 / 8 / 16 (two still pass the limit: 23 of 26).  Sixteen leave a dev build
// the most room under the limit and cost the most host memory (above).  The counts were named on 24 hardware
// threads; a machine with fewer hardware threads than loader threads is not measured.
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
