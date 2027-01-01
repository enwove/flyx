// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The steps the router's kernels (moe_route.cu) and the grouping's (moe_tasks.cu) share: saturating counts of routed
// experts, and the tasks a block makes of its experts' counts.
#pragma once

#include <climits>
#include <cstdint>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"

namespace flyx::cuda {

// *count += n, saturating at UINT_MAX (the same result as n saturating increments), from `old`, what *count held when
// last read: one exchange where nothing changed it since.
__device__ __forceinline__ void saturating_add_from(uint32_t* count, uint32_t n, unsigned old) {
  while (old != UINT_MAX) {
    const unsigned next = old > UINT_MAX - n ? UINT_MAX : old + n;
    const unsigned prior = atomicCAS(count, old, next);
    if (prior == old) break;
    old = prior;
  }
}

// counts[e] += n, saturating at UINT_MAX (the same result as n saturating increments).
__device__ __forceinline__ void saturating_add(uint32_t* count, uint32_t n) {
  saturating_add_from(count, n, atomicAdd(count, 0u));
}

// ---- Compacted work-tile grouping & one-pass activation staging ---------------------------
// Sorts M = rc * top_k pairs into per-expert ranges in pairs[] and emits load-balanced BM-row
// tiles into tasks[0 .. *n_tasks) so hot experts split across SMs and empty experts consume
// zero blocks (fixed upper-bound grid, 100% CUDA Graph safe).
// One block of kGroupThreads: the counts in shared memory, one block-wide scan of every thread's run of experts (their
// pairs and their tiles), then every thread writes its own experts' tiles; no thread walks all the experts
// (a walk through global memory, one expert after another, took 20 us of a round's every MoE GEMM).  Tiles go in
// ascending expert order within each residency class. Each pair owns its row regardless of the order of its atomic.
constexpr int kGroupThreads = 256;

template <int Threads, bool Arriving = false>
__device__ __forceinline__ void emit_moe_tasks(const int* cnt, int* cur, int E, int bm, MoeTask* tasks, int* n_tasks,
                                               const volatile uint32_t* due = nullptr) {
  __shared__ int s_warp_pairs[Threads / 32], s_warp_tiles[Threads / 32];
  __shared__ int s_warp_ready[Arriving ? Threads / 32 : 1];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int per = (E + Threads - 1) / Threads;
  const int e0 = min(E, tid * per), e1 = min(E, e0 + per);
  int my_pairs = 0, my_tiles = 0, my_ready = 0;
  for (int e = e0; e < e1; ++e) {
    my_pairs += cnt[e];
    const int tiles = (cnt[e] + bm - 1) / bm;
    my_tiles += tiles;
    if constexpr (Arriving) {
      // InRoom identifies this round's incoming experts. Only expert_group_base decides when they are readable.
      cur[e] = tiles && (due[e] & kExpertInRoom);
      if (!cur[e]) my_ready += tiles;
    }
  }
  int in_ready = my_ready;
  int in_pairs = my_pairs, in_tiles = my_tiles;  // inclusive scans within the warp
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, in_pairs, o), b = __shfl_up_sync(0xffffffffu, in_tiles, o);
    if constexpr (Arriving) {
      const int c = __shfl_up_sync(0xffffffffu, in_ready, o);
      if (lane >= o) in_ready += c;
    }
    if (lane >= o) {
      in_pairs += a;
      in_tiles += b;
    }
  }
  if (lane == 31) {
    s_warp_pairs[warp] = in_pairs;
    s_warp_tiles[warp] = in_tiles;
    if constexpr (Arriving) s_warp_ready[warp] = in_ready;
  }
  __syncthreads();
  int p = in_pairs - my_pairs, t = in_tiles - my_tiles;
  for (int w = 0; w < warp; ++w) {
    p += s_warp_pairs[w];
    t += s_warp_tiles[w];
  }
  int ready = in_ready - my_ready, late = 0;
  if constexpr (Arriving) {
    int total = 0;
#pragma unroll
    for (int w = 0; w < Threads / 32; ++w) {
      total += s_warp_ready[w];
      if (w < warp) ready += s_warp_ready[w];
    }
    late = total + (t - ready);
  }
  for (int e = e0; e < e1; ++e) {
    const int c = cnt[e];
    const bool waiting = Arriving && cur[e];
    cur[e] = p;
    if (tasks)
      for (int off = 0; off < c; off += bm) {
        const int dest = Arriving ? (waiting ? late++ : ready++) : t;
        tasks[dest] = MoeTask{e, p + off, min(bm, c - off)};
        ++t;
      }
    p += c;
  }
  if (n_tasks && tid == Threads - 1) *n_tasks = t;  // its run is the last: its end is the total
  __syncthreads();
}

}  // namespace flyx::cuda
