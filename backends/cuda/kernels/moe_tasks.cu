// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The routed (row, expert) pairs of sparse MoE layers: grouped by expert into tasks of a few rows each, their experts'
// ids turned into slots, and the plans and copies of the experts a round or pass gathers from host memory.
#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_internal.h"
#include "backends/cuda/kernels/moe_tasks.cuh"
#include <cooperative_groups.h>

namespace flyx::cuda {

namespace {

template <bool Filter, bool Arriving = false>
__global__ void __launch_bounds__(kGroupThreads)
    k_moe_group_tasks(const int* eidx, int M, int E, int bm, int first, int* __restrict__ pairs,
                      MoeTask* __restrict__ tasks, int* __restrict__ n_tasks, const uint32_t* due = nullptr) {
  extern __shared__ int s_group[];  // [E] pairs an expert has, then [E] where its next pair goes
  int* cnt = s_group;
  int* cur = s_group + E;
  const int tid = threadIdx.x;
  for (int e = tid; e < E; e += kGroupThreads) cnt[e] = 0;
  __syncthreads();
  pdl_wait();
  pdl_trigger();
  for (int i = tid; i < M; i += kGroupThreads) {
    int e = eidx[i] - (Filter ? first : 0);
    if (!Filter || unsigned(e) < unsigned(E)) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  emit_moe_tasks<kGroupThreads, Arriving>(cnt, cur, E, bm, tasks, n_tasks, due);
  for (int i = tid; i < M; i += kGroupThreads) {
    int e = eidx[i] - (Filter ? first : 0);
    if (!Filter || unsigned(e) < unsigned(E)) pairs[atomicAdd(&cur[e], 1)] = i;
  }
}

// The same grouping by a plan of more than one class (MoeTaskPlan: gpt-oss's bf16 expert passes): each expert's tiles
// of its class's tok[k] rows into tasks[plan.off[k] ..), the class's count in n_tasks[k].
template <bool Filter>
__global__ void __launch_bounds__(kGroupThreads)
    k_moe_group_task_classes(const int* __restrict__ eidx, int M, int E, MoeTaskPlan plan, int first,
                             int* __restrict__ pairs, MoeTask* __restrict__ tasks, int* __restrict__ n_tasks) {
  pdl_trigger();
  constexpr int C = kMoeTaskClasses;
  extern __shared__ int s_group[];  // [E] pairs an expert has, then [E] where its next pair goes
  int* cnt = s_group;
  int* cur = s_group + E;
  __shared__ int s_warp_pairs[kGroupThreads / 32], s_warp_tiles[C][kGroupThreads / 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int e = tid; e < E; e += kGroupThreads) cnt[e] = 0;
  __syncthreads();
  for (int i = tid; i < M; i += kGroupThreads) {
    int e = eidx[i] - (Filter ? first : 0);
    if (!Filter || unsigned(e) < unsigned(E)) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  auto cls = [&](int c) {  // an expert of c rows: its class
    int k = 0;
    while (k + 1 < plan.n && c > plan.hi[k]) ++k;
    return k;
  };
  const int per = (E + kGroupThreads - 1) / kGroupThreads;
  const int e0 = min(E, tid * per), e1 = min(E, e0 + per);
  int my_pairs = 0, my_tiles[C] = {};
  for (int e = e0; e < e1; ++e) {
    const int c = cnt[e], k = cls(c);
    my_pairs += c;
#pragma unroll
    for (int q = 0; q < C; ++q) my_tiles[q] += q == k ? (c + plan.tok[q] - 1) / plan.tok[q] : 0;
  }
  int in_pairs = my_pairs, in_tiles[C];  // inclusive scans within the warp
#pragma unroll
  for (int q = 0; q < C; ++q) in_tiles[q] = my_tiles[q];
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, in_pairs, o);
    int b[C];
#pragma unroll
    for (int q = 0; q < C; ++q) b[q] = __shfl_up_sync(0xffffffffu, in_tiles[q], o);
    if (lane >= o) {
      in_pairs += a;
#pragma unroll
      for (int q = 0; q < C; ++q) in_tiles[q] += b[q];
    }
  }
  if (lane == 31) {
    s_warp_pairs[warp] = in_pairs;
#pragma unroll
    for (int q = 0; q < C; ++q) s_warp_tiles[q][warp] = in_tiles[q];
  }
  __syncthreads();
  int p = in_pairs - my_pairs, t[C];
#pragma unroll
  for (int q = 0; q < C; ++q) t[q] = in_tiles[q] - my_tiles[q];
  for (int w = 0; w < warp; ++w) {
    p += s_warp_pairs[w];
#pragma unroll
    for (int q = 0; q < C; ++q) t[q] += s_warp_tiles[q][w];
  }
  for (int e = e0; e < e1; ++e) {
    const int c = cnt[e], k = cls(c);
    cur[e] = p;
#pragma unroll
    for (int q = 0; q < C; ++q) {
      if (q != k) continue;
      for (int off = 0; off < c; off += plan.tok[q])
        tasks[plan.off[q] + t[q]++] = MoeTask{e, p + off, min(plan.tok[q], c - off)};
    }
    p += c;
  }
  if (tid == kGroupThreads - 1)  // its run is the last: its ends are the totals
#pragma unroll
    for (int q = 0; q < C; ++q)
      if (q < plan.n) n_tasks[q] = t[q];
  __syncthreads();
  for (int i = tid; i < M; i += kGroupThreads) {
    int e = eidx[i] - (Filter ? first : 0);
    if (!Filter || unsigned(e) < unsigned(E)) pairs[atomicAdd(&cur[e], 1)] = i;
  }
}

// Option moe_group_wide (prompt passes): the same counts, scan, tiles and per-expert pair ranges from 1024 threads,
// each thread's first kGroupWideOwn experts read in one batch and kept in registers for the second sweep, instead
// of 256 threads that read every expert twice, one dependent load after another.  The order of an expert's pairs
// within its range is the atomics' in both.
constexpr int kGroupWideThreads = 1024, kGroupWideOwn = 16;

template <bool Filter>
__global__ void __launch_bounds__(kGroupWideThreads)
    k_moe_group_tasks_wide(const int* __restrict__ eidx, int M, int E, int bm, int first, int* __restrict__ pairs,
                           MoeTask* __restrict__ tasks, int* __restrict__ n_tasks) {
  pdl_trigger();
  extern __shared__ int s_group[];  // [E] pairs an expert has, then [E] where its next pair goes
  int* cnt = s_group;
  int* cur = s_group + E;
  const int tid = threadIdx.x;
  const int shift = Filter ? first : 0;
  int own[kGroupWideOwn];  // the experts of pairs tid + u * kGroupWideThreads; out of [0, E): none of this bank's
#pragma unroll
  for (int u = 0; u < kGroupWideOwn; ++u) {
    const int i = tid + u * kGroupWideThreads;
    own[u] = i < M ? eidx[i] - shift : -1;
  }
  for (int e = tid; e < E; e += kGroupWideThreads) cnt[e] = 0;
  __syncthreads();
#pragma unroll
  for (int u = 0; u < kGroupWideOwn; ++u)
    if (unsigned(own[u]) < unsigned(E)) atomicAdd(&cnt[own[u]], 1);
  for (int i = tid + kGroupWideOwn * kGroupWideThreads; i < M; i += kGroupWideThreads) {
    const int e = eidx[i] - shift;
    if (unsigned(e) < unsigned(E)) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  emit_moe_tasks<kGroupWideThreads>(cnt, cur, E, bm, tasks, n_tasks);
#pragma unroll
  for (int u = 0; u < kGroupWideOwn; ++u)
    if (unsigned(own[u]) < unsigned(E)) pairs[atomicAdd(&cur[own[u]], 1)] = tid + u * kGroupWideThreads;
  for (int i = tid + kGroupWideOwn * kGroupWideThreads; i < M; i += kGroupWideThreads) {
    const int e = eidx[i] - shift;
    if (unsigned(e) < unsigned(E)) pairs[atomicAdd(&cur[e], 1)] = i;
  }
}

// The same on sm_90 and later from a cluster of kGroupClusterBlocks such blocks, each counting a share of the pairs in
// its own shared memory: every block then reads all the blocks' counts through the cluster's (an expert's total, and
// its pairs the blocks before this one hold), block 0 writes the tasks of the totals, and each block places its pairs
// after those.  One block's tasks; an expert's pairs in an order of their own, which no result depends on.
constexpr int kGroupClusterBlocks = 8;

template <bool Filter>
__global__ void __launch_bounds__(kGroupWideThreads)
    k_moe_group_tasks_cluster(const int* __restrict__ eidx, int M, int E, int bm, int first, int* __restrict__ pairs,
                              MoeTask* __restrict__ tasks, int* __restrict__ n_tasks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  namespace cg = cooperative_groups;
  const cg::cluster_group cluster = cg::this_cluster();
  pdl_trigger();
  extern __shared__ int s_group[];  // [E] this block's pairs an expert has, [E] all blocks', [E] where its next goes
  int *cnt = s_group, *total = s_group + E, *cur = s_group + 2 * E;
  const int tid = threadIdx.x, rank = int(cluster.block_rank());
  const int shift = Filter ? first : 0, stride = kGroupClusterBlocks * kGroupWideThreads;
  const int i0 = rank * kGroupWideThreads + tid;
  int own[kGroupWideOwn];
#pragma unroll
  for (int u = 0; u < kGroupWideOwn; ++u) {
    const int i = i0 + u * stride;
    own[u] = i < M ? eidx[i] - shift : -1;
  }
  for (int e = tid; e < E; e += kGroupWideThreads) cnt[e] = 0;
  __syncthreads();
#pragma unroll
  for (int u = 0; u < kGroupWideOwn; ++u)
    if (unsigned(own[u]) < unsigned(E)) atomicAdd(&cnt[own[u]], 1);
  for (int i = i0 + kGroupWideOwn * stride; i < M; i += stride) {
    const int e = eidx[i] - shift;
    if (unsigned(e) < unsigned(E)) atomicAdd(&cnt[e], 1);
  }
  cluster.sync();
  for (int e = tid; e < E; e += kGroupWideThreads) {
    int before = 0, all = 0;
    for (int b = 0; b < kGroupClusterBlocks; ++b) {
      const int c = cluster.map_shared_rank(cnt, b)[e];
      before += b < rank ? c : 0;
      all += c;
    }
    total[e] = all;
    cur[e] = before;
  }
  cluster.sync();  // no block reads another's counts past this point: cnt is this block's again
  emit_moe_tasks<kGroupWideThreads>(total, cnt, E, bm, rank == 0 ? tasks : nullptr, rank == 0 ? n_tasks : nullptr);
  for (int e = tid; e < E; e += kGroupWideThreads) cur[e] += cnt[e];
  __syncthreads();
#pragma unroll
  for (int u = 0; u < kGroupWideOwn; ++u)
    if (unsigned(own[u]) < unsigned(E)) pairs[atomicAdd(&cur[own[u]], 1)] = i0 + u * stride;
  for (int i = i0 + kGroupWideOwn * stride; i < M; i += stride) {
    const int e = eidx[i] - shift;
    if (unsigned(e) < unsigned(E)) pairs[atomicAdd(&cur[e], 1)] = i;
  }
#endif
}

// A launch of k_moe_group_tasks_cluster for E experts: one cluster of kGroupClusterBlocks blocks, 3 E counts a block.
cudaLaunchConfig_t group_cluster_config(int E, cudaStream_t st, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(kGroupClusterBlocks);
  cfg.blockDim = dim3(kGroupWideThreads);
  cfg.dynamicSmemBytes = size_t(3) * E * sizeof(int);
  cfg.stream = st;
  at->id = cudaLaunchAttributeClusterDimension;
  at->val.clusterDim = {unsigned(kGroupClusterBlocks), 1, 1};
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cfg;
}

void group_wide(const int* eidx, int M, int E, int bm, int first, const MoeScratch* sc, cudaStream_t st,
                bool cluster) {
  if (!cluster) {
    const size_t bytes = size_t(2) * E * sizeof(int);
    if (first < 0)
      k_moe_group_tasks_wide<false><<<1, kGroupWideThreads, bytes, st>>>(eidx, M, E, bm, 0, sc->pairs, sc->tasks,
                                                                         sc->n_tasks);
    else
      k_moe_group_tasks_wide<true><<<1, kGroupWideThreads, bytes, st>>>(eidx, M, E, bm, first, sc->pairs, sc->tasks,
                                                                        sc->n_tasks);
    return;
  }
  cudaLaunchAttribute at{};
  const cudaLaunchConfig_t cfg = group_cluster_config(E, st, &at);
  const auto err = first < 0 ? cudaLaunchKernelEx(&cfg, k_moe_group_tasks_cluster<false>, eidx, M, E, bm, 0,
                                                  sc->pairs, sc->tasks, sc->n_tasks)
                             : cudaLaunchKernelEx(&cfg, k_moe_group_tasks_cluster<true>, eidx, M, E, bm, first,
                                                  sc->pairs, sc->tasks, sc->n_tasks);
  if (err != cudaSuccess) {
    cudaGetLastError();  // the refused launch's error stays with this throw, not the next launch's check
    throw std::runtime_error(std::string("k_moe_group_tasks_cluster: ") + cudaGetErrorString(err));
  }
}

}  // namespace

void group_tasks(const int* eidx, int M, int E, int bm, const MoeScratch* sc, cudaStream_t st, int first,
                 bool wide, const Launch* L, const uint32_t* due) {
  if (wide && M > kGroupThreads * 4)  // a prompt pass's pairs; a round's few keep the 256 threads
    return group_wide(eidx, M, E, bm, first, sc, st, moe_group_cluster_takes(E));
  const size_t bytes = size_t(2) * E * sizeof(int);
  if (L) {
    if (first < 0)
      launch_dependent_smem(k_moe_group_tasks<false>, dim3(1), dim3(kGroupThreads), bytes, *L, eidx, M, E, bm, 0,
                            sc->pairs, sc->tasks, sc->n_tasks, nullptr);
    else if (due)
      launch_dependent_smem(k_moe_group_tasks<true, true>, dim3(1), dim3(kGroupThreads), bytes, *L, eidx, M, E, bm,
                            first, sc->pairs, sc->tasks, sc->n_tasks, due);
    else
      launch_dependent_smem(k_moe_group_tasks<true>, dim3(1), dim3(kGroupThreads), bytes, *L, eidx, M, E, bm, first,
                            sc->pairs, sc->tasks, sc->n_tasks, nullptr);
    return;
  }
  if (first < 0)
    k_moe_group_tasks<false><<<1, kGroupThreads, bytes, st>>>(eidx, M, E, bm, 0, sc->pairs, sc->tasks, sc->n_tasks);
  else
    k_moe_group_tasks<true><<<1, kGroupThreads, bytes, st>>>(eidx, M, E, bm, first, sc->pairs, sc->tasks, sc->n_tasks);
}

// A plan of one class (moe_task_plan's: its tasks from tasks[0], its count at n_tasks[0]) is the grouping above by its
// rows a task.
void group_tasks(const int* eidx, int M, int E, const MoeTaskPlan& plan, const MoeScratch* sc, cudaStream_t st,
                 int first) {
  if (plan.n == 1 && plan.off[0] == 0) return group_tasks(eidx, M, E, plan.tok[0], sc, st, first);
  const size_t bytes = size_t(2) * E * sizeof(int);
  if (first < 0)
    k_moe_group_task_classes<false><<<1, kGroupThreads, bytes, st>>>(eidx, M, E, plan, 0, sc->pairs, sc->tasks,
                                                                     sc->n_tasks);
  else
    k_moe_group_task_classes<true><<<1, kGroupThreads, bytes, st>>>(eidx, M, E, plan, first, sc->pairs, sc->tasks,
                                                                    sc->n_tasks);
}

// Whether the tiles moe_gate_up left (`grouped` the code of its plan, moe_task_plan_code, every one of `rows` rows in
// one chunk) serve a kernel whose plan has code `bm` over the same rows: they are its tiles where both hold all the
// rows an expert can have, as a row picks an expert once (one task an expert, the plans' tasks the same).
bool tiles_serve(int grouped, int bm, int rows) {
  return grouped != 0 && (grouped == bm || (grouped > 0 && bm > 0 && grouped >= rows && bm >= rows));
}

// The tasks of MXFP4 experts with bf16 inputs: a pass's by their experts' rows and the GPU's table `tuning`
// (moe_mxfp4_bf16_pass_plan), a round's (the K-split kernels) bm rows a task (moe_mxfp4_bm).
MoeTaskPlan mxfp4_bf16_plan(bool pass, int tuning, int M, int E, int rows) {
  if (pass) return moe_mxfp4_bf16_pass_plan(tuning, M, E, rows);
  const int bm = moe_mxfp4_bm(M, E);
  return moe_task_plan(bm, max_work_tiles(M, E, bm));
}

// Class k's tasks of a plan: sc with its tasks and count.
MoeScratch class_view(const MoeScratch& sc, const MoeTaskPlan& plan, int k) {
  MoeScratch v = sc;
  v.tasks = sc.tasks + plan.off[k];
  v.n_tasks = sc.n_tasks + k;
  return v;
}

// A prompt pass's block counts its pairs' experts in shared memory and adds each expert's count once: its thousands
// of pairs on a few hot experts no longer retry compare-and-swap on the same global words (0.22 ms a layer visit of
// 1,024 rows on Inkling-2, 5070 Ti).  A round's few pairs (more than kPlaceSharedPerExpert an expert on average: not)
// keep the direct increments, without the block's clearing and barriers.  The counts are the same either way.
constexpr int kPlaceThreads = 256, kPlacePairs = 2048, kPlaceSharedExperts = 4096, kPlaceSharedPerExpert = 4;
__global__ void __launch_bounds__(kPlaceThreads)
    k_moe_place_ids(int* ids, int pairs, int experts, const int* slots, uint32_t* counts, int* invalid, bool local) {
  extern __shared__ uint32_t s_counts[];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (local) {
    for (int e = threadIdx.x; e < experts; e += blockDim.x) s_counts[e] = 0;
    __syncthreads();
  }
  for (size_t slot = i; slot < size_t(pairs); slot += size_t(blockDim.x) * gridDim.x) {
    const int id = ids[slot];
    if (unsigned(id) >= unsigned(experts)) {
      if (invalid) atomicExch(invalid, 1);
      ids[slot] = invalid ? 0 : -1;
    } else {
      if (local) atomicAdd(s_counts + id, 1u);
      else if (counts) saturating_add(counts + id, 1u);
      ids[slot] = slots ? slots[id] : id;
    }
  }
  if (local) {
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x)
      if (const uint32_t n = s_counts[e]) saturating_add(counts + e, n);
  }
}

void moe_place_ids(int* ids, int pairs, int experts, const int* slots, uint32_t* counts, int* invalid,
                   cudaStream_t st) {
  const int blocks = std::max(1, ceil_div(pairs, kPlacePairs));
  const bool local = counts && experts <= kPlaceSharedExperts && pairs > kPlaceSharedPerExpert * experts;
  const size_t smem = local ? size_t(experts) * sizeof(uint32_t) : 0;
  k_moe_place_ids<<<blocks, kPlaceThreads, smem, st>>>(ids, pairs, experts, slots, counts, invalid, local);
}

bool moe_group_cluster_takes(int E) {
  if (E < 1 || !sm90_or_newer()) return false;
  static std::mutex mu;
  static std::map<int, bool> decided;
  const std::lock_guard<std::mutex> lock(mu);
  if (const auto it = decided.find(E); it != decided.end()) return it->second;
  const auto serves = [E](auto kernel) {
    cudaLaunchAttribute at{};
    const cudaLaunchConfig_t cfg = group_cluster_config(E, nullptr, &at);
    if (size_t(optin_dynamic_smem(kernel)) < cfg.dynamicSmemBytes) return false;
    int clusters = 0;
    if (cudaOccupancyMaxActiveClusters(&clusters, kernel, &cfg) != cudaSuccess) {
      cudaGetLastError();  // the refused query's error, not the next launch's
      return false;
    }
    return clusters > 0;
  };
  return decided[E] = serves(k_moe_group_tasks_cluster<false>) && serves(k_moe_group_tasks_cluster<true>);
}

void moe_group_pairs(const int* eidx, int M, int E, int bm, int first, const MoeScratch* sc, cudaStream_t st,
                     bool cluster) {
  if (cluster && !moe_group_cluster_takes(E))
    throw std::logic_error("moe_group_pairs: a cluster of blocks the device does not take for these experts");
  group_wide(eidx, M, E, bm, first, sc, st, cluster);
}

// The pairs' ids in shared memory once; each pair finds its expert's first pair there, not through global memory.
__global__ void __launch_bounds__(256) k_gather_plan(const int* ids, int pairs, const uint8_t* resident, int split,
                                                     int copies, int* out_ids, int* copy_slot) {
  __shared__ int s_ids[kGatherPlanPairs], s_rank[kGatherPlanPairs];
  for (int p = threadIdx.x; p < pairs; p += blockDim.x) s_ids[p] = ids[p];
  __syncthreads();
  auto first_of = [&](int p) {
    int first = 0;
    while (s_ids[first] != s_ids[p]) ++first;
    return first;
  };
  // An id outside the bank (a router's invalid one) stays as it is, as a resident expert's.
  for (int p = threadIdx.x; p < pairs; p += blockDim.x)
    s_rank[p] = first_of(p) == p && unsigned(s_ids[p]) < unsigned(split) && !resident[s_ids[p]];
  __syncthreads();
  if (threadIdx.x == 0)
    for (int p = 0, rank = 0; p < pairs; ++p) {
      const int takes = s_rank[p];
      s_rank[p] = takes ? rank : -1;
      rank += takes;
    }
  __syncthreads();
  for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
    const int first = first_of(p), rank = s_rank[first];
    const bool copied = rank >= 0 && rank < copies;
    out_ids[p] = copied ? split + rank : s_ids[p];
    copy_slot[p] = copied && first == p ? rank : -1;
  }
}

void gather_plan(const int* ids, int pairs, const uint8_t* resident, int split, int copies, int* out_ids,
                 int* copy_slot, cudaStream_t st) {
  if (pairs < 1 || pairs > kGatherPlanPairs || !resident) throw std::logic_error("gather_plan: invalid pairs");
  k_gather_plan<<<1, 256, 0, st>>>(ids, pairs, resident, split, copies, out_ids, copy_slot);
}

// pass_gather_plan's block: the experts' marks in shared memory (1 where a pair routes to it and it is off the device),
// then each thread's run of experts ranked by a block scan, then every pair's gathered id (s_rank: -1 for no copy).
constexpr int kPassGatherThreads = 1024;
__global__ void __launch_bounds__(kPassGatherThreads)
    k_pass_gather_plan(const int* ids, int pairs, const uint8_t* resident, int experts, int copies, int* out_ids,
                       int* order, int* count) {
  extern __shared__ int s_rank[];  // [experts]
  __shared__ int s_warp[kPassGatherThreads / 32];
  for (int e = threadIdx.x; e < experts; e += blockDim.x) s_rank[e] = 0;
  __syncthreads();
  for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
    const int id = ids[p];
    if (unsigned(id) < unsigned(experts) && !resident[id]) s_rank[id] = 1;
  }
  __syncthreads();
  const int per = (experts + int(blockDim.x) - 1) / int(blockDim.x);
  const int lo = min(experts, int(threadIdx.x) * per), hi = min(experts, lo + per);
  int mine = 0;
  for (int e = lo; e < hi; ++e) mine += s_rank[e];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int incl = mine;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  if (lane == 31) s_warp[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    int w = lane < int(blockDim.x >> 5) ? s_warp[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, w, o);
      if (lane >= o) w += v;
    }
    s_warp[lane] = w;
  }
  __syncthreads();
  int rank = incl - mine + (warp ? s_warp[warp - 1] : 0);
  for (int e = lo; e < hi; ++e) {
    const bool takes = s_rank[e] && rank < copies;
    s_rank[e] = takes ? rank : -1;
    if (takes) order[rank++] = e;
  }
  if (threadIdx.x == blockDim.x - 1) *count = min(rank, copies);
  __syncthreads();
  for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
    const int id = ids[p];
    out_ids[p] = unsigned(id) < unsigned(experts) && s_rank[id] >= 0 ? experts + s_rank[id] : id;
  }
}

void pass_gather_plan(const int* ids, int pairs, const uint8_t* resident, int experts, int copies, int* out_ids,
                      int* order, int* count, cudaStream_t st) {
  if (pairs < 1 || experts < 1 || experts > kPassGatherExperts || copies < 0 || !resident || !out_ids || !order ||
      !count)
    throw std::logic_error("pass_gather_plan: invalid pairs, experts, copies or buffers");
  k_pass_gather_plan<<<1, kPassGatherThreads, size_t(experts) * sizeof(int), st>>>(ids, pairs, resident, experts,
                                                                                   copies, out_ids, order, count);
}

// Expert e (numbered across every group) of the plane this block's blockIdx.x falls in, copied to that plane's target
// at slot: the plane's blocks stride over its bytes, 16 at a time where the size and both ends are 16-byte aligned.
__device__ __forceinline__ void copy_grouped_expert(const GroupedGatherPlanes& planes, int e, int slot) {
  const int g = e / planes.group_experts;
  const int le = e - g * planes.group_experts;
  int block = blockIdx.x, which = 0;
  while (block >= planes.plane[which].blocks) block -= planes.plane[which++].blocks;
  const GroupedGatherPlane& plane = planes.plane[which];
  const uint8_t* src = plane.group_base[g] + plane.group_off + size_t(le) * plane.stride;
  uint8_t* dst = plane.target + size_t(slot) * plane.stride;
  size_t i = size_t(block) * blockDim.x + threadIdx.x;
  const size_t step = size_t(plane.blocks) * blockDim.x;
  if (!(plane.stride % 16) && !(reinterpret_cast<uintptr_t>(src) % 16) && !(reinterpret_cast<uintptr_t>(dst) % 16)) {
    for (; i < plane.stride / 16; i += step) reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
  } else {
    for (; i < plane.stride; i += step) dst[i] = src[i];
  }
}

__global__ void k_pass_gather_copy(GroupedGatherPlanes planes, const int* order, const int* count, int first) {
  const int slot = blockIdx.y, rank = first + slot;
  if (rank >= *count) return;
  copy_grouped_expert(planes, order[rank], slot);
}

void pass_gather_copy(const GroupedGatherPlanes& planes, const int* order, const int* count, int first, int slots,
                      cudaStream_t st) {
  if (!planes.blocks || slots < 1) return;
  if (planes.group_experts <= 0 || planes.count < 0 || planes.count > GroupedGatherPlanes::kMaxPlanes || first < 0)
    throw std::logic_error("pass_gather_copy: invalid planes or ranks");
  k_pass_gather_copy<<<dim3(planes.blocks, slots), 128, 0, st>>>(planes, order, count, first);
}

__global__ void k_gather_copy_grouped(GroupedGatherPlanes planes, const int* ids, const int* copy_slot) {
  const int pair = blockIdx.y, slot = copy_slot[pair];
  if (slot < 0) return;
  copy_grouped_expert(planes, ids[pair], slot);
}

void gather_copy_grouped(GroupedGatherPlanes planes, const int* ids, const int* copy_slot, int pairs, cudaStream_t st) {
  if (!planes.blocks || planes.group_experts <= 0) return;
  if (planes.count < 0 || planes.count > GroupedGatherPlanes::kMaxPlanes)
    throw std::logic_error("gather_copy_grouped: more planes than GroupedGatherPlanes holds");
  k_gather_copy_grouped<<<dim3(planes.blocks, pairs), 128, 0, st>>>(planes, ids, copy_slot);
}

}  // namespace flyx::cuda
