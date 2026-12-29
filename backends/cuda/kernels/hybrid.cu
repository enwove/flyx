// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hybrid cold experts' GPU side (weight-offload.md): a round's MoE layer hands some of its host-resident experts'
// gate|up to the CPU through the sequence's mailbox (hybrid_publish), its own gate|up GEMMs leave those pairs out, and
// before SiTU it takes the CPU's raw sums or, where they did not come in time, computes the same ones itself
// (hybrid_wait, then the block type's hybrid finish in moe_blocks_impl.cuh).  Whole experts, gateless ones too: the CPU
// answers with their down rows (hybrid_finish_down).
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/cold_split.h"
#include <algorithm>
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"

namespace flyx::cuda {
namespace {
__device__ __forceinline__ unsigned long long global_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// One block.  The candidates are the round's host experts whose gate|up the CPU can read (cpu_ok), each by its first
// pair; the CPU takes as many as HybridPublish says, those with the fewest rows (ties: first in the round), at most
// kHybridMaxJobs, and none while the mailbox's last generation is unanswered.  Its pairs leave the GPU's ids (-1) and
// copies (-1), and take places in `out` job after job, each job's pairs in round order.
__global__ void __launch_bounds__(kHybridPublishPairs) k_hybrid_publish(HybridPublish a) {
  __shared__ int s_slot[kHybridPublishPairs], s_first[kHybridPublishPairs], s_rows[kHybridPublishPairs];
  __shared__ int s_rank[kHybridPublishPairs], s_within[kHybridPublishPairs];
  __shared__ int s_take, s_job_rows[kHybridMaxJobs], s_offset[kHybridMaxJobs + 1];
  const int M = a.rows * a.top_k, t = int(threadIdx.x);
  for (int p = t; p < M; p += blockDim.x) s_slot[p] = a.slots[p];
  __syncthreads();
  for (int p = t; p < M; p += blockDim.x) {
    const int e = s_slot[p];
    int first = p, rows = 0, within = 0;
    for (int q = 0; q < M; ++q)
      if (s_slot[q] == e) {
        first = min(first, q);
        ++rows;
        within += q < p;
      }
    s_first[p] = first;
    s_rows[p] = rows;
    s_within[p] = within;
  }
  __syncthreads();
  auto candidate = [&](int p) {
    const int e = s_slot[p];
    return s_first[p] == p && unsigned(e) < unsigned(a.experts) && a.cpu_ok[e];
  };
  const int n = __syncthreads_count(t < M && candidate(t));
  if (t == 0) {
    // Host memory only where the table hands the CPU some, so a visit the table keeps on the GPU crosses the link
    // not at all (the whole share, 255: the table's take, at most the candidates).
    int take = hybrid_effective_take(n, a.take, 255);
    if (take > 0 && (a.box->ticket & ~kHybridRefused) != a.visit->gen) take = 0;
    s_take = take;
  }
  __syncthreads();
  int take = s_take;
  for (int p = t; p < M; p += blockDim.x) {
    int rank = -1;
    if (take && candidate(p)) {
      rank = 0;
      for (int q = 0; q < M; ++q)
        if (q != p && candidate(q) && (s_rows[q] < s_rows[p] || (s_rows[q] == s_rows[p] && q < p))) ++rank;
      if (rank >= take) rank = -1;
    }
    s_rank[p] = rank;
  }
  __syncthreads();
  if (t < M && s_rank[t] >= 0) s_job_rows[s_rank[t]] = s_rows[t];
  __syncthreads();
  if (a.split.gpu_read_ns && take) {
    const int distinct = __syncthreads_count(t < M && s_first[t] == t);
    const int cold_pairs = __syncthreads_count(t < M && unsigned(s_slot[t]) < unsigned(a.experts) && a.cpu_ok[s_slot[t]]);
    if (t == 0)
      s_take = cold_split::choose(a.split, a.rows, distinct - n, M - cold_pairs, n, cold_pairs, s_job_rows, take);
    __syncthreads();
    take = s_take;
    if (t < M && s_rank[t] >= take) s_rank[t] = -1;
    __syncthreads();
  }
  if (t == 0) {
    s_offset[0] = 0;
    for (int j = 0; j < take; ++j) s_offset[j + 1] = s_offset[j] + s_job_rows[j];
  }
  __syncthreads();
  HybridMailbox* box = a.box;
  for (int p = t; p < M; p += blockDim.x) {
    const int job = s_rank[s_first[p]];
    a.ids_out[p] = job >= 0 ? -1 : a.ids[p];
    if (a.copies_out) a.copies_out[p] = job >= 0 ? -1 : a.copies[p];
    if (job < 0) continue;
    const int q = s_offset[job] + s_within[p];
    a.visit->pair[q] = p;
    a.visit->slot[q] = s_slot[p];
    box->job[job].x_rows[s_within[p]] = p / a.top_k;
    box->job[job].out_rows[s_within[p]] = q;
    if (s_first[p] == p) {
      const int e = s_slot[p];
      if (a.paged_group_hosts && a.paged_group_experts > 0) {
        const int g = e / a.paged_group_experts;
        const int in_g = e - g * a.paged_group_experts;
        const uint8_t* base = a.paged_group_hosts[g];
        box->job[job].payload = uint64_t(uintptr_t(base + a.paged_gu_data_off + size_t(in_g) * a.expert_payload));
        box->job[job].scales = uint64_t(uintptr_t(base + a.paged_gu_scales_off + size_t(in_g) * a.expert_scales));
        box->job[job].gain = a.paged_gu_has_rs ? reinterpret_cast<const float*>(base + a.paged_gu_rs_off)[in_g] : 1.f;
        if (a.up_dtype) {
          box->job[job].up_payload =
              uint64_t(uintptr_t(base + a.paged_up_data_off + size_t(in_g) * a.up_expert_payload));
          box->job[job].up_scales =
              uint64_t(uintptr_t(base + a.paged_up_scales_off + size_t(in_g) * a.up_expert_scales));
          box->job[job].up_gain =
              a.paged_up_has_rs ? reinterpret_cast<const float*>(base + a.paged_up_rs_off)[in_g] : 1.f;
        } else {
          box->job[job].up_payload = 0;
          box->job[job].up_scales = 0;
          box->job[job].up_gain = 1.f;
        }
        if (a.down_dtype) {
          box->job[job].down_payload =
              uint64_t(uintptr_t(base + a.paged_dn_data_off + size_t(in_g) * a.down_expert_payload));
          box->job[job].down_scales =
              uint64_t(uintptr_t(base + a.paged_dn_scales_off + size_t(in_g) * a.down_expert_scales));
          box->job[job].down_gain =
              a.paged_dn_has_rs ? reinterpret_cast<const float*>(base + a.paged_dn_rs_off)[in_g] : 1.f;
        } else {
          box->job[job].down_payload = 0;
          box->job[job].down_scales = 0;
          box->job[job].down_gain = 1.f;
        }
      } else {
        box->job[job].payload = uint64_t(uintptr_t(a.payload + size_t(e) * a.expert_payload));
        box->job[job].scales =
            uint64_t(uintptr_t(static_cast<const uint8_t*>(a.scales) + size_t(e) * a.expert_scales));
        box->job[job].gain = a.gains ? a.gains[e] : 1.f;
        if (a.up_dtype) {
          box->job[job].up_payload = uint64_t(uintptr_t(a.up_payload + size_t(e) * a.up_expert_payload));
          box->job[job].up_scales =
              uint64_t(uintptr_t(static_cast<const uint8_t*>(a.up_scales) + size_t(e) * a.up_expert_scales));
          box->job[job].up_gain = a.up_gains ? a.up_gains[e] : 1.f;
        } else {
          box->job[job].up_payload = 0;
          box->job[job].up_scales = 0;
          box->job[job].up_gain = 1.f;
        }
        if (a.down_dtype) {
          box->job[job].down_payload = uint64_t(uintptr_t(a.down_payload + size_t(e) * a.down_expert_payload));
          box->job[job].down_scales =
              uint64_t(uintptr_t(static_cast<const uint8_t*>(a.down_scales) + size_t(e) * a.down_expert_scales));
          box->job[job].down_gain = a.down_gains ? a.down_gains[e] : 1.f;
        } else {
          box->job[job].down_payload = 0;
          box->job[job].down_scales = 0;
          box->job[job].down_gain = 1.f;
        }
      }
      box->job[job].rows = s_rows[p];
    }
  }
  if (!take) {
    if (t == 0) a.visit->count = 0;
    return;
  }
  // The round's inputs (8-bit with their groups' scales, or float32), then the visit's shape.
  if (a.xf) {
    const int xv = a.rows * a.K / 4;
    const float4* xs = reinterpret_cast<const float4*>(a.xf);
    float4* xd = reinterpret_cast<float4*>(box->x());
    for (int i = t; i < xv; i += blockDim.x) xd[i] = xs[i];
  } else {
    const int xv = a.rows * a.K / 16, dv = a.rows * (a.K / 32);
    const uint4* xs = reinterpret_cast<const uint4*>(a.q8_a);
    uint4* xd = reinterpret_cast<uint4*>(box->x());
    for (int i = t; i < xv; i += blockDim.x) xd[i] = xs[i];
    float* dd = box->dx();
    for (int i = t; i < dv; i += blockDim.x) dd[i] = a.q8_d[i];
    if (a.down_dtype && a.q8_s) {
      const int sv = a.rows * (a.K / 16);
      float* sd = box->ds();
      for (int i = t; i < sv; i += blockDim.x) sd[i] = a.q8_s[i];
    }
  }
  if (t == 0) {
    box->dtype = a.dtype;
    box->up_dtype = a.up_dtype;
    box->K = a.K;
    box->N = a.N;
    box->jobs = take;
    box->active_rows = a.rows;
    box->work_kind = 0;
    box->down_dtype = a.down_dtype;
    box->down_N = a.down_N;
    box->I = a.I;
    box->situ_beta = a.situ_beta;
    box->situ_linear_beta = a.situ_linear_beta;
    box->gateless = a.gateless;
    box->act_limit = a.act_limit;
  }
  __threadfence_system();  // every thread's writes reach the host before the doorbell
  __syncthreads();
  if (t == 0) {
    const uint32_t gen = hybrid_next_gen(a.visit->gen);
    a.visit->gen = gen;
    a.visit->count = s_offset[take];
    a.visit->jobs = take;
    a.visit->experts += take;
    a.visit->late = 0;
    box->doorbell = gen;
    __threadfence_system();
  }
}

__global__ void k_hybrid_wait(HybridMailbox* box, HybridVisit* visit, unsigned long long wait_ns) {
  if (visit->count == 0) return;
  const uint32_t gen = visit->gen;
  const unsigned long long t0 = global_ns();
  int late = 1;
  unsigned long long waited = 0;
  for (bool first = true;; first = false) {
    const uint32_t ticket = box->ticket;
    if (!first) waited = global_ns() - t0;
    if (ticket == gen) {
      late = 0;
      break;
    }
    if (ticket == (gen | kHybridRefused) || global_ns() - t0 > wait_ns) break;
#if __CUDA_ARCH__ >= 700
    __nanosleep(256);
#endif
  }
  visit->late = late;
  ++visit->handed;
  visit->landed_late += late;
  visit->late_experts += late ? visit->jobs : 0;
  visit->waited_ns += waited;
  // For the CPU's online take: this generation's wait, read as the next visit starts (its doorbell comes after); late,
  // whatever the wait's bound: the CPU's take was too much.
  box->waited_ns = late || waited > kHybridWaitedLate ? kHybridWaitedLate : uint32_t(waited);
  __threadfence_system();
  box->waited_gen = gen;
}
}  // namespace

void hybrid_publish(const HybridPublish& a, cudaStream_t st) {
  const int align = cold_split_block_align(a.dtype);
  const int up_align = a.up_dtype ? cold_split_block_align(a.up_dtype) : align;
  const int down_align = a.down_dtype ? cold_split_block_align(a.down_dtype) : 1;
  if (a.rows < 1 || a.rows > kHybridMaxRows || a.rows * a.top_k > kHybridPublishPairs || align <= 0 || a.K <= 0 ||
      a.K % align || a.K > kColdSplitMaxK || a.K > int(a.box_K) || a.N <= 0 || a.N > int(a.box_N) ||
      (a.up_dtype && (up_align <= 0 || a.K % up_align || a.N % 2 != 0 ||
                      !cold_hybrid_same_inputs(a.dtype, a.up_dtype))) ||
      (a.down_dtype &&
       (!cold_hybrid_whole_pair(a.dtype, a.down_dtype) || a.I <= 0 || a.I > kColdSplitMaxK ||
        (a.gateless ? 1 : 2) * a.I != a.N || down_align <= 0 || a.I % down_align || a.down_N <= 0 ||
        a.down_N > int(a.box_N))) ||
      (a.gateless && !cold_hybrid_gateless(a.dtype, a.up_dtype, a.down_dtype, a.act_limit)) ||
      (cold_split_f32_input(a.dtype) && !a.xf))
    throw std::logic_error("hybrid_publish: a round the mailbox does not take");
  k_hybrid_publish<<<1, kHybridPublishPairs, 0, st>>>(a);
}

void hybrid_wait(HybridMailbox* box, HybridVisit* visit, int wait_us, cudaStream_t st) {
  k_hybrid_wait<<<1, 1, 0, st>>>(box, visit, (unsigned long long)std::max(0, wait_us) * 1000ull);
}

}  // namespace flyx::cuda
