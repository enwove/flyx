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
#include "backends/cuda/kernels/expert_base.cuh"

namespace flyx::cuda {
namespace {

// Where the CPU reads expert e of `m`, whose rows are of K values in the mailbox's type dtype.
__device__ HybridPlanes host_planes(const ExpertMat& m, int dtype, int K, int e) {
  const uint8_t* const codes = m.blk.data ? m.blk.data : reinterpret_cast<const uint8_t*>(m.w);
  const auto p = expert_planes(m.table, e, codes, reinterpret_cast<const uint8_t*>(m.blk.scales), m.rs);
  const size_t row = size_t(p.at) * m.N;
  return {uint64_t(uintptr_t(p.codes + row * cold_row_payload_bytes(dtype, K))),
          uint64_t(uintptr_t(p.scales + row * cold_row_scale_bytes(dtype, K))), p.gain()};
}

// One block.  The candidates are the round's host experts whose gate|up the CPU can read (cpu_ok), each by its first
// pair.  Offer up to kHybridMaxJobs to the split policy, fewest rows first (ties: first in the round), and none
// while the mailbox's last generation is unanswered.  The CPU's pairs leave the GPU's ids (-1)
// and take places in `out` job after job, each job's pairs in round order.
__global__ void __launch_bounds__(kHybridPublishPairs) k_hybrid_publish(HybridPublish a, HybridWork w) {
  __shared__ int s_slot[kHybridPublishPairs], s_rows[kHybridPublishPairs], s_rank[kHybridPublishPairs];
  __shared__ int s_take, s_job_rows[kHybridMaxJobs], s_offset[kHybridMaxJobs + 1];
  const int M = a.rows * a.top_k, t = int(threadIdx.x);
  // One pair per thread. A cache hit needs its id back, not a count of its other routes.
  const int slot = t < M ? a.slots[t] : -1;
  s_slot[t] = slot;
  const bool eligible = unsigned(slot) < unsigned(a.gate_up.n_experts) && a.cpu_ok[slot];
  if (t == 0 && !a.cache_busy) a.visit->timing.start = 0;  // discard an abandoned cache plan
  const int cold_pairs = __syncthreads_count(eligible);
  int first = t, rows = 0, within = 0;
  // Only the priced non-cache split needs the number of distinct hot experts.
  if (eligible || (cold_pairs && t < M && a.split.gpu_read_ns)) {
    for (int q = 0; q < M; ++q)
      if (s_slot[q] == slot) {
        first = min(first, q);
        ++rows;
        within += q < t;
      }
  }
  s_rows[t] = eligible && first == t ? rows : 0;
  const int n = __syncthreads_count(s_rows[t] != 0);
  if (t == 0) {
    // Read the host ticket only if the visit has work for the CPU.
    int take = min(n, kHybridMaxJobs);
    if (take > 0 && (a.box->ticket & ~kHybridRefused) != a.visit->gen) take = 0;
    s_take = take;
  }
  __syncthreads();
  int take = s_take;
  if (!take) {
    if (t < M) a.ids_out[t] = slot;
    if (t == 0) a.visit->count = 0;
    return;
  }
  int rank = -1;
  if (s_rows[t]) {
    rank = 0;
    for (int q = 0; q < M; ++q)
      if (s_rows[q] && (s_rows[q] < rows || (s_rows[q] == rows && q < t))) ++rank;
    if (rank < take)
      s_job_rows[rank] = rows;
    else
      rank = -1;
  }
  s_rank[t] = rank;
  __syncthreads();
  if (a.split.gpu_read_ns) {
    const int distinct = __syncthreads_count(t < M && first == t);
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
  const int job = s_rank[first];
  if (t < M) a.ids_out[t] = job >= 0 ? -1 : slot;
  if (job >= 0) {
    const int p = t;
    const int q = s_offset[job] + within;
    a.visit->pair[q] = p;
    a.visit->slot[q] = s_slot[p];
    box->job[job].x_rows[within] = p / a.top_k;
    box->job[job].out_rows[within] = q;
    if (first == p) {
      const int e = s_slot[p];
      box->job[job].gate_up = host_planes(a.gate_up, w.dtype, w.K, e);
      box->job[job].up = w.up_dtype ? host_planes(a.up, w.up_dtype, w.K, e) : HybridPlanes{};
      box->job[job].down = w.down_dtype ? host_planes(a.down, w.down_dtype, w.I, e) : HybridPlanes{};
      box->job[job].rows = s_rows[p];
    }
  }
  if (!take) {
    if (t == 0) a.visit->count = 0;
    return;
  }
  // The round's inputs (8-bit with their groups' scales, or float32), then the visit's shape.
  if (a.in.x) {
    const int xv = a.rows * w.K / 4;
    const float4* xs = reinterpret_cast<const float4*>(a.in.x);
    float4* xd = reinterpret_cast<float4*>(box->x());
    for (int i = t; i < xv; i += blockDim.x) xd[i] = xs[i];
  } else {
    const int xv = a.rows * w.K / 16, dv = a.rows * (w.K / 32);
    const uint4* xs = reinterpret_cast<const uint4*>(a.in.q8_a);
    uint4* xd = reinterpret_cast<uint4*>(box->x());
    for (int i = t; i < xv; i += blockDim.x) xd[i] = xs[i];
    float* dd = box->dx();
    for (int i = t; i < dv; i += blockDim.x) dd[i] = a.in.q8_d[i];
    if (a.in.q8_s) {
      const int sv = a.rows * (w.K / 16);
      float* sd = box->ds();
      for (int i = t; i < sv; i += blockDim.x) sd[i] = a.in.q8_s[i];
    }
  }
  if (t == 0) {
    // The CPU can still be reading these host places after a timeout. A later visit of
    // this layer (even by another sequence) must not recycle them until the CPU replies.
    box->cache_busy = a.cache_busy;
    if (a.cache_busy) *a.cache_busy = 1;
    static_cast<HybridWork&>(*box) = w;
    box->jobs = take;
    box->active_rows = a.rows;
    box->work_kind = 0;
  }
  __threadfence_system();  // every thread's writes reach the host before the doorbell
  __syncthreads();
  if (t == 0) {
    const uint32_t gen = hybrid_next_gen(a.visit->gen);
    a.visit->gen = gen;
    a.visit->count = s_offset[take];
    a.visit->cache_jobs = a.cache_busy ? take : 0;
    a.visit->late = 0;
    box->doorbell = gen;
    __threadfence_system();
  }
}

__global__ void k_hybrid_wait(HybridMailbox* box, HybridVisit* visit, unsigned long long wait_ns) {
  if (visit->count == 0) {
    if (visit->timing.start) visit->timing.finish(global_ns(), 0, false);
    return;
  }
  const uint32_t gen = visit->gen;
  const unsigned long long t0 = global_ns();
  int late = 1;
  bool refused = false;
  unsigned long long waited = 0;
  for (bool first = true;; first = false) {
    const uint32_t ticket = box->ticket;
    if (!first) waited = global_ns() - t0;
    if (ticket == gen) {
      late = 0;
      break;
    }
    refused = ticket == (gen | kHybridRefused);
    if (refused || global_ns() - t0 > wait_ns) break;
#if __CUDA_ARCH__ >= 700
    __nanosleep(256);
#endif
  }
  visit->late = late;
  if (visit->timing.start) visit->timing.finish(global_ns(), visit->cache_jobs, late != 0);
  ++visit->handed;
  visit->landed_late += late;
  if (visit->cache_jobs) {
    ++visit->cache.visits;
    visit->cache.experts += visit->cache_jobs;
    visit->cache.late_experts += late ? visit->cache_jobs : 0;
    visit->cache.waited_ns += waited;
    if (refused) {
      ++visit->cache.refusals;
      visit->cache.refusal_wait_ns += waited;
    } else if (late) {
      ++visit->cache.timeouts;
      visit->cache.timeout_wait_ns += waited;
    }
  }
}
}  // namespace

void hybrid_publish(HybridPublish a, cudaStream_t st) {
  HybridWork w;
  w.dtype = hybrid_dtype(a.gate_up), w.K = a.K, w.N = a.gate_up.N;
  if (a.up.n_experts) w.up_dtype = hybrid_dtype(a.up), w.N *= 2;
  w.gateless = a.act.kind == FLYX_MOE_RELU2, w.act_limit = moe_relu2_limit(a.act);
  w.situ_beta = moe_situ_beta(a.act), w.situ_linear_beta = moe_situ_linear_beta(a.act);
  const bool f32 = cold_split_f32_input(w.dtype);
  // The sums are for a late visit, whose gate|up the GPU computes from the mailbox's rows (the CPU adds up its own).
  bool sums = false;
  if (a.down.n_experts) {
    w.down_dtype = hybrid_dtype(a.down), w.down_N = a.down.N, w.I = w.gateless ? w.N : w.N / 2;
    sums = !f32 && (moe_q8_mins(a.gate_up) || (a.up.n_experts && moe_q8_mins(a.up)));
  }
  a.in = f32 ? HybridRows{a.in.x} : HybridRows{nullptr, a.in.q8_a, a.in.q8_d, sums ? a.in.q8_s : nullptr};
  if (a.rows < 1 || a.rows > kHybridMaxRows || a.rows * a.top_k > kHybridPublishPairs ||
      !(f32 ? a.in.x != nullptr : a.in.q8_a && a.in.q8_d && (a.in.q8_s || !sums)) ||
      (w.down_dtype && !w.gateless && !moe_act_base(a.act)) || !hybrid_work_fits(w, a.box->K_max, a.box->N_max))
    throw std::logic_error("hybrid_publish: a round the mailbox does not take");
  for (ExpertMat* m : {&a.gate_up, &a.up, &a.down}) *m = nvfp4_q8_view(*m);
  k_hybrid_publish<<<1, kHybridPublishPairs, 0, st>>>(a, w);
}

void hybrid_wait(HybridMailbox* box, HybridVisit* visit, int wait_us, cudaStream_t st) {
  k_hybrid_wait<<<1, 1, 0, st>>>(box, visit, (unsigned long long)std::max(0, wait_us) * 1000ull);
}

}  // namespace flyx::cuda
