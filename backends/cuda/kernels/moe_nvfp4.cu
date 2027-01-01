// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Sparse MoE experts of NVFP4 weights on the tensor cores: bf16 inputs (mma_bf16 m16n8k16, exact e2m1 * e4m3 in bf16;
// every architecture) in rounds and prompt passes, and which passes take NVFP4 inputs on sm_120a (moe_w4a4.cu).  A
// row's bits are the same in any number of rows: one fixed MMA span per K.  With moe_nvfp4_rounds=q8 rounds and passes
// of 16 rows or fewer take the GGML blocks' 8-bit tile instead (moe.cu's nvfp4_q8_view).
#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/expert_base.cuh"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/fp4_lane.cuh"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_act.cuh"
#include "backends/cuda/kernels/moe_internal.h"
#include "backends/cuda/kernels/moe_prefill_fast.cuh"

namespace flyx::cuda {

namespace {

// A warp's lanes on 8 NT outputs from n_base on (zeros from N_work on) of an expert's projection, its rows from row0
// on.
template <int SPAN, int NT>
__device__ __forceinline__ Fp4Lane<SPAN, NT> expert_lane(const ExpertPlanes<uint8_t>& p, int row0, int n_base,
                                                         int N_work, int N_exp, int K, int lane) {
  const size_t first = size_t(p.at) * N_exp;
  return {p.codes + first * (K >> 1), p.scales + first * (K >> 4), K, lane & 3, [&](int i, bool& held) {
            const int col = n_base + i * 8 + (lane >> 2);
            held = col < N_work;
            return row0 + col;
          }};
}

// ---- Tensor Core NVFP4 MoE (mma_bf16 m16n8k16, exact e2m1 * e4m3 in bf16) -----------------
// Unified bit-identical math across R=1 (DIRECT_R1), R=2..16, and R=256 (compacted 16-row tasks).  MACT: the fused
// activation mact's (moe_act_val: gpt-oss's instances), mact at the end where the other instances read
// none.
template <int SPAN, bool FUSE_ACT, bool IS_DOWN, bool DIRECT_R1, int NW, int NT, bool MACT = false,
          bool GROUPED = false>
__global__ void __launch_bounds__(32 * NW)
    k_moe_nvfp4_mma(const float* x, int ldx, const bf16* bf16_a, const uint8_t* __restrict__ Q,
                    const uint8_t* __restrict__ S, const float* __restrict__ RS, int N_exp, int I_or_H, int K,
                    const int* eidx, const MoeTask* tasks, const int* n_tasks, const int* pairs, int top_k,
                    float situ_beta, float situ_linear_beta, float* __restrict__ out, int ld_out,
                    const float* ew = nullptr, int* counts = nullptr, float* __restrict__ final_out = nullptr,
                    int accumulate = 0, MoeAct mact = {}, ExpertGroupTable gt = {}, ExpertGroupTable gt_up = {}) {
  pdl_trigger();
  pdl_wait();  // x or bf16_a, the experts and the tasks: the kernels before
  static constexpr int VPL = SPAN / 4, BW = VPL / 2;
  static constexpr int THREADS = 32 * NW;
  static constexpr int SM_ROWS = DIRECT_R1 ? 1 : 16;
  static_assert(!DIRECT_R1 || !IS_DOWN || NW * 8 * NT == 32, "DIRECT_R1 fused down combine expects 32 cols/CTA");
  static_assert(!MACT || (FUSE_ACT && !IS_DOWN));

  int e, nb;
  int r1_pid = 0, r1_rid = 0;
  __shared__ alignas(16) bf16 sm_x[2][SM_ROWS][SPAN];
  __shared__ int s_pids[SM_ROWS];
  __shared__ int s_rids[SM_ROWS];
  __shared__ ExpertPlanes<uint8_t> s_gate, s_up;  // (GROUPED)

  if constexpr (DIRECT_R1) {
    e = eidx[blockIdx.y];
    if (e < 0) return;  // a pair handed to the CPU (hybrid_publish): no expert of these planes
    nb = 1;
    r1_pid = int(blockIdx.y);
    r1_rid = IS_DOWN ? int(blockIdx.y) : 0;
  } else {
    const int tid_y = int(blockIdx.y);
    if (tid_y >= *n_tasks) return;
    const MoeTask tk = tasks[tid_y];
    e = tk.expert;
    nb = tk.nb;
    if (int(threadIdx.x) < nb) {
      const int pid = pairs[tk.p0 + int(threadIdx.x)];
      s_pids[threadIdx.x] = pid;
      s_rids[threadIdx.x] = IS_DOWN ? pid : (pid / top_k);
    }
  }
  ExpertPlanes<uint8_t> gate{Q, S, RS, e}, up{};  // up.codes null: the up rows follow the gate's
  if constexpr (GROUPED) {
    if (threadIdx.x == 0) {
      s_gate = expert_planes(gt, e, Q, S, RS);
      if constexpr (FUSE_ACT) s_up = expert_up_planes(gt, gt_up, e, s_gate);
    }
  }
  if constexpr (GROUPED || !DIRECT_R1) __syncthreads();

  if constexpr (GROUPED) {
    gate = s_gate;
    if constexpr (FUSE_ACT) up = s_up;
  }

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const int n_base = (int(blockIdx.x) * NW + warp) * 8 * NT;
  const int spans = K / SPAN;
  const float rs = gate.gain(), rs_u = up.codes ? up.gain() : rs;

  using Lane = Fp4Lane<SPAN, NT>;
  const Lane gate_rows = expert_lane<SPAN, NT>(gate, 0, n_base, N_work, N_exp, K, lane);
  [[maybe_unused]] const Lane up_rows = up.codes ? expert_lane<SPAN, NT>(up, 0, n_base, N_work, N_exp, K, lane)
                                                 : expert_lane<SPAN, NT>(gate, I_or_H, n_base, N_work, N_exp, K, lane);
  float acc0[NT][4], acc1[FUSE_ACT ? NT : 1][4];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    acc0[i][0] = acc0[i][1] = acc0[i][2] = acc0[i][3] = 0.f;
    if constexpr (FUSE_ACT) acc1[i][0] = acc1[i][1] = acc1[i][2] = acc1[i][3] = 0.f;
  }

  const bool x_aligned4 = !bf16_a && (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  auto stage = [&](int buf, int k) {
    if constexpr (!DIRECT_R1) {
      if (bf16_a) {
        constexpr int chunks = SPAN / 8;  // 16 bytes = 8 bf16 values
        for (int idx = threadIdx.x; idx < nb * chunks; idx += THREADS) {
          const int b = idx / chunks;
          const int c = idx - b * chunks;
          cp_async16(&sm_x[buf][b][8 * c], bf16_a + size_t(s_rids[b]) * K + k + 8 * c);
        }
        cp_async_commit();
      } else if (x_aligned4) {
        constexpr int chunks4 = SPAN / 4;  // 4 floats -> 4 bf16 (8 bytes), bit-identical to __float2bfloat16_rn
        for (int idx = threadIdx.x; idx < nb * chunks4; idx += THREADS) {
          const int b = idx / chunks4;
          const int c = idx - b * chunks4;
          const float4 v = *reinterpret_cast<const float4*>(x + size_t(s_rids[b]) * ldx + k + 4 * c);
          const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
          const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
          *reinterpret_cast<uint2*>(&sm_x[buf][b][4 * c]) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
      } else {
        for (int idx = threadIdx.x; idx < nb * SPAN; idx += THREADS) {
          const int b = idx / SPAN;
          const int j = idx - b * SPAN;
          sm_x[buf][b][j] = __float2bfloat16_rn(x[size_t(s_rids[b]) * ldx + k + j]);
        }
      }
    }
  };

  // Decode one fp4x8 word (4 bf16x2 regs) at a time and feed two mma_bf16 steps immediately:
  // keeps exact K-accumulation order (0.00e+00 vs R=1/R=256/serial) while slashing registers from ~89 to ~56.
  // The scale before its two words: Lane::decode, which reads the codes first, was up to 19% slower on the same
  // registers at 2-16 rows (RTX 5070 Ti, cuda_bench moe NVFP4).
  // A span's weights and scales, loaded one span ahead of their products (the next span's loads are in flight while
  // this span's mma run: twice the bytes in flight a warp, the same products in the same order).
  auto mma_half = [&](const typename Lane::Span& w, const uint32_t* av, const uint32_t* bv, float (*acc)[4]) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
      for (int b = 0; b < VPL / 16; ++b) {
        const __nv_bfloat162 scale = Lane::scale(w, i, b);
#pragma unroll
        for (int q = 2 * b; q < 2 * b + 2; ++q) {
          uint32_t bw[4];
          fp4x8_to_bf16(w.codes[i][q], bw);
#pragma unroll
          for (int e = 0; e < 4; ++e) bw[e] = bf16x2_mul(bw[e], scale);
#pragma unroll
          for (int j = 0; j < 4; j += 2) {
            const int at = 4 * q + j;
            const uint32_t a[4] = {av[at], DIRECT_R1 ? 0u : bv[at], av[at + 1], DIRECT_R1 ? 0u : bv[at + 1]};
            mma_bf16(acc[i], a, bw + j);
          }
        }
      }
    }
  };

  const bool ra = g < nb, rb = !DIRECT_R1 && ((g + 8) < nb);
  const bool works = n_base < N_work;
  // One row (DIRECT_R1) loads a span ahead; more rows keep a span's loads beside its products (ahead measured 1-2%
  // slower on 3-7 row rounds there: the registers, where the rows already keep a warp's loads busy).
  constexpr bool kAhead = DIRECT_R1;
  // One row loads two spans ahead (a0/a1 hold span s + 1 while span s + 2 loads): one row's 4-5 warps an SM keep too
  // few bytes in flight with one (RTX 5090 Inkling-2-Mini decode +1.1% over one ahead).
  constexpr bool kAhead2 = DIRECT_R1;
  typename Lane::Span w0, w1;  // w1 unused (and dead) unless FUSE_ACT
  typename Lane::Span a0, a1;  // span s + 1 (kAhead2)
  if (kAhead && works) {
    gate_rows.load(0, w0);
    if constexpr (FUSE_ACT) up_rows.load(0, w1);
    if constexpr (kAhead2) {
      if (spans > 1) {
        gate_rows.load(SPAN, a0);
        if constexpr (FUSE_ACT) up_rows.load(SPAN, a1);
      }
    }
  }
  if constexpr (!DIRECT_R1) stage(0, 0);
  for (int s_idx = 0; s_idx < spans; ++s_idx) {
    if constexpr (!DIRECT_R1) {
      if (bf16_a) cp_async_wait<0>();
      __syncthreads();
      if (s_idx + 1 < spans) stage((s_idx + 1) & 1, (s_idx + 1) * SPAN);
    }
    if (n_base < N_work) {
      uint32_t av[BW];
      uint32_t bv[DIRECT_R1 ? 1 : BW];
      if constexpr (DIRECT_R1) {
        // Direct L1/L2 load for the 4 active lanes (g == 0): zero shared memory and zero barriers in the K loop.
        if (ra) {
          if (bf16_a) {
            const bf16* bp = bf16_a + size_t(r1_rid) * K + s_idx * SPAN + VPL * t4;
#pragma unroll
            for (int q = 0; q < VPL / 8; ++q) {
              const uint4 va = reinterpret_cast<const uint4*>(bp)[q];
              av[4 * q] = va.x, av[4 * q + 1] = va.y, av[4 * q + 2] = va.z, av[4 * q + 3] = va.w;
            }
          } else {
            const float* xp = x + size_t(r1_rid) * ldx + s_idx * SPAN + VPL * t4;
            if (x_aligned4) {
#pragma unroll
              for (int q = 0; q < VPL / 4; ++q) {
                const float4 v = reinterpret_cast<const float4*>(xp)[q];
                const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
                const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
                av[2 * q] = *reinterpret_cast<const uint32_t*>(&lo);
                av[2 * q + 1] = *reinterpret_cast<const uint32_t*>(&hi);
              }
            } else {
#pragma unroll
              for (int q = 0; q < VPL / 2; ++q) {
                const __nv_bfloat162 p = __floats2bfloat162_rn(xp[2 * q], xp[2 * q + 1]);
                av[q] = *reinterpret_cast<const uint32_t*>(&p);
              }
            }
          }
        } else {
#pragma unroll
          for (int q = 0; q < BW; ++q) av[q] = 0u;
        }
      } else {
        const int buf = s_idx & 1;
        const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int q = 0; q < VPL / 8; ++q) {
          const uint4 va = ra ? *reinterpret_cast<const uint4*>(&sm_x[buf][g][VPL * t4 + 8 * q]) : z;
          av[4 * q] = va.x, av[4 * q + 1] = va.y, av[4 * q + 2] = va.z, av[4 * q + 3] = va.w;
          const uint4 vb = rb ? *reinterpret_cast<const uint4*>(&sm_x[buf][g + 8][VPL * t4 + 8 * q]) : z;
          bv[4 * q] = vb.x, bv[4 * q + 1] = vb.y, bv[4 * q + 2] = vb.z, bv[4 * q + 3] = vb.w;
        }
      }
      typename Lane::Span n0, n1;
      const int ahead = kAhead2 ? 2 : 1;
      const bool more = kAhead && s_idx + ahead < spans;
      if (!kAhead) {
        gate_rows.load(s_idx * SPAN, w0);
        if constexpr (FUSE_ACT) up_rows.load(s_idx * SPAN, w1);
      }
      if (more) {
        const int kn = (s_idx + ahead) * SPAN;
        gate_rows.load(kn, n0);
        if constexpr (FUSE_ACT) up_rows.load(kn, n1);
      }
      mma_half(w0, av, bv, acc0);
      if constexpr (FUSE_ACT) mma_half(w1, av, bv, acc1);
      if constexpr (kAhead2) {
        w0 = a0;
        if constexpr (FUSE_ACT) w1 = a1;
        if (more) {
          a0 = n0;
          if constexpr (FUSE_ACT) a1 = n1;
        }
      } else if (more) {
        w0 = n0;
        if constexpr (FUSE_ACT) w1 = n1;
      }
    }
  }

  if (n_base < N_work) {
#pragma unroll
    for (int e_row = 0; e_row < (DIRECT_R1 ? 2 : 4); e_row += 2) {
      const int b = g + (e_row >> 1) * 8;
      if (b >= nb) continue;
      const size_t out_row = size_t(DIRECT_R1 ? r1_pid : s_pids[b]) * ld_out;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int col = n_base + i * 8 + 2 * t4 + j;
          if (col < N_work) {
            const float gv = acc0[i][e_row + j] * rs;
            if constexpr (FUSE_ACT) {
              const float uv = acc1[i][e_row + j] * rs_u;
              // moe_act_val and situ_val apart: moe_act_of's reference to the unread mact reorders two instructions
              // of sm_100's and sm_120's <SPAN, true, false, true, 2, 1>
              if constexpr (MACT) out[out_row + col] = moe_act_val(mact, gv, uv, e, col, I_or_H);
              else out[out_row + col] = situ_val(gv, uv, situ_beta, situ_linear_beta);
            } else {
              out[out_row + col] = gv;
            }
          }
        }
      }
    }
  }

  // Optional deterministic last-block combine for DIRECT_R1 down projection: reduces the top_k expert partials in
  // fixed k = 0..top_k-1 order through L2 (__ldcg), bit-identical to k_moe_weighted_sum without a second launch.
  if constexpr (DIRECT_R1 && IS_DOWN) {
    if (counts) {
      __threadfence();
      __syncthreads();
      __shared__ int finish;
      if (threadIdx.x == 0) {
        int* c = counts + blockIdx.x;
        finish = atomicAdd(c, 1) == top_k - 1;
        if (finish) {
          __threadfence();
          *c = 0;
        }
      }
      __syncthreads();
      if (finish && warp == 0) {
        const int col = int(blockIdx.x) * (NW * 8 * NT) + lane;
        if (col < N_exp) {
          float total = 0.f;
          for (int k = 0; k < top_k; ++k) total = __fmaf_rn(ew[k], __ldcg(out + size_t(k) * ld_out + col), total);
          float* dst = final_out + col;
          *dst = accumulate ? (*dst + total) : total;
        }
      }
    }
  }
}

// ---- NVFP4 MoE prompt passes, 64 rows a task (mma_bf16 m16n8k16, every architecture) -------------------------
// k_moe_nvfp4_mma's 16-row tasks read every expert's weights (and decode them, e2m1 * e4m3 into bf16) once a 16 rows
// of the pass: a 17K-row Qwen4-35B-A3B pass's ~530 pairs an expert ~34 times.  Here a task is up to 16 MT rows of one
// expert: warp w takes columns NT 8 wide as there, and the span's decoded weights feed MT row tiles of the staged rows
// (bf16, padded rows: the A fragments' 16-byte loads 4 wavefronts a warp), so a weight is read and decoded once a
// task.  Each (row, column) sum takes the same A and B fragments in the same K order as k_moe_nvfp4_mma (lane t4's
// VPL values of a span, word q's two k16 steps after one another, spans in order), and a row's mma sums do not depend
// on the other rows of its tile: the 16-row kernel's bits, whatever the task's rows (cuda_op_test checks).  The rows
// stage through a double buffer by cp.async (k_moe_stage_bf16's rows); the weights of span s + 1 load while span s's
// products run.  Row tiles past the task's rows are skipped (the rows a task holds are uniform over the block).
template <int SPAN, bool FUSE_ACT, bool IS_DOWN, int NW, int NT, int MT, bool MACT = false, bool GROUPED = false>
__global__ void __launch_bounds__(32 * NW)
    k_moe_nvfp4_mma_wide(const bf16* bf16_a, const uint8_t* __restrict__ Q, const uint8_t* __restrict__ S,
                         const float* __restrict__ RS, int N_exp, int I_or_H, int K, const MoeTask* tasks,
                         const int* n_tasks, const int* pairs, int top_k, float situ_beta, float situ_linear_beta,
                         float* __restrict__ out, int ld_out, MoeAct mact = {}, ExpertGroupTable gt = {},
                         ExpertGroupTable gt_up = {}) {
  pdl_trigger();
  pdl_wait();  // the staged rows, the experts and the tasks: the kernels before
  static constexpr int VPL = SPAN / 4, WORDS = VPL / 8;
  static constexpr int THREADS = 32 * NW, ROWS = 16 * MT, PITCH = SPAN + 8;
  static_assert(ROWS <= THREADS && !(MACT && (!FUSE_ACT || IS_DOWN)));
  __shared__ alignas(16) bf16 sm_x[2][ROWS][PITCH];
  __shared__ int s_pids[ROWS];
  __shared__ int s_rids[ROWS];
  __shared__ ExpertPlanes<uint8_t> s_gate, s_up;  // (GROUPED)

  if (int(blockIdx.y) >= *n_tasks) return;
  const MoeTask tk = tasks[blockIdx.y];
  const int e = tk.expert, nb = tk.nb;
  if (int(threadIdx.x) < nb) {
    const int pid = pairs[tk.p0 + int(threadIdx.x)];
    s_pids[threadIdx.x] = pid;
    s_rids[threadIdx.x] = IS_DOWN ? pid : (pid / top_k);
  }
  ExpertPlanes<uint8_t> gate{Q, S, RS, e}, up{};  // up.codes null: the up rows follow the gate's
  if constexpr (GROUPED) {
    if (threadIdx.x == 0) {
      s_gate = expert_planes(gt, e, Q, S, RS);
      if constexpr (FUSE_ACT) s_up = expert_up_planes(gt, gt_up, e, s_gate);
    }
  }
  __syncthreads();
  if constexpr (GROUPED) {
    gate = s_gate;
    if constexpr (FUSE_ACT) up = s_up;
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const int n_base = (int(blockIdx.x) * NW + warp) * 8 * NT;
  const int spans = K / SPAN;
  const float rs = gate.gain(), rs_u = up.codes ? up.gain() : rs;
  const bool works = n_base < N_work;
  const int tiles = (nb + 15) >> 4;  // row tiles holding rows (uniform)

  using Lane = Fp4Lane<SPAN, NT>;
  const Lane gate_rows = expert_lane<SPAN, NT>(gate, 0, n_base, N_work, N_exp, K, lane);
  [[maybe_unused]] const Lane up_rows = up.codes ? expert_lane<SPAN, NT>(up, 0, n_base, N_work, N_exp, K, lane)
                                                 : expert_lane<SPAN, NT>(gate, I_or_H, n_base, N_work, N_exp, K, lane);
  float acc0[MT][NT][4], acc1[MT][FUSE_ACT ? NT : 1][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      acc0[m][i][0] = acc0[m][i][1] = acc0[m][i][2] = acc0[m][i][3] = 0.f;
      if constexpr (FUSE_ACT) acc1[m][i][0] = acc1[m][i][1] = acc1[m][i][2] = acc1[m][i][3] = 0.f;
    }

  // Rows past nb are never read (their fragments are zeros, as k_moe_nvfp4_mma's).
  auto stage = [&](int buf, int k) {
    constexpr int chunks = SPAN / 8;  // 16 bytes = 8 bf16 values
    for (int idx = threadIdx.x; idx < nb * chunks; idx += THREADS) {
      const int b = idx / chunks, c = idx - b * chunks;
      cp_async16(&sm_x[buf][b][8 * c], bf16_a + size_t(s_rids[b]) * K + k + 8 * c);
    }
    cp_async_commit();
  };
  // Word q of the span: its decoded weights (k_moe_nvfp4_mma's), then every row tile's two k16 steps on them.
  auto mma_span = [&](const typename Lane::Span& w, const typename Lane::Span& w1, int buf) {
#pragma unroll
    for (int q = 0; q < WORDS; ++q) {
      uint32_t bw[NT][4], bu[FUSE_ACT ? NT : 1][4];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        Lane::template decode<1>(w, i, q, bw[i]);
        if constexpr (FUSE_ACT) Lane::template decode<1>(w1, i, q, bu[i]);
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (m >= tiles) break;
        const int ra = 16 * m + g, rb = ra + 8;
        const uint4 z = make_uint4(0, 0, 0, 0);
        const uint4 va = ra < nb ? *reinterpret_cast<const uint4*>(&sm_x[buf][ra][VPL * t4 + 8 * q]) : z;
        const uint4 vb = rb < nb ? *reinterpret_cast<const uint4*>(&sm_x[buf][rb][VPL * t4 + 8 * q]) : z;
        const uint32_t a0[4] = {va.x, vb.x, va.y, vb.y}, a1[4] = {va.z, vb.z, va.w, vb.w};
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint32_t b0[2] = {bw[i][0], bw[i][1]}, b1[2] = {bw[i][2], bw[i][3]};
          mma_bf16(acc0[m][i], a0, b0);
          mma_bf16(acc0[m][i], a1, b1);
          if constexpr (FUSE_ACT) {
            const uint32_t c0[2] = {bu[i][0], bu[i][1]}, c1[2] = {bu[i][2], bu[i][3]};
            mma_bf16(acc1[m][i], a0, c0);
            mma_bf16(acc1[m][i], a1, c1);
          }
        }
      }
    }
  };

  typename Lane::Span w0, w1;  // span s (w1: FUSE_ACT's up rows)
  if (works) {
    gate_rows.load(0, w0);
    if constexpr (FUSE_ACT) up_rows.load(0, w1);
  }
  stage(0, 0);
  for (int s_idx = 0; s_idx < spans; ++s_idx) {
    cp_async_wait<0>();
    __syncthreads();  // span s's rows landed; buffer (s + 1) & 1 free (read at s - 1)
    if (s_idx + 1 < spans) stage((s_idx + 1) & 1, (s_idx + 1) * SPAN);
    if (works) {
      typename Lane::Span n0, n1;
      const bool more = s_idx + 1 < spans;
      if (more) {
        gate_rows.load((s_idx + 1) * SPAN, n0);
        if constexpr (FUSE_ACT) up_rows.load((s_idx + 1) * SPAN, n1);
      }
      mma_span(w0, w1, s_idx & 1);
      if (more) {
        w0 = n0;
        if constexpr (FUSE_ACT) w1 = n1;
      }
    }
  }

  if (!works) return;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    if (m >= tiles) break;
#pragma unroll
    for (int e_row = 0; e_row < 4; e_row += 2) {
      const int b = 16 * m + g + (e_row >> 1) * 8;
      if (b >= nb) continue;
      float* orow = out + size_t(s_pids[b]) * ld_out;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int col = n_base + i * 8 + 2 * t4;
        if constexpr (FUSE_ACT) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            if (col + j >= N_work) continue;  // moe_act_val reads the column's biases
            const float gv = acc0[m][i][e_row + j] * rs, uv = acc1[m][i][e_row + j] * rs_u;
            if constexpr (MACT) orow[col + j] = moe_act_val(mact, gv, uv, e, col + j, I_or_H);
            else orow[col + j] = situ_val(gv, uv, situ_beta, situ_linear_beta);
          }
        } else {  // a lane's two adjacent columns in one 8-byte store where it can (down: 1-2% faster)
          const float v0 = acc0[m][i][e_row] * rs, v1 = acc0[m][i][e_row + 1] * rs;
          float* dst = orow + col;
          if (col + 1 < N_work && (reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
          } else {
            if (col < N_work) dst[0] = v0;
            if (col + 1 < N_work) dst[1] = v1;
          }
        }
      }
    }
  }
}

}  // namespace

// The rounds' arithmetic contracts (moe_nvfp4_rounds_kind): the tensor-core path (bf16 inputs, MMA) at every width, or
// with moe_nvfp4_rounds=q8 the GGML blocks' 8-bit tile in rounds and in the prompt passes of 16 rows or fewer that
// compute as rounds; longer prompt passes keep the tensor cores.

// ---- NVFP4 experts in prompt passes of more than 16 rows (option moe_nvfp4) --------------------------------------
// The 16-row kernel's sums do not depend on which rows share a task, so a prompt pass may group as many rows at once as
// the scratch holds (MoeScratch::group_rows, and stage_elems for their bf16 rows: a whole pass, state.cpp) instead of
// 256 at a time, where every 256 rows re-read every expert (some 16 rows an expert on Inkling-2-Mini): option
// moe_nvfp4=1, the same bits; 0 keeps the 256-row chunks.  2: NVFP4 inputs on sm_120a's FP4 tensor cores
// (moe_w4a4.cu) where they run, else as 1.

// Whether a call of `rows` rows is a prompt pass's that moe_nvfp4 1 or 2 groups: a pass (Launch::pass_rows where the
// caller names it, as a call of a pass's pairs as rows does, else the call's rows) of more than FLYX_MAX_ROWS rows,
// not a round's (Launch::round_rows).
bool nvfp4_prompt(const Launch& L, int rows) {
  const int pass = L.pass_rows > 0 ? L.pass_rows : rows;
  return !L.round_rows && pass > FLYX_MAX_ROWS && opts(L).moe_nvfp4 >= 1;
}

// The rows a group of the scratch takes: as many as its pairs, tasks and down_buf hold.
int nvfp4_group_rows(const MoeScratch* sc, int top_k) {
  const int rows = sc->group_rows > 0 ? sc->group_rows : sc->chunk_rows;
  return std::max(1, rows * sc->max_top_k / std::max(1, top_k));
}

// Whether a group of `a_rows` input rows of K takes NVFP4 inputs (moe_w4a4): option moe_nvfp4=2 where the build and
// device have the FP4 tensor cores, a K its quantizers take (K % 64, up to kMoeA4MaxK) and the scratch's room for the
// rows' planes; else bf16 inputs.  A gate|up GEMM takes K % 128 alone, its activation fused or not (kA4GateSpan; its
// caller's a4_ok): the fused kernel's stages.
constexpr int kA4GateSpan = 128;
bool nvfp4_a4_take(const Launch& L, int a_rows, int K, const MoeScratch* sc, int terms) {
  return opts(L).moe_nvfp4 == 2 && K > 0 && K % 64 == 0 && K <= kMoeA4MaxK && sc->a4 &&
         moe_a4_fast_bytes(a_rows, K, terms) <= sc->a4_bytes && moe_w4a4_supported();
}

namespace {

// Whether a prompt pass's chunk of rc of its `rows` rows takes k_moe_nvfp4_mma_wide (kMoeNvfp4WideRows-row tasks,
// option moe_nvfp4_tile): a pass that moe_nvfp4 1 or 2 groups with its rows staged in bf16 (bf_a), whose routed pairs
// fill a task an expert on average (rc * top_k >= kMoeNvfp4WideRows * experts).  Fewer, and the tasks are the 16-row
// kernel's (an expert's few pairs one task either way) on fewer, wider blocks: slower.  The same bits as the 16-row
// tasks either way.
constexpr int kMoeNvfp4WideRows = 64;
// Its warps' columns, 8 NT a warp: gate and up together (kWideNtAct), one projection (kWideNt).
constexpr int kWideNtAct = 2, kWideNt = 4;
bool nvfp4_wide_takes(const Launch& L, int rows, int rc, int top_k, int experts, const bf16* bf_a) {
  return bf_a && rc > FLYX_MAX_ROWS && nvfp4_prompt(L, rows) && opts(L).moe_nvfp4_tile == kMoeNvfp4WideRows &&
         size_t(rc) * size_t(top_k) >= size_t(kMoeNvfp4WideRows) * size_t(experts);
}

// The rows a chunk of a call takes: the scratch's 256-row chunks, or in a prompt pass that moe_nvfp4 groups the
// scratch's group, as many as the planes (NVFP4 inputs) or the staged bf16 rows (`row_values` each) hold.
int nvfp4_chunk_rows(const Launch& L, int rows, int n_experts, int top_k, int K, size_t row_values,
                     const MoeScratch* sc, bool a4_ok, bool* a4, int terms = kMoeA4Terms) {
  *a4 = false;
  const int chunk = std::max(1, sc->chunk_rows);
  if (!nvfp4_prompt(L, rows)) return chunk;
  const int group = std::min(rows, nvfp4_group_rows(sc, top_k));
  const int a4_group = std::min(group, moe_grid_rows(n_experts, top_k, kMoeA4Rows));
  if (a4_ok && nvfp4_a4_take(L, a4_group * int(row_values / size_t(K)), K, sc, terms)) {
    *a4 = true;
    return a4_group;
  }
  const int mma_group = std::min(group, moe_grid_rows(n_experts, top_k, 16));
  const size_t staged = sc->bf16_a && row_values ? sc->stage_elems / row_values : 0;
  return std::max(chunk, std::min(mma_group, int(std::min<size_t>(staged, size_t(INT_MAX)))));
}

template <int SPAN>
int launch_nvfp4_gu(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                    const MoeAct& mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                    int first, MoeStaged* staged, ExpertGroupTable gt, ExpertGroupTable gt_up, int grouped_in,
                        int terms, bool act16) {
  cudaStream_t st = L.st;
  const int N_work = fuse_act ? I : W.N;
  // A fused activation its two betas do not say (moe.cuh moe_act_base: gpt-oss's clamped SwiGLU and biases): the
  // kernels' instances of their own (MACT); the others read the betas.
  // fused(run): run(std::bool_constant<MACT>).
  const bool own = fuse_act && !moe_act_base(mact);
  // Gateless experts' up alone, relu^2 fused: on the W4A4 path with bf16 activations (act16) and nowhere else
  const bool relu2 = fuse_act && mact.kind == FLYX_MOE_RELU2;
  if (relu2 && (!act16 || W.N != I)) throw std::logic_error("launch_nvfp4_gu: gateless experts fused off act16");
  const float situ_beta = moe_situ_beta(mact), situ_linear_beta = moe_situ_linear_beta(mact);
  auto fused = [&](auto&& run) {
    if (own) run(std::true_type{});
    else run(std::false_type{});
  };
  const bool has_sc = sc && sc->tasks && sc->n_tasks && sc->pairs && W.n_experts <= sc->max_experts &&
                      top_k <= sc->max_top_k;
  bool a4 = false;
  const bool a4_ok = K % kA4GateSpan == 0 ? !fuse_act || relu2 || W.N == 2 * I || (gt_up.group_base && W.N == I)
                                          : !fuse_act && mact.kind == FLYX_MOE_RELU2;
  const int capacity =
      has_sc ? nvfp4_chunk_rows(L, rows, W.n_experts, top_k, K, size_t(K), sc, a4_ok, &a4, terms) : rows;
  if (a4) {
    // A prompt pass's groups on NVFP4 inputs: 128-row tasks when routed rows exceed 64/expert (higher arithmetic
    // intensity, 2x4 consumer warps), else 64-row tasks (one group: its tiles serve the down GEMM).
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += capacity) {
      const int rc = std::min(capacity, rows - r0), M = rc * top_k;
      const int a4_rows = (M > W.n_experts * kMoeA4Rows) ? kMoeA4RowsWide : kMoeA4Rows;
      const int mt = max_work_tiles(M, W.n_experts, a4_rows);
      if (rc != rows || !tiles_serve(grouped_in, a4_rows, rc))
        group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, a4_rows, sc, st, first, opts(L).moe_group_wide);
      grouped = rc == rows ? a4_rows : 0;
      if (stage_inputs(staged, terms == 1 ? MoeStaged::a4_one : MoeStaged::a4, rc, rows)) {
        const float* xc = x + size_t(r0) * ldx;
        if (terms == 1) moe_quant_a4_4over6(xc, ldx, rc, K, sc->a4, L);
        else moe_quant_a4(xc, ldx, rc, K, sc->a4, L);
      }
      float* oc = act16 ? reinterpret_cast<float*>(reinterpret_cast<bf16*>(out) + size_t(r0) * top_k * ld_out)
                        : out + size_t(r0) * top_k * ld_out;
      if (gt.group_base)
        moe_w4a4_fast_grouped(fuse_act && !relu2, false, sc->a4, rc, W, gt, N_work, K, top_k, mact, fuse_act, oc,
                              ld_out, sc, mt, L, terms, act16, false, a4_rows,
                              fuse_act && gt_up.group_base ? &gt_up : nullptr);
      else {
        if (act16 || terms != kMoeA4Terms)
          throw std::logic_error("launch_nvfp4_gu: one-term planes or bf16 activations need an ExpertGroupTable");
        moe_w4a4(fuse_act, false, sc->a4, rc, W, fuse_act ? I : W.N, K, top_k, mact, fuse_act, oc, ld_out, sc, mt, L,
                 false, a4_rows);
      }
    }
    return grouped;
  }
  if (act16 || terms != kMoeA4Terms)
    throw std::logic_error("launch_nvfp4_gu: one-term planes or bf16 activations require the W4A4 prompt path");
  int grouped = 0;
  for (int r0 = 0; r0 < rows; r0 += capacity) {
    const int rc = std::min(capacity, rows - r0);
    const float* xc = x + size_t(r0) * ldx;
    const int* ec = eidx + size_t(r0) * top_k;
    float* oc = out + size_t(r0) * top_k * ld_out;
    const bf16* bf_a = nullptr;
    if (rc > FLYX_MAX_ROWS && sc && sc->bf16_a && sc->stage_elems >= size_t(rc) * size_t(K)) {
      if (stage_inputs(staged, MoeStaged::bf16, rc, rows))
        stage_bf16(xc, ldx, K, rc, sc->bf16_a, L);
      bf_a = sc->bf16_a;
    }
    auto with_grp = [&](auto&& run) {
      if (gt.group_base) run(std::true_type{});
      else run(std::false_type{});
    };
    auto fused_grp = [&](auto&& run) {
      if (own) {
        if (gt.group_base) run(std::true_type{}, std::true_type{});
        else run(std::true_type{}, std::false_type{});
      } else {
        if (gt.group_base) run(std::false_type{}, std::true_type{});
        else run(std::false_type{}, std::false_type{});
      }
    };
    if (rc == 1 && first < 0) {
      if (fuse_act)
        fused_grp([&](auto o, auto gflag) {
          constexpr bool M = decltype(o)::value;
          constexpr bool G = decltype(gflag)::value;
          launch_dependent(k_moe_nvfp4_mma<SPAN, true, false, true, 2, 1, M, G>, dim3(ceil_div(N_work, 16), top_k),
                           dim3(64), L, xc, ldx, bf_a, W.q, W.s, W.rs, W.N, I, K, ec, nullptr, nullptr, nullptr, top_k,
                           situ_beta, situ_linear_beta, oc, ld_out, (const float*)nullptr, (int*)nullptr,
                           (float*)nullptr, 0, mact, gt, gt_up);
        });
      else
        with_grp([&](auto gflag) {
          constexpr bool G = decltype(gflag)::value;
          launch_dependent(k_moe_nvfp4_mma<SPAN, false, false, true, 4, 2, false, G>,
                           dim3(ceil_div(N_work, 64), top_k), dim3(128), L, xc, ldx, bf_a, W.q, W.s, W.rs, W.N, I, K,
                           ec, nullptr, nullptr, nullptr, top_k, situ_beta, situ_linear_beta, oc, ld_out,
                           (const float*)nullptr, (int*)nullptr, (float*)nullptr, 0, mact, gt, ExpertGroupTable{});
        });
    } else if (has_sc && nvfp4_wide_takes(L, rows, rc, top_k, W.n_experts, bf_a)) {
      constexpr int BM = kMoeNvfp4WideRows, MT = BM / 16;
      const int M = rc * top_k;
      const int mt = max_work_tiles(M, W.n_experts, BM);
      if (rc != rows || !tiles_serve(grouped_in, BM, rc))
        group_tasks(ec, M, W.n_experts, BM, sc, st, first, opts(L).moe_group_wide);
      grouped = rc == rows ? BM : 0;
      if (fuse_act)
        fused_grp([&](auto o, auto gflag) {
          constexpr bool M = decltype(o)::value;
          constexpr bool G = decltype(gflag)::value;
          launch_dependent(k_moe_nvfp4_mma_wide<SPAN, true, false, 4, kWideNtAct, MT, M, G>,
                           dim3(ceil_div(N_work, 32 * kWideNtAct), mt),
                           dim3(128), L, bf_a, W.q, W.s, W.rs, W.N, I, K, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                           situ_beta, situ_linear_beta, oc, ld_out, mact, gt, gt_up);
        });
      else
        with_grp([&](auto gflag) {
          constexpr bool G = decltype(gflag)::value;
          launch_dependent(k_moe_nvfp4_mma_wide<SPAN, false, false, 4, kWideNt, MT, false, G>,
                           dim3(ceil_div(N_work, 32 * kWideNt), mt), dim3(128), L, bf_a, W.q, W.s, W.rs, W.N, I, K,
                           sc->tasks, sc->n_tasks, sc->pairs, top_k, situ_beta, situ_linear_beta, oc, ld_out, mact,
                           gt, ExpertGroupTable{});
        });
    } else if (has_sc) {
      const int M = rc * top_k;
      const int mt = max_work_tiles(M, W.n_experts, 16);
      if (rc != rows || !tiles_serve(grouped_in, 16, rc))
        group_tasks(ec, M, W.n_experts, 16, sc, st, first, opts(L).moe_group_wide);
      grouped = rc == rows ? 16 : 0;
      if (fuse_act)
        fused_grp([&](auto o, auto gflag) {
          constexpr bool M = decltype(o)::value;
          constexpr bool G = decltype(gflag)::value;
          launch_dependent(k_moe_nvfp4_mma<SPAN, true, false, false, 4, 1, M, G>, dim3(ceil_div(N_work, 32), mt),
                           dim3(128), L, xc, ldx, bf_a, W.q, W.s, W.rs, W.N, I, K, ec, sc->tasks, sc->n_tasks,
                           sc->pairs, top_k, situ_beta, situ_linear_beta, oc, ld_out, (const float*)nullptr,
                           (int*)nullptr, (float*)nullptr, 0, mact, gt, gt_up);
        });
      else
        with_grp([&](auto gflag) {
          constexpr bool G = decltype(gflag)::value;
          launch_dependent(k_moe_nvfp4_mma<SPAN, false, false, false, 4, 2, false, G>,
                           dim3(ceil_div(N_work, 64), mt), dim3(128), L, xc, ldx, bf_a, W.q, W.s, W.rs, W.N, I, K, ec,
                           sc->tasks, sc->n_tasks, sc->pairs, top_k, situ_beta, situ_linear_beta, oc, ld_out,
                           (const float*)nullptr, (int*)nullptr, (float*)nullptr, 0, mact, gt, ExpertGroupTable{});
        });
    } else {
      // No-scratch multi-row fallback: 1 row at a time via DIRECT_R1 (exact same bits).
      for (int rr = 0; rr < rc; ++rr) {
        if (fuse_act)
          fused_grp([&](auto o, auto gflag) {
            constexpr bool M = decltype(o)::value;
            constexpr bool G = decltype(gflag)::value;
            launch_dependent(k_moe_nvfp4_mma<SPAN, true, false, true, 2, 1, M, G>, dim3(ceil_div(N_work, 16), top_k),
                             dim3(64), L, xc + size_t(rr) * ldx, ldx, (const bf16*)nullptr, W.q, W.s, W.rs, W.N, I, K,
                             ec + size_t(rr) * top_k, (const MoeTask*)nullptr, (const int*)nullptr,
                             (const int*)nullptr, top_k, situ_beta, situ_linear_beta,
                             oc + size_t(rr) * top_k * ld_out, ld_out, (const float*)nullptr, (int*)nullptr,
                             (float*)nullptr, 0, mact, gt, gt_up);
          });
        else
          with_grp([&](auto gflag) {
            constexpr bool G = decltype(gflag)::value;
            launch_dependent(k_moe_nvfp4_mma<SPAN, false, false, true, 4, 2, false, G>,
                             dim3(ceil_div(N_work, 64), top_k), dim3(128), L, xc + size_t(rr) * ldx, ldx,
                             (const bf16*)nullptr, W.q, W.s, W.rs, W.N, I, K, ec + size_t(rr) * top_k,
                             (const MoeTask*)nullptr, (const int*)nullptr, (const int*)nullptr, top_k, situ_beta,
                             situ_linear_beta, oc + size_t(rr) * top_k * ld_out, ld_out, (const float*)nullptr,
                             (int*)nullptr, (float*)nullptr, 0, mact, gt, ExpertGroupTable{});
          });
      }
    }
  }
  return grouped;
}

// bias: the experts' down biases (gpt-oss's, [E, H]; null: none), in the weighted sums' instances of their own.
template <int SPAN>
void launch_nvfp4_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows,
                       int top_k, int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                       const Launch& L, const bf16* act_bf16, int grouped, int first, bool defer_reduce,
                       MoeStaged* staged, const float* bias, ExpertGroupTable gt, SharedExpertSum shared,
                           bool* kept_pairs, int terms, const bf16* act16) {
  cudaStream_t st = L.st;
  const bool is16 = act16 != nullptr;
  if (is16 && act_bf16) throw std::logic_error("launch_nvfp4_down: both bf16 activation pointers given");
  const bool has_down = sc && sc->down_buf && sc->tasks && sc->n_tasks && sc->pairs &&
                        W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
  const bool out16 = sc && sc->down16;  // option moe_pairs_f16: only the W4A4 path below writes binary16 pairs
  if (shared) {
    if (defer_reduce || first >= 0 || accumulate || bias || !out16 ||
        !moe_sum_slots_shared_takes(sc->down_buf, shared.x, shared.input, shared.router, shared.expert, top_k, H,
                                    sc->down16))
      throw std::logic_error("launch_nvfp4_down: shared expert sum requires full binary16 prefill pass without "
                             "defer, accumulation, or down bias");
  }
  if (!has_down)
    throw std::logic_error("launch_nvfp4_down: the tensor cores need a MoeScratch with tasks, pairs and down_buf that "
                           "holds the experts and top_k");
  bool a4 = false;
  const int capacity =
      act_bf16 ? std::max(1, sc->chunk_rows)
               : nvfp4_chunk_rows(L, rows, W.n_experts, top_k, K, size_t(top_k) * size_t(K), sc, true, &a4, terms);
  // A deferred reduction (a bank of a staged pass) reads every pair of the call's rows from down_buf: each chunk's
  // pairs at their own place.
  auto pairs_out = [&](int r0) { return defer_reduce ? sc->down_buf + size_t(r0) * top_k * H : sc->down_buf; };
  auto pairs16_out = [&](int r0) { return defer_reduce ? sc->down16 + size_t(r0) * top_k * H : sc->down16; };
  // kept_pairs (moe_bank_down_grouped_nvfp4_keep): one chunk holds every row, so its binary16 pairs stay in down16 for
  // the caller's consumer, and the shared sum is left to it.
  const bool keep = kept_pairs && shared && a4 && capacity >= rows;
  if (kept_pairs) *kept_pairs = keep;
  if (a4) {  // a prompt pass's groups on NVFP4 inputs, as moe_gate_up's
    for (int r0 = 0; r0 < rows; r0 += capacity) {
      const int rc = std::min(capacity, rows - r0), M = rc * top_k;
      const int* ec = eidx + size_t(r0) * top_k;
      const int a4_rows = (M > W.n_experts * kMoeA4Rows) ? kMoeA4RowsWide : kMoeA4Rows;
      const int mt = max_work_tiles(M, W.n_experts, a4_rows);
      if (rc != rows || !tiles_serve(grouped, a4_rows, rc))
        group_tasks(ec, M, W.n_experts, a4_rows, sc, st, first, opts(L).moe_group_wide);
      if (stage_inputs(staged, terms == 1 ? MoeStaged::a4_one : MoeStaged::a4, rc, rows)) {
        if (is16) {
          const bf16* a16 = act16 + size_t(r0) * top_k * ld_act;
          if (terms == 1) moe_quant_a4_4over6(a16, ld_act, M, K, sc->a4, L);
          else moe_quant_a4_bf16(a16, ld_act, M, K, sc->a4, L);
        } else {
          const float* af = act + size_t(r0) * top_k * ld_act;
          if (terms == 1) moe_quant_a4_4over6(af, ld_act, M, K, sc->a4, L);
          else moe_quant_a4(af, ld_act, M, K, sc->a4, L);
        }
      }
      if (gt.group_base)
        moe_w4a4_fast_grouped(false, true, sc->a4, M, W, gt, H, K, top_k, MoeAct{}, false,
                              out16 ? reinterpret_cast<float*>(pairs16_out(r0)) : pairs_out(r0), H, sc, mt, L, terms,
                              false, out16, a4_rows);
      else {
        if (terms != kMoeA4Terms)
          throw std::logic_error("launch_nvfp4_down: one-term planes need an ExpertGroupTable");
        moe_w4a4(false, true, sc->a4, M, W, H, K, top_k, MoeAct{}, false,
                 out16 ? reinterpret_cast<float*>(pairs16_out(r0)) : pairs_out(r0), H, sc, mt, L, out16, a4_rows);
      }
      if (!defer_reduce) {
        if (keep) {
          // the pairs stay in down16: the caller sums them (moe_sum_slots_shared, or hc_moe_scatter)
        } else if (shared) {
          const auto dst = shared.offset(size_t(r0) * H);
          moe_sum_slots_shared(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, dst.x, dst.input, dst.router,
                               dst.expert, L, sc->down16);
        } else {
          launch_weighted_sum(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, out + size_t(r0) * ld_out, ld_out,
                              accumulate, L, true, out16 ? sc->down16 : nullptr, ec, bias);
        }
      }
    }
    return;
  }
  if (out16) throw std::logic_error("moe_pairs_f16: NVFP4 down pairs off the W4A4 kernel");
  if (is16) throw std::logic_error("launch_nvfp4_down: bf16 activations require the W4A4 prompt path");
  for (int r0 = 0; r0 < rows; r0 += capacity) {
    const int rc = std::min(capacity, rows - r0);
    const float* ac = act_bf16 ? nullptr : act + size_t(r0) * top_k * ld_act;
    const int* ec = eidx + size_t(r0) * top_k;
    const int M = rc * top_k;
    const bf16* bf_a = act_bf16;
    if (!bf_a && rc > FLYX_MAX_ROWS && sc->bf16_a && sc->stage_elems >= size_t(M) * size_t(K)) {
      if (stage_inputs(staged, MoeStaged::bf16, rc, rows))
        stage_bf16(ac, ld_act, K, M, sc->bf16_a, L);
      bf_a = sc->bf16_a;
    }
    bool fused_sum = false;
    auto with_grp = [&](auto&& run) {
      if (gt.group_base) run(std::true_type{});
      else run(std::false_type{});
    };
    if (rc == 1 && first < 0) {
      const int tiles = ceil_div(H, 32);
      const bool on_side = L.side && L.st == L.side->st;
      // The last block's combine adds no down biases: a layer with them (gpt-oss) sums in k_moe_weighted_sum
      int* counts = (!defer_reduce && !on_side && !bias && L.scratch && L.scratch->round_count_cap >= size_t(tiles))
                        ? L.scratch->round_count
                        : nullptr;
      fused_sum = counts != nullptr;
      with_grp([&](auto gflag) {
        constexpr bool G = decltype(gflag)::value;
        launch_dependent(k_moe_nvfp4_mma<SPAN, false, true, true, 4, 1, false, G>, dim3(tiles, top_k), dim3(128), L,
                         ac, ld_act, bf_a, W.q, W.s, W.rs, H, H, K, ec, (const MoeTask*)nullptr, (const int*)nullptr,
                         (const int*)nullptr, top_k, 0.f, 0.f, pairs_out(r0), H,
                         fused_sum ? (ew + size_t(r0) * top_k) : (const float*)nullptr, counts,
                         fused_sum ? (out + size_t(r0) * ld_out) : (float*)nullptr, int(accumulate), MoeAct{}, gt,
                         ExpertGroupTable{});
      });
    } else if (nvfp4_wide_takes(L, rows, rc, top_k, W.n_experts, bf_a)) {
      constexpr int BM = kMoeNvfp4WideRows;
      const int mt = max_work_tiles(M, W.n_experts, BM);
      if (rc != rows || !tiles_serve(grouped, BM, rc))
        group_tasks(ec, M, W.n_experts, BM, sc, st, first, opts(L).moe_group_wide);
      with_grp([&](auto gflag) {
        constexpr bool G = decltype(gflag)::value;
        launch_dependent(k_moe_nvfp4_mma_wide<SPAN, false, true, 4, kWideNt, BM / 16, false, G>,
                         dim3(ceil_div(H, 32 * kWideNt), mt),
                         dim3(128), L, bf_a, W.q, W.s, W.rs, H, H, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, 0.f,
                         0.f, pairs_out(r0), H, MoeAct{}, gt, ExpertGroupTable{});
      });
    } else {
      const int mt = max_work_tiles(M, W.n_experts, 16);
      if (rc != rows || !tiles_serve(grouped, 16, rc))
        group_tasks(ec, M, W.n_experts, 16, sc, st, first, opts(L).moe_group_wide);
      with_grp([&](auto gflag) {
        constexpr bool G = decltype(gflag)::value;
        launch_dependent(k_moe_nvfp4_mma<SPAN, false, true, false, 4, 2, false, G>, dim3(ceil_div(H, 64), mt),
                         dim3(128), L, ac, ld_act, bf_a, W.q, W.s, W.rs, H, H, K, ec, sc->tasks, sc->n_tasks,
                         sc->pairs, top_k, 0.f, 0.f, pairs_out(r0), H, (const float*)nullptr, (int*)nullptr,
                         (float*)nullptr, 0, MoeAct{}, gt, ExpertGroupTable{});
      });
    }
    if (!defer_reduce && !fused_sum)
      launch_weighted_sum(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, out + size_t(r0) * ld_out, ld_out,
                          accumulate, L, true, nullptr, ec, bias);
  }
}

}  // namespace

int nvfp4_gate_up(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                  const MoeAct& mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                  int first, MoeStaged* staged, const ExpertGroupTable& gt, const ExpertGroupTable& gt_up,
                  int grouped_in, int terms, bool act16) {
  if (K % 64) throw std::runtime_error("moe_gate_up: NVFP4 requires K multiple of 64 (got " + std::to_string(K) + ")");
  const auto launch = K % 128 ? launch_nvfp4_gu<64> : launch_nvfp4_gu<128>;
  return launch(x, ldx, W, eidx, rows, top_k, I, K, mact, fuse_act, out, ld_out, sc, L, first, staged, gt, gt_up,
                grouped_in, terms, act16);
}

void nvfp4_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows, int top_k,
                int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L,
                const bf16* act_bf16, int grouped, int first, bool defer_reduce, MoeStaged* staged, const float* bias,
                const ExpertGroupTable& gt, const SharedExpertSum& shared, bool* kept_pairs, int terms,
                const bf16* act16) {
  if (K % 64) throw std::runtime_error("moe_down: NVFP4 requires K multiple of 64 (got " + std::to_string(K) + ")");
  const auto launch = K % 128 ? launch_nvfp4_down<64> : launch_nvfp4_down<128>;
  launch(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, act_bf16, grouped, first,
         defer_reduce, staged, bias, gt, shared, kept_pairs, terms, act16);
}

bool moe_grouped_nvfp4_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                             const Launch& L) {
  if (rows <= 0 || W_meta.packed() || !W_meta.q || (K % 64 != 0)) return false;
  if (moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8) return false;
  if (!sc || !sc->tasks || !sc->n_tasks || !sc->pairs || !sc->down_buf || W_meta.n_experts > sc->max_experts ||
      top_k > sc->max_top_k)
    return false;
  return true;
}

int moe_bank_gate_up_grouped_nvfp4(const float* x, int ldx, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                                   const int* eidx, int rows, int top_k, int I, int K, const MoeAct& mact,
                                   bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                                   const ExpertGroupTable* gt_up, MoeStaged* staged, int grouped_in, int terms) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4: missing ExpertGroupTable");
  if (gt_up && (!gt_up->group_base || gt_up->group_experts != gt.group_experts))
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4: gt_up requires matching gt ExpertGroupTable");
  if (terms != 1 && terms != 2)
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4: terms must be 1 or 2");
  if (fuse_act) {
    if (W_meta.N != 2 * I && !(gt_up && W_meta.N == I))
      throw std::logic_error("moe_bank_gate_up_grouped_nvfp4: fused requires packed gate|up (N == 2*I) or separate "
                             "gt_up (N == I)");
  } else if (W_meta.N != 2 * I && W_meta.N != I) {
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4: unfused requires N == 2*I or N == I");
  }
  const ExpertGroupTable gt_up_val = gt_up ? *gt_up : ExpertGroupTable{};
  return nvfp4_gate_up(x, ldx, W_meta, eidx, rows, top_k, I, K, mact, fuse_act, out, ld_out, sc, L, -1, staged, gt,
                       gt_up_val, grouped_in, terms);
}

void moe_bank_down_grouped_nvfp4(const float* act, int ld_act, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                                 const int* eidx, const float* ew, int rows, int top_k, int H, int K, float* out,
                                 int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L, int grouped,
                                 SharedExpertSum shared, int terms) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_down_grouped_nvfp4: missing ExpertGroupTable");
  if (terms != 1 && terms != 2)
    throw std::logic_error("moe_bank_down_grouped_nvfp4: terms must be 1 or 2");
  nvfp4_down(act, ld_act, W_meta, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, nullptr, grouped, -1,
             false, nullptr, nullptr, gt, shared, nullptr, terms);
}

bool moe_bank_down_grouped_nvfp4_keep(const float* act, int ld_act, const ExpertMat& W_meta,
                                      const ExpertGroupTable& gt, const int* eidx, const float* ew, int rows, int top_k,
                                      int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                                      const Launch& L, int grouped, SharedExpertSum shared) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_down_grouped_nvfp4_keep: missing ExpertGroupTable");
  if (!shared) throw std::logic_error("moe_bank_down_grouped_nvfp4_keep: no shared expert sum to leave");
  bool kept = false;
  nvfp4_down(act, ld_act, W_meta, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, nullptr, grouped, -1,
             false, nullptr, nullptr, gt, shared, &kept);
  return kept;
}

bool moe_nvfp4_act16_takes(const Launch& L, int rows, int n_experts, int top_k, int H, int I, const MoeScratch* sc,
                           int gu_terms, int dn_terms) {
  if (rows <= 0 || !nvfp4_prompt(L, rows) || opts(L).moe_nvfp4 != 2 || !moe_w4a4_supported()) return false;
  if (gu_terms < 1 || gu_terms > kMoeA4Terms || dn_terms < 1 || dn_terms > kMoeA4Terms) return false;
  if (!sc || !sc->down_buf || !sc->tasks || !sc->n_tasks || !sc->pairs || n_experts > sc->max_experts ||
      top_k > sc->max_top_k)
    return false;
  bool a4_gu = false, a4_dn = false;
  nvfp4_chunk_rows(L, rows, n_experts, top_k, H, size_t(H), sc, H % kA4GateSpan == 0, &a4_gu, gu_terms);
  nvfp4_chunk_rows(L, rows, n_experts, top_k, I, size_t(top_k) * size_t(I), sc, true, &a4_dn, dn_terms);
  return a4_gu && a4_dn;
}

bool moe_nvfp4_gu_planes_whole(const Launch& L, int rows, int n_experts, int top_k, int H, const MoeScratch* sc,
                               int terms) {
  if (rows <= 0 || H % kA4GateSpan != 0 || !sc || !sc->tasks || !sc->n_tasks || !sc->pairs ||
      n_experts > sc->max_experts || top_k > sc->max_top_k)
    return false;
  bool a4 = false;
  return nvfp4_chunk_rows(L, rows, n_experts, top_k, H, size_t(H), sc, true, &a4, terms) >= rows && a4;
}

int moe_bank_gate_up_grouped_nvfp4_act16(const float* x, int ldx, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                                         const int* eidx, int rows, int top_k, int I, int K, const MoeAct& mact,
                                         bf16* out, int ld_out, const MoeScratch* sc, const Launch& L,
                                         const ExpertGroupTable* gt_up, MoeStaged* staged, int grouped_in,
                                         int terms) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4_act16: missing ExpertGroupTable");
  if (gt_up && (!gt_up->group_base || gt_up->group_experts != gt.group_experts))
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4_act16: gt_up requires matching gt ExpertGroupTable");
  // The kernel's relu^2 has no limit (moe_relu2_limit): a limited gateless expert's up runs unfused (act16_pass).
  const bool relu2 = mact.kind == FLYX_MOE_RELU2;
  if (relu2 ? (gt_up || W_meta.N != I) : (W_meta.N != 2 * I && !(gt_up && W_meta.N == I)))
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4_act16: fused requires packed gate|up (N == 2*I), separate "
                           "gt_up (N == I) or gateless experts (N == I)");
  if (terms != 1 && terms != 2)
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4_act16: terms must be 1 or 2");
  if (!out) throw std::logic_error("moe_bank_gate_up_grouped_nvfp4_act16: missing bf16 activation output");
  const ExpertGroupTable gt_up_val = gt_up ? *gt_up : ExpertGroupTable{};
  return nvfp4_gate_up(x, ldx, W_meta, eidx, rows, top_k, I, K, mact, true, reinterpret_cast<float*>(out), ld_out, sc,
                       L, -1, staged, gt, gt_up_val, grouped_in, terms, true);
}

void moe_bank_down_grouped_nvfp4_act16(const bf16* act, int ld_act, const ExpertMat& W_meta,
                                       const ExpertGroupTable& gt, const int* eidx, const float* ew, int rows,
                                       int top_k, int H, int K, float* out, int ld_out, bool accumulate,
                                       const MoeScratch* sc, const Launch& L, int grouped, SharedExpertSum shared,
                                       int terms) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_down_grouped_nvfp4_act16: missing ExpertGroupTable");
  if (terms != 1 && terms != 2)
    throw std::logic_error("moe_bank_down_grouped_nvfp4_act16: terms must be 1 or 2");
  if (!act) throw std::logic_error("moe_bank_down_grouped_nvfp4_act16: missing bf16 activations");
  nvfp4_down(nullptr, ld_act, W_meta, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, nullptr, grouped,
             -1, false, nullptr, nullptr, gt, shared, nullptr, terms, act);
}

bool moe_bank_down_grouped_nvfp4_act16_keep(const bf16* act, int ld_act, const ExpertMat& W_meta,
                                            const ExpertGroupTable& gt, const int* eidx, const float* ew, int rows,
                                            int top_k, int H, int K, float* out, int ld_out, bool accumulate,
                                            const MoeScratch* sc, const Launch& L, int grouped, SharedExpertSum shared,
                                            int terms) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_down_grouped_nvfp4_act16_keep: missing ExpertGroupTable");
  if (!shared) throw std::logic_error("moe_bank_down_grouped_nvfp4_act16_keep: no shared expert sum to leave");
  if (terms != 1 && terms != 2)
    throw std::logic_error("moe_bank_down_grouped_nvfp4_act16_keep: terms must be 1 or 2");
  if (!act) throw std::logic_error("moe_bank_down_grouped_nvfp4_act16_keep: missing bf16 activations");
  bool kept = false;
  nvfp4_down(nullptr, ld_act, W_meta, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, nullptr, grouped,
             -1, false, nullptr, nullptr, gt, shared, &kept, terms, act);
  return kept;
}

}  // namespace flyx::cuda
