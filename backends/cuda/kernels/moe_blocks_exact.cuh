// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The expert GEMMs of GGML blocks on 16-bit inputs (ExpertMat::blk.q8 false): a row's values as bf16, then as binary16
// beside a power of two of the row's own (a16h), and every product in float32.  One tile of 4 columns, a warp each, for
// two kernels: k_moe_blocks_exact writes an output a pair, k_moe_blocks_exact_sum a row's experts summed by their
// weights.  Included by moe_blocks_impl.cuh.
//
// Lane l sums units l, l + 32, ... of its column (a unit: 32 values of K), each unit's products in K order, and the
// warp adds its lanes by the fixed tree: a row has the same bits alone and beside any others.
#pragma once

#include <algorithm>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_blocks_call.cuh"

namespace flyx::cuda {
namespace {

// Rows of float32, `ld` values apart.
struct MoeExactRows {
  const float* values = nullptr;
  int ld = 0;
};
using MoeExactCall = MoeCall<MoeExactRows>;

constexpr int kMoeExactWarps = 4, kMoeExactThreads = 32 * kMoeExactWarps;
constexpr int kMoeExactK = 32 * 32;  // the values of a row in shared memory at a time: a unit a lane

// The power of two a row whose largest magnitude is m is divided by, so that its values fit binary16.
__device__ __forceinline__ float moe_a16h_scale(float m) {
  if (!(m > 0.f) || !isfinite(m)) return 1.f;
  const uint32_t u = __float_as_uint(m);
  const int e = int((u >> 23) & 0xFFu) - 127;
  const int se = max(e, -111) - 15;
  return __uint_as_float(uint32_t(se + 127) << 23);
}

// A unit's sum, its products in K order.
__device__ __forceinline__ float moe_exact_dot(const float (&w)[32], const float* x) {
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) s = __fmaf_rn(x[j], w[j], s);
  return s;
}
template <class F>
__device__ __forceinline__ void moe_exact_weights(const MoeWeightUnit& d, float (&w)[32]) {
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const int sub = F::kSub == 16 ? j / 16 : 0;
    const float code = float(int8_t((d.w[j / 4] >> (8 * (j % 4))) & 0xFFu));
    w[j] = F::kFlatRun != 0 ? fmaf(code, d.f[sub], d.m[sub]) : code * d.f[sub];
  }
}

// The outputs of task t's rows, BT at a time, in the block's 4 columns, each handed by a lane of its own to put(pair,
// column, value).  The whole block calls it: it stages the rows in `x`.
template <class F, bool FUSED, bool MACT, bool ONE_ROW, int BT, class Local, class Put>
__device__ __forceinline__ void moe_exact_tile(const MoeExactCall& a, const Local& local, float (&x)[BT][kMoeExactK],
                                               const MoeTask& t, Put&& put) {
  constexpr int NC = FUSED ? 2 : 1;
  const int lane = threadIdx.x % 32, col = int(blockIdx.x) * kMoeExactWarps + int(threadIdx.x / 32);
  const bool idle = col >= a.cols;
  const MoeRuns runs = moe_runs<F, FUSED>(a, t.expert, col);
  const float gate_gain = runs.gate.p.gain(), up_gain = FUSED ? runs.up.p.gain() : 1.f;
  for (int first = 0; first < (ONE_ROW ? 1 : t.nb); first += BT) {
    const int nb = ONE_ROW ? 1 : min(BT, t.nb - first);
    int pair[BT];
    const float* row[BT];
    float scale[BT], acc[NC][BT];
#pragma unroll
    for (int b = 0; b < BT; ++b) {
#pragma unroll
      for (int c = 0; c < NC; ++c) acc[c][b] = 0.f;
      if (b >= nb) continue;
      pair[b] = moe_task_pair<ONE_ROW>(a, t, first + b);
      row[b] = a.x.values + size_t(pair[b] / a.row_div) * a.x.ld;
      float most = 0.f;
      for (int k = threadIdx.x; k < a.K; k += kMoeExactThreads)
        most = fmaxf(most, fabsf(__bfloat162float(__float2bfloat16(row[b][k]))));
      scale[b] = moe_a16h_scale(block_max(most));
    }
    for (int k0 = 0; k0 < a.K; k0 += kMoeExactK) {
      const int n = min(kMoeExactK, a.K - k0);
#pragma unroll
      for (int b = 0; b < BT; ++b) {
        if (b >= nb) break;
        for (int k = threadIdx.x; k < n; k += kMoeExactThreads) {
          const float v = __bfloat162float(__float2bfloat16(row[b][k0 + k]));
          x[b][k] = __half2float(__float2half_rn(v / scale[b])) * scale[b];
        }
      }
      __syncthreads();
      if (!idle && lane * 32 < n) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
          MoeUnits<F, 1> unit;
          unit.load(0, c ? runs.up : runs.gate, 0, lane, k0 / 32 + lane);
          float w[32];
          moe_exact_weights<F>(unit.decode(a.T, local, 0, lane), w);
#pragma unroll
          for (int b = 0; b < BT; ++b) {
            if (b >= nb) break;
            acc[c][b] += moe_exact_dot(w, x[b] + 32 * lane);
          }
        }
      }
      __syncthreads();
    }
    if (idle) continue;
    // Every lane gets every sum; lane b goes on with row b's.
    float gate = 0.f, up = 0.f;
#pragma unroll
    for (int b = 0; b < BT; ++b) {
      if (b >= nb) break;
      const float g = warp_tree_sum(acc[0][b]), u = FUSED ? warp_tree_sum(acc[NC - 1][b]) : 0.f;
      if (lane == b) gate = g, up = u;
    }
    if (lane >= nb) continue;
    float v = gate * gate_gain;
    if constexpr (FUSED) v = a.act.of<MACT>(v, up * up_gain, t.expert, col, a.cols);
    put(pair[lane], col, v);
  }
}

// An output a pair: of the launch's tasks, or (ONE_ROW) of each of its pairs by itself.
template <class F, bool FUSED, bool ONE_ROW, bool MACT>
__global__ void __launch_bounds__(kMoeExactThreads) k_moe_blocks_exact(MoeExactCall a, float* out, int ld_out) {
  pdl_trigger();
  MoeTask t;
  if (!moe_take_task<ONE_ROW>(a, int(blockIdx.y), t)) return;
  constexpr int BT = ONE_ROW ? 1 : 4;
  __shared__ float x[BT][kMoeExactK];
  moe_with_tables<F>(a.T, [&](const auto& local) {
    moe_exact_tile<F, FUSED, MACT, ONE_ROW, BT>(
        a, local, x, t, [&](int pair, int n, float v) { out[size_t(pair) * ld_out + n] = v; });
  });
}

// A down projection's rows, each the sum of its experts' outputs (and biases [experts, H], where the call has them)
// times their weights, as k_moe_weighted_sum adds them.
template <class F>
__global__ void __launch_bounds__(kMoeExactThreads)
    k_moe_blocks_exact_sum(MoeExactCall a, const float* ew, int top_k, const float* bias, float* out, int ld_out,
                           bool accumulate) {
  pdl_trigger();
  __shared__ float x[1][kMoeExactK];
  moe_with_tables<F>(a.T, [&](const auto& local) {
    const int r = blockIdx.y, col = int(blockIdx.x) * kMoeExactWarps + int(threadIdx.x / 32);
    float total = 0.f;
    for (int i = r * top_k; i < (r + 1) * top_k; ++i) {
      const MoeTask t{a.eidx[i], i, 1};
      moe_exact_tile<F, false, false, true, 1>(a, local, x, t, [&](int pair, int n, float v) {
        if (bias) v += bias[size_t(t.expert) * a.cols + n];
        total = __fmaf_rn(ew[pair], v, total);
      });
    }
    if (threadIdx.x % 32 || col >= a.cols) return;
    float& sum = out[size_t(r) * ld_out + col];
    sum = accumulate ? sum + total : total;
  });
}

// A gate|up (FUSED: under its activation, MACT: gpt-oss's) or a down projection's pairs: tasks of several rows where
// the call grouped them, else pair by pair.
template <class F, bool FUSED, bool MACT = false>
void launch_exact(const MoeExactCall& a, int rows, int top_k, int max_tiles, cudaStream_t st, float* out, int ld_out) {
  const int blocks = ceil_div(a.cols, kMoeExactWarps);
  if (rows > 1 && a.tasks && max_tiles > 0)
    k_moe_blocks_exact<F, FUSED, false, MACT><<<dim3(blocks, max_tiles), kMoeExactThreads, 0, st>>>(a, out, ld_out);
  else
    k_moe_blocks_exact<F, FUSED, true, MACT><<<dim3(blocks, rows * top_k), kMoeExactThreads, 0, st>>>(a, out, ld_out);
}

}  // namespace
}  // namespace flyx::cuda
