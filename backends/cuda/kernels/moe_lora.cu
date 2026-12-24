// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A sparse MoE's routed experts' adapters (backend_abi.h flyx_moe_block::lora): gate's and up's second products, an
// expert's own b on the rows' shared first product, and down's first product, an expert's own a on its pair's
// activations, weighted by the routing (ops/moe/ref.h moe_lora_gate_up, moe_lora_down).
#include <cstdint>
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {
namespace {

// grid ceil(active pairs N / 256); a thread an output of a pair of an active gate (lin 0) or up (lin 1) half, its sum
// over j in order (b's row 16 bytes at a time where the rank is a multiple of 8, else a value at a time: the same order
// either way).  Up's u columns start at rank_gate (0 if gate is inactive), its y columns at N.
__global__ void __launch_bounds__(256) k_moe_lora_up(const float* u, int ldu, const int* ids, int pairs, int top_k,
                                                     const bf16* b_gate, int rank_gate, float scale_gate,
                                                     const bf16* b_up, int rank_up, float scale_up, int N, float* y,
                                                     int ldy) {
  const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x, per = size_t(pairs) * size_t(N);
  const int active = (rank_gate > 0 ? 1 : 0) + (rank_up > 0 ? 1 : 0);
  if (t >= size_t(active) * per) return;
  const int slot = int(t / per);
  const int lin = (rank_gate > 0 && slot == 0) ? 0 : 1;
  const int p = int(t % per / size_t(N)), n = int(t % size_t(N));
  const int rank = lin ? rank_up : rank_gate;
  const float scale = lin ? scale_up : scale_gate;
  const float* ur = u + size_t(p / top_k) * ldu + (lin ? rank_gate : 0);
  const bf16* br = (lin ? b_up : b_gate) + (size_t(ids[p]) * size_t(N) + size_t(n)) * size_t(rank);
  float acc = 0.f;
  if (rank % 8 == 0) {
    const uint4* b8 = reinterpret_cast<const uint4*>(br);
    for (int c = 0; c < rank / 8; ++c) {
      const uint4 w = b8[c];
      const uint32_t q[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc = __fmaf_rn(__fmul_rn(ur[8 * c + 2 * e], scale), __uint_as_float(q[e] << 16), acc);
        acc = __fmaf_rn(__fmul_rn(ur[8 * c + 2 * e + 1], scale), __uint_as_float(q[e] & 0xffff0000u), acc);
      }
    }
  } else {
    for (int j = 0; j < rank; ++j) acc = __fmaf_rn(__fmul_rn(ur[j], scale), __bfloat162float(br[j]), acc);
  }
  float* yr = y + size_t(p) * ldy + lin * N + n;
  *yr = *yr + acc;
}

// grid (rows, rank); block 32 top_k, a warp a pair of the row: lane l its 8 values c = l + 32 s at a time (16 bytes of
// a, 32 of the activations), each in order, warp_sum; then the pairs' dots weighted and added in k's order.  A pair a
// warp, so a one-row round's 16 to 128 warps all read at once (a warp a (row, j) looping over the pairs left a round
// on two blocks: 31.5 us of Inkling-2's 9 ms round).
__global__ void __launch_bounds__(1024) k_moe_lora_down(const float* x, int ldx, const int* ids, const float* ew,
                                                        int top_k, const bf16* a, int K, int rank, float* v, int ldv) {
  __shared__ float dot[32];
  const int r = int(blockIdx.x), j = int(blockIdx.y), k = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31);
  const int p = r * top_k + k;
  const float4* xp = reinterpret_cast<const float4*>(x + size_t(p) * ldx);
  const uint4* ar = reinterpret_cast<const uint4*>(a + (size_t(ids[p]) * size_t(rank) + size_t(j)) * size_t(K));
  float acc = 0.f;
  for (int c = lane; c < K / 8; c += 32) {
    const uint4 w = ar[c];
    const float4 xa = xp[2 * c], xb = xp[2 * c + 1];
    const uint32_t q[4] = {w.x, w.y, w.z, w.w};
    const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc = __fmaf_rn(xv[2 * e], __uint_as_float(q[e] << 16), acc);
      acc = __fmaf_rn(xv[2 * e + 1], __uint_as_float(q[e] & 0xffff0000u), acc);
    }
  }
  acc = warp_sum(acc);
  if (!lane) dot[k] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.f;
    for (int q = 0; q < top_k; ++q) tot = __fmaf_rn(ew[r * top_k + q], dot[q], tot);
    v[size_t(r) * ldv + j] = tot;
  }
}

}  // namespace

void moe_lora_gate_up(const float* u, int ldu, const int* ids, int rows, int top_k, const bf16* b_gate, int rank_gate,
                      float scale_gate, const bf16* b_up, int rank_up, float scale_up, int N, float* y, int ldy,
                      cudaStream_t st) {
  if (rank_gate < 0 || rank_up < 0) throw std::logic_error("moe_lora_gate_up: negative rank");
  const int active = (rank_gate > 0 ? 1 : 0) + (rank_up > 0 ? 1 : 0);
  if (rows < 1 || active == 0 || top_k < 1 || N < 1) return;
  if (rank_gate > 0 && rank_gate % 8 == 0 && reinterpret_cast<uintptr_t>(b_gate) % 16)
    throw std::logic_error("moe_lora_gate_up: b_gate off 16 bytes");
  if (rank_up > 0 && rank_up % 8 == 0 && reinterpret_cast<uintptr_t>(b_up) % 16)
    throw std::logic_error("moe_lora_gate_up: b_up off 16 bytes");
  const size_t outputs = size_t(active) * size_t(rows) * size_t(top_k) * size_t(N);
  k_moe_lora_up<<<unsigned((outputs + 255) / 256), 256, 0, st>>>(u, ldu, ids, rows * top_k, top_k, b_gate, rank_gate,
                                                                  scale_gate, b_up, rank_up, scale_up, N, y, ldy);
}

void moe_lora_down(const float* x, int ldx, const int* ids, const float* ew, int rows, int top_k, const bf16* a, int K,
                   int rank, float* v, int ldv, cudaStream_t st) {
  if (rows < 1 || rank < 1) return;
  if (K % 8 || ldx % 4 || reinterpret_cast<uintptr_t>(x) % 16 || reinterpret_cast<uintptr_t>(a) % 16 || top_k < 1 ||
      top_k > 32 || rank > 65535)
    throw std::logic_error("moe_lora_down: the width no multiple of 8, rows or a off 16 bytes, or 1 to 32 experts a row");
  k_moe_lora_down<<<dim3(unsigned(rows), unsigned(rank)), unsigned(32 * top_k), 0, st>>>(x, ldx, ids, ew, top_k, a, K,
                                                                                         rank, v, ldv);
}

}  // namespace flyx::cuda
