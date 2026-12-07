// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A sparse MoE's routed experts' adapters (backend_abi.h flyx_moe_block::lora): gate's and up's second products, an
// expert's own b on the rows' shared first product, and down's first product, an expert's own a on its pair's
// activations, weighted by the routing (ops/moe/ref.h moe_lora_gate_up, moe_lora_down).
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {
namespace {

// grid ceil(pairs N / 256); a thread an output of a pair, its sum over j in order.
__global__ void __launch_bounds__(256) k_moe_lora_up(const float* u, int ldu, int u_col, const int* ids, int pairs,
                                                     int top_k, const bf16* b, int N, int rank, float scale, float* y,
                                                     int ldy, int y_col) {
  const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= size_t(pairs) * size_t(N)) return;
  const int p = int(t / size_t(N)), n = int(t % size_t(N));
  const float* ur = u + size_t(p / top_k) * ldu + u_col;
  const bf16* br = b + (size_t(ids[p]) * size_t(N) + size_t(n)) * size_t(rank);
  float acc = 0.f;
  for (int j = 0; j < rank; ++j) acc = __fmaf_rn(__fmul_rn(ur[j], scale), __bfloat162float(br[j]), acc);
  float* yr = y + size_t(p) * ldy + y_col + n;
  *yr = *yr + acc;
}

// grid ceil(rows rank / 8); block 256, a warp a (row, j): lane l the values i = l + 32 s of each pair's dot in order,
// warp_sum, the pairs' weighted dots added in k's order.
__global__ void __launch_bounds__(256) k_moe_lora_down(const float* x, int ldx, const int* ids, const float* ew,
                                                       int rows, int top_k, const bf16* a, int K, int rank, float* v,
                                                       int ldv) {
  const int w = int(blockIdx.x) * 8 + int(threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (w >= rows * rank) return;  // a whole warp alike
  const int r = w / rank, j = w % rank;
  float tot = 0.f;
  for (int k = 0; k < top_k; ++k) {
    const int p = r * top_k + k;
    const float* xp = x + size_t(p) * ldx;
    const bf16* ar = a + (size_t(ids[p]) * size_t(rank) + size_t(j)) * size_t(K);
    float acc = 0.f;
    for (int i = lane; i < K; i += 32) acc = __fmaf_rn(xp[i], __bfloat162float(ar[i]), acc);
    acc = warp_sum(acc);
    tot = __fmaf_rn(ew[p], acc, tot);
  }
  if (!lane) v[size_t(r) * ldv + j] = tot;
}

}  // namespace

void moe_lora_up(const float* u, int ldu, int u_col, const int* ids, int rows, int top_k, const bf16* b, int N,
                 int rank, float scale, float* y, int ldy, int y_col, cudaStream_t st) {
  if (rows < 1) return;
  const size_t outputs = size_t(rows) * size_t(top_k) * size_t(N);
  k_moe_lora_up<<<unsigned((outputs + 255) / 256), 256, 0, st>>>(u, ldu, u_col, ids, rows * top_k, top_k, b, N, rank,
                                                                  scale, y, ldy, y_col);
}

void moe_lora_down(const float* x, int ldx, const int* ids, const float* ew, int rows, int top_k, const bf16* a, int K,
                   int rank, float* v, int ldv, cudaStream_t st) {
  if (rows < 1) return;
  k_moe_lora_down<<<unsigned((rows * rank + 7) / 8), 256, 0, st>>>(x, ldx, ids, ew, rows, top_k, a, K, rank, v, ldv);
}

}  // namespace flyx::cuda
