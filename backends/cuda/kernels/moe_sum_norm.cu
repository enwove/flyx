// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A pass's weighted sum of its experts' down rows with the next block's norm of the rows it leaves
// (moe_weighted_sum_norm), in a unit of its own: on sm_90 and later a unit with dynamic shared memory gives every
// kernel in it 1 KB of reserved shared memory, which rows.cu's kernels, taking none, do without.
#include <cstdint>
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/norm.cuh"

namespace flyx::cuda {
namespace {

// A pass's weighted sum of its experts' down rows (k_moe_weighted_sum's, moe_rows.cu: each column's sum over its top_k
// experts in order, the same bits) and the next block's norm of the rows it leaves, in 8 bits as rmsnorm_split writes
// them, without reading the rows again: a block of 256 threads a row, the sums 4 columns a thread (their row kept in
// shared memory), then k_rmsnorm's (rows.cu) sums and put_q8's groups as its 512 threads make them, thread t those of
// its threads t and t + 256; the down rows, read once, loaded evict-first.  RTX PRO 6000, gpt-oss-20b's passes of 8192
// rows: 389 us, against 396 + 82 for k_moe_weighted_sum and k_rmsnorm apart, 421 with the down rows loaded as usual,
// 444 with a block of 512 threads (k_rmsnorm's own).  BIAS: the experts' down biases (gpt-oss's) added to their rows as
// k_moe_weighted_sum adds them; the other instance reads neither eidx nor bias.  TOP: top_k <= TOP, the experts'
// weights and bias rows held in registers (kSumNormTop: the instance of top_k <= 8); 0: any top_k, each read as the
// sum reaches it: the same terms, FMAs and order (a model of 16 experts a token keeps the fusion).  H up to
// kSumNormMaxH: k_rmsnorm's register cache (norm.cuh kNormCache: 16 values of 512 threads), the row in shared memory.
constexpr int kSumNormTop = 8, kSumNormThreads = 256, kSumNormMaxH = kNormCache * 512;
template <bool BIAS, int TOP>
__global__ void __launch_bounds__(kSumNormThreads, 4)
    k_moe_weighted_sum_norm(const float* down_buf, const float* ew, int top_k, int H, float* out, int ld_out,
                            int accumulate, const int* eidx, const float* bias, const float* w, float offset, float eps,
                            Out o) {
  pdl_trigger();
  pdl_wait();
  extern __shared__ __align__(16) float xs[];  // [H]: the row the sums leave
  __shared__ float sh[16];
  const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  constexpr int kHeld = TOP > 0 ? TOP : 1;
  [[maybe_unused]] float ek[kHeld];
  [[maybe_unused]] const float* bk[kHeld];
  if constexpr (TOP > 0) {
#pragma unroll
    for (int k = 0; k < TOP; ++k)
      if (k < top_k) {
        ek[k] = ew[size_t(r) * top_k + k];
        bk[k] = BIAS && bias ? bias + size_t(eidx[size_t(r) * top_k + k]) * H : nullptr;
      }
  }
  const float* dr = down_buf + size_t(r) * top_k * H;
  float* xr = out + size_t(r) * ld_out;
  // expert k's term of the 4 columns from c (its weight e, its bias row b: null where none) added into t
  auto term = [&](float4& t, int k, float e, const float* b, int c) {
    float4 v = __ldcs(reinterpret_cast<const float4*>(dr + size_t(k) * H + c));  // read once: L2's last choice
    if (BIAS && b) {
      const float4 bv = *reinterpret_cast<const float4*>(b + c);
      v.x += bv.x, v.y += bv.y, v.z += bv.z, v.w += bv.w;
    }
    t.x = __fmaf_rn(e, v.x, t.x), t.y = __fmaf_rn(e, v.y, t.y);
    t.z = __fmaf_rn(e, v.z, t.z), t.w = __fmaf_rn(e, v.w, t.w);
  };
  constexpr int kIters = kSumNormMaxH / (4 * kSumNormThreads);
#pragma unroll
  for (int j = 0; j < kIters; ++j) {
    const int c = 4 * (threadIdx.x + kSumNormThreads * j);
    if (c >= H) break;
    float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (TOP > 0) {
#pragma unroll
      for (int k = 0; k < TOP; ++k)
        if (k < top_k) term(t, k, ek[k], bk[k], c);
    } else {
      for (int k = 0; k < top_k; ++k) {
        const size_t at = size_t(r) * top_k + k;
        term(t, k, ew[at], BIAS && bias ? bias + size_t(eidx[at]) * H : nullptr, c);
      }
    }
    if (accumulate) {
      const float4 x = *reinterpret_cast<const float4*>(xr + c);
      t.x = x.x + t.x, t.y = x.y + t.y, t.z = x.z + t.z, t.w = x.w + t.w;
    }
    *reinterpret_cast<float4*>(xr + c) = t;
    *reinterpret_cast<float4*>(xs + c) = t;
  }
  __syncthreads();
  // block512_sum of k_rmsnorm's partial sums: its warps w and w + 8 here as warp w's two halves
  float ss[2] = {0.f, 0.f};
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int u = 0; u < kNormCache; ++u) {
      const int i = threadIdx.x + kSumNormThreads * h + 512 * u;
      if (i < H) ss[h] = __fmaf_rn(xs[i], xs[i], ss[h]);
    }
  const float v0 = warp_sum(ss[0]), v1 = warp_sum(ss[1]);
  if (lane == 0) sh[warp] = v0, sh[warp + 8] = v1;
  __syncthreads();
  const float inv = rsqrtf(warp_sum(lane < 16 ? sh[lane] : 0.f) / H + eps);
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int u = 0; u < kNormCache; ++u) {
      const int i = threadIdx.x + kSumNormThreads * h + 512 * u;
      if (i < H) put_q8<false, true>(o, blockIdx.x, i >> 5, rms_value(xs[i], inv, offset, w[i]));
    }
}

}  // namespace

void moe_weighted_sum_norm(const float* down_buf, const float* ew, int top_k, int H, float* out, int ld_out,
                           bool accumulate, const int* eidx, const float* bias, const NextNorm& norm, int rows, int r0,
                           int total_rows, const Launch& L) {
  if (total_rows <= FLYX_MAX_ROWS || H % 32 || H > kSumNormMaxH || top_k < 1 || ld_out % 4 ||
      reinterpret_cast<uintptr_t>(out) % 16 || reinterpret_cast<uintptr_t>(down_buf) % 16 ||
      reinterpret_cast<uintptr_t>(bias) % 16)
    throw std::logic_error("moe_weighted_sum_norm: a pass's 16-byte rows of H <= 8192 (H % 32)");
  const Out o = split_out_slice(L, total_rows, r0, H, true);
  auto* kernel = top_k <= kSumNormTop ? (bias ? k_moe_weighted_sum_norm<true, kSumNormTop>
                                              : k_moe_weighted_sum_norm<false, kSumNormTop>)
                                      : (bias ? k_moe_weighted_sum_norm<true, 0> : k_moe_weighted_sum_norm<false, 0>);
  kernel<<<rows, kSumNormThreads, size_t(H) * sizeof(float), L.st>>>(down_buf, ew, top_k, H, out, ld_out,
                                                                      int(accumulate), eidx, bias, norm.w, norm.offset,
                                                                      norm.eps, o);
}

}  // namespace flyx::cuda
