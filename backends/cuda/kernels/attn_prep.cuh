// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// attn_prep's arithmetic of a head (attention.cu k_attn_prep), for the kernels that prep heads with its bits
// (dspark.cu: a DSpark block of several sequences).
#pragma once

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// The rotation's factors of pair d (dims d and d + half, d < half) at position pos into cs[d] and cs[half + d]: from
// rope_table's inverse frequency where there is one, else rope_cs's pow (a pair never registered).
__device__ __forceinline__ void attn_prep_factors(int pos, int d, int rot_dim, double theta, const double* rope,
                                                  float* cs, const RopeYaRN& yarn = {}) {
  const int half = rot_dim / 2;
  if (rope) rope_cs_inv(pos, rope[d], &cs[d], &cs[half + d], yarn.mscale());
  else rope_cs(pos, d, rot_dim, theta, &cs[d], &cs[half + d], yarn);
}

// Dimension d's value of a head (a block's hd threads, thread d a dimension) as attn_prep leaves it: v normed where
// norm_w is given (null: no norm, block-uniform), then the first rot_dim dimensions rotated by cs (attn_prep_factors).
// sh: hd floats of shared memory; block_sum's barriers, or one of its own without a norm, keep a block's last head's
// reads of it before this head's writes.
__device__ __forceinline__ float attn_prep_head(float v, int d, const float* norm_w, float norm_offset, float eps,
                                                int hd, int rot_dim, const float* cs, float* sh) {
  float nv = v;
  if (norm_w) {
    const float nw = norm_w[d];  // the weight loads with v, not after the sum
    const float inv = rsqrtf(block_sum(v * v) / hd + eps);
    nv = v * inv * (norm_offset + nw);
  } else {
    __syncthreads();
  }
  sh[d] = nv;
  __syncthreads();
  float out = nv;
  const int half = rot_dim / 2;
  if (d < rot_dim) {
    const int i = d < half ? d : d - half;
    const float c = cs[i], s = cs[half + i];
    // The roundings spelled out (nvcc contracts x c - y s either way, by architecture): k_attn_prep_pass's and
    // FlashForms' rotations take the same, so a row's q and K are one kernel's bits whichever rotates it.
    out = d < half ? __fmaf_rn(nv, c, -__fmul_rn(sh[d + half], s)) : __fmaf_rn(nv, c, __fmul_rn(sh[d - half], s));
  }
  return out;
}

// A K and a V value into a binary16 cache: saturating at the largest finite value (kv16_of) where the cache does,
// else rounded to nearest.
__device__ __forceinline__ void attn_prep_kv16(kv16* k, kv16* v, size_t at, float kx, float vx, bool saturate) {
  k[at] = saturate ? kv16_of(kx) : __float2half_rn(kx);
  v[at] = saturate ? kv16_of(vx) : __float2half_rn(vx);
}

}  // namespace flyx::cuda
