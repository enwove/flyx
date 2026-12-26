// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// attn_prep's arithmetic of a head (attention.cu k_attn_prep), for the kernels that prep heads with its bits
// (dspark.cu: a DSpark block of several sequences).
#pragma once

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/kv_storage.h"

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
// has_norm is true with preloaded weight nw (block-uniform), then when !NoPE (rot_dim > 0) the first rot_dim
// dimensions rotated by cs (attn_prep_factors).  When NoPE (or rot_dim <= 0), skips shared-memory writes and RoPE
// barriers entirely.  need_pre_barrier: true when a previous head in the same block may still be reading sh.
template <bool NoPE = false>
__device__ __forceinline__ float attn_prep_head_w(float v, int d, bool has_norm, float nw, float norm_offset, float eps,
                                                  int hd, int rot_dim, const float* cs, float* sh,
                                                  bool need_pre_barrier = true) {
  float nv = v;
  if (has_norm) {
    const float inv = rsqrtf(block_sum(v * v) / hd + eps);
    nv = v * inv * (norm_offset + nw);
  }
  if constexpr (NoPE) {
    return nv;
  } else {
    if (rot_dim <= 0) return nv;
    if (!has_norm && need_pre_barrier) __syncthreads();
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
}

// Dimension d's value of a head (a block's hd threads, thread d a dimension) as attn_prep leaves it: v normed where
// norm_w is given (null: no norm, block-uniform), then the first rot_dim dimensions rotated by cs (attn_prep_factors).
// sh: hd floats of shared memory; block_sum's barriers, or one of its own without a norm, keep a block's last head's
// reads of it before this head's writes.
__device__ __forceinline__ float attn_prep_head(float v, int d, const float* norm_w, float norm_offset, float eps,
                                                int hd, int rot_dim, const float* cs, float* sh) {
  const bool has_norm = norm_w != nullptr;
  const float nw = has_norm ? norm_w[d] : 0.f;  // the weight loads with v, not after the sum
  return attn_prep_head_w<false>(v, d, has_norm, nw, norm_offset, eps, hd, rot_dim, cs, sh, true);
}

// A K and a V value into a binary16 cache: saturating at the largest finite value (kv16_of) where the cache does,
// else rounded to nearest.
__device__ __forceinline__ void attn_prep_kv16(kv16* k, kv16* v, size_t at, float kx, float vx, bool saturate) {
  k[at] = saturate ? kv16_of(kx) : __float2half_rn(kx);
  v[at] = saturate ? kv16_of(vx) : __float2half_rn(vx);
}

// Three-level NVFP4 K and V cache store for one head (e2m1 codes + e4m3 scale per 16 dims + fp32 row factor inv = 1/g,
// plus zeroed row-end alignment pad on the last head, bit-identical to ops::kv_nvfp4_pack).  Packs 8 e2m1 nibbles
// (4 code bytes) across lanes d..d+7 into a single coalesced uint32_t store whenever krow/vrow and head stride are
// 4-byte aligned (always true for hd % 32 == 0 and CUDA-allocated caches), falling back cleanly to byte stores if not.
__device__ __forceinline__ void attn_prep_kv_nvfp4(uint8_t* krow, uint8_t* vrow, float* kscale_dst, float* vscale_dst,
                                                   int nkv, int hd, int head, int d, float kx, float vx) {
  float amax[2] = {fabsf(kx), fabsf(vx)};
  block_max_n(amax);
  const float kg = nvfp4_row_scale(amax[0]), vg = nvfp4_row_scale(amax[1]);
  float kb = fabsf(kx), vb = fabsf(vx);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    kb = fmaxf(kb, __shfl_xor_sync(0xffffffffu, kb, o));
    vb = fmaxf(vb, __shfl_xor_sync(0xffffffffu, vb, o));
  }
  const Nvfp4Block kblk = nvfp4_block(kb, kg), vblk = nvfp4_block(vb, vg);
  const uint32_t ck = uint32_t(e2m1_nearest(__fmul_rn(kx, kblk.fac)));
  const uint32_t cv = uint32_t(e2m1_nearest(__fmul_rn(vx, vblk.fac)));
  // Pack 2 nibbles -> 1 byte at (d & 1) == 0, 2 bytes -> 16 bits at (d & 3) == 0, 4 bytes -> uint32_t at (d & 7) == 0.
  const uint32_t ck_b = ck | (__shfl_xor_sync(0xffffffffu, ck, 1) << 4);
  const uint32_t cv_b = cv | (__shfl_xor_sync(0xffffffffu, cv, 1) << 4);
  const uint32_t ck_h = ck_b | (__shfl_xor_sync(0xffffffffu, ck_b, 2) << 8);
  const uint32_t cv_h = cv_b | (__shfl_xor_sync(0xffffffffu, cv_b, 2) << 8);
  const uint32_t ck_w = ck_h | (__shfl_xor_sync(0xffffffffu, ck_h, 4) << 16);
  const uint32_t cv_w = cv_h | (__shfl_xor_sync(0xffffffffu, cv_h, 4) << 16);
  const size_t pr = size_t(kv_storage::row_bytes(nkv, hd, kv_storage::KvFormat::nvfp4));
  const size_t code_bytes = size_t(nkv) * size_t(hd >> 1);
  const size_t h_off = size_t(head) * size_t(hd >> 1);
  const bool aligned4 = (((reinterpret_cast<uintptr_t>(krow) | reinterpret_cast<uintptr_t>(vrow)) & 3u) == 0) &&
                        ((hd & 7) == 0);
  if (aligned4) {
    if ((d & 7) == 0) {
      const size_t coff = h_off + size_t(d >> 1);
      *reinterpret_cast<uint32_t*>(krow + coff) = ck_w;
      *reinterpret_cast<uint32_t*>(vrow + coff) = cv_w;
    }
  } else if ((d & 1) == 0) {
    const size_t coff = h_off + size_t(d >> 1);
    krow[coff] = uint8_t(ck_b);
    vrow[coff] = uint8_t(cv_b);
  }
  if ((d & 15) == 0) {
    const size_t soff = code_bytes + size_t(head) * size_t(hd >> 4) + size_t(d >> 4);
    krow[soff] = kblk.sc;
    vrow[soff] = vblk.sc;
  }
  if (d == 0) {
    *kscale_dst = nvfp4_row_inv(kg);
    *vscale_dst = nvfp4_row_inv(vg);
  }
  if (head == nkv - 1) {
    const size_t used = code_bytes + size_t(nkv) * size_t(hd >> 4);
    const int pad = int(pr - used);
    if (d < pad) {
      krow[used + size_t(d)] = 0;
      vrow[used + size_t(d)] = 0;
    }
  }
}

}  // namespace flyx::cuda
