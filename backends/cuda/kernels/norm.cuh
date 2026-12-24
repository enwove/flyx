// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The rmsnorm kernels' rows and values (rows.cu), for the kernels that norm rows in their order (moe_sum_norm.cu,
// norm_nvfp4.cu, draft.cu).
#pragma once

#include <cstdint>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"

namespace flyx::cuda {

// One row per block (512 virtual lanes).  Cache up to kNormCache elements and weights per virtual lane (16 * 512 =
// 8192, covering hidden sizes up to 8192 such as Muse 30B's 6656 and 70B's 8192 in registers with zero second-pass DRAM
// reads of x or w; even so moe_sum_norm.cu's 1024-wide float4 loop divides cleanly).
constexpr int kNormCache = 16;

// Exact block512_sum order using a caller-owned shared array so a kernel performing two reductions needs no extra
// barrier between them to avoid a shared-memory race.
__device__ __forceinline__ float block512_sum_sh(float v, float (&sh)[16]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  return warp_sum(lane < 16 ? sh[lane] : 0.f);
}

// Exact block512_sum order for a 256-thread block where thread tid owns virtual lanes 2 * tid (s0) and 2 * tid + 1
// (s1): 16 consecutive threads hold one 32-lane virtual warp, so xor steps 8, 4, 2, 1 across threads followed by
// s0 + s1 in registers reproduce warp_sum's xor-16, 8, 4, 2, 1 tree bit for bit, and sh[0..15] holds the identical
// 16 virtual-warp totals.
__device__ __forceinline__ float block512_sum_from256(float s0, float s1, float (&sh)[16]) {
#pragma unroll
  for (int off = 8; off >= 1; off >>= 1) {
    s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, off));
    s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, off));
  }
  const int tid = int(threadIdx.x);
  if ((tid & 15) == 0) sh[tid >> 4] = __fadd_rn(s0, s1);
  __syncthreads();
  const int lane = tid & 31;
  return warp_sum(lane < 16 ? sh[lane] : 0.f);
}

// Exact block512_sum order for a 128-thread block where thread tid owns virtual lanes 4 * tid + {0, 1, 2, 3}
// (s0..s3): 8 consecutive threads hold one 32-lane virtual warp, so xor steps 4, 2, 1 across threads followed by
// (s0 + s2) + (s1 + s3) in registers reproduce warp_sum's xor-16, 8, 4, 2, 1 tree bit for bit.
__device__ __forceinline__ float block512_sum_from128(float s0, float s1, float s2, float s3, float (&sh)[16]) {
#pragma unroll
  for (int off = 4; off >= 1; off >>= 1) {
    s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, off));
    s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, off));
    s2 = __fadd_rn(s2, __shfl_xor_sync(0xffffffffu, s2, off));
    s3 = __fadd_rn(s3, __shfl_xor_sync(0xffffffffu, s3, off));
  }
  const int tid = int(threadIdx.x);
  if ((tid & 7) == 0) sh[tid >> 3] = __fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s1, s3));
  __syncthreads();
  const int lane = tid & 31;
  return warp_sum(lane < 16 ? sh[lane] : 0.f);
}

// A row's 1 / rms in block_sum's exact order for blocks of 512 threads, each thread its values tid, tid + 512, ...:
// the first kNormCache of them loaded in parallel with their weights (xv, wv), then the rest.  Every rmsnorm kernel
// takes the same order: same bits.
template <class TIn>
__device__ __forceinline__ float rms_inv(const TIn* xr, const float* w, int n, float eps, float (&xv)[kNormCache],
                                         float (&wv)[kNormCache]) {
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < n) xv[u] = in_value(xr + i), wv[u] = w[i];
  }
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < kNormCache; ++u)
    if (threadIdx.x + u * 512 < n) ss = __fmaf_rn(xv[u], xv[u], ss);
  for (int i = threadIdx.x + kNormCache * 512; i < n; i += 512) {
    const float v = in_value(xr + i);
    ss = __fmaf_rn(v, v, ss);
  }
  return rsqrtf(block512_sum(ss) / n + eps);
}

// RoundProduct: the product rounded to float32 whatever the kernel takes from it next.  One that goes on to split the
// value into bf16 parts could otherwise fuse this product with the first part's subtraction, and the generic layer
// splits the float32 value it stored (numerics.md, rule 2).
template <bool RoundProduct = false>
__device__ __forceinline__ float rms_value(float x, float inv, float offset, float w) {
  const float unit = x * inv, gain = offset + w;
  if constexpr (RoundProduct) return __fmul_rn(unit, gain);
  else return unit * gain;
}

// Bit-identical to rms_value<true>(x, inv, offset, w) when gain = __fadd_rn(offset, w) was precomputed ahead of
// pdl_wait() from static norm weights.
__device__ __forceinline__ float rms_value_gain(float x, float inv, float gain) {
  return __fmul_rn(__fmul_rn(x, inv), gain);
}

// Vectorized 2- and 4-element row loads (float32 or bf16, converted identically to in_value).
template <class TIn>
__device__ __forceinline__ float2 load_norm_vec2(const TIn* p) {
  if constexpr (std::is_same_v<TIn, float>) {
    return *reinterpret_cast<const float2*>(p);
  } else {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
  }
}

template <class TIn>
__device__ __forceinline__ float4 load_norm_vec4(const TIn* p) {
  if constexpr (std::is_same_v<TIn, float>) {
    return *reinterpret_cast<const float4*>(p);
  } else {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
  }
}

// Output staging specialization for vectorized norm kernels: eliminates per-element Out-mode branches and keeps
// unused Out fields dead so ptxas stays well under the register budget with zero spills.
enum class NormStage { HiOnly, Split3, F32, Q8, Plain };

inline bool norm_aligned(const void* p, uintptr_t align) {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1)) == 0;
}

inline NormStage norm_stage_of(const Out& o) {
  if (o.q8) return NormStage::Q8;
  if (o.f32) return NormStage::F32;
  if (o.hi) return o.mid ? NormStage::Split3 : NormStage::HiOnly;
  return NormStage::Plain;
}

// f with the stage as a constant: the kernel instance of an Out's form.
template <class F>
void norm_stage_visit(NormStage st, F f) {
  switch (st) {
    case NormStage::HiOnly: f(std::integral_constant<NormStage, NormStage::HiOnly>{}); return;
    case NormStage::Split3: f(std::integral_constant<NormStage, NormStage::Split3>{}); return;
    case NormStage::F32: f(std::integral_constant<NormStage, NormStage::F32>{}); return;
    case NormStage::Q8: f(std::integral_constant<NormStage, NormStage::Q8>{}); return;
    case NormStage::Plain: f(std::integral_constant<NormStage, NormStage::Plain>{}); return;
  }
}

inline bool norm_out_aligned_vec4(const Out& o, NormStage st, int ldy, int n) {
  if ((n & 3) != 0) return false;
  if (o.also && !norm_aligned(o.also, 16)) return false;
  switch (st) {
    case NormStage::Q8: return (n % 32 == 0) && norm_aligned(o.q8, 4);
    case NormStage::F32: return norm_aligned(o.f32, 16);
    case NormStage::HiOnly: return norm_aligned(o.hi, 8);
    case NormStage::Split3: return norm_aligned(o.hi, 8) && norm_aligned(o.mid, 8) && norm_aligned(o.lo, 8);
    case NormStage::Plain: return !o.y || ((ldy & 3) == 0 && norm_aligned(o.y, 16));
  }
  return false;
}

inline bool norm_out_aligned_vec2(const Out& o, NormStage st, int ldy, int n) {
  if ((n & 1) != 0) return false;
  if (o.also && !norm_aligned(o.also, 8)) return false;
  switch (st) {
    case NormStage::Q8: return (n % 32 == 0) && norm_aligned(o.q8, 2);
    case NormStage::F32: return norm_aligned(o.f32, 8);
    case NormStage::HiOnly: return norm_aligned(o.hi, 4);
    case NormStage::Split3: return norm_aligned(o.hi, 4) && norm_aligned(o.mid, 4) && norm_aligned(o.lo, 4);
    case NormStage::Plain: return !o.y || ((ldy & 1) == 0 && norm_aligned(o.y, 8));
  }
  return false;
}

// Warp-safe Q8 staging for 256-thread kernels (16 consecutive threads per 32-element group, 2 values per thread).
// Every lane of the warp executes the shuffles unconditionally; because n % 32 == 0, all 16 threads of a group share
// the same `active` flag, and only active lanes write global memory (coalesced uint16_t stores for both prefill and
// round layouts; bit-identical to put_q8).
template <bool CONTIGUOUS = false, bool ALSO = true>
__device__ __forceinline__ void put_q8_pair_norm(const Out& o, int row, int grp, float a, float b, bool active) {
  const int l = int(threadIdx.x) & 15;
  if constexpr (ALSO) {
    if (active && o.also)
      *reinterpret_cast<float2*>(o.also + size_t(row) * o.q8_k + 32 * grp + 2 * l) = make_float2(a, b);
  }
  float m = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
  for (int s = 8; s >= 1; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
  const float dg = q8_scale_of(m), v[2] = {a, b};
  int p[2];
  q8_of_group(v, dg, p);
  const int pa = p[0], pb = p[1];
  const uint16_t packed =
      static_cast<uint16_t>(static_cast<uint8_t>(pa) | (static_cast<uint16_t>(static_cast<uint8_t>(pb)) << 8));
  if (!o.q8_sums) {
    if (active) {
      *reinterpret_cast<uint16_t*>(o.q8 + size_t(row) * o.q8_k + 32 * grp + 2 * l) = packed;
      if (l == 0) o.q8_d[size_t(row) * (o.q8_k / 32) + grp] = dg;
    }
    return;
  }
  int s16 = pa + pb;
#pragma unroll
  for (int s = 4; s >= 1; s >>= 1) s16 += __shfl_xor_sync(0xffffffffu, s16, s);
  if (active) {
    const int units = o.q8_k / 32;
    const int half = l >> 3;
    const int at = CONTIGUOUS ? (32 * grp + 2 * l) : (round_q8_at(grp, units, half) + 2 * (l & 7));
    *reinterpret_cast<uint16_t*>(o.q8 + size_t(row) * o.q8_k + at) = packed;
    if ((l & 7) == 0) o.q8_sums[(size_t(row) * units + grp) * 2 + half] = dg * float(s16);
    if (l == 0) o.q8_d[size_t(row) * units + grp] = dg;
  }
}

// Warp-safe Q8 staging for 128-thread kernels (8 consecutive threads per 32-element group, 4 values per thread).
// Coalesced uint32_t stores (4 int8s per thread = 128 B/warp) for both prefill and round layouts; bit-identical to
// put_q8.
template <bool CONTIGUOUS = false, bool ALSO = true>
__device__ __forceinline__ void put_q8_quad_norm(const Out& o, int row, int grp, float a, float b, float c, float d,
                                                 bool active) {
  const int j = int(threadIdx.x) & 7;
  if constexpr (ALSO) {
    if (active && o.also)
      *reinterpret_cast<float4*>(o.also + size_t(row) * o.q8_k + 32 * grp + 4 * j) = make_float4(a, b, c, d);
  }
  float m = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
  const float dg = q8_scale_of(m), v[4] = {a, b, c, d};
  int p[4];
  q8_of_group(v, dg, p);
  const int p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
  const uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(p0)) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(p1)) << 8) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(p2)) << 16) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(p3)) << 24);
  if (!o.q8_sums) {
    if (active) {
      *reinterpret_cast<uint32_t*>(o.q8 + size_t(row) * o.q8_k + 32 * grp + 4 * j) = packed;
      if (j == 0) o.q8_d[size_t(row) * (o.q8_k / 32) + grp] = dg;
    }
    return;
  }
  int s16 = (p0 + p1) + (p2 + p3);
  s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
  s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
  if (active) {
    const int units = o.q8_k / 32;
    const int half = j >> 2;
    const int at = CONTIGUOUS ? (32 * grp + 4 * j) : (round_q8_at(grp, units, half) + 4 * (j & 3));
    *reinterpret_cast<uint32_t*>(o.q8 + size_t(row) * o.q8_k + at) = packed;
    if ((j & 3) == 0) o.q8_sums[(size_t(row) * units + grp) * 2 + half] = dg * float(s16);
    if (j == 0) o.q8_d[size_t(row) * units + grp] = dg;
  }
}

template <NormStage STAGE>
__device__ __forceinline__ void store_norm_vec2(const Out& o, int row, int ldy, int n, int i, float a, float b,
                                                bool active) {
  if constexpr (STAGE == NormStage::Q8) {
    put_q8_pair_norm<false, true>(o, row, i >> 5, a, b, active);
    return;
  }
  if (!active) return;
  const size_t at_split = size_t(row) * n + i;
  if (o.also) *reinterpret_cast<float2*>(o.also + at_split) = make_float2(a, b);
  if constexpr (STAGE == NormStage::HiOnly) {
    *reinterpret_cast<uint32_t*>(o.hi + at_split) = pack_bf16(a, b);
  } else if constexpr (STAGE == NormStage::Split3) {
    uint32_t h, m, l;
    split3(a, b, &h, &m, &l);
    *reinterpret_cast<uint32_t*>(o.hi + at_split) = h;
    *reinterpret_cast<uint32_t*>(o.mid + at_split) = m;
    *reinterpret_cast<uint32_t*>(o.lo + at_split) = l;
  } else if constexpr (STAGE == NormStage::F32) {
    *reinterpret_cast<float2*>(o.f32 + at_split) = make_float2(a, b);
  } else {
    if (o.y) *reinterpret_cast<float2*>(o.y + size_t(row) * ldy + i) = make_float2(a, b);
  }
}

template <NormStage STAGE>
__device__ __forceinline__ void store_norm_vec4(const Out& o, int row, int ldy, int n, int i, float a, float b, float c,
                                                float d, bool active) {
  if constexpr (STAGE == NormStage::Q8) {
    put_q8_quad_norm<false, true>(o, row, i >> 5, a, b, c, d, active);
    return;
  }
  if (!active) return;
  const size_t at_split = size_t(row) * n + i;
  if (o.also) *reinterpret_cast<float4*>(o.also + at_split) = make_float4(a, b, c, d);
  if constexpr (STAGE == NormStage::HiOnly) {
    *reinterpret_cast<uint2*>(o.hi + at_split) = make_uint2(pack_bf16(a, b), pack_bf16(c, d));
  } else if constexpr (STAGE == NormStage::Split3) {
    uint32_t h0, m0, l0, h1, m1, l1;
    split3(a, b, &h0, &m0, &l0);
    split3(c, d, &h1, &m1, &l1);
    *reinterpret_cast<uint2*>(o.hi + at_split) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(o.mid + at_split) = make_uint2(m0, m1);
    *reinterpret_cast<uint2*>(o.lo + at_split) = make_uint2(l0, l1);
  } else if constexpr (STAGE == NormStage::F32) {
    *reinterpret_cast<float4*>(o.f32 + at_split) = make_float4(a, b, c, d);
  } else {
    if (o.y) *reinterpret_cast<float4*>(o.y + size_t(row) * ldy + i) = make_float4(a, b, c, d);
  }
}

}  // namespace flyx::cuda
