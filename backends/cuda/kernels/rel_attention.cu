// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Relative-position-bias attention of rounds in float32 (grouped heads, a head a block, far key tiles on tensor cores),
// a prompt pass's where rel_attention_pass.cu takes none, and the launchers of both.
#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/table_reach.cuh"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/rel_attention.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/rel_attention_impl.cuh"
#include "backends/cuda/kernels/rel_seqs.cuh"

namespace flyx::cuda {
namespace {

template <int DPL, bool FP8>
__device__ __forceinline__ void rel_load_kv(const KvRef& kv, int cell, int kvh, int nkv, int HD, int lane,
                                            float (&kf)[DPL], float (&vf)[DPL]) {
  const size_t at = (size_t(cell) * nkv + kvh) * HD + lane * DPL;
  if constexpr (FP8) {
    const float ksc = kv.kscales(cell)[size_t(cell) * nkv + kvh];
    const float vsc = kv.vscales(cell)[size_t(cell) * nkv + kvh];
    const uint8_t* kp = static_cast<const uint8_t*>(kv.k) + at;
    const uint8_t* vp = static_cast<const uint8_t*>(kv.v) + at;
    if constexpr (DPL == 4) {
      e4m3x4_to_float(*reinterpret_cast<const uint32_t*>(kp), kf);
      e4m3x4_to_float(*reinterpret_cast<const uint32_t*>(vp), vf);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        kf[e] *= ksc;
        vf[e] *= vsc;
      }
    } else if constexpr (DPL == 8) {
      const uint2 kq = *reinterpret_cast<const uint2*>(kp);
      const uint2 vq = *reinterpret_cast<const uint2*>(vp);
      e4m3x4_to_float(kq.x, kf);
      e4m3x4_to_float(kq.y, kf + 4);
      e4m3x4_to_float(vq.x, vf);
      e4m3x4_to_float(vq.y, vf + 4);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        kf[e] *= ksc;
        vf[e] *= vsc;
      }
    } else {
#pragma unroll
      for (int e = 0; e < DPL; ++e) {
        kf[e] = e4m3_to_float(kp[e]) * ksc;
        vf[e] = e4m3_to_float(vp[e]) * vsc;
      }
    }
  } else {
    const kv16* kp = static_cast<const kv16*>(kv.k) + at;
    const kv16* vp = static_cast<const kv16*>(kv.v) + at;
    if constexpr (DPL == 4) {
      const uint2 kr = *reinterpret_cast<const uint2*>(kp);
      const uint2 vr = *reinterpret_cast<const uint2*>(vp);
      const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
      const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
      const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
      const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
      kf[0] = k0.x; kf[1] = k0.y; kf[2] = k1.x; kf[3] = k1.y;
      vf[0] = v0.x; vf[1] = v0.y; vf[2] = v1.x; vf[3] = v1.y;
    } else if constexpr (DPL == 8) {
      const uint4 kr = *reinterpret_cast<const uint4*>(kp);
      const uint4 vr = *reinterpret_cast<const uint4*>(vp);
      const uint32_t kwords[4] = {kr.x, kr.y, kr.z, kr.w};
      const uint32_t vwords[4] = {vr.x, vr.y, vr.z, vr.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kwords[q]));
        const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vwords[q]));
        kf[2 * q] = kf2.x; kf[2 * q + 1] = kf2.y;
        vf[2 * q] = vf2.x; vf[2 * q + 1] = vf2.y;
      }
    } else if constexpr (DPL == 2) {
      const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(kp));
      const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(vp));
      kf[0] = k0.x; kf[1] = k0.y;
      vf[0] = v0.x; vf[1] = v0.y;
    } else {
#pragma unroll
      for (int e = 0; e < DPL; ++e) {
        kf[e] = __half2float(kp[e]);
        vf[e] = __half2float(vp[e]);
      }
    }
  }
}

// GQA-grouped exact float32 decode/verify kernel: 1 row x G query heads per block (100% row-count independent).
// Reads K, V, and rel_bias once per KV head and shares them across all G query heads.
// A block's work for row r, KV head kvh and split sp: k_rel_attention_gqa's, and k_rel_attention_gqa_seqs' for its
// sequence (the same code in both kernels).
template <int HD, int G, bool FP8>
__device__ __forceinline__ void rel_attention_gqa_block(
    const float* __restrict__ q, const float* __restrict__ r_q, const KvRef& kv, const float* __restrict__ rel_bias,
    const float* __restrict__ sink, int ld_sink, int nh, int nkv, int d_rel, int rel_extent, int window, float scale,
    const DevParams* P, float* __restrict__ part, int pos_add, int splits, int k_lo, int k_hi, int r, int kvh,
    int sp) {
  pdl_trigger();
  constexpr int DPL = HD / 32;
  const int p = P->position + pos_add + r;
  const int w_first = window > 0 ? max(0, p - window + 1) : 0;
  const int first = max(w_first, k_lo);
  const int total = min(p + 1, k_hi);
  const int span = max(0, total - first);
  const int used = span > 0 ? rel_splits_used(span, splits) : 0;
  if (sp >= used) return;

  const int chunk = (span + used - 1) / used;
  const int ks = min(total, first + sp * chunk);
  const int ke = min(total, ks + chunk);

  __shared__ float s_m[4][G], s_l[4][G];
  __shared__ float s_acc[4][G][HD];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h0 = kvh * G;

  float qv[G][DPL], acc[G][DPL], m[G], l[G], sink_v[G], rv_lane[G];
#pragma unroll
  for (int hi = 0; hi < G; ++hi) {
    const int h = h0 + hi;
    m[hi] = -INFINITY;
    l[hi] = 0.f;
    sink_v[hi] = sink[size_t(r) * ld_sink + h];
    rv_lane[hi] = lane < d_rel ? r_q[(size_t(r) * nh + h) * d_rel + lane] : 0.f;
#pragma unroll
    for (int e = 0; e < DPL; ++e) {
      acc[hi][e] = 0.f;
      qv[hi][e] = q[(size_t(r) * nh + h) * HD + lane * DPL + e];
    }
  }

  for (int j = ks < ke ? ks + ((warp - ks) & 3) : ke; j < ke; j += 4) {
    const int cell = kv.slot_of(j);
    float kf[DPL], vf[DPL];
    rel_load_kv<DPL, FP8>(kv, cell, kvh, nkv, HD, lane, kf, vf);
    const int dist = p - j;
    const bool has_rb = dist >= 0 && dist < rel_extent;
    const float* br = has_rb ? (rel_bias + size_t(dist) * d_rel) : nullptr;
    const float br_lane = (has_rb && d_rel <= 32 && lane < d_rel) ? __ldg(br + lane) : 0.f;
#pragma unroll
    for (int hi = 0; hi < G; ++hi) {
      float d = 0.f;
#pragma unroll
      for (int e = 0; e < DPL; ++e) d = __fmaf_rn(qv[hi][e], kf[e], d);
      float rb = 0.f;
      if (has_rb) {
        if (d_rel <= 32) {
          if (lane < d_rel) rb = __fmul_rn(br_lane, rv_lane[hi]);
        } else {
          const float* rr = r_q + (size_t(r) * nh + h0 + hi) * d_rel;
          for (int di = lane; di < d_rel; di += 32) rb = __fmaf_rn(__ldg(br + di), rr[di], rb);
        }
      }
      const float s = __fsub_rn(__fmaf_rn(warp_sum(d), scale, warp_sum(rb)), sink_v[hi]);
      const float nm = fmaxf(m[hi], s);
      const float ew = m[hi] == -INFINITY ? 0.f : __expf(__fsub_rn(m[hi], nm));
      const float w = __expf(__fsub_rn(s, nm));
      l[hi] = __fmaf_rn(l[hi], ew, w);
#pragma unroll
      for (int e = 0; e < DPL; ++e) acc[hi][e] = __fmaf_rn(w, vf[e], __fmul_rn(acc[hi][e], ew));
      m[hi] = nm;
    }
  }

#pragma unroll
  for (int hi = 0; hi < G; ++hi) {
    if (lane == 0) {
      s_m[warp][hi] = m[hi];
      s_l[warp][hi] = l[hi];
    }
#pragma unroll
    for (int e = 0; e < DPL; ++e) s_acc[warp][hi][lane * DPL + e] = acc[hi][e];
  }
  __syncthreads();

  if (warp == 0) {
#pragma unroll
    for (int hi = 0; hi < G; ++hi) {
      float M = -INFINITY;
#pragma unroll
      for (int w = 0; w < 4; ++w) M = fmaxf(M, s_m[w][hi]);
      float L = 0.f;
      float out_v[DPL];
#pragma unroll
      for (int e = 0; e < DPL; ++e) out_v[e] = 0.f;
      if (M != -INFINITY) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          if (s_m[w][hi] == -INFINITY) continue;
          const float f = __expf(__fsub_rn(s_m[w][hi], M));
          L = __fmaf_rn(s_l[w][hi], f, L);
#pragma unroll
          for (int e = 0; e < DPL; ++e) out_v[e] = __fmaf_rn(s_acc[w][hi][lane * DPL + e], f, out_v[e]);
        }
      }
      float* dst = part + ((size_t(r) * nh + h0 + hi) * splits + sp) * (HD + 2);
      if (lane == 0) {
        dst[0] = M;
        dst[1] = L;
      }
#pragma unroll
      for (int e = 0; e < DPL; ++e) dst[2 + lane * DPL + e] = out_v[e];
    }
  }
}

template <int HD, int G, bool FP8>
__global__ void __launch_bounds__(128)
    k_rel_attention_gqa(const float* __restrict__ q, const float* __restrict__ r_q, KvRef kv,
                        const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink, int nh,
                        int nkv, int d_rel, int rel_extent, int window, float scale, const DevParams* P,
                        float* __restrict__ part, int pos_add, int splits, int k_lo, int k_hi) {
  rel_attention_gqa_block<HD, G, FP8>(q, r_q, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, scale,
                                      P, part, pos_add, splits, k_lo, k_hi, blockIdx.x, blockIdx.y, blockIdx.z);
}

// rel_attention_seqs' grouped kernel: grid (the launch's rows, nkv, splits); a row's blocks k_rel_attention_gqa's of
// its sequence's own launch (the launch's row of q, r_q, sink and the partials; the sequence's position and cache).
template <int HD, int G, bool FP8>
__global__ void __launch_bounds__(128)
    k_rel_attention_gqa_seqs(const RelSeq* seqs, const float* __restrict__ q, const float* __restrict__ r_q,
                             const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink, int nh,
                             int nkv, int d_rel, int rel_extent, int window, float scale, float* __restrict__ part,
                             int splits) {
  const RelSeq s = seqs[blockIdx.x];
  if (s.rows <= 0) {
    pdl_trigger();
    return;
  }
  rel_attention_gqa_block<HD, G, FP8>(q, r_q, s.kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window,
                                      scale, s.P, part, -s.first, splits, 0, INT_MAX, blockIdx.x, blockIdx.y,
                                      blockIdx.z);
}

// A block's work for head h, split sp and the rows from r0: k_rel_attention_split's, and k_rel_attention_split_seqs'
// for its sequence (the same code in both kernels).
template <int HD, int RT>
__device__ __forceinline__ void rel_attention_split_block(
    const float* __restrict__ q, const float* __restrict__ r_q, const KvRef& kv, const float* __restrict__ rel_bias,
    const float* __restrict__ sink, int ld_sink, int nh, int nkv, int d_rel, int rel_extent, int window, int rows,
    float scale, const DevParams* P, float* __restrict__ part, int pos_add, int splits, int k_lo, int k_hi, int h,
    int sp, int r0) {
  pdl_trigger();
  constexpr int DPL = HD / 32;
  __shared__ float s_m[4][RT], s_l[4][RT];
  __shared__ float s_acc[4][RT][HD];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int kvh = h / (nh / nkv);
  const int base = P->position + pos_add;
  const int nrows = min(RT, rows - r0);

  int p[RT], ks[RT], ke[RT], lo = INT_MAX, hi = 0;
  float sink_v[RT];
  bool any_used = false;
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    p[i] = base + r0 + i;
    const int w_first = window > 0 ? max(0, p[i] - window + 1) : 0;
    const int first = max(w_first, k_lo);
    const int total = min(p[i] + 1, k_hi);
    const int span = max(0, total - first);
    const int used = span > 0 ? rel_splits_used(span, splits) : 0;
    if (i < nrows && sp < used) {
      any_used = true;
      const int chunk = (span + used - 1) / used;
      ks[i] = min(total, first + sp * chunk);
      ke[i] = min(total, ks[i] + chunk);
      if (ks[i] < ke[i]) {
        lo = min(lo, ks[i]);
        hi = max(hi, ke[i]);
      }
      sink_v[i] = sink[size_t(r0 + i) * ld_sink + h];
    } else {
      ks[i] = ke[i] = 0;
      sink_v[i] = 0.f;
    }
  }
  if (!any_used) return;

  float qv[RT][DPL], acc[RT][DPL], m[RT], l[RT];
  float rv_lane[RT];  // holds r_q[row, h, lane] when d_rel <= 32
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    m[i] = -INFINITY;
    l[i] = 0.f;
    rv_lane[i] = (i < nrows && lane < d_rel) ? r_q[(size_t(r0 + i) * nh + h) * d_rel + lane] : 0.f;
#pragma unroll
    for (int e = 0; e < DPL; ++e) {
      acc[i][e] = 0.f;
      qv[i][e] = i < nrows ? q[(size_t(r0 + i) * nh + h) * HD + lane * DPL + e] : 0.f;
    }
  }

  const bool is_fp8 = kv.fp8();
  for (int j = lo < hi ? lo + ((warp - lo) & 3) : hi; j < hi; j += 4) {
    const int cell = kv.slot_of(j);
    float kf[DPL], vf[DPL];
    if (is_fp8) rel_load_kv<DPL, true>(kv, cell, kvh, nkv, HD, lane, kf, vf);
    else rel_load_kv<DPL, false>(kv, cell, kvh, nkv, HD, lane, kf, vf);

#pragma unroll
    for (int i = 0; i < RT; ++i) {
      if (i >= nrows) break;
      if (j < ks[i] || j >= ke[i]) continue;
      float d = 0.f;
#pragma unroll
      for (int e = 0; e < DPL; ++e) d = __fmaf_rn(qv[i][e], kf[e], d);
      float rb = 0.f;
      const int dist = p[i] - j;
      if (dist >= 0 && dist < rel_extent) {
        const float* br = rel_bias + size_t(dist) * d_rel;
        if (d_rel <= 32) {
          if (lane < d_rel) rb = __fmul_rn(__ldg(br + lane), rv_lane[i]);
        } else {
          const float* rr = r_q + (size_t(r0 + i) * nh + h) * d_rel;
          for (int di = lane; di < d_rel; di += 32) rb = __fmaf_rn(__ldg(br + di), rr[di], rb);
        }
      }
      const float s = __fsub_rn(__fmaf_rn(warp_sum(d), scale, warp_sum(rb)), sink_v[i]);
      const float nm = fmaxf(m[i], s);
      const float ew = m[i] == -INFINITY ? 0.f : __expf(__fsub_rn(m[i], nm));
      const float w = __expf(__fsub_rn(s, nm));
      l[i] = __fmaf_rn(l[i], ew, w);
#pragma unroll
      for (int e = 0; e < DPL; ++e) acc[i][e] = __fmaf_rn(w, vf[e], __fmul_rn(acc[i][e], ew));
      m[i] = nm;
    }
  }

  // Fixed warp order 0..3 -> split partial.
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    if (i >= nrows) break;
    if (lane == 0) {
      s_m[warp][i] = m[i];
      s_l[warp][i] = l[i];
    }
#pragma unroll
    for (int e = 0; e < DPL; ++e) s_acc[warp][i][lane * DPL + e] = acc[i][e];
  }
  __syncthreads();

  if (warp == 0) {
#pragma unroll
    for (int i = 0; i < RT; ++i) {
      if (i >= nrows) break;
      const int w_first = window > 0 ? max(0, p[i] - window + 1) : 0;
      const int first = max(w_first, k_lo);
      const int total = min(p[i] + 1, k_hi);
      const int span = max(0, total - first);
      const int used = span > 0 ? rel_splits_used(span, splits) : 0;
      if (sp >= used) continue;
      float M = -INFINITY;
#pragma unroll
      for (int w = 0; w < 4; ++w) M = fmaxf(M, s_m[w][i]);
      float L = 0.f;
      float out_v[DPL];
#pragma unroll
      for (int e = 0; e < DPL; ++e) out_v[e] = 0.f;
      if (M != -INFINITY) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          if (s_m[w][i] == -INFINITY) continue;
          const float f = __expf(__fsub_rn(s_m[w][i], M));
          L = __fmaf_rn(s_l[w][i], f, L);
#pragma unroll
          for (int e = 0; e < DPL; ++e) out_v[e] = __fmaf_rn(s_acc[w][i][lane * DPL + e], f, out_v[e]);
        }
      }
      float* dst = part + ((size_t(r0 + i) * nh + h) * splits + sp) * (HD + 2);
      if (lane == 0) {
        dst[0] = M;
        dst[1] = L;
      }
#pragma unroll
      for (int e = 0; e < DPL; ++e) dst[2 + lane * DPL + e] = out_v[e];
    }
  }
}

template <int HD, int RT>
__global__ void __launch_bounds__(128) k_rel_attention_split(const float* __restrict__ q, const float* __restrict__ r_q,
                                                             KvRef kv, const float* __restrict__ rel_bias,
                                                             const float* __restrict__ sink, int ld_sink, int nh,
                                                             int nkv, int d_rel, int rel_extent, int window, int rows,
                                                             float scale, const DevParams* P, float* __restrict__ part,
                                                             int pos_add, int splits, int k_lo, int k_hi) {
  rel_attention_split_block<HD, RT>(q, r_q, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows,
                                    scale, P, part, pos_add, splits, k_lo, k_hi, blockIdx.x, blockIdx.y,
                                    blockIdx.z * RT);
}

// rel_attention_seqs' per-head kernel: grid (nh, splits, the launch's rows); a row's blocks k_rel_attention_split's
// with one row a block (which gives a row the bits its sequence's own launch does, four rows a block there), the
// launch's row of q, r_q, sink and the partials, the sequence's position and cache.
template <int HD>
__global__ void __launch_bounds__(128)
    k_rel_attention_split_seqs(const RelSeq* seqs, const float* __restrict__ q, const float* __restrict__ r_q,
                               const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink, int nh,
                               int nkv, int d_rel, int rel_extent, int window, int rows, float scale,
                               float* __restrict__ part, int splits) {
  const RelSeq s = seqs[blockIdx.z];
  if (s.rows <= 0) {
    pdl_trigger();
    return;
  }
  rel_attention_split_block<HD, 1>(q, r_q, s.kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows,
                                   scale, s.P, part, -s.first, splits, 0, INT_MAX, blockIdx.x, blockIdx.y,
                                   blockIdx.z);
}

// A block's work for head h of row r: k_rel_attention_combine's, and k_rel_attention_combine_seqs' for its sequence
// (the same code in both kernels).
template <bool Q8>
__device__ __forceinline__ void rel_attention_combine_block(const float* __restrict__ part,
                                                            const float* __restrict__ gate, int ld_gate, int nh,
                                                            int hd, int window, int splits, const DevParams* P,
                                                            int pos_add, const Out& out, int ld_out, int h, int r) {
  pdl_trigger();
  const int d = threadIdx.x;
  const int p = P->position + pos_add + r;
  const int first = window > 0 ? max(0, p - window + 1) : 0;
  const int used = rel_splits_used(max(0, p + 1 - first), splits);
  const float* pr = part + (size_t(r) * nh + h) * splits * (hd + 2);
  const float g = gate ? gate[size_t(r) * ld_gate + h * hd + d] : 0.f;

  // Virtual sink sits at logit 0 with zero value contribution.
  float M = 0.f;
  for (int s = 0; s < used; ++s) M = fmaxf(M, pr[s * (hd + 2)]);
  float L = __expf(__fsub_rn(0.f, M));
  float A = 0.f;
  for (int s = 0; s < used; ++s) {
    const float ms = pr[s * (hd + 2)];
    if (ms == -INFINITY) continue;
    const float f = __expf(__fsub_rn(ms, M));
    L = __fmaf_rn(pr[s * (hd + 2) + 1], f, L);
    A = __fmaf_rn(pr[s * (hd + 2) + 2 + d], f, A);
  }
  float o = L > 0.f ? A / L : 0.f;
  if (gate) o *= sigm(g);
  if constexpr (Q8) {
    put_q8(out, r, (h * hd + d) / 32, o);  // each warp owns a complete group within its head
  } else {
    put(out, size_t(r) * ld_out + h * hd + d, size_t(r) * nh * hd + h * hd + d, o);
  }
}

template <bool Q8>
__global__ void k_rel_attention_combine(const float* __restrict__ part, const float* __restrict__ gate, int ld_gate,
                                        int nh, int hd, int window, int splits, const DevParams* P, int pos_add,
                                        Out out, int ld_out) {
  rel_attention_combine_block<Q8>(part, gate, ld_gate, nh, hd, window, splits, P, pos_add, out, ld_out, blockIdx.x,
                                  blockIdx.y);
}

// rel_attention_seqs' combine: grid (nh, the launch's rows); a row's blocks k_rel_attention_combine's of its
// sequence's own launch (the launch's row of the partials, gate and out; the sequence's position).
template <bool Q8>
__global__ void k_rel_attention_combine_seqs(const RelSeq* seqs, const float* __restrict__ part,
                                             const float* __restrict__ gate, int ld_gate, int nh, int hd, int window,
                                             int splits, Out out, int ld_out) {
  const RelSeq s = seqs[blockIdx.y];
  if (s.rows <= 0) {
    pdl_trigger();
    return;
  }
  rel_attention_combine_block<Q8>(part, gate, ld_gate, nh, hd, window, splits, s.P, -s.first, out, ld_out,
                                  blockIdx.x, blockIdx.y);
}

__global__ void k_rel_attention_combine_win(const float* __restrict__ part, const float* __restrict__ gate, int ld_gate,
                                            int nh, int hd, int window, int splits, const DevParams* P, int pos_add,
                                            int k_lo, int k_hi, int first_win, int last_win, float* __restrict__ state,
                                            Out out, int ld_out) {
  pdl_trigger();
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int p = P->position + pos_add + r;
  const int w_first = window > 0 ? max(0, p - window + 1) : 0;
  const int first = max(w_first, k_lo);
  const int total = min(p + 1, k_hi);
  const int span = max(0, total - first);
  const int used = span > 0 ? rel_splits_used(span, splits) : 0;
  const float* pr = part + (size_t(r) * nh + h) * splits * (hd + 2);
  float* st = state + (size_t(r) * nh + h) * kFlashStateFloats(hd);

  float M = first_win ? -INFINITY : st[0];
  for (int s = 0; s < used; ++s) M = fmaxf(M, pr[s * (hd + 2)]);
  if (last_win) M = fmaxf(M, 0.f);  // virtual sink at logit 0

  float L = last_win ? __expf(__fsub_rn(0.f, M)) : 0.f;
  float A = 0.f;
  if (!first_win && st[0] != -INFINITY) {
    const float fp = __expf(__fsub_rn(st[0], M));
    L = __fmaf_rn(st[1], fp, L);
    A = __fmaf_rn(st[2 + d], fp, A);
  }
  for (int s = 0; s < used; ++s) {
    const float ms = pr[s * (hd + 2)];
    if (ms == -INFINITY) continue;
    const float f = __expf(__fsub_rn(ms, M));
    L = __fmaf_rn(pr[s * (hd + 2) + 1], f, L);
    A = __fmaf_rn(pr[s * (hd + 2) + 2 + d], f, A);
  }

  if (!last_win) {
    if (d == 0) {
      st[0] = M;
      st[1] = L;
    }
    st[2 + d] = A;
    return;
  }
  float o = L > 0.f ? A / L : 0.f;
  if (gate) o *= sigm(gate[size_t(r) * ld_gate + h * hd + d]);
  put(out, size_t(r) * ld_out + h * hd + d, size_t(r) * nh * hd + h * hd + d, o);
}

constexpr int kRelRoundTile = 16, kRelRoundWarps = 8, kRelRoundAhead = 4;
// A row whose splits each hold this many key tiles or more is a long row of k_rel_round_gqa: its blocks' time is
// the keys they read, not their latency (RelRoundCtas).
constexpr int kRelRoundLongTiles = 8;

__device__ __forceinline__ int rel_round_used(int first, int p, int splits) {
  return min(splits, p / kRelRoundTile - first / kRelRoundTile + 1);
}

// The blocks k_rel_round_gqa deals a row's splits of one KV head over: `brief` for a row of short splits, `stream`
// for a long row (kRelRoundLongTiles); the grid's z is the larger (rel_round_ctas).
struct RelRoundCtas {
  int brief, stream;
};

// The far keys of a round's row (option attn_round_far): the key tiles of kRelRoundFarTile keys of a layer without
// a sliding window that lie wholly beyond the bias extent of a row at position p, the tiles [0,
// rel_round_far_tiles), none of whose pairs with the row takes a bias.  The row takes them on tensor cores
// (k_rel_round_far) where they number `least` or more, and no key that way otherwise: by its own position alone,
// so its keys divide the same way in a round of any rows, in a round of several sequences and in a round of its
// own.  least 0: no row of the launch takes any.
constexpr int kRelRoundFarTile = 32;
__host__ __device__ inline int rel_round_far_tiles(int p, int rel_extent, int least) {
  const int n = (p - rel_extent + 1) / kRelRoundFarTile;
  return least > 0 && n >= least ? n : 0;
}

// A row's far tiles are dealt to kRelRoundFarSplits far splits, tile i to split i % kRelRoundFarSplits, each split's
// tiles in their order one online softmax, whatever the GPU and the launch's rows.  RelRoundFar: where a launch's far
// partials are (a row's kRelRoundFarSplits for each head: [maxima][sums][numerators: split x 128]; after the near
// partials in the round's buffer) and its `least`; null and 0 in a launch without the far kernel.
constexpr int kRelRoundFarSplits = 16;
struct RelRoundFar {
  float* part;
  int least;
};

// A row's first near key (the key after its far tiles, or its window's first) and the far splits that hold its far
// tiles.
struct RelRoundSpan {
  int first, far_used;
};
__device__ __forceinline__ RelRoundSpan rel_round_span(int p, int rel_extent, int window, int least) {
  if (window > 0) return {max(0, p - window + 1), 0};
  const int tiles = rel_round_far_tiles(p, rel_extent, least);
  return {tiles * kRelRoundFarTile, min(tiles, kRelRoundFarSplits)};
}

// One warp finishes a head. Read the published partials through L2, including when a different CTA wrote them
// earlier in this launch. The same lane owns splits {lane, lane + 32} irrespective of the finishing CTA or round size;
// the lanes 16..31, whose second split no launch has (kAttnRelMaxSplits), own the row's far split lane - 16 as
// theirs (k_rel_round_far's partials, complete before a warp gets here): the near partials in their order, then
// the far ones in theirs.
__device__ __forceinline__ void rel_round_output(const float* part, const float* gate, int ld_gate, int nh, int row,
                                                 int h, int splits, int used, const float* far_part, int far_used,
                                                 Out out, int ld_out) {
  constexpr int hd = 128;
  const int lane = threadIdx.x & 31;
  const float* pr = part + (size_t(row) * nh + h) * splits * (hd + 2);
  const float* fr = far_used > 0 ? far_part + (size_t(row) * nh + h) * kRelRoundFarSplits * (hd + 2) : nullptr;
  const float ms0 = lane < used ? __ldcg(pr + lane) : -INFINITY;
  const float ls0 = lane < used ? __ldcg(pr + splits + lane) : 0.f;
  const int lane1 = lane + 32, far1 = lane - 16;
  const bool has_far = far1 >= 0 && far1 < far_used;
  const float ms1 = lane1 < used ? __ldcg(pr + lane1) : has_far ? __ldcg(fr + far1) : -INFINITY;
  const float ls1 = lane1 < used ? __ldcg(pr + splits + lane1) : has_far ? __ldcg(fr + kRelRoundFarSplits + far1) : 0.f;
  float M = fmaxf(0.f, fmaxf(ms0, ms1));  // virtual zero-valued sink at logit 0
#pragma unroll
  for (int k = 16; k; k >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, k));
  const float w0 = lane < used ? __expf(__fsub_rn(ms0, M)) : 0.f;
  const float w1 = lane1 < used || has_far ? __expf(__fsub_rn(ms1, M)) : 0.f;
  const float L = __fadd_rn(warp_sum(__fadd_rn(__fmul_rn(ls0, w0), __fmul_rn(ls1, w1))), __expf(-M));
  float acc[4] = {};
  const int n0 = min(used, 32);
#pragma unroll 4
  for (int s = 0; s < n0; ++s) {
    const float f = __shfl_sync(0xffffffffu, w0, s);
    const float* a = pr + 2 * splits + s * hd + lane;
#pragma unroll
    for (int g = 0; g < 4; ++g) acc[g] = __fmaf_rn(__ldcg(a + g * 32), f, acc[g]);
  }
#pragma unroll 4
  for (int s = 32; s < used; ++s) {
    const float f = __shfl_sync(0xffffffffu, w1, s - 32);
    const float* a = pr + 2 * splits + s * hd + lane;
#pragma unroll
    for (int g = 0; g < 4; ++g) acc[g] = __fmaf_rn(__ldcg(a + g * 32), f, acc[g]);
  }
#pragma unroll 4
  for (int s = 0; s < far_used; ++s) {
    const float f = __shfl_sync(0xffffffffu, w1, 16 + s);
    const float* a = fr + 2 * kRelRoundFarSplits + s * hd + lane;
#pragma unroll
    for (int g = 0; g < 4; ++g) acc[g] = __fmaf_rn(__ldcg(a + g * 32), f, acc[g]);
  }
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int col = h * hd + g * 32 + lane;
    float o = L > 0.f ? acc[g] / L : 0.f;
    if (gate) o *= sigm(gate[size_t(row) * ld_gate + col]);
    if (out.q8) put_q8(out, row, col / 32, o);
    else put(out, size_t(row) * ld_out + col, size_t(row) * nh * hd + col, o);
  }
}

__global__ void k_rel_round_combine(const float* part, const float* gate, int ld_gate, int nh, int rel_extent,
                                    int window, int splits, const DevParams* P, int pos_add, RelRoundFar round_far,
                                    Out out, int ld_out) {
  pdl_trigger();
  const int row = blockIdx.y, warp = threadIdx.x >> 5;
  const int p = P->position + pos_add + row;
  const RelRoundSpan span = rel_round_span(p, rel_extent, window, round_far.least);
  rel_round_output(part, gate, ld_gate, nh, row, blockIdx.x * 3 + warp, splits,
                   rel_round_used(span.first, p, splits), round_far.part, span.far_used, out, ld_out);
}

// rel_attention_seqs' reducer where the launch has no counters: grid (nkv, the launch's rows); a row's blocks
// k_rel_round_combine's of its sequence's own launch (the launch's row of the partials, gate and out; the
// sequence's position).
__global__ void k_rel_round_combine_seqs(const RelSeq* seqs, const float* part, const float* gate, int ld_gate, int nh,
                                         int rel_extent, int window, int splits, RelRoundFar round_far, Out out,
                                         int ld_out) {
  pdl_trigger();
  const int row = blockIdx.y, warp = threadIdx.x >> 5;
  const RelSeq s = seqs[row];
  if (s.rows <= 0) return;
  const int p = s.P->position + row - s.first;
  const RelRoundSpan span = rel_round_span(p, rel_extent, window, round_far.least);
  rel_round_output(part, gate, ld_gate, nh, row, blockIdx.x * 3 + warp, splits,
                   rel_round_used(span.first, p, splits), round_far.part, span.far_used, out, ld_out);
}

// A lane's four values of a key's K and V as loaded; rel_round_widen makes of them what rel_load_kv<4, FP8> does.
template <bool FP8>
struct RelRoundRaw {
  uint32_t k, v;
  float ks, vs;
};
template <>
struct RelRoundRaw<false> {
  uint2 k, v;
};

template <bool FP8>
__device__ __forceinline__ void rel_round_load(const KvRef& kv, int cell, int kvh, int nkv, int lane,
                                               RelRoundRaw<FP8>& w) {
  const size_t at = (size_t(cell) * nkv + kvh) * 128 + lane * 4;
  if constexpr (FP8) {
    w.ks = kv.kscales(cell)[size_t(cell) * nkv + kvh];
    w.vs = kv.vscales(cell)[size_t(cell) * nkv + kvh];
    w.k = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(kv.k) + at);
    w.v = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(kv.v) + at);
  } else {
    w.k = *reinterpret_cast<const uint2*>(static_cast<const kv16*>(kv.k) + at);
    w.v = *reinterpret_cast<const uint2*>(static_cast<const kv16*>(kv.v) + at);
  }
}

template <bool FP8>
__device__ __forceinline__ void rel_round_widen(const RelRoundRaw<FP8>& w, float (&k)[4], float (&v)[4]) {
  if constexpr (FP8) {
    e4m3x4_to_float(w.k, k);
    e4m3x4_to_float(w.v, v);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      k[e] *= w.ks;
      v[e] *= w.vs;
    }
  } else {
    const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&w.k.x));
    const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&w.k.y));
    const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&w.v.x));
    const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&w.v.y));
    k[0] = k0.x, k[1] = k0.y, k[2] = k1.x, k[3] = k1.y;
    v[0] = v0.x, v[1] = v0.y, v[2] = v1.x, v[3] = v1.y;
  }
}

__device__ __forceinline__ void rel_round_acc_add(float (&a)[4], float& m, float& l, const float (&q)[4], float r,
                                                  float sink, const float (&k)[4], const float (&v)[4], float bias,
                                                  float scale) {
  float d = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) d = __fmaf_rn(q[e], k[e], d);
  // Scale each lane's QK contribution before adding its relative term: one FP32 warp sum for the whole logit.
  const float s = __fsub_rn(warp_sum(__fmaf_rn(d, scale, __fmul_rn(r, bias))), sink);
  // At short contexts a stripe has just one or two keys. Its first key needs no exponential or rescale.
  if (m == -INFINITY) {
    m = s;
    l = 1.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) a[e] = v[e];
  } else if (s > m) {
    const float f = __expf(__fsub_rn(m, s));
    l = __fmaf_rn(l, f, 1.f);
#pragma unroll
    for (int e = 0; e < 4; ++e) a[e] = __fmaf_rn(a[e], f, v[e]);
    m = s;
  } else {
    const float f = __expf(__fsub_rn(s, m));
    l = __fadd_rn(l, f);
#pragma unroll
    for (int e = 0; e < 4; ++e) a[e] = __fmaf_rn(v[e], f, a[e]);
  }
}

// rel_round_acc_add in parts, for the lean key loop (option attn_round_lean), which sums the logits of several
// (key, head) pairs at a time: each part the operations of rel_round_acc_add on the same values.
//
// warp_sum of each of x[0..N), the trees level by level and two trees to a register after their first level: a
// tree's lanes i and i ^ 16 hold the same value then, so x[2i]'s goes on in lanes 0..15 and x[2i + 1]'s in lanes
// 16..31 (the adds a lane does are those warp_sum does in that lane, and warp_sum leaves every lane the same sum);
// a last shuffle hands each half the other's sum.
template <int N>
__device__ __forceinline__ void rel_round_sums(float (&x)[N], int lane) {
  constexpr int P = (N + 1) / 2;
  float y[N], z[P], t[P];
#pragma unroll
  for (int i = 0; i < N; ++i) y[i] = __shfl_xor_sync(0xffffffffu, x[i], 16);
#pragma unroll
  for (int i = 0; i < N; ++i) x[i] = __fadd_rn(x[i], y[i]);
#pragma unroll
  for (int p = 0; p < P; ++p) z[p] = (2 * p + 1 < N && lane >= 16) ? x[2 * p + 1 < N ? 2 * p + 1 : 2 * p] : x[2 * p];
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
    for (int p = 0; p < P; ++p) t[p] = __shfl_xor_sync(0xffffffffu, z[p], o);
#pragma unroll
    for (int p = 0; p < P; ++p) z[p] = __fadd_rn(z[p], t[p]);
  }
#pragma unroll
  for (int p = 0; p < P; ++p) {
    if (2 * p + 1 < N) {
      const float other = __shfl_xor_sync(0xffffffffu, z[p], 16);
      x[2 * p] = lane < 16 ? z[p] : other;
      x[2 * p + 1] = lane < 16 ? other : z[p];
    } else {
      x[2 * p] = z[p];
    }
  }
}
// The exponential of the update of a head at running maximum m by a key of logit s: of the smaller minus the larger,
// which is the rounded difference with a minus sign either way (a rounded difference changes sign with its operands'
// order, and a difference of zero has the exponential 1 with either sign).
__device__ __forceinline__ float rel_round_factor(float m, float s) { return __expf(-fabsf(__fsub_rn(s, m))); }
// The update of a head that has had a key (m is not -INFINITY) by a key of logit s and f = rel_round_factor(m, s):
// the operations of rel_round_acc_add's two last branches, those of the branch that applies kept.
__device__ __forceinline__ void rel_round_take(float (&a)[4], float& m, float& l, float s, float f,
                                               const float (&v)[4]) {
  const bool up = s > m;
  l = up ? __fmaf_rn(l, f, 1.f) : __fadd_rn(l, f);
#pragma unroll
  for (int e = 0; e < 4; ++e) a[e] = up ? __fmaf_rn(a[e], f, v[e]) : __fmaf_rn(v[e], f, a[e]);
  m = up ? s : m;
}

// A lane holds four adjacent head dimensions and one component of the 16-dimensional relative query.
struct RelRoundHead {
  float q[4], a[4], r, sink, m, l;

  __device__ __forceinline__ void add(const float (&k)[4], const float (&v)[4], float bias, float scale) {
    rel_round_acc_add(a, m, l, q, r, sink, k, v, bias, scale);
  }
  // The lane's term of a key's logit: what rel_round_acc_add sums over the warp.
  __device__ __forceinline__ float term(const float (&k)[4], float bias, float scale) const {
    float d = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) d = __fmaf_rn(q[e], k[e], d);
    return __fmaf_rn(d, scale, __fmul_rn(r, bias));
  }
};

// The lean key loop's step for N keys in a row (1 or 2) of heads that have each had a key: the keys' N x 3 logits
// summed abreast, then the keys in their order, a key's three exponentials abreast.  rel_round_acc_add's values.
template <int N>
__device__ __forceinline__ void rel_round_keys(RelRoundHead (&head)[3], const float (&k)[N][4],
                                               const float (&v)[N][4], const float (&bias)[N], float scale,
                                               int lane) {
  constexpr int heads = 3;
  float s[N * heads];
#pragma unroll
  for (int u = 0; u < N; ++u) {
#pragma unroll
    for (int h = 0; h < heads; ++h) s[u * heads + h] = head[h].term(k[u], bias[u], scale);
  }
  rel_round_sums<N * heads>(s, lane);
#pragma unroll
  for (int u = 0; u < N; ++u) {
    float f[heads];
#pragma unroll
    for (int h = 0; h < heads; ++h) {
      s[u * heads + h] = __fsub_rn(s[u * heads + h], head[h].sink);
      f[h] = rel_round_factor(head[h].m, s[u * heads + h]);
    }
#pragma unroll
    for (int h = 0; h < heads; ++h) rel_round_take(head[h].a, head[h].m, head[h].l, s[u * heads + h], f[h], v[u]);
  }
}

// A block shares one load and dequantization of K and V between a KV head's three query heads for one row (2 blocks
// an SM, no spills, no shared memory read in the key loop).  A round's rows (up to FLYX_MAX_WIDE_ROWS, of one
// sequence or of several) are blocks of their own that share K and V through L2, a row's math the same whatever rows
// run beside it (Gate 4).
// A row owns absolute 16-key tiles starting with the tile containing its first visible key. Tile i goes to
// slot i % splits (i relative to that first tile), and key j goes to warp j % 8.
// A block's work for row `row` and KV head kvh: k_rel_round_gqa's, and k_rel_round_gqa_seqs' for its sequence (the
// same code in both kernels).  The row's splits are dealt over blocks: of n blocks, block cta takes the splits cta,
// cta + n, ... one after the other, each split's partial what a block of its own makes of it; n is the launch's
// count for the row's kind, a long row's (kRelRoundLongTiles) or a short one's (RelRoundCtas: any count gives the
// same partials), and the grid's blocks past n do nothing.
// Lean (option attn_round_lean): the key loop without a test a key.  A split's keys in range are a run of the
// warp's keys (only the row's first tile has keys before its first, only its last tile keys after its position), so
// the loop takes that run: its first key by rel_round_acc_add as it is (a head's first key takes no exponential),
// the others two at a time by rel_round_keys, their slots in the cache stepped from key to key instead of divided
// out (caches whose slots step so: rel_round_steps).  The same operations on the same values in the same order as
// the loop with its tests: the same bits.
// round_far: in a launch with the far kernel (option attn_round_far) a row whose far tiles that kernel took starts at
// the key after them (rel_round_span), and the warps that finish it merge its far partials after these
// (rel_round_output); where the launch is a programmatic dependent of the far kernel's, they wait for that kernel
// first (pdl_wait).
// Everything a block reads before that wait is written before the far kernel starts (launch_rel_round: the far
// kernel is an ordinary launch after the prep), and the far partials are read after it alone.
template <bool FP8, bool Lean>
__device__ __forceinline__ void rel_round_gqa_block(const float* q, const float* r_q, const KvRef& kv,
                                                    const float* rel_bias, const float* sink, int ld_sink,
                                                    const float* gate, int ld_gate, int nh, int nkv, int rel_extent,
                                                    int window, float scale, const DevParams* P, int pos_add,
                                                    float* part, int splits, int* counts, const Out& out, int ld_out,
                                                    int row, int kvh, int cta, RelRoundCtas dealt,
                                                    RelRoundFar round_far) {
  pdl_trigger();
  constexpr int hd = 128, heads = 3;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int p = P->position + pos_add + row;
  const RelRoundSpan span = rel_round_span(p, rel_extent, window, round_far.least);
  const int first = span.first, first_tile = first / kRelRoundTile;
  const int used = rel_round_used(first, p, splits);
  const int ctas = p / kRelRoundTile - first_tile + 1 >= splits * kRelRoundLongTiles ? dealt.stream : dealt.brief;
  if (cta >= min(used, ctas)) return;

  __shared__ float2 s_ml[heads][kRelRoundWarps];
  __shared__ alignas(16) float s_numer[heads][kRelRoundWarps][hd];

  RelRoundHead head[heads];
#pragma unroll
  for (int h = 0; h < heads; ++h) {
    const int hh = kvh * heads + h;
    const size_t at = size_t(row) * nh + hh;
    auto& z = head[h];
    z.r = lane < 16 ? r_q[at * 16 + lane] : 0.f;
    z.sink = sink[size_t(row) * ld_sink + hh];
#pragma unroll
    for (int e = 0; e < 4; ++e) z.q[e] = q[at * hd + lane * 4 + e];
  }

  // The warp's keys n = 0, 1, ... of split sp: tile first_tile + sp + (n / 2) splits, offset (n % 2) 8, in the order
  // of the tiles and their offsets. kRelRoundAhead keys' loads are in flight while a key's sums run.
  static_assert(kRelRoundTile == 2 * kRelRoundWarps, "a tile is two keys a warp");
  const int last_tile = p / kRelRoundTile;
  auto keys_of = [&](int sp) { return 2 * ((last_tile - first_tile - sp) / splits + 1); };  // sp < used
  auto key_at = [&](int sp, int n) {
    return (first_tile + sp + (n >> 1) * splits) * kRelRoundTile + (n & 1) * kRelRoundWarps + warp;
  };
  auto bias_of = [&](int j) {
    const int dist = p - j;
    return dist < rel_extent && lane < 16 ? __ldg(rel_bias + size_t(dist) * 16 + lane) : 0.f;
  };
  RelRoundRaw<FP8> ahead[kRelRoundAhead]{};
  float bias_ahead[kRelRoundAhead] = {};

  // The lean loop's run of a split: `count` keys in range from the warp's key n_lo on, and the next of them to
  // load: its position jn, its slot sn, whether it is its tile's second key of the warp, and how many are left.
  // From a tile's first key of the warp to its second is 8 positions, from there to the first of the split's next
  // tile `hop`; a ring's slot past its end is `ring_mod` slots too far (KvRef::slot_of; rel_round_steps: the
  // caches whose slots step so).
  const int hop = splits * kRelRoundTile - kRelRoundWarps;
  const int ring_mod = kv.ring - kv.ring_pad;
  int n_lo = 0, count = 0, jn = 0, sn = 0, odd = 0, left = 0;
  auto load_next = [&](RelRoundRaw<FP8>& w, float& bias) {
    if (left <= 0) return;
    rel_round_load<FP8>(kv, sn, kvh, nkv, lane, w);
    bias = bias_of(jn);
    const int step = odd ? hop : kRelRoundWarps;
    jn += step;
    sn += step;
    if (kv.ring > 0 && sn >= kv.ring) sn -= ring_mod;
    odd ^= 1;
    --left;
  };
  // A split's first loads.
  auto begin = [&](int sp) {
    const int n_keys = keys_of(sp);
    if constexpr (Lean) {
      int n_hi = n_keys - 1;
      n_lo = key_at(sp, 0) >= first ? 0 : key_at(sp, 1) >= first ? 1 : 2;
      if (key_at(sp, n_hi) > p) n_hi -= key_at(sp, n_hi - 1) > p ? 2 : 1;
      count = max(0, n_hi - n_lo + 1);
      left = count;
      jn = key_at(sp, n_lo);
      sn = kv.slot_of(jn);
      odd = n_lo & 1;
#pragma unroll
      for (int d = 0; d < kRelRoundAhead; ++d) load_next(ahead[d], bias_ahead[d]);
    } else {
#pragma unroll
      for (int d = 0; d < kRelRoundAhead; ++d) {
        const int j = key_at(sp, d);
        if (d < n_keys && j >= first && j <= p) rel_round_load<FP8>(kv, kv.slot_of(j), kvh, nkv, lane, ahead[d]);
      }
    }
  };
  // The lean loop's next two keys, or its last one, out of their places in the lookahead (which take the next keys
  // to load).
  auto pair = [&](RelRoundRaw<FP8>& a0, float& b0, RelRoundRaw<FP8>& a1, float& b1) {
    float k[2][4], v[2][4];
    rel_round_widen<FP8>(a0, k[0], v[0]);
    rel_round_widen<FP8>(a1, k[1], v[1]);
    const float bias[2] = {b0, b1};
    load_next(a0, b0);
    load_next(a1, b1);
    rel_round_keys<2>(head, k, v, bias, scale, lane);
  };
  auto single = [&](const RelRoundRaw<FP8>& a0, float b0) {
    float k[1][4], v[1][4];
    rel_round_widen<FP8>(a0, k[0], v[0]);
    const float bias[1] = {b0};
    rel_round_keys<1>(head, k, v, bias, scale, lane);
  };

  begin(cta);
  for (int sp = cta;;) {
#pragma unroll
    for (int h = 0; h < heads; ++h) {
      head[h].m = -INFINITY;
      head[h].l = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) head[h].a[e] = 0.f;
    }
    if constexpr (Lean) {
      if (count > 0) {
        {
          const RelRoundRaw<FP8> w = ahead[0];
          const float bias = bias_ahead[0];
          load_next(ahead[0], bias_ahead[0]);
          float k[4], v[4];
          rel_round_widen<FP8>(w, k, v);
#pragma unroll
          for (int h = 0; h < heads; ++h) head[h].add(k, v, bias, scale);
        }
        if (head[0].m == -INFINITY || head[1].m == -INFINITY || head[2].m == -INFINITY) {
          // A first logit of -INFINITY leaves its head without a key: the split's other keys by rel_round_acc_add.
          for (int u = 1; u < count; ++u) {
            const int j = key_at(sp, n_lo + u);
            RelRoundRaw<FP8> w;
            rel_round_load<FP8>(kv, kv.slot_of(j), kvh, nkv, lane, w);
            float k[4], v[4];
            rel_round_widen<FP8>(w, k, v);
            const float bias = bias_of(j);
#pragma unroll
            for (int h = 0; h < heads; ++h) head[h].add(k, v, bias, scale);
          }
        } else {
          // Key u of the run waits in the lookahead's place u % 4.
          int u = 1;
          for (; u + 3 < count; u += 4) {
            pair(ahead[1], bias_ahead[1], ahead[2], bias_ahead[2]);
            pair(ahead[3], bias_ahead[3], ahead[0], bias_ahead[0]);
          }
          const int rest = count - u;
          if (rest >= 2) pair(ahead[1], bias_ahead[1], ahead[2], bias_ahead[2]);
          if (rest == 3) single(ahead[3], bias_ahead[3]);
          else if (rest == 1) single(ahead[1], bias_ahead[1]);
        }
      }
    } else {
      const int n_keys = keys_of(sp);
      for (int n0 = 0; n0 < n_keys; n0 += kRelRoundAhead) {
#pragma unroll
        for (int d = 0; d < kRelRoundAhead; ++d) {
          const int n = n0 + d, j = key_at(sp, n), jn2 = key_at(sp, n + kRelRoundAhead);
          if (n >= n_keys) break;
          const RelRoundRaw<FP8> w = ahead[d];
          if (n + kRelRoundAhead < n_keys && jn2 >= first && jn2 <= p)
            rel_round_load<FP8>(kv, kv.slot_of(jn2), kvh, nkv, lane, ahead[d]);
          if (j < first || j > p) continue;
          float k[4], v[4];
          rel_round_widen<FP8>(w, k, v);
          const float bias = bias_of(j);
#pragma unroll
          for (int h = 0; h < heads; ++h) head[h].add(k, v, bias, scale);
        }
      }
    }
    // The block's next split: its first keys' loads in flight while this split's stripes are reduced.
    const int next = sp + ctas;
    if (next < used) begin(next);

#pragma unroll
    for (int h = 0; h < heads; ++h) {
      const auto& z = head[h];
      if (!lane) s_ml[h][warp] = make_float2(z.m, z.l);
      reinterpret_cast<float4*>(s_numer[h][warp])[lane] = make_float4(z.a[0], z.a[1], z.a[2], z.a[3]);
    }
    __syncthreads();

    // One warp per query head publishes its partial. Transpose the eight key stripes back to consecutive columns.
    if (warp < heads) {
      const int h = warp, hh = kvh * heads + h;
      const float2 stripe = s_ml[h][lane % kRelRoundWarps];
      float M = stripe.x;
#pragma unroll
      for (int k = kRelRoundWarps / 2; k; k >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, k));
      const float weight = M == -INFINITY ? 0.f : __expf(__fsub_rn(stripe.x, M));
      float L = __fmul_rn(stripe.y, weight);
#pragma unroll
      for (int k = kRelRoundWarps / 2; k; k >>= 1) L += __shfl_xor_sync(0xffffffffu, L, k);
      float* pr = part + (size_t(row) * nh + hh) * splits * (hd + 2);
      if (!lane) {
        pr[sp] = M;
        pr[splits + sp] = L;
      }
      float acc[4] = {};
#pragma unroll
      for (int w = 0; w < kRelRoundWarps; ++w) {
        const float f = __shfl_sync(0xffffffffu, weight, w);
#pragma unroll
        for (int g = 0; g < 4; ++g) acc[g] = __fmaf_rn(s_numer[h][w][g * 32 + lane], f, acc[g]);
      }
#pragma unroll
      for (int g = 0; g < 4; ++g) pr[2 * splits + sp * hd + g * 32 + lane] = acc[g];
    }
    if (next >= used) break;
    __syncthreads();  // the next split's stripes go where this one's were read
    sp = next;
  }
  if (!counts) return;

  // Every writer fences its partial stores device-wide before the block arrives; the block that arrives last fences
  // again before its warps read the others' partials (through L2: __ldcg). No block waits for another. Plain
  // atomics and fences, not <cuda/atomic>: on Windows that header brings in <windows.h>, whose macros collide.
  __threadfence();
  __syncthreads();
  __shared__ int finish;
  if (tid == 0) {
    int* count_all = counts + size_t(row) * nkv + kvh;
    const int took = (used - 1 - cta) / ctas + 1;  // the block's splits
    finish = atomicAdd(count_all, took) + took == used;
    if (finish) {
      __threadfence();
      *count_all = 0;  // zero between stream-ordered calls and graph replays
    }
  }
  __syncthreads();
  if (finish && warp < heads) {
    // Launched abreast of the far kernel (launch_rel_round), the row's far partials are complete once that
    // kernel is: no other block of this one waits.
    pdl_wait();
    rel_round_output(part, gate, ld_gate, nh, row, kvh * heads + warp, splits, used, round_far.part, span.far_used, out,
                     ld_out);
  }
}

// grid (rows, nkv, the larger of dealt's counts): a row's splits dealt over blocks (rel_round_gqa_block).
template <bool FP8, bool Lean>
__global__ void __launch_bounds__(32 * kRelRoundWarps, 2)
    k_rel_round_gqa(const float* q, const float* r_q, KvRef kv, const float* rel_bias, const float* sink, int ld_sink,
                    const float* gate, int ld_gate, int nh, int nkv, int rel_extent, int window, float scale,
                    const DevParams* P, int pos_add, float* part, int splits, int* counts, Out out, int ld_out,
                    RelRoundCtas dealt, RelRoundFar round_far) {
  rel_round_gqa_block<FP8, Lean>(q, r_q, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, rel_extent, window,
                                 scale, P, pos_add, part, splits, counts, out, ld_out, blockIdx.x, blockIdx.y,
                                 blockIdx.z, dealt, round_far);
}

// rel_attention_seqs' kernel at head dim 128, three query heads a KV head and relative dim 16: grid (the launch's
// rows, nkv, the larger of dealt's counts); a row's blocks k_rel_round_gqa's of its sequence's own launch (the
// launch's row of q, r_q, sink, gate, the partials, the counters and out; the sequence's position and cache).
template <bool FP8, bool Lean>
__global__ void __launch_bounds__(32 * kRelRoundWarps, 2)
    k_rel_round_gqa_seqs(const RelSeq* seqs, const float* q, const float* r_q, const float* rel_bias,
                         const float* sink, int ld_sink, const float* gate, int ld_gate, int nh, int nkv,
                         int rel_extent, int window, float scale, float* part, int splits, int* counts, Out out,
                         int ld_out, RelRoundCtas dealt, RelRoundFar round_far) {
  const RelSeq s = seqs[blockIdx.x];
  if (s.rows <= 0) {
    pdl_trigger();
    return;
  }
  rel_round_gqa_block<FP8, Lean>(q, r_q, s.kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, rel_extent, window,
                                 scale, s.P, -s.first, part, splits, counts, out, ld_out, blockIdx.x, blockIdx.y,
                                 blockIdx.z, dealt, round_far);
}

// A block of the far kernel: a KV head's three query heads, a warp a head's rows, kRelRoundFarRows of them; over an
// FP8 cache five warps more, which take the tiles' bytes to binary16 while the three compute (a tile's conversion is
// as long as its tensor-core work, so three warps doing both would take a tile twice as long).
constexpr int kRelRoundFarRows = 16;
__host__ __device__ constexpr int rel_round_far_threads(bool fp8) { return (fp8 ? 8 : 3) * 32; }

// The far kernel's shared memory: two sets of a K and a V tile, and the queries' staging.
constexpr size_t rel_round_far_smem() {
  constexpr int HD = 128, LD = HD + 8;
  return size_t(4 * kRelRoundFarTile + 3 * kRelRoundFarRows) * LD * sizeof(kv16);
}
static_assert(rel_round_far_smem() <= 48 * 1024,
              "the far kernel's dynamic shared memory is what every device gives a kernel that asks for no more");

// The far tiles of a round's rows (option attn_round_far; head dim 128, three query heads a KV head, no sliding
// window, a cache of a slot a position): a block's work for the rows [row0, row0 + nrows) of one sequence (16 at
// most), a KV head and one far split, k_rel_round_far's and k_rel_round_far_seqs' (the same code in both kernels).
// A warp holds a query head's rows, rounded to binary16, in registers; the block takes the split's tiles split,
// split + kRelRoundFarSplits, ... in their order, K and V of the next one arriving (cp.async; an FP8 tile's bytes
// through the registers of the block's other warps, which convert them as the prompt passes' kernels do, the bytes
// of the tile after it in flight meanwhile) while the three warps compute this one: QK^T
// on mma.m16n8k16 (binary16 values, float32 sums), each logit fma(sum, scale, -sink), the row's running maximum, the
// weights __expf(logit - maximum) summed in float32 and rounded to binary16 for PV on the tensor cores.  A row takes
// the tiles its own position gives it (rel_round_far_tiles): in a tile another row of the group has and it has not,
// its weights are zero and its maximum, sum and numerators stay as they were, so a row's partial is the same
// whatever rows share its block (an MMA's sum for a row and a key reads that row and that key alone).  The block
// leaves each of its rows that has a tile of the split one partial a head in `round_far` (maximum, sum, 128
// numerators); rel_round_output merges them after the near keys' partials.
template <bool FP8>
__device__ __forceinline__ void rel_round_far_block(unsigned char* sm_raw, const float* q, const KvRef& kv,
                                                    const float* sink, int ld_sink, int nh, int nkv, int rel_extent,
                                                    float scale, const DevParams* P, int pos_add, RelRoundFar round_far,
                                                    int row0, int nrows, int kvh, int split) {
  pdl_trigger();
  constexpr int HD = 128, KT = kRelRoundFarTile, LD = HD + 8, NT = HD / 8, ST = KT / 8, F = kRelRoundFarSplits;
  constexpr int RG = kRelRoundFarRows, TH = rel_round_far_threads(FP8);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool head = warp < 3;  // a warp with a query head's rows; the others only move K and V
  const int h = kvh * 3 + warp;
  const int p0 = P->position + pos_add + row0;
  // The far tiles of this lane's two rows (g and g + 8 of the group), and the block's: the group's last row has the
  // most.
  int tiles[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = g + 8 * half;
    tiles[half] = r < nrows ? rel_round_far_tiles(p0 + r, rel_extent, round_far.least) : 0;
  }
  const int most = rel_round_far_tiles(p0 + nrows - 1, rel_extent, round_far.least);
  const int n = most > split ? (most - 1 - split) / F + 1 : 0;
  if (n <= 0) return;

  // Tile i of the block in set i & 1.
  kv16(*Ks)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw);
  kv16(*Vs)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw + size_t(2 * KT) * LD * sizeof(kv16));
  kv16(*Qs)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw + size_t(4 * KT) * LD * sizeof(kv16));

  // An FP8 tile's bytes: 256 pieces of 16 dims of K and of V with their scales, in the registers of the warps
  // without a head (PER pieces a thread at most).
  constexpr int PIECES = KT * (HD / 16), MOVERS = TH > 96 ? TH - 96 : 1;
  constexpr int PER = FP8 ? (PIECES + MOVERS - 1) / MOVERS : 1;
  [[maybe_unused]] RelFarPiece next[PER];
  [[maybe_unused]] auto fetch = [&](int i) {
    const int ti = split + i * F;
#pragma unroll
    for (int u = 0; u < PER; ++u) {
      const int x = tid - 96 + u * MOVERS;
      if (x >= PIECES) break;
      const int pos = ti * KT + (x >> 3);
      const size_t at = (size_t(pos) * nkv + kvh) * HD + ((x & 7) << 4);
      next[u].k = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) + at);
      next[u].v = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.v) + at);
      next[u].ks = kv.kscales(pos)[size_t(pos) * nkv + kvh];
      next[u].vs = kv.vscales(pos)[size_t(pos) * nkv + kvh];
    }
  };
  [[maybe_unused]] auto unpack = [&](int i) {
    const int buf = i & 1;
#pragma unroll
    for (int u = 0; u < PER; ++u) {
      const int x = tid - 96 + u * MOVERS;
      if (x >= PIECES) break;
      const int r = x >> 3, col = (x & 7) << 4;
      rel_far_store(next[u], Ks, Vs, buf, r, col);
    }
  };
  // A binary16 tile: 512 pieces of 8 values of K and of V, straight into its set.
  [[maybe_unused]] auto issue = [&](int i) {
    const kv16* Kc = static_cast<const kv16*>(kv.k);
    const kv16* Vc = static_cast<const kv16*>(kv.v);
    const int ti = split + i * F, buf = i & 1;
    for (int x = tid; x < KT * (HD / 8); x += TH) {
      const int r = x >> 4, c = (x & 15) << 3;
      const size_t at = (size_t(ti * KT + r) * nkv + kvh) * HD + c;
      cp_async16(&Ks[buf][r][c], Kc + at);
      cp_async16(&Vs[buf][r][c], Vc + at);
    }
    cp_async_commit();
  };
  // The first tile's bytes on their way while the queries are staged.
  if constexpr (FP8) {
    if (!head) fetch(0);
  } else {
    issue(0);
  }

  // The block's queries in binary16, head after head, then each warp's rows into its registers.
  for (int i = tid; i < 3 * RG * (HD / 2); i += TH) {
    const int rr = i / (HD / 2), c = 2 * (i % (HD / 2)), r = rr % RG, hh = kvh * 3 + rr / RG;
    float2 v = make_float2(0.f, 0.f);
    if (r < nrows) v = *reinterpret_cast<const float2*>(q + (size_t(row0 + r) * nh + hh) * HD + c);
    *reinterpret_cast<__half2*>(&Qs[rr][c]) = __floats2half2_rn(v.x, v.y);
  }
  __syncthreads();
  uint32_t q_reg[HD / 16][4];
  if (head) {
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16)
      ldmatrix_x4(q_reg[kk / 16], &Qs[warp * RG + (lane & 15)][kk + (lane >> 4) * 8]);
  }

  float o[NT][4];
#pragma unroll
  for (int nn = 0; nn < NT; ++nn) o[nn][0] = o[nn][1] = o[nn][2] = o[nn][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, sv[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = g + 8 * half;
    sv[half] = head && r < nrows ? sink[size_t(row0 + r) * ld_sink + h] : 0.f;
  }

  // The block's tile i for this warp's rows: QK^T, the online softmax, PV.
  auto run_tile = [&](int i) {
    const int ti = split + i * F, buf = i & 1;
    float s[ST][4];
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) {
#pragma unroll
      for (int j = 0; j < ST; ++j) {
        uint32_t b[2];
        ldmatrix_x2(b, &Ks[buf][j * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
        mma_f16(s[j], q_reg[kk / 16], b);
      }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const bool on = ti < tiles[half];
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < ST; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& v = s[j][2 * half + e];
          v = __fmaf_rn(v, scale, -sv[half]);
          mx = fmaxf(mx, v);
        }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mnew = on ? fmaxf(m[half], mx) : m[half];
      if (mnew > m[half]) {
        const float alpha = __expf(__fsub_rn(m[half], mnew));
        m[half] = mnew;
        l[half] = __fmul_rn(l[half], alpha);
#pragma unroll
        for (int nn = 0; nn < NT; ++nn) {
          o[nn][2 * half] = __fmul_rn(o[nn][2 * half], alpha);
          o[nn][2 * half + 1] = __fmul_rn(o[nn][2 * half + 1], alpha);
        }
      }
      // A row without the tile, or whose logits have all been -INFINITY so far: no weight.
      const bool live = on && mnew > -INFINITY;
#pragma unroll
      for (int j = 0; j < ST; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& v = s[j][2 * half + e];
          v = live ? __expf(__fsub_rn(v, mnew)) : 0.f;
          l[half] = __fadd_rn(l[half], v);
        }
    }
#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      const int j = kk / 8;
      const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                             pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
#pragma unroll
      for (int nn = 0; nn < NT; ++nn) {
        uint32_t b[2];
        ldmatrix_x2_trans(b, &Vs[buf][kk + (lane & 15)][nn * 8]);
        mma_f16(o[nn], a, b);
      }
    }
  };

  if constexpr (FP8) {
    // The warps without a head keep a tile ahead of the three: tile i + 1 into its set out of the registers, the
    // bytes of tile i + 2 into the registers, while those compute tile i.
    if (!head) {
      unpack(0);
      if (1 < n) fetch(1);
    }
    for (int i = 0; i < n; ++i) {
      __syncthreads();  // tile i is in its set, and no warp reads the other set any more
      if (head) {
        run_tile(i);
      } else if (i + 1 < n) {
        unpack(i + 1);
        if (i + 2 < n) fetch(i + 2);
      }
    }
  } else {
    for (int i = 0; i < n; ++i) {
      cp_async_wait<0>();
      __syncthreads();  // tile i is in its set, and no warp reads the other set any more
      if (i + 1 < n) issue(i + 1);
      run_tile(i);
    }
  }

  if (!head) return;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
    if (tiles[half] <= split) continue;  // a row without a tile of this split: no partial
    float* fr = round_far.part + (size_t(row0 + g + 8 * half) * nh + h) * F * (HD + 2);
    if (t == 0) {
      fr[split] = m[half];
      fr[F + split] = sum;
    }
#pragma unroll
    for (int nn = 0; nn < NT; ++nn)
      *reinterpret_cast<float2*>(fr + 2 * F + split * HD + nn * 8 + 2 * t) =
          make_float2(o[nn][2 * half], o[nn][2 * half + 1]);
  }
}

// grid (the launch's groups of kRelRoundFarRows rows, nkv, kRelRoundFarSplits): rel_round_far_block.
template <bool FP8>
__global__ void __launch_bounds__(rel_round_far_threads(FP8))
    k_rel_round_far(const float* q, KvRef kv, const float* sink, int ld_sink, int nh, int nkv, int rel_extent,
                    float scale, const DevParams* P, int pos_add, RelRoundFar round_far, int rows) {
  extern __shared__ __align__(16) unsigned char sm_raw[];
  const int row0 = blockIdx.x * kRelRoundFarRows;
  rel_round_far_block<FP8>(sm_raw, q, kv, sink, ld_sink, nh, nkv, rel_extent, scale, P, pos_add, round_far, row0,
                           min(kRelRoundFarRows, rows - row0), blockIdx.y, blockIdx.z);
}

// rel_attention_seqs' far kernel: grid (the launch's rows, nkv, kRelRoundFarSplits); the blocks of a sequence's
// rows first, first + kRelRoundFarRows, ... are k_rel_round_far's of the sequence's own launch for the group of rows
// that starts there (the launch's rows of q, sink and the far partials; the sequence's position and cache), the
// other rows' blocks do nothing.
template <bool FP8>
__global__ void __launch_bounds__(rel_round_far_threads(FP8))
    k_rel_round_far_seqs(const RelSeq* seqs, const float* q, const float* sink, int ld_sink, int nh, int nkv,
                         int rel_extent, float scale, RelRoundFar round_far) {
  extern __shared__ __align__(16) unsigned char sm_raw[];
  const int row = blockIdx.x;
  const RelSeq s = seqs[row];
  const int at = row - s.first;
  if (s.rows <= 0 || at % kRelRoundFarRows != 0) {
    pdl_trigger();
    return;
  }
  rel_round_far_block<FP8>(sm_raw, q, s.kv, sink, ld_sink, nh, nkv, rel_extent, scale, s.P, -s.first, round_far, row,
                           min(kRelRoundFarRows, s.rows - at), blockIdx.y, blockIdx.z);
}

// The query heads a KV head serves that the grouped kernels (k_rel_attention_gqa, k_rel_attention_gqa_seqs) are
// compiled for: 1..4, and 6 and 8 at HD <= 128 (a release build: 3, rel_attention_fits).  Calls
// launch(std::integral_constant<int, G>{}) where nh / nkv is one of them, and says whether it was.
template <int HD, class Launcher>
bool rel_gqa_group(int nh, int nkv, Launcher&& launch) {
  if (nkv <= 0 || nh % nkv != 0) return false;
  if (nh == 3 * nkv) return launch(std::integral_constant<int, 3>{}), true;
  if constexpr (FLYX_TUNE_CANDIDATES) {
    switch (nh / nkv) {
      case 1: launch(std::integral_constant<int, 1>{}); return true;
      case 2: launch(std::integral_constant<int, 2>{}); return true;
      case 4: launch(std::integral_constant<int, 4>{}); return true;
    }
  }
  if constexpr (HD <= 128 && FLYX_TUNE_CANDIDATES) {
    switch (nh / nkv) {
      case 6: launch(std::integral_constant<int, 6>{}); return true;
      case 8: launch(std::integral_constant<int, 8>{}); return true;
    }
  }
  return false;
}

// The splits of the per-head and grouped kernels (k_rel_attention_split, k_rel_attention_gqa and their _seqs): the
// caller's, at most kAttnCoresSplits.
int rel_attention_splits(int splits) { return std::min(std::max(1, splits), kAttnCoresSplits); }

template <int HD>
bool launch_rel_gqa(const float* q, const float* r, KvRef kv, const float* rel_bias, const float* sink, int ld_sink,
                    int nh, int nkv, int d_rel, int rel_extent, int window, int rows, float scale, const DevParams* P,
                    float* partial, int eff_splits, cudaStream_t st, int pos_add, int k_lo, int k_hi) {
  const dim3 grid(rows, nkv, eff_splits);
  return rel_gqa_group<HD>(nh, nkv, [&](auto group) {
    constexpr int G = decltype(group)::value;
    if (kv.fp8())
      k_rel_attention_gqa<HD, G, true><<<grid, 128, 0, st>>>(q, r, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel,
                                                             rel_extent, window, scale, P, partial, pos_add,
                                                             eff_splits, k_lo, k_hi);
    else
      k_rel_attention_gqa<HD, G, false><<<grid, 128, 0, st>>>(q, r, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel,
                                                              rel_extent, window, scale, P, partial, pos_add,
                                                              eff_splits, k_lo, k_hi);
  });
}

static_assert(kAttnRelMaxSplits <= 48 && kRelRoundFarSplits <= 16,
              "rel_round_output: the lanes 16..31 have no near split lane + 32 and own a far split each");
static_assert(kAttnRelMaxSplits + kRelRoundFarSplits == kRelRoundPartSplits,
              "the splits a caller's partials hold for the near and the far partials (launchers/rel_attention.cuh)");

// Whether a launch at this head shape is the grouped round kernel's (k_rel_round_gqa: both dispatchers' branch).
bool rel_round_shape(const Launch& L, int hd, int nh, int nkv, int d_rel) {
  return hd == 128 && nkv > 0 && nh == 3 * nkv && d_rel == 16 && opts(L).attention != kAttnPerHead;
}

// Option attn_round_far: the far rule's `least` for a round's launch (0: the launch has no far kernel): a layer
// without a sliding window whose caches hold a slot a position (slot_a_position), in a launch whose partial buffer
// holds the far partials after `slots` near splits (kRelRoundPartSplits: a round's; a prompt pass's last rows have
// fewer).
int rel_round_far_least(const Launch& L, bool slot_a_position, int rel_extent, int window, int splits, int slots) {
  return window <= 0 && slot_a_position && rel_extent > 0 && splits >= slots + kRelRoundFarSplits
             ? std::max(0, opts(L).attn_round_far)
             : 0;
}
// Whether the lean key loop takes a cache: its slots step from one key of a warp to its next (a slot a position; or
// a ring without a sink that no step of a split laps).  Other caches take the loop with its tests.
bool rel_round_steps(const KvRef& kv, int slots) {
  return kv.ring <= 0 || (kv.sink == 0 && slots * kRelRoundTile - kRelRoundWarps < kv.ring - kv.ring_pad);
}

// The blocks k_rel_round_gqa deals a row's `slots` splits of one KV head over, by the row's kind (RelRoundCtas), in a
// launch of `rows` rows.  A count changes where and when a split's sums run, never a partial; option attn_round_ctas
// names one count for both kinds.  Otherwise, from the blocks of the kernel the GPU runs at once (its occupancy):
// - a row of short splits (a sliding window, a short context): a block's time is its latency, not its keys, and the
//   launch's time the waves of blocks it takes: no more blocks than kRelRoundWaves waves of them.
// - a long row (kRelRoundLongTiles): a block a split, as the blocks' work is what bounds a launch of several rows.
//   But one or two rows (kRelRoundStreamRows) over a binary16 cache read their keys faster than memory delivers
//   them, and the blocks that wait for a slot would read alone at the end: there the largest number of blocks that
//   divides the splits and runs at once (Inkling-2-Mini's 8 KV heads at 48 splits, a row's 384 blocks, on a GPU
//   that runs 376 at once: 24 for one row, 16 a row for two).  An FP8 cache's keys are half the bytes and more
//   work: its rows keep a block a split.
// The waves, the rows and kRelRoundLongTiles are the counts no cell of `cuda_bench relround CTX 0 200 L0C48F0,L1C0F0`
// (the lean loop with these counts against the loop with its tests and a block a split) at 16 rows or fewer is
// slower with on the GPUs measured: an RTX PRO 6000 Blackwell, an RTX 5090 and an H100.
constexpr int kRelRoundWaves = 3, kRelRoundStreamRows = 2;
RelRoundCtas rel_round_ctas(const Launch& L, bool fp8, bool lean, int rows, int nkv, int slots) {
  if (opts(L).attn_round_ctas > 0) {
    const int n = std::min(slots, opts(L).attn_round_ctas);
    return {n, n};
  }
  static const int resident[2][2] = {
      {resident_blocks(k_rel_round_gqa<false, false>, 32 * kRelRoundWarps),
       resident_blocks(k_rel_round_gqa<false, true>, 32 * kRelRoundWarps)},
      {resident_blocks(k_rel_round_gqa<true, false>, 32 * kRelRoundWarps),
       resident_blocks(k_rel_round_gqa<true, true>, 32 * kRelRoundWarps)}};
  const long long at_once = resident[fp8][lean], per_cta = (long long)rows * nkv;
  // A wide round's rows (more than FLYX_MAX_ROWS) where the options say the least blocks its launch gives a row and
  // KV head (rel_wide_least: the GPU's own table's): both kinds of row as many blocks a row and KV head as
  // kRelRoundWaves waves hold, that many at least, and no block of the grid beyond them (with the short rows' count
  // as the grid's z, the grid of a block a split leaves most of its blocks with nothing to do; a long row's splits go
  // several to a block, whose work bounds such a launch whatever their number).
  if (rows > FLYX_MAX_ROWS) {
    if (const int least = std::min(opts(L).rel_wide_least, slots); least > 0) {
      const int n = int(std::clamp<long long>(kRelRoundWaves * at_once / per_cta, least, slots));
      return {n, n};
    }
  }
  RelRoundCtas dealt{int(std::clamp<long long>(kRelRoundWaves * at_once / per_cta, 1, slots)), slots};
  if (!fp8 && rows <= kRelRoundStreamRows && per_cta * slots > at_once)
    for (int n = slots; n >= 1; --n)
      if (slots % n == 0 && per_cta * n <= at_once) {
        dealt.stream = n;
        break;
      }
  return dealt;
}

// The near splits of a round's launch (k_rel_round_gqa): the caller's, at most kAttnRelMaxSplits.
int rel_round_slots(int splits) { return std::min(std::max(1, splits), kAttnRelMaxSplits); }

// What a launch of the grouped round kernel settles on the host before its kernels go out (launch_rel_round): the near
// splits; the counters its blocks merge a row by; whether the key loop is the lean one; the blocks a row's splits
// are dealt over and the grid; and the far rule's `least` (rel_round_far_least).  steps: the launch's caches take
// the lean key loop (rel_round_steps); slot_a_position: none of them is a ring.
struct RelRoundLaunch {
  int slots = 1;
  // Split GEMMs and attention use these zero-between-launch counters on the same stream.  Some scratch layouts
  // omit them (nullptr): in that case the identical warp reduction runs in a stream-ordered second kernel.
  int* counts = nullptr;
  bool lean = false;
  RelRoundCtas dealt{};
  dim3 grid;
  int least = 0;
  // Whether the near kernel goes abreast of the far kernel, as a programmatic dependent of it, where dependent
  // launches are on (KernelOptions::pdl: the GPU's table, or the option): the blocks that merge a row wait for
  // that kernel (rel_round_gqa_block).  The far kernel itself is an ordinary launch, so the rows the prep wrote (q,
  // r, the sink, this round's K/V) are complete before either kernel starts: the near kernel reads them before its
  // wait.  With the reducer kernel, and without dependent launches, the launches go one after the other.
  bool abreast(const RelRoundFar& round_far, const Launch& L) const {
    return round_far.least > 0 && counts && opts(L).pdl;
  }
};
RelRoundLaunch rel_round_launch(const Launch& L, bool fp8, bool steps, bool slot_a_position, int rows, int nkv,
                                int rel_extent, int window, int splits) {
  RelRoundLaunch s;
  s.slots = rel_round_slots(splits);
  const bool on_side = L.side && L.st == L.side->st;
  if (!on_side && L.scratch && L.scratch->round_count_cap >= size_t(rows) * nkv) s.counts = L.scratch->round_count;
  s.lean = opts(L).attn_round_lean && steps;
  s.dealt = rel_round_ctas(L, fp8, s.lean, rows, nkv, s.slots);
  s.grid = dim3(rows, nkv, std::max(s.dealt.brief, s.dealt.stream));
  s.least = rel_round_far_least(L, slot_a_position, rel_extent, window, splits, s.slots);
  return s;
}

// Whose rows a round's launch of the grouped round kernels runs (launch_rel_round): one sequence's (its cache, and P
// and pos_add for where its rows sit) or those of several (the table `seqs`, device memory, says whose a row is).
struct RelRowsOfOne {
  KvRef kv;
  const DevParams* P;
  int pos_add;
};
struct RelRowsOfSeqs {
  const RelSeq* seqs;
};

// A round's launch at the grouped round kernels' head shape (rel_round_shape), one body for one sequence's rows and
// for the rows of several: the far kernel where the far rule takes the launch (an ordinary launch, before the near
// kernel's on the same stream), the near kernel (abreast of it where RelRoundLaunch::abreast), and the combine
// kernel where the launch has no counters.  steps: the launch's caches take the lean key loop (rel_round_steps);
// slot_a_position: none of them is a ring.
template <class Rows>
void launch_rel_round(const Rows& who, bool fp8, bool steps, bool slot_a_position, const float* q, const float* r,
                      const float* rel_bias, const float* sink, int ld_sink, const float* gate, int ld_gate, int nh,
                      int nkv, int rel_extent, int window, int rows, float scale, float* partial, int splits,
                      const Out& dst, int ld_out, const Launch& L) {
  constexpr bool several = std::is_same_v<Rows, RelRowsOfSeqs>;
  const RelRoundLaunch rl = rel_round_launch(L, fp8, steps, slot_a_position, rows, nkv, rel_extent, window, splits);
  RelRoundFar round_far{nullptr, 0};
  if (rl.least > 0) {
    round_far = {partial + attention_partial_floats(rows, nh, 128, rl.slots), rl.least};
    const int threads = rel_round_far_threads(fp8);
    if constexpr (several) {
      const auto far_kernel = fp8 ? k_rel_round_far_seqs<true> : k_rel_round_far_seqs<false>;
      far_kernel<<<dim3(rows, nkv, kRelRoundFarSplits), threads, rel_round_far_smem(), L.st>>>(
          who.seqs, q, sink, ld_sink, nh, nkv, rel_extent, scale, round_far);
    } else {
      const auto far_kernel = fp8 ? k_rel_round_far<true> : k_rel_round_far<false>;
      far_kernel<<<dim3(ceil_div(rows, kRelRoundFarRows), nkv, kRelRoundFarSplits), threads, rel_round_far_smem(),
                   L.st>>>(q, who.kv, sink, ld_sink, nh, nkv, rel_extent, scale, who.P, who.pos_add, round_far, rows);
    }
  }
  const bool abreast = rl.abreast(round_far, L);
  const dim3 block(32 * kRelRoundWarps);
  if constexpr (several) {
    const auto near_kernel = fp8 ? (rl.lean ? k_rel_round_gqa_seqs<true, true> : k_rel_round_gqa_seqs<true, false>)
                                 : (rl.lean ? k_rel_round_gqa_seqs<false, true> : k_rel_round_gqa_seqs<false, false>);
    launch_dependent_if(abreast, near_kernel, rl.grid, block, 0, -1, L.st, who.seqs, q, r, rel_bias, sink, ld_sink,
                        gate, ld_gate, nh, nkv, rel_extent, window, scale, partial, rl.slots, rl.counts, dst, ld_out,
                        rl.dealt, round_far);
  } else {
    const auto near_kernel = fp8 ? (rl.lean ? k_rel_round_gqa<true, true> : k_rel_round_gqa<true, false>)
                                 : (rl.lean ? k_rel_round_gqa<false, true> : k_rel_round_gqa<false, false>);
    launch_dependent_if(abreast, near_kernel, rl.grid, block, 0, -1, L.st, q, r, who.kv, rel_bias, sink, ld_sink, gate,
                        ld_gate, nh, nkv, rel_extent, window, scale, who.P, who.pos_add, partial, rl.slots, rl.counts,
                        dst, ld_out, rl.dealt, round_far);
  }
  if (!rl.counts) {
    if constexpr (several)
      k_rel_round_combine_seqs<<<dim3(nkv, rows), 96, 0, L.st>>>(who.seqs, partial, gate, ld_gate, nh, rel_extent,
                                                                 window, rl.slots, round_far, dst, ld_out);
    else
      k_rel_round_combine<<<dim3(nkv, rows), 96, 0, L.st>>>(partial, gate, ld_gate, nh, rel_extent, window, rl.slots,
                                                            who.P, who.pos_add, round_far, dst, ld_out);
  }
}

template <int HD>
void dispatch_rel_attention(const float* q, const float* r, KvRef kv, const float* rel_bias, const float* sink,
                            int ld_sink, const float* gate, int ld_gate, int nh, int nkv, int d_rel, int rel_extent,
                            int window, int rows, float scale, const DevParams* P, float* out, int ld_out,
                            float* partial, int splits, const Launch& L, int pos_add, const RelWindow& win, bool q8) {
  // Prefill (more causal rows than a round): tensor-core FlashAttention unless kAttnSplit is forced.
  if (rows > FLYX_MAX_ROWS && !L.round_rows && opts(L).attention != kAttnSplit) {
    const bool ok = kv.fp8()
                        ? launch_rel_flash<HD, true>(q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel,
                                                     rel_extent, window, rows, scale, P, out, ld_out, L, pos_add, win,
                                                     q8)
                        : launch_rel_flash<HD, false>(q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel,
                                                      rel_extent, window, rows, scale, P, out, ld_out, L, pos_add, win,
                                                      q8);
    if (ok) return;
    if (q8) throw std::invalid_argument("rel_attention: 8-bit output rows of a prompt pass need the flash kernel");
  }
  const int eff_splits = rel_attention_splits(splits);
  const int k_lo = win.state ? win.k_lo : 0;
  const int k_hi = win.state ? win.k_hi : INT_MAX;
  const Out dst = (!win.state || win.last) ? (out ? Out{out, nullptr, nullptr} : split_out(L, rows, nh * HD, q8))
                                           : Out{nullptr, nullptr, nullptr};
  if constexpr (HD == 128) {
    if (!win.state && rel_round_shape(L, HD, nh, nkv, d_rel)) {
      launch_rel_round(RelRowsOfOne{kv, P, pos_add}, kv.fp8(), rel_round_steps(kv, rel_round_slots(splits)),
                       kv.ring <= 0, q, r, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, rel_extent, window, rows,
                       scale, partial, splits, dst, ld_out, L);
      return;
    }
  }
  const bool gqa_ok = opts(L).attention != kAttnPerHead &&
                      launch_rel_gqa<HD>(q, r, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows,
                                         scale, P, partial, eff_splits, L.st, pos_add, k_lo, k_hi);
  if (!gqa_ok) {
    if (rows == 1) {
      k_rel_attention_split<HD, 1><<<dim3(nh, eff_splits, 1), 128, 0, L.st>>>(
          q, r, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows, scale, P, partial, pos_add,
          eff_splits, k_lo, k_hi);
    } else {
      k_rel_attention_split<HD, 4><<<dim3(nh, eff_splits, ceil_div(rows, 4)), 128, 0, L.st>>>(
          q, r, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows, scale, P, partial, pos_add,
          eff_splits, k_lo, k_hi);
    }
  }
  if (win.state) {
    k_rel_attention_combine_win<<<dim3(nh, rows), HD, 0, L.st>>>(partial, gate, ld_gate, nh, HD, window, eff_splits, P,
                                                                 pos_add, k_lo, k_hi, int(win.first), int(win.last),
                                                                 win.state, dst, ld_out);
  } else if (q8) {
    k_rel_attention_combine<true><<<dim3(nh, rows), HD, 0, L.st>>>(partial, gate, ld_gate, nh, HD, window, eff_splits,
                                                                   P, pos_add, dst, ld_out);
  } else {
    k_rel_attention_combine<false><<<dim3(nh, rows), HD, 0, L.st>>>(partial, gate, ld_gate, nh, HD, window, eff_splits,
                                                                    P, pos_add, dst, ld_out);
  }
}

template <int HD>
bool launch_rel_gqa_seqs(const RelSeq* seqs, bool fp8, const float* q, const float* r, const float* rel_bias,
                         const float* sink, int ld_sink, int nh, int nkv, int d_rel, int rel_extent, int window,
                         int rows, float scale, float* partial, int eff_splits, cudaStream_t st) {
  const dim3 grid(rows, nkv, eff_splits);
  return rel_gqa_group<HD>(nh, nkv, [&](auto group) {
    constexpr int G = decltype(group)::value;
    if (fp8)
      k_rel_attention_gqa_seqs<HD, G, true><<<grid, 128, 0, st>>>(seqs, q, r, rel_bias, sink, ld_sink, nh, nkv, d_rel,
                                                                  rel_extent, window, scale, partial, eff_splits);
    else
      k_rel_attention_gqa_seqs<HD, G, false><<<grid, 128, 0, st>>>(seqs, q, r, rel_bias, sink, ld_sink, nh, nkv,
                                                                   d_rel, rel_extent, window, scale, partial,
                                                                   eff_splits);
  });
}

// dispatch_rel_attention's kernels for a round's rows (no prompt pass's, no key windows), each a launch for the
// rows of every sequence: the table `seqs` (device memory) says whose a row is.  steps: every sequence's cache takes
// the lean key loop (rel_round_steps); slot_a_position: none is a ring (rel_round_far_least).
template <int HD>
void dispatch_rel_attention_seqs(const RelSeq* seqs, bool fp8, const float* q, const float* r, const float* rel_bias,
                                 const float* sink, int ld_sink, const float* gate, int ld_gate, int nh, int nkv,
                                 int d_rel, int rel_extent, int window, int rows, float scale, float* out, int ld_out,
                                 float* partial, int splits, const Launch& L, bool q8, bool steps,
                                 bool slot_a_position) {
  const int eff_splits = rel_attention_splits(splits);
  Out dst{};
  if (out) dst.y = out;
  else dst = split_out(L, rows, nh * HD, q8);
  if constexpr (HD == 128) {
    if (rel_round_shape(L, HD, nh, nkv, d_rel)) {
      launch_rel_round(RelRowsOfSeqs{seqs}, fp8, steps, slot_a_position, q, r, rel_bias, sink, ld_sink, gate, ld_gate,
                       nh, nkv, rel_extent, window, rows, scale, partial, splits, dst, ld_out, L);
      return;
    }
  }
  bool gqa_ok = false;
  if constexpr (FLYX_TUNE_CANDIDATES)  // a release build's one shape is rel_round_shape's, unless attention=head
    gqa_ok = opts(L).attention != kAttnPerHead &&
             launch_rel_gqa_seqs<HD>(seqs, fp8, q, r, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows,
                                     scale, partial, eff_splits, L.st);
  if (!gqa_ok)
    k_rel_attention_split_seqs<HD><<<dim3(nh, eff_splits, rows), 128, 0, L.st>>>(
        seqs, q, r, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows, scale, partial, eff_splits);
  if (q8) {
    k_rel_attention_combine_seqs<true><<<dim3(nh, rows), HD, 0, L.st>>>(seqs, partial, gate, ld_gate, nh, HD, window,
                                                                        eff_splits, dst, ld_out);
  } else {
    k_rel_attention_combine_seqs<false><<<dim3(nh, rows), HD, 0, L.st>>>(seqs, partial, gate, ld_gate, nh, HD, window,
                                                                         eff_splits, dst, ld_out);
  }
}

}  // namespace

bool rel_attention_fits(int nh, int nkv, int hd, int d_rel) {
  if (nkv < 1 || nh < 1 || nh % nkv != 0 || d_rel < 1) return false;
  return FLYX_TUNE_CANDIDATES ? attention_head_dim(hd) : hd == 128 && nh == 3 * nkv && d_rel == 16;
}

void rel_attention(const float* q, const float* r, KvRef kv, const float* rel_bias, const float* sink, int ld_sink,
                   const float* gate, int ld_gate, int nh, int nkv, int hd, int d_rel, int rel_extent, int window,
                   int rows, const DevParams* P, float* out, int ld_out, float* partial, int splits, const Launch& L,
                   int pos_add, const RelWindow& win, bool q8) {
  if (kv.nvfp4()) throw std::logic_error("flyx-cuda: relative attention does not support NVFP4 K/V caches");
  if (q8 && (out || win.state || rows < 1))
    throw std::invalid_argument("rel_attention: Q8 output needs null out and no prefill window state");
  const float scale = 1.f / std::sqrt(float(hd));
  switch (hd) {
#if FLYX_TUNE_CANDIDATES
    case 32:
      dispatch_rel_attention<32>(q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window,
                                 rows, scale, P, out, ld_out, partial, splits, L, pos_add, win, q8);
      return;
    case 64:
      dispatch_rel_attention<64>(q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window,
                                 rows, scale, P, out, ld_out, partial, splits, L, pos_add, win, q8);
      return;
    case 256:
      dispatch_rel_attention<256>(q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window,
                                  rows, scale, P, out, ld_out, partial, splits, L, pos_add, win, q8);
      return;
#endif
    case 128:
      dispatch_rel_attention<128>(q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window,
                                  rows, scale, P, out, ld_out, partial, splits, L, pos_add, win, q8);
      return;
    default: throw std::runtime_error("rel_attention: unsupported head dim " + std::to_string(hd));
  }
}

namespace {

// What of a table's caches picks rel_attention_seqs' round kernels for `slots` splits a row: whether the lean key
// loop takes every one (rel_round_steps), whether every one holds a slot a position (rel_round_far_least), and
// whether some do and others are rings (`mixed`).
struct RelSeqsRound {
  bool steps = true, slot_a_position = true, mixed = false;
  static constexpr int kBits = 3;  // number()'s
  int number() const { return int(steps) | int(slot_a_position) << 1 | int(mixed) << 2; }
};
// rel_seqs_kernels' value: a caller keeps it in a signed char, -1 beside it.
static_assert(RelSeqsKind::kBits + RelSeqsRound::kBits <= 7);
RelSeqsRound rel_seqs_round(const RelSeq* seqs, int rows, int slots) {
  RelSeqsRound k;
  bool any_slot_a_position = false;
  for (int r = 0; r < rows; ++r) {
    if (seqs[r].rows <= 0) continue;
    k.steps = k.steps && rel_round_steps(seqs[r].kv, slots);
    k.slot_a_position = k.slot_a_position && seqs[r].kv.ring <= 0;
    any_slot_a_position = any_slot_a_position || seqs[r].kv.ring <= 0;
  }
  k.mixed = any_slot_a_position && !k.slot_a_position;
  return k;
}

}  // namespace

int rel_seqs_kernels(const RelSeq* seqs, int rows, int hd, int splits) {
  const RelSeqsKind kind = rel_seqs_kind(seqs, rows, hd, "rel_seqs_kernels");
  if (kind.mixed_fp8 || kind.mixed_copy) return -1;
  const RelSeqsRound round = rel_seqs_round(seqs, rows, rel_round_slots(splits));
  return kind.number() | round.number() << RelSeqsKind::kBits;
}

bool rel_attention_seqs_takes(const RelSeq* seqs, int rows, int nh, int nkv, int hd, int d_rel, int rel_extent,
                              int window, int splits, const Launch& L) {
  if (rel_seqs_kind(seqs, rows, hd, "rel_attention_seqs").mixed_fp8) return false;
  if (!rel_attention_fits(nh, nkv, hd, d_rel)) return false;
  // The far kernel is a launch's for every sequence or for none: where a sequence over a cache of a slot a position
  // would take far tiles in a launch of its own and another's cache is a ring, the sequences are not taken together
  // (each row keeps its own launch's bits).
  const int slots = rel_round_slots(splits);
  return !(rel_seqs_round(seqs, rows, slots).mixed && rel_round_shape(L, hd, nh, nkv, d_rel) &&
           rel_round_far_least(L, true, rel_extent, window, splits, slots) > 0);
}

bool rel_attention_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const float* q, const float* r,
                        const float* rel_bias, const float* sink, int ld_sink, const float* gate, int ld_gate, int nh,
                        int nkv, int hd, int d_rel, int rel_extent, int window, float* out, int ld_out, float* partial,
                        int splits, const Launch& L, bool q8) {
  if (q8 && out) throw std::invalid_argument("rel_attention_seqs: Q8 output needs null out");
  if (!rel_attention_seqs_takes(seqs, rows, nh, nkv, hd, d_rel, rel_extent, window, splits, L)) return false;
  const RelSeqsKind kind = rel_seqs_kind(seqs, rows, hd, "rel_attention_seqs");
  if (!kind.any) return true;
  const float scale = 1.f / std::sqrt(float(hd));
  const RelSeqsRound round = rel_seqs_round(seqs, rows, rel_round_slots(splits));
  const bool steps = round.steps, slot_a_position = round.slot_a_position;
  switch (hd) {
#if FLYX_TUNE_CANDIDATES
    case 32:
      dispatch_rel_attention_seqs<32>(dev, kind.fp8, q, r, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel,
                                      rel_extent, window, rows, scale, out, ld_out, partial, splits, L, q8, steps,
                                      slot_a_position);
      break;
    case 64:
      dispatch_rel_attention_seqs<64>(dev, kind.fp8, q, r, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel,
                                      rel_extent, window, rows, scale, out, ld_out, partial, splits, L, q8, steps,
                                      slot_a_position);
      break;
    case 256:
      dispatch_rel_attention_seqs<256>(dev, kind.fp8, q, r, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel,
                                       rel_extent, window, rows, scale, out, ld_out, partial, splits, L, q8, steps,
                                       slot_a_position);
      break;
#endif
    default:  // 128 (rel_attention_seqs_takes)
      dispatch_rel_attention_seqs<128>(dev, kind.fp8, q, r, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel,
                                       rel_extent, window, rows, scale, out, ld_out, partial, splits, L, q8, steps,
                                       slot_a_position);
      break;
  }
  return true;
}

}  // namespace flyx::cuda
