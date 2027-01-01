// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What sparse MoE layers do to rows apart from the experts' products: staging them in 8 bits, MXFP8 or bf16, the
// activation between gate|up and down, and the weighted sum of a row's experts.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/hybrid_mailbox.h"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/rows.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_act.cuh"
#include "backends/cuda/kernels/moe_blocks_ops.h"
#include "backends/cuda/kernels/moe_internal.h"
#include "backends/cuda/kernels/norm.cuh"

namespace flyx::cuda {

namespace {

// rows of gate | up -> their activation by its two betas (situ_val; exact: situ_exact's sequence), one with no
// MoeAct (moe.cuh moe_act_base).  The columns in gridDim.x, the pairs in y: situ_rows and moe_act_rows launch a
// pass's pairs (its rows times the experts a row takes) in chunks of gridDim.y's 65,535.
__global__ void k_situ_rows(const float* __restrict__ gu, int ld_gu, int I, float beta, float linear_beta,
                            float* __restrict__ out, int ld_out, int exact) {
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (i >= I) return;
  const float* row = gu + size_t(r) * ld_gu;
  out[size_t(r) * ld_out + i] = situ_val(row[i], row[I + i], beta, linear_beta, exact != 0);
}

// The same rows -> mact's activation (moe.cuh moe_act_base false: gpt-oss's, a gateless expert's relu^2 of rows of
// up alone), pair r's expert eidx[r] (its biases, where mact has them).
__global__ void k_moe_act_rows(const float* __restrict__ gu, int ld_gu, int I, MoeAct mact,
                               const int* __restrict__ eidx, float* __restrict__ out, int ld_out) {
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (i >= I) return;
  const float* row = gu + size_t(r) * ld_gu;
  const float u = mact.kind == FLYX_MOE_RELU2 ? 0.f : row[I + i];
  out[size_t(r) * ld_out + i] = moe_act_val(mact, row[i], u, mact.bias ? eidx[r] : 0, i, I);
}

// Rows of float32 values as MXFP8 (ops/dtype/ref.h round_mxfp8, FLYX_ACT_MXFP8): per 32 values the exponent field of
// their largest magnitude less 8, within [1, 254] (s: a byte each), each value's nearest e4m3 of value / 2^(s - 127)
// with __NV_SATFINITE (its magnitude's code and its sign: the reference's bytes; mxfp8_exp_of, mxfp8_of).  A warp a
// group of 32.
__global__ void __launch_bounds__(256)
    k_moe_stage_mxfp8(const float* x, int ldx, int K, uint8_t* __restrict__ q, uint8_t* __restrict__ s) {
  pdl_trigger();
  pdl_wait();  // x: the kernel before
  const int r = blockIdx.x, lane = threadIdx.x & 31, units = K >> 5;
  for (int grp = threadIdx.x >> 5; grp < units; grp += blockDim.x >> 5) {
    const float a = x[size_t(r) * ldx + 32 * grp + lane];
    float m = fabsf(a);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const int se = mxfp8_exp_of(m);
    q[size_t(r) * K + 32 * grp + lane] = uint8_t(mxfp8_of(a, se));
    if (lane == 0) s[size_t(r) * units + grp] = uint8_t(se);
  }
}

template <bool MINS>
__global__ void __launch_bounds__(256)
    k_moe_stage_q8(const float* __restrict__ x, int ldx, int K, int8_t* __restrict__ q8_a, float* __restrict__ q8_d,
                   float* __restrict__ q8_s) {
  pdl_wait();
  pdl_trigger();
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int units = K >> 5;
  const int sub = lane & 7, g_in_warp = lane >> 3;
  const size_t row_at = size_t(r) * ldx;
  const bool aligned4 = (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  for (int base = warp * 4; base < units; base += (int(blockDim.x) >> 5) * 4) {
    const int grp = base + g_in_warp;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (grp < units) {
      const float* src = x + row_at + size_t(grp) * 32 + 4 * sub;
      if (aligned4) v = *reinterpret_cast<const float4*>(src);
      else v = make_float4(src[0], src[1], src[2], src[3]);
    }
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (grp < units) {
      const float dg = q8_scale_of(m), values[4] = {v.x, v.y, v.z, v.w};
      int p[4];
      q8_of_group(values, dg, p);
      const int p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
      const uint32_t packed = uint32_t(uint8_t(int8_t(p0))) | (uint32_t(uint8_t(int8_t(p1))) << 8) |
                              (uint32_t(uint8_t(int8_t(p2))) << 16) | (uint32_t(uint8_t(int8_t(p3))) << 24);
      reinterpret_cast<uint32_t*>(q8_a + size_t(r) * K + size_t(grp) * 32)[sub] = packed;
      if (sub == 0) q8_d[size_t(r) * units + grp] = dg;
      if constexpr (MINS) {
        int s16 = p0 + p1 + p2 + p3;
        s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
        s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
        if ((sub & 3) == 0) q8_s[(size_t(r) * units + grp) * 2 + (sub >> 2)] = dg * float(s16);
      }
    }
  }
}

// RELU2: an expert with no gate, rows of up alone -> relu^2 (device.cuh relu2 of limit).  Row blockIdx.x's groups of
// 32 values by gridDim.y blocks, each 32 groups at a time (a group's 8 threads 4 values each), staged by
// put_q8_quad_norm.
template <bool MINS, bool RELU2>
__global__ void __launch_bounds__(256)
    k_swiglu_moe_q8(const float* __restrict__ gu, int ld_gu, int I, int8_t* __restrict__ q8_a,
                    float* __restrict__ q8_d, float* __restrict__ q8_s, float limit) {
  pdl_wait();
  pdl_trigger();
  const int r = int(blockIdx.x), units = I >> 5, sub = int(threadIdx.x) & 7;
  const size_t row_at = size_t(r) * ld_gu;
  const bool aligned4 = (ld_gu & 3) == 0 && (I & 3) == 0 && (reinterpret_cast<uintptr_t>(gu) & 15u) == 0;
  Out o{nullptr, nullptr, nullptr, nullptr};
  o.q8 = q8_a, o.q8_d = q8_d, o.q8_sums = MINS ? q8_s : nullptr, o.q8_k = I;
  for (int grp = int(blockIdx.y * 32 + (threadIdx.x >> 3)); (grp & ~3) < units; grp += int(gridDim.y) * 32) {
    const bool in = grp < units;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (in) {
      const size_t off = size_t(grp) * 32 + 4 * sub;
      const float* gs = gu + row_at + off;
      const float* us = RELU2 ? gs : gs + I;
      float4 g4, u4;
      if (aligned4) {
        g4 = *reinterpret_cast<const float4*>(gs);
        u4 = *reinterpret_cast<const float4*>(us);
      } else {
        g4 = make_float4(gs[0], gs[1], gs[2], gs[3]);
        u4 = make_float4(us[0], us[1], us[2], us[3]);
      }
      if constexpr (RELU2)
        v = make_float4(relu2(g4.x, limit), relu2(g4.y, limit), relu2(g4.z, limit), relu2(g4.w, limit));
      else v = make_float4(silu(g4.x) * u4.x, silu(g4.y) * u4.y, silu(g4.z) * u4.z, silu(g4.w) * u4.w);
    }
    put_q8_quad_norm<true, false>(o, r, grp, v.x, v.y, v.z, v.w, in);
  }
}

__global__ void __launch_bounds__(256)
    k_moe_stage_bf16(const float* x, int ldx, int K, bf16* __restrict__ out) {
  pdl_trigger();
  pdl_wait();  // x: the kernel before
  const int r = blockIdx.x;
  const float* src = x + size_t(r) * ldx;
  bf16* dst = out + size_t(r) * K;
  const bool aligned4 = (ldx & 3) == 0 && (K & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  if (aligned4) {
    const int k4 = K >> 2;
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
      const float4 v = reinterpret_cast<const float4*>(src)[i];
      const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
      const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
      reinterpret_cast<uint2*>(dst)[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&a),
                                                    *reinterpret_cast<const uint32_t*>(&b));
    }
  } else {
    for (int i = threadIdx.x; i < K; i += blockDim.x) dst[i] = __float2bfloat16_rn(src[i]);
  }
}

// out[r] (=|+=) sum_k ew[r, k] (down_buf[r, k] + bias[eidx[r, k]]): BIAS (gpt-oss's down biases, bias [E, H], null:
// none); the other instances read neither eidx nor bias.
// H16 (option moe_pairs_f16): the pairs in binary16 at down_buf (MoeScratch::down16), the same FMAs on their values.
template <bool H16 = false, bool BIAS = false>
__global__ void k_moe_weighted_sum(const float* down_buf, const float* ew, int top_k, int H, float* out, int ld_out,
                                   int accumulate, const int* eidx, const float* bias) {
  static_assert(!(H16 && BIAS));
  pdl_wait();
  pdl_trigger();
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (n >= H) return;
  float total = 0.f;
  const float* w = ew + size_t(r) * top_k;
  const size_t at = size_t(r) * top_k * H + n;
  for (int k = 0; k < top_k; ++k) {
    float v = H16 ? __half2float(reinterpret_cast<const __half*>(down_buf)[at + size_t(k) * H])
                  : down_buf[at + size_t(k) * H];
    if constexpr (BIAS)
      if (bias) v += bias[size_t(eidx[size_t(r) * top_k + k]) * H + n];
    total = __fmaf_rn(w[k], v, total);
  }
  float* dst = out + size_t(r) * ld_out + n;
  *dst = accumulate ? (*dst + total) : total;
}
// The weighted sum's instance for a layer's down biases (null: none) on float32 pairs
auto weighted_sum_kernel(const float* bias) {
  return bias ? k_moe_weighted_sum<false, true> : k_moe_weighted_sum<false, false>;
}

// Both reductions round and accumulate the same stored pairs in slot order.
template <bool H16>
__device__ __forceinline__ float4 weighted_slots(const float* down_buf, const float* s_w, int top_k, int H4,
                                                  size_t at) {
  float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k = 0; k < top_k; ++k) {
    const float wk = s_w[k];
    float4 v;
    if constexpr (H16) {  // four binary16 pairs' values: 8 bytes
      const uint2 q = reinterpret_cast<const uint2*>(down_buf)[at + size_t(k) * H4];
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&q.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&q.y));
      v = make_float4(a.x, a.y, b.x, b.y);
    } else {
      v = reinterpret_cast<const float4*>(down_buf)[at + size_t(k) * H4];
    }
    total.x = __fmaf_rn(wk, v.x, total.x);
    total.y = __fmaf_rn(wk, v.y, total.y);
    total.z = __fmaf_rn(wk, v.z, total.z);
    total.w = __fmaf_rn(wk, v.w, total.w);
  }
  return total;
}

template <bool H16 = false>
__global__ void __launch_bounds__(256)
    k_moe_weighted_sum_vec4(const float* down_buf, const float* ew, int top_k, int H4, float* out, int ld_out4,
                            int accumulate) {
  pdl_wait();
  pdl_trigger();
  __shared__ float s_w[kMoeRouteMaxTopK];
  const int r = blockIdx.y;
  if (threadIdx.x < top_k) s_w[threadIdx.x] = ew[size_t(r) * top_k + threadIdx.x];
  __syncthreads();
  const int n4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n4 >= H4) return;
  float4 total = weighted_slots<H16>(down_buf, s_w, top_k, H4, size_t(r) * top_k * H4 + n4);
  float4* dst = reinterpret_cast<float4*>(out) + size_t(r) * ld_out4 + n4;
  if (accumulate) {
    const float4 cur = *dst;
    total.x += cur.x;
    total.y += cur.y;
    total.z += cur.z;
    total.w += cur.w;
  }
  *dst = total;
}

// Fused routed slot weighted sum + shared expert add (bit-identical to k_moe_weighted_sum_vec4<H16>(accumulate)
// followed by k_shared_add_vec4 with router (or weight 1 when router == nullptr) and base = accumulate ? nullptr :
// routed_out).  Safe in-place when x == input: every thread finishes reading input[r] before block512_sum's barrier
// and writes x[r] after.
template <bool H16 = false>
__global__ void __launch_bounds__(512)
    k_moe_weighted_sum_shared_vec4(const float* down_buf, const float* ew, int top_k, int H4, float* x,
                                   const float* input, const float* __restrict__ router, const float* expert,
                                   int accumulate) {
  const int tid = threadIdx.x;
  const int r = int(blockIdx.x);
  const float4* r4 = reinterpret_cast<const float4*>(router);
  const float4 r0 = router && tid < H4 ? r4[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
  pdl_wait();
  pdl_trigger();

  __shared__ float s_w[kMoeRouteMaxTopK];
  if (tid < top_k) s_w[tid] = ew[size_t(r) * top_k + tid];

  const size_t row4 = size_t(r) * H4;
  float gate = 1.f;
  if (router) {
    const float4* in4 = reinterpret_cast<const float4*>(input) + row4;
    float dot = 0.f;
    for (int i4 = tid; i4 < H4; i4 += 512) {
      const float4 iv = in4[i4];
      const float4 rv = i4 == tid ? r0 : r4[i4];
      dot = __fmaf_rn(iv.x, rv.x, dot);
      dot = __fmaf_rn(iv.y, rv.y, dot);
      dot = __fmaf_rn(iv.z, rv.z, dot);
      dot = __fmaf_rn(iv.w, rv.w, dot);
    }
    // block512_sum synchronizes the CTA, making s_w visible to all threads before the weighted sum.
    gate = 1.f / (1.f + expf(-block512_sum(dot)));
  } else {
    __syncthreads();
  }
  const size_t db_row4 = size_t(r) * top_k * H4;
  const float4* exp4 = reinterpret_cast<const float4*>(expert) + row4;
  float4* dst4 = reinterpret_cast<float4*>(x) + row4;
  for (int i4 = tid; i4 < H4; i4 += 512) {
    float4 total = weighted_slots<H16>(down_buf, s_w, top_k, H4, db_row4 + i4);
    if (accumulate) {
      const float4 cur = dst4[i4];
      total.x = __fadd_rn(total.x, cur.x);
      total.y = __fadd_rn(total.y, cur.y);
      total.z = __fadd_rn(total.z, cur.z);
      total.w = __fadd_rn(total.w, cur.w);
    }
    const float4 ev = exp4[i4];
    dst4[i4] = make_float4(__fmaf_rn(gate, ev.x, total.x), __fmaf_rn(gate, ev.y, total.y),
                           __fmaf_rn(gate, ev.z, total.z), __fmaf_rn(gate, ev.w, total.w));
  }
}

}  // namespace

template <bool MINS, bool RELU2>
__global__ void __launch_bounds__(256)
    k_hybrid_stage_q8_late(const HybridVisit* __restrict__ visit, const float* __restrict__ x, int ldx, int K,
                           int8_t* __restrict__ q8_a, float* __restrict__ q8_d, float* __restrict__ q8_s,
                           float limit) {
  const HybridVisit& v = *visit;
  const int q = int(blockIdx.x);
  if (!v.late || q >= v.count) return;
  const int r = v.pair[q], warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int units = K >> 5;
  const int sub = lane & 7, g_in_warp = lane >> 3;
  const size_t row_at = size_t(r) * ldx;
  const bool aligned4 = (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  for (int base = warp * 4; base < units; base += (int(blockDim.x) >> 5) * 4) {
    const int grp = base + g_in_warp;
    float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
    if (grp < units) {
      const float* src = x + row_at + size_t(grp) * 32 + 4 * sub;
      if (aligned4) val = *reinterpret_cast<const float4*>(src);
      else val = make_float4(src[0], src[1], src[2], src[3]);
      if constexpr (RELU2)
        val = make_float4(relu2(val.x, limit), relu2(val.y, limit), relu2(val.z, limit), relu2(val.w, limit));
    }
    float m = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float dg = 0.f;
    int s16 = 0;
    if (grp < units) {
      dg = m / 127.f;
      const int p0 = q8_of(val.x, dg), p1 = q8_of(val.y, dg), p2 = q8_of(val.z, dg), p3 = q8_of(val.w, dg);
      const uint32_t packed = uint32_t(uint8_t(int8_t(p0))) | (uint32_t(uint8_t(int8_t(p1))) << 8) |
                              (uint32_t(uint8_t(int8_t(p2))) << 16) | (uint32_t(uint8_t(int8_t(p3))) << 24);
      reinterpret_cast<uint32_t*>(q8_a + size_t(r) * K + size_t(grp) * 32)[sub] = packed;
      if (sub == 0) q8_d[size_t(r) * units + grp] = dg;
      if constexpr (MINS) s16 = p0 + p1 + p2 + p3;
    }
    if constexpr (MINS) {
      s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
      s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
      if (grp < units && (sub & 3) == 0) q8_s[(size_t(r) * units + grp) * 2 + (sub >> 2)] = dg * float(s16);
    }
  }
}

bool stage_inputs(MoeStaged* staged, MoeStaged kind, int rc, int rows) {
  if (!staged) return true;
  const bool whole = rc == rows;
  if (whole && *staged == kind) return false;
  *staged = whole ? kind : MoeStaged::none;
  return true;
}

void moe_stage_q8(const float* x, int ldx, int K, int rows, const MoeScratch& sc, bool mins, cudaStream_t st) {
  if (mins) k_moe_stage_q8<true><<<rows, 256, 0, st>>>(x, ldx, K, sc.q8_a, sc.q8_d, sc.q8_s);
  else k_moe_stage_q8<false><<<rows, 256, 0, st>>>(x, ldx, K, sc.q8_a, sc.q8_d, sc.q8_s);
}

// The packed path's 8-bit staging: a programmatic dependent where packed_pdl says it pays, else a plain launch.
void stage_q8_dependent(const float* x, int ldx, int K, int rows, const MoeScratch& sc, bool mins,
                        const Launch& L) {
  if (!packed_pdl(L)) return moe_stage_q8(x, ldx, K, rows, sc, mins, L.st);
  if (mins) launch_dependent(k_moe_stage_q8<true>, dim3(rows), dim3(256), L, x, ldx, K, sc.q8_a, sc.q8_d, sc.q8_s);
  else launch_dependent(k_moe_stage_q8<false>, dim3(rows), dim3(256), L, x, ldx, K, sc.q8_a, sc.q8_d, sc.q8_s);
}

void stage_mxfp8(const float* x, int ldx, int K, int rows, const MoeScratch& sc, const Launch& L) {
  launch_dependent(k_moe_stage_mxfp8, dim3(rows), dim3(256), L, x, ldx, K, reinterpret_cast<uint8_t*>(sc.q8_a),
                   reinterpret_cast<uint8_t*>(sc.q8_d));
}

void stage_bf16(const float* x, int ldx, int K, int rows, bf16* out, const Launch& L) {
  launch_dependent(k_moe_stage_bf16, dim3(rows), dim3(256), L, x, ldx, K, out);
}

void situ_rows(const float* gu, int ld_gu, int I, float beta, float linear_beta, float* out, int ld_out, int rows,
               cudaStream_t st, bool exact) {
  if (rows <= 0 || I <= 0) return;
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    k_situ_rows<<<dim3(ceil_div(I, 256), count), 256, 0, st>>>(gu + size_t(at) * ld_gu, ld_gu, I, beta, linear_beta,
                                                               out + size_t(at) * ld_out, ld_out, int(exact));
    at += count;
  }
}

void moe_act_rows(const float* gu, int ld_gu, int I, const MoeAct& act, const int* eidx, float* out, int ld_out,
                  int rows, cudaStream_t st, bool exact) {
  // One its betas say: situ_rows' kernel, exact as it takes it; the others have no exact form.
  if (moe_act_base(act))
    return situ_rows(gu, ld_gu, I, moe_situ_beta(act), moe_situ_linear_beta(act), out, ld_out, rows, st, exact);
  if (rows <= 0 || I <= 0) return;
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    k_moe_act_rows<<<dim3(ceil_div(I, 256), count), 256, 0, st>>>(gu + size_t(at) * ld_gu, ld_gu, I, act,
                                                                  eidx ? eidx + at : nullptr,
                                                                  out + size_t(at) * ld_out, ld_out);
    at += count;
  }
}

void swiglu_moe_q8(const float* gu, int ld_gu, int I, int rows, const MoeScratch& sc, bool mins, cudaStream_t st,
                   int act, float limit) {
  if (rows <= 0 || I <= 0) return;
  if (I % 32 != 0 || (mins && I % 128 != 0) || !sc.q8_a || !sc.q8_d || (mins && !sc.q8_s))
    throw std::runtime_error("swiglu_moe_q8: invalid dimensions or Q8 scratch");
  if (act != FLYX_MOE_SWIGLU && act != FLYX_MOE_RELU2)
    throw std::logic_error("swiglu_moe_q8: an activation other than SwiGLU or a gateless expert's");
  const bool relu = act == FLYX_MOE_RELU2;
  const auto kernel = mins ? (relu ? k_swiglu_moe_q8<true, true> : k_swiglu_moe_q8<true, false>)
                           : (relu ? k_swiglu_moe_q8<false, true> : k_swiglu_moe_q8<false, false>);
  const int units = I >> 5;
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    const float* g = gu + size_t(at) * ld_gu;
    int8_t* a = sc.q8_a + size_t(at) * I;
    float* d = sc.q8_d + size_t(at) * units;
    float* s = sc.q8_s ? sc.q8_s + size_t(at) * units * 2 : nullptr;
    kernel<<<dim3(count, relu ? ceil_div(I, 1024) : 1), 256, 0, st>>>(g, ld_gu, I, a, d, s, relu ? limit : 0.f);
    at += count;
  }
}

void hybrid_stage_q8_late(const HybridVisit* visit, const float* act, int ld_act, int K, const MoeScratch& sc,
                          int pairs, cudaStream_t st, bool mins, bool gateless, float act_limit) {
  if (pairs <= 0) return;
  const bool sums = mins && sc.q8_s;
  const auto kernel = gateless ? (sums ? k_hybrid_stage_q8_late<true, true> : k_hybrid_stage_q8_late<false, true>)
                               : (sums ? k_hybrid_stage_q8_late<true, false> : k_hybrid_stage_q8_late<false, false>);
  kernel<<<pairs, 256, 0, st>>>(visit, act, ld_act, K, sc.q8_a, sc.q8_d, sums ? sc.q8_s : nullptr, act_limit);
}

// The weighted sum of a chunk's down pairs: k_moe_weighted_sum, or (option moe_q8_fast, prompt passes) its float4
// form, the same FMAs in the same order four columns a thread; pdl: as a programmatic dependent (packed_pdl).
// down16 (option moe_pairs_f16): the pairs in binary16 there instead of down_buf's float32.  bias [E, H] (null: none):
// the experts' down biases, eidx the chunk's pairs' experts; k_moe_weighted_sum's BIAS instance alone adds them, on
// float32 pairs (a layer with down biases keeps those: moe_layer).
void launch_weighted_sum(const float* down_buf, const float* ew, int rows, int top_k, int H, float* out,
                         int ld_out, bool accumulate, const Launch& L, bool pdl,
                         const __half* down16, const int* eidx, const float* bias) {
  if (bias && down16) throw std::logic_error("moe_down: down biases on binary16 pairs");
  const float* src = down16 ? reinterpret_cast<const float*>(down16) : down_buf;
  const bool vec4 = !bias && opts(L).moe_q8_fast && !L.round_rows && top_k <= kMoeRouteMaxTopK && (H & 3) == 0 &&
                    (ld_out & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & (down16 ? 7u : 15u)) == 0 &&
                    (reinterpret_cast<uintptr_t>(out) & 15u) == 0;
  const int acc = int(accumulate);
  if (vec4) {
    const int H4 = H >> 2;
    const dim3 grid(ceil_div(H4, 256), rows);
    auto kernel = down16 ? k_moe_weighted_sum_vec4<true> : k_moe_weighted_sum_vec4<false>;
    if (pdl) launch_dependent(kernel, grid, dim3(256), L, src, ew, top_k, H4, out, ld_out >> 2, acc);
    else kernel<<<grid, 256, 0, L.st>>>(src, ew, top_k, H4, out, ld_out >> 2, acc);
  } else {
    const dim3 grid(ceil_div(H, 256), rows);
    auto kernel = bias ? weighted_sum_kernel(bias) : down16 ? k_moe_weighted_sum<true> : k_moe_weighted_sum<false>;
    if (pdl) launch_dependent(kernel, grid, dim3(256), L, src, ew, top_k, H, out, ld_out, acc, eidx, bias);
    else kernel<<<grid, 256, 0, L.st>>>(src, ew, top_k, H, out, ld_out, acc, eidx, bias);
  }
}

void weighted_sum(const float* down_buf, const float* ew, int rows, int top_k, int H, float* out, int ld_out,
                  bool accumulate, const int* eidx, const float* bias, cudaStream_t st) {
  weighted_sum_kernel(bias)<<<dim3(ceil_div(H, 256), rows), 256, 0, st>>>(down_buf, ew, top_k, H, out, ld_out,
                                                                         int(accumulate), eidx, bias);
}

void moe_sum_slots(const float* slots, const float* weights, int rows, int top_k, int hidden, float* out,
                   bool accumulate, cudaStream_t st, bool fast, const __half* pairs16, const int* eidx,
                   const float* bias) {
  if (bias && (pairs16 || !eidx)) throw std::logic_error("moe_sum_slots: down biases need float32 slots and experts");
  const bool vec4 = !bias && fast && top_k <= kMoeRouteMaxTopK && (hidden & 3) == 0 &&
                    (reinterpret_cast<uintptr_t>(pairs16 ? static_cast<const void*>(pairs16) : slots) &
                     (pairs16 ? 7u : 15u)) == 0 &&
                    (reinterpret_cast<uintptr_t>(out) & 15u) == 0;
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    const size_t first = size_t(at) * top_k;
    const float* src = pairs16 ? reinterpret_cast<const float*>(pairs16 + first * hidden) : slots + first * hidden;
    if (vec4) {
      const int H4 = hidden >> 2;
      auto kernel = pairs16 ? k_moe_weighted_sum_vec4<true> : k_moe_weighted_sum_vec4<false>;
      kernel<<<dim3(ceil_div(H4, 256), count), 256, 0, st>>>(src, weights + first, top_k, H4,
                                                             out + size_t(at) * hidden, H4, int(accumulate));
    } else {
      auto kernel = bias ? weighted_sum_kernel(bias) : pairs16 ? k_moe_weighted_sum<true> : k_moe_weighted_sum<false>;
      kernel<<<dim3(ceil_div(hidden, 256), count), 256, 0, st>>>(src, weights + first, top_k, hidden,
                                                                 out + size_t(at) * hidden, hidden, int(accumulate),
                                                                 bias ? eidx + first : nullptr, bias);
    }
    at += count;
  }
}

bool moe_sum_slots_shared_takes(const float* slots, const float* x, const float* input, const float* router,
                                const float* expert, int top_k, int hidden, const __half* pairs16) {
  const void* src = pairs16 ? static_cast<const void*>(pairs16) : static_cast<const void*>(slots);
  if (!src || !x || !expert) return false;
  if (router && !input) return false;
  if (hidden <= 0 || (hidden & 3) != 0 || top_k <= 0 || top_k > kMoeRouteMaxTopK) return false;
  if ((reinterpret_cast<uintptr_t>(src) & (pairs16 ? 7u : 15u)) != 0) return false;
  const uintptr_t bits = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(expert) |
                         (router ? (reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(router)) : 0u);
  return (bits & 15u) == 0;
}

void moe_sum_slots_shared(const float* slots, const float* weights, int rows, int top_k, int hidden, float* x,
                          const float* input, const float* router, const float* expert, const Launch& L,
                          const __half* pairs16, bool accumulate) {
  if (rows <= 0) return;
  if (!moe_sum_slots_shared_takes(slots, x, input, router, expert, top_k, hidden, pairs16))
    throw std::invalid_argument("moe_sum_slots_shared: unaligned pointers or unsupported dimensions");
  const int H4 = hidden >> 2;
  auto kernel = pairs16 ? k_moe_weighted_sum_shared_vec4<true> : k_moe_weighted_sum_shared_vec4<false>;
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    const size_t first = size_t(at) * top_k;
    const size_t off = size_t(at) * hidden;
    const float* src = pairs16 ? reinterpret_cast<const float*>(pairs16 + first * hidden) : slots + first * hidden;
    const float* in_ptr = router ? (input + off) : nullptr;
    launch_dependent(kernel, dim3(count), dim3(512), L, src, weights + first, top_k, H4, x + off, in_ptr, router,
                     expert + off, int(accumulate));
    at += count;
  }
}

}  // namespace flyx::cuda
