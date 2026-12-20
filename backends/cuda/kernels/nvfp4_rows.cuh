// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NVFP4 rounding of activation rows on sm_120a (gemm_w4a4.cu, moe_w4a4.cu): the hardware e2m1 conversions, bit for bit
// e2m1_nearest's, and the single-pass coalesced row quantizer both prompt GEMMs feed their FP4 tensor cores with.
// Include from sm_120a translation units only (cvt.rn.satfinite.e2m1x2.f32 is sm_100a / sm_120a).
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"

namespace flyx::cuda {
namespace nvfp4_rows {

// Eight float32 values -> their nearest e2m1 codes (cvt.rn.satfinite.e2m1x2.f32: ties to even, saturating at 6), each
// -0 canonicalized to +0 so every nibble is e2m1_nearest's (device.cuh).
__device__ __forceinline__ uint32_t f32x8_to_e2m1x8_hw(float a0, float a1, float a2, float a3, float a4, float a5,
                                                       float a6, float a7) {
  uint32_t w;
  asm("{ .reg .b8 r0, r1, r2, r3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 r0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 r1, %4, %3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 r2, %6, %5;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 r3, %8, %7;\n"
      "  mov.b32 %0, {r0, r1, r2, r3}; }\n"
      : "=r"(w)
      : "f"(a0), "f"(a1), "f"(a2), "f"(a3), "f"(a4), "f"(a5), "f"(a6), "f"(a7));
  // e2m1_nearest maps -0.0 (code 8) to +0.0 (code 0); clear the sign bit of any zero-magnitude nibble.
  const uint32_t nz = (w | (w >> 1) | (w >> 2)) & 0x11111111u;
  return w & ~(0x88888888u & ~(nz << 3));
}

__device__ __forceinline__ void e2m1x8_to_f32x8_hw(uint32_t w, float out[8]) {
  uint32_t h0, h1, h2, h3;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(w));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  out[0] = f0.x, out[1] = f0.y, out[2] = f1.x, out[3] = f1.y;
  out[4] = f2.x, out[5] = f2.y, out[6] = f3.x, out[7] = f3.y;
}

__device__ __forceinline__ uint16_t f32x4_to_e2m1x4_hw(float a0, float a1, float a2, float a3) {
  uint16_t w;
  asm("{ .reg .b8 r0, r1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 r0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 r1, %4, %3;\n"
      "  mov.b16 %0, {r0, r1}; }\n"
      : "=h"(w)
      : "f"(a0), "f"(a1), "f"(a2), "f"(a3));
  const uint16_t nz = (w | (w >> 1) | (w >> 2)) & 0x1111u;
  return uint16_t(w & ~(0x8888u & ~(nz << 3)));
}

__device__ __forceinline__ void e2m1x4_to_f32x4_hw(uint16_t w, float out[4]) {
  uint32_t h0, h1;
  asm("{ .reg .b8 b0, b1;\n"
      "  mov.b16 {b0, b1}, %2;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1; }\n"
      : "=r"(h0), "=r"(h1)
      : "h"(w));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  out[0] = f0.x, out[1] = f0.y, out[2] = f1.x, out[3] = f1.y;
}

// ---- quantize_rows_nvfp4's rounding, step by step (the row quantizers and the fused norm, norm_nvfp4.cu, call these:
// the same operations whichever thread holds which values) ----
// A row's scale g = kNvfp4RowRange / max|x| from its largest magnitude amax (1 for a row of zeros); the row factor the
// kernels store is nvfp4_row_inv(g) = 1 / g.
__device__ __forceinline__ float nvfp4_row_scale(float amax) {
  return amax > 0.f ? __fdiv_rn(kNvfp4RowRange, amax) : 1.f;
}
__device__ __forceinline__ float nvfp4_row_inv(float gs) { return __fdiv_rn(1.f, gs); }
// A 16-value block under its row's scale gs, from its largest magnitude bmax: its e4m3 scale byte, that byte's value,
// and the factor each of its values is multiplied by before the e2m1 rounding (gs / value, 0 for a zero scale).
struct Nvfp4Block {
  uint8_t sc;
  float sv, fac;
};
__device__ __forceinline__ Nvfp4Block nvfp4_block(float bmax, float gs) {
  const uint8_t sc = nvfp4_block_scale(bmax, gs);
  const float sv = e4m3_to_float(sc);
  return {sc, sv, sv > 0.f ? __fdiv_rn(gs, sv) : 0.f};
}
// Four consecutive values of a block, each times the block's factor, as their packed e2m1 codes (the first value in
// the low nibble of the low byte), f32x4_to_e2m1x4_hw's conversions.
__device__ __forceinline__ uint16_t nvfp4_codes4(float a0, float a1, float a2, float a3, float fac) {
  return f32x4_to_e2m1x4_hw(__fmul_rn(a0, fac), __fmul_rn(a1, fac), __fmul_rn(a2, fac), __fmul_rn(a3, fac));
}

// Loads four consecutive row values (an alignment-checked 16-byte float4 or 8-byte uint2 of bf16) as float32.
template <typename InT>
__device__ __forceinline__ float4 load_quant4(const InT* row, int i) {
  if constexpr (std::is_same_v<InT, float>) {
    return reinterpret_cast<const float4*>(row)[i];
  } else {
    const uint2 u = reinterpret_cast<const uint2*>(row)[i];
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
  }
}

// Coalesced single-pass NVFP4 activation quantizer for 16B-aligned rows with K % 128 == 0 and K <= WPR * MAX_ITERS *
// 128: WPR warps a row, ROWS_PER_CTA rows a block, each warp's chunks of 128 values held in registers between the row
// maximum and the rounding (one read of the row).  4 consecutive lanes share one 16-float NVFP4 block, reading 512
// contiguous bytes per warp per iteration, reducing block/row amax via warp shuffles (and, WPR > 1, shared memory), and
// writing 64 contiguous bytes of packed e2m1 codes per warp.  Planes: codes [TERMS][rows][K/2], scales
// [TERMS][rows][K/16], inv [rows]; the first term's bytes are k_moe_quant_a4's and quantize_rows_nvfp4's (gemm_w4a4.cu)
// bit for bit.  InT = bf16 reads 256 bytes per warp per iteration (uint2 per lane) and converts each bf16 exactly to
// float32 first.
template <int TERMS, int MAX_ITERS, int WPR, int ROWS_PER_CTA, typename InT = float>
__global__ void __launch_bounds__(WPR * 32 * ROWS_PER_CTA)
    k_nvfp4_rows_coalesced(const InT* __restrict__ x, int ldx, int rows, int K, uint8_t* __restrict__ q,
                           uint8_t* __restrict__ s, float* __restrict__ inv) {
  pdl_trigger();
  pdl_wait();
  const int tid = int(threadIdx.x);
  const int warp_in_cta = tid >> 5, lane = tid & 31;
  const int local_r = warp_in_cta / WPR;
  const int w = warp_in_cta - local_r * WPR;
  const int r = int(blockIdx.x) * ROWS_PER_CTA + local_r;
  const int g = lane >> 2, t = lane & 3;
  const int chunks = K >> 7;  // K / 128 (each warp handles 128 values = 8 blocks per iter)

  float4 vals[MAX_ITERS];
  float bmax[MAX_ITERS];
  float amax = 0.f;
  const InT* xr = (r < rows) ? (x + size_t(r) * ldx) : nullptr;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int ch = w + it * WPR;
    if (r < rows && ch < chunks) {
      const float4 f = load_quant4<InT>(xr, ch * 32 + lane);
      vals[it] = f;
      float bm = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
      bmax[it] = bm;
      amax = fmaxf(amax, bm);
    } else {
      bmax[it] = 0.f;
    }
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
  if constexpr (WPR > 1) {
    __shared__ float sm_max[ROWS_PER_CTA][WPR];
    if (lane == 0) sm_max[local_r][w] = amax;
    __syncthreads();
    amax = sm_max[local_r][0];
#pragma unroll
    for (int i = 1; i < WPR; ++i) amax = fmaxf(amax, sm_max[local_r][i]);
  }
  if (r >= rows) return;

  const float gs = nvfp4_row_scale(amax);
  if (w == 0 && lane == 0) inv[r] = nvfp4_row_inv(gs);

  uint16_t* q1_out = reinterpret_cast<uint16_t*>(q + size_t(r) * (K >> 1));
  uint8_t* s1_out = s + size_t(r) * (K >> 4);
  uint16_t* q2_out = reinterpret_cast<uint16_t*>(q + (size_t(rows) + r) * (K >> 1));
  uint8_t* s2_out = s + (size_t(rows) + r) * (K >> 4);

#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int ch = w + it * WPR;
    if (ch >= chunks) break;
    const float4 f = vals[it];
    const Nvfp4Block blk = nvfp4_block(bmax[it], gs);
    const uint16_t c4 = nvfp4_codes4(f.x, f.y, f.z, f.w, blk.fac);
    q1_out[ch * 32 + lane] = c4;
    if (t == 0) s1_out[ch * 8 + g] = blk.sc;

    if constexpr (TERMS == 2) {
      const float sv = blk.sv;
      float c1[4];
      e2m1x4_to_f32x4_hw(c4, c1);
      const float r0 = __fsub_rn(__fmul_rn(f.x, gs), __fmul_rn(c1[0], sv));
      const float r1 = __fsub_rn(__fmul_rn(f.y, gs), __fmul_rn(c1[1], sv));
      const float r2 = __fsub_rn(__fmul_rn(f.z, gs), __fmul_rn(c1[2], sv));
      const float r3 = __fsub_rn(__fmul_rn(f.w, gs), __fmul_rn(c1[3], sv));
      float rmax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const uint8_t sc2 = nvfp4_block_scale(rmax, 1.f);
      const float sv2 = e4m3_to_float(sc2), fac2 = sv2 > 0.f ? __fdiv_rn(1.f, sv2) : 0.f;
      q2_out[ch * 32 + lane] = f32x4_to_e2m1x4_hw(__fmul_rn(r0, fac2), __fmul_rn(r1, fac2), __fmul_rn(r2, fac2),
                                                  __fmul_rn(r3, fac2));
      if (t == 0) s2_out[ch * 8 + g] = sc2;
    }
  }
}

}  // namespace nvfp4_rows
}  // namespace flyx::cuda
