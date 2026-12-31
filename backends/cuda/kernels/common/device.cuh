// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Device helpers the kernel families share (header-only: every translation
// unit compiles its own copy; no relocatable device code).
#pragma once

#include <cstdint>
#include <cmath>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "backends/cuda/kernels/common/situ_exact.h"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// Most candidates a row has in topk_rows' per-thread lists (topk_rows past it: k_topk_wide).
constexpr int kTopMax = 16;

// A block drafter's binary16 K/V cache value (ops/dtype/ref.h round_kv16): round to nearest, saturating at the
// largest finite 65504.  A value past it would be an infinity, and one infinity in the cache makes every row of the
// block NaN (it attends both ways).  An infinity saturates too; NaN stays NaN.
__device__ __forceinline__ __half kv16_of(float x) {
  return __float2half_rn(x > 65504.f ? 65504.f : x < -65504.f ? -65504.f : x);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Exact block_sum order for 512-thread (16-warp) blocks in a single barrier.
__device__ __forceinline__ float block512_sum(float v) {
  __shared__ float sh[16];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  const float t = lane < 16 ? sh[lane] : 0.f;
  return warp_sum(t);
}

// Sum over the block (blockDim.x a multiple of 32, <= 1024).  Every thread gets the result.
__device__ inline float block_sum(float v) {
  __shared__ float sh[32];
  __shared__ float total;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float t = lane < int(blockDim.x >> 5) ? sh[lane] : 0.f;
    t = warp_sum(t);
    if (lane == 0) total = t;
  }
  __syncthreads();
  return total;
}

// N independent block sums in two barriers (bit-identical to N block_sum calls).
template <int N>
__device__ inline void block_sum_n(float (&v)[N]) {
  __shared__ float sh[N][32];
  __shared__ float total[N];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < N; ++i) sh[i][warp] = v[i];
  }
  __syncthreads();
  if (warp == 0) {
    const int nw = int(blockDim.x >> 5);
#pragma unroll
    for (int i = 0; i < N; ++i) {
      float t = lane < nw ? sh[i][lane] : 0.f;
      t = warp_sum(t);
      if (lane == 0) total[i] = t;
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = total[i];
}

__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }
// A Hyper-Connection stream's term of the mix, norm sigmoid(gain): k_hc_rows and gemm_q8_0_tma_hc_mix (another
// translation unit, sm_120a) take this one expression, so their sums have the same bits.
__device__ __forceinline__ float hc_mix_term(float norm, float gain) { return norm / (1.f + expf(-gain)); }
// Fast sigmoid mix term of the mixes on bf16 streams (gemm_q8_0_tma_hc_mix_wide16, gemm_i8_row_tma_hc_mix_wide16, and
// k_hc_rows<true>, which gives their bits unfused): ex2.approx + rcp.approx (~2e-7 rel err, 5000x finer than bf16,
// 4 instructions vs ~34 for IEEE expf + div.rn).
__device__ __forceinline__ float hc_mix_term_fast(float norm, float gain) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-gain * 1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
  return norm * r;
}
// GELU's tanh form (Gemma's gelu_pytorch_tanh; a vision MLP's FLYX_VACT_GELU_TANH): 0.5 v (1 + tanh(sqrt(2 / pi)
// (v + 0.044715 v^3))).
__device__ __forceinline__ float gelu_tanh(float v) {
  return 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
}
// An MLP's gate activation (flyx_mlp_block.act, a flyx_moe_act; ops::glu_act): GELU's tanh form for
// FLYX_MOE_GELU_TANH, else SiLU (FLYX_MOE_SWIGLU: the binds refuse the other codes on an MLP).
__device__ __forceinline__ float glu_act(int act, float v) {
  return act == FLYX_MOE_GELU_TANH ? gelu_tanh(v) : silu(v);
}
// FLYX_MOE_RELU2, relu(v)^2 (ops::relu2): no gate's half beside v.  limit > 0: an act_limit.  situ_exact.h's sequence
// in every kernel, whatever moe_situ says: the bits the CPU's experts have (cold_relu2).
__device__ __forceinline__ float relu2(float v, float limit = 0.f) { return situ_exact::relu2(v, limit); }
// A GLU's output from its gate g and up u, as swiglu_split computes it: situ_exact::situ(g, u, 0, 0) where `exact`
// (moe_situ=exact) and the act is SiLU, else __fmul_rn(glu_act(act, g), u) (rounded to float32 before any bf16
// split3 subtraction so fused producers cannot contract into FMA: numerics.md rule 2).  The NVFP4 gate|up GEMMs'
// fused epilogue (gemm_fp4_glu, gemm_decode.cu and gemm_decode_nvfp4_tma.cu) takes this one expression on the same g
// and u, so its rows have swiglu_split's bits.
__device__ __forceinline__ float eval_glu_act(int act, bool exact, float g, float u) {
  if (exact && act == FLYX_MOE_SWIGLU) return situ_exact::situ(g, u, 0.f, 0.f);
  return __fmul_rn(glu_act(act, g), u);
}
// A row value where rows are float32 or bf16 (a prefill pass's bf16 rows: residual, in-projection).
__device__ __forceinline__ float in_value(const float* p) { return *p; }
__device__ __forceinline__ float in_value(const bf16* p) { return __bfloat162float(*p); }
// A gate|up GEMM with the gate's activation in its epilogue (gemm_glu_staged) runs over 2 I
// columns whose 8-column groups alternate gate and up: column v reads weight
// row glu_row(v, I) and belongs to output j = glu_col(v), so a thread's n8
// tiles ni (gate, ni even) and ni + 1 (up) hold the same j.
__device__ __forceinline__ int glu_col(int v) { return ((v >> 4) << 3) | (v & 7); }
__device__ __forceinline__ int glu_row(int v, int I) { return ((v >> 3) & 1) * I + glu_col(v); }
__device__ __forceinline__ float sigm(float v) { return 1.f / (1.f + __expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.f ? v : log1pf(__expf(v)); }

__device__ __forceinline__ int slot_of(const DevParams* P, int sel) {
  switch (sel) {
    case kSlotCur: return flyx_round_slot(P->round);
    case kSlotLast: return P->last_slot;
    case kSlotAfterLast: return flyx_round_slot(P->last_slot + 1);
    case kSlotNext: return flyx_round_slot(P->round + 1);
    default: return sel - kSlotExplicit;
  }
}

__device__ __forceinline__ int replay_slot_of(const DevParams* P, int sel) {
  switch (sel) {
    case kSlotCur: return P->round % kGdnReplaySlots;
    case kSlotLast: return P->last_round % kGdnReplaySlots;
    default: return sel - kSlotExplicit;
  }
}

__device__ __forceinline__ void unpack8(uint4 raw, float* w) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(h[i]);
    w[2 * i] = f.x;
    w[2 * i + 1] = f.y;
  }
}

// Signed bit-field extract (exact two's-complement unpack for 4-bit/8-bit packed LoRA codes).
__device__ __forceinline__ int bfe_s32(uint32_t bits, uint32_t pos, uint32_t len) {
  int q;
  asm("bfe.s32 %0, %1, %2, %3;" : "=r"(q) : "r"(bits), "r"(pos), "r"(len));
  return q;
}

// Rotary angle in double (positions reach 2^18), then single-precision sin/cos.  rope_inv: pair i's factor, which
// rope_table keeps (made once with this function: the same bits as the pow in a launch).  Optional YaRN scaling
// blends interpolated and extrapolated frequencies and scales cos/sin on rotary dims by yarn.mscale().
__device__ __forceinline__ double rope_inv(int i, int rot_dim, double theta, const RopeYaRN& yarn = {}) {
  const double inv_extrap = pow(theta, -2.0 * i / rot_dim);
  if (!yarn.active()) return inv_extrap;
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  const double log_base = 2.0 * log(theta);
  double low = (rot_dim * log(double(yarn.orig_ctx) / (yarn.beta_fast * kTwoPi))) / log_base;
  double high = (rot_dim * log(double(yarn.orig_ctx) / (yarn.beta_slow * kTwoPi))) / log_base;
  if (yarn.truncate) {
    low = floor(low);
    high = ceil(high);
  }
  low = fmax(low, 0.0);
  high = fmin(high, double(rot_dim - 1));
  if (low == high) high += 0.001;
  const double ramp = fmin(fmax((double(i) - low) / (high - low), 0.0), 1.0);
  const double extrap = (1.0 - ramp) * yarn.ext_factor;
  return (inv_extrap / yarn.factor) * (1.0 - extrap) + inv_extrap * extrap;
}
__device__ __forceinline__ void rope_cs_inv(int pos, double inv, float* c, float* s, float mscale = 1.f) {
  double a = fmod(double(pos) * inv, 6.283185307179586);
  sincosf(float(a), s, c);
  if (mscale != 1.f) {
    *c *= mscale;
    *s *= mscale;
  }
}
__device__ __forceinline__ void rope_cs(int pos, int i, int rot_dim, double theta, float* c, float* s,
                                        const RopeYaRN& yarn = {}) {
  rope_cs_inv(pos, rope_inv(i, rot_dim, theta, yarn), c, s, yarn.mscale());
}

// ---- NVFP4 quantization (weights in quantize_nvfp4, activations in quantize_rows_nvfp4) ----
// Nearest e2m1 code of x (ties to the even code): magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6.
__host__ __device__ inline uint8_t e2m1_nearest(float x) {
  const float a = fabsf(x);
  const uint8_t m = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5
                  : a <= 5.f   ? 6 : 7;
  return (x < 0.f && m) ? uint8_t(m | 8) : m;
}
// An activation row's scale g = kNvfp4RowRange / max|x| keeps every block scale within e4m3.
constexpr float kNvfp4RowRange = 6.f * 448.f;
// The e4m3 scale of a 16-value block: max|block| / 6 * g, nearest.
__host__ __device__ inline uint8_t nvfp4_block_scale(float bmax, float gs) {
#ifdef __CUDA_ARCH__
  const float v = __fmul_rn(__fdiv_rn(bmax, 6.f), gs);
#else
  const float v = (bmax / 6.f) * gs;
#endif
  return uint8_t(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

// Four finite e4m3 bytes -> two packed binary16x2 words (exact for all 254 finite codes, including ±0 and subnormals;
// callers only pass SATFINITE codes, never 0x7f/0xff NaN).  sm_89+ lowers to hardware cvt.rn.f16x2.e4m3x2; on Ampere
// (sm_80/86) CUDA's software __nv_cvt_fp8x2_to_halfraw2 expands to ~25 bit-manipulation instructions and spills
// registers inside a kernel of 255.  Shifting each finite byte into a binary16 lane at exponent bias -8 and scaling by
// 2^8 (0x5c00 = 256.0h) produces identical binary16 bits in 4 branchless instructions.
// ... over 2^8, in the shifts alone.
__device__ __forceinline__ void e4m3x4_to_f16bits_low(uint32_t w, uint32_t out[2]) {
  const uint32_t u0 = __byte_perm(w, 0u, 0x5140u);
  const uint32_t u1 = __byte_perm(w, 0u, 0x5342u);
  out[0] = ((u0 & 0x00800080u) << 8) | ((u0 & 0x007f007fu) << 7);
  out[1] = ((u1 & 0x00800080u) << 8) | ((u1 & 0x007f007fu) << 7);
}
__device__ __forceinline__ void e4m3x4_to_f16bits_sw(uint32_t w, uint32_t out[2]) {
  uint32_t r[2];
  e4m3x4_to_f16bits_low(w, r);
  const uint32_t s256 = 0x5c005c00u;
  const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&r[0]), *reinterpret_cast<const __half2*>(&s256));
  const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&r[1]), *reinterpret_cast<const __half2*>(&s256));
  out[0] = *reinterpret_cast<const uint32_t*>(&h0);
  out[1] = *reinterpret_cast<const uint32_t*>(&h1);
}
__device__ __forceinline__ void e4m3x4_to_f16bits(uint32_t w, uint32_t out[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w & 0xFFFFu), __NV_E4M3);
  const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w >> 16), __NV_E4M3);
  out[0] = uint32_t(lo.x) | (uint32_t(lo.y) << 16);
  out[1] = uint32_t(hi.x) | (uint32_t(hi.y) << 16);
#else
  e4m3x4_to_f16bits_sw(w, out);
#endif
}

// Four e4m3 values (byte i = value i) -> float (exact through half).
__device__ __forceinline__ void e4m3x4_to_float(uint32_t w, float* f) {
  uint32_t b[2];
  e4m3x4_to_f16bits(w, b);
  const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&b[0]));
  const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&b[1]));
  f[0] = x0.x;
  f[1] = x0.y;
  f[2] = x1.x;
  f[3] = x1.y;
}
__device__ __forceinline__ float e4m3_to_float_sw(uint8_t c) {
  const uint16_t raw = uint16_t(((c & 0x80u) << 8) | ((c & 0x7fu) << 7));
  return __half2float(__ushort_as_half(raw)) * 256.f;
}
__device__ __forceinline__ float e4m3_to_float(uint8_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(c), __NV_E4M3);
  return __half2float(__half(h));
#else
  return e4m3_to_float_sw(c);
#endif
}

// Broadcast one finite E4M3 byte to packed binary16x2 (exact for all 254 finite codes).
__device__ __forceinline__ __half2 e4m3_to_f16x2(uint8_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const __half2_raw h2 =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(uint16_t(c) * 0x0101u), __NV_E4M3);
  return __half2(h2);
#else
  const uint16_t raw = uint16_t(((c & 0x80u) << 8) | ((c & 0x7fu) << 7));
  const __half h = __hmul(__ushort_as_half(raw), __ushort_as_half(0x5c00u));
  return __half2half2(h);
#endif
}

// Portable NVFP4 row and block scaling helpers (shared by W4A4 row quantizers and NVFP4 K/V caches).
// A row's scale g = kNvfp4RowRange / max|x| from its largest magnitude amax (1 for a row of zeros);
// the row factor stored is nvfp4_row_inv(g) = 1 / g.
__device__ __forceinline__ float nvfp4_row_scale(float amax) {
  return amax > 0.f ? __fdiv_rn(kNvfp4RowRange, amax) : 1.f;
}
__device__ __forceinline__ float nvfp4_row_inv(float gs) { return __fdiv_rn(1.f, gs); }
struct Nvfp4Block {
  uint8_t sc;
  float sv, fac;
};
__device__ __forceinline__ Nvfp4Block nvfp4_block(float bmax, float gs) {
  const uint8_t sc = nvfp4_block_scale(bmax, gs);
  const float sv = e4m3_to_float(sc);
  return {sc, sv, sv > 0.f ? __fdiv_rn(gs, sv) : 0.f};
}

// One E2M1 4-bit code -> float32 (exact; low 3 bits select {0, .5, 1, 1.5, 2, 3, 4, 6}, bit 3 sign).
__device__ __forceinline__ float e2m1_to_float(uint8_t c) {
  constexpr uint32_t kHi0 = 0x3E3C3800u, kHi1 = 0x46444240u;
  const uint32_t hi = __byte_perm(kHi0, kHi1, uint32_t(c & 7u)) & 0xFFu;
  const uint16_t raw = uint16_t((hi << 8) | ((uint32_t(c) & 8u) << 12));
  return __half2float(__ushort_as_half(raw));
}

// Eight E2M1 codes (nibble i = value i, low nibble first) -> four packed binary16x2 words (exact, branchless).
// High bytes for magnitudes 0..7 are 00 38 3C 3E 40 42 44 46; low bytes are all zero; bit 3 moves to bit 7 of each high byte.
__device__ __forceinline__ void e2m1x8_to_f16x8(uint32_t w, uint32_t out[4]) {
  constexpr uint32_t kHi0 = 0x3E3C3800u, kHi1 = 0x46444240u;
  const uint32_t m = w & 0x77777777u;  // 3-bit selectors (bit 3 of a prmt selector would sign-extend)
  const uint32_t E = (w << 4) & 0x80808080u;  // byte b bit 7: sign of value 2b
  const uint32_t O = w & 0x80808080u;         // byte b bit 7: sign of value 2b + 1
  const uint32_t hb0 = __byte_perm(kHi0, kHi1, m & 0xFFFFu) | __byte_perm(E, O, 0x5140u);
  const uint32_t hb1 = __byte_perm(kHi0, kHi1, m >> 16) | __byte_perm(E, O, 0x7362u);
  out[0] = __byte_perm(0u, hb0, 0x5040u);
  out[1] = __byte_perm(0u, hb0, 0x7060u);
  out[2] = __byte_perm(0u, hb1, 0x5040u);
  out[3] = __byte_perm(0u, hb1, 0x7060u);
}

// The same values over 2^14 (exact), in shifts and masks: a code's exponent and mantissa bits are binary16's low exponent
// bits and its first mantissa bit.  In the pairs (0, 4), (2, 6), (1, 5), (3, 7).
__device__ __forceinline__ void e2m1x8_to_f16x8_low(uint32_t w, uint32_t out[4]) {
  const uint32_t even = ((w << 4) & 0x80808080u) | ((w << 1) & 0x0E0E0E0Eu);  // byte b: value 2b's high byte
  const uint32_t odd = (w & 0x80808080u) | ((w >> 3) & 0x0E0E0E0Eu);
  out[0] = (even << 8) & 0xFF00FF00u;
  out[1] = even & 0xFF00FF00u;
  out[2] = (odd << 8) & 0xFF00FF00u;
  out[3] = odd & 0xFF00FF00u;
}

// Eight E2M1 codes (nibble i = value i) -> eight floats (exact through binary16).
__device__ __forceinline__ void e2m1x8_to_float(uint32_t w, float* f) {
  uint32_t h[4];
  e2m1x8_to_f16x8(w, h);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 p = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
    f[2 * i] = p.x;
    f[2 * i + 1] = p.y;
  }
}

// The rows of a round with inputs in 8 bits as k_stage_q8_round leaves them: row r's K integers at r K, in
// spans of 32 groups of 32 values (the last span may have fewer): the span's groups' first 16 values, group
// after group, then their last 16.  So a warp whose lane l takes group l of a span reads the span in two loads
// of consecutive bytes.  The byte of value 16 half + i of group `unit` in its row:
__device__ __forceinline__ int round_q8_at(int unit, int units, int half) {
  const int span = unit >> 5, in_span = min(32, units - (span << 5));
  return (span << 10) + half * 16 * in_span + 16 * (unit & 31);
}

// Where a producer writes a value bound for a GEMM: float32, or the GEMM's
// input already rounded at element `at` of rows with stride K: three bf16
// parts for a skinny GEMM (exactly as k_split would; up to 16 rows), or the
// high part alone for the prefill GEMM (exactly as rows_to_bf16 would); or, for
// GGML block weights with 8-bit inputs (q8 non-null), the rows in 8 bits
// exactly as k_stage_q8 (a prefill pass) or k_stage_q8_round (a round:
// q8_sums non-null) leaves them, which a warp writes a group of 32 at a time
// (put_q8, put_q8_groups, put_q8_pairs).
struct Out {
  float* y;
  bf16 *hi, *mid, *lo;        // mid null: the high part only
  int8_t* q8 = nullptr;       // [rows][K] integers
  float* q8_d = nullptr;      // [rows][K / 32]: a group's scale d
  float* q8_sums = nullptr;   // a round's: d times the sum of each 16 integers, [rows][K / 16]
  int q8_k = 0;               // K
  // [rows][K] in float32: a prefill pass's rows when NVFP4 weights take NVFP4 inputs (Scratch::af32), which the
  // W4A4 kernels round once from these values
  float* f32 = nullptr;
  // [rows][K] in float32 beside whichever form the GEMM reads (null: none): the rows a block's adapters read
  // (regions/adapters.cpp norm_project_adapted, lora_begin) when the GEMM's own input is in 8 bits or bf16 pairs.
  // Written by put, put_q8, put_q8_groups and put_q8_pairs where their ALSO is true: the producers handed it
  // (rmsnorm_split, swiglu_split, gdn_round's gated norm, k_attention_combine, round_glu) take those; every other
  // kernel leaves the store out of its code.
  float* also = nullptr;
};

// A group of 32 values in 8 bits, as the staging kernels round them (gemm_blocks.cu): d = (their largest
// magnitude) / 127 and p = the nearest integer of value / d, both in float32, written where the GEMM reads them.
// p: this lane's integer, `at` (0..31) its place in the group; s16: the sum of its half's 16 integers (the half
// at / 16); first: the lane that writes the group's d and its halves' sums.  CONTIGUOUS: the integers in place beside
// the sums too, as the expert GEMMs read them (moe_stage_q8), not where round_q8_at puts the two halves.
template <bool CONTIGUOUS = false>
__device__ __forceinline__ void q8_store(const Out& o, int row, int grp, int at, int p, float dg, int s16, bool first16,
                                         bool first) {
  const int units = o.q8_k / 32;
  if (o.q8_sums) {
    const int i = CONTIGUOUS ? 32 * grp + at : round_q8_at(grp, units, at >> 4) + (at & 15);
    o.q8[size_t(row) * o.q8_k + i] = int8_t(p);
    if (first16) o.q8_sums[(size_t(row) * units + grp) * 2 + (at >> 4)] = dg * float(s16);
  } else {
    o.q8[size_t(row) * o.q8_k + 32 * grp + at] = int8_t(p);
  }
  if (first) o.q8_d[size_t(row) * units + grp] = dg;
}
__device__ __forceinline__ int q8_of(float v, float dg) {
  if (!(dg > 0.f && dg <= 3.402823466e38f) || !isfinite(v)) return 0;
  return max(-127, min(127, __float2int_rn(v / dg)));
}
// A group's scale m / 127 (m >= 0 its largest magnitude), with no division where m is finite: q0 = m c (c = 1 / 127 to
// nearest) and the remainder's correction fma(fma(-q0, 127, m), c, q0) round as the quotient does for every finite
// m >= 0 (all of them checked).
__device__ __forceinline__ float q8_scale_of(float m) {
  if (!(m <= 3.402823466e38f)) return m / 127.f;
  const float c = 1.f / 127.f, q0 = m * c;
  return fmaf(fmaf(-q0, 127.f, m), c, q0);
}
// q8_of(v, dg) for a value of dg's group (|v| <= its largest magnitude) from r = __frcp_rn(dg), with no quotient: v r
// lies within 2^-16 of v / dg and the quotient q8_of rounds within 2^-17 of it, so both round to one integer wherever
// v r is more than 2^-15 from a half-integer; elsewhere (and for a NaN v, a zero or NaN dg) ok is cleared, and q8_of
// gives the value.  An infinite dg gives 0 either way.
__device__ __forceinline__ int q8_of_rcp(float v, float r, bool& ok) {
  const float q = v * r;
  const int n = __float2int_rn(q);
  ok = ok && fabsf(q - float(n)) < 0.499969482421875f;  // 1/2 - 2^-15
  return n;
}
// q8_of of N values of one group from its scale dg (q8_scale_of): from one reciprocal, the quotients only where a value
// is too near a half-integer for it.
template <int N>
__device__ __forceinline__ void q8_of_group(const float (&v)[N], float dg, int (&p)[N]) {
  const float r = __frcp_rn(dg);
  bool ok = true;
#pragma unroll
  for (int e = 0; e < N; ++e) p[e] = q8_of_rcp(v[e], r, ok);
  if (!ok) {
#pragma unroll
    for (int e = 0; e < N; ++e) p[e] = q8_of(v[e], dg);
  }
}
// Four Q8_0 codes (a 32-bit word's bytes) in a row's per-row INT8 form: each times r = rn(s_b rn(1 / d)) (s_b their
// block's scale, d the row's largest |s_b|), rounded to nearest (ties to even) and kept within int8, in full-rate
// float32 steps (no I2F or F2I): code q's byte + 128 under 0x4B000000's exponent is the float 2^23 + 128 + q, so
// subtracting 2^23 + 128 gives q exactly; adding 1.5 * 2^23 to the product rounds it to an integer (ties to even) in
// the low byte of the sum's bits.  |r| is at most 1 + 2^-23, so only the top of int8 can be passed (q = -128 times r
// near -1): one fminf keeps every code as clamp(rn(q r)) would for finite r.  i8_row_repack_w_q8_0, the q8w GEMM and
// the per-row INT8 HC mix all convert W so.
__device__ __forceinline__ uint32_t requant4(uint32_t v, float r) {
  const uint32_t u = v ^ 0x80808080u;
  uint32_t t[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float q = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540u + unsigned(j))), 8388736.f);
    t[j] = __float_as_uint(__fadd_rn(fminf(__fmul_rn(q, r), 127.f), 12582912.f));
  }
  return __byte_perm(__byte_perm(t[0], t[1], 0x0040u), __byte_perm(t[2], t[3], 0x0040u), 0x5410u);
}
// A group of 32 values in MXFP8 (ops/dtype/ref.h round_mxfp8), as the expert GEMMs read them: s = the exponent field
// of their largest magnitude m less 8, within [1, 254] (mxfp8_exp_of), and a value's nearest e4m3 of
// value / 2^(s - 127) with __NV_SATFINITE, its magnitude's code and its sign (mxfp8_of).  |v| 2^(127 - s) is one
// product (2^-127, s = 254: a subnormal factor), exact where it is normal, as ldexpf is, and under e4m3's least step
// where it is not, a zero code either way: ldexpf's codes for every value at every s (all of them checked).
__device__ __forceinline__ int mxfp8_exp_of(float m) {
  return min(max(int((__float_as_uint(m) >> 23) & 0xFFu) - 8, 1), 254);
}
__device__ __forceinline__ uint32_t mxfp8_of(float v, int s) {
  const float p2 = __uint_as_float(s < 254 ? uint32_t(254 - s) << 23 : 0x00400000u);
  const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(fabsf(v) * p2, __NV_SATFINITE, __NV_E4M3);
  return uint32_t(uint8_t(c)) | (v < 0.f ? 0x80u : 0u);
}
// A warp's U groups of 32 values of the row side by side, so that one group's shuffles do not wait for the one
// before it: group u at grp0 + grp_step u (in[u]: the row holds it), v[u] this lane's value of it (every lane of
// the warp calls it).  put_q8 is its one-group case.
template <bool CONTIGUOUS, int U, bool ALSO = false>
__device__ __forceinline__ void put_q8_groups(const Out& o, int row, int grp0, int grp_step, const float (&v)[U],
                                              const bool (&in)[U]) {
  const int lane = threadIdx.x & 31;
  if constexpr (ALSO)
    if (o.also) {
#pragma unroll
      for (int u = 0; u < U; ++u)
        if (in[u]) o.also[size_t(row) * o.q8_k + 32 * (grp0 + grp_step * u) + lane] = v[u];
    }
  float m[U], dg[U];
  int p[U], s16[U];
#pragma unroll
  for (int u = 0; u < U; ++u) m[u] = fabsf(v[u]);
#pragma unroll
  for (int s = 16; s; s >>= 1) {
#pragma unroll
    for (int u = 0; u < U; ++u) m[u] = fmaxf(m[u], __shfl_xor_sync(0xffffffffu, m[u], s));
  }
#pragma unroll
  for (int u = 0; u < U; ++u) {
    dg[u] = m[u] / 127.f;
    p[u] = q8_of(v[u], dg[u]);
    s16[u] = p[u];
  }
  if (!o.q8_sums) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (in[u]) {
        const int grp = grp0 + grp_step * u;
        o.q8[size_t(row) * o.q8_k + 32 * grp + lane] = int8_t(p[u]);
        if (!lane) o.q8_d[size_t(row) * (o.q8_k / 32) + grp] = dg[u];
      }
    }
    return;
  }
#pragma unroll
  for (int s = 8; s; s >>= 1) {
#pragma unroll
    for (int u = 0; u < U; ++u) s16[u] += __shfl_xor_sync(0xffffffffu, s16[u], s);
  }
#pragma unroll
  for (int u = 0; u < U; ++u)
    if (in[u]) q8_store<CONTIGUOUS>(o, row, grp0 + grp_step * u, lane, p[u], dg[u], s16[u], !(lane & 15), !lane);
}
// A warp's 32 values, lane l value 32 grp + l of the row (every lane of the warp calls it).
template <bool CONTIGUOUS = false, bool ALSO = false>
__device__ __forceinline__ void put_q8(const Out& o, int row, int grp, float v) {
  const float vs[1] = {v};
  const bool in[1] = {true};
  put_q8_groups<CONTIGUOUS, 1, ALSO>(o, row, grp, 0, vs, in);
}
// A warp's 64 values in pairs, lane l values 2 l and 2 l + 1 from 64 pair_group of the row: lanes 0..15 the group
// 2 pair_group, lanes 16..31 the next (every lane of the warp calls it).  Not named grp2: <windows.h> (dlgs.h), which
// <cooperative_groups.h> brings in on Windows before this header, defines that name as a macro.
template <bool ALSO = false>
__device__ __forceinline__ void put_q8_pairs(const Out& o, int row, int pair_group, float a, float b) {
  const int lane = threadIdx.x & 31, l = lane & 15, grp = 2 * pair_group + (lane >> 4);
  if constexpr (ALSO)
    if (o.also) {
      o.also[size_t(row) * o.q8_k + 64 * pair_group + 2 * lane] = a;
      o.also[size_t(row) * o.q8_k + 64 * pair_group + 2 * lane + 1] = b;
    }
  float m = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
  for (int s = 8; s; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));  // within the half warp
  const float dg = m / 127.f;
  const int pa = q8_of(a, dg), pb = q8_of(b, dg);
  if (!o.q8_sums) {
    // Prefill q8 rows: 2*l is even and o.q8_k is a multiple of 32, so a pair writes as one 16-bit store.
    const uint16_t packed = static_cast<uint16_t>(static_cast<uint8_t>(pa) | (static_cast<uint16_t>(static_cast<uint8_t>(pb)) << 8));
    *reinterpret_cast<uint16_t*>(o.q8 + size_t(row) * o.q8_k + 32 * grp + 2 * l) = packed;
    if (!l) o.q8_d[size_t(row) * (o.q8_k / 32) + grp] = dg;
    return;
  }
  int s16 = pa + pb;  // the group's half: 8 lanes
#pragma unroll
  for (int s = 4; s; s >>= 1) s16 += __shfl_xor_sync(0xffffffffu, s16, s);
  q8_store(o, row, grp, 2 * l, pa, dg, s16, !(l & 7), !l);
  q8_store(o, row, grp, 2 * l + 1, pb, dg, s16, false, false);
}

template <bool ALSO = false>
__device__ __forceinline__ void put(const Out& o, size_t at_y, size_t at_split, float v) {
  if constexpr (ALSO)
    if (o.also) o.also[at_split] = v;
  if (o.f32) {
    o.f32[at_split] = v;
  } else if (o.hi) {
    const bf16 h = __float2bfloat16_rn(v);
    o.hi[at_split] = h;
    if (o.mid) {
      const float r = v - __bfloat162float(h);
      const bf16 m = __float2bfloat16_rn(r);
      o.mid[at_split] = m;
      o.lo[at_split] = __float2bfloat16_rn(r - __bfloat162float(m));
    }
  } else {
    o.y[at_y] = v;
  }
}

__device__ inline float block_max(float v) {
  __shared__ float sh[32];
  __shared__ float res;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float t = lane < int(blockDim.x >> 5) ? sh[lane] : -INFINITY;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
    if (lane == 0) res = t;
  }
  __syncthreads();
  return res;
}

// N independent block maxima in two barriers (bit-identical to N block_max calls).
template <int N>
__device__ inline void block_max_n(float (&v)[N]) {
  __shared__ float sh[N][32];
  __shared__ float res[N];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int i = 0; i < N; ++i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v[i] = fmaxf(v[i], __shfl_xor_sync(0xffffffffu, v[i], o));
  }
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < N; ++i) sh[i][warp] = v[i];
  }
  __syncthreads();
  if (warp == 0) {
    const int nw = int(blockDim.x >> 5);
#pragma unroll
    for (int i = 0; i < N; ++i) {
      float t = lane < nw ? sh[i][lane] : -INFINITY;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
      if (lane == 0) res[i] = t;
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = res[i];
}

// ---- programmatic dependent launch (sm_90+) ------------------------------------------------
// A kernel launched with launch_dependent() may start while the kernel before
// it still runs (its launch and set-up overlap that kernel's tail); it calls
// pdl_wait() before it reads anything an earlier kernel wrote.  Every kernel
// calls pdl_trigger() on entry, which lets such a successor start.  Both are
// no-ops for kernels launched the ordinary way, and below sm_90.  What the
// kernel before writes is never read through a const __restrict__ pointer
// (or __ldg): the compiler takes such data as read-only for the whole kernel
// and may load it ahead of the wait (seen: k_gdn_round read stale gate
// inputs, golden_cuda_nvfp4 failed).  (Streaming
// the next GEMM's weights into L2 during the wait was measured: 4-8% slower.)
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::);
#endif
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// A thread's writes to page-locked host memory, done before its kernel ends: a kernel that writes host memory a later
// one reads calls this after its writes.  Without it, on some B300 hosts (Modal, driver 620.70) the kernel after it in
// a CUDA graph read the old values: of 200,000 kernel pairs, each writing 4-byte words of host memory and the next
// reading them back, 32 to 799,760 words stale in 12 containers of 24, none with this fence (and none outside a
// graph, nor on a B200); strata's rounds there read a stale word of the low-bit copy a pass had just written to host
// memory, and their logits changed from run to run.
__device__ __forceinline__ void host_writes_done() { __threadfence_system(); }

// The device's clock, ns, the same for every kernel.
__device__ __forceinline__ unsigned long long global_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// D (+)= A B on mma.m16n8k16: bf16 inputs, fp32 accumulators.
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// D (+)= A B on mma.m16n8k16: binary16 inputs, fp32 accumulators (the K/V caches' type; bf16's rate here).
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Round float32 to TF32 (10-bit mantissa, 8-bit exponent; round to nearest ties away, sm_80+).
__device__ __forceinline__ uint32_t float_to_tf32(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}

// D (+)= A B on mma.m16n8k8: TF32 inputs, fp32 accumulators (sm_80+).
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// D += A B on mma.m16n8k16 with binary16 accumulators, two to a register: GeForce tensor cores take half the time of
// mma_f16's (tensor_cores_halve_f32).
__device__ __forceinline__ void mma_f16_sum16(uint32_t* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// mma_f16's accumulators += mma_f16_sum16's.
__device__ __forceinline__ void add_f16x2(float* c, const uint32_t* c16) {
  const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&c16[0]));
  const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&c16[1]));
  c[0] += x.x, c[1] += x.y, c[2] += y.x, c[3] += y.y;
}

// D (+)= A B on mma.m16n8k32: e4m3 inputs, fp32 accumulators (FP8 tensor cores: sm_89 and later; callers check
// KernelOptions::fp8_mma, which leaves out sm_89, whose sums miss the op tests' tolerance).
__device__ __forceinline__ void mma_e4m3(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  (void)c, (void)a, (void)b;
  __trap();
#endif
}

// Two values as a bf16x2 word (rounded to nearest), and a split into high
// parts and remainders (the 1..16-row GEMMs' activations).
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
// Two values as a binary16x2 word (rounded to nearest).
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void split2(float a, float b, uint32_t* hi, uint32_t* lo) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  float2 hf = __bfloat1622float2(h);
  *hi = *reinterpret_cast<uint32_t*>(&h);
  *lo = pack_bf16(a - hf.x, b - hf.y);
}
// Three parts (the 1..16-row GEMMs' activations): the high parts, their
// remainders and the remainders' remainders, 24 significant bits together (a
// float32's); each subtraction is exact.  put() makes the same parts.
__device__ __forceinline__ void split3(float a, float b, uint32_t* hi, uint32_t* mid, uint32_t* lo) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  const float2 hf = __bfloat1622float2(h);
  const float ra = a - hf.x, rb = b - hf.y;
  __nv_bfloat162 m = __floats2bfloat162_rn(ra, rb);
  const float2 mf = __bfloat1622float2(m);
  *hi = *reinterpret_cast<uint32_t*>(&h);
  *mid = *reinterpret_cast<uint32_t*>(&m);
  *lo = pack_bf16(ra - mf.x, rb - mf.y);
}

// Streaming loads of weights read once: not kept in L1.
__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// 8 e2m1 codes (nibble i = value i) -> 4 bf16x2 (values 2p, 2p+1 in out[p]).
__device__ __forceinline__ void fp4x8_to_bf16(uint32_t w, uint32_t out[4]) {
  // bf16 of the magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6: high bytes and low bytes as byte tables
  constexpr uint32_t kHi0 = 0x3F3F3F00u, kHi1 = 0x40404040u, kLo0 = 0xC0800000u, kLo1 = 0xC0804000u;
  const uint32_t m = w & 0x77777777u;  // 3-bit selectors (bit 3 of a prmt selector would sign-extend)
  const uint32_t hb0 = __byte_perm(kHi0, kHi1, m & 0xFFFFu), lb0 = __byte_perm(kLo0, kLo1, m & 0xFFFFu);
  const uint32_t hb1 = __byte_perm(kHi0, kHi1, m >> 16), lb1 = __byte_perm(kLo0, kLo1, m >> 16);
  out[0] = __byte_perm(lb0, hb0, 0x5140);
  out[1] = __byte_perm(lb0, hb0, 0x7362);
  out[2] = __byte_perm(lb1, hb1, 0x5140);
  out[3] = __byte_perm(lb1, hb1, 0x7362);
  const uint32_t E = (w << 4) & 0x80808080u;  // byte b bit 7: sign of value 2b
  const uint32_t O = w & 0x80808080u;         // byte b bit 7: sign of value 2b + 1
  out[0] |= __byte_perm(E, O, 0x4000) & 0x80008000u;
  out[1] |= __byte_perm(E, O, 0x5010) & 0x80008000u;
  out[2] |= __byte_perm(E, O, 0x6020) & 0x80008000u;
  out[3] |= __byte_perm(E, O, 0x7030) & 0x80008000u;
}

__device__ __forceinline__ __nv_bfloat162 e4m3_bf16x2(uint32_t b) {
  // normal: 2^(e-7) (1 + m/8) -> bf16 exponent e + 120, mantissa m << 4; subnormal: m * 2^-9
  uint32_t h;
  if (b & 0x78) {
    h = ((b & 0x7Fu) << 4) + (120u << 7);
  } else {
    const __nv_bfloat16 v = __float2bfloat16(float(b & 7) * 0.001953125f);
    h = *reinterpret_cast<const uint16_t*>(&v);
  }
  h |= (b & 0x80u) << 8;
  const uint32_t two = h | (h << 16);
  return *reinterpret_cast<const __nv_bfloat162*>(&two);
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, __nv_bfloat162 s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), s);
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t ldg_stream1(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ldg_stream2(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

// Stores of values that another block of the kernel reads soon: the L2 evicts them after everything else, so what
// streams through it meanwhile (a layer's weights) does not write them out to the GPU's memory.
__device__ __forceinline__ uint64_t l2_evict_last_policy() {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}
__device__ __forceinline__ void st_keep_l2(float2* p, float2 v) {
  asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;"
               ::"l"(p), "f"(v.x), "f"(v.y), "l"(l2_evict_last_policy())
               : "memory");
}
__device__ __forceinline__ void st_keep_l2(float4* p, float4 v) {
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
               ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(l2_evict_last_policy())
               : "memory");
}

// cp.async into shared memory: 4 and 8 bytes through L1 (.ca), 16 around it (.cg).  With `pred` false the
// destination gets zeros and nothing is read.
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem, bool pred) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(pred ? 4 : 0));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem, bool pred) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(s), "l"(gmem), "r"(pred ? 8 : 0));
}
// D (+)= A B on mma.m16n8k32: int8 inputs, int32 sums (exact).
__device__ __forceinline__ void mma_s8_k32(int* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// D = A B on mma.m16n8k32 from zero (the sums alone, no accumulator to set first): int8 inputs, int32 sums.
__device__ __forceinline__ void mma_s8_k32_zero(int* d, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}
// Fixed balanced binary tree over a warp's lanes: (((0+1)+(2+3))+((4+5)+(6+7))) + ...
__device__ __forceinline__ float warp_tree_sum(float v) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// v, opaque to the optimizer: a shared memory address indexed with it shares no intermediate with one indexed with v.
// k_moe_blocks_q8_mma's staging loops, the MXFP4 pass and round kernels' (bf16, MXFP8 and 8-bit inputs),
// k_moe_route_pass128's and k_flash_prefill_pipe's index their rows' destinations with it: CUDA 13.4's NVVM
// (its straight-line strength reduction) based &S.rows[r] (a stride of 544) on &sm.rids[r] (the same r, a stride of
// 4) ahead of computing &sm.rids[r], so k_moe_mxfp4_mxfp8_mma's cp.async destinations read an undefined register
// (stray shared writes).  k_swiglu_lora_packed's reduction reads its row with it: CUDA 13.5's NVVM based those reads'
// &sm[warp][0][lane] on the stores' &sm[0][warp][lane] the same way (illegal shared reads).
__device__ __forceinline__ int opaque(int v) {
  asm("" : "+r"(v));
  return v;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int n = pred ? 16 : 0;  // 0: zero-fill
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const void* smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t* r, const void* smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t* r, const void* smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}

__device__ __forceinline__ void mma_fp4(float* c, const uint32_t* a, const uint32_t* b, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "h"(uint16_t(0)),
        "h"(uint16_t(0)), "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
#endif
}

// ldmatrix_x4 transposed on the way (the A operand of O^T += V^T P^T from a value tile of keys x dims).
__device__ __forceinline__ void ldmatrix_x4_t(uint32_t* r, const void* smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

// ldmatrix_x2, ldmatrix_x4 and ldmatrix_x4_t of a shared memory address.
__device__ __forceinline__ void ldmatrix_x2_s(uint32_t* r, uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}
__device__ __forceinline__ void ldmatrix_x4_s(uint32_t* r, uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}
__device__ __forceinline__ void ldmatrix_x4_t_s(uint32_t* r, uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

// 2^x on the SFU alone (results below 2^-126 flushed to zero: a probability that small adds nothing to a sum of at
// least one, and binary16 P holds none below 2^-24).  exp2f gives the same bits for every result of 2^-126 or more
// (its other instructions only make the smaller results subnormal).
__device__ __forceinline__ float ex2_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// An 8x8 matrix of 16-bit values transposed across the warp (an MMA's accumulator into a B operand).
__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t a) {
  uint32_t d;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
  return d;
}

__device__ __forceinline__ uint32_t pack_halves(__half lo, __half hi) {
  return uint32_t(__half_as_ushort(lo)) | (uint32_t(__half_as_ushort(hi)) << 16);
}

// x as NP binary16 values: each the nearest to what the ones before left (the remainders are exact in float32), for
// the tensor-core attention kernels' q and p (attention_rows_mma, the QSA decode kernel).
template <int NP>
__device__ __forceinline__ void split_parts(float x, __half (&h)[NP]) {
#pragma unroll
  for (int i = 0; i < NP; ++i) {
    h[i] = __float2half_rn(x);
    x = __fsub_rn(x, __half2float(h[i]));
  }
}

// IEEE-754 float order mapped to monotonic uint32_t (larger float -> larger unsigned key, for radix select).
__device__ __forceinline__ uint32_t float_order_u32(float v) {
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Tie-breaking score comparison: higher score wins; on equal scores, lower index wins.
__device__ __forceinline__ bool score_better(float va, int ia, float vb, int ib) {
  return va > vb || (va == vb && ia < ib);
}

// The block's radix select (8 bits a pass, from the top): the key of the want-th largest of the keys key(i, &k) gives
// for i < n (true: a key; false: none), and in *ties how many of the keys equal to it the want largest take.  There
// must be at least want keys.  Every thread of the block calls it (blockDim.x a multiple of 32, at least 256).
template <class Key>
__device__ uint32_t block_radix_kth(int n, int want, Key key, int* ties) {
  __shared__ int hist[256];
  __shared__ int s_digit, s_need;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint32_t prefix = 0, mask = 0;
  if (tid == 0) s_need = want;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) {
      uint32_t k;
      if (key(i, &k) && (k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1);
    }
    __syncthreads();
    if (warp == 0) {  // the digit of the need-th largest among the keys matching the prefix
      // lane l holds bins 255 - 8 l .. 248 - 8 l; counts from the top, then the lane and bin it lands in
      int c[8], sum = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) sum += (c[j] = hist[255 - 8 * lane - j]);
      int incl = sum;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += u;
      }
      const int need = s_need, excl = incl - sum;
      const unsigned hit = __ballot_sync(0xffffffffu, excl < need && incl >= need);
      if (hit && lane == __ffs(hit) - 1) {
        int left = need - excl, d = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if (left > 0 && d == j) {
            if (c[j] < left) left -= c[j], d = j + 1;
          }
        s_digit = 255 - 8 * lane - d;
        s_need = left;
      }
    }
    __syncthreads();
    prefix |= uint32_t(s_digit) << shift;
    mask |= 255u << shift;
  }
  *ties = s_need;
  return prefix;
}

// The block sorts n (a power of two) (score, index) pairs in shared memory best first (score_better), bitonic; every
// thread of the block calls it, and it returns after the block's last barrier.
__device__ inline void block_sort_best_first(float* v, int* idx, int n) {
  for (int size = 2; size <= n; size <<= 1)
    for (int stride = size / 2; stride > 0; stride >>= 1) {
      for (int a = threadIdx.x; a < n; a += blockDim.x) {
        const int b = a ^ stride;
        if (b <= a) continue;
        const bool b_first = score_better(v[b], idx[b], v[a], idx[a]);
        if ((a & size) == 0 ? b_first : !b_first) {
          const float tv = v[a];
          const int ti = idx[a];
          v[a] = v[b], idx[a] = idx[b], v[b] = tv, idx[b] = ti;
        }
      }
      __syncthreads();
    }
}

}  // namespace flyx::cuda
