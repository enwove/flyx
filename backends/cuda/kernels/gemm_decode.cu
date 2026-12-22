// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// GEMMs for 1..16 rows (decode, verification, drafting): CUDA-core rows, bf16 and NVFP4 on tensor cores.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/gemm.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/gemm_tables.inc"
#include "backends/cuda/kernels/gemm_internal.h"
#include <utility>

#ifndef FLYX_TUNE_CANDIDATES
#define FLYX_TUNE_CANDIDATES 1
#endif

namespace flyx::cuda {
namespace {

template <int NT, bool R16, int WARPS, int UNROLL>
__host__ __device__ constexpr bool bf16_skinny_active(int cc) {
#if FLYX_TUNE_CANDIDATES
  (void)cc;
  return true;
#else
  const int b = tables::arch_bucket(cc);
  const unsigned mask = tables::kReachBf16Skinny[b][R16 ? 1 : 0];
  bool hit = false;
#define X(i, nt, w, u) \
  if ((mask & (1u << i)) && nt == NT && w == WARPS && u == UNROLL) hit = true;
  FLYX_BF16_SKINNY(X)
#undef X
  return hit;
#endif
}

template <int SPAN, int CH, int NT, bool R16, int WARPS, int UNROLL>
__host__ __device__ constexpr bool fp4_skinny_active(int cc) {
#if FLYX_TUNE_CANDIDATES
  (void)cc;
  return true;
#else
  const unsigned long long mask = tables::kReachFp4Skinny[tables::arch_bucket(cc)][R16 ? 1 : 0];
  bool hit = false;
#define X(i, span, ch, nt, w, u, bn, cw, st, sp, wa) \
  if ((mask & (1ull << i)) && span == SPAN && ch == CH && nt == NT && w == WARPS && u == UNROLL) hit = true;
  FLYX_FP4_SKINNY(X)
#undef X
  return hit;
#endif
}

// The weights-as-A kernel (k_gemm_skinny_fp4_wa) of a configuration with wa set: code for sm_120 alone (cc 0, a
// launcher's question: any code of the build), and in a release build only where a table reaches it for 1..8 rows.
template <int SPAN, int CH, int NT, int WARPS, int UNROLL>
__host__ __device__ constexpr bool fp4_wa_active(int cc) {
  if (cc != 0 && cc != 120) return false;
#if FLYX_TUNE_CANDIDATES
  return true;
#else
  const unsigned long long mask = tables::kReachFp4Skinny[tables::arch_bucket(cc)][0];
  bool hit = false;
#define X(i, span, ch, nt, w, u, bn, cw, st, sp, wa) \
  if ((mask & (1ull << i)) && wa && span == SPAN && ch == CH && nt == NT && w == WARPS && u == UNROLL) hit = true;
  FLYX_FP4_SKINNY(X)
#undef X
  return hit;
#endif
}

// The many-row kernel (k_gemm_skinny_fp4_mt) of a reachable 9..16-row configuration's span, chunks and unrolling, one
// chunk a warp; its own column tiles (its bits are the span's and the chunks').
template <int SPAN, int CH>
__host__ __device__ constexpr bool fp4_mt_active(int cc) {
#if FLYX_TUNE_CANDIDATES
  (void)cc;
  return true;
#else
  const unsigned long long mask = tables::kReachFp4Skinny[tables::arch_bucket(cc)][1];
  bool hit = false;
#define X(i, span, ch, nt, w, u, bn, cw, st, sp, wa) \
  if ((mask & (1ull << i)) && span == SPAN && ch == CH && w == CH) hit = true;
  FLYX_FP4_SKINNY(X)
#undef X
  return hit;
#endif
}

template <int NT, int CH, int UNROLL, int PARTS>
__host__ __device__ constexpr bool bf16_mt_active(int cc) {
#if FLYX_TUNE_CANDIDATES
  (void)cc;
  return true;
#else
  const unsigned mask = tables::kReachBf16Mt[tables::arch_bucket(cc)];
  bool hit = false;
#define X(i, nt, ch, u, parts) \
  if ((mask & (1u << i)) && nt == NT && ch == CH && u == UNROLL && parts == PARTS) hit = true;
  FLYX_BF16_MT(X)
#undef X
  return hit;
#endif
}

// ---- GEMM: few rows (decode, verify, drafter) ------------------------------------------
// Each warp owns COLS output columns for all rows; lanes split K in 8-element
// slices; activations are staged in shared memory one K tile at a time.
template <int ROWS>
__global__ void __launch_bounds__(128) k_gemm_rows(const float* __restrict__ x, int ldx, const bf16* __restrict__ W,
                                                   int N, int K, float* __restrict__ y, int ldy, int rows,
                                                   int accumulate) {
  pdl_trigger();
  constexpr int COLS = 4;
  constexpr int KT = ROWS <= 4 ? 1024 : (ROWS <= 8 ? 512 : 256);
  __shared__ __align__(16) float xs[ROWS][KT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n0 = (blockIdx.x * 4 + warp) * COLS;
  float acc[ROWS][COLS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int c = 0; c < COLS; ++c) acc[r][c] = 0.f;

  for (int k0 = 0; k0 < K; k0 += KT) {
    const int kt = min(KT, K - k0);
    __syncthreads();
    for (int i = threadIdx.x; i < ROWS * KT; i += blockDim.x) {
      int r = i / KT, k = i - r * KT;
      xs[r][k] = (r < rows && k < kt) ? x[size_t(r) * ldx + k0 + k] : 0.f;
    }
    __syncthreads();
    for (int kk = lane * 8; kk < kt; kk += 256) {
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        const int n = n0 + c;
        if (n < N) {
          float w[8];
          unpack8(*reinterpret_cast<const uint4*>(W + size_t(n) * K + k0 + kk), w);
#pragma unroll
          for (int r = 0; r < ROWS; ++r) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[r][kk]);
            const float4 b = *reinterpret_cast<const float4*>(&xs[r][kk + 4]);
            acc[r][c] += a.x * w[0] + a.y * w[1] + a.z * w[2] + a.w * w[3] + b.x * w[4] + b.y * w[5] +
                         b.z * w[6] + b.w * w[7];
          }
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      float v = warp_sum(acc[r][c]);
      const int n = n0 + c;
      if (lane == 0 && r < rows && n < N) {
        float* dst = y + size_t(r) * ldy + n;
        *dst = accumulate ? *dst + v : v;
      }
    }
}

// ---- GEMM: 1..16 rows on tensor cores (decode, verify, drafter) ----------------------------
// One kernel for every row count, so a row's result never depends on how
// many rows run with it: plain decoding and verification agree bit for bit.
//
// A warp computes 16 rows x (8 * NT) columns with mma.m16n8k16; the warps of
// a block split K and add their partial tiles in a fixed order.  Each lane
// streams 16 bytes of one weight row per 32-wide K span; K is permuted the
// same way for activations and weights so those 16 bytes are exactly the
// lane's B fragments for two k16 steps (lane t holds k = 8t .. 8t+7 of the
// span: step j uses 8t+4j+{0,1} as its low pair and 8t+4j+{2,3} as its high
// pair).  Activations are float32: each is split into three bf16 parts (its
// high part, the remainder, the remainder's remainder: 24 significant bits,
// as float32), three MMAs, the smallest parts first.  The products of bf16
// weights and bf16 parts are exact, so the sums are float32's, as a
// matrix-vector kernel on float32 inputs gives.
//
// K is cut into kSkinnyChunks fixed chunks, each summed on its own and the
// chunks added in order, whatever the number of warps; chunk c is every
// kSkinnyChunks-th pair of 32-value spans from pair c (interleaved: a block's
// warps stream neighbouring spans of its rows, which DRAM serves faster than 16
// streams a row apart; 1.2 -> 1.4 TB/s at K = 17408 on an RTX PRO 6000): every configuration
// (tile, warps, unroll) gives bit-identical results, so a tuning table can
// pick one per shape and row count freely.
constexpr int kSkinnyChunks = 16;

// The output column of a result column: itself (cols maps it for a gathered GEMM).
struct SkinnySameColumn {
  __device__ __forceinline__ int operator()(int c) const { return c; }
};

// A skinny GEMM's input: rows of K values as three bf16 planes (k_split, put()), stride K each.
struct Parts {
  const bf16 *hi, *mid, *lo;
};

// The A fragments of one row half for k16 step j (values 8t+4j+{0,1} as the low pair, +{2,3} as the high pair).
__device__ __forceinline__ void part_frags(const uint4& a, const uint4& b, int j, uint32_t (&f)[4]) {
  f[0] = j ? a.z : a.x;
  f[1] = j ? b.z : b.x;
  f[2] = j ? a.w : a.y;
  f[3] = j ? b.w : b.y;
}

// Keep the single-tile output loops rolled to avoid duplicating the unrolled reduction.
// Add the K chunks in order. Scaled formats apply the output row scale just once, after the reduction: y + v RS as
// one fma when it adds, else v RS, each spelled out (__fmaf_rn, __fmul_rn) so that no kernel's code generation can
// make it two roundings or one (k_gemm_skinny_fp4_wa's split v *= RS and *dst + v once: 1 ULP off the plain
// kernel's fma), and the TMA kernel's store (gemm_decode_nvfp4_tma.cu) and skinny_glu_store's products are its bits.
template <int CH, int NT, class Cols, class Scale>
__device__ __forceinline__ void skinny_store(const float (&red)[CH][NT][32][4], int idx, int n_base, int row0, int N,
                                             int rows, float* y, int ldy, int accumulate, Scale RS, Cols cols) {
  const int i = idx / 128, l = (idx / 4) & 31, e = idx & 3;
  const int r = row0 + (l >> 2) + (e >> 1) * 8, col = n_base + i * 8 + 2 * (l & 3) + (e & 1);
  if (r < rows && col < N) {
    float v = 0.f;
#pragma unroll
    for (int c = 0; c < CH; ++c) v += red[c][i][l][e];
    float* dst = y + size_t(r) * ldy + cols(col);
    if constexpr (!std::is_null_pointer_v<Scale>)
      *dst = accumulate ? __fmaf_rn(v, RS[col], *dst) : __fmul_rn(v, RS[col]);
    else
      *dst = accumulate ? __fadd_rn(*dst, v) : v;
  }
}

// An MLP's gate|up GEMM with its GLU in the epilogue (gemm_fp4_glu: W's rows 0..I-1 the gates, I..2 I-1 the ups;
// out [rows][I] bf16): what the 1..16-row NVFP4 kernels take for it, by value.  out null: no GLU (the plain GEMM).
struct Fp4Glu {
  bf16* out = nullptr;
  int I = 0, act = FLYX_MOE_SWIGLU, exact = 0;
};

// The weight row lane group g loads for column tile i of this block (8 NT a block), and whether W has it: the GEMM's
// n_base + 8 i + g (< N).  With a GLU a tile holds 4 outputs j = 4 (NT blockIdx.x + i) + g / 2 (< I), gate row j
// for an even g and up row I + j for an odd one, so its D columns 2 c and 2 c + 1 (lane t = c, elements e and e + 1
// for an even e) are gate j and up j of output 4 (NT blockIdx.x + i) + c.  Nothing else in a kernel changes: a
// weight row's loads, K positions, MMAs and sums are its own wherever it sits (D = A B + C, element by element).
template <int NT>
__device__ __forceinline__ int fp4_tile_row(const Fp4Glu& glu, int N, int i, int g, bool& valid) {
  if (glu.out) {
    const int j = 4 * (NT * int(blockIdx.x) + i) + (g >> 1);
    valid = j < glu.I;
    return (g & 1) * glu.I + j;
  }
  const int n = int(blockIdx.x) * 8 * NT + 8 * i + g;
  valid = n < N;
  return n;
}

// skinny_store for a GLU (fp4_tile_row's layout; idx < NT 64): lane l of tile i holds gate j in its D element 2 h
// and up j in 2 h + 1, row row0 + l / 4 + 8 h, j = 4 (NT blockIdx.x + i) + l % 4.  Each sum as skinny_store makes
// it (the chunks in order from zero, times the row scale: the product it stores, one rounding, which __fmul_rn is
// and no add contracts into), then swiglu_split's activation (eval_glu_act) and its rounding of the high part.
template <int CH, int NT>
__device__ __forceinline__ void skinny_glu_store(const float (&red)[CH][NT][32][4], int idx, int row0, int rows,
                                                 const float* RS, const Fp4Glu& glu) {
  const int i = idx / 64, l = (idx >> 1) & 31, h = idx & 1;
  const int r = row0 + (l >> 2) + 8 * h, j = 4 * (NT * int(blockIdx.x) + i) + (l & 3);
  if (r < rows && j < glu.I) {
    float gate = 0.f, up = 0.f;
#pragma unroll
    for (int c = 0; c < CH; ++c) gate += red[c][i][l][2 * h];
#pragma unroll
    for (int c = 0; c < CH; ++c) up += red[c][i][l][2 * h + 1];
    gate = __fmul_rn(gate, RS[j]);
    up = __fmul_rn(up, RS[glu.I + j]);
    glu.out[size_t(r) * glu.I + j] = __float2bfloat16_rn(eval_glu_act(glu.act, glu.exact != 0, gate, up));
  }
}

// The body of k_gemm_skinny for any weight storage: load(i, k) returns the
// lane's 8 bf16 weights (as 4 bf16x2 words) of row n_base + 8 i + g at
// k + 8t .. k + 8t + 7.  Two storages that load the same bf16 values give the
// same bits.  Result column c (n_base <= c < n_base + 8 NT, c < N) goes to
// y's column cols(c); a column's sum depends only on its own weights.
template <int NT, bool R16, int WARPS, int UNROLL, class Load, class Cols = SkinnySameColumn,
          class Scale = decltype(nullptr)>
__device__ __forceinline__ void skinny_body(Parts x, int ldk, int N, int K, float* y, int ldy, int rows,
                                            int accumulate, Load load, int n_base, Cols cols = {},
                                            Scale RS = nullptr) {
  static_assert(kSkinnyChunks % WARPS == 0, "warps must divide the chunks");
  constexpr int CPW = kSkinnyChunks / WARPS;
  __shared__ float red[kSkinnyChunks][NT][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int spans = K >> 5;
  const bool ra = g < rows, rb = R16 && g + 8 < rows;
  const size_t oa = size_t(g) * ldk + 8 * t, ob = size_t(g + 8) * ldk + 8 * t;
  pdl_wait();  // the activations come from the kernel before
  pdl_trigger();
#pragma unroll 1
  for (int c = 0; c < CPW; ++c) {
    const int chunk = warp * CPW + c;
    float acc[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll UNROLL
    // the chunk's spans: every 16th pair of them, interleaved
    for (int s = 2 * chunk; s < spans; s += (s & 1) ? 2 * kSkinnyChunks - 1 : 1) {
      const int k = s << 5;
      uint4 w[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) w[i] = load(i, k);
      const uint4 z = make_uint4(0, 0, 0, 0);
      const uint4 ah = ra ? *reinterpret_cast<const uint4*>(x.hi + oa + k) : z;
      const uint4 am = ra ? *reinterpret_cast<const uint4*>(x.mid + oa + k) : z;
      const uint4 al = ra ? *reinterpret_cast<const uint4*>(x.lo + oa + k) : z;
      const uint4 bh = rb ? *reinterpret_cast<const uint4*>(x.hi + ob + k) : z;
      const uint4 bm = rb ? *reinterpret_cast<const uint4*>(x.mid + ob + k) : z;
      const uint4 bl = rb ? *reinterpret_cast<const uint4*>(x.lo + ob + k) : z;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        // row g / row g+8, low pair then high pair (values 8t+4j+{0,1}, +{2,3})
        uint32_t hi[4], mid[4], lo[4];
        part_frags(ah, bh, j, hi);
        part_frags(am, bm, j, mid);
        part_frags(al, bl, j, lo);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint32_t bf[2] = {j == 0 ? w[i].x : w[i].z, j == 0 ? w[i].y : w[i].w};
          mma_bf16(acc[i], lo, bf);
          mma_bf16(acc[i], mid, bf);
          mma_bf16(acc[i], hi, bf);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) red[chunk][i][lane][e] = acc[i][e];
  }
  __syncthreads();
#pragma unroll 1
  for (int idx = threadIdx.x; idx < NT * 32 * 4; idx += blockDim.x)
    skinny_store(red, idx, n_base, 0, N, rows, y, ldy, accumulate, RS, cols);
}

template <int NT, bool R16, int WARPS, int UNROLL>
__global__ void __launch_bounds__(32 * WARPS) k_gemm_skinny(Parts x, int ldk, const bf16* __restrict__ W, int N,
                                                            int K, float* __restrict__ y, int ldy, int rows,
                                                            int accumulate) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!bf16_skinny_active<NT, R16, WARPS, UNROLL>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  const bf16* wp[NT];
  bool wv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = blockIdx.x * 8 * NT + i * 8 + g;
    wv[i] = n < N;
    wp[i] = W + size_t(wv[i] ? n : 0) * K + 8 * t;
  }
  skinny_body<NT, R16, WARPS, UNROLL>(x, ldk, N, K, y, ldy, rows, accumulate, [&](int i, int k) {
    return wv[i] ? ldg_stream(wp[i] + k) : make_uint4(0, 0, 0, 0);
  }, blockIdx.x * 8 * NT);
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// A lane's eight float32 inputs of a span (8-byte aligned) as the three bf16 parts k_split leaves of them (split3 on
// the same pairs), or zeros.
__device__ __forceinline__ void split8(const float* p, bool ok, uint4& hi, uint4& mid, uint4& lo) {
  hi = mid = lo = make_uint4(0, 0, 0, 0);
  if (!ok) return;
  uint32_t* h = &hi.x;
  uint32_t* m = &mid.x;
  uint32_t* l = &lo.x;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float2 v = *reinterpret_cast<const float2*>(p + 2 * q);
    split3(v.x, v.y, h + q, m + q, l + q);
  }
}

// The same GEMM on up to 16 MT rows (a round of a large tree, docs/design/tree-verification.md phase 2): each span's
// weights loaded once and multiplied into MT tiles of 16 rows.  With the three parts and one chunk a warp
// (CH == kSkinnyChunks) a row's MMAs and sums are the ones k_gemm_skinny does for it (its chunk's spans and k16 steps
// in order, the parts smallest first, the chunks added in order; the rows beside it in a tile change nothing), so
// every row gets the bits of the 1..16-row kernel; it splits the float32 rows xf itself (split8: a third fewer bytes
// than the planes, which every block reads).  More than 64 rows (a round's, DSpine's walk) go in one launch too:
// blockIdx.y the block's 64 of them, every row's arithmetic the same.
template <int NT, int CH, int UNROLL, int MT, int PARTS>
__global__ void __launch_bounds__(32 * CH) k_gemm_skinny_mt(const float* xf, int ldk, const bf16* W, int N, int K,
                                                            float* y, int ldy, int rows, int accumulate) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!bf16_mt_active<NT, CH, UNROLL, PARTS>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  static_assert(PARTS == 3 && CH == kSkinnyChunks, "the three parts keep k_gemm_skinny's chunks");
  __shared__ float red[CH][NT][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n_base = int(blockIdx.x) * 8 * NT;
  const int spans = K >> 5;
  const bf16* wp[NT];
  bool wv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = n_base + i * 8 + g;
    wv[i] = n < N;
    wp[i] = W + size_t(wv[i] ? n : 0) * K + 8 * t;
  }
  const size_t r0 = size_t(blockIdx.y) * 64;  // the block's first row
  rows = min(rows - int(r0), 64);
  const float* x32 = xf + r0 * ldk;
  pdl_wait();  // the activations come from the kernel before
  pdl_trigger();
  float acc[MT][NT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[m][i][0] = acc[m][i][1] = acc[m][i][2] = acc[m][i][3] = 0.f;
#pragma unroll UNROLL
  // the warp's chunk: every CH-th pair of spans (k_gemm_skinny's)
  for (int s = 2 * warp; s < spans; s += (s & 1) ? 2 * CH - 1 : 1) {
    const int k = s << 5;
    uint4 w[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) w[i] = wv[i] ? ldg_stream(wp[i] + k) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int ra_row = 16 * m + g, rb_row = ra_row + 8;
      const bool ra = ra_row < rows, rb = rb_row < rows;
      const size_t oa = size_t(ra_row) * ldk + 8 * t + k, ob = size_t(rb_row) * ldk + 8 * t + k;
      const uint4 z = make_uint4(0, 0, 0, 0);
      uint4 ah = z, am = z, al = z, bh = z, bm = z, bl = z;
      split8(x32 + oa, ra, ah, am, al);
      split8(x32 + ob, rb, bh, bm, bl);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t hi[4], mid[4], lo[4];
        part_frags(ah, bh, j, hi);
        part_frags(am, bm, j, mid);
        part_frags(al, bl, j, lo);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint32_t bf[2] = {j == 0 ? w[i].x : w[i].z, j == 0 ? w[i].y : w[i].w};
          mma_bf16(acc[m][i], lo, bf);
          mma_bf16(acc[m][i], mid, bf);
          mma_bf16(acc[m][i], hi, bf);
        }
      }
    }
  }
  // Tile by tile: the chunks' sums in order, as k_gemm_skinny adds them.
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    if (16 * m >= rows) break;  // uniform across the block
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) red[warp][i][lane][e] = acc[m][i][e];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NT * 32 * 4; idx += blockDim.x) {
      const int i = idx / 128, l = (idx / 4) & 31, e = idx & 3;
      float v = 0.f;
#pragma unroll
      for (int c = 0; c < CH; ++c) v += red[c][i][l][e];
      const int r = 16 * m + (l >> 2) + (e >> 1) * 8, col = n_base + i * 8 + 2 * (l & 3) + (e & 1);
      if (r < rows && col < N) {
        float* dst = y + (r0 + r) * ldy + col;
        *dst = accumulate ? *dst + v : v;
      }
    }
    __syncthreads();  // red is written again for the next tile
  }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// ---- NVFP4 weights (W4A16): e2m1 * e4m3 block scale, exact in bf16 --------------------------
// An e2m1 value has at most 2 significant bits and an e4m3 scale at most 4,
// so their product is exact in bf16; the per-tensor scale is applied to the
// output columns after accumulation (a per-row factor of the weight matrix).

__global__ void k_fp4_decode_test(const uint32_t* in, uint32_t* out, int n) {
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) fp4x8_to_bf16(in[i], out + 4 * size_t(i));
}

// Skinny NVFP4 GEMM, 1..16 rows.  Like k_gemm_skinny, but:
//  * activations are plain bf16: their rounding is far below the 4-bit
//    weights' error, and it halves the MMAs;
//  * a span is SPAN (64 or 128) values of K; lane t holds SPAN/4 consecutive
//    values (8 or 16 bytes, one or two e4m3 scales); MMA step j uses the
//    lane's values 4j+{0,1} and 4j+{2,3};
//  * K is cut into CH chunks (summed in order).  Bits depend on (SPAN, CH)
//    only: every shape uses one fixed (SPAN, CH) for all its row counts and
//    configurations, so verification and plain decoding still agree exactly.
//  * glu.out set: an MLP's gate|up GEMM with its GLU in the epilogue (fp4_tile_row picks the weight rows,
//    skinny_glu_store writes act(g) u in bf16); the K loop is the plain GEMM's.
template <int SPAN, int CH, int NT, bool R16, int WARPS, int UNROLL>
__global__ void __launch_bounds__(32 * WARPS) k_gemm_skinny_fp4(const bf16* xh, int ldk,
                                                                const uint8_t* __restrict__ Q,
                                                                const uint8_t* __restrict__ S,
                                                                const float* __restrict__ RS, int N, int K,
                                                                float* __restrict__ y, int ldy, int rows,
                                                                int accumulate, Fp4Glu glu) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!fp4_skinny_active<SPAN, CH, NT, R16, WARPS, UNROLL>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  static_assert(CH % WARPS == 0, "warps must divide the chunks");
  // per lane: VPL values, STEPS k16 steps, WORDS fp4 words (8 values), BW bf16x2 words
  constexpr int CPW = CH / WARPS, VPL = SPAN / 4, STEPS = VPL / 4, WORDS = VPL / 8, BW = VPL / 2;
  __shared__ float red[CH][NT][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n_base = blockIdx.x * 8 * NT;
  const int spans = K / SPAN;
  const bool ra = g < rows, rb = R16 && g + 8 < rows;
  const size_t oa = size_t(g) * ldk + VPL * t, ob = size_t(g + 8) * ldk + VPL * t;
  const uint8_t* qp[NT];
  const uint8_t* sp[NT];
  bool wv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = fp4_tile_row<NT>(glu, N, i, g, wv[i]);
    const size_t row = size_t(wv[i] ? n : 0);
    qp[i] = Q + row * (K >> 1) + (VPL / 2) * t;
    sp[i] = S + row * (K >> 4) + (VPL / 16) * t;
  }
  pdl_wait();  // the activations come from the kernel before
  pdl_trigger();
#pragma unroll 1
  for (int c = 0; c < CPW; ++c) {
    const int chunk = warp * CPW + c;
    const int s0 = chunk * spans / CH, s1 = (chunk + 1) * spans / CH;
    float acc[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll UNROLL
    for (int s = s0; s < s1; ++s) {
      const int k = s * SPAN;
      uint32_t wq[NT][WORDS];
      uint32_t sc[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        if (SPAN == 128) {
          const uint4 v = wv[i] ? ldg_stream(qp[i] + (k >> 1)) : make_uint4(0, 0, 0, 0);
          wq[i][0] = v.x, wq[i][1] = v.y, wq[i][2] = v.z, wq[i][3] = v.w;
          sc[i] = wv[i] ? *reinterpret_cast<const uint16_t*>(sp[i] + (k >> 4)) : 0;
        } else {
          const uint2 v = wv[i] ? ldg_stream2(qp[i] + (k >> 1)) : make_uint2(0, 0);
          wq[i][0] = v.x, wq[i][1] = v.y;
          sc[i] = wv[i] ? sp[i][k >> 4] : 0;
        }
      }
      uint32_t av[BW], bv[BW];
#pragma unroll
      for (int q = 0; q < VPL / 8; ++q) {
        const uint4 z = make_uint4(0, 0, 0, 0);
        const uint4 a = ra ? *reinterpret_cast<const uint4*>(xh + oa + k + 8 * q) : z;
        const uint4 b = rb ? *reinterpret_cast<const uint4*>(xh + ob + k + 8 * q) : z;
        av[4 * q] = a.x, av[4 * q + 1] = a.y, av[4 * q + 2] = a.z, av[4 * q + 3] = a.w;
        bv[4 * q] = b.x, bv[4 * q + 1] = b.y, bv[4 * q + 2] = b.z, bv[4 * q + 3] = b.w;
      }
      uint32_t bw[NT][BW];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int q = 0; q < WORDS; ++q) fp4x8_to_bf16(wq[i][q], bw[i] + 4 * q);
#pragma unroll
        for (int b = 0; b < VPL / 16; ++b) {  // one scale per 16 values (8 bf16x2)
          const __nv_bfloat162 s2 = e4m3_bf16x2((sc[i] >> (8 * b)) & 0xFF);
#pragma unroll
          for (int e = 0; e < 8; ++e) bw[i][8 * b + e] = bf16x2_mul(bw[i][8 * b + e], s2);
        }
      }
#pragma unroll
      for (int j = 0; j < STEPS; ++j) {
        const uint32_t a[4] = {av[2 * j], bv[2 * j], av[2 * j + 1], bv[2 * j + 1]};
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint32_t bf[2] = {bw[i][2 * j], bw[i][2 * j + 1]};
          mma_bf16(acc[i], a, bf);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) red[chunk][i][lane][e] = acc[i][e];
  }
  __syncthreads();
  if (glu.out) {
#pragma unroll 1
    for (int idx = threadIdx.x; idx < NT * 32 * 2; idx += blockDim.x) skinny_glu_store(red, idx, 0, rows, RS, glu);
  } else {
#pragma unroll 1
    for (int idx = threadIdx.x; idx < NT * 32 * 4; idx += blockDim.x)
      skinny_store(red, idx, n_base, 0, N, rows, y, ldy, accumulate, RS, SkinnySameColumn{});
  }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// A lane's e4m3 scales of a weight span (two bytes for 128 values, one for 64), loaded as ldg_stream loads the codes:
// an asm volatile load, so the first span's stays before pdl_wait where k_gemm_skinny_fp4_wa issues it.
template <int SPAN>
__device__ __forceinline__ uint32_t ldg_stream_scales(const uint8_t* p) {
  if constexpr (SPAN == 128) {
    uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
  } else {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
  }
}

// k_gemm_skinny_fp4 for 1..8 rows with the weights as the MMA's A operand (Fp4Config::wa, sm_120 code:
// gemm_fp4_wa_takes), after Basalt's decode window product (docs/prior-art.md).  At 1..8 rows k_gemm_skinny_fp4
// multiplies 16 rows (the A operand, those past the call's zeros) by 8 weight rows, so its tensor cores do twice the
// MMAs its weights need, which can set the pace and, on a power-capped card, the clock (gemm_decode_nvfp4_tma.cu).
// Here a warp's A tile is 16 of the block's weight rows (column tiles 2 p and 2 p + 1: lane group g holds their rows
// g, as A rows g and g + 8) and B is the call's 8 rows (lane group g: row g), so the same weights take half the MMAs,
// with the plain kernel's small blocks and direct loads (no TMA ring).  The rest is
// k_gemm_skinny_fp4's: the grid and the block's 8 NT weight rows, every lane's weight loads and K positions (VPL t ..
// VPL t + VPL - 1 of a span), each warp's chunks and their spans in order from zero, the k16 steps in order (step j:
// the lane's values 4 j + {0, 1} in k-slots 2 t, 2 t + 1 and + {2, 3} in 2 t + 8, 2 t + 9, in A now as they were in
// B), and skinny_store on the chunks' sums laid out as that kernel lays them out (the chunks added in order, then the
// row scale).  D = A B + C adds the same 16 exact products and C for an output whichever operand holds the rows
// (gemm_fp4_tma's operands too), so each output gets the plain kernel's float32 sums bit for bit (op_test_gemm's
// test_gemm_fp4_wa checks every configuration against it).  The warp's first span of weights is loaded before
// pdl_wait (no kernel writes the weights), its DRAM latency under the end of the kernel before.
// With a GLU (glu.out) its weight rows and epilogue are k_gemm_skinny_fp4's GLU ones: red holds the same sums there.
template <int SPAN, int CH, int NT, int WARPS, int UNROLL>
__global__ void __launch_bounds__(32 * WARPS) k_gemm_skinny_fp4_wa(const bf16* xh, int ldk,
                                                                   const uint8_t* __restrict__ Q,
                                                                   const uint8_t* __restrict__ S,
                                                                   const float* __restrict__ RS, int N, int K,
                                                                   float* __restrict__ y, int ldy, int rows,
                                                                   int accumulate, Fp4Glu glu) {
#if defined(__CUDA_ARCH__)
  if constexpr (!fp4_wa_active<SPAN, CH, NT, WARPS, UNROLL>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  static_assert(CH % WARPS == 0, "warps must divide the chunks");
  static_assert(NT % 2 == 0, "pairs of 8-row column tiles: A tiles of 16 weight rows");
  // per lane: VPL values, STEPS k16 steps, WORDS fp4 words (8 values), BW bf16x2 words; PAIRS A tiles a warp
  constexpr int CPW = CH / WARPS, VPL = SPAN / 4, STEPS = VPL / 4, WORDS = VPL / 8, BW = VPL / 2, PAIRS = NT / 2;
  __shared__ float red[CH][NT][32][4];  // k_gemm_skinny_fp4's layout for skinny_store (its rows 8..15 unused)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n_base = blockIdx.x * 8 * NT;
  const int spans = K / SPAN;
  const bool ra = g < rows;
  const size_t oa = size_t(g) * ldk + VPL * t;
  const uint8_t* qp[NT];
  const uint8_t* sp[NT];
  bool wv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = fp4_tile_row<NT>(glu, N, i, g, wv[i]);
    const size_t row = size_t(wv[i] ? n : 0);
    qp[i] = Q + row * (K >> 1) + (VPL / 2) * t;
    sp[i] = S + row * (K >> 4) + (VPL / 16) * t;
  }
  // The lane's codes and scales of span s, weight row qp[i] / sp[i] (fp4_tile_row's; zeros past W's rows), as
  // k_gemm_skinny_fp4 loads them.
  auto load = [&](int s, uint32_t (&wq)[NT][WORDS], uint32_t (&sc)[NT]) {
    const int k = s * SPAN;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      if constexpr (SPAN == 128) {
        const uint4 v = wv[i] ? ldg_stream(qp[i] + (k >> 1)) : make_uint4(0, 0, 0, 0);
        wq[i][0] = v.x, wq[i][1] = v.y, wq[i][2] = v.z, wq[i][3] = v.w;
      } else {
        const uint2 v = wv[i] ? ldg_stream2(qp[i] + (k >> 1)) : make_uint2(0, 0);
        wq[i][0] = v.x, wq[i][1] = v.y;
      }
      sc[i] = wv[i] ? ldg_stream_scales<SPAN>(sp[i] + (k >> 4)) : 0u;
    }
  };
  // Span s's MMAs onto acc: B the lane's values of row g, A its weights decoded and scaled as k_gemm_skinny_fp4 does.
  auto span_mma = [&](int s, const uint32_t (&wq)[NT][WORDS], const uint32_t (&sc)[NT], float (&acc)[PAIRS][4]) {
    const int k = s * SPAN;
    uint32_t av[BW];
#pragma unroll
    for (int q = 0; q < VPL / 8; ++q) {
      const uint4 a = ra ? *reinterpret_cast<const uint4*>(xh + oa + k + 8 * q) : make_uint4(0, 0, 0, 0);
      av[4 * q] = a.x, av[4 * q + 1] = a.y, av[4 * q + 2] = a.z, av[4 * q + 3] = a.w;
    }
    uint32_t bw[NT][BW];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
      for (int q = 0; q < WORDS; ++q) fp4x8_to_bf16(wq[i][q], bw[i] + 4 * q);
#pragma unroll
      for (int b = 0; b < VPL / 16; ++b) {  // one scale per 16 values (8 bf16x2)
        const __nv_bfloat162 s2 = e4m3_bf16x2((sc[i] >> (8 * b)) & 0xFF);
#pragma unroll
        for (int e = 0; e < 8; ++e) bw[i][8 * b + e] = bf16x2_mul(bw[i][8 * b + e], s2);
      }
    }
#pragma unroll
    for (int j = 0; j < STEPS; ++j) {
      const uint32_t b[2] = {av[2 * j], av[2 * j + 1]};
#pragma unroll
      for (int p = 0; p < PAIRS; ++p) {
        const uint32_t a[4] = {bw[2 * p][2 * j], bw[2 * p + 1][2 * j], bw[2 * p][2 * j + 1], bw[2 * p + 1][2 * j + 1]};
        mma_bf16(acc[p], a, b);
      }
    }
  };
  // The warp's chunks are consecutive, so are their spans: [first, last), the first one's weights loaded now.
  const int first = warp * CPW * spans / CH, last = (warp + 1) * CPW * spans / CH;
  uint32_t wq0[NT][WORDS] = {}, sc0[NT] = {};
  if (first < last) load(first, wq0, sc0);
  pdl_wait();  // the activations come from the kernel before
  pdl_trigger();
#pragma unroll 1
  for (int c = 0; c < CPW; ++c) {
    const int chunk = warp * CPW + c;
    const int s0 = chunk * spans / CH, s1 = (chunk + 1) * spans / CH;
    float acc[PAIRS][4];
#pragma unroll
    for (int p = 0; p < PAIRS; ++p) acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.f;
    int s = s0;
    if (s == first && s < s1) {  // the warp's first span (its first chunk with any)
      span_mma(s, wq0, sc0, acc);
      ++s;
    }
#pragma unroll UNROLL
    for (; s < s1; ++s) {
      uint32_t wq[NT][WORDS], sc[NT];
      load(s, wq, sc);
      span_mma(s, wq, sc, acc);
    }
    // acc[p][e]: weight row 16 p + g + 8 (e >> 1) of the block, row 2 t + (e & 1); where k_gemm_skinny_fp4 holds that
    // output: column tile 2 p + (e >> 1), lane 4 (2 t + (e & 1)) + (g >> 1), element g & 1.
#pragma unroll
    for (int p = 0; p < PAIRS; ++p)
#pragma unroll
      for (int e = 0; e < 4; ++e) red[chunk][2 * p + (e >> 1)][4 * (2 * t + (e & 1)) + (g >> 1)][g & 1] = acc[p][e];
  }
  __syncthreads();
  if (glu.out) {
#pragma unroll 1
    for (int idx = threadIdx.x; idx < NT * 32 * 2; idx += blockDim.x) skinny_glu_store(red, idx, 0, rows, RS, glu);
  } else {
#pragma unroll 1
    for (int idx = threadIdx.x; idx < NT * 32 * 4; idx += blockDim.x)
      skinny_store(red, idx, n_base, 0, N, rows, y, ldy, accumulate, RS, SkinnySameColumn{});
  }
#if defined(__CUDA_ARCH__)
  }
#endif
}

// The same GEMM for 17 .. 16 MT rows (a large tree round, docs/design/tree-verification.md phase 2; a wide lookup
// round): each span's weights decoded once and multiplied into MT tiles of 16 rows, a row's MMAs and sums those
// k_gemm_skinny_fp4 does for it (the same span, chunk and step order; the rows beside it in a tile change nothing), so every row gets the
// bits of the 1..16-row kernel.  One chunk a warp (CH == WARPS): a warp holds its MT tiles' sums until the end.
template <int SPAN, int CH, int NT, int WARPS, int UNROLL, int MT>
__global__ void __launch_bounds__(32 * WARPS) k_gemm_skinny_fp4_mt(const bf16* xh, int ldk,
                                                                   const uint8_t* __restrict__ Q,
                                                                   const uint8_t* __restrict__ S,
                                                                   const float* __restrict__ RS, int N, int K,
                                                                   float* __restrict__ y, int ldy, int rows,
                                                                   int accumulate) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!fp4_mt_active<SPAN, CH>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  static_assert(CH == WARPS, "one chunk a warp");
  constexpr int VPL = SPAN / 4, WORDS = VPL / 8;
  __shared__ float red[CH][NT][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n_base = blockIdx.x * 8 * NT;
  const int spans = K / SPAN;
  const uint8_t* qp[NT];
  const uint8_t* sp[NT];
  bool wv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = n_base + i * 8 + g;
    wv[i] = n < N;
    const size_t row = size_t(wv[i] ? n : 0);
    qp[i] = Q + row * (K >> 1) + (VPL / 2) * t;
    sp[i] = S + row * (K >> 4) + (VPL / 16) * t;
  }
  pdl_wait();  // the activations come from the kernel before
  pdl_trigger();
  const int chunk = warp;
  const int s0 = chunk * spans / CH, s1 = (chunk + 1) * spans / CH;
  float acc[MT][NT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[m][i][0] = acc[m][i][1] = acc[m][i][2] = acc[m][i][3] = 0.f;
#pragma unroll UNROLL
  for (int s = s0; s < s1; ++s) {
    const int k = s * SPAN;
    uint32_t wq[NT][WORDS];
    uint32_t sc[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      if (SPAN == 128) {
        const uint4 v = wv[i] ? ldg_stream(qp[i] + (k >> 1)) : make_uint4(0, 0, 0, 0);
        wq[i][0] = v.x, wq[i][1] = v.y, wq[i][2] = v.z, wq[i][3] = v.w;
        sc[i] = wv[i] ? *reinterpret_cast<const uint16_t*>(sp[i] + (k >> 4)) : 0;
      } else {
        const uint2 v = wv[i] ? ldg_stream2(qp[i] + (k >> 1)) : make_uint2(0, 0);
        wq[i][0] = v.x, wq[i][1] = v.y;
        sc[i] = wv[i] ? sp[i][k >> 4] : 0;
      }
    }
    // A word of 8 values a lane at a time (two k16 steps): its weights decoded once for every tile, each tile's rows
    // loaded for them and multiplied into NT column tiles (the same steps in the same order as k_gemm_skinny_fp4).
#pragma unroll
    for (int q = 0; q < WORDS; ++q) {
      uint32_t bw[NT][4];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        fp4x8_to_bf16(wq[i][q], bw[i]);
        const __nv_bfloat162 s2 = e4m3_bf16x2((sc[i] >> (8 * (q >> 1))) & 0xFF);  // one scale per 16 values
#pragma unroll
        for (int e = 0; e < 4; ++e) bw[i][e] = bf16x2_mul(bw[i][e], s2);
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const int ra_row = 16 * m + g, rb_row = ra_row + 8;
        const uint4 z = make_uint4(0, 0, 0, 0);
        const uint4 a = ra_row < rows ? *reinterpret_cast<const uint4*>(xh + size_t(ra_row) * ldk + VPL * t + k + 8 * q) : z;
        const uint4 b = rb_row < rows ? *reinterpret_cast<const uint4*>(xh + size_t(rb_row) * ldk + VPL * t + k + 8 * q) : z;
        const uint32_t a0[4] = {a.x, b.x, a.y, b.y}, a1[4] = {a.z, b.z, a.w, b.w};
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint32_t b0[2] = {bw[i][0], bw[i][1]}, b1[2] = {bw[i][2], bw[i][3]};
          mma_bf16(acc[m][i], a0, b0);
          mma_bf16(acc[m][i], a1, b1);
        }
      }
    }
  }
  // Tile by tile: the chunks' sums in order, as k_gemm_skinny_fp4 adds them.
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    if (16 * m >= rows) break;  // uniform across the block
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) red[chunk][i][lane][e] = acc[m][i][e];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NT * 32 * 4; idx += blockDim.x)
      skinny_store(red, idx, n_base, 16 * m, N, rows, y, ldy, accumulate, RS, SkinnySameColumn{});
    __syncthreads();  // red is written again for the next tile
  }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// ---- FP8 weights (e4m3 per row with a float scale): the output head, opt-in ----------------
// k_gemm_skinny with 8 bytes of e4m3 per lane and span instead of 16 of bf16:
// e4m3 values are exact in bf16, so the products are those of the bf16
// kernel on the rounded weights; the row's scale multiplies the column after
// the chunks are added.  The same fixed K chunks: every row count and
// configuration gives the same bits.
__device__ __forceinline__ void fp8x8_to_bf16(uint2 v, uint32_t out[4]) {
  uint32_t hw[4];
  e4m3x4_to_f16bits(v.x, hw);
  e4m3x4_to_f16bits(v.y, hw + 2);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[i]));
    out[i] = pack_bf16(f.x, f.y);
  }
}

template <int NT, bool R16, int WARPS, int UNROLL>
__global__ void __launch_bounds__(32 * WARPS) k_gemm_skinny_fp8(Parts x, int ldk, const uint8_t* __restrict__ W,
                                                                const float* __restrict__ RS, int N, int K,
                                                                float* __restrict__ y, int ldy, int rows,
                                                                int accumulate) {
  const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  const int n_base = blockIdx.x * 8 * NT;
  const uint8_t* wp[NT];
  bool wv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = n_base + i * 8 + g;
    wv[i] = n < N;
    wp[i] = W + size_t(wv[i] ? n : 0) * K + 8 * t;
  }
  skinny_body<NT, R16, WARPS, UNROLL>(x, ldk, N, K, y, ldy, rows, accumulate, [&](int i, int k) {
    const uint2 raw = wv[i] ? ldg_stream2(wp[i] + k) : make_uint2(0, 0);
    uint32_t w[4];
    fp8x8_to_bf16(raw, w);
    return make_uint4(w[0], w[1], w[2], w[3]);
  }, n_base, SkinnySameColumn{}, RS);
}

// The output head in FP8, 1..16 rows, as basalt's decode window product on FP8 rows (window_gemm_sliced.cuh, MIT,
// itself after Infernix's fp8_a16_sliced_k_mma, Apache-2.0): a block owns 16 weight rows over the whole K, its 4 warps
// each a fixed 64 values of every 256 (warp w: values 64 w .. 64 w + 63 of the group), the warps' sums added in warp
// order.  Thread (g, c) holds weight rows g and g + 8 and row g of each 8-row tile of the input; in its 64 values it
// takes 16 c .. 16 c + 15 (16 bytes a weight row), step s's k-slots {2c, 2c + 1} values 16c + 4s, + 1 and {2c + 8,
// 2c + 9} values 16c + 4s + 2, + 3, and multiplies the same values of its input row: plain dot products.  The rows
// are bf16 (their hi part: the rounding is far below e4m3's, and below llama.cpp's 8-bit inputs to its head), e4m3
// is exact in bf16.  A row's sums depend on K alone: every row count gives the same bits.
// xh is written by the preceding kernel in the stream (PDL): no __restrict__ so ptxas will not hoist reads into the
// read-only cache before pdl_wait().
template <int NT>
__global__ void __launch_bounds__(128) k_gemm_fp8_sliced(const bf16* xh, int ldk,
                                                         const uint8_t* __restrict__ W, const float* __restrict__ RS,
                                                         int N, int K, float* __restrict__ y, int ldy, int rows,
                                                         int accumulate) {
  constexpr int KW = 4, PS = 20;  // warps (K slices); floats a column of a warp's sums (16 rows, padded)
  __shared__ float part[KW][8 * NT][PS];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const int row0 = blockIdx.x * 16, groups = K / 256;
  const int r0 = min(row0 + g, N - 1), r1 = min(row0 + g + 8, N - 1);  // rows past the last read the last
  const uint8_t* w0 = W + size_t(r0) * K + 64 * warp + 16 * c;
  const uint8_t* w1 = W + size_t(r1) * K + 64 * warp + 16 * c;
  constexpr int AHEAD = 4;  // groups of weights in flight: the first ones issued before the wait (they are constant)
  uint4 q0[AHEAD], q1[AHEAD];
#pragma unroll
  for (int i = 0; i < AHEAD; ++i)
    if (i < groups) q0[i] = ldg_stream(w0 + size_t(i) * 256), q1[i] = ldg_stream(w1 + size_t(i) * 256);
  pdl_wait();  // the input rows come from the kernel before
  pdl_trigger();
  bool live[NT];
  const bf16* xr[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    live[t] = t * 8 + g < rows;
    xr[t] = xh + size_t(live[t] ? t * 8 + g : 0) * ldk + 64 * warp + 16 * c;
  }
  float acc[NT][4] = {};
#pragma unroll 1
  for (int gb = 0; gb < groups; gb += AHEAD) {
#pragma unroll
    for (int i = 0; i < AHEAD; ++i) {
      const int grp = gb + i;
      if (grp >= groups) break;
      uint32_t a0[8], a1[8];
      fp8x8_to_bf16(make_uint2(q0[i].x, q0[i].y), a0);
      fp8x8_to_bf16(make_uint2(q0[i].z, q0[i].w), a0 + 4);
      fp8x8_to_bf16(make_uint2(q1[i].x, q1[i].y), a1);
      fp8x8_to_bf16(make_uint2(q1[i].z, q1[i].w), a1 + 4);
      if (grp + AHEAD < groups)
        q0[i] = ldg_stream(w0 + size_t(grp + AHEAD) * 256), q1[i] = ldg_stream(w1 + size_t(grp + AHEAD) * 256);
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        if (t * 8 >= rows) continue;  // a tile wholly past the rows
        const uint4 z = make_uint4(0, 0, 0, 0);
        const uint4 xa = live[t] ? *reinterpret_cast<const uint4*>(xr[t] + size_t(grp) * 256) : z;
        const uint4 xb = live[t] ? *reinterpret_cast<const uint4*>(xr[t] + size_t(grp) * 256 + 8) : z;
        const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const uint32_t a[4] = {a0[2 * st], a1[2 * st], a0[2 * st + 1], a1[2 * st + 1]};
          const uint32_t b[2] = {xw[2 * st], xw[2 * st + 1]};
          mma_bf16(acc[t], a, b);
        }
      }
    }
  }
  // acc[t][e]: weight row g + 8 (e >> 1), input row 8 t + 2 c + (e & 1)
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e) part[warp][8 * t + 2 * c + (e & 1)][g + 8 * (e >> 1)] = acc[t][e];
  __syncthreads();
  for (int idx = threadIdx.x; idx < rows * 16; idx += 128) {
    const int col = idx >> 4, r = idx & 15, n = row0 + r;
    float v = part[0][col][r];
#pragma unroll
    for (int w = 1; w < KW; ++w) v += part[w][col][r];
    if (n < N) {
      v *= RS[n];
      float* dst = y + size_t(col) * ldy + n;
      *dst = accumulate ? *dst + v : v;
    }
  }
}

// grid N; block 256.  RS[n] = max|W[n]| / 448; codes e4m3(w / RS[n]), nearest.
__global__ void k_quantize_fp8_rows(const bf16* __restrict__ W, int K, uint8_t* __restrict__ Q, float* __restrict__ RS) {
  pdl_trigger();
  const int n = blockIdx.x;
  const bf16* w = W + size_t(n) * K;
  float amax = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(__bfloat162float(w[k])));
  amax = block_max(amax);
  const float rs = amax > 0.f ? amax / 448.f : 1.f;
  if (threadIdx.x == 0) RS[n] = rs;
  for (int k = threadIdx.x; k < K; k += blockDim.x)
    Q[size_t(n) * K + k] = uint8_t(__nv_cvt_float_to_fp8(__bfloat162float(w[k]) / rs, __NV_SATFINITE, __NV_E4M3));
}

// Activations for the skinny GEMMs: each float split into three bf16 parts (split3, as put() does), rows packed
// with stride K.
__global__ void k_split(const float* __restrict__ x, int ldx, int K, int total, uint32_t* __restrict__ hi,
                        uint32_t* __restrict__ mid, uint32_t* __restrict__ lo) {
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;  // one pair of values
  if (i >= total) return;
  const int r = i / (K / 2), c = 2 * (i - r * (K / 2));
  const float2 v = *reinterpret_cast<const float2*>(x + size_t(r) * ldx + c);
  split3(v.x, v.y, &hi[i], &mid[i], &lo[i]);
}

}  // namespace

// ---- launchers ------------------------------------------------------------------------------
void gemm_rows(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
               cudaStream_t st) {
  if (K <= 0 || (K % 8) != 0)
    throw std::logic_error("CUDA gemm_rows requires K to be a positive multiple of 8, got " + std::to_string(K));
  for (int r0 = 0; r0 < rows; r0 += 16) {
    const int rr = rows - r0 < 16 ? rows - r0 : 16;
    const float* xp = x + size_t(r0) * ldx;
    float* yp = y + size_t(r0) * ldy;
    dim3 grid(ceil_div(N, 16));
    if (rr <= 1) k_gemm_rows<1><<<grid, 128, 0, st>>>(xp, ldx, W, N, K, yp, ldy, rr, accumulate);
    else if (rr <= 2) k_gemm_rows<2><<<grid, 128, 0, st>>>(xp, ldx, W, N, K, yp, ldy, rr, accumulate);
    else if (rr <= 4) k_gemm_rows<4><<<grid, 128, 0, st>>>(xp, ldx, W, N, K, yp, ldy, rr, accumulate);
    else if (rr <= 8) k_gemm_rows<8><<<grid, 128, 0, st>>>(xp, ldx, W, N, K, yp, ldy, rr, accumulate);
    else k_gemm_rows<16><<<grid, 128, 0, st>>>(xp, ldx, W, N, K, yp, ldy, rr, accumulate);
  }
}

bool skinny_fits(const float* x, int ldx, const bf16* W, int K) {
  return (K % 32) == 0 && (ldx % 2) == 0 && (reinterpret_cast<uintptr_t>(x) % 8) == 0 &&
         (reinterpret_cast<uintptr_t>(W) % 16) == 0;
}

namespace {
// The scratch's three planes for rows x K (split_out gives a producer the same ones).
Parts parts_of(const Scratch& sc, int rows, int K) {
  constexpr const char* what = "a 1..16-row GEMM";
  return {sc.plane(0, rows, K, what), sc.plane(1, rows, K, what), sc.plane(2, rows, K, what)};
}

// Splits rows x K of x into the scratch; the three planes, stride K.
Parts split_rows(const Launch& L, const float* x, int ldx, int rows, int K) {
  const Parts p = parts_of(scratch(L), rows, K);
  const int total = int(size_t(rows) * K / 2);
  k_split<<<ceil_div(total, 256), 256, 0, L.st>>>(
      x, ldx, K, total, reinterpret_cast<uint32_t*>(const_cast<bf16*>(p.hi)),
      reinterpret_cast<uint32_t*>(const_cast<bf16*>(p.mid)), reinterpret_cast<uint32_t*>(const_cast<bf16*>(p.lo)));
  return p;
}

// The input a fused producer left for x == nullptr.
Parts presplit(const Launch& L, int rows, int K) { return parts_of(scratch(L), rows, K); }

// The carveout a launch of k_gemm_skinny asks for (launch_dependent_carved).  Every block reads all of its rows' K
// values in three planes (at 8 rows three times the weight bytes an nt = 1 block streams), from L1 as far as the
// shared memory beside it leaves room.  The driver's carveout leaves L1 little of it (an RTX PRO 6000: 64 KB of the
// SM's 128 shared at nt = 1, 100 KB at nt = 2), and the reads L1 misses go to the L2 slices the planes' addresses map
// to, a few hundred hot lines: the kernel's speed then follows where a session's scratch lands.  l1 (the tables'
// skinny_l1, by rule): the least carveout that keeps the blocks an SM, the rest L1, a property of the kernel and the
// device found once an instance; else -1, the driver's.  No instruction changes, so no bits.
template <int NT, bool R16, int WARPS, int UNROLL>
int skinny_carveout(bool l1) {
  if (!l1) return -1;
  static const int least = [] {
    cudaFuncAttributes kernel{};
    if (cudaFuncGetAttributes(&kernel, k_gemm_skinny<NT, R16, WARPS, UNROLL>) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    return least_carveout(kernel, 32 * WARPS);
  }();
  return least;
}

// Rows of a round of more than 16 (gemm_fp4_rows) as bf16 in abuf: the high part split_rows() gives them (the same
// rounding), without the two parts after it, for as many rows as the prefill rows the scratch holds.
const bf16* rows_hi(const Launch& L, const float* x, int ldx, int rows, int K) {
  const Scratch& sc = scratch(L);
  check_fits(size_t(rows) * K, sc.abuf_cap, "a round's GEMM of more than 16 rows");
  rows_to_bf16(x, ldx, rows, K, sc.abuf, L.st);
  return sc.abuf;
}
}  // namespace

template <int NT, int WARPS, int UNROLL>
void launch_skinny(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                   bool l1, const Launch& L) {
  const Parts p = x ? split_rows(L, x, ldx, rows, K) : presplit(L, rows, K);  // x == nullptr: a producer split it
  const dim3 grid(ceil_div(N, 8 * NT));
  if (rows <= 8) {
    if constexpr (bf16_skinny_active<NT, false, WARPS, UNROLL>(0))
      launch_dependent_carved(k_gemm_skinny<NT, false, WARPS, UNROLL>, grid, dim3(32 * WARPS), 0,
                              skinny_carveout<NT, false, WARPS, UNROLL>(l1), L, p, K, W, N, K, y, ldy, rows,
                              int(accumulate));
    else std::abort();
  } else {
    if constexpr (bf16_skinny_active<NT, true, WARPS, UNROLL>(0))
      launch_dependent_carved(k_gemm_skinny<NT, true, WARPS, UNROLL>, grid, dim3(32 * WARPS), 0,
                              skinny_carveout<NT, true, WARPS, UNROLL>(l1), L, p, K, W, N, K, y, ldy, rows,
                              int(accumulate));
    else std::abort();
  }
}

void gemm_skinny_launch(int cfg, bool l1, const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy,
                        int rows, bool accumulate, const Launch& L) {
  switch (cfg) {
#define X(i, nt, w, u) \
  case i: launch_skinny<nt, w, u>(x, ldx, W, N, K, y, ldy, rows, accumulate, l1, L); break;
    FLYX_BF16_SKINNY(X)
#undef X
    default: std::abort();
  }
}

void gemm_skinny_cfg(int cfg, const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows,
                     bool accumulate, const Launch& L) {
  const int l1 = opts(L).skinny_l1;
  gemm_skinny_launch(cfg, l1 >= 0 ? l1 == 1 : gemm_tuning_skinny_l1(opts(L).tuning), x, ldx, W, N, K, y, ldy, rows,
                     accumulate, L);
}

namespace {
template <int NT, int WARPS, int UNROLL>
int least_skinny_carveout(int rows) {
  if (rows <= 8) {
    if constexpr (bf16_skinny_active<NT, false, WARPS, UNROLL>(0))
      return skinny_carveout<NT, false, WARPS, UNROLL>(true);
  } else {
    if constexpr (bf16_skinny_active<NT, true, WARPS, UNROLL>(0))
      return skinny_carveout<NT, true, WARPS, UNROLL>(true);
  }
  return -1;  // not compiled for this GPU (a release build): never launched
}
}  // namespace

int gemm_skinny_least_carveout(int cfg, int rows) {
  switch (cfg) {
#define X(i, nt, w, u) \
  case i: return least_skinny_carveout<nt, w, u>(rows);
    FLYX_BF16_SKINNY(X)
#undef X
    default: return -1;
  }
}

// ---- 17..64 rows: k_gemm_skinny_mt -----------------------------------------------------------
namespace {
template <int NT, int CH, int UNROLL, int PARTS>
void launch_skinny_mt(const float* xf, int ldk, const bf16* W, int N, int K, float* y, int ldy, int rows,
                      int accumulate, const Launch& L) {
  if constexpr (!bf16_mt_active<NT, CH, UNROLL, PARTS>(0)) {
    std::abort();  // no table reaches it on any GPU (a release build compiles only what they reach)
  } else {
    const dim3 grid(ceil_div(N, 8 * NT), ceil_div(rows, 64)), block(32 * CH);
    auto run = [&](auto kernel) {
      launch_dependent(kernel, grid, block, L, xf, ldk, W, N, K, y, ldy, rows, accumulate);
    };
    if (rows <= 32) run(k_gemm_skinny_mt<NT, CH, UNROLL, 2, PARTS>);
    else if (rows <= 48) run(k_gemm_skinny_mt<NT, CH, UNROLL, 3, PARTS>);
    else run(k_gemm_skinny_mt<NT, CH, UNROLL, 4, PARTS>);
  }
}

void skinny_mt(int cfg, const float* xf, int ldk, const bf16* W, int N, int K, float* y, int ldy, int rows,
               int accumulate, const Launch& L) {
  switch (cfg) {
#define X(i, nt, ch, u, parts) \
  case i: launch_skinny_mt<nt, ch, u, parts>(xf, ldk, W, N, K, y, ldy, rows, accumulate, L); break;
    FLYX_BF16_MT(X)
#undef X
    default: std::abort();
  }
}
}  // namespace

const MtConfig kMtConfigs[] = {
#define X(i, nt, ch, u, parts) {nt, ch, u, parts},
    FLYX_BF16_MT(X)
#undef X
};
const int kMtConfigCount = FLYX_BF16_MT_COUNT;

void gemm_skinny_mt_cfg(int cfg, const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows,
                        bool accumulate, const Launch& L) {
  if (rows < 1 || rows > kMtMostRows || cfg < 0 || cfg >= kMtConfigCount || !x) std::abort();
  skinny_mt(cfg, x, ldx, W, N, K, y, ldy, rows, int(accumulate), L);
}

const Bf16Config kBf16Configs[] = {
#define X(i, nt, w, u) {nt, w, u},
    FLYX_BF16_SKINNY(X)
#undef X
};

const int kSkinnyConfigs = FLYX_BF16_SKINNY_COUNT;

bool gemm_skinny_cfg_compiled(int cfg, int rows) {
#if FLYX_TUNE_CANDIDATES
  (void)cfg, (void)rows;
  return true;
#else
  const int arch = compiled_arch();
  if (arch <= 0 || cfg < 0 || cfg >= FLYX_BF16_SKINNY_COUNT) return false;
  const int b = tables::arch_bucket(arch), hi = rows > 8 ? 1 : 0;
  return (tables::kReachBf16Skinny[b][hi] & (1u << cfg)) != 0;
#endif
}

bool gemm_fp4_cfg_compiled(int cfg, int rows) {
#if FLYX_TUNE_CANDIDATES
  (void)cfg, (void)rows;
  return true;
#else
  const int arch = compiled_arch();
  if (arch <= 0 || cfg < 0 || cfg >= FLYX_FP4_SKINNY_COUNT) return false;
  const int b = tables::arch_bucket(arch), hi = rows > 8 ? 1 : 0;
  return (tables::kReachFp4Skinny[b][hi] & (1ull << cfg)) != 0;
#endif
}

bool gemm_mt_cfg_compiled(int cfg) {
#if FLYX_TUNE_CANDIDATES
  (void)cfg;
  return true;
#else
  const int arch = compiled_arch();  // the loaded image's (a 120-virtual build's PTX on a newer GPU: 120's tables)
  if (arch <= 0 || cfg < 0 || cfg >= FLYX_BF16_MT_COUNT) return false;
  return (tables::kReachBf16Mt[tables::arch_bucket(arch)] & (1u << cfg)) != 0;
#endif
}

// A 1..16-row NVFP4 kernel's blocks: 8 NT weight rows each, as many as the GEMM's N (with a GLU, 4 NT outputs each:
// the same blocks for its 2 I rows).
template <int NT>
dim3 fp4_skinny_grid(int N, const Fp4Glu& glu) {
  return dim3(glu.out ? ceil_div(glu.I, 4 * NT) : ceil_div(N, 8 * NT));
}

template <int SPAN, int CH, int NT, int WARPS, int UNROLL>
void launch_skinny_fp4(const bf16* xh, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y,
                       int ldy, int rows, bool accumulate, const Fp4Glu& glu, const Launch& L) {
  const dim3 grid = fp4_skinny_grid<NT>(N, glu);
  if (rows <= 8) {
    if constexpr (fp4_skinny_active<SPAN, CH, NT, false, WARPS, UNROLL>(0))
      launch_dependent(k_gemm_skinny_fp4<SPAN, CH, NT, false, WARPS, UNROLL>, grid, dim3(32 * WARPS), L, xh, K, Q, S,
                       RS, N, K, y, ldy, rows, int(accumulate), glu);
    else std::abort();
  } else {
    if constexpr (fp4_skinny_active<SPAN, CH, NT, true, WARPS, UNROLL>(0))
      launch_dependent(k_gemm_skinny_fp4<SPAN, CH, NT, true, WARPS, UNROLL>, grid, dim3(32 * WARPS), L, xh, K, Q, S,
                       RS, N, K, y, ldy, rows, int(accumulate), glu);
    else std::abort();
  }
}

// 1..8 rows on a weights-as-A configuration's kernel (WA set, NT even), where gemm_fp4_wa_takes says: the grid and
// block of its plain kernel.
template <int SPAN, int CH, int NT, int WARPS, int UNROLL, int WA>
void launch_skinny_fp4_wa(const bf16* xh, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y,
                          int ldy, int rows, bool accumulate, const Fp4Glu& glu, const Launch& L) {
  if constexpr (WA != 0 && NT % 2 == 0 && fp4_wa_active<SPAN, CH, NT, WARPS, UNROLL>(0))
    launch_dependent(k_gemm_skinny_fp4_wa<SPAN, CH, NT, WARPS, UNROLL>, fp4_skinny_grid<NT>(N, glu), dim3(32 * WARPS),
                     L, xh, K, Q, S, RS, N, K, y, ldy, rows, int(accumulate), glu);
  else
    std::abort();  // a configuration without the kernel: gemm_fp4_wa_takes never says so
}

const Fp4Config kFp4Configs[] = {
#define X(i, span, ch, nt, w, u, bn, cw, st, sp, wa) {span, ch, nt, w, u, bn, cw, st, sp, wa},
    FLYX_FP4_SKINNY(X)
#undef X
};

const int kFp4ConfigCount = FLYX_FP4_SKINNY_COUNT;

bool gemm_fp4_wa_takes(int cfg, int rows) {
  return cfg >= 0 && cfg < kFp4ConfigCount && kFp4Configs[cfg].wa && rows >= 1 && rows <= 8 &&
         compiled_arch() == 120 && gemm_fp4_cfg_compiled(cfg, rows);
}

namespace {
// Configuration cfg's kernel for 1..16 rows of xh (the bf16 high parts [rows][K]), with glu's epilogue where glu.out
// is set (N = 2 glu.I, y unused): its TMA kernel where the GPU and the call take it, its weights-as-A kernel for 1..8
// rows on sm_120 code, else its plain kernel.  Whichever runs, the sums are the bits of cfg's span and chunks.
void fp4_skinny(int cfg, const bf16* xh, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y,
                int ldy, int rows, bool accumulate, const Fp4Glu& glu, const Launch& L) {
  const Fp4Config& c = kFp4Configs[cfg];
  // A wide-tile TMA configuration on its kernel where the GPU and the call allow it (sm_120a), else on the plain kernel
  // of its tile, warps and unrolling: the same bits (its span and chunks).
  if (c.bn && (glu.out ? gemm_fp4_tma_glu(xh, Q, S, RS, glu.I, K, glu.out, rows, glu.act, glu.exact != 0, c, L)
                       : gemm_fp4_tma(xh, Q, S, RS, N, K, y, ldy, rows, accumulate, c, L)))
    return;
  // A weights-as-A configuration on its kernel for 1..8 rows on sm_120 code, else on the plain kernel: the same bits.
  if (gemm_fp4_wa_takes(cfg, rows)) {
    switch (cfg) {
#define X(i, span, ch, nt, w, u, bn, cw, st, sp, wa) \
  case i: launch_skinny_fp4_wa<span, ch, nt, w, u, wa>(xh, Q, S, RS, N, K, y, ldy, rows, accumulate, glu, L); break;
      FLYX_FP4_SKINNY(X)
#undef X
      default: std::abort();
    }
    return;
  }
  switch (cfg) {
#define X(i, span, ch, nt, w, u, bn, cw, st, sp, wa) \
  case i: launch_skinny_fp4<span, ch, nt, w, u>(xh, Q, S, RS, N, K, y, ldy, rows, accumulate, glu, L); break;
    FLYX_FP4_SKINNY(X)
#undef X
    default: std::abort();
  }
}

// gemm_fp4_glu_takes but the option: the shapes and rows the GLU kernels take (gemm_fp4_glu_cfg's).
bool fp4_glu_fits(const float* x, int ldx, const bf16* out, int I, int K, int rows, const Launch& L) {
  if (rows < 1 || rows > 16 || I < 8 || I % 8 || K < 64 || K % 64 || !out ||
      (reinterpret_cast<uintptr_t>(out) & 15) || !L.scratch)
    return false;
  // gemm_fp4's 1..16-row kernels on x (split_rows), as it chooses them
  return !x || (ldx % 2 == 0 && (reinterpret_cast<uintptr_t>(x) % 8) == 0);
}
}  // namespace

void gemm_fp4_skinny_cfg(int cfg, const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int N,
                         int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  if (cfg < 0 || cfg >= kFp4ConfigCount) std::abort();
  const bf16* xh = (x ? split_rows(L, x, ldx, rows, K) : presplit(L, rows, K)).hi;  // only the high part is used
  fp4_skinny(cfg, xh, Q, S, RS, N, K, y, ldy, rows, accumulate, Fp4Glu{}, L);
}

bool gemm_fp4_glu_takes(const float* x, int ldx, const bf16* out, int I, int K, int rows, const Launch& L) {
  return opts(L).round_glu && fp4_glu_fits(x, ldx, out, I, K, rows, L);
}

// The gate|up GEMM's sums are gemm_fp4_skinny_cfg's for its 2 I columns on the same rows (the same xh, kernel choice
// and K partition), each gate and up times its row scale as that GEMM stores it; eval_glu_act and the bf16 rounding
// are swiglu_split's (k_swiglu: split3's high part, put()'s for a last odd output, both round to nearest).
void gemm_fp4_glu_cfg(int cfg, const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int I,
                      int K, bf16* out, int rows, int act, bool exact, const Launch& L) {
  if (cfg < 0 || cfg >= kFp4ConfigCount || !fp4_glu_fits(x, ldx, out, I, K, rows, L)) std::abort();
  const bf16* xh = (x ? split_rows(L, x, ldx, rows, K) : presplit(L, rows, K)).hi;
  fp4_skinny(cfg, xh, Q, S, RS, 2 * I, K, nullptr, 0, rows, false, Fp4Glu{out, I, act, int(exact)}, L);
}

namespace {
template <int SPAN, int CH, int NT, int UNROLL, int MT>
void launch_skinny_fp4_mt(const bf16* xh, int ldk, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K,
                          float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  launch_dependent(k_gemm_skinny_fp4_mt<SPAN, CH, NT, CH, UNROLL, MT>, dim3(ceil_div(N, 8 * NT)), dim3(32 * CH), L, xh,
                   ldk, Q, S, RS, N, K, y, ldy, rows, int(accumulate));
}

// The configurations the many-row kernel is compiled for (one chunk a warp): the 27B's and the 4B's 9..16-row ones.
// Column tiles a warp, whatever the configuration's (they change no bits): each A fragment a warp loads feeds that
// many MMAs, the loads the limit with two (RTX PRO 6000, the 27B's gate and up projection: 64 rows 325 -> 157 us, 32
// rows 137 -> 92; its down projection, 16 warps of at most 128 registers, four: 64 rows 185 -> 145).
template <int MT>
bool skinny_fp4_mt(const Fp4Config& c, const bf16* xh, int ldk, const uint8_t* Q, const uint8_t* S, const float* RS,
                   int N, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  constexpr int kWide = MT == 2 ? 6 : 8;
#define FLYX_FP4_MT(SPAN, CH, NT)                                                                                 \
  if (c.span == SPAN && c.chunks == CH && c.warps == CH) {                                                         \
    launch_skinny_fp4_mt<SPAN, CH, NT, 1, MT>(xh, ldk, Q, S, RS, N, K, y, ldy, rows, accumulate, L);               \
    return true;                                                                                                   \
  }
  FLYX_FP4_MT(128, 8, kWide)
  FLYX_FP4_MT(128, 16, 4)
  FLYX_FP4_MT(128, 4, kWide)
#undef FLYX_FP4_MT
  return false;
}
}  // namespace

void gemm_fp4_rows(const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K,
                   float* y, int ldy, int rows, bool accumulate, const Launch& L, int cfg) {
  if (rows <= 16 && cfg < 0) {
    gemm_fp4(x, ldx, Q, S, RS, N, K, y, ldy, rows, accumulate, L);
    return;
  }
  // Rows gemm_fp4 keeps from the configurations' kernels (its rule: a K that is no multiple of 64, an odd stride, rows
  // not 8-byte aligned; every 16 rows' slice lies as the first does): through gemm_fp4, 16 rows at a time.  With such a
  // K that is gemm_fp4_mma, a row's bits whatever the rows beside it.
  if (K % 64 != 0 || ldx % 2 != 0 || reinterpret_cast<uintptr_t>(x) % 8 != 0) {
    for (int r0 = 0; r0 < rows; r0 += 16)
      gemm_fp4(x + size_t(r0) * ldx, ldx, Q, S, RS, N, K, y + size_t(r0) * ldy, ldy, std::min(16, rows - r0),
               accumulate, L);
    return;
  }
  // The shape's configuration for 9..16 rows: its K partition is every row count's (one partition a shape).
  if (cfg < 0) cfg = gemm_config(opts(L).tuning, 1, N, K, 16);
  const Fp4Config& c = kFp4Configs[cfg];
  const bf16* xh = rows <= 64 ? rows_hi(L, x, ldx, rows, K) : nullptr;
  const bool done = rows <= 32   ? skinny_fp4_mt<2>(c, xh, K, Q, S, RS, N, K, y, ldy, rows, accumulate, L)
                    : rows <= 48 ? skinny_fp4_mt<3>(c, xh, K, Q, S, RS, N, K, y, ldy, rows, accumulate, L)
                    : rows <= 64 && skinny_fp4_mt<4>(c, xh, K, Q, S, RS, N, K, y, ldy, rows, accumulate, L);
  if (done) return;
  // Not compiled for this configuration (or more than 64 rows): 16 rows at a time, the same bits.
  for (int r0 = 0; r0 < rows; r0 += 16)
    gemm_fp4_skinny_cfg(cfg, x + size_t(r0) * ldx, ldx, Q, S, RS, N, K, y + size_t(r0) * ldy, ldy,
                        std::min(16, rows - r0), accumulate, L);
}

void quantize_fp8_rows(const bf16* W, int N, int K, uint8_t* Q, float* RS, cudaStream_t st) {
  k_quantize_fp8_rows<<<N, 256, 0, st>>>(W, K, Q, RS);
}

// 1..16 rows (K % 32 == 0); one configuration (16 warps, the bf16 head's): every one gives the same bits.
void gemm_fp8_skinny(const float* x, int ldx, const uint8_t* W, const float* RS, int N, int K, float* y, int ldy,
                     int rows, bool accumulate, const Launch& L) {
  const Parts p = split_rows(L, x, ldx, rows, K);
  if (gemm_fp8_skinny_rounds_input(K)) {  // the sliced kernel (bf16 rows); RTX PRO 6000, the 27B's head: 1.47 -> see the perf record
    if (rows <= 8)
      launch_dependent(k_gemm_fp8_sliced<1>, dim3(ceil_div(N, 16)), dim3(128), L, p.hi, K, W, RS, N, K, y, ldy, rows,
                       int(accumulate));
    else
      launch_dependent(k_gemm_fp8_sliced<2>, dim3(ceil_div(N, 16)), dim3(128), L, p.hi, K, W, RS, N, K, y, ldy, rows,
                       int(accumulate));
    return;
  }
  if (rows <= 8)
    launch_dependent(k_gemm_skinny_fp8<1, false, 16, 16>, dim3(ceil_div(N, 8)), dim3(512), L, p, K, W, RS, N, K, y,
                     ldy, rows, int(accumulate));
  else
    launch_dependent(k_gemm_skinny_fp8<2, true, 16, 8>, dim3(ceil_div(N, 16)), dim3(512), L, p, K, W, RS, N, K, y,
                     ldy, rows, int(accumulate));
}

void fp4_decode_test(const uint32_t* in, uint32_t* out, int n, cudaStream_t st) {
  k_fp4_decode_test<<<ceil_div(n, 128), 128, 0, st>>>(in, out, n);
}

}  // namespace flyx::cuda
