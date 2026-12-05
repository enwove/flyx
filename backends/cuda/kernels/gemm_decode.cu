// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// GEMMs for 1..16 rows (decode, verification, drafting): CUDA-core rows, bf16 and NVFP4 on tensor cores.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "flyx/gemm_tables.inc"
#include "backends/cuda/kernels/gemm_internal.h"
#include <type_traits>
#include <utility>

#ifndef FLYX_TUNE_CANDIDATES
#define FLYX_TUNE_CANDIDATES 1
#endif

namespace flyx::cuda {
namespace {

// HEAD: the kernels on three bf16 parts (W12's, gemm_skinny3's), which take the w12 rules; else the bf16 rules'.
template <int NT, bool R16, int WARPS, int UNROLL, bool HEAD, int SPLIT = 1>
__host__ __device__ constexpr bool bf16_skinny_active(int cc) {
#if FLYX_TUNE_CANDIDATES
  (void)cc;
  return true;
#else
  const int b = tables::arch_bucket(cc);
  const unsigned mask = HEAD ? tables::kReachW12Skinny[b][R16 ? 1 : 0] : tables::kReachBf16Skinny[b][R16 ? 1 : 0];
  bool hit = false;
#define X(i, nt, w, u, sp) \
  if ((mask & (1u << i)) && nt == NT && w == WARPS && u == UNROLL && sp == SPLIT) hit = true;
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
  const unsigned mask = tables::kReachFp4Skinny[tables::arch_bucket(cc)][R16 ? 1 : 0];
  bool hit = false;
#define X(i, span, ch, nt, w, u) \
  if ((mask & (1u << i)) && span == SPAN && ch == CH && nt == NT && w == WARPS && u == UNROLL) hit = true;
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
  const unsigned mask = tables::kReachFp4Skinny[tables::arch_bucket(cc)][1];
  bool hit = false;
#define X(i, span, ch, nt, w, u) \
  if ((mask & (1u << i)) && span == SPAN && ch == CH && w == CH) hit = true;
  FLYX_FP4_SKINNY(X)
#undef X
  return hit;
#endif
}

template <int NT, int CH, int UNROLL>
__host__ __device__ constexpr bool bf16_mt_active(int cc) {
#if FLYX_TUNE_CANDIDATES
  (void)cc;
  return true;
#else
  const unsigned mask = tables::kReachBf16Mt[tables::arch_bucket(cc)];
  bool hit = false;
#define X(i, nt, ch, u) \
  if ((mask & (1u << i)) && nt == NT && ch == CH && u == UNROLL) hit = true;
  FLYX_BF16_MT(X)
#undef X
  return hit;
#endif
}

template <int WARPS, int TILES, int GROUP, int LOAD>
__host__ __device__ constexpr bool bf16_fold_active(int cc) {
#if FLYX_TUNE_CANDIDATES
  (void)cc;
  return true;
#else
  const unsigned mask = tables::kReachBf16Fold[tables::arch_bucket(cc)];
  bool hit = false;
#define X(i, w, t, g, l) \
  if ((mask & (1u << i)) && w == WARPS && t == TILES && g == GROUP && l == LOAD) hit = true;
  FLYX_BF16_FOLD(X)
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
// pair).  Activations are bf16 rows: each float32 value rounded once to
// nearest, as a producer or rows_to_bf16 writes them; one MMA a k16 step.
// The kernels on three bf16 parts (the output head's, gemm_skinny3's) take the
// float32 rows so (the high part, the remainder, the remainder's remainder: 24
// significant bits, as float32), three MMAs a step, the smallest parts first.  The products of bf16
// weights and bf16 parts are exact, so the sums are float32's.  The kernel on two parts
// (gemm_skinny2's) reads the float32 rows and splits each value as it loads it (its bf16
// and the bf16 of what that leaves: 16 significant bits), two MMAs a step, the smaller first.
//
// K is cut into kSkinnyChunks fixed chunks, each summed on its own and the
// chunks added in order, whatever the number of warps; chunk c is every
// kSkinnyChunks-th pair of 32-value spans from pair c (interleaved: a block's
// warps stream neighbouring spans of its rows, which DRAM serves faster than 16
// streams a row apart, 1.4 TB/s at K = 17408 on an RTX PRO 6000 against 1.2 for
// contiguous chunks; by pairs, as W12's lanes load a pair's bytes at once and keep
// them): every configuration
// (tile, warps, unroll, the blocks a column tile's chunks are shared by) gives
// bit-identical results, so a tuning table can pick one per shape and row count
// freely.
constexpr int kSkinnyChunks = 16;

// The output column of a result column: itself (cols maps it for a gathered GEMM).
struct SkinnySameColumn {
  __device__ __forceinline__ int operator()(int c) const { return c; }
};

// A skinny GEMM's input: rows of K values as bf16 planes, stride K each: hi the bf16 rows; for the kernels on three
// parts also mid and lo, the parts k_split leaves; for the kernel on two parts none of them but the float32 rows, f32
// (stride the kernel's ldk), which it splits as it loads them.
struct Parts {
  const bf16 *hi, *mid, *lo;
  const float* f32 = nullptr;
};

// A lane's eight float32 inputs of a span (8-byte aligned) as two bf16 parts (split2: each value's bf16 and the bf16 of
// what that leaves), or zeros: the two-part kernel's.
__device__ __forceinline__ void split8_two(const float* p, bool ok, uint4& hi, uint4& lo) {
  hi = lo = make_uint4(0, 0, 0, 0);
  if (!ok) return;
  uint32_t* h = &hi.x;
  uint32_t* l = &lo.x;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float2 v = *reinterpret_cast<const float2*>(p + 2 * q);
    split2(v.x, v.y, h + q, l + q);
  }
}

// The A fragments of one row half for k16 step j (values 8t+4j+{0,1} as the low pair, +{2,3} as the high pair).
__device__ __forceinline__ void part_frags(const uint4& a, const uint4& b, int j, uint32_t (&f)[4]) {
  f[0] = j ? a.z : a.x;
  f[1] = j ? b.z : b.x;
  f[2] = j ? a.w : a.y;
  f[3] = j ? b.w : b.y;
}

// The body of k_gemm_skinny for any weight storage: load(i, k) returns the
// lane's 8 bf16 weights (as 4 bf16x2 words) of row n_base + 8 i + g at
// k + 8t .. k + 8t + 7.  Two storages that load the same bf16 values give the
// same bits.  Result column c (n_base <= c < n_base + 8 NT, c < N) goes to
// y's column cols(c); a column's sum depends only on its own weights.  PARTS:
// the input's, 1 (the bf16 rows, one MMA a step), 2 (gemm_skinny2's: the float32 rows, split as they load) or 3
// (gemm_skinny3's, the head's).
template <int NT, bool R16, int WARPS, int UNROLL, int PARTS = 3, class Load, class Cols = SkinnySameColumn>
__device__ __forceinline__ void skinny_body(Parts x, int ldk, int N, int K, float* y, int ldy, int rows,
                                            int accumulate, Load load, int n_base, Cols cols = {}) {
  static_assert(kSkinnyChunks % WARPS == 0, "warps must divide the chunks");
  static_assert(PARTS >= 1 && PARTS <= 3, "the bf16 rows, two parts or three");
  constexpr int CPW = kSkinnyChunks / WARPS;
  __shared__ float red[kSkinnyChunks][NT][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int spans = K >> 5;
  const bool ra = g < rows, rb = R16 && g + 8 < rows;
  const size_t oa = size_t(g) * ldk + 8 * t, ob = size_t(g + 8) * ldk + 8 * t;
  pdl_wait();  // the activations come from the kernel before
#pragma unroll 1
  for (int c = 0; c < CPW; ++c) {
    const int chunk = warp * CPW + c;
    float acc[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll UNROLL
    // the chunk's spans: every 16th pair of them, interleaved (a pair is the 64 values W12's lanes load at once)
    for (int s = 2 * chunk; s < spans; s += (s & 1) ? 2 * kSkinnyChunks - 1 : 1) {
      const int k = s << 5;
      uint4 w[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) w[i] = load(i, k);
      const uint4 z = make_uint4(0, 0, 0, 0);
      // Row g's parts, then row g + 8's: in this order k_gemm_skinny's three parts at 9..16 rows run 3.5% faster than
      // with both rows' high parts first (Qwen3.8-27B's head, cuda_bench head), W12's as fast.
      uint4 ah, am, al, bh, bm, bl;
      if constexpr (PARTS == 2) {
        split8_two(x.f32 + oa + k, ra, ah, am);
        split8_two(x.f32 + ob + k, rb, bh, bm);
        al = bl = z;
      } else {
        constexpr bool three = PARTS == 3;
        ah = ra ? *reinterpret_cast<const uint4*>(x.hi + oa + k) : z;
        am = three && ra ? *reinterpret_cast<const uint4*>(x.mid + oa + k) : z;
        al = three && ra ? *reinterpret_cast<const uint4*>(x.lo + oa + k) : z;
        bh = rb ? *reinterpret_cast<const uint4*>(x.hi + ob + k) : z;
        bm = three && rb ? *reinterpret_cast<const uint4*>(x.mid + ob + k) : z;
        bl = three && rb ? *reinterpret_cast<const uint4*>(x.lo + ob + k) : z;
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        // row g / row g+8, low pair then high pair (values 8t+4j+{0,1}, +{2,3})
        uint32_t hi[4], mid[4], lo[4];
        part_frags(ah, bh, j, hi);
        if constexpr (PARTS >= 2) part_frags(am, bm, j, mid);
        if constexpr (PARTS == 3) part_frags(al, bl, j, lo);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint32_t bf[2] = {j == 0 ? w[i].x : w[i].z, j == 0 ? w[i].y : w[i].w};
          if constexpr (PARTS == 3) mma_bf16(acc[i], lo, bf);
          if constexpr (PARTS >= 2) mma_bf16(acc[i], mid, bf);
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
  // Add the chunks in order and store.
  for (int idx = threadIdx.x; idx < NT * 32 * 4; idx += blockDim.x) {
    const int i = idx / 128, l = (idx / 4) & 31, e = idx & 3;
    float v = 0.f;
#pragma unroll
    for (int c = 0; c < kSkinnyChunks; ++c) v += red[c][i][l][e];
    const int r = (l >> 2) + (e >> 1) * 8, col = n_base + i * 8 + 2 * (l & 3) + (e & 1);
    if (r < rows && col < N) {
      float* dst = y + size_t(r) * ldy + cols(col);
      *dst = accumulate ? *dst + v : v;
    }
  }
}

// PARTS 1: the bf16 rows (the bf16 rules' configurations); 2: two parts of the float32 rows (gemm_skinny2: the bf16x2
// rules'); 3: three parts (gemm_skinny3: the w12 rules'); 2 and 3 where the w12 rules or the bf16x2 ones reach.
template <int NT, bool R16, int WARPS, int UNROLL, int PARTS>
__global__ void __launch_bounds__(32 * WARPS) k_gemm_skinny(Parts x, int ldk, const bf16* __restrict__ W, int N,
                                                            int K, float* __restrict__ y, int ldy, int rows,
                                                            int accumulate) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!bf16_skinny_active<NT, R16, WARPS, UNROLL, (PARTS > 1)>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  pdl_trigger();
  const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  const bf16* wp[NT];
  bool wv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = blockIdx.x * 8 * NT + i * 8 + g;
    wv[i] = n < N;
    wp[i] = W + size_t(wv[i] ? n : 0) * K + 8 * t;
  }
  skinny_body<NT, R16, WARPS, UNROLL, PARTS>(x, ldk, N, K, y, ldy, rows, accumulate, [&](int i, int k) {
    return wv[i] ? ldg_stream(wp[i] + k) : make_uint4(0, 0, 0, 0);
  }, blockIdx.x * 8 * NT);
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// k_gemm_skinny (bf16 rows) with its chunks shared by SPLIT blocks a column tile (grid.y): each block's WARPS warps
// sum chunks s * 16 / SPLIT .. of their spans as k_gemm_skinny's warps do and store them (part:
// [tile][chunk][NT][32][4]); the tile's last block to finish (ticket) adds the 16 in order, as k_gemm_skinny does,
// and resets the ticket: the same bits from more, smaller blocks, for a GEMM of few column tiles.  xh is written by
// the kernel before (PDL): no __restrict__.
template <int NT, bool R16, int WARPS, int UNROLL, int SPLIT>
__global__ void __launch_bounds__(32 * WARPS) k_gemm_skinny_split(const bf16* xh, int ldk, const bf16* __restrict__ W,
                                                                  int N, int K, float* __restrict__ y, int ldy,
                                                                  int rows, int accumulate, float* __restrict__ part,
                                                                  unsigned* __restrict__ ticket) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!bf16_skinny_active<NT, R16, WARPS, UNROLL, false, SPLIT>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  static_assert(kSkinnyChunks % (SPLIT * WARPS) == 0, "the blocks' warps share the chunks evenly");
  constexpr int CPB = kSkinnyChunks / SPLIT, CPW = CPB / WARPS;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x, n_base = tile * 8 * NT;
  const bf16* wp[NT];
  bool wv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = n_base + i * 8 + g;
    wv[i] = n < N;
    wp[i] = W + size_t(wv[i] ? n : 0) * K + 8 * t;
  }
  const int spans = K >> 5;
  const bool ra = g < rows, rb = R16 && g + 8 < rows;
  const size_t oa = size_t(g) * ldk + 8 * t, ob = size_t(g + 8) * ldk + 8 * t;
  float* tp = part + size_t(tile) * kSkinnyChunks * NT * 128;
  pdl_wait();
#pragma unroll 1
  for (int c = 0; c < CPW; ++c) {
    const int chunk = blockIdx.y * CPB + warp * CPW + c;
    float acc[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll UNROLL
    for (int s = 2 * chunk; s < spans; s += (s & 1) ? 2 * kSkinnyChunks - 1 : 1) {
      const int k = s << 5;
      uint4 w[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) w[i] = wv[i] ? ldg_stream(wp[i] + k) : make_uint4(0, 0, 0, 0);
      const uint4 z = make_uint4(0, 0, 0, 0);
      const uint4 ah = ra ? *reinterpret_cast<const uint4*>(xh + oa + k) : z;
      const uint4 bh = rb ? *reinterpret_cast<const uint4*>(xh + ob + k) : z;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t hi[4];
        part_frags(ah, bh, j, hi);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint32_t bf[2] = {j == 0 ? w[i].x : w[i].z, j == 0 ? w[i].y : w[i].w};
          mma_bf16(acc[i], hi, bf);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < NT; ++i)
      *reinterpret_cast<float4*>(tp + (size_t(chunk) * NT + i) * 128 + lane * 4) =
          make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  }
  __threadfence();
  __syncthreads();
  __shared__ bool last;
  if (threadIdx.x == 0) last = atomicAdd(ticket + tile, 1u) == SPLIT - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int idx = threadIdx.x; idx < NT * 32 * 4; idx += blockDim.x) {
    const int i = idx / 128, l = (idx / 4) & 31, e = idx & 3;
    float v = 0.f;
#pragma unroll
    for (int c = 0; c < kSkinnyChunks; ++c) v += __ldcg(tp + (size_t(c) * NT + i) * 128 + l * 4 + e);
    const int r = (l >> 2) + (e >> 1) * 8, col = n_base + i * 8 + 2 * (l & 3) + (e & 1);
    if (r < rows && col < N) {
      float* dst = y + size_t(r) * ldy + col;
      *dst = accumulate ? *dst + v : v;
    }
  }
  if (threadIdx.x == 0) ticket[tile] = 0;
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// A lane's eight inputs of a span as bf16 pairs: the bf16 rows' 16 bytes, or eight float32 values (8-byte aligned)
// rounded to nearest as rows_to_bf16 rounds them; zeros past the rows.
__device__ __forceinline__ uint4 bf16x8(const bf16* p, bool ok) {
  return ok ? *reinterpret_cast<const uint4*>(p) : make_uint4(0, 0, 0, 0);
}
__device__ __forceinline__ uint4 bf16x8(const float* p, bool ok) {
  if (!ok) return make_uint4(0, 0, 0, 0);
  uint32_t w[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float2 v = *reinterpret_cast<const float2*>(p + 2 * q);
    w[q] = pack_bf16(v.x, v.y);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// The same GEMM on up to 16 MT rows (a round of more than 16 rows: a wide one, several sessions', a large tree's,
// docs/design/tree-verification.md phase 2): each span's weights loaded once and multiplied into MT tiles of 16 rows.
// With one chunk a warp (CH == kSkinnyChunks) a row's MMAs and sums are the ones k_gemm_skinny does for it (its
// chunk's spans and k16 steps in order, the chunks added in order; the rows beside it in a tile change nothing), so
// every row gets the bits of the 1..16-row kernel: a round's (bf16_rows).  A drafting pass's take the chunks K gives
// them (gemm_draft_chunks: 8 or 16), deterministic but not those bits.  T: the inputs, float32 rows rounded to bf16
// as they load (rows_to_bf16's values, without a launch of their own) or the bf16 rows staged before.  Several weights
// on the same rows go in one launch (MtGroups: a drafting pass's base weight and its adapter's a, or the adapters' b
// side by side): each block computes 8 NT columns of one of them, from its own columns of the input.  More than 64
// rows (DSpine's walk) go in one launch too: blockIdx.y the block's 64 of them, every row's arithmetic the same.
template <int NT, int CH, int UNROLL, int MT, class T>
__global__ void __launch_bounds__(32 * CH) k_gemm_skinny_mt(const T* x, int ldk, int K,
                                                            const __grid_constant__ MtGroups gs, int rows) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!bf16_mt_active<NT, CH, UNROLL>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  pdl_trigger();
  __shared__ float red[CH][NT][32][4];
  int gi = 0;  // the block's weight (uniform)
  while (gi + 1 < gs.n && int(blockIdx.x) >= gs.g[gi + 1].first_block) ++gi;
  const MtOut& o = gs.g[gi];
  const int N = o.N;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n_base = (int(blockIdx.x) - o.first_block) * 8 * NT;
  const int spans = K >> 5;
  const bf16* wp[NT];
  bool wv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = n_base + i * 8 + g;
    wv[i] = n < N;
    wp[i] = o.W + size_t(wv[i] ? n : 0) * K + 8 * t;
  }
  const size_t r0 = size_t(blockIdx.y) * 64;  // the block's first row
  rows = min(rows - int(r0), 64);
  const T* xr = x + o.x_col + r0 * ldk + 8 * t;
  pdl_wait();  // the activations come from the kernel before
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
      const uint4 ah = bf16x8(xr + size_t(ra_row) * ldk + k, ra_row < rows);
      const uint4 bh = bf16x8(xr + size_t(rb_row) * ldk + k, rb_row < rows);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t hi[4];
        part_frags(ah, bh, j, hi);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint32_t bf[2] = {j == 0 ? w[i].x : w[i].z, j == 0 ? w[i].y : w[i].w};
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
        const size_t at = (r0 + r) * o.ldy + col;
        if (o.y16) {
          o.y16[at] = __float2bfloat16_rn(v);
        } else {
          float* dst = o.y + at;
          *dst = o.accumulate ? *dst + v : v;
        }
      }
    }
    __syncthreads();  // red is written again for the next tile
  }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// A lane's 8 weights of a span for k_gemm_skinny_fold, as its configuration's load flavor loads them.
template <int LOAD>
__device__ __forceinline__ uint4 fold_load(const bf16* p) {
  if constexpr (LOAD == kFoldLoadCs) return ldg_cs(p);
  else return ldg_stream(p);
}

// A round's rows past 16 with its chunks folded in order: k_gemm_skinny's MMAs, chunks and sum for every row, so its
// bits, with each chunk's sum added to the row's total (from zero, in chunk order: the 1..16-row kernel's ordered sum)
// once the chunk is done, so that only GROUP chunks are summed at a time and a block's warps take columns, not chunks.
// A block of WARPS warps computes 8 WARPS columns (8 a warp) of 16 TILES rows; the chunks GROUP at a time, chunk group
// q (chunks q GROUP ..) in steps of K's order, step j the pairs of spans q GROUP + p + 16 j (p < GROUP, each pair's
// spans in order).  A step's rows go to shared memory by cp.async a step ahead (two steps' buffers), the warp's
// weights to registers a step ahead.  Against k_gemm_skinny_mt, whose warps each sum one chunk for all of a block's
// columns and so hold sixteen chunks' sums of them at once, a block reads its rows from L2 for more columns (RTX PRO
// 6000, Qwen3.8-27B's gate|up at 64 rows: 241 us against 268), and its row groups (blocks of the same columns, adjacent
// in launch order: (column tile, row group) a block, row groups fastest) read the columns' weights from DRAM once,
// the others from L2, so a GEMM of few columns still fills the SMs.  The blocks of the first wave (first_wave: the
// blocks resident at once) ask L2 for their columns' first step of weights before they wait for the kernel before
// (weights no kernel writes), so their first loads after the wait find them there.  LOAD: how the weights load
// (kFoldLoadNc: ldg_stream; kFoldLoadCs: ldg_cs, evicted first), the same values.  x: the bf16 rows (stride ldk),
// which the kernel before writes (no __restrict__).
template <int WARPS, int TILES, int GROUP, int LOAD>
__global__ void __launch_bounds__(32 * WARPS, 1) k_gemm_skinny_fold(const bf16* x, int ldk, const bf16* __restrict__ W,
                                                                    int N, int K, float* __restrict__ y, int ldy,
                                                                    int rows, int accumulate, int first_wave) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!bf16_fold_active<WARPS, TILES, GROUP, LOAD>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  static_assert(kSkinnyChunks % GROUP == 0, "the groups take the chunks evenly");
  constexpr int SPANS = 2 * GROUP, ROWS = 16 * TILES, THREADS = 32 * WARPS;
  constexpr int STAGE = SPANS * ROWS * 4;  // a step's rows in shared memory, 16 bytes a piece: [SPANS][ROWS][4]
  extern __shared__ uint4 fold_rows[];     // two steps'
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int groups = (rows + ROWS - 1) / ROWS, tile = int(blockIdx.x) / groups;
  const int r0 = (int(blockIdx.x) - tile * groups) * ROWS, nr = min(rows - r0, ROWS);  // the block's rows
  const int n = tile * 8 * WARPS + warp * 8 + g;
  const bool wv = n < N;
  const bf16* wp = W + size_t(wv ? n : 0) * K + 8 * t;
  const bf16* xr = x + size_t(r0) * ldk;
  const int spans = K >> 5;
  // a group's steps: chunk q GROUP's pairs, the most of the group's chunks
  const int steps = (((spans + 1) >> 1) + kSkinnyChunks - 1) / kSkinnyChunks, total = kSkinnyChunks / GROUP * steps;
  // the span s of step st's s-th (pair p = s / 2, its span s % 2); spans >= `spans` are past K
  auto span_of = [&](int st, int s) {
    const int q = st / steps, j = st - q * steps;
    return 2 * (q * GROUP + (s >> 1) + kSkinnyChunks * j) + (s & 1);
  };
  // step st's rows (a row's two spans of a pair, 128 bytes, together) into buffer st % 2; zeros past the rows and K
  auto stage = [&](int st) {
    uint4* dst = fold_rows + (st & 1) * STAGE;
    for (int i = threadIdx.x; i < STAGE; i += THREADS) {
      const int p = i / (ROWS * 8), r = (i >> 3) % ROWS, s = 2 * p + ((i >> 2) & 1), q = i & 3;
      const int sp = span_of(st, s);
      const bool ok = r < nr && sp < spans;
      cp_async16(dst + (s * ROWS + r) * 4 + q, xr + (ok ? size_t(r) * ldk + sp * 32 + 8 * q : 0), ok);
    }
  };
  auto load_w = [&](int st, uint4 (&w)[SPANS]) {
#pragma unroll
    for (int s = 0; s < SPANS; ++s) {
      const int sp = span_of(st, s);
      w[s] = wv && sp < spans ? fold_load<LOAD>(wp + sp * 32) : make_uint4(0, 0, 0, 0);
    }
  };
  float acc[GROUP][TILES][4], tot[TILES][4];
#pragma unroll
  for (int m = 0; m < TILES; ++m)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      tot[m][e] = 0.f;
#pragma unroll
      for (int p = 0; p < GROUP; ++p) acc[p][m][e] = 0.f;
    }
  uint4 wn[SPANS];
  if (int(blockIdx.x) < first_wave)  // step 0: spans 0 .. SPANS - 1 of each of the block's columns, its first bytes
    for (int i = threadIdx.x; i < 8 * WARPS; i += THREADS)
      if (const int c = tile * 8 * WARPS + i; c < N) prefetch_l2(W + size_t(c) * K, uint32_t(min(spans, SPANS)) * 64);
  pdl_wait();  // the rows (and y, accumulating) come from the kernels before
  load_w(0, wn);
  stage(0);
  cp_async_commit();
  for (int st = 0; st < total; ++st) {
    uint4 w[SPANS];
#pragma unroll
    for (int s = 0; s < SPANS; ++s) w[s] = wn[s];
    if (st + 1 < total) {
      stage(st + 1);
      load_w(st + 1, wn);
    }
    cp_async_commit();
    cp_async_wait<1>();  // step st's rows are in
    __syncthreads();
    const uint4* a = fold_rows + (st & 1) * STAGE;
#pragma unroll
    for (int s = 0; s < SPANS; ++s) {
      if (span_of(st, s) >= spans) continue;  // uniform: past K (a chunk with fewer pairs, an odd span count)
#pragma unroll
      for (int m = 0; m < TILES; ++m) {
        const uint4 ah = a[(s * ROWS + 16 * m + g) * 4 + t], bh = a[(s * ROWS + 16 * m + g + 8) * 4 + t];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t hi[4];
          part_frags(ah, bh, j, hi);
          const uint32_t bf[2] = {j == 0 ? w[s].x : w[s].z, j == 0 ? w[s].y : w[s].w};
          mma_bf16(acc[s >> 1][m], hi, bf);
        }
      }
    }
    if ((st + 1) % steps == 0) {  // the group's chunks are done: into the totals in chunk order
#pragma unroll
      for (int p = 0; p < GROUP; ++p)
#pragma unroll
        for (int m = 0; m < TILES; ++m)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            tot[m][e] += acc[p][m][e];
            acc[p][m][e] = 0.f;
          }
    }
    __syncthreads();  // buffer st % 2 read by every warp before step st + 2's rows refill it
  }
#pragma unroll
  for (int m = 0; m < TILES; ++m)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int r = 16 * m + g + (e >> 1) * 8, col = tile * 8 * WARPS + warp * 8 + 2 * t + (e & 1);
      if (r < nr && col < N) {
        float* dst = y + size_t(r0 + r) * ldy + col;
        *dst = accumulate ? *dst + tot[m][e] : tot[m][e];
      }
    }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// A lane's eight float32 inputs of a span (8-byte aligned) as the three bf16 parts k_split leaves of them (split3 on
// the same pairs), or zeros: mt3_body's.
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

// The output head's GEMMs of 17..64 rows (a round of several sequences) on float32 rows as three bf16 parts, for any
// weight storage (k_gemm_w12_mt's W12, k_gemm_skinny3_mt's bf16): k_gemm_skinny_mt's loop over MT tiles of 16 rows,
// each span's weights loaded once for all of them, one chunk a warp (kSkinnyChunks), each k16 step's three MMAs the
// smallest parts first and the chunks added in order, as k_gemm_skinny gives a row in three parts: every row
// gemm_skinny3's bits.  load(i, k) returns the lane's 8 bf16 weights of column n_base + 8 i + g at k + 8t .. k + 8t +
// 7 (skinny_body's), store(r, col, v) puts row r's result of column col (r < rows, col < N).  The block's rows: x32
// (float32, at most 64), stride ldk.
template <int NT, int UNROLL, int MT, class Load, class Store>
__device__ __forceinline__ void mt3_body(const float* x32, int ldk, int K, int N, int rows, int n_base, Load load,
                                         Store store) {
  constexpr int CH = kSkinnyChunks;
  __shared__ float red[CH][NT][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int spans = K >> 5;
  pdl_wait();  // the activations come from the kernel before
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
    for (int i = 0; i < NT; ++i) w[i] = load(i, k);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int ra_row = 16 * m + g, rb_row = ra_row + 8;
      const size_t oa = size_t(ra_row) * ldk + 8 * t + k, ob = size_t(rb_row) * ldk + 8 * t + k;
      uint4 ah, am, al, bh, bm, bl;
      split8(x32 + oa, ra_row < rows, ah, am, al);
      split8(x32 + ob, rb_row < rows, bh, bm, bl);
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
      if (r < rows && col < N) store(r, col, v);
    }
    __syncthreads();  // red is written again for the next tile
  }
}

// Column j of a list of the head's columns: cols[j], or j where there is no list (every column).
__device__ __forceinline__ int listed_col(const int* cols, int j) { return cols ? cols[j] : j; }

// The columns cols[0 .. *count) of the head's bf16 GEMM (k_gemm_skinny in three
// parts; the certified head's survivors; cols null: 0 .. *count): each with the bits it gives them,
// written to y's column cols[j].  A block takes groups of 8 NT listed columns in turn.
template <int NT, bool R16, int WARPS, int UNROLL>
__global__ void __launch_bounds__(32 * WARPS) k_gemm_skinny_cols(Parts x, int ldk,
                                                                 const bf16* __restrict__ W, const int* cols,
                                                                 const int* count, int K, float* __restrict__ y,
                                                                 int ldy, int rows) {
  pdl_trigger();
  pdl_wait();  // the list comes from the kernel before
  const int N = *count;
  const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  for (int base = blockIdx.x * 8 * NT; base < N; base += gridDim.x * 8 * NT) {
    __syncthreads();  // the previous group's partial sums are read
    const bf16* wp[NT];
    bool wv[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int j = base + i * 8 + g;
      wv[i] = j < N;
      wp[i] = W + size_t(wv[i] ? listed_col(cols, j) : 0) * K + 8 * t;
    }
    skinny_body<NT, R16, WARPS, UNROLL>(x, ldk, N, K, y, ldy, rows, 0, [&](int i, int k) {
      return wv[i] ? ldg_stream(wp[i] + k) : make_uint4(0, 0, 0, 0);
    }, base, [&](int c) { return listed_col(cols, c); });
  }
}

// ---- W12: bf16 weights in 12 bits, lossless (SpecPilot, arXiv 2611.02501) ---------------------
// Per row n an exponent window e0[n] .. e0[n] + 15.  A weight in it is sign |
// exponent - e0 (4 bits) | mantissa (7 bits): the high plane holds sign,
// offset and the top 3 mantissa bits in a byte, the low plane the low 4
// mantissa bits (two weights a byte, the lower k in the low nibble).  Both
// planes are in lane order per 64 weights (two 32-wide spans): the 8 weights
// lane t takes from span 2p and from span 2p + 1 sit together (w12_hi_at,
// w12_lo_at), so a lane reads both spans in one 16-byte and one 8-byte load.  The
// rest (zeros, denormals, exponents outside the window) and in-window weights
// whose code is the marker (offset 15, mantissa 127) are escapes: the marker
// in the planes, the exact bits in the row's escape list (k, bf16), sorted by
// k.  Decoding gives the bf16 weights back bit for bit (make_head_w12 checks
// every one at load), so the GEMM's products and sums are those of the bf16
// kernel.  Qwen3.5-4B's head: 7.75e-5 of its weights are escapes, at most 5 a
// row; 12 bits a weight instead of 16.
// Where weight k of a row sits in its high-plane row (a byte) and low-plane row (a byte, nibble k & 1).
__host__ __device__ __forceinline__ int w12_hi_at(int k) {
  return (k & ~63) | ((k >> 3) & 3) << 4 | ((k >> 5) & 1) << 3 | (k & 7);
}
__host__ __device__ __forceinline__ int w12_lo_at(int k) { return w12_hi_at(k) >> 1; }

__device__ __forceinline__ uint32_t w12_pair(uint32_t hb2, uint32_t nib2, uint32_t E2) {
  // hb2: the two high-plane bytes in the low bytes of the two 16-bit halves; nib2 the low mantissa bits
  return ((hb2 & 0x00800080u) << 8) | (((hb2 & 0x007F007Fu) << 4) + E2) | nib2;
}

// The 8 weights k0 .. k0 + 7 of a row from 8 high-plane bytes h and 4 low-plane bytes l.
__device__ __forceinline__ uint4 w12_decode8(uint2 h, uint32_t l, uint32_t E2) {
  uint4 w;
  w.x = w12_pair(__byte_perm(h.x, 0, 0x4140), (l & 0xFu) | ((l & 0xF0u) << 12), E2);
  w.y = w12_pair(__byte_perm(h.x, 0, 0x4342), ((l >> 8) & 0xFu) | ((l & 0xF000u) << 4), E2);
  w.z = w12_pair(__byte_perm(h.y, 0, 0x4140), ((l >> 16) & 0xFu) | ((l >> 4) & 0xF0000u), E2);
  w.w = w12_pair(__byte_perm(h.y, 0, 0x4342), ((l >> 24) & 0xFu) | ((l >> 12) & 0xF0000u), E2);
  return w;
}

// Weights decoded as the marker (offset 15, mantissa 127): the exact bits from the row's escapes.
__device__ __noinline__ uint4 w12_patch(uint4 w, const W12& W, int n, int k0) {
  uint32_t* v = &w.x;
  const int a = W.esc_start[n], b = W.esc_start[n + 1];
#pragma unroll 1
  for (int j = 0; j < 8; ++j) {
    const uint32_t half = (v[j >> 1] >> (16 * (j & 1))) & 0x7FFFu;
    if (half != ((uint32_t(W.e0[n]) + 15u) << 7 | 0x7Fu)) continue;
#pragma unroll 1
    for (int e = a; e < b; ++e)
      if (W.esc_k[e] == k0 + j) {
        const int sh = 16 * (j & 1);
        v[j >> 1] = (v[j >> 1] & ~(0xFFFFu << sh)) | (uint32_t(W.esc_v[e]) << sh);
        break;
      }
  }
  return w;
}

// A high byte with offset 15 and mantissa bits 7 (escapes and the rare weights of the window's top
// binade): w12_patch looks at the whole code.
__device__ __forceinline__ bool w12_has_marker(uint2 h) {
  return (__vcmpeq4(h.x & 0x7F7F7F7Fu, 0x7F7F7F7Fu) | __vcmpeq4(h.y & 0x7F7F7F7Fu, 0x7F7F7F7Fu)) != 0;
}

template <int NT, bool R16, int WARPS, int UNROLL>
__global__ void __launch_bounds__(32 * WARPS) k_gemm_skinny_w12(Parts x, int ldk, W12 W, int N, int K,
                                                                float* __restrict__ y, int ldy, int rows,
                                                                int accumulate) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!bf16_skinny_active<NT, R16, WARPS, UNROLL, true>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  pdl_trigger();
  const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  const uint8_t* hp[NT];
  const uint8_t* lp[NT];
  uint32_t E2[NT];
  int nr[NT];
  bool wv[NT];
  uint4 hc[NT];  // the lane's bytes of the current span pair
  uint2 lc[NT];
  int pc = -1;   // that pair (the same for every i)
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = blockIdx.x * 8 * NT + i * 8 + g;
    wv[i] = n < N;
    nr[i] = wv[i] ? n : 0;
    hp[i] = W.hi + size_t(nr[i]) * K + 16 * t;
    lp[i] = W.lo + size_t(nr[i]) * (K >> 1) + 8 * t;
    const uint32_t e = uint32_t(W.e0[nr[i]]) << 7;
    E2[i] = e | e << 16;
  }
  skinny_body<NT, R16, WARPS, UNROLL>(x, ldk, N, K, y, ldy, rows, accumulate, [&](int i, int k) {
    const int pair = k >> 6;
    if (pair != pc) {  // uniform: the first span of a pair (a chunk's spans come in pairs)
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        hc[j] = wv[j] ? ldg_stream(hp[j] + 64 * size_t(pair)) : make_uint4(0, 0, 0, 0);
        lc[j] = wv[j] ? ldg_stream2(lp[j] + 32 * size_t(pair)) : make_uint2(0, 0);
      }
      pc = pair;
    }
    if (!wv[i]) return make_uint4(0, 0, 0, 0);
    const bool second = (k >> 5) & 1;
    const uint2 h = second ? make_uint2(hc[i].z, hc[i].w) : make_uint2(hc[i].x, hc[i].y);
    const uint32_t l = second ? lc[i].y : lc[i].x;
    const uint4 w = w12_decode8(h, l, E2[i]);
    return w12_has_marker(h) ? w12_patch(w, W, nr[i], k + 8 * t) : w;
  }, blockIdx.x * 8 * NT);
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// A lane's weights of the columns n_base + 8 i + g (i < NT) of a W12 GEMM for mt3_body, k_gemm_skinny_w12's loads: the
// bytes of a pair of spans loaded at its first span, each span's 8 weights decoded from them.
template <int NT>
struct W12Lanes {
  const W12& W;
  const uint8_t* hp[NT];
  const uint8_t* lp[NT];
  uint32_t E2[NT];
  int nr[NT];
  bool wv[NT];
  uint4 hc[NT];  // the lane's bytes of the current span pair
  uint2 lc[NT];
  int pc = -1;   // that pair (the same for every i)
  int t;
  __device__ __forceinline__ W12Lanes(const W12& w, int N, int K, int n_base) : W(w), t(threadIdx.x & 3) {
    const int g = (threadIdx.x & 31) >> 2;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int n = n_base + i * 8 + g;
      wv[i] = n < N;
      nr[i] = wv[i] ? n : 0;
      hp[i] = W.hi + size_t(nr[i]) * K + 16 * t;
      lp[i] = W.lo + size_t(nr[i]) * (K >> 1) + 8 * t;
      const uint32_t e = uint32_t(W.e0[nr[i]]) << 7;
      E2[i] = e | e << 16;
    }
  }
  __device__ __forceinline__ uint4 operator()(int i, int k) {
    const int pair = k >> 6;
    if (pair != pc) {  // uniform: the first span of a pair (a chunk's spans come in pairs)
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        hc[j] = wv[j] ? ldg_stream(hp[j] + 64 * size_t(pair)) : make_uint4(0, 0, 0, 0);
        lc[j] = wv[j] ? ldg_stream2(lp[j] + 32 * size_t(pair)) : make_uint2(0, 0);
      }
      pc = pair;
    }
    if (!wv[i]) return make_uint4(0, 0, 0, 0);
    const bool second = (k >> 5) & 1;
    const uint2 h = second ? make_uint2(hc[i].z, hc[i].w) : make_uint2(hc[i].x, hc[i].y);
    const uint32_t l = second ? lc[i].y : lc[i].x;
    const uint4 w = w12_decode8(h, l, E2[i]);
    return w12_has_marker(h) ? w12_patch(w, W, nr[i], k + 8 * t) : w;
  }
};

// 17..64 rows of the W12 head (a round of several sequences): mt3_body on W12Lanes, each pair of spans' bytes loaded
// once and its weights decoded once for every tile of 16 rows: every row the bits gemm_skinny3 gives it on the bf16
// weights (k_gemm_skinny_w12's).  x: the float32 rows, stride ldk.
template <int NT, int UNROLL, int MT>
__global__ void __launch_bounds__(32 * kSkinnyChunks) k_gemm_w12_mt(const float* x, int ldk, W12 W, int N, int K,
                                                                  float* __restrict__ y, int ldy, int rows,
                                                                  int accumulate) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!bf16_mt_active<NT, kSkinnyChunks, UNROLL>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  pdl_trigger();
  W12Lanes<NT> lanes(W, N, K, blockIdx.x * 8 * NT);
  mt3_body<NT, UNROLL, MT>(x, ldk, K, N, rows, blockIdx.x * 8 * NT, [&](int i, int k) { return lanes(i, k); },
                           [&](int r, int col, float v) {
                             float* dst = y + size_t(r) * ldy + col;
                             *dst = accumulate ? *dst + v : v;
                           });
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// The same on the head's bf16 weights (its copy where it has no W12 one): mt3_body on k_gemm_skinny's loads, each span
// of weights loaded once for every tile of 16 rows: every row gemm_skinny3's bits.
template <int NT, int UNROLL, int MT>
__global__ void __launch_bounds__(32 * kSkinnyChunks) k_gemm_skinny3_mt(const float* x, int ldk,
                                                                      const bf16* __restrict__ W, int N, int K,
                                                                      float* __restrict__ y, int ldy, int rows,
                                                                      int accumulate) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!bf16_mt_active<NT, kSkinnyChunks, UNROLL>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  pdl_trigger();
  const int n_base = blockIdx.x * 8 * NT, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  const bf16* wp[NT];
  bool wv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = n_base + i * 8 + g;
    wv[i] = n < N;
    wp[i] = W + size_t(wv[i] ? n : 0) * K + 8 * t;
  }
  mt3_body<NT, UNROLL, MT>(x, ldk, K, N, rows, n_base,
                           [&](int i, int k) { return wv[i] ? ldg_stream(wp[i] + k) : make_uint4(0, 0, 0, 0); },
                           [&](int r, int col, float v) {
                             float* dst = y + size_t(r) * ldy + col;
                             *dst = accumulate ? *dst + v : v;
                           });
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// The columns cols[0 .. *count) (cols null: 0 .. *count) of the head's bf16 GEMM for 17..64 rows (the certified
// head's survivors in a round of several sequences): mt3_body on k_gemm_skinny's loads, each listed column's weights
// loaded once for every tile of 16 rows: every row gemm_skinny3's bits, written to y's column cols[j].  A block takes
// groups of 8 NT listed columns in turn.  x: the float32 rows, stride ldk.
template <int NT, int UNROLL, int MT>
__global__ void __launch_bounds__(32 * kSkinnyChunks) k_gemm_skinny_cols_mt(const float* x, int ldk,
                                                                          const bf16* __restrict__ W, const int* cols,
                                                                          const int* count, int K,
                                                                          float* __restrict__ y, int ldy, int rows) {
  pdl_trigger();
  pdl_wait();  // the list comes from the kernel before
  const int N = *count;
  const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  for (int base = blockIdx.x * 8 * NT; base < N; base += gridDim.x * 8 * NT) {
    __syncthreads();  // the previous group's partial sums are read
    const bf16* wp[NT];
    bool wv[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int j = base + i * 8 + g;
      wv[i] = j < N;
      wp[i] = W + size_t(wv[i] ? listed_col(cols, j) : 0) * K + 8 * t;
    }
    mt3_body<NT, UNROLL, MT>(x, ldk, K, N, rows, base,
                             [&](int i, int k) { return wv[i] ? ldg_stream(wp[i] + k) : make_uint4(0, 0, 0, 0); },
                             [&](int r, int c, float v) { y[size_t(r) * ldy + listed_col(cols, c)] = v; });
  }
}

// Encoding, one block per row (256 threads): the window with the most weights
// (the lowest e0 among equals), the planes, the row's escape count.
__global__ void k_w12_encode(const bf16* __restrict__ W, int K, uint8_t* __restrict__ hi, uint8_t* __restrict__ lo,
                             uint8_t* __restrict__ e0_out, int* __restrict__ esc_count) {
  __shared__ int hist[256];
  __shared__ int best_e0, n_esc;
  const int n = blockIdx.x, tid = threadIdx.x;
  const uint16_t* row = reinterpret_cast<const uint16_t*>(W) + size_t(n) * K;
  hist[tid] = 0;
  if (tid == 0) n_esc = 0;
  __syncthreads();
  for (int k = tid; k < K; k += blockDim.x) atomicAdd(&hist[(row[k] >> 7) & 0xFF], 1);
  __syncthreads();
  if (tid == 0) {  // exponents 1 .. 254 only: 0 (zero, denormal) and 255 (inf, nan) are escapes
    int best = -1, b0 = 1;
    for (int e0 = 1; e0 <= 239; ++e0) {
      int c = 0;
      for (int e = e0; e < e0 + 16; ++e) c += hist[e];
      if (c > best) best = c, b0 = e0;
    }
    best_e0 = b0;
    e0_out[n] = uint8_t(b0);
  }
  __syncthreads();
  const int e0 = best_e0;
  int mine = 0;
  for (int k2 = tid; k2 < K / 2; k2 += blockDim.x) {  // weights 2 k2, 2 k2 + 1: one low-plane byte
    uint8_t nib[2];
    for (int j = 0; j < 2; ++j) {
      const int k = 2 * k2 + j;
      const uint32_t b = row[k], e = (b >> 7) & 0xFF, m = b & 0x7F, off = e - e0;
      const bool in = e >= uint32_t(e0) && off < 16 && !(off == 15 && m == 0x7F);
      const uint32_t code = in ? (((b >> 8) & 0x80) | (off << 3) | (m >> 4)) : (((b >> 8) & 0x80) | 0x7F);
      hi[size_t(n) * K + w12_hi_at(k)] = uint8_t(code);
      nib[j] = uint8_t(in ? (m & 0xF) : 0xF);
      mine += !in;
    }
    lo[size_t(n) * (K / 2) + w12_lo_at(2 * k2)] = uint8_t(nib[0] | (nib[1] << 4));
  }
  atomicAdd(&n_esc, mine);
  __syncthreads();
  if (tid == 0) esc_count[n] = n_esc;
}

// The escape lists, one thread per row (few rows have any, few a row).
__global__ void k_w12_escapes(const bf16* __restrict__ W, int N, int K, const uint8_t* __restrict__ e0,
                              const int* __restrict__ esc_start, uint16_t* __restrict__ esc_k,
                              uint16_t* __restrict__ esc_v) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N || esc_start[n] == esc_start[n + 1]) return;
  const uint16_t* row = reinterpret_cast<const uint16_t*>(W) + size_t(n) * K;
  int at = esc_start[n];
  for (int k = 0; k < K; ++k) {
    const uint32_t b = row[k], e = (b >> 7) & 0xFF, m = b & 0x7F, off = e - e0[n];
    if (!(e >= e0[n] && off < 16 && !(off == 15 && m == 0x7F))) {
      esc_k[at] = uint16_t(k);
      esc_v[at] = uint16_t(b);
      ++at;
    }
  }
}

// Every weight decoded as the GEMM decodes it, against W: mismatches counted.
__global__ void k_w12_check(const bf16* __restrict__ W, int N, int K, W12 w12, unsigned* __restrict__ bad) {
  const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8;  // 8 weights
  if (i >= size_t(N) * K) return;
  const int n = int(i / K), k = int(i % K);
  const size_t row_hi = size_t(n) * K, at = row_hi + w12_hi_at(k);
  const uint2 h = *reinterpret_cast<const uint2*>(w12.hi + at);
  const uint32_t l = *reinterpret_cast<const uint32_t*>(w12.lo + at / 2);
  const uint32_t e = uint32_t(w12.e0[n]) << 7;
  uint4 w = w12_decode8(h, l, e | e << 16);
  if (w12_has_marker(h)) w = w12_patch(w, w12, n, k);
  const uint4 ref = *reinterpret_cast<const uint4*>(W + i);
  if (w.x != ref.x || w.y != ref.y || w.z != ref.z || w.w != ref.w) atomicAdd(bad, 1u);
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
template <int SPAN, int CH, int NT, bool R16, int WARPS, int UNROLL>
__global__ void __launch_bounds__(32 * WARPS) k_gemm_skinny_fp4(const bf16* xh, int ldk,
                                                                const uint8_t* __restrict__ Q,
                                                                const uint8_t* __restrict__ S,
                                                                const float* __restrict__ RS, int N, int K,
                                                                float* __restrict__ y, int ldy, int rows,
                                                                int accumulate) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!fp4_skinny_active<SPAN, CH, NT, R16, WARPS, UNROLL>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  pdl_trigger();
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
    const int n = n_base + i * 8 + g;
    wv[i] = n < N;
    const size_t row = size_t(wv[i] ? n : 0);
    qp[i] = Q + row * (K >> 1) + (VPL / 2) * t;
    sp[i] = S + row * (K >> 4) + (VPL / 16) * t;
  }
  pdl_wait();  // the activations come from the kernel before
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
  for (int idx = threadIdx.x; idx < NT * 32 * 4; idx += blockDim.x) {
    const int i = idx / 128, l = (idx / 4) & 31, e = idx & 3;
    float v = 0.f;
#pragma unroll
    for (int c = 0; c < CH; ++c) v += red[c][i][l][e];
    const int r = (l >> 2) + (e >> 1) * 8, col = n_base + i * 8 + 2 * (l & 3) + (e & 1);
    if (r < rows && col < N) {
      v *= RS[col];
      float* dst = y + size_t(r) * ldy + col;
      *dst = accumulate ? *dst + v : v;
    }
  }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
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
  pdl_trigger();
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
    for (int idx = threadIdx.x; idx < NT * 32 * 4; idx += blockDim.x) {
      const int i = idx / 128, l = (idx / 4) & 31, e = idx & 3;
      float v = 0.f;
#pragma unroll
      for (int c = 0; c < CH; ++c) v += red[c][i][l][e];
      const int r = 16 * m + (l >> 2) + (e >> 1) * 8, col = n_base + i * 8 + 2 * (l & 3) + (e & 1);
      if (r < rows && col < N) {
        v *= RS[col];
        float* dst = y + size_t(r) * ldy + col;
        *dst = accumulate ? *dst + v : v;
      }
    }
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
  pdl_trigger();
  static_assert(kSkinnyChunks % WARPS == 0, "warps must divide the chunks");
  constexpr int CPW = kSkinnyChunks / WARPS;
  __shared__ float red[kSkinnyChunks][NT][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n_base = blockIdx.x * 8 * NT;
  const int spans = K >> 5;
  const bool ra = g < rows, rb = R16 && g + 8 < rows;
  const size_t oa = size_t(g) * ldk + 8 * t, ob = size_t(g + 8) * ldk + 8 * t;
  const uint8_t* wp[NT];
  bool wv[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = n_base + i * 8 + g;
    wv[i] = n < N;
    wp[i] = W + size_t(wv[i] ? n : 0) * K + 8 * t;
  }
  pdl_wait();
#pragma unroll 1
  for (int c = 0; c < CPW; ++c) {
    const int chunk = warp * CPW + c;
    float acc[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll UNROLL
    // the chunk's spans: every 16th pair of them, interleaved (a pair is the 64 values W12's lanes load at once)
    for (int s = 2 * chunk; s < spans; s += (s & 1) ? 2 * kSkinnyChunks - 1 : 1) {
      const int k = s << 5;
      uint32_t w[NT][4];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const uint2 raw = wv[i] ? ldg_stream2(wp[i] + k) : make_uint2(0, 0);
        fp8x8_to_bf16(raw, w[i]);
      }
      const uint4 z = make_uint4(0, 0, 0, 0);
      const uint4 ah = ra ? *reinterpret_cast<const uint4*>(x.hi + oa + k) : z;
      const uint4 am = ra ? *reinterpret_cast<const uint4*>(x.mid + oa + k) : z;
      const uint4 al = ra ? *reinterpret_cast<const uint4*>(x.lo + oa + k) : z;
      const uint4 bh = rb ? *reinterpret_cast<const uint4*>(x.hi + ob + k) : z;
      const uint4 bm = rb ? *reinterpret_cast<const uint4*>(x.mid + ob + k) : z;
      const uint4 bl = rb ? *reinterpret_cast<const uint4*>(x.lo + ob + k) : z;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t hi[4], mid[4], lo[4];
        part_frags(ah, bh, j, hi);
        part_frags(am, bm, j, mid);
        part_frags(al, bl, j, lo);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint32_t bf[2] = {w[i][2 * j], w[i][2 * j + 1]};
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
  for (int idx = threadIdx.x; idx < NT * 32 * 4; idx += blockDim.x) {
    const int i = idx / 128, l = (idx / 4) & 31, e = idx & 3;
    float v = 0.f;
#pragma unroll
    for (int c = 0; c < kSkinnyChunks; ++c) v += red[c][i][l][e];
    const int r = (l >> 2) + (e >> 1) * 8, col = n_base + i * 8 + 2 * (l & 3) + (e & 1);
    if (r < rows && col < N) {
      v *= RS[col];
      float* dst = y + size_t(r) * ldy + col;
      *dst = accumulate ? *dst + v : v;
    }
  }
}

// The output head in FP8, 1..8 NT rows, as basalt's decode window product on FP8 rows (window_gemm_sliced.cuh, MIT,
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
  pdl_trigger();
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

// k_gemm_fp8_sliced for up to 64 rows, a block M of its blocks' weight rows (16 M) and 4 M warps: warp w takes slice
// w % 4 of the weight rows 16 (w / 4) .., as warp w % 4 of k_gemm_fp8_sliced's block does, its MMAs in that order, and
// the slices are added in warp order, as there: the same bits.  The rows' values of each group of 256 go to shared
// memory once for the block's M tiles (cp.async, the next group's in flight while the warps take the current one):
// the rows are read once for 16 M weight rows, not once for 16.
constexpr int kFp8RowsStride = 264;  // a staged row's bf16: its 256 and 8 more, rows 16 bytes apart in the banks
template <int NT, int M>
constexpr size_t fp8_rows_smem() {
  const size_t staged = 2 * 8 * NT * kFp8RowsStride * sizeof(bf16), part = size_t(M) * 4 * 8 * NT * 20 * sizeof(float);
  return staged > part ? staged : part;
}
template <int NT, int M>
__global__ void __launch_bounds__(128 * M) k_gemm_fp8_sliced_rows(const bf16* xh, int ldk,
                                                                 const uint8_t* __restrict__ W,
                                                                 const float* __restrict__ RS, int N, int K,
                                                                 float* __restrict__ y, int ldy, int rows,
                                                                 int accumulate) {
  pdl_trigger();
  constexpr int KW = 4, PS = 20, XS = kFp8RowsStride, R = 8 * NT;
  extern __shared__ __align__(16) unsigned char fp8_rows_smem_bytes[];
  bf16* xs = reinterpret_cast<bf16*>(fp8_rows_smem_bytes);  // [2][R][XS]: groups grp & 1
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const int slice = warp & 3, tile = warp >> 2;
  const int row0 = (blockIdx.x * M + tile) * 16, groups = K / 256;
  const int r0 = min(row0 + g, N - 1), r1 = min(row0 + g + 8, N - 1);  // rows past the last read the last
  const uint8_t* w0 = W + size_t(r0) * K + 64 * slice + 16 * c;
  const uint8_t* w1 = W + size_t(r1) * K + 64 * slice + 16 * c;
  constexpr int AHEAD = 4;  // groups of weights in flight, the first ones before the wait (they are constant)
  uint4 q0[AHEAD], q1[AHEAD];
#pragma unroll
  for (int i = 0; i < AHEAD; ++i)
    if (i < groups) q0[i] = ldg_stream(w0 + size_t(i) * 256), q1[i] = ldg_stream(w1 + size_t(i) * 256);
  pdl_wait();  // the input rows come from the kernel before
  auto stage = [&](int grp) {  // the rows' values 256 grp .. 256 grp + 255, 32 pieces of 16 bytes a row (zeros past)
    bf16* b = xs + size_t(grp & 1) * R * XS;
    for (int i = threadIdx.x; i < R * 32; i += 128 * M) {
      const int r = i >> 5, p = i & 31;
      cp_async16(b + r * XS + 8 * p, xh + size_t(r < rows ? r : 0) * ldk + size_t(grp) * 256 + 8 * p, r < rows);
    }
    cp_async_commit();
  };
  stage(0);
  if (groups > 1) stage(1);
  const int xo = g * XS + 64 * slice + 16 * c;  // the thread's values of row g of a staged tile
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
      if (grp + 1 < groups) cp_async_wait<1>();  // this group's copy done, the next one's may be in flight
      else cp_async_wait<0>();
      __syncthreads();
      const bf16* xb = xs + size_t(grp & 1) * R * XS + xo;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        if (t * 8 >= rows) continue;  // a tile wholly past the rows
        const uint4 xa = *reinterpret_cast<const uint4*>(xb + t * 8 * XS);
        const uint4 xc = *reinterpret_cast<const uint4*>(xb + t * 8 * XS + 8);
        const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xc.x, xc.y, xc.z, xc.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const uint32_t a[4] = {a0[2 * st], a1[2 * st], a0[2 * st + 1], a1[2 * st + 1]};
          const uint32_t b[2] = {xw[2 * st], xw[2 * st + 1]};
          mma_bf16(acc[t], a, b);
        }
      }
      __syncthreads();  // every warp is done with the buffer before the group after the next fills it
      if (grp + 2 < groups) stage(grp + 2);
    }
  }
  // acc[t][e]: weight row g + 8 (e >> 1) of the tile, input row 8 t + 2 c + (e & 1); part [M][KW][R][PS] over the
  // staging buffers (the last copy waited for above)
  float* part = reinterpret_cast<float*>(fp8_rows_smem_bytes);
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      part[((tile * KW + slice) * R + 8 * t + 2 * c + (e & 1)) * PS + g + 8 * (e >> 1)] = acc[t][e];
  __syncthreads();
  for (int idx = threadIdx.x; idx < M * rows * 16; idx += 128 * M) {
    const int m = idx / (rows * 16), col = (idx >> 4) - m * rows, r = idx & 15;
    const int n = (blockIdx.x * M + m) * 16 + r;
    const float* pp = part + (size_t(m) * KW * R + col) * PS + r;
    float v = pp[0];
#pragma unroll
    for (int w = 1; w < KW; ++w) v += pp[size_t(w) * R * PS];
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

// The activations of 1..16-row GEMMs on three bf16 parts (the head's, gemm_skinny3's): each float split into them
// (split3), rows packed with stride K.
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
// The scratch's three planes for rows x K (split_out gives a producer the first, a GEMM's bf16 rows).
Parts parts_of(const Scratch& sc, int rows, int K) {
  constexpr const char* what = "a 1..16-row GEMM";
  return {sc.plane(0, rows, K, what), sc.plane(1, rows, K, what), sc.plane(2, rows, K, what)};
}

// rows x K of x split into the scratch's three planes, stride K: gemm_skinny3's input, the head's.
Parts split_rows(const Launch& L, const float* x, int ldx, int rows, int K) {
  const Parts p = parts_of(scratch(L), rows, K);
  const int total = int(size_t(rows) * K / 2);
  k_split<<<ceil_div(total, 256), 256, 0, L.st>>>(
      x, ldx, K, total, reinterpret_cast<uint32_t*>(const_cast<bf16*>(p.hi)),
      reinterpret_cast<uint32_t*>(const_cast<bf16*>(p.mid)), reinterpret_cast<uint32_t*>(const_cast<bf16*>(p.lo)));
  return p;
}

// The bf16 rows of a 1..16-row GEMM in the scratch's first plane, stride K: x rounded there (rows_to_bf16), or for
// x == nullptr what a fused producer wrote there (split_out).
const bf16* rows_bf16(const Launch& L, const float* x, int ldx, int rows, int K) {
  bf16* xh = scratch(L).plane(0, rows, K, "a 1..16-row GEMM");
  if (x) rows_to_bf16(x, ldx, rows, K, xh, L.st);
  return xh;
}
}  // namespace

template <int NT, int WARPS, int UNROLL, int SPLIT>
void launch_skinny(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                   const Launch& L) {
  const bf16* xh = rows_bf16(L, x, ldx, rows, K);
  if constexpr (SPLIT > 1) {
    const Scratch& sc = scratch(L);
    check_fits(size_t(N), size_t(sc.skinny_columns), "a split 1..16-row GEMM's columns");
    const dim3 grid(ceil_div(N, 8 * NT), SPLIT);
    if (rows <= 8) {
      if constexpr (bf16_skinny_active<NT, false, WARPS, UNROLL, false, SPLIT>(0))
        launch_dependent(k_gemm_skinny_split<NT, false, WARPS, UNROLL, SPLIT>, grid, dim3(32 * WARPS), L, xh, K, W,
                         N, K, y, ldy, rows, int(accumulate), sc.skinny_parts, sc.skinny_count);
      else std::abort();
    } else {
      if constexpr (bf16_skinny_active<NT, true, WARPS, UNROLL, false, SPLIT>(0))
        launch_dependent(k_gemm_skinny_split<NT, true, WARPS, UNROLL, SPLIT>, grid, dim3(32 * WARPS), L, xh, K, W,
                         N, K, y, ldy, rows, int(accumulate), sc.skinny_parts, sc.skinny_count);
      else std::abort();
    }
    return;
  }
  const Parts p{xh, nullptr, nullptr};
  const dim3 grid(ceil_div(N, 8 * NT));
  if (rows <= 8) {
    if constexpr (bf16_skinny_active<NT, false, WARPS, UNROLL, false>(0))
      launch_dependent(k_gemm_skinny<NT, false, WARPS, UNROLL, 1>, grid, dim3(32 * WARPS), L, p, K, W, N, K, y, ldy,
                       rows, int(accumulate));
    else std::abort();
  } else {
    if constexpr (bf16_skinny_active<NT, true, WARPS, UNROLL, false>(0))
      launch_dependent(k_gemm_skinny<NT, true, WARPS, UNROLL, 1>, grid, dim3(32 * WARPS), L, p, K, W, N, K, y, ldy,
                       rows, int(accumulate));
    else std::abort();
  }
}

void gemm_skinny_cfg(int cfg, const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows,
                     bool accumulate, const Launch& L) {
  switch (cfg) {
#define X(i, nt, w, u, sp) \
  case i: launch_skinny<nt, w, u, sp>(x, ldx, W, N, K, y, ldy, rows, accumulate, L); break;
    FLYX_BF16_SKINNY(X)
#undef X
    default: std::abort();
  }
}

template <int NT, int WARPS, int UNROLL>
void launch_skinny3(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                    const Launch& L) {
  // x == nullptr: the three planes as the scratch holds them (cuda_bench planes times their placement)
  const Parts p = x ? split_rows(L, x, ldx, rows, K) : parts_of(scratch(L), rows, K);
  const dim3 grid(ceil_div(N, 8 * NT));
  if (rows <= 8) {
    if constexpr (bf16_skinny_active<NT, false, WARPS, UNROLL, true>(0))
      launch_dependent(k_gemm_skinny<NT, false, WARPS, UNROLL, 3>, grid, dim3(32 * WARPS), L, p, K, W, N, K, y, ldy,
                       rows, int(accumulate));
    else std::abort();
  } else {
    if constexpr (bf16_skinny_active<NT, true, WARPS, UNROLL, true>(0))
      launch_dependent(k_gemm_skinny<NT, true, WARPS, UNROLL, 3>, grid, dim3(32 * WARPS), L, p, K, W, N, K, y, ldy,
                       rows, int(accumulate));
    else std::abort();
  }
}

void gemm_skinny3_cfg(int cfg, const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows,
                      bool accumulate, const Launch& L) {
  switch (cfg) {
#define X(i, nt, w, u, sp)                                                          \
  case i:                                                                           \
    if (sp != 1) std::abort(); /* split: bf16 weights alone (gen_gemm_tables.py) */ \
    launch_skinny3<nt, w, u>(x, ldx, W, N, K, y, ldy, rows, accumulate, L);         \
    break;
    FLYX_BF16_SKINNY(X)
#undef X
    default: std::abort();
  }
}

template <int NT, int WARPS, int UNROLL>
void launch_skinny2(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                    const Launch& L) {
  const Parts p{nullptr, nullptr, nullptr, x};  // the float32 rows themselves, stride ldx: no launch splits them
  const dim3 grid(ceil_div(N, 8 * NT));
  if (rows <= 8) {
    if constexpr (bf16_skinny_active<NT, false, WARPS, UNROLL, true>(0))
      launch_dependent(k_gemm_skinny<NT, false, WARPS, UNROLL, 2>, grid, dim3(32 * WARPS), L, p, ldx, W, N, K, y, ldy,
                       rows, int(accumulate));
    else std::abort();
  } else {
    if constexpr (bf16_skinny_active<NT, true, WARPS, UNROLL, true>(0))
      launch_dependent(k_gemm_skinny<NT, true, WARPS, UNROLL, 2>, grid, dim3(32 * WARPS), L, p, ldx, W, N, K, y, ldy,
                       rows, int(accumulate));
    else std::abort();
  }
}

void gemm_skinny2_cfg(int cfg, const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows,
                      bool accumulate, const Launch& L) {
  switch (cfg) {
#define X(i, nt, w, u, sp)                                                          \
  case i:                                                                           \
    if (sp != 1) std::abort(); /* split: bf16 weights alone (gen_gemm_tables.py) */ \
    launch_skinny2<nt, w, u>(x, ldx, W, N, K, y, ldy, rows, accumulate, L);         \
    break;
    FLYX_BF16_SKINNY(X)
#undef X
    default: std::abort();
  }
}

void gemm_skinny_cols_cfg(int cfg, const float* x, int ldx, const bf16* W, int K, const int* cols, const int* count,
                          float* y, int ldy, int rows, const Launch& L) {
  if (rows < 1 || rows > 64 || cfg < 0 || cfg > 1) std::abort();
  if (cfg == 1) {  // every tile of 16 rows at once on each column's weights: 32 columns a group
    constexpr int kNt = 4, kUnroll = 2;
    auto kernel = rows <= 16   ? k_gemm_skinny_cols_mt<kNt, kUnroll, 1>
                  : rows <= 32 ? k_gemm_skinny_cols_mt<kNt, kUnroll, 2>
                  : rows <= 48 ? k_gemm_skinny_cols_mt<kNt, kUnroll, 3>
                               : k_gemm_skinny_cols_mt<kNt, kUnroll, 4>;
    static std::atomic<int> resident[4] = {0, 0, 0, 0};  // a grid of the blocks resident at once (the list's size is
    std::atomic<int>& at = resident[(rows - 1) / 16];    // on the device)
    if (!at.load(std::memory_order_relaxed)) at.store(resident_blocks(kernel, 32 * kSkinnyChunks));
    launch_dependent(kernel, dim3(at.load(std::memory_order_relaxed)), dim3(32 * kSkinnyChunks), L, x, ldx, W, cols,
                     count, K, y, ldy, rows);
    return;
  }
  for (int r0 = 0; r0 < rows; r0 += 16) {  // 16 rows at a time: each its gemm_skinny3 bits
    const int rr = std::min(16, rows - r0);
    const Parts p = split_rows(L, x + size_t(r0) * ldx, ldx, rr, K);
    float* yr = y + size_t(r0) * ldy;
    // 8 columns a block, 16 warps; the grid covers a few hundred survivors in one
    // pass and loops over more (any configuration gives the same bits).
    constexpr int kBlocks = 256;
    if (rr <= 8)
      k_gemm_skinny_cols<1, false, 16, 8><<<kBlocks, 512, 0, L.st>>>(p, K, W, cols, count, K, yr, ldy, rr);
    else
      k_gemm_skinny_cols<1, true, 16, 8><<<kBlocks, 512, 0, L.st>>>(p, K, W, cols, count, K, yr, ldy, rr);
  }
}

void gemm_skinny_cols(const float* x, int ldx, const bf16* W, int K, const int* cols, const int* count, float* y,
                      int ldy, int rows, const Launch& L) {
  gemm_skinny_cols_cfg(rows > 16 ? 1 : 0, x, ldx, W, K, cols, count, y, ldy, rows, L);
}

// ---- 17..64 rows: k_gemm_skinny_mt -----------------------------------------------------------
namespace {
template <int NT, int CH, int UNROLL, class T>
void launch_skinny_mt(const T* x, int ldk, int K, MtGroups gs, int rows, const Launch& L) {
  if constexpr (!bf16_mt_active<NT, CH, UNROLL>(0)) {
    std::abort();  // no table reaches it on any GPU (a release build compiles only what they reach)
  } else {
    int blocks = 0;
    for (int i = 0; i < gs.n; ++i) {
      gs.g[i].first_block = blocks;
      blocks += ceil_div(gs.g[i].N, 8 * NT);
    }
    const dim3 grid(blocks, ceil_div(rows, 64)), block(32 * CH);
    auto run = [&](auto kernel) { launch_dependent(kernel, grid, block, L, x, ldk, K, gs, rows); };
    if (rows <= 32) run(k_gemm_skinny_mt<NT, CH, UNROLL, 2, T>);
    else if (rows <= 48) run(k_gemm_skinny_mt<NT, CH, UNROLL, 3, T>);
    else run(k_gemm_skinny_mt<NT, CH, UNROLL, 4, T>);
  }
}

template <class T>
void skinny_mt(int cfg, const T* x, int ldk, int K, const MtGroups& gs, int rows, const Launch& L) {
  switch (cfg) {
#define X(i, nt, ch, u) \
  case i: launch_skinny_mt<nt, ch, u>(x, ldk, K, gs, rows, L); break;
    FLYX_BF16_MT(X)
#undef X
    default: std::abort();
  }
}
}  // namespace

const MtConfig kMtConfigs[] = {
#define X(i, nt, ch, u) {nt, ch, u},
    FLYX_BF16_MT(X)
#undef X
};
const int kMtConfigCount = FLYX_BF16_MT_COUNT;

void gemm_skinny_mt_cfg(int cfg, const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows,
                        bool accumulate, const Launch& L) {
  if (rows < 1 || rows > kMtMostRows || cfg < 0 || cfg >= kMtConfigCount) std::abort();
  MtGroups gs;
  gs.n = 1;
  gs.g[0] = MtOut{W, y, nullptr, N, ldy, 0, int(accumulate), 0};
  // Every block of columns reads all the rows from L2: in bf16, half the bytes of float32 rows, where the launch's
  // scratch holds them (a wide round's, a batch's, a drafting pass's): x == nullptr what a fused producer wrote there
  // (split_out), else x staged; else (DSpine's walk past the rows of its sequence's scratch) the float32 rows, which
  // the kernel rounds as it loads them.  The same bf16 values every way.
  const Scratch& sc = scratch(L);
  if (!x) {
    check_fits(size_t(rows) * K, sc.abuf_cap, "a round's GEMM of more than 16 rows");
    return skinny_mt(cfg, static_cast<const bf16*>(sc.abuf), K, K, gs, rows, L);
  }
  if (size_t(rows) * K <= sc.abuf_cap) return skinny_mt(cfg, stage_bf16(x, ldx, rows, K, L), K, K, gs, rows, L);
  skinny_mt(cfg, x, ldx, K, gs, rows, L);
}

// Rows of more than 16 (gemm_skinny_mt_cfg, gemm_skinny_fold_cfg, gemm_fp4_rows, gemm_fp8_skinny_cfg; a drafting
// pass's, gemm_draft's input) as bf16 in abuf, as many as the scratch's rows.
const bf16* stage_bf16(const float* x, int ldx, int rows, int K, const Launch& L) {
  const Scratch& sc = scratch(L);
  check_fits(size_t(rows) * K, sc.abuf_cap, "a round's GEMM of more than 16 rows");
  rows_to_bf16(x, ldx, rows, K, sc.abuf, L.st);
  return sc.abuf;
}

void gemm_draft_cfg(int cfg, const bf16* x, int ldx, int K, const MtGroups& gs, int rows, const Launch& L) {
  if (rows < 1 || rows > 64 || cfg < 0 || cfg >= kMtConfigCount || gs.n < 1 || gs.n > kMtGroups || K % 32 ||
      ldx % 8 || reinterpret_cast<uintptr_t>(x) % 16)
    std::abort();
  skinny_mt(cfg, x, ldx, K, gs, rows, L);
}

// ---- a round's 17..64 rows, its chunks folded in order: k_gemm_skinny_fold ------------------------------------------
namespace {
template <int WARPS, int TILES, int GROUP, int LOAD>
void launch_skinny_fold(const bf16* xh, const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                        const Launch& L) {
  if constexpr (!bf16_fold_active<WARPS, TILES, GROUP, LOAD>(0)) {
    std::abort();  // no table reaches it on any GPU (a release build compiles only what they reach)
  } else {
    const auto kernel = k_gemm_skinny_fold<WARPS, TILES, GROUP, LOAD>;
    constexpr size_t smem = 2 * size_t(2 * GROUP) * 16 * TILES * 64;  // two steps' rows
    static const bool attr = set_dynamic_smem(kernel, smem);
    if (!attr) std::abort();
    static const int first_wave = resident_blocks(kernel, 32 * WARPS, smem);
    const int blocks = ceil_div(N, 8 * WARPS) * ceil_div(rows, 16 * TILES);
    launch_dependent_smem(kernel, dim3(blocks), dim3(32 * WARPS), smem, L, xh, K, W, N, K, y, ldy, rows,
                          int(accumulate), first_wave);
  }
}
}  // namespace

const FoldConfig kFoldConfigs[] = {
#define X(i, w, t, g, l) {w, t, g, l},
    FLYX_BF16_FOLD(X)
#undef X
};
const int kFoldConfigCount = FLYX_BF16_FOLD_COUNT;

void gemm_skinny_fold_cfg(int cfg, const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows,
                          bool accumulate, const Launch& L) {
  if (rows < 1 || rows > 64 || cfg < 0 || cfg >= kFoldConfigCount || K % 32) std::abort();
  // the bf16 rows in the launch's scratch: a fused producer's (x null), else x's staged there
  const Scratch& sc = scratch(L);
  check_fits(size_t(rows) * K, sc.abuf_cap, "a round's GEMM of more than 16 rows");
  const bf16* xh = x ? stage_bf16(x, ldx, rows, K, L) : sc.abuf;
  switch (cfg) {
#define X(i, w, t, g, l) \
  case i: launch_skinny_fold<w, t, g, l>(xh, W, N, K, y, ldy, rows, accumulate, L); break;
    FLYX_BF16_FOLD(X)
#undef X
    default: std::abort();
  }
}

template <int NT, int WARPS, int UNROLL>
void launch_skinny_w12(const float* x, int ldx, const W12& W, int N, int K, float* y, int ldy, int rows,
                       bool accumulate, const Launch& L) {
  const Parts p = split_rows(L, x, ldx, rows, K);
  const dim3 grid(ceil_div(N, 8 * NT));
  if (rows <= 8) {
    if constexpr (bf16_skinny_active<NT, false, WARPS, UNROLL, true>(0))
      launch_dependent(k_gemm_skinny_w12<NT, false, WARPS, UNROLL>, grid, dim3(32 * WARPS), L, p, K, W, N, K, y, ldy,
                       rows, int(accumulate));
    else std::abort();
  } else {
    if constexpr (bf16_skinny_active<NT, true, WARPS, UNROLL, true>(0))
      launch_dependent(k_gemm_skinny_w12<NT, true, WARPS, UNROLL>, grid, dim3(32 * WARPS), L, p, K, W, N, K, y, ldy,
                       rows, int(accumulate));
    else std::abort();
  }
}

void gemm_w12_skinny_cfg(int cfg, const float* x, int ldx, const W12& W, int N, int K, float* y, int ldy, int rows,
                         bool accumulate, const Launch& L) {
  switch (cfg) {
#define X(i, nt, w, u, sp)                                                         \
  case i:                                                                          \
    if (sp != 1) std::abort(); /* split: bf16 weights alone (gen_gemm_tables.py) */ \
    launch_skinny_w12<nt, w, u>(x, ldx, W, N, K, y, ldy, rows, accumulate, L);     \
    break;
    FLYX_BF16_SKINNY(X)
#undef X
    default: std::abort();
  }
}

namespace {
// The head's 17..64 rows in three parts on W12 (k_gemm_w12_mt) or bf16 weights (k_gemm_skinny3_mt).
template <int NT, int UNROLL, class Wt>
void launch_head_mt(const float* x, int ldx, const Wt& W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                    const Launch& L) {
  if constexpr (!bf16_mt_active<NT, kSkinnyChunks, UNROLL>(0)) {
    std::abort();  // no table reaches it on any GPU (a release build compiles only what they reach)
  } else {
    const dim3 grid(ceil_div(N, 8 * NT)), block(32 * kSkinnyChunks);
    auto run = [&](auto kernel) {
      launch_dependent(kernel, grid, block, L, x, ldx, W, N, K, y, ldy, rows, int(accumulate));
    };
    if constexpr (std::is_same_v<Wt, W12>) {
      if (rows <= 32) run(k_gemm_w12_mt<NT, UNROLL, 2>);
      else if (rows <= 48) run(k_gemm_w12_mt<NT, UNROLL, 3>);
      else run(k_gemm_w12_mt<NT, UNROLL, 4>);
    } else {
      if (rows <= 32) run(k_gemm_skinny3_mt<NT, UNROLL, 2>);
      else if (rows <= 48) run(k_gemm_skinny3_mt<NT, UNROLL, 3>);
      else run(k_gemm_skinny3_mt<NT, UNROLL, 4>);
    }
  }
}

// ... in bf16_mt configuration cfg, one of the 1..16-row kernels' 16 chunks (the only ones a bf16_rows rule names):
// its tile and unroll.
template <class Wt>
void head_mt_cfg(int cfg, const float* x, int ldx, const Wt& W, const bf16* wb, int N, int K, float* y, int ldy,
                 int rows, bool accumulate, const Launch& L) {
  if (rows < 1 || rows > 64 || cfg < 0 || cfg >= kMtConfigCount || kMtConfigs[cfg].chunks != kSkinnyChunks ||
      !skinny_fits(x, ldx, wb, K))
    std::abort();
  switch (cfg) {
#define X(i, nt, ch, u) \
  case i: launch_head_mt<nt, u>(x, ldx, W, N, K, y, ldy, rows, accumulate, L); break;
    FLYX_BF16_MT(X)
#undef X
    default: std::abort();
  }
}
}  // namespace

void gemm_w12_mt_cfg(int cfg, const float* x, int ldx, const W12& W, int N, int K, float* y, int ldy, int rows,
                     bool accumulate, const Launch& L) {
  head_mt_cfg(cfg, x, ldx, W, nullptr, N, K, y, ldy, rows, accumulate, L);
}

void gemm_skinny3_mt_cfg(int cfg, const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows,
                         bool accumulate, const Launch& L) {
  head_mt_cfg(cfg, x, ldx, W, W, N, K, y, ldy, rows, accumulate, L);
}

size_t w12_plane_bytes(int N, int K) { return size_t(N) * K + size_t(N) * K / 2; }

// Load-time helpers: CUDA errors come back as -1 / ~0u for the loader to report.
int w12_encode(const bf16* W, int N, int K, W12* out, int* esc_start_host, cudaStream_t st) {
  int* counts = out->esc_start;  // the device array (N + 1 ints) holds the counts first
  k_w12_encode<<<N, 256, 0, st>>>(W, K, out->hi, out->lo, out->e0, counts);
  if (cudaMemcpyAsync(esc_start_host, counts, sizeof(int) * N, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess)
    return -1;
  int total = 0;
  for (int n = 0; n < N; ++n) {
    const int c = esc_start_host[n];
    esc_start_host[n] = total;
    total += c;
  }
  esc_start_host[N] = total;
  if (cudaMemcpyAsync(out->esc_start, esc_start_host, sizeof(int) * (N + 1), cudaMemcpyHostToDevice, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess)
    return -1;
  return total;
}

int w12_finish(const bf16* W, int N, int K, W12* w, cudaStream_t st) {
  k_w12_escapes<<<ceil_div(N, 128), 128, 0, st>>>(W, N, K, w->e0, w->esc_start, w->esc_k, w->esc_v);
  unsigned* bad = nullptr;
  unsigned h = 0;
  if (cudaMalloc(&bad, sizeof(unsigned)) != cudaSuccess) return -1;
  const size_t groups = size_t(N) * K / 8;
  bool ok = cudaMemsetAsync(bad, 0, sizeof(unsigned), st) == cudaSuccess;
  if (ok) {
    k_w12_check<<<unsigned((groups + 255) / 256), 256, 0, st>>>(W, N, K, *w, bad);
    ok = cudaMemcpyAsync(&h, bad, sizeof(unsigned), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaStreamSynchronize(st) == cudaSuccess;
  }
  cudaFree(bad);
  return ok ? int(h) : -1;
}

const Bf16Config kBf16Configs[] = {
#define X(i, nt, w, u, sp) {nt, w, u, sp},
    FLYX_BF16_SKINNY(X)
#undef X
};

const int kSkinnyConfigs = FLYX_BF16_SKINNY_COUNT;

bool gemm_skinny_cfg_compiled(int cfg, int rows, bool head) {
#if FLYX_TUNE_CANDIDATES
  (void)cfg, (void)rows, (void)head;
  return true;
#else
  const int arch = compiled_arch();
  if (arch <= 0 || cfg < 0 || cfg >= FLYX_BF16_SKINNY_COUNT) return false;
  const int b = tables::arch_bucket(arch), hi = rows > 8 ? 1 : 0;
  return ((head ? tables::kReachW12Skinny[b][hi] : tables::kReachBf16Skinny[b][hi]) & (1u << cfg)) != 0;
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
  return (tables::kReachFp4Skinny[b][hi] & (1u << cfg)) != 0;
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

bool gemm_fold_cfg_compiled(int cfg) {
#if FLYX_TUNE_CANDIDATES
  (void)cfg;
  return true;
#else
  const int arch = compiled_arch();
  if (arch <= 0 || cfg < 0 || cfg >= FLYX_BF16_FOLD_COUNT) return false;
  return (tables::kReachBf16Fold[tables::arch_bucket(arch)] & (1u << cfg)) != 0;
#endif
}

template <int SPAN, int CH, int NT, int WARPS, int UNROLL>
void launch_skinny_fp4(const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K,
                       float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  const bf16* xh = rows_bf16(L, x, ldx, rows, K);
  const dim3 grid(ceil_div(N, 8 * NT));
  if (rows <= 8) {
    if constexpr (fp4_skinny_active<SPAN, CH, NT, false, WARPS, UNROLL>(0))
      launch_dependent(k_gemm_skinny_fp4<SPAN, CH, NT, false, WARPS, UNROLL>, grid, dim3(32 * WARPS), L, xh, K, Q, S,
                       RS, N, K, y, ldy, rows, int(accumulate));
    else std::abort();
  } else {
    if constexpr (fp4_skinny_active<SPAN, CH, NT, true, WARPS, UNROLL>(0))
      launch_dependent(k_gemm_skinny_fp4<SPAN, CH, NT, true, WARPS, UNROLL>, grid, dim3(32 * WARPS), L, xh, K, Q, S,
                       RS, N, K, y, ldy, rows, int(accumulate));
    else std::abort();
  }
}

const Fp4Config kFp4Configs[] = {
#define X(i, span, ch, nt, w, u) {span, ch, nt, w, u},
    FLYX_FP4_SKINNY(X)
#undef X
};

const int kFp4ConfigCount = FLYX_FP4_SKINNY_COUNT;

void gemm_fp4_skinny_cfg(int cfg, const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int N,
                         int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  switch (cfg) {
#define X(i, span, ch, nt, w, u) \
  case i: launch_skinny_fp4<span, ch, nt, w, u>(x, ldx, Q, S, RS, N, K, y, ldy, rows, accumulate, L); break;
    FLYX_FP4_SKINNY(X)
#undef X
    default: std::abort();
  }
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
  // The shape's configuration for 9..16 rows: its K partition is every row count's (one partition a shape).
  if (cfg < 0) cfg = gemm_config(opts(L).tuning, 1, N, K, 16);
  const Fp4Config& c = kFp4Configs[cfg];
  if (K % 64 == 0 && ldx % 2 == 0 && reinterpret_cast<uintptr_t>(x) % 8 == 0) {
    const bf16* xh = rows <= 64 ? stage_bf16(x, ldx, rows, K, L) : nullptr;
    const bool done = rows <= 32   ? skinny_fp4_mt<2>(c, xh, K, Q, S, RS, N, K, y, ldy, rows, accumulate, L)
                      : rows <= 48 ? skinny_fp4_mt<3>(c, xh, K, Q, S, RS, N, K, y, ldy, rows, accumulate, L)
                      : rows <= 64 && skinny_fp4_mt<4>(c, xh, K, Q, S, RS, N, K, y, ldy, rows, accumulate, L);
    if (done) return;
  }
  // Not compiled for this configuration (or more than 64 rows): 16 rows at a time, the same bits.
  for (int r0 = 0; r0 < rows; r0 += 16)
    gemm_fp4_skinny_cfg(cfg, x + size_t(r0) * ldx, ldx, Q, S, RS, N, K, y + size_t(r0) * ldy, ldy,
                        std::min(16, rows - r0), accumulate, L);
}

void quantize_fp8_rows(const bf16* W, int N, int K, uint8_t* Q, float* RS, cudaStream_t st) {
  k_quantize_fp8_rows<<<N, 256, 0, st>>>(W, K, Q, RS);
}

namespace {
// The sliced kernel on rows of bf16 xh, rows <= 8 NT: a block's 16 weight rows reading the rows itself (cfg 0), or
// 16 M of them over rows staged once (k_gemm_fp8_sliced_rows, M = 2 cfg 1, M = 4 cfg 2).
template <int NT>
void launch_fp8_sliced(int cfg, const bf16* xh, const uint8_t* W, const float* RS, int N, int K, float* y, int ldy,
                       int rows, bool accumulate, const Launch& L) {
  auto staged = [&](auto kernel, int m, size_t smem) {
    launch_dependent_smem(kernel, dim3(ceil_div(N, 16 * m)), dim3(128 * m), smem, L, xh, K, W, RS, N, K, y, ldy, rows,
                          int(accumulate));
  };
  if (cfg == 0) {
    launch_dependent(k_gemm_fp8_sliced<NT>, dim3(ceil_div(N, 16)), dim3(128), L, xh, K, W, RS, N, K, y, ldy, rows,
                     int(accumulate));
  } else if (cfg == 1) {
    static const bool attr = set_dynamic_smem(k_gemm_fp8_sliced_rows<NT, 2>, fp8_rows_smem<NT, 2>());
    (void)attr;
    staged(k_gemm_fp8_sliced_rows<NT, 2>, 2, fp8_rows_smem<NT, 2>());
  } else {
    static const bool attr = set_dynamic_smem(k_gemm_fp8_sliced_rows<NT, 4>, fp8_rows_smem<NT, 4>());
    (void)attr;
    staged(k_gemm_fp8_sliced_rows<NT, 4>, 4, fp8_rows_smem<NT, 4>());
  }
}
}  // namespace

void gemm_fp8_skinny_cfg(int cfg, const float* x, int ldx, const uint8_t* W, const float* RS, int N, int K, float* y,
                         int ldy, int rows, bool accumulate, const Launch& L) {
  if (rows < 1 || rows > 64 || cfg < 0 || cfg >= kFp8Configs || !gemm_fp8_skinny_rounds_input(K)) std::abort();
  // the rows' high parts (bf16, nearest): split_rows' planes up to 16 rows, stage_bf16's past (the same values)
  const bf16* xh = rows <= 16 ? split_rows(L, x, ldx, rows, K).hi : stage_bf16(x, ldx, rows, K, L);
  if (rows <= 8) launch_fp8_sliced<1>(cfg, xh, W, RS, N, K, y, ldy, rows, accumulate, L);
  else if (rows <= 16) launch_fp8_sliced<2>(cfg, xh, W, RS, N, K, y, ldy, rows, accumulate, L);
  else if (rows <= 32) launch_fp8_sliced<4>(cfg, xh, W, RS, N, K, y, ldy, rows, accumulate, L);
  else if (rows <= 48) launch_fp8_sliced<6>(cfg, xh, W, RS, N, K, y, ldy, rows, accumulate, L);
  else launch_fp8_sliced<8>(cfg, xh, W, RS, N, K, y, ldy, rows, accumulate, L);
}

// 1..64 rows (K % 32 == 0).  Where K % 256 == 0 the sliced kernel, its sums K's alone, its rows staged once for 64
// weight rows a block (cfg 2; RTX PRO 6000, the 27B's head, 1, 16, 32, 48 and 64 rows: 851, 843, 855, 888 and 1140 us
// against 927, 1036, 1128, 1215 and 1560 with a block 16 weight rows reading the rows itself, cuda_bench head).  Else
// the three-part kernel, one configuration (16 warps, the bf16 head's: every one gives the same bits), 16 rows at a
// time.
void gemm_fp8_skinny(const float* x, int ldx, const uint8_t* W, const float* RS, int N, int K, float* y, int ldy,
                     int rows, bool accumulate, const Launch& L) {
  if (gemm_fp8_skinny_rounds_input(K)) {
    gemm_fp8_skinny_cfg(2, x, ldx, W, RS, N, K, y, ldy, rows, accumulate, L);
    return;
  }
  if (rows > 16) {
    for (int r0 = 0; r0 < rows; r0 += 16)
      gemm_fp8_skinny(x + size_t(r0) * ldx, ldx, W, RS, N, K, y + size_t(r0) * ldy, ldy, std::min(16, rows - r0),
                      accumulate, L);
    return;
  }
  const Parts p = split_rows(L, x, ldx, rows, K);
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
