// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Draft tokens without reading the whole head: a 1-bit copy of the head
// scores every token roughly, the best kDraftCands of a row are scored
// exactly with the bf16 head rows, and their top k are the drafts.
//
// The two-stage head is EAGLE-4's ("EAGLE Efficient LM Head": cheap candidate
// retrieval over the full vocabulary, exact scores for the candidates); its
// first stage there is a trained low-rank projection.  Here it is the head's
// signs with one scale per 64 weights (mean |w|), which needs no training: on
// Qwen3.5-4B hidden states the exact argmax is among the 256 best rough
// scores at 99.8% of positions, its top 16 at 98%.
// Drafts never reach the output (the target verifies them).
#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/draft.cuh"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "ops/sampling/sampling.h"

namespace flyx::cuda {
namespace {

constexpr int kSignGroup = 64;     // weights per scale
constexpr int kPickThreads = 1024;
constexpr int kPerThread = 4;      // each thread's best rough scores
constexpr int kPool = kPickThreads * kPerThread;
constexpr int kCandCap = kDraftCandCap;  // candidates scored exactly: the kDraftCands best and their ties
constexpr int kPickChunks = 16;    // 8-value loads a lane has in flight of a candidate row: 4096 values a pass

// grid N; block 128.  Bit j of word w of row n set when weight 32 w + j >=
// +0; the scale of each 64 weights their mean |w| (bf16).  Laid out by tiles
// of 256 rows and 128 weights (sign_word_at, sign_scale_at): a tile's 4
// words (and 2 scales) of a row sit together, the rows one after another, so
// consecutive rows read consecutive bytes.
__global__ void k_sign_encode(const bf16* __restrict__ W, int K, uint32_t* __restrict__ bits,
                              bf16* __restrict__ scales) {
  const int n = blockIdx.x;
  const uint16_t* row = reinterpret_cast<const uint16_t*>(W) + size_t(n) * K;
  for (int w = threadIdx.x; w < K / 32; w += blockDim.x) {
    uint32_t b = 0;
    for (int j = 0; j < 32; ++j) b |= uint32_t((row[32 * w + j] >> 15) == 0) << j;
    bits[sign_word_at(n, w, K)] = b;
  }
  for (int g = threadIdx.x; g < K / kSignGroup; g += blockDim.x) {
    float s = 0.f;
    for (int j = 0; j < kSignGroup; ++j) s += fabsf(__bfloat162float(W[size_t(n) * K + kSignGroup * g + j]));
    scales[sign_scale_at(n, g, K)] = __float2bfloat16(s / kSignGroup);
  }
}

// The same copy from float32 rows (a packed head's, as embed_blocks decodes them): rows n0 + blockIdx.x of the
// head from W [n][K].  A weight's bit is set when it is >= +0, as for the bf16 rows.
__global__ void k_sign_encode_f32(const float* __restrict__ W, int K, int n0, uint32_t* __restrict__ bits,
                                  bf16* __restrict__ scales) {
  const int n = n0 + int(blockIdx.x);
  const float* row = W + size_t(blockIdx.x) * K;
  for (int w = threadIdx.x; w < K / 32; w += blockDim.x) {
    uint32_t b = 0;
    for (int j = 0; j < 32; ++j) b |= uint32_t(!signbit(row[32 * w + j])) << j;
    bits[sign_word_at(n, w, K)] = b;
  }
  for (int g = threadIdx.x; g < K / kSignGroup; g += blockDim.x) {
    float s = 0.f;
    for (int j = 0; j < kSignGroup; ++j) s += fabsf(row[kSignGroup * g + j]);
    scales[sign_scale_at(n, g, K)] = __float2bfloat16(s / kSignGroup);
  }
}

// The sign bits of a word's values p and p + 1 (p even) on the binary16 halves of a scale pair: two weights of the
// 1-bit head as an MMA operand register.
__device__ __forceinline__ uint32_t sign_pair(uint32_t scale2, uint32_t negative, int p) {
  const uint32_t lo = (p <= 15) ? (negative << (15 - p)) : (negative >> (p - 15));
  const uint32_t hi = negative << (30 - p);
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(lo), "r"(0x00008000u), "r"(scale2));
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(hi), "r"(0x80000000u), "r"(r));
  return r;
}

// Rough scores y [rows][N] of 2..8 bf16 rows against the 1-bit head, on tensor cores with the head's columns as the
// MMA's 16 rows and the rows of x as its 8 columns (spans of 128: lane t takes values 32 t .. 32 t + 31, one word of
// signs and one scale; MMA step j its values 4 j + {0, 1}, 4 j + {2, 3}; four fixed K chunks).  A weight is its
// group's scale with the sign of its bit, exact in bf16.  NT tiles of 16 columns a block.
template <int NT, int WARPS, int CH = 4>
__global__ void __launch_bounds__(32 * WARPS) k_gemm_sign_cols(const bf16* xh, int ldk, const uint32_t* __restrict__ bits,
                                                             const bf16* __restrict__ scales, int N, int K,
                                                             float* __restrict__ y, int ldy, int rows) {
  constexpr int SPAN = 128, CPW = CH / WARPS, VPL = 32, STEPS = 8, BW = 16;
  static_assert(CH % WARPS == 0, "warps must divide the chunks");
  static_assert(256 % (16 * NT) == 0, "block columns must stay within one 256-row sign tile");
  pdl_wait();
  pdl_trigger();
  __shared__ float red[CH][NT][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n_base = blockIdx.x * 16 * NT, spans = K / SPAN;
  const bool rx = g < rows;  // lane group g brings row g of x (the MMA's column g)
  const size_t ox = size_t(g) * ldk + VPL * t;
  const int n_rem = N - (n_base + g);
  const uint32_t* bp0 = bits + sign_word_at(n_base + g, t, K);
  const uint16_t* sp0 = reinterpret_cast<const uint16_t*>(scales) + sign_scale_at(n_base + g, t >> 1, K);
#pragma unroll 1
  for (int c = 0; c < CPW; ++c) {
    const int chunk = warp * CPW + c;
    const int s0 = chunk * spans / CH, s1 = (chunk + 1) * spans / CH;
    float acc[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll 2
    for (int s = s0; s < s1; ++s) {
      const int k = s * SPAN;
      const size_t w_off = 1024 * size_t(s), s_off = 512 * size_t(s);
      uint32_t nb[NT][2], s2[NT][2];
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int off = 16 * i + 8 * h;
          const bool v = off < n_rem;
          const uint32_t wb = v ? ldg_stream1(bp0 + w_off + off * 4) : 0u;
          const uint32_t sc = v ? uint32_t(__ldg(sp0 + s_off + off * 2)) : 0u;
          nb[i][h] = ~wb;
          s2[i][h] = sc | (sc << 16);
        }
      uint32_t xv[BW];
#pragma unroll
      for (int q = 0; q < VPL / 8; ++q) {
        const uint4 a = rx ? *reinterpret_cast<const uint4*>(xh + ox + k + 8 * q) : make_uint4(0, 0, 0, 0);
        xv[4 * q] = a.x, xv[4 * q + 1] = a.y, xv[4 * q + 2] = a.z, xv[4 * q + 3] = a.w;
      }
#pragma unroll
      for (int j = 0; j < STEPS; ++j) {
        const uint32_t b[2] = {xv[2 * j], xv[2 * j + 1]};  // values 4 j + {0, 1}, 4 j + {2, 3} of row g
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          uint32_t a[4];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            a[h] = sign_pair(s2[i][h], nb[i][h], 4 * j);          // column g + 8 h, local k 2 t, 2 t + 1
            a[2 + h] = sign_pair(s2[i][h], nb[i][h], 4 * j + 2);  // local k 2 t + 8, 2 t + 9
          }
          mma_bf16(acc[i], a, b);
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
    const int r = 2 * (l & 3) + (e & 1), col = n_base + 16 * i + (l >> 2) + 8 * (e >> 1);
    if (r < rows && col < N) y[size_t(r) * ldy + col] = v;
  }
}

// 9..16 rows: same 16-col x 8-row operand orientation as k_gemm_sign_cols, reusing each unpacked weight tile a[4]
// across both 8-row halves (rows 0..7 and rows 8..15), cutting bit-unpacking instructions in half vs k_gemm_sign.
template <int NT, int WARPS, int CH = 4>
__global__ void __launch_bounds__(32 * WARPS)
    k_gemm_sign_cols2(const bf16* xh, int ldk, const uint32_t* __restrict__ bits, const bf16* __restrict__ scales,
                      int N, int K, float* __restrict__ y, int ldy, int rows) {
  constexpr int SPAN = 128, CPW = CH / WARPS, VPL = 32, STEPS = 8, BW = 16;
  static_assert(CH % WARPS == 0, "warps must divide the chunks");
  static_assert(256 % (16 * NT) == 0, "block columns must stay within one 256-row sign tile");
  pdl_wait();
  pdl_trigger();
  __shared__ float red[CH][2][NT][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n_base = blockIdx.x * 16 * NT, spans = K / SPAN;
  const bool rx0 = g < rows, rx1 = g + 8 < rows;
  const size_t ox0 = size_t(g) * ldk + VPL * t, ox1 = size_t(g + 8) * ldk + VPL * t;
  const int n_rem = N - (n_base + g);
  const uint32_t* bp0 = bits + sign_word_at(n_base + g, t, K);
  const uint16_t* sp0 = reinterpret_cast<const uint16_t*>(scales) + sign_scale_at(n_base + g, t >> 1, K);
#pragma unroll 1
  for (int c = 0; c < CPW; ++c) {
    const int chunk = warp * CPW + c;
    const int s0 = chunk * spans / CH, s1 = (chunk + 1) * spans / CH;
    float acc0[NT][4], acc1[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      acc0[i][0] = acc0[i][1] = acc0[i][2] = acc0[i][3] = 0.f;
      acc1[i][0] = acc1[i][1] = acc1[i][2] = acc1[i][3] = 0.f;
    }
#pragma unroll 1
    for (int s = s0; s < s1; ++s) {
      const int k = s * SPAN;
      const size_t w_off = 1024 * size_t(s), s_off = 512 * size_t(s);
      uint32_t nb[NT][2], s2[NT][2];
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int off = 16 * i + 8 * h;
          const bool v = off < n_rem;
          const uint32_t wb = v ? ldg_stream1(bp0 + w_off + off * 4) : 0u;
          const uint32_t sc = v ? uint32_t(__ldg(sp0 + s_off + off * 2)) : 0u;
          nb[i][h] = ~wb;
          s2[i][h] = sc | (sc << 16);
        }
      uint32_t xv0[BW], xv1[BW];
#pragma unroll
      for (int q = 0; q < VPL / 8; ++q) {
        const uint4 z = make_uint4(0, 0, 0, 0);
        const uint4 a0 = rx0 ? *reinterpret_cast<const uint4*>(xh + ox0 + k + 8 * q) : z;
        const uint4 a1 = rx1 ? *reinterpret_cast<const uint4*>(xh + ox1 + k + 8 * q) : z;
        xv0[4 * q] = a0.x, xv0[4 * q + 1] = a0.y, xv0[4 * q + 2] = a0.z, xv0[4 * q + 3] = a0.w;
        xv1[4 * q] = a1.x, xv1[4 * q + 1] = a1.y, xv1[4 * q + 2] = a1.z, xv1[4 * q + 3] = a1.w;
      }
#pragma unroll
      for (int j = 0; j < STEPS; ++j) {
        const uint32_t b0[2] = {xv0[2 * j], xv0[2 * j + 1]};
        const uint32_t b1[2] = {xv1[2 * j], xv1[2 * j + 1]};
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          uint32_t a[4];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            a[h] = sign_pair(s2[i][h], nb[i][h], 4 * j);
            a[2 + h] = sign_pair(s2[i][h], nb[i][h], 4 * j + 2);
          }
          mma_bf16(acc0[i], a, b0);
          mma_bf16(acc1[i], a, b1);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        red[chunk][0][i][lane][e] = acc0[i][e];
        red[chunk][1][i][lane][e] = acc1[i][e];
      }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 2 * NT * 32 * 4; idx += blockDim.x) {
    const int rh = idx / (NT * 128), rem = idx - rh * (NT * 128);
    const int i = rem / 128, l = (rem / 4) & 31, e = rem & 3;
    float v = 0.f;
#pragma unroll
    for (int c = 0; c < CH; ++c) v += red[c][rh][i][l][e];
    const int r = rh * 8 + 2 * (l & 3) + (e & 1), col = n_base + 16 * i + (l >> 2) + 8 * (e >> 1);
    if (r < rows && col < N) y[size_t(r) * ldy + col] = v;
  }
}

// One row (each MTP step) and bit-identical multi-row (2..4 concurrent MTP sequences): on CUDA cores, without the
// idle rows of an m16 tile.  The block builds, for every 4 consecutive values of x in a K tile, the signed sums over
// all 16 sign patterns (+/-x +/-y +/-z +/-w), so 4 weights cost one table read and one add with no group-sum buffer
// or 2*p - gsum fixup.  Tiling K in 1280-weight chunks for R = 1 keeps shared memory at 20 KB (up to 4 blocks/SM vs
// 1 block/SM for the 82 KB full-K table at K = 5120) while processing T = 2 tiles of 256 vocab rows per block to
// amortize table construction and overlap weight loads.  R = 2..4 uses the exact same signed-table formula and
// accumulation order so multi-row exact_1row matches R = 1 bit-for-bit.
constexpr int kSign1Rows = 256;
constexpr int kSignTiles1 = 2;
constexpr int kSignTilesR = 4;

template <int R, int T, int TILE_G2, bool ACCUM_BIAS = false>
__global__ void __launch_bounds__(kSign1Rows)
k_sign_rough_lut(const float* x, int ldx, const uint32_t* __restrict__ bits, const bf16* __restrict__ scales,
                 const float* __restrict__ bias, int N, int K, float* y, int ldy) {
  constexpr int kTileQ = TILE_G2 * 32;
  __shared__ float tab[R][kTileQ][16];

  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * T * kSign1Rows + tid;
  const uint4* wb[T];
  const uint32_t* sc2[T];
  bool valid[T];
  float score[T][R];
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const int n = n0 + t * kSign1Rows;
    valid[t] = n < N;
    if (valid[t]) {
      wb[t] = reinterpret_cast<const uint4*>(bits + sign_word_at(n, 0, K));
      sc2[t] = reinterpret_cast<const uint32_t*>(scales + sign_scale_at(n, 0, K));
    }
#pragma unroll
    for (int r = 0; r < R; ++r) score[t][r] = 0.f;
  }

  pdl_wait();
  pdl_trigger();
  const int total_g2 = K / 128;
  for (int g2_base = 0; g2_base < total_g2; g2_base += TILE_G2) {
    const int ng2 = min(TILE_G2, total_g2 - g2_base);
    const int nq = ng2 * 32;
    const int q_base = g2_base * 32;

    const int total_entries = R * nq * 16;
    for (int idx = tid; idx < total_entries; idx += kSign1Rows) {
      const int m = idx & 15;
      const int rq = idx >> 4;
      const int r = (R == 1) ? 0 : rq / nq;
      const int q = (R == 1) ? rq : rq - r * nq;
      const float4 v = *reinterpret_cast<const float4*>(x + size_t(r) * ldx + 4 * (q_base + q));
      const float sx = (m & 1) ? 1.f : -1.f;
      const float sy = (m & 2) ? 1.f : -1.f;
      const float sz = (m & 4) ? 1.f : -1.f;
      const float sw = (m & 8) ? 1.f : -1.f;
      tab[r][q][m] = __fmaf_rn(sx, v.x, __fmaf_rn(sy, v.y, __fmaf_rn(sz, v.z, sw * v.w)));
    }
    __syncthreads();

#pragma unroll 2
    for (int dg = 0; dg < ng2; ++dg) {
      const int g2 = g2_base + dg;
      uint4 w[T];
      uint32_t s2[T];
#pragma unroll
      for (int t = 0; t < T; ++t) {
        if constexpr (ACCUM_BIAS) {
          w[t] = valid[t] ? __ldg(wb[t] + 256 * size_t(g2)) : make_uint4(0, 0, 0, 0);
        } else {
          w[t] = valid[t] ? ldg_stream(wb[t] + 256 * size_t(g2)) : make_uint4(0, 0, 0, 0);
        }
        s2[t] = valid[t] ? __ldg(sc2[t] + 256 * size_t(g2)) : 0u;
      }
#pragma unroll
      for (int t = 0; t < T; ++t) {
        if (!valid[t]) continue;
        const uint32_t ws[4] = {w[t].x, w[t].y, w[t].z, w[t].w};
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int g = 2 * dg + h;
            float p = 0.f;
#pragma unroll
            for (int ww = 0; ww < 2; ++ww) {
              const uint32_t b = ws[2 * h + ww];
              const int q0 = (kSignGroup * g + 32 * ww) / 4;
#pragma unroll
              for (int j = 0; j < 8; ++j) p += tab[r][q0 + j][(b >> (4 * j)) & 15];
            }
            score[t][r] = __fmaf_rn(__uint_as_float(h ? s2[t] & 0xFFFF0000u : s2[t] << 16), p, score[t][r]);
          }
        }
      }
    }
    if (g2_base + TILE_G2 < total_g2) __syncthreads();
  }

#pragma unroll
  for (int t = 0; t < T; ++t) {
    if (!valid[t]) continue;
    const int n = n0 + t * kSign1Rows;
    if constexpr (ACCUM_BIAS) {
      const float bval = bias ? __ldg(bias + n) : 0.f;
#pragma unroll
      for (int r = 0; r < R; ++r) y[size_t(r) * ldy + n] = y[size_t(r) * ldy + n] + score[t][r] + bval;
    } else {
#pragma unroll
      for (int r = 0; r < R; ++r) y[size_t(r) * ldy + n] = score[t][r];
    }
  }
}

// Picking, in three kernels per call (rows in parallel).  Row r's rough
// scores, once read, give way to its candidates: [cap] indices, then [cap]
// exact logits, then the count, at the start of its rough row (cap: kCandCap,
// or a wider pick's, draft_pick_cap).
//
// Each of the kPickThreads logical scanners keeps its kPerThread best rough
// scores (indices rising: an equal score keeps the lower index).  For small
// row counts over large vocabularies, k_draft_select_part distributes the 1024
// logical scanners across kSelPartBlocks blocks of kSelPartBlockThreads (a warp,
// or 4 warps where a scanner's row is read over 4 threads) so the rough-score
// scan runs across many SMs in parallel before k_draft_select_finish runs radix
// select over the exact same kPool candidate set.
constexpr int kSelPartBlocks = 32;
constexpr int kSelPartBlockThreads = 32;
constexpr int kSelPartThreads = kSelPartBlocks * kSelPartBlockThreads;
static_assert(kSelPartThreads == kPickThreads,
              "partitioned select must match k_draft_select scanner count for bit-exact candidate sets");

// A scanner's kPerThread best of the scores it reads: the best first, a better score before a worse and of equal
// scores the lower index (none: -inf and INT_MAX), whatever order they are read in.  SUB threads share a scanner
// (thread `sub` of them its float4s sub, sub + SUB, .. and its tail values so), each keeping the best of its own share
// and inserting them in the order of their indices; draft_select_merge joins the shares.  IN_FLIGHT: a thread's loads
// in flight, its float4s read that many at a time and the last time what is left of them (the loads of one thread
// otherwise wait one after another).  The same picks at every count of either.
template <int IN_FLIGHT, int SUB = 1>
__device__ __forceinline__ void draft_select_scan_best(const float* row, int ld_rough, int V, int gtid, int sub,
                                                       float lv[kPerThread], int li[kPerThread]) {
  float l0 = -INFINITY, l1 = -INFINITY, l2 = -INFINITY, l3 = -INFINITY;
  int i0 = INT_MAX, i1 = INT_MAX, i2 = INT_MAX, i3 = INT_MAX;
  auto insert = [&](float a, int v) {  // sorted l0 >= l1 >= l2 >= l3, in registers
    if (!(a > l3)) return;
    l3 = a, i3 = v;
    if (l3 > l2) { const float t = l2; l2 = l3, l3 = t; const int u = i2; i2 = i3, i3 = u; }
    if (l2 > l1) { const float t = l1; l1 = l2, l2 = t; const int u = i1; i1 = i2, i2 = u; }
    if (l1 > l0) { const float t = l0; l0 = l1, l1 = t; const int u = i0; i0 = i1, i1 = u; }
  };
  constexpr int kStep = SUB * kPickThreads;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  const int V4 = (ld_rough % 4 == 0) ? V / 4 : 0;
  for (int v4 = gtid + sub * kPickThreads; v4 < V4; v4 += IN_FLIGHT * kStep) {
    float4 a[IN_FLIGHT];
#pragma unroll
    for (int t = 0; t < IN_FLIGHT; ++t)
      if (v4 + t * kStep < V4) a[t] = row4[v4 + t * kStep];
#pragma unroll
    for (int t = 0; t < IN_FLIGHT; ++t) {
      if (v4 + t * kStep >= V4) break;
      const int vb = 4 * (v4 + t * kStep);
      insert(a[t].x, vb), insert(a[t].y, vb + 1), insert(a[t].z, vb + 2), insert(a[t].w, vb + 3);
    }
  }
  for (int v = 4 * V4 + gtid + sub * kPickThreads; v < V; v += kStep) insert(row[v], v);
  lv[0] = l0, lv[1] = l1, lv[2] = l2, lv[3] = l3;
  li[0] = i0, li[1] = i1, li[2] = i2, li[3] = i3;
}

// Score a ranks above score b: the greater, of equal ones the lower index.
__device__ __forceinline__ bool draft_select_above(float a, int ia, float b, int ib) {
  return a > b || (a == b && ia < ib);
}

// The kPerThread best of this thread's and lane `lane ^ mask`'s (each in draft_select_scan_best's order), in that
// order, on both lanes: the first half of their bitonic merge (each of mine against the partner's from its worst),
// then the sort of that half.
__device__ __forceinline__ void draft_select_merge(float lv[kPerThread], int li[kPerThread], int mask) {
  static_assert(kPerThread == 4, "a merge of four");
  float b[4];
  int ib[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    b[i] = __shfl_xor_sync(0xffffffffu, lv[i], mask);
    ib[i] = __shfl_xor_sync(0xffffffffu, li[i], mask);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (draft_select_above(b[3 - i], ib[3 - i], lv[i], li[i])) lv[i] = b[3 - i], li[i] = ib[3 - i];
  auto order = [&](int x, int y) {  // x before y
    if (draft_select_above(lv[y], li[y], lv[x], li[x])) {
      const float t = lv[x];
      lv[x] = lv[y], lv[y] = t;
      const int u = li[x];
      li[x] = li[y], li[y] = u;
    }
  };
  order(0, 2), order(1, 3), order(0, 1), order(2, 3);
}

// draft_select_scan_best of one thread a scanner as the radix select keys its pool (none: key 0, index INT_MAX);
// returns how many it holds.
template <int IN_FLIGHT>
__device__ __forceinline__ int draft_select_scan_thread(const float* row, int ld_rough, int V, int gtid,
                                                        uint32_t out_k[kPerThread], int out_i[kPerThread]) {
  float lv[kPerThread];
  int li[kPerThread];
  draft_select_scan_best<IN_FLIGHT>(row, ld_rough, V, gtid, 0, lv, li);
  int valid = 0;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    out_k[i] = li[i] == INT_MAX ? 0u : float_order_u32(lv[i]);
    out_i[i] = li[i];
    valid += li[i] != INT_MAX;
  }
  return valid;
}

// The `want` best of the pool and their ties, at most `cap` (the row's layout: [cap] indices, [cap] exact logits, the
// count).
__device__ __forceinline__ void draft_select_radix(uint32_t* keys, int* pool_i, int valid_local, float* row, int want,
                                                   int cap) {
  __shared__ int s_count;
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid == 0) s_count = 0;
  __syncthreads();
  int wcnt = valid_local;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) wcnt += __shfl_xor_sync(0xffffffffu, wcnt, o);
  if (lane == 0 && wcnt > 0) atomicAdd(&s_count, wcnt);
  __syncthreads();
  // radix select: the key of the want-th largest (0: every one, when there are no more)
  uint32_t prefix = 0;
  if (s_count > want) {
    int ties;
    const auto key = [&](int i, uint32_t* k) {
      *k = keys[i];
      return pool_i[i] != INT_MAX;
    };
    prefix = block_radix_kth(kPool, want, key, &ties);
  }
  __syncthreads();
  if (tid == 0) s_count = 0;
  __syncthreads();  // every rough score of the row has been read: the candidates may overwrite them
  int* cand_i = reinterpret_cast<int*>(row);
  for (int i = tid; i < kPool; i += kPickThreads)
    if (pool_i[i] != INT_MAX && keys[i] >= prefix) {
      const int at = atomicAdd(&s_count, 1);
      if (at < cap) cand_i[at] = pool_i[i];
    }
  __syncthreads();
  const int count = min(s_count, cap);
  if (tid == 0) cand_i[2 * cap] = count;
  for (int i = count + tid; i < cap; i += kPickThreads) cand_i[i] = 0;  // a row of the head: decodable
}

__global__ void __launch_bounds__(kPickThreads) k_draft_select(float* rough, int ld_rough, int V, int want, int cap) {
  __shared__ uint32_t keys[kPool];
  __shared__ int pool_i[kPool];
  const int r = blockIdx.x, tid = threadIdx.x;
  float* row = rough + size_t(r) * ld_rough;
  pdl_wait();
  pdl_trigger();
  uint32_t lk[kPerThread];
  int li[kPerThread];
  const int valid = draft_select_scan_thread<2>(row, ld_rough, V, tid, lk, li);  // 64 registers a thread
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    keys[i * kPickThreads + tid] = lk[i];
    pool_i[i * kPickThreads + tid] = li[i];
  }
  draft_select_radix(keys, pool_i, valid, row, want, cap);
}

// kSelPartBlockThreads scanners a block of SUB warps, a few hundred blocks over the GPU, each scanner's float4s of its
// row (about 60 of Qwen4's) over SUB threads of a warp (lanes SUB s .. SUB s + SUB - 1: scanner s of the warp's), a
// thread's IN_FLIGHT loads at a time, the last time what is left: 4 threads of 16 where the GPU's own table says
// (KernelOptions::select_loads16; a thread's 15 or 16 float4s of Qwen4's row all at once), else one of 2.  The same
// pool at either.
template <int IN_FLIGHT, int SUB>
__global__ void __launch_bounds__(kSelPartBlockThreads * SUB)
k_draft_select_part(const float* rough, int ld_rough, int V, uint32_t* __restrict__ part_keys,
                    int* __restrict__ part_idx) {
  static_assert(SUB >= 1 && 32 % SUB == 0 && (SUB & (SUB - 1)) == 0, "a scanner's threads within a warp");
  const int r = blockIdx.y, sub = threadIdx.x % SUB;
  const int gtid = blockIdx.x * kSelPartBlockThreads + threadIdx.x / SUB;
  const float* row = rough + size_t(r) * ld_rough;
  uint32_t* pk = part_keys + size_t(r) * kPool;
  int* pi = part_idx + size_t(r) * kPool;
  pdl_wait();
  pdl_trigger();
  float lv[kPerThread];
  int li[kPerThread];
  draft_select_scan_best<IN_FLIGHT, SUB>(row, ld_rough, V, gtid, sub, lv, li);
#pragma unroll
  for (int mask = 1; mask < SUB; mask <<= 1) draft_select_merge(lv, li, mask);
  if (sub != 0) return;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    pk[i * kPickThreads + gtid] = li[i] == INT_MAX ? 0u : float_order_u32(lv[i]);
    pi[i * kPickThreads + gtid] = li[i];
  }
}

__global__ void __launch_bounds__(kPickThreads)
k_draft_select_finish(float* rough, int ld_rough, const uint32_t* part_keys, const int* part_idx, int want, int cap) {
  __shared__ uint32_t keys[kPool];
  __shared__ int pool_i[kPool];
  const int r = blockIdx.x, tid = threadIdx.x;
  const uint32_t* pk = part_keys + size_t(r) * kPool;
  const int* pi = part_idx + size_t(r) * kPool;
  pdl_wait();
  pdl_trigger();
  int valid = 0;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int at = i * kPickThreads + tid;
    const uint32_t k = pk[at];
    const int idx = pi[at];
    keys[at] = k;
    pool_i[at] = idx;
    valid += idx != INT_MAX;
  }
  draft_select_radix(keys, pool_i, valid, rough + size_t(r) * ld_rough, want, cap);
}

// A row's pool keys and indices between k_draft_select_part and k_draft_select_finish (Scratch::q8).
constexpr size_t kSelPartRowBytes = size_t(kPool) * (sizeof(uint32_t) + sizeof(int));
static_assert(kSelPartRowBytes == kSelectPoolRowBytes, "the pool a session's scratch holds a row (RowNeeds::select_q8)");

void launch_draft_select(float* rough, int ld, int V, int rows, const Launch& L, int want, int cap) {
  // Only partition when all rows fit in one Scratch::q8 buffer so CUDA round graphs add at most 1 node and
  // k_draft_select_part + k_draft_select_finish produces the exact same candidate pool as k_draft_select.
  if (V >= 16384 && L.scratch && L.scratch->q8 && L.scratch->q8_round_cap >= size_t(rows) * kSelPartRowBytes) {
    uint32_t* part_keys = reinterpret_cast<uint32_t*>(L.scratch->q8);
    int* part_idx = reinterpret_cast<int*>(part_keys + size_t(rows) * kPool);
    if (opts(L).select_loads16)
      launch_dependent(k_draft_select_part<16, 4>, dim3(kSelPartBlocks, rows), dim3(kSelPartBlockThreads * 4), L,
                       rough, ld, V, part_keys, part_idx);
    else
      launch_dependent(k_draft_select_part<2, 1>, dim3(kSelPartBlocks, rows), dim3(kSelPartBlockThreads), L, rough,
                       ld, V, part_keys, part_idx);
    launch_dependent(k_draft_select_finish, dim3(rows), dim3(kPickThreads), L, rough, ld, part_keys, part_idx, want,
                     cap);
    return;
  }
  launch_dependent(k_draft_select, dim3(rows), dim3(kPickThreads), L, rough, ld, V, want, cap);
}

// grid (rows, cap / 8); block 256: warp w scores candidate 8 blockIdx.y + w, the bf16 head row
// against x with lanes over K (lane l the 8-value chunks l, l + 32, ..), a fixed tree across the
// warp.  A lane's loads of 4096 values of the row (kPickChunks) in flight at a time, a pass after
// another for a wider row: each lane's chunks in K's order whatever K, as k_draft_score_gen adds them.
__global__ void __launch_bounds__(256) k_draft_score(float* rough, int ld_rough, const bf16* __restrict__ W, int K,
                                                     const float* x, int ldx, int cap) {
  const int r = blockIdx.x, lane = threadIdx.x & 31, c = blockIdx.y * 8 + (threadIdx.x >> 5);
  float* row = rough + size_t(r) * ld_rough;
  const int* cand_i = reinterpret_cast<const int*>(row);
  pdl_wait();
  pdl_trigger();
  if (c >= reinterpret_cast<const int*>(row)[2 * cap]) return;
  const uint4* wr = reinterpret_cast<const uint4*>(W + size_t(cand_i[c]) * K);
  const float* xr = x + size_t(r) * ldx;
  const int n8 = K / 8;
  float s = 0.f;
#pragma unroll 1
  for (int q0 = 0; q0 < n8; q0 += 32 * kPickChunks) {  // K <= 4096: one pass
    uint4 a[kPickChunks];
#pragma unroll
    for (int m = 0; m < kPickChunks; ++m) {
      const int q = q0 + lane + 32 * m;
      a[m] = q < n8 ? __ldg(wr + q) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int m = 0; m < kPickChunks; ++m) {
      const int q = q0 + lane + 32 * m;
      if (q >= n8) break;
      const float4 x0 = *reinterpret_cast<const float4*>(xr + 8 * q);
      const float4 x1 = *reinterpret_cast<const float4*>(xr + 8 * q + 4);
      const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      const uint32_t wa[4] = {a[m].x, a[m].y, a[m].z, a[m].w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[e]));
        s = __fmaf_rn(f.x, xv[2 * e], s);
        s = __fmaf_rn(f.y, xv[2 * e + 1], s);
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) row[cap + c] = s;
}

// General bf16 candidate-scoring kernel for arbitrary K, optional accumulate into existing candidate scores,
// optional per-token bias, and optional logit softcap (shared by additive / softcapped draft heads).
__global__ void __launch_bounds__(256)
k_draft_score_gen(float* rough, int ld_rough, const bf16* __restrict__ W, const float* __restrict__ bias, int K,
                  const float* x, int ldx, bool accumulate, float softcap, int cap) {
  const int r = blockIdx.x, lane = threadIdx.x & 31, c = blockIdx.y * 8 + (threadIdx.x >> 5);
  float* row = rough + size_t(r) * ld_rough;
  const int* cand_i = reinterpret_cast<const int*>(row);
  pdl_wait();
  pdl_trigger();
  if (c >= cand_i[2 * cap]) return;
  const int vid = cand_i[c];
  const float* xr = x + size_t(r) * ldx;
  float s = 0.f;
  const bool vec8 =
      (K & 7) == 0 && (reinterpret_cast<uintptr_t>(W) & 15u) == 0 && (reinterpret_cast<uintptr_t>(xr) & 15u) == 0;
  if (vec8) {
    const uint4* wr = reinterpret_cast<const uint4*>(W + size_t(vid) * K);
    const int n8 = K >> 3;
    for (int q = lane; q < n8; q += 32) {
      const uint4 a = __ldg(wr + q);
      const float4 x0 = *reinterpret_cast<const float4*>(xr + 8 * q);
      const float4 x1 = *reinterpret_cast<const float4*>(xr + 8 * q + 4);
      const uint32_t wa[4] = {a.x, a.y, a.z, a.w};
      const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[e]));
        s = __fmaf_rn(f.x, xv[2 * e], s);
        s = __fmaf_rn(f.y, xv[2 * e + 1], s);
      }
    }
  } else {
    const bf16* wr = W + size_t(vid) * K;
    for (int k = lane; k < K; k += 32) s = __fmaf_rn(__bfloat162float(__ldg(wr + k)), xr[k], s);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) {
    float z = (accumulate ? row[cap + c] : 0.f) + s + (bias ? bias[vid] : 0.f);
    if (softcap > 0.f) z = softcap * tanhf(z / softcap);
    row[cap + c] = z;
  }
}

// grid rows; block kCandCap: combines an optional packed candidate-score vector + optional vocab bias + optional
// softcap into rough[r * ld_rough + kCandCap + c].
__global__ void __launch_bounds__(kCandCap)
k_draft_combine_cands(const float* add, int ld_add, const float* __restrict__ bias, float softcap, float* rough,
                      int ld_rough) {
  const int r = blockIdx.x, c = threadIdx.x;
  float* row = rough + size_t(r) * ld_rough;
  const int* cand_i = reinterpret_cast<const int*>(row);
  pdl_wait();
  pdl_trigger();
  if (c >= cand_i[2 * kCandCap]) return;
  const int vid = cand_i[c];
  float z = row[kCandCap + c] + (add ? add[size_t(r) * ld_add + c] : 0.f) + (bias ? bias[vid] : 0.f);
  if (softcap > 0.f) z = softcap * tanhf(z / softcap);
  row[kCandCap + c] = z;
}

// One warp per row: the top k of the candidates by exact logit, high to low, the lowest index on ties.
// When G && P && G->temperature > 0 && k_out == 1, applies coupled Gumbel-Max sampling over the exact scored
// candidates with the same top_k/top_p/kSampleZMin filters and ops::sample_uniform(G->seed, pos, vid) noise as
// k_sample (ops/sampling/sampling.h), so probabilistic drafters couple directly to target verification while keeping
// the same CUDA graph for greedy and sampled requests.
// When prob_out or margin_out is non-null, records the top candidate's truncated softmax probability over all scored
// candidates and its logit margin above the runner-up (in Gumbel-perturbed logit space when sampling).
// One row (a warp): its outputs idx_out [k_out], val_out [k_out] (may be null), *prob_out and *margin_out (may be
// null), a sampled choice at position P->position + pos_add.  The kernel of one sequence's rows and the kernel of
// several sequences' rows both run this for a row.
__device__ __forceinline__ void draft_topk_row(float* row, int k_out, int* __restrict__ idx_out,
                                               float* __restrict__ val_out, float* __restrict__ prob_out,
                                               float* __restrict__ margin_out, const DevParams* P, int pos_add,
                                               const DevGen* G, int cap) {
  const int lane = threadIdx.x;
  int* cand_i = reinterpret_cast<int*>(row);
  const float* cand_v = row + cap;
  pdl_wait();
  pdl_trigger();
  const int count = cand_i[2 * cap];
  if (G && P && G->temperature > 0.f && k_out == 1 && cap == kCandCap) {  // MTP's sampled draft: the narrow layout
    __shared__ float s_z[kCandCap];
    const float T = G->temperature, invT = 1.f / T;
    float m1 = -INFINITY;
    for (int c = lane; c < count; c += 32) m1 = fmaxf(m1, cand_v[c]);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, s));
    int nc = 0;
    for (int c = lane; c < count; c += 32) {
      const float d = cand_v[c] - m1;
      const float z = isinf(invT) ? __fdiv_rn(d, T) : d * invT;
      s_z[c] = z;
      nc += (z > ops::kSampleZMin) ? 1 : 0;
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) nc += __shfl_xor_sync(0xffffffffu, nc, s);
    uint32_t thr = 0;
    const int k = G->top_k;
    if (k > 0 && k < nc) {
      uint32_t lo = 0, hi = 0xFFFFFFFFu;
      while (lo < hi) {
        const uint32_t mid = uint32_t((uint64_t(lo) + hi + 1) >> 1);
        int cnt = 0;
        for (int c = lane; c < count; c += 32) {
          const float z = s_z[c];
          cnt += (z > ops::kSampleZMin && ops::float_key(__float_as_uint(z)) >= mid) ? 1 : 0;
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, s);
        if (cnt >= k) lo = mid;
        else hi = mid - 1;
      }
      thr = lo;
    }
    if (G->top_p < 1.f) {
      float ms = 0.f;
      for (int c = lane; c < count; c += 32) {
        const float z = s_z[c];
        if (z > ops::kSampleZMin && ops::float_key(__float_as_uint(z)) >= thr) ms += __expf(z);
      }
      const float target = G->top_p * warp_sum(ms);
      uint32_t lo = thr, hi = 0xFFFFFFFFu;
      while (lo < hi) {
        const uint32_t mid = uint32_t((uint64_t(lo) + hi + 1) >> 1);
        float sm = 0.f;
        for (int c = lane; c < count; c += 32) {
          const float z = s_z[c];
          if (z > ops::kSampleZMin && ops::float_key(__float_as_uint(z)) >= mid) sm += __expf(z);
        }
        if (warp_sum(sm) >= target) lo = mid;
        else hi = mid - 1;
      }
      thr = lo;
    }
    const int64_t pos = int64_t(P->position) + pos_add;
    float best = -INFINITY;
    int bi = INT_MAX, bc = -1;
    for (int c = lane; c < count; c += 32) {
      const float z = s_z[c];
      if (!(z > ops::kSampleZMin) || ops::float_key(__float_as_uint(z)) < thr) continue;
      const int vid = cand_i[c];
      const float u = ops::sample_uniform(G->seed, pos, vid);
      const float gs = z - __logf(-__logf(u));
      if (score_better(gs, vid, best, bi)) best = gs, bi = vid, bc = c;
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best, s);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, s), oc = __shfl_xor_sync(0xffffffffu, bc, s);
      if (score_better(ov, oi, best, bi)) best = ov, bi = oi, bc = oc;
    }
    if (prob_out || margin_out) {
      const float s1 = __shfl_sync(0xffffffffu, best, 0);
      const int c1 = __shfl_sync(0xffffffffu, bc, 0);
      float zsum = 0.f, s2 = -INFINITY;
      for (int c = lane; c < count; c += 32) {
        const float z = s_z[c];
        if (!(z > ops::kSampleZMin) || ops::float_key(__float_as_uint(z)) < thr) continue;
        const float u = ops::sample_uniform(G->seed, pos, cand_i[c]);
        const float gs = z - __logf(-__logf(u));
        zsum += expf(gs - s1);
        if (c != c1 && gs > s2) s2 = gs;
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        zsum += __shfl_xor_sync(0xffffffffu, zsum, s);
        s2 = fmaxf(s2, __shfl_xor_sync(0xffffffffu, s2, s));
      }
      if (lane == 0) {
        if (prob_out) *prob_out = (c1 >= 0 && zsum > 0.f) ? (1.f / zsum) : 0.f;
        if (margin_out) *margin_out = (c1 >= 0) ? (isfinite(s2) ? fmaxf(0.f, s1 - s2) : 12.f) : 0.f;
      }
    }
    if (lane == 0) {
      idx_out[0] = bi == INT_MAX ? 0 : bi;
      if (val_out) val_out[0] = bc >= 0 ? cand_v[bc] : -INFINITY;
    }
    return;
  }
  if (count <= 256) {
    float lv[8];
    int li[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const int c = lane + 32 * m;
      li[m] = c < count ? cand_i[c] : -1;
      lv[m] = c < count ? cand_v[c] : -INFINITY;
    }
    if (prob_out || margin_out) {
      float m1 = -INFINITY;
      int i1 = INT_MAX, c1 = -1;
#pragma unroll
      for (int m = 0; m < 8; ++m)
        if (li[m] >= 0 && score_better(lv[m], li[m], m1, i1)) m1 = lv[m], i1 = li[m], c1 = lane + 32 * m;
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, m1, s);
        const int oi = __shfl_xor_sync(0xffffffffu, i1, s), oc = __shfl_xor_sync(0xffffffffu, c1, s);
        if (score_better(ov, oi, m1, i1)) m1 = ov, i1 = oi, c1 = oc;
      }
      m1 = __shfl_sync(0xffffffffu, m1, 0);
      c1 = __shfl_sync(0xffffffffu, c1, 0);
      float zsum = 0.f, m2 = -INFINITY;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const int c = lane + 32 * m;
        if (c < count) {
          zsum += expf(lv[m] - m1);
          if (c != c1 && lv[m] > m2) m2 = lv[m];
        }
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        zsum += __shfl_xor_sync(0xffffffffu, zsum, s);
        m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, s));
      }
      if (lane == 0) {
        if (prob_out) *prob_out = (count > 0 && zsum > 0.f) ? (1.f / zsum) : 0.f;
        if (margin_out) *margin_out = (count > 1 && isfinite(m2)) ? (m1 - m2) : 0.f;
      }
    }
    for (int o = 0; o < k_out; ++o) {
      float bv = -INFINITY;
      int bi = INT_MAX, bc = -1;
#pragma unroll
      for (int m = 0; m < 8; ++m)
        if (li[m] >= 0 && score_better(lv[m], li[m], bv, bi)) bv = lv[m], bi = li[m], bc = lane + 32 * m;
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, s);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, s), oc = __shfl_xor_sync(0xffffffffu, bc, s);
        if (score_better(ov, oi, bv, bi)) bv = ov, bi = oi, bc = oc;
      }
      const int win_c = __shfl_sync(0xffffffffu, bc, 0);
      if (lane == 0) {
        idx_out[o] = bi == INT_MAX ? 0 : bi;
        if (val_out) val_out[o] = bv;
      }
      if (win_c >= 0 && (win_c & 31) == lane) li[win_c >> 5] = -1;
    }
    return;
  }
  if (prob_out || margin_out) {
    float m1 = -INFINITY;
    int i1 = INT_MAX, c1 = -1;
    for (int c = lane; c < count; c += 32)
      if (score_better(cand_v[c], cand_i[c], m1, i1)) m1 = cand_v[c], i1 = cand_i[c], c1 = c;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, m1, s);
      const int oi = __shfl_xor_sync(0xffffffffu, i1, s), oc = __shfl_xor_sync(0xffffffffu, c1, s);
      if (score_better(ov, oi, m1, i1)) m1 = ov, i1 = oi, c1 = oc;
    }
    m1 = __shfl_sync(0xffffffffu, m1, 0);
    c1 = __shfl_sync(0xffffffffu, c1, 0);
    float zsum = 0.f, m2 = -INFINITY;
    for (int c = lane; c < count; c += 32) {
      const float v = cand_v[c];
      zsum += expf(v - m1);
      if (c != c1 && v > m2) m2 = v;
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      zsum += __shfl_xor_sync(0xffffffffu, zsum, s);
      m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, s));
    }
    if (lane == 0) {
      if (prob_out) *prob_out = (count > 0 && zsum > 0.f) ? (1.f / zsum) : 0.f;
      if (margin_out) *margin_out = (count > 1 && isfinite(m2)) ? (m1 - m2) : 0.f;
    }
  }
  for (int o = 0; o < k_out; ++o) {
    float bv = -INFINITY;
    int bi = INT_MAX, bc = -1;
    for (int c = lane; c < count; c += 32)
      if (cand_i[c] >= 0 && score_better(cand_v[c], cand_i[c], bv, bi)) bv = cand_v[c], bi = cand_i[c], bc = c;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, s);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, s), oc = __shfl_xor_sync(0xffffffffu, bc, s);
      if (score_better(ov, oi, bv, bi)) bv = ov, bi = oi, bc = oc;
    }
    if (lane == 0) {
      idx_out[o] = bi == INT_MAX ? 0 : bi;
      if (val_out) val_out[o] = bv;
      if (bc >= 0) cand_i[bc] = -1;  // taken
    }
    __syncwarp();
  }
}

__global__ void k_draft_topk(float* rough, int ld_rough, int k_out, int* __restrict__ idx_out,
                             float* __restrict__ val_out, float* __restrict__ prob_out,
                             float* __restrict__ margin_out, const DevParams* P, int pos_add, const DevGen* G, int cap) {
  const int r = blockIdx.x;
  draft_topk_row(rough + size_t(r) * ld_rough, k_out, idx_out + size_t(r) * k_out,
                 val_out ? val_out + size_t(r) * k_out : nullptr, prob_out ? prob_out + r : nullptr,
                 margin_out ? margin_out + r : nullptr, P, pos_add + r, G, cap);
}

// Row blockIdx.x is sequence seqs.e[blockIdx.x]'s: its one best candidate, chosen with the sequence's own position
// and sampling parameters, its confidence and margin into the sequence's own.
__global__ void k_draft_topk_seqs(float* __restrict__ rough, int ld_rough, DSparkSeqs seqs, int pos_add, int at,
                                  int* __restrict__ idx_out) {
  const int r = blockIdx.x;
  const DSparkSeq& q = seqs.e[r];
  draft_topk_row(rough + size_t(r) * ld_rough, 1, idx_out + r, nullptr, q.prob ? q.prob + at : nullptr,
                 q.margin ? q.margin + at : nullptr, q.P, pos_add, q.G, kCandCap);
}

// Row blockIdx.x is sequence t.e[blockIdx.x]'s: its k_out best candidates and their scores into the sequence's own,
// the best one's probability and margin into its own (k_draft_topk's row, each output where its sequence keeps it).
__global__ void k_draft_pick_seqs(float* rough, int ld_rough, const __grid_constant__ PickSeqs t, int k_out) {
  const PickSeq& q = t.e[blockIdx.x];
  draft_topk_row(rough + size_t(blockIdx.x) * ld_rough, k_out, q.idx, q.val, q.prob, q.margin, nullptr, 0, nullptr,
                 kCandCap);
}

// The most candidates one warp's k_draft_topk takes (k passes over the candidates); past it k_draft_sort_topk.
constexpr int kWarpTopkMax = 64;
static_assert(kDraftSeqsTopk <= kWarpTopkMax, "draft_pick_rough_seqs: a warp's top k");

// k_draft_topk for many candidates (a wide walk's): one block of kPickThreads a row sorts its candidates (at most
// kSortMax) best first (block_sort_best_first) and writes the first k_out; prob_out and margin_out as k_draft_topk
// gives them.
constexpr int kSortMax = 2 * kPickThreads;
__global__ void __launch_bounds__(kPickThreads) k_draft_sort_topk(float* rough, int ld_rough, int k_out,
                                                                  int* __restrict__ idx_out, float* __restrict__ val_out,
                                                                  float* __restrict__ prob_out,
                                                                  float* __restrict__ margin_out, int cap) {
  __shared__ float sv[kSortMax];
  __shared__ int si[kSortMax];
  const int r = blockIdx.x, tid = threadIdx.x;
  float* row = rough + size_t(r) * ld_rough;
  const int* cand_i = reinterpret_cast<const int*>(row);
  const float* cand_v = row + cap;
  pdl_wait();
  pdl_trigger();
  const int count = min(cand_i[2 * cap], kSortMax);
  int n = 1;
  while (n < count) n <<= 1;
  for (int i = tid; i < n; i += blockDim.x) {
    sv[i] = i < count ? cand_v[i] : -INFINITY;
    si[i] = i < count ? cand_i[i] : INT_MAX;
  }
  __syncthreads();
  block_sort_best_first(sv, si, n);
  for (int o = tid; o < k_out; o += blockDim.x) {
    idx_out[size_t(r) * k_out + o] = o < count ? si[o] : 0;
    if (val_out) val_out[size_t(r) * k_out + o] = o < count ? sv[o] : -INFINITY;
  }
  if (prob_out) {
    float z = 0.f;
    for (int i = tid; i < count; i += blockDim.x) z += expf(sv[i] - sv[0]);
    z = block_sum(z);
    if (tid == 0) prob_out[r] = (count > 0 && z > 0.f) ? 1.f / z : 0.f;
  }
  if (margin_out && tid == 0) margin_out[r] = count > 1 && isfinite(sv[1]) ? sv[0] - sv[1] : 0.f;
}

// k_sign_rough_lut on R rows: T tiles of vocabulary rows a block, TILE_G2 pairs of scales a table.
template <int R, int T, int TILE_G2, bool ACCUM_BIAS>
void launch_sign_rough(const float* x, int ldx, const SignHead& h, const float* bias, int N, int K, float* y, int ldy,
                       const Launch& L) {
  const int grid = ceil_div(N, T * kSign1Rows);
  launch_dependent(k_sign_rough_lut<R, T, TILE_G2, ACCUM_BIAS>, dim3(grid), dim3(kSign1Rows), L, x, ldx, h.bits,
                   h.scales, bias, N, K, y, ldy);
}

// Rough scores of rows four at a time, a launch of k_sign_rough_lut each: one row's with TILE_1 pairs of scales a
// table (the launch a sequence's step has alone), 2..4 rows' with TILE_R, tables that fit R rows' in a block's shared
// memory.  A row's sums do not depend on how K is cut into tables (a pair of scales at a time, in order) or on the
// rows beside it: a row alone's bits.  ACCUM_BIAS: added to y with the bias.
template <bool ACCUM_BIAS, int TILE_1, int TILE_R>
void sign_rough_rows(const float* x, int ldx, const SignHead& h, const float* bias, int N, int K, float* y, int ldy,
                     int rows, const Launch& L) {
  for (int r0 = 0; r0 < rows;) {  // 4 rows a launch
    const int chunk = std::min(rows - r0, 4);
    const float* xr = x + size_t(r0) * ldx;
    float* yr = y + size_t(r0) * ldy;
    if (chunk == 1) launch_sign_rough<1, kSignTiles1, TILE_1, ACCUM_BIAS>(xr, ldx, h, bias, N, K, yr, ldy, L);
    else if (chunk == 2) launch_sign_rough<2, kSignTilesR, TILE_R, ACCUM_BIAS>(xr, ldx, h, bias, N, K, yr, ldy, L);
    else if (chunk == 3) launch_sign_rough<3, kSignTilesR, TILE_R, ACCUM_BIAS>(xr, ldx, h, bias, N, K, yr, ldy, L);
    else launch_sign_rough<4, kSignTilesR, TILE_R, ACCUM_BIAS>(xr, ldx, h, bias, N, K, yr, ldy, L);
    r0 += chunk;
  }
}
}  // namespace

size_t sign_head_bytes(int N, int K) {
  const size_t rows = size_t(N + 255) / 256 * 256;  // whole tiles
  return rows * K / 8 + rows * (K / kSignGroup) * sizeof(bf16);
}

void make_sign_head(const bf16* W, int N, int K, SignHead* h, cudaStream_t st) {
  k_sign_encode<<<N, 128, 0, st>>>(W, K, h->bits, h->scales);
}

void make_sign_head_rows(const float* W, int n0, int n, int K, SignHead* h, cudaStream_t st) {
  k_sign_encode_f32<<<n, 128, 0, st>>>(W, K, n0, h->bits, h->scales);
}

void gemm_sign_rough(const float* x, int ldx, const SignHead& h, int N, int K, float* y, int ldy, int rows,
                     const Launch& L, bool exact_1row) {
  const bool fits_1row = K % 128 == 0;
  if (fits_1row && rows >= 1 && (rows == 1 || exact_1row)) {
    sign_rough_rows<false, 10, 4>(x, ldx, h, nullptr, N, K, y, ldy, rows, L);
    return;
  }
  gemm_sign_rough_rows(x, ldx, h, N, K, y, ldy, rows, L);
}

void gemm_sign_rough_rows(const float* x, int ldx, const SignHead& h, int N, int K, float* y, int ldy, int rows,
                          const Launch& L) {
  bf16* xh = scratch(L).plane(0, rows, K, "a 1-bit draft head GEMM");  // the rows in bf16: the high plane's
  rows_to_bf16(x, ldx, rows, K, xh, L.st);
  // 64 columns a block: each warp reuses its activations for 64 columns (8 tiles of 8; one tile: 15 rows took 2.6x
  // longer), or for 2..8 rows 4 tiles of 16
  const dim3 grid(ceil_div(N, 64));
  if (rows <= 8)
    launch_dependent(k_gemm_sign_cols<4, 4>, grid, dim3(128), L, xh, K, h.bits, h.scales, N, K, y, ldy, rows);
  else
    launch_dependent(k_gemm_sign_cols2<4, 4>, grid, dim3(128), L, xh, K, h.bits, h.scales, N, K, y, ldy, rows);
}

void gemm_sign_rough_add(const float* x, int ldx, const SignHead& h, const float* bias, int N, int K, float* y,
                         int ldy, int rows, const Launch& L) {
  if (N <= 0 || K <= 0 || rows <= 0) return;
  if (K % 128 != 0) throw std::invalid_argument("gemm_sign_rough_add: K must be a multiple of 128");
  if (K <= 256) sign_rough_rows<true, 2, 2>(x, ldx, h, bias, N, K, y, ldy, rows, L);
  else sign_rough_rows<true, 10, 4>(x, ldx, h, bias, N, K, y, ldy, rows, L);
}

int draft_select_rows(const Launch& L, int V, int rows) {
  if (V < 16384 || !L.scratch || !L.scratch->q8) return rows;
  const size_t fit = L.scratch->q8_round_cap / kSelPartRowBytes;
  return fit == 0 || fit >= size_t(rows) ? rows : int(fit);
}

void draft_select_cands(float* rough, int ld, int V, int rows, const Launch& L, int want, int cap) {
  static_assert(2 * kCandCap + 1 <= kDraftPickFloats, "a row's candidates fit where its rough scores were");
  if (rows <= 0 || V <= 0) return;
  if (2 * cap + 1 > ld || cap > kSortMax) throw std::runtime_error("draft_select_cands: candidates past the rows' room");
  launch_draft_select(rough, ld, V, rows, L, want, cap);
}

void draft_score_bf16(const float* x, int ldx, const bf16* W, const float* bias, int K, int rows, float* rough, int ld,
                      bool accumulate, float softcap, cudaStream_t st, int cap, const Launch* L) {
  if (rows <= 0) return;
  const dim3 grid(rows, cap / 8);
  const bool fast_aligned = (K & 7) == 0 && (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(W) & 15u) == 0 &&
                            (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  if (!accumulate && !bias && softcap <= 0.f && fast_aligned) {
    if (L) launch_dependent(k_draft_score, grid, dim3(256), *L, rough, ld, W, K, x, ldx, cap);
    else k_draft_score<<<grid, 256, 0, st>>>(rough, ld, W, K, x, ldx, cap);
  } else {
    if (L) launch_dependent(k_draft_score_gen, grid, dim3(256), *L, rough, ld, W, bias, K, x, ldx, accumulate, softcap, cap);
    else k_draft_score_gen<<<grid, 256, 0, st>>>(rough, ld, W, bias, K, x, ldx, accumulate, softcap, cap);
  }
}

void draft_combine_cands(const float* add, int ld_add, const float* bias, float softcap, int rows, float* rough, int ld,
                         cudaStream_t st, const Launch* L) {
  if (rows <= 0) return;
  if (L) launch_dependent(k_draft_combine_cands, dim3(rows), dim3(kCandCap), *L, add, ld_add, bias, softcap, rough, ld);
  else k_draft_combine_cands<<<rows, kCandCap, 0, st>>>(add, ld_add, bias, softcap, rough, ld);
}

void draft_pick_topk(float* rough, int ld, int rows, int k, int* idx, float* val, cudaStream_t st, float* prob,
                     float* margin, const DevParams* P, int pos_add, const DevGen* G, int cap, const Launch* L) {
  if (rows <= 0 || k <= 0) return;
  if (k <= kWarpTopkMax) {
    if (L) launch_dependent(k_draft_topk, dim3(rows), dim3(32), *L, rough, ld, k, idx, val, prob, margin, P, pos_add, G, cap);
    else k_draft_topk<<<rows, 32, 0, st>>>(rough, ld, k, idx, val, prob, margin, P, pos_add, G, cap);
  } else {
    if (L) launch_dependent(k_draft_sort_topk, dim3(rows), dim3(kPickThreads), *L, rough, ld, k, idx, val, prob, margin, cap);
    else k_draft_sort_topk<<<rows, kPickThreads, 0, st>>>(rough, ld, k, idx, val, prob, margin, cap);
  }
}

void draft_pick_topk_seqs(float* rough, int ld, int rows, const DSparkSeqs& seqs, int pos_add, int at, int* idx,
                          cudaStream_t st) {
  if (rows <= 0) return;
  if (rows > kDraftGroupSeqs)
    throw std::invalid_argument("draft_pick_topk_seqs: " + std::to_string(kDraftGroupSeqs) +
                                " sequences a launch at most");
  k_draft_topk_seqs<<<rows, 32, 0, st>>>(rough, ld, seqs, pos_add, at, idx);
}

namespace {

// The layout of a pick of k candidates: kCandCap up to kDraftCands, else 2 k as far as the rows' room allows.
int draft_pick_cap(int k, int ld) {
  if (k <= kDraftCands) return kCandCap;
  const int cap = std::min({2 * k, (ld - 1) / 2, kSortMax});
  if (k > cap) throw std::runtime_error("draft pick: more candidates than the rows hold");
  return cap;
}

}  // namespace

void draft_pick(const float* x, int ldx, const SignHead& h, const bf16* W, int V, int K, int rows, int k, int* idx,
                float* val, float* rough, const Launch& L, bool exact_1row, float* prob, float* margin) {
  const int ld = std::max(V, kDraftPickFloats), cap = draft_pick_cap(k, ld);
  gemm_sign_rough(x, ldx, h, V, K, rough, ld, rows, L, exact_1row);
  draft_select_cands(rough, ld, V, rows, L, std::max(k, kDraftCands), cap);
  draft_score_bf16(x, ldx, W, nullptr, K, rows, rough, ld, false, 0.f, L.st, cap, &L);
  draft_pick_topk(rough, ld, rows, k, idx, val, L.st, prob, margin, nullptr, 0, nullptr, cap, &L);
}

void draft_pick_rough(const float* x, int ldx, const bf16* W, int V, int K, int rows, int want, int k, int* idx,
                      float* val, float* rough, const Launch& L, float* prob, float* margin) {
  const int ld = std::max(V, kDraftPickFloats);
  if (want > kDraftCands || k > want) throw std::runtime_error("draft pick: more candidates than the rough pick takes");
  draft_select_cands(rough, ld, V, rows, L, want, kCandCap);
  draft_score_bf16(x, ldx, W, nullptr, K, rows, rough, ld, false, 0.f, L.st, kCandCap, &L);
  draft_pick_topk(rough, ld, rows, k, idx, val, L.st, prob, margin, nullptr, 0, nullptr, kCandCap, &L);
}

void draft_pick_rough_seqs(const PickSeq* seqs, int n, const float* x, int ldx, const bf16* W, int V, int K, int want,
                           int k, float* rough, const Launch& L) {
  if (n < 1) return;
  if (n > kRoundSeqs)
    throw std::invalid_argument("draft_pick_rough_seqs: " + std::to_string(kRoundSeqs) + " sequences a launch at most");
  if (want > kDraftCands || k > want || k > kDraftSeqsTopk)
    throw std::invalid_argument("draft_pick_rough_seqs: more candidates than the rough pick of a warp's top k takes");
  const int ld = std::max(V, kDraftPickFloats);
  // (the selector that scans a row spread over the GPU takes the rows whose pools the launch's scratch holds)
  for (int r0 = 0, take = draft_select_rows(L, V, n); r0 < n; r0 += take)
    draft_select_cands(rough + size_t(r0) * ld, ld, V, std::min(take, n - r0), L, want, kCandCap);
  draft_score_bf16(x, ldx, W, nullptr, K, n, rough, ld, false, 0.f, L.st, kCandCap, &L);
  PickSeqs t{};
  std::copy(seqs, seqs + n, t.e);
  launch_dependent(k_draft_pick_seqs, dim3(n), dim3(32), L, rough, ld, t, k);
}

void draft_pick_blocks(const float* x, int ldx, const SignHead& h, const BlockMat& W, int V, int K, int rows, int k,
                       int* idx, float* val, float* rough, const Launch& L, bool exact_1row, float* prob,
                       float* margin) {
  const int ld = std::max(V, kDraftPickFloats), cap = draft_pick_cap(k, ld);
  gemm_sign_rough(x, ldx, h, V, K, rough, ld, rows, L, exact_1row);
  draft_select_cands(rough, ld, V, rows, L, std::max(k, kDraftCands), cap);
  // Every row's candidates from the packed rows at once (a row's candidates decoded to float32 first, a row at a
  // time, were 7 launch pairs and 141 us a DFlash2 round on the 27B; the same values, in the same order).
  int* cand = reinterpret_cast<int*>(rough);
  dots_blocks(W, K, cand, cand + 2 * cap, rough + cap, size_t(ld), cap, x, ldx, rows, L.st, &L);
  draft_pick_topk(rough, ld, rows, k, idx, val, L.st, prob, margin, nullptr, 0, nullptr, cap, &L);
}

// ---- an NVFP4 head's rows ---------------------------------------------------------------------------------------
namespace {

// The 16 values of group g of row n of an NVFP4 matrix [..][K] (Q two e2m1 codes a byte, the low nibble first; S an
// e4m3 scale a group) as float32: e2m1 x e4m3 is exact in float32 (2 and 4 significant bits), times the row scale rs
// rounded once.  The embedding of the rows (k_embed_fp4) and the candidates' dots (k_dots_fp4) both read them so.
__device__ __forceinline__ void fp4_group_values(const uint8_t* __restrict__ Q, const uint8_t* __restrict__ S, float rs,
                                                 size_t n, int K, int g, float* v) {
  const uint2 codes = *reinterpret_cast<const uint2*>(Q + n * size_t(K / 2) + size_t(g) * 8);
  const float sc = e4m3_to_float(S[n * size_t(K / 16) + size_t(g)]);
  uint32_t b[8];
  fp4x8_to_bf16(codes.x, b);
  fp4x8_to_bf16(codes.y, b + 4);
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b[p]));
    v[2 * p] = __fmul_rn(__fmul_rn(f.x, sc), rs);
    v[2 * p + 1] = __fmul_rn(__fmul_rn(f.y, sc), rs);
  }
}

// x[r] = W[tokens[r]], the values as fp4_group_values gives them.  A thread per 16 values.
__global__ void k_embed_fp4(const int* tokens, const uint8_t* __restrict__ Q, const uint8_t* __restrict__ S,
                            const float* __restrict__ RS, int K, float* x, int rows) {
  pdl_trigger();
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int groups = K / 16;
  if (i >= size_t(rows) * groups) return;
  pdl_wait();  // the tokens come from the kernel before
  const int r = int(i / groups), g = int(i % groups);
  const size_t n = size_t(tokens[r]);
  float v[16];
  fp4_group_values(Q, S, RS[n], n, K, g, v);
  float* out = x + size_t(r) * K + size_t(g) * 16;
#pragma unroll
  for (int e = 0; e < 16; ++e) out[e] = v[e];
}

// out[r ld + c] = W[idx[r ld + c]] . x[r] for c < count[r ld] (idx and count at the same row stride ld as out, in
// elements): a warp a dot, lane l the 16-value groups l, l + 32, .. of K, each group's 16 FMAs in order, then a fixed
// tree across the warp.  grid (rows, cap / kDotsFp4Warps); block 32 kDotsFp4Warps: warp w of block y the dot
// kDotsFp4Warps y + w.  V4: x read 4 floats at a time (the same values, the same order).
constexpr int kDotsFp4Warps = 4;
template <bool V4>
__global__ void __launch_bounds__(32 * kDotsFp4Warps)
    k_dots_fp4(const uint8_t* __restrict__ Q, const uint8_t* __restrict__ S, const float* __restrict__ RS, int K,
               const int* idx, const int* count, float* out, size_t ld, const float* x, int ldx) {
  pdl_trigger();
  pdl_wait();  // the indices and x come from the kernels before
  const int r = blockIdx.x, lane = threadIdx.x & 31, c = blockIdx.y * kDotsFp4Warps + (threadIdx.x >> 5);
  if (c >= count[size_t(r) * ld]) return;
  const size_t n = size_t(idx[size_t(r) * ld + c]);
  const float rs = RS[n];
  const float* xr = x + size_t(r) * ldx;
  const int groups = K / 16;
  float s = 0.f;
  for (int g = lane; g < groups; g += 32) {
    float v[16];
    fp4_group_values(Q, S, rs, n, K, g, v);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float4 b;
      if constexpr (V4) {
        b = reinterpret_cast<const float4*>(xr)[4 * g + e];
      } else {
        const float* p = xr + 16 * g + 4 * e;
        b = make_float4(p[0], p[1], p[2], p[3]);
      }
      s = __fmaf_rn(v[4 * e], b.x, s);
      s = __fmaf_rn(v[4 * e + 1], b.y, s);
      s = __fmaf_rn(v[4 * e + 2], b.z, s);
      s = __fmaf_rn(v[4 * e + 3], b.w, s);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) out[size_t(r) * ld + c] = s;
}

}  // namespace

void embed_fp4(const int* tokens, const uint8_t* Q, const uint8_t* S, const float* RS, int K, float* x, int rows,
               cudaStream_t st) {
  if (rows <= 0) return;
  if (K <= 0 || K % 16) throw std::invalid_argument("embed_fp4: K must be a positive multiple of 16");
  k_embed_fp4<<<ceil_div(rows * (K / 16), 256), 256, 0, st>>>(tokens, Q, S, RS, K, x, rows);
}

void dots_fp4(const uint8_t* Q, const uint8_t* S, const float* RS, int K, const int* idx, const int* count, float* out,
              size_t ld, int cap, const float* x, int ldx, int rows, cudaStream_t st, const Launch* L) {
  if (rows <= 0 || cap <= 0) return;
  if (K <= 0 || K % 16) throw std::invalid_argument("dots_fp4: K must be a positive multiple of 16");
  const dim3 grid(rows, ceil_div(cap, kDotsFp4Warps)), block(32 * kDotsFp4Warps);
  const bool v4 = ldx % 4 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0;
  if (v4 && L) launch_dependent(k_dots_fp4<true>, grid, block, *L, Q, S, RS, K, idx, count, out, ld, x, ldx);
  else if (v4) k_dots_fp4<true><<<grid, block, 0, st>>>(Q, S, RS, K, idx, count, out, ld, x, ldx);
  else if (L) launch_dependent(k_dots_fp4<false>, grid, block, *L, Q, S, RS, K, idx, count, out, ld, x, ldx);
  else k_dots_fp4<false><<<grid, block, 0, st>>>(Q, S, RS, K, idx, count, out, ld, x, ldx);
}

void draft_pick_fp4(const float* x, int ldx, const SignHead& h, const uint8_t* Q, const uint8_t* S, const float* RS,
                    int V, int K, int rows, int k, int* idx, float* val, float* rough, const Launch& L,
                    bool exact_1row, float* prob, float* margin) {
  const int ld = std::max(V, kDraftPickFloats), cap = draft_pick_cap(k, ld);
  gemm_sign_rough(x, ldx, h, V, K, rough, ld, rows, L, exact_1row);
  draft_select_cands(rough, ld, V, rows, L, std::max(k, kDraftCands), cap);
  // Every row's candidates from the packed rows at once, as draft_pick_blocks scores a packed GGML head's.
  int* cand = reinterpret_cast<int*>(rough);
  dots_fp4(Q, S, RS, K, cand, cand + 2 * cap, rough + cap, size_t(ld), cap, x, ldx, rows, L.st, &L);
  draft_pick_topk(rough, ld, rows, k, idx, val, L.st, prob, margin, nullptr, 0, nullptr, cap, &L);
}

namespace {

__global__ void k_cluster_candidates(const int* clusters, int top_k, const int* order, int per, int* cand) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < top_k * per) cand[i] = order[size_t(clusters[i / per]) * per + i % per];
}

// a warp a row: lane-strided products in ascending k, then the xor tree
__global__ void k_gather_logits(const bf16* W, int H, const int* rows, int n, const float* x, float* out) {
  const int r = int((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
  if (r >= n) return;
  const bf16* w = W + size_t(rows[r]) * H;
  float acc = 0.f;
  for (int k = lane; k < H; k += 32) acc = __fmaf_rn(__bfloat162float(w[k]), x[k], acc);
  acc = warp_sum(acc);
  if (lane == 0) out[r] = acc;
}

__global__ void k_map_ids(const int* pos, const int* ids, int n, int* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = ids[pos[i]];
}

}  // namespace

void cluster_candidates(const int* clusters, int top_k, const int* order, int per, int* cand, cudaStream_t st) {
  const int n = top_k * per;
  if (n > 0) k_cluster_candidates<<<(n + 255) / 256, 256, 0, st>>>(clusters, top_k, order, per, cand);
}

void gather_logits(const bf16* W, int H, const int* rows, int n, const float* x, float* out, cudaStream_t st) {
  if (n > 0) k_gather_logits<<<(n + 7) / 8, 256, 0, st>>>(W, H, rows, n, x, out);
}

void map_ids(const int* pos, const int* ids, int n, int* out, cudaStream_t st) {
  if (n > 0) k_map_ids<<<(n + 255) / 256, 256, 0, st>>>(pos, ids, n, out);
}

}  // namespace flyx::cuda
