// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A Q8_0 head held as high and low planes of its codes (launchers/head_planes.cuh), its kernels, and the greedy
// choice that screens it.
//
// The layout.  A row's K / 32 groups of 32 codes are the eight words c0 .. c7 a group (four codes a word, in order);
// each quad q of them (c[4q] .. c[4q + 3]) becomes three high words and a low word:
//   h[3q + i] = (c[4q + i] & 0xFC..) | ((c[4q + 3] >> (2 + 2i)) & 0x03..)    i = 0, 1, 2
//   l[q]      = sum over i = 0 .. 3 of (c[4q + i] & 0x03..) << 2i
// so the high words hold every code's top six bits (those of c[4q + 3] in their low bits) and the low words every
// code's low two.  In a row of `units` groups, group u's high words h0 .. h3 are bytes 16 u .. 16 u + 15, h4 and h5
// bytes 16 units + 8 u .. + 7 and its low words bytes 24 units + 8 u .. + 7: the first three quarters of the row are
// its high plane, the last its low plane.  The scales stay a plane of their own, as blocks_pack leaves them.
//
// Exact sums.  A byte's code is c = 4 h + l with h = c >> 2 (arithmetic) in -32 .. 31 and l = c & 3 in 0 .. 3.  The
// high words with their low bits cleared are the bytes 4 h: dp4a of them with a group's 8-bit inputs x is 4 S
// exactly, S = sum h x, and the group's sum s = sum c x = 4 S + sum l x lies in [4 S + 3 N, 4 S + 3 P], N the sum of
// the group's negative inputs and P of its positive ones (each end a sum of codes in -128 .. 127 times x, below 2^22
// in magnitude as s is).  Both planes give the codes back, and every kernel here adds the exact s of each group as the
// kernel it stands for does on the file's layout, in its order: the round kernels' (k_round_blocks_q8: lane l of a
// warp the groups l, l + 32, .., acc = fmaf(s, dx f, acc) from 0, the lanes added by the tree xor 1, 2, 4, 8, 16;
// k_round_blocks_mma the same streams and tree on the tensor cores, for rounds of more rows, and k_round_blocks_split
// a wide round's part of more), the pass kernels'
// (k_gemm_blocks_q8: a chain in K's order a run of the shape's runs), the embedding's and the candidates' dots
// (k_embed_blocks, k_dots_blocks: the weight d c as float32, fmaf(d, c, 0)).  So they give those kernels' bits.
//
// The screen.  A round's logit is such a chain of fmaf(s_u, c_u, acc), c_u = dx_u f_u, and float additions.  Rounded
// to nearest, fmaf(s, c, a) does not decrease as a grows; as s grows it does not decrease where c >= 0 and does not
// increase where c < 0; a sum does not decrease as either term grows.  So the same chain with each s_u at the end of
// its interval below (where c_u >= 0; above where c_u < 0) gives lo <= the logit, and with the ends swapped
// hi >= the logit, as long as nothing overflows to an infinity (inf - inf would break the order): every head scale
// finite (head_planes_pack's caller checks them: HeadBlock::screen) and every |dx_u| <= 2^56, so |c_u s_u| < 2^94
// and K / 32 of them stay far below 2^127.  A row with a larger or non-finite dx_u is screened as if every token were
// a candidate.  With T the largest lo of the row, the argmax token v* has hi(v*) >= logit(v*) >= the logit of the
// token of that lo >= T, as has every token whose logit equals logit(v*): the tokens with hi >= T are the candidates,
// and the largest exact logit among them, the lowest token of equal ones, is argmax_rows' choice over every logit.
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gemm_blocks_round_impl.cuh"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/head_planes.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"

namespace flyx::cuda {

namespace {

constexpr uint32_t kHighBits = 0xFCFCFCFCu, kLowBits = 0x03030303u;
constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr float kDxMost = 0x1p56f;  // the largest input scale a screened row has

// Group u's planes in a row of `units` groups: the high words, then the low words.
struct High {
  uint4 a;  // h0 .. h3
  uint2 b;  // h4, h5
};
__device__ __forceinline__ High high_plane(const uint8_t* row, int units, int u) {
  return {ldg_stream(row + 16 * u), ldg_stream2(row + 16 * units + 8 * u)};
}
__device__ __forceinline__ uint2 low_plane(const uint8_t* row, int units, int u) {
  return ldg_stream2(row + 24 * units + 8 * u);
}
// Group u's planes in the L2 cache, ahead of the loads that wait on nothing (a launch's first weights).
__device__ __forceinline__ void prefetch_group(const uint8_t* row, int units, int u, bool low) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(row + 16 * u));
  asm volatile("prefetch.global.L2 [%0];" ::"l"(row + 16 * units + 8 * u));
  if (low) asm volatile("prefetch.global.L2 [%0];" ::"l"(row + 24 * units + 8 * u));
}
// The bytes 4 (c >> 2) of a group's 32 codes: eight words, in the codes' order.
__device__ __forceinline__ void high_words(const High& p, uint32_t* w) {
  const uint32_t h[6] = {p.a.x, p.a.y, p.a.z, p.a.w, p.b.x, p.b.y};
#pragma unroll
  for (int q = 0; q < 2; ++q) {
#pragma unroll
    for (int i = 0; i < 3; ++i) w[4 * q + i] = h[3 * q + i] & kHighBits;
    w[4 * q + 3] = (h[3 * q] & kLowBits) << 2 | (h[3 * q + 1] & kLowBits) << 4 | (h[3 * q + 2] & kLowBits) << 6;
  }
}
// The codes.
__device__ __forceinline__ void code_words(const High& p, uint2 low, uint32_t* w) {
  high_words(p, w);
  const uint32_t l[2] = {low.x, low.y};
#pragma unroll
  for (int q = 0; q < 2; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) w[4 * q + i] |= (l[q] >> (2 * i)) & kLowBits;
}
// The bits of 1.5 2^23 plus a group's sum of products of its eight words of codes with its 32 inputs (round_q8_at's
// two halves, or a pass's 32 bytes in order).
__device__ __forceinline__ int magic_sum(const uint32_t* w, uint4 x0, uint4 x1) {
  int s = kMagicBits;
  s = __dp4a(int(w[0]), int(x0.x), s);
  s = __dp4a(int(w[1]), int(x0.y), s);
  s = __dp4a(int(w[2]), int(x0.z), s);
  s = __dp4a(int(w[3]), int(x0.w), s);
  s = __dp4a(int(w[4]), int(x1.x), s);
  s = __dp4a(int(w[5]), int(x1.y), s);
  s = __dp4a(int(w[6]), int(x1.z), s);
  s = __dp4a(int(w[7]), int(x1.w), s);
  return s;
}
__device__ __forceinline__ float sum_of(int magic) { return __int_as_float(magic) - kMagic; }
__device__ __forceinline__ float tree_sum(float v) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// A round row's 32 inputs of group u (round_q8_at's two halves).
__device__ __forceinline__ void round_inputs(const int8_t* ar, int units, int u, uint4& x0, uint4& x1) {
  x0 = *reinterpret_cast<const uint4*>(ar + round_q8_at(u, units, 0));
  x1 = *reinterpret_cast<const uint4*>(ar + round_q8_at(u, units, 1));
}

// A lane's groups go two at a time (u and u + 32): both columns' planes asked for before the sums of the first.
constexpr int kAhead = 2;

// ---- the round kernels' sums --------------------------------------------------------------------------------------
// Columns of W [N][K] held as planes, C a warp at a time, for up to R rows staged as a round's (A [rows][K] where
// round_q8_at puts them, dA [rows][K / 32]): y [rows][ldy] (+)= what k_round_blocks_q8 writes.
// G (a screened round's request, head_screen_pick): nothing where the screen chose (screens(G)).
template <int R, int C>
__global__ void __launch_bounds__(kThreads)
    k_planes_round(const uint8_t* __restrict__ W, const uint16_t* __restrict__ D, int N, int K,
                   const int8_t* __restrict__ A, const float* __restrict__ dA, int rows, float* y, int ldy,
                   int accumulate, const DevGen* G) {
  pdl_trigger();
  if (G && screens(G)) {
    pdl_wait();  // ending after the kernel before, as every kernel of the chain does: its end says theirs
    return;
  }
  const int lane = threadIdx.x & 31, units = K / 32, turns = (N + C - 1) / C, warps = gridDim.x * kWarps;
  const int first = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (first < turns)  // the warp's first weights, on their way while the kernel before ends
#pragma unroll
    for (int c = 0; c < C; ++c)
      for (int u = lane; u < min(units, 32 * kAhead); u += 32)
        prefetch_group(W + size_t(min(first * C + c, N - 1)) * units * 32, units, u, true);
  pdl_wait();  // the rows come from the kernel before
  for (int t = first; t < turns; t += warps) {
    const int n0 = t * C;
    const uint8_t* wc[C];
    const uint16_t* dc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int n = min(n0 + c, N - 1);  // a column past N reads the last one's bytes and writes nothing
      wc[c] = W + size_t(n) * units * 32;
      dc[c] = D + size_t(n) * units;
    }
    float acc[R][C];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int c = 0; c < C; ++c) acc[r][c] = 0.f;
    for (int u0 = 0; u0 < units; u0 += 32 * kAhead) {
      High h[kAhead][C];
      uint2 l[kAhead][C];
      float f[kAhead][C];
#pragma unroll
      for (int j = 0; j < kAhead; ++j) {
        const int u = min(u0 + 32 * j + lane, units - 1);  // a group past the row: loaded, not added
#pragma unroll
        for (int c = 0; c < C; ++c) {
          h[j][c] = high_plane(wc[c], units, u);
          l[j][c] = low_plane(wc[c], units, u);
          f[j][c] = scale_at(dc[c], u);
        }
      }
#pragma unroll
      for (int j = 0; j < kAhead; ++j) {
        const int u = u0 + 32 * j + lane;
        if (u < units) {
          uint32_t w[C][8];
#pragma unroll
          for (int c = 0; c < C; ++c) code_words(h[j][c], l[j][c], w[c]);
#pragma unroll
          for (int r = 0; r < R; ++r) {
            if (r >= rows) break;
            uint4 x0, x1;
            round_inputs(A + size_t(r) * K, units, u, x0, x1);
            const float dx = dA[size_t(r) * units + u];
#pragma unroll
            for (int c = 0; c < C; ++c) acc[r][c] = fmaf(sum_of(magic_sum(w[c], x0, x1)), dx * f[j][c], acc[r][c]);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r >= rows) break;
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float v = tree_sum(acc[r][c]);
        if (lane == (r * C + c) % 32 && n0 + c < N) {
          float* dst = y + size_t(r) * ldy + n0 + c;
          *dst = accumulate ? *dst + v : v;
        }
      }
    }
  }
}

// ---- rounds of more rows on the tensor cores ----------------------------------------------------------------------
// k_round_blocks_mma's sums of 16 rows on the planes (K a multiple of 64): its rows in shared memory, its streams (warp
// wi of a tile of 8 columns the streams 8 wi .. 8 wi + 7: the groups s = 0 .. 7 of each span's u0 = 32 j + 8 wi on)
// and its tree (MmaSmem), each group's sum exact, so its bits.  A quad (column g) loads the planes of its 8 groups
// whole sectors at a time, 16 bytes a lane a load: lane t the high words h0 .. h3 of groups t and 4 + t, and h4 h5 and
// the low words of the pair pair_of_lane(t) (groups 2 p, 2 p + 1), so that no lane holds both parts of a group; four
// shuffles a group then give each lane the high words and the low word of the half of the group (codes 16 half ..
// 16 half + 15) its codes 8 t .. 8 t + 7, the MMA's second operand, are in.
__host__ __device__ constexpr int pair_of_lane(int t) { return (((t & 1) << 1) | (t >> 1)) ^ 1; }     // 1, 3, 0, 2
__host__ __device__ constexpr int lane_of_pair(int p) { return (((p ^ 1) & 1) << 1) | ((p ^ 1) >> 1); }  // 2, 0, 3, 1
template <int CT>
__global__ void __launch_bounds__(32 * kTileWarps * CT)
    k_planes_mma(const int8_t* A, const float* dA, const uint8_t* __restrict__ W, const uint16_t* __restrict__ D, int N,
                 int K, float* __restrict__ y, int ldy, int rows, int accumulate) {
  using S = MmaSmem<FQ8_0, 16, CT>;
  constexpr int E = S::E, SLOTS = 2;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S*>(smem_raw);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wi = warp % kTileWarps, ct = warp / kTileWarps;
  const int g = lane >> 2, t = lane & 3, quad = lane & ~3, half = t >> 1, odd = t & 1, pair = pair_of_lane(t);
  const int units = K / 32, tiles = (N + 8 * CT - 1) / (8 * CT);
  pdl_wait();  // the rows come from the kernel before
  pdl_trigger();
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const int n0 = tile * 8 * CT + ct * 8, n = min(n0 + g, N - 1);  // a column past N: the last one's bytes, not written
    const uint8_t* row = W + size_t(n) * units * 32;
    const uint16_t* dn = D + size_t(n) * units;
    uint4 raw[SLOTS][4];  // h0 .. h3 of groups t and 4 + t; h4 h5 and the low words of the lane's pair
    float rs[SLOTS][8];
    auto load = [&](int j, uint4* r, float* f) {
      const int u0 = 32 * j + 8 * wi, up = min(u0 + 2 * pair, units - 2);  // past K: loaded, not added
      r[0] = ld128(row + 16 * min(u0 + t, units - 1));
      r[1] = ld128(row + 16 * min(u0 + 4 + t, units - 1));
      r[2] = ld128(row + 16 * size_t(units) + 8 * up);
      r[3] = ld128(row + 24 * size_t(units) + 8 * up);
#pragma unroll
      for (int s = 0; s < 8; ++s) f[s] = scale_at(dn, min(u0 + s, units - 1));
    };
    float acc[8][E];
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
      for (int e = 0; e < E; ++e) acc[s][e] = 0.f;
    auto compute = [&](int j, int buf, const uint4* r, const float* f) {
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int ul = 8 * wi + s;            // the warp's stream s: the group within the span
        if (32 * j + ul >= units) continue;  // past K: the same for the whole warp
        // Group s's h0 .. h3 are lane o1's, its h4 h5 and low words lane o2's (o1 != o2): half 0 takes h0, h1, h2
        // from o1 and l0 from o2, half 1 h4, h5, l1 from o2 and h3 from o1, a shuffle each.
        const int o1 = s & 3, o2 = lane_of_pair(s >> 1);
        const uint4 h = r[s >> 2];
        const uint32_t h4 = s & 1 ? r[2].z : r[2].x, h5 = s & 1 ? r[2].w : r[2].y;
        const uint32_t l0 = s & 1 ? r[3].z : r[3].x, l1 = s & 1 ? r[3].w : r[3].y;
        const bool mine = t == o1;
        const int a = quad + (half ? o2 : o1), b = quad + (half ? o1 : o2);
        const uint32_t s1 = __shfl_sync(0xffffffffu, mine ? h.x : h4, a);  // h0 | h4
        const uint32_t s2 = __shfl_sync(0xffffffffu, mine ? h.y : h5, a);  // h1 | h5
        const uint32_t s3 = __shfl_sync(0xffffffffu, mine ? h.z : l1, a);  // h2 | l1
        const uint32_t s4 = __shfl_sync(0xffffffffu, mine ? h.w : l0, b);  // l0 | h3
        const uint32_t ha = half ? s4 : s1, hb = half ? s1 : s2, hc = half ? s2 : s3, lw = half ? s3 : s4;
        const uint32_t w[2] = {
            ((odd ? hc : ha) & kHighBits) | ((lw >> (odd ? 4 : 0)) & kLowBits),
            odd ? (ha & kLowBits) << 2 | (hb & kLowBits) << 4 | (hc & kLowBits) << 6 | ((lw >> 6) & kLowBits)
                : (hb & kHighBits) | ((lw >> 2) & kLowBits)};
        // The scales of columns 2 t and 2 t + 1 (every lane of a quad holds its column's).
        const float fc[2] = {__shfl_sync(0xffffffffu, f[s], 8 * t), __shfl_sync(0xffffffffu, f[s], 8 * t + 4)};
        // rows g and g + 8, the lane's 8 values of the group: k 4 t .. and 16 + 4 t .. of the MMA
        const uint2 x0 = *reinterpret_cast<const uint2*>(&sm.rows[buf][g][32 * ul + 8 * t]);
        const uint2 x8 = *reinterpret_cast<const uint2*>(&sm.rows[buf][g + 8][32 * ul + 8 * t]);
        const float dr[2] = {sm.d[buf][g][ul], sm.d[buf][g + 8][ul]};
        const uint32_t xa[4] = {x0.x, x8.x, x0.y, x8.y};
        int c[4];
        mma_s8_k32_sums(c, xa, w);
#pragma unroll
        for (int e = 0; e < E; ++e)  // row g (+ 8 (e >> 1)), column 2 t + (e & 1)
          acc[s][e] = fmaf(mma_sum_float(c[e]), dr[e >> 1] * fc[e & 1], acc[s][e]);
      }
    };
    sm.run_spans(A, dA, nullptr, K, rows, raw, rs, load, compute);
    sm.store(acc, n0, N, y, ldy, rows, accumulate, ct, wi, lane);
  }
}

// ---- a wide round's part of more than 16 rows: the head read once ------------------------------------------------
// k_round_blocks_split's launch of kRoundWideRows rows on the planes: its sets of streams (block q of every
// kSplitSets the groups 8 q .. 8 q + 7 of each span), the set's share of the rows held in shared memory for the
// launch (SplitLayout), its warps taking tiles of 8 columns in turn, each warp a tile's 8 streams of its set, its
// sums of them (xor 1, 2, 4) in the scratch (round_parts) and the last of a tile's kSplitSets warps adding the sets
// ((P0 + P1) + (P2 + P3)), writing the tile and setting its counter (round_count) back to zero.  A group's codes are
// decoded once, as k_planes_mma decodes them, and multiplied by each slice of 16 rows in an MMA of its own.  Every
// group's sum exact and added in the same order, so each row has the bits of its round of 1..16 rows.
template <int NW>
__global__ void __launch_bounds__(32 * NW, 1)
    k_planes_split(const int8_t* A, const float* dA, const uint8_t* __restrict__ W, const uint16_t* __restrict__ D,
                   int N, int K, float* __restrict__ y, int ldy, int rows, int accumulate, float* __restrict__ parts,
                   int* __restrict__ count, int stage_d) {
  constexpr int R = kRoundWideRows, SL = R / 16, E = R / 4, SLOTS = 2;  // E: a lane's sums a stream, 4 a slice
  using Lay = SplitLayout<FQ8_0, R, true>;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const Lay lay(K, stage_d != 0, false);
  int8_t* srows = reinterpret_cast<int8_t*>(smem_raw + lay.rows_at);
  float* sd = reinterpret_cast<float*>(smem_raw + lay.d_at);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int quad = lane & ~3, half = t >> 1, odd = t & 1, pair = pair_of_lane(t);
  const int q = blockIdx.x % kSplitSets, m = blockIdx.x / kSplitSets, M = gridDim.x / kSplitSets;
  const int units = K / 32, spans = lay.spans, tiles = (N + 7) / 8;
  // The warp's tiles: first, first + stride, ...; its items: (tile, span) in that order.
  const int first = m * NW + warp, stride = M * NW;
  const int my_tiles = first < tiles ? (tiles - first + stride - 1) / stride : 0, items = my_tiles * spans;
  uint4 raw[SLOTS][4];  // k_planes_mma's: h0 .. h3 of groups t and 4 + t, h4 h5 and the low words of the lane's pair
  float rs[SLOTS][8];
  // Item (ti, j): the warp's tile ti, span j: the set's groups u0 .. u0 + 7 of column g of the tile.
  auto load = [&](int ti, int j, uint4* r, float* f) {
    const int n = min((first + ti * stride) * 8 + g, N - 1);  // a column past N: the last one's bytes, not written
    const uint8_t* row = W + size_t(n) * units * 32;
    const uint16_t* dn = D + size_t(n) * units;
    const int u0 = 32 * j + 8 * q, up = min(u0 + 2 * pair, units - 2);  // past K: loaded, not added
    r[0] = ld128(row + 16 * min(u0 + t, units - 1));
    r[1] = ld128(row + 16 * min(u0 + 4 + t, units - 1));
    r[2] = ld128(row + 16 * size_t(units) + 8 * up);
    r[3] = ld128(row + 24 * size_t(units) + 8 * up);
#pragma unroll
    for (int s = 0; s < 8; ++s) f[s] = scale_at(dn, min(u0 + s, units - 1));
  };
  // The weights do not depend on the kernel before: the first ones on their way before the wait.
#pragma unroll
  for (int k = 0; k + 1 < SLOTS; ++k)
    if (k < items) load(k / spans, k % spans, raw[k], rs[k]);
  pdl_wait();  // the rows come from the kernel before
  pdl_trigger();
  // The set's rows, once: span j's groups 8 q .. 8 q + 7 (their first halves, then their second, as round_q8_at lays
  // a span out); absent rows and groups past K: zeros (their sums are never written).
  for (int i = tid; i < R * spans * 16; i += 32 * NW) {
    const int r = i / (spans * 16), rest = i - r * spans * 16, j = rest >> 4, c = rest & 15, s = c & 7;
    const int n_s = min(32, units - 32 * j), u = 8 * q + s;
    const int at = 32 * j * 32 + (c < 8 ? 16 * u : 16 * n_s + 16 * u);
    const bool in = r < rows && u < n_s;
    cp_async16(srows + size_t(r) * lay.row_stride + j * 256 + 32 * s + (c < 8 ? 0 : 16),
               A + size_t(in ? r : 0) * K + (in ? at : 0), in);
  }
  if (lay.stage_d) {
    for (int i = tid; i < R * spans * 8; i += 32 * NW) {
      const int r = i / (spans * 8), rest = i - r * spans * 8, j = rest >> 3, s = rest & 7;
      const int u = 32 * j + 8 * q + s;
      const bool in = r < rows && u < units;
      cp_async4(sd + r * lay.d_stride + rest, dA + (in ? size_t(r) * units + u : 0), in);
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  float acc[8][E];
  // Span j of the warp's tile: its 8 streams, its planes in r, its scales in f.
  auto compute = [&](int j, const uint4* r, const float* f) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int u = 32 * j + 8 * q + s, col = 8 * j + s;  // the group; the group among the set's
      if (u >= units) continue;                           // past K: the same for the whole warp
      // Group s's codes 8 t .. 8 t + 7 (k_planes_mma's shuffles: h0 .. h3 lane o1's, h4 h5 and the low words o2's).
      const int o1 = s & 3, o2 = lane_of_pair(s >> 1);
      const uint4 h = r[s >> 2];
      const uint32_t h4 = s & 1 ? r[2].z : r[2].x, h5 = s & 1 ? r[2].w : r[2].y;
      const uint32_t l0 = s & 1 ? r[3].z : r[3].x, l1 = s & 1 ? r[3].w : r[3].y;
      const bool mine = t == o1;
      const int a = quad + (half ? o2 : o1), b = quad + (half ? o1 : o2);
      const uint32_t s1 = __shfl_sync(0xffffffffu, mine ? h.x : h4, a);  // h0 | h4
      const uint32_t s2 = __shfl_sync(0xffffffffu, mine ? h.y : h5, a);  // h1 | h5
      const uint32_t s3 = __shfl_sync(0xffffffffu, mine ? h.z : l1, a);  // h2 | l1
      const uint32_t s4 = __shfl_sync(0xffffffffu, mine ? h.w : l0, b);  // l0 | h3
      const uint32_t ha = half ? s4 : s1, hb = half ? s1 : s2, hc = half ? s2 : s3, lw = half ? s3 : s4;
      const uint32_t w[2] = {
          ((odd ? hc : ha) & kHighBits) | ((lw >> (odd ? 4 : 0)) & kLowBits),
          odd ? (ha & kLowBits) << 2 | (hb & kLowBits) << 4 | (hc & kLowBits) << 6 | ((lw >> 6) & kLowBits)
              : (hb & kHighBits) | ((lw >> 2) & kLowBits)};
      // The scales of columns 2 t and 2 t + 1 (every lane of a quad holds its column's).
      const float fc[2] = {__shfl_sync(0xffffffffu, f[s], 8 * t), __shfl_sync(0xffffffffu, f[s], 8 * t + 4)};
#pragma unroll
      for (int sl = 0; sl < SL; ++sl) {  // the slice's rows g0 and g0 + 8
        const int g0 = 16 * sl + g;
        const int8_t* row0 = srows + size_t(g0) * lay.row_stride + j * 256 + 32 * s + 8 * t;
        const uint2 x0 = *reinterpret_cast<const uint2*>(row0);
        const uint2 x8 = *reinterpret_cast<const uint2*>(row0 + 8 * lay.row_stride);
        const float dr[2] = {
            lay.stage_d ? sd[g0 * lay.d_stride + col] : (g0 < rows ? dA[size_t(g0) * units + u] : 0.f),
            lay.stage_d ? sd[(g0 + 8) * lay.d_stride + col] : (g0 + 8 < rows ? dA[size_t(g0 + 8) * units + u] : 0.f)};
        const uint32_t xa[4] = {x0.x, x8.x, x0.y, x8.y};
        int c[4];
        mma_s8_k32_sums(c, xa, w);
#pragma unroll
        for (int e = 0; e < 4; ++e)  // row g0 (+ 8 (e >> 1)), column 2 t + (e & 1)
          acc[s][4 * sl + e] = fmaf(mma_sum_float(c[e]), dr[e >> 1] * fc[e & 1], acc[s][4 * sl + e]);
      }
    }
  };
  // The tile's end, k_round_blocks_split's: the warp's streams added up (xor 1, 2, 4) into the scratch, four sums a
  // store, the lanes' fours side by side; the last set's warp adds the sets and writes the tile.
  auto finish = [&](int tile) {
    constexpr int NV = E / 4;  // a lane's stores
    float p[E];
#pragma unroll
    for (int e = 0; e < E; ++e)
      p[e] = ((acc[0][e] + acc[1][e]) + (acc[2][e] + acc[3][e])) + ((acc[4][e] + acc[5][e]) + (acc[6][e] + acc[7][e]));
    float4* slot = reinterpret_cast<float4*>(parts) + size_t(tile) * kSplitSets * NV * 32;
#pragma unroll
    for (int c = 0; c < NV; ++c)
      slot[(q * NV + c) * 32 + lane] = make_float4(p[4 * c], p[4 * c + 1], p[4 * c + 2], p[4 * c + 3]);
    __threadfence();
    __syncwarp();
    int arrived = 0;
    if (lane == 0) arrived = atomicAdd(count + tile, 1);
    arrived = __shfl_sync(0xffffffffu, arrived, 0);
    if (arrived != kSplitSets - 1) return;
    __threadfence();
    float set[kSplitSets][E];
#pragma unroll
    for (int o = 0; o < kSplitSets; ++o)
#pragma unroll
      for (int c = 0; c < NV; ++c) {
        float4 v = make_float4(p[4 * c], p[4 * c + 1], p[4 * c + 2], p[4 * c + 3]);
        if (o != q) v = __ldcg(slot + (o * NV + c) * 32 + lane);
        set[o][4 * c] = v.x, set[o][4 * c + 1] = v.y, set[o][4 * c + 2] = v.z, set[o][4 * c + 3] = v.w;
      }
    // A lane's two columns of a row (2 t and 2 t + 1) in one store where the rows lie on 8 bytes.
    const bool pairs = !accumulate && (reinterpret_cast<uintptr_t>(y) & 7) == 0 && (ldy & 1) == 0;
#pragma unroll
    for (int e = 0; e < E; e += 2) {
      const float v0 = (set[0][e] + set[1][e]) + (set[2][e] + set[3][e]);
      const float v1 = (set[0][e + 1] + set[1][e + 1]) + (set[2][e + 1] + set[3][e + 1]);
      const int r = 16 * (e / 4) + g + 8 * ((e % 4) >> 1), col = tile * 8 + 2 * t;  // a slice's rows g and g + 8
      if (r < rows && col < N) {
        float* dst = y + size_t(r) * ldy + col;
        if (pairs && col + 1 < N) {
          *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
        } else {
          dst[0] = accumulate ? dst[0] + v0 : v0;
          if (col + 1 < N) dst[1] = accumulate ? dst[1] + v1 : v1;
        }
      }
    }
    if (lane == 0) count[tile] = 0;
  };
  static_assert(kSplitSets == 4, "the sets' tree above is for four");
  // The item's tile and span, and the loaded item's, as running counters.
  int ti = 0, j = 0, tl = (SLOTS - 1) / spans, jl = (SLOTS - 1) % spans;
#pragma unroll 1
  for (int i0 = 0; i0 < items; i0 += SLOTS) {
#pragma unroll
    for (int k = 0; k < SLOTS; ++k) {
      const int i = i0 + k;
      if (i >= items) break;
      if (j == 0)
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
          for (int e = 0; e < E; ++e) acc[s][e] = 0.f;
      if (i + SLOTS - 1 < items) load(tl, jl, raw[(k + SLOTS - 1) % SLOTS], rs[(k + SLOTS - 1) % SLOTS]);
      if (++jl == spans) jl = 0, ++tl;
      compute(j, raw[k], rs[k]);
      if (j == spans - 1) finish(first + ti * stride);
      if (++j == spans) j = 0, ++ti;
    }
  }
}

// ---- the pass kernels' sums ---------------------------------------------------------------------------------------
// y [rows][ldy] (+)= W x for rows staged as a pass's (A [rows][K] in K's order, dA [rows][K / 32]): a chain from zero
// in K's order over each of `runs` runs of whole windows of 256 values (gemm_blocks_q8_runs), the runs folded onto y
// in order, as k_gemm_blocks_q8 adds them.  A thread a column of kPassRows rows (blockIdx.y the rows): for the passes
// no round takes (the head of a pass's last row is a round's).
constexpr int kPassRows = 8;
__global__ void __launch_bounds__(kThreads) k_planes_pass(const uint8_t* __restrict__ W, const uint16_t* __restrict__ D,
                                                          int N, int K, const int8_t* __restrict__ A,
                                                          const float* __restrict__ dA, int rows, float* y, int ldy,
                                                          int accumulate, int runs) {
  pdl_trigger();
  pdl_wait();
  const int n = blockIdx.x * blockDim.x + threadIdx.x, m0 = blockIdx.y * kPassRows;
  if (n >= N) return;
  const int units = K / 32, windows = (K + 255) / 256, nr = min(kPassRows, rows - m0);
  const uint8_t* row = W + size_t(n) * units * 32;
  float out[kPassRows];
  for (int z = 0; z < runs; ++z) {
    const int u0 = min(z * windows / runs * 256, K) / 32, u1 = min((z + 1) * windows / runs * 256, K) / 32;
    float acc[kPassRows];
#pragma unroll
    for (int m = 0; m < kPassRows; ++m) acc[m] = 0.f;
    for (int u = u0; u < u1; ++u) {
      uint32_t w[8];
      code_words(high_plane(row, units, u), low_plane(row, units, u), w);
      const float f = scale_at(D, size_t(n) * units + u);
#pragma unroll
      for (int m = 0; m < kPassRows; ++m) {
        if (m >= nr) break;
        const int8_t* am = A + size_t(m0 + m) * K + 32 * u;
        const uint4 x0 = *reinterpret_cast<const uint4*>(am), x1 = *reinterpret_cast<const uint4*>(am + 16);
        acc[m] = fmaf(sum_of(magic_sum(w, x0, x1)), dA[size_t(m0 + m) * units + u] * f, acc[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < kPassRows; ++m) {
      if (m >= nr) break;
      const float* dst = y + size_t(m0 + m) * ldy + n;
      out[m] = z == 0 ? (accumulate ? *dst + acc[m] : acc[m]) : out[m] + acc[m];
    }
  }
#pragma unroll
  for (int m = 0; m < kPassRows; ++m) {
    if (m >= nr) break;
    y[size_t(m0 + m) * ldy + n] = out[m];
  }
}

// ---- rows of the table: the embedding and the candidates' dots ----------------------------------------------------
// The four weights of word k (codes 4 k .. 4 k + 3 of K) of row n as float32: d c, fmaf(d, c, 0) as row_values8 has
// them.
__device__ __forceinline__ void word_values(const uint8_t* __restrict__ W, const uint16_t* __restrict__ D, size_t n,
                                            int K, int k, float* v) {
  const int units = K / 32, u = k >> 3, i = k & 7, q = i >> 2, e = i & 3;
  const uint8_t* row = W + n * size_t(units) * 32;
  const uint32_t* h = reinterpret_cast<const uint32_t*>(row + 16 * u);
  const uint32_t* h45 = reinterpret_cast<const uint32_t*>(row + 16 * units + 8 * u);
  auto high = [&](int a) { return a < 4 ? h[a] : h45[a - 4]; };
  const uint32_t l = reinterpret_cast<const uint32_t*>(row + 24 * units + 8 * u)[q];
  uint32_t c;
  if (e < 3) {
    c = high(3 * q + e) & kHighBits;
  } else {
    c = (high(3 * q) & kLowBits) << 2 | (high(3 * q + 1) & kLowBits) << 4 | (high(3 * q + 2) & kLowBits) << 6;
  }
  c |= (l >> (2 * e)) & kLowBits;
  const float d = scale_at(D, n * units + u);
#pragma unroll
  for (int b = 0; b < 4; ++b) v[b] = __fmaf_rn(d, float(int8_t(c >> (8 * b))), 0.f);
}

// x[r] = W[tokens[r]] (k_embed_blocks): a thread 8 weights.
__global__ void k_planes_embed(const int* tokens, const uint8_t* __restrict__ W, const uint16_t* __restrict__ D, int H,
                               float* x, int rows) {
  pdl_trigger();
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int per_row = H / 8;
  if (i >= size_t(rows) * per_row) return;
  pdl_wait();  // the tokens come from the kernel before
  const int r = int(i / per_row), k = int(i % per_row) * 2;
  float v[8];
  word_values(W, D, size_t(tokens[r]), H, k, v);
  word_values(W, D, size_t(tokens[r]), H, k + 1, v + 4);
  float* out = x + size_t(r) * H + 4 * k;
#pragma unroll
  for (int e = 0; e < 8; ++e) out[e] = v[e];
}

// out[r ld + c] = W[idx[r ld + c]] . x[r] for c < count[r ld] (k_dots_blocks): a warp a dot, lane l the words of 4
// values l, l + 32, .. of the row in order, a fmaf chain, the lanes added by the tree xor 16, 8, 4, 2, 1.  A lane's
// kDotsAhead words are read before the chain takes them (a whole row of 2048 values at once): a candidate's row is
// anywhere in the table, so each read waits on memory, and words read one after another wait one after another.
constexpr int kDotsWarps = 4, kDotsAhead = 16;
__global__ void __launch_bounds__(32 * kDotsWarps) k_planes_dots(const uint8_t* __restrict__ W,
                                                                 const uint16_t* __restrict__ D, int K, const int* idx,
                                                                 const int* count, float* out, size_t ld,
                                                                 const float* x, int ldx) {
  pdl_trigger();
  pdl_wait();  // the indices and x come from the kernels before
  const int r = blockIdx.x, lane = threadIdx.x & 31, c = blockIdx.y * kDotsWarps + (threadIdx.x >> 5);
  if (c >= count[size_t(r) * ld]) return;
  const size_t n = size_t(idx[size_t(r) * ld + c]);
  const float4* xr = reinterpret_cast<const float4*>(x + size_t(r) * ldx);
  const int words = K / 4;
  float s = 0.f;
  for (int q0 = lane; q0 < words; q0 += 32 * kDotsAhead) {
    float v[kDotsAhead][4];
#pragma unroll
    for (int m = 0; m < kDotsAhead; ++m)
      if (q0 + 32 * m < words) word_values(W, D, n, K, q0 + 32 * m, v[m]);
#pragma unroll
    for (int m = 0; m < kDotsAhead; ++m) {
      const int q = q0 + 32 * m;
      if (q >= words) break;
      const float4 b = xr[q];
      s = __fmaf_rn(v[m][0], b.x, s);
      s = __fmaf_rn(v[m][1], b.y, s);
      s = __fmaf_rn(v[m][2], b.z, s);
      s = __fmaf_rn(v[m][3], b.w, s);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) out[size_t(r) * ld + c] = s;
}

// ---- the greedy choice --------------------------------------------------------------------------------------------
// The screen: every token's bounds lo <= logit <= hi on the high plane alone, the round kernels' chain with each
// group's sum at an end of its interval.  hi into hi [rows][ld]; each block's largest lo of a row into
// bounds[r * gridDim.x + block], -inf for a row whose input scales are out of the screen's range (every token a
// candidate then).  Shared memory: each group's ends 3 N and 3 P of each row (int2 [rows][K / 32]).
template <int R, int C>
__global__ void __launch_bounds__(kThreads) k_head_screen(const uint8_t* __restrict__ W, const uint16_t* __restrict__ D,
                                                          int N, int K, const int8_t* __restrict__ A,
                                                          const float* __restrict__ dA, int rows, float* hi, int ld,
                                                          float* bounds, const DevGen* G) {
  extern __shared__ int2 ends[];
  __shared__ int in_range[R];
  __shared__ float best_of[kWarps][R];
  pdl_trigger();
  if (G && !screens(G)) {  // the request's choice is choose_rows' on the logits (head_screen_pick)
    pdl_wait();            // ending after the kernel before: its end says theirs
    return;
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, units = K / 32, turns = (N + C - 1) / C;
  const int warps = gridDim.x * kWarps, first = blockIdx.x * kWarps + warp;
  if (first < turns)
#pragma unroll
    for (int c = 0; c < C; ++c)
      for (int u = lane; u < min(units, 32 * kAhead); u += 32)
        prefetch_group(W + size_t(min(first * C + c, N - 1)) * units * 32, units, u, false);
  pdl_wait();  // the rows come from the kernel before
  if (threadIdx.x < R) in_range[threadIdx.x] = 1;
  __syncthreads();
  for (int i = threadIdx.x; i < rows * units; i += blockDim.x) {
    const int r = i / units, u = i % units;
    uint4 x0, x1;
    round_inputs(A + size_t(r) * K, units, u, x0, x1);
    const uint32_t x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    int neg = 0, pos = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      neg = __dp4a(int(__vmins4(x[k], 0u)), 0x01010101, neg);
      pos = __dp4a(int(__vmaxs4(x[k], 0u)), 0x01010101, pos);
    }
    ends[i] = make_int2(3 * neg, 3 * pos);
    if (!(fabsf(dA[size_t(r) * units + u]) <= kDxMost)) in_range[r] = 0;
  }
  __syncthreads();
  float best[R];
#pragma unroll
  for (int r = 0; r < R; ++r) best[r] = -INFINITY;
  for (int t = first; t < turns; t += warps) {
    const int n0 = t * C;
    const uint8_t* wc[C];
    const uint16_t* dc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int n = min(n0 + c, N - 1);
      wc[c] = W + size_t(n) * units * 32;
      dc[c] = D + size_t(n) * units;
    }
    float lo[R][C], up[R][C];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int c = 0; c < C; ++c) lo[r][c] = up[r][c] = 0.f;
    for (int u0 = 0; u0 < units; u0 += 32 * kAhead) {
      High h[kAhead][C];
      float f[kAhead][C];
#pragma unroll
      for (int j = 0; j < kAhead; ++j) {
        const int u = min(u0 + 32 * j + lane, units - 1);
#pragma unroll
        for (int c = 0; c < C; ++c) {
          h[j][c] = high_plane(wc[c], units, u);
          f[j][c] = scale_at(dc[c], u);
        }
      }
#pragma unroll
      for (int j = 0; j < kAhead; ++j) {
        const int u = u0 + 32 * j + lane;
        if (u < units) {
          uint32_t w[C][8];
#pragma unroll
          for (int c = 0; c < C; ++c) high_words(h[j][c], w[c]);
#pragma unroll
          for (int r = 0; r < R; ++r) {
            if (r >= rows) break;
            uint4 x0, x1;
            round_inputs(A + size_t(r) * K, units, u, x0, x1);
            const float dx = dA[size_t(r) * units + u];
            const int2 e = ends[r * units + u];
#pragma unroll
            for (int c = 0; c < C; ++c) {
              const int s4 = magic_sum(w[c], x0, x1);  // the bits of 1.5 2^23 + 4 S
              const float below = sum_of(s4 + e.x), above = sum_of(s4 + e.y), k = dx * f[j][c];
              const bool rising = k >= 0.f;
              lo[r][c] = fmaf(rising ? below : above, k, lo[r][c]);
              up[r][c] = fmaf(rising ? above : below, k, up[r][c]);
            }
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r >= rows) break;
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float l = tree_sum(lo[r][c]), h = tree_sum(up[r][c]);
        if (n0 + c < N) {
          best[r] = fmaxf(best[r], l);
          if (lane == (r * C + c) % 32) hi[size_t(r) * ld + n0 + c] = h;
        }
      }
    }
  }
  if (lane == 0)
#pragma unroll
    for (int r = 0; r < R; ++r) best_of[warp][r] = best[r];
  __syncthreads();
  if (threadIdx.x < rows) {
    const int r = threadIdx.x;
    float b = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) b = fmaxf(b, best_of[w][r]);
    bounds[size_t(r) * gridDim.x + blockIdx.x] = in_range[r] ? b : -INFINITY;
  }
}

// Row r's exact logit of token n, k_round_blocks_q8's (every lane holds it).
__device__ __forceinline__ float exact_logit(const uint8_t* __restrict__ W, const uint16_t* __restrict__ D, int n,
                                             int K, const int8_t* __restrict__ ar, const float* __restrict__ dr,
                                             int lane) {
  const int units = K / 32;
  const uint8_t* row = W + size_t(n) * units * 32;
  float acc = 0.f;
  for (int u = lane; u < units; u += 32) {
    uint32_t w[8];
    code_words(high_plane(row, units, u), low_plane(row, units, u), w);
    uint4 x0, x1;
    round_inputs(ar, units, u, x0, x1);
    acc = fmaf(sum_of(magic_sum(w, x0, x1)), dr[u] * scale_at(D, size_t(n) * units + u), acc);
  }
  return tree_sum(acc);
}

// argmax_rows' order: the larger value, then the lower token; a NaN is never taken.
__device__ __forceinline__ bool takes(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// The candidates of kHeadPickChunk tokens of a row (grid: rows x chunks): the tokens whose hi is not below the row's
// largest lo, their exact logits a warp each, the best into part_v / part_i [rows][chunks] (-inf, INT_MAX: none).
// The row's last block to finish (done[r], zero between launches: it leaves it zero) chooses the row from its chunks'
// best, 0 where no logit is a number: takes() orders (value, token) totally, so any order of the chunks gives the
// choice a pass over them in order gives (k_argmax_final's).
__global__ void __launch_bounds__(kThreads) k_head_pick(const uint8_t* __restrict__ W, const uint16_t* __restrict__ D,
                                                        int N, int K, const int8_t* __restrict__ A,
                                                        const float* __restrict__ dA, const float* hi, int ld,
                                                        const float* bounds, int parts, float* part_v, int* part_i,
                                                        int* done, int* choice, const DevGen* G) {
  __shared__ int cand[kHeadPickChunk];
  __shared__ int n_cand;
  __shared__ float sv[kWarps];
  __shared__ int si[kWarps];
  __shared__ bool last;
  pdl_trigger();
  pdl_wait();  // hi and the bounds come from the screen, the rows from before it
  if (G && !screens(G)) return;  // the request's choice is choose_rows'
  const int r = blockIdx.x, chunk = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int v0 = chunk * kHeadPickChunk, v1 = min(N, v0 + kHeadPickChunk);
  // The thread's tokens' hi asked for with the bounds (both the screen's), before the largest lo is known.
  constexpr int kPer = kHeadPickChunk / kThreads;
  static_assert(kHeadPickChunk % kThreads == 0, "a chunk's tokens are the block's threads' kPer each");
  float up[kPer];
#pragma unroll
  for (int k = 0; k < kPer; ++k) {
    const int v = v0 + int(threadIdx.x) + k * kThreads;
    up[k] = v < v1 ? hi[size_t(r) * ld + v] : 0.f;
  }
  float t = -INFINITY;
  for (int i = threadIdx.x; i < parts; i += blockDim.x) t = fmaxf(t, bounds[size_t(r) * parts + i]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
  if (lane == 0) sv[warp] = t;
  if (threadIdx.x == 0) n_cand = 0;
  __syncthreads();
  t = sv[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) t = fmaxf(t, sv[w]);
#pragma unroll
  for (int k = 0; k < kPer; ++k) {
    const int v = v0 + int(threadIdx.x) + k * kThreads;
    if (v < v1 && !(up[k] < t)) cand[atomicAdd(&n_cand, 1)] = v;
  }
  __syncthreads();
  const int n = n_cand, units = K / 32;
  float bv = -INFINITY;
  int bi = INT_MAX;
  for (int k = warp; k < n; k += kWarps) {
    const int v = cand[k];
    const float y = exact_logit(W, D, v, K, A + size_t(r) * K, dA + size_t(r) * units, lane);
    if (takes(y, v, bv, bi)) bv = y, bi = v;
  }
  __syncthreads();  // sv is read above
  if (lane == 0) sv[warp] = bv, si[warp] = bi;
  __syncthreads();
  const int chunks = int(gridDim.y);
  if (threadIdx.x == 0) {
    for (int w = 1; w < kWarps; ++w)
      if (takes(sv[w], si[w], bv, bi)) bv = sv[w], bi = si[w];
    part_v[size_t(r) * chunks + chunk] = bv;
    part_i[size_t(r) * chunks + chunk] = bi;
    __threadfence();  // the chunk's best out before the count that says so
    last = atomicAdd(done + r, 1) == chunks - 1;
  }
  __syncthreads();
  if (!last || warp != 0) return;
  __threadfence();  // every chunk's best, as the counts said
  bv = -INFINITY;
  bi = INT_MAX;
  for (int b = lane; b < chunks; b += 32) {
    const float v = __ldcg(part_v + size_t(r) * chunks + b);
    const int i = __ldcg(part_i + size_t(r) * chunks + b);
    if (takes(v, i, bv, bi)) bv = v, bi = i;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float v = __shfl_xor_sync(0xffffffffu, bv, o);
    const int i = __shfl_xor_sync(0xffffffffu, bi, o);
    if (takes(v, i, bv, bi)) bv = v, bi = i;
  }
  if (lane == 0) {
    choice[r] = bi == INT_MAX ? 0 : bi;
    done[r] = 0;
  }
}

// ---- launches -----------------------------------------------------------------------------------------------------
template <int R, int C>
void launch_planes_round(const BlockMat& W, int K, const int8_t* A, const float* dA, int rows, float* y, int ldy,
                         bool accumulate, const Launch& L, const DevGen* G) {
  static const int resident = resident_blocks(k_planes_round<R, C>, kThreads);
  const int grid = std::max(1, std::min(ceil_div(ceil_div(W.rows, C), kWarps), resident));
  launch_dependent(k_planes_round<R, C>, dim3(grid), dim3(kThreads), L, W.data, W.scales, W.rows, K, A, dA, rows, y,
                   ldy, int(accumulate), G);
}

// A round's 1..8 rows on dp4a (k_planes_round); G: as k_planes_round's.
void planes_dp4a(const BlockMat& W, int K, const int8_t* A, const float* dA, int n, float* y, int ldy,
                 bool accumulate, const Launch& L, const DevGen* G) {
  if (n == 1) launch_planes_round<1, 4>(W, K, A, dA, n, y, ldy, accumulate, L, G);
  else if (n == 2) launch_planes_round<2, 4>(W, K, A, dA, n, y, ldy, accumulate, L, G);
  else if (n <= 4) launch_planes_round<4, 4>(W, K, A, dA, n, y, ldy, accumulate, L, G);
  else launch_planes_round<8, 2>(W, K, A, dA, n, y, ldy, accumulate, L, G);
}

// k_planes_mma on 9..16 rows (K a multiple of 64), kMmaTiles tiles a block as k_round_blocks_mma takes them.
void launch_planes_mma(const BlockMat& W, int K, const int8_t* A, const float* dA, int rows, float* y, int ldy,
                       bool accumulate, const Launch& L) {
  using S = MmaSmem<FQ8_0, 16, kMmaTiles>;
  constexpr int threads = 32 * kTileWarps * kMmaTiles;
  static const int resident = [&] {
    if (sizeof(S) > device_max_smem_optin()) {
      std::fprintf(stderr, "flyx-cuda: a round on a head held as planes on the tensor cores needs %zu bytes of shared "
                           "memory a block\n", sizeof(S));
      std::abort();
    }
    set_dynamic_smem(k_planes_mma<kMmaTiles>, sizeof(S));
    return resident_blocks(k_planes_mma<kMmaTiles>, threads, sizeof(S));
  }();
  launch_dependent_smem(k_planes_mma<kMmaTiles>, dim3(balanced_grid(W.rows, 8 * kMmaTiles, resident)), dim3(threads),
                        sizeof(S), L, A, dA, W.data, W.scales, W.rows, K, y, ldy, rows, int(accumulate));
}

// k_planes_split on a wide round's part of 17..kRoundWideRows rows (sc: the scratch from its first row,
// round_rows_from; K / 32 even), as launch_round_split_as launches k_round_blocks_split: false, nothing run, where the
// scratch has no room for the sets' sums or a block's share of the rows does not fit its shared memory.  A head wider
// than the scratch's sums take goes a slice of columns a launch.
bool launch_planes_split(const BlockMat& W, int K, const Scratch& sc, float* y, int ldy, int rows, bool accumulate,
                         const Launch& L) {
  constexpr int R = kRoundWideRows, E = R / 4, TW = 8, NW = kSplitWideWarps;
  using Lay = SplitLayout<FQ8_0, R, true>;
  const int units = K / 32;
  const int slice = int(std::min(sc.round_parts_cap / (kSplitSets * 32 * E), sc.round_count_cap)) * TW;
  if (rows > R || units % 2 != 0 || !sc.round_parts || slice < TW) return false;
  static const int limit = optin_dynamic_smem(k_planes_split<NW>);
  const Lay lay = Lay::fit(K, size_t(limit));
  if (lay.bytes > size_t(limit)) return false;
  static ResidentCache cache;
  const int resident = cache.get(k_planes_split<NW>, 32 * NW, lay.bytes);
  for (int n0 = 0; n0 < W.rows; n0 += slice) {
    const int N = std::min(slice, W.rows - n0);
    const int per_set = balanced_grid(ceil_div(N, TW), NW, std::max(1, resident / kSplitSets));
    launch_dependent_smem(k_planes_split<NW>, dim3(per_set * kSplitSets), dim3(32 * NW), lay.bytes, L,
                          static_cast<const int8_t*>(sc.q8), static_cast<const float*>(sc.q8_scale),
                          W.data + size_t(n0) * units * 32, W.scales + size_t(n0) * units, N, K, y + n0, ldy, rows,
                          int(accumulate), sc.round_parts, sc.round_count, int(lay.stage_d));
  }
  return true;
}

// A round's 1..16 rows at A, dA: dp4a up to 8 rows, above the tensor cores (dp4a 8 rows a launch where K / 32 is odd).
void planes_rows(const BlockMat& W, int K, const int8_t* A, const float* dA, int n, float* y, int ldy, bool accumulate,
                 const Launch& L) {
  const int units = K / 32;
  if (n <= 8) {
    planes_dp4a(W, K, A, dA, n, y, ldy, accumulate, L, nullptr);
  } else if (units % 2 == 0) {
    launch_planes_mma(W, K, A, dA, n, y, ldy, accumulate, L);
  } else {
    planes_dp4a(W, K, A, dA, 8, y, ldy, accumulate, L, nullptr);
    planes_dp4a(W, K, A + size_t(8) * K, dA + size_t(8) * units, n - 8, y + size_t(8) * ldy, ldy, accumulate, L,
                nullptr);
  }
}

size_t screen_smem(int rows, int K) { return sizeof(int2) * size_t(rows) * size_t(K / 32); }

// The screen of `rows` rows over W's first N tokens on k_head_screen<R, C> (C >= 2), as many blocks as stay resident
// and have columns to screen (each block a value of a row's bounds), up to head_screen_parts(N): the blocks launched.
template <int R, int C>
int launch_screen(const BlockMat& W, int N, int K, const int8_t* A, const float* dA, int rows, float* hi, int ld,
                  float* bounds, const DevGen* G, const Launch& L) {
  static const int limit = optin_dynamic_smem(k_head_screen<R, C>);  // ahead of the occupancy it asks for
  static ResidentCache cache;
  const size_t smem = screen_smem(rows, K);
  if (smem > size_t(limit)) {
    std::fprintf(stderr, "flyx-cuda: a head screen of %d rows of %d values has no room in shared memory\n", rows, K);
    std::abort();
  }
  static_assert(C >= 2, "a block of the screen takes 16 columns or more (head_screen_parts)");
  const int grid = std::max(1, std::min({head_screen_parts(N), cache.get(k_head_screen<R, C>, kThreads, smem),
                                         ceil_div(ceil_div(N, C), kWarps)}));
  launch_dependent_smem(k_head_screen<R, C>, dim3(grid), dim3(kThreads), smem, L, W.data, W.scales, N, K, A, dA, rows,
                        hi, ld, bounds, G);
  return grid;
}

void check_planes(const BlockMat& W, int K, const char* what) {
  if (!W.planes || !W.q8 || !head_planes_fit(W.dtype, K) || !W.data || !W.scales) {
    std::fprintf(stderr, "flyx-cuda: %s on a weight that is not a Q8_0 head held as planes (K %d)\n", what, K);
    std::abort();
  }
}

}  // namespace

bool head_planes_fit(int dtype, int K) {
  return dtype == FLYX_DT_GGML_Q8_0 && K > 0 && K % 32 == 0 && K <= kHeadPlanesMostK;
}

void head_planes_pack(uint8_t* payload, size_t rows, int units) {
  std::vector<uint32_t> c(size_t(units) * 8);
  for (size_t n = 0; n < rows; ++n) {
    uint8_t* row = payload + n * size_t(units) * 32;
    std::memcpy(c.data(), row, c.size() * 4);
    for (int u = 0; u < units; ++u) {
      const uint32_t* g = c.data() + size_t(u) * 8;
      uint32_t h[6], l[2];
      for (int q = 0; q < 2; ++q) {
        for (int i = 0; i < 3; ++i)
          h[3 * q + i] = (g[4 * q + i] & kHighBits) | ((g[4 * q + 3] >> (2 + 2 * i)) & kLowBits);
        l[q] = 0;
        for (int i = 0; i < 4; ++i) l[q] |= (g[4 * q + i] & kLowBits) << (2 * i);
      }
      std::memcpy(row + 16 * size_t(u), h, 16);
      std::memcpy(row + 16 * size_t(units) + 8 * size_t(u), h + 4, 8);
      std::memcpy(row + 24 * size_t(units) + 8 * size_t(u), l, 8);
    }
  }
}

void head_planes_unpack(uint8_t* payload, size_t rows, int units) {
  std::vector<uint32_t> c(size_t(units) * 8);
  for (size_t n = 0; n < rows; ++n) {
    uint8_t* row = payload + n * size_t(units) * 32;
    for (int u = 0; u < units; ++u) {
      uint32_t h[6], l[2];
      std::memcpy(h, row + 16 * size_t(u), 16);
      std::memcpy(h + 4, row + 16 * size_t(units) + 8 * size_t(u), 8);
      std::memcpy(l, row + 24 * size_t(units) + 8 * size_t(u), 8);
      uint32_t* g = c.data() + size_t(u) * 8;
      for (int q = 0; q < 2; ++q) {
        for (int i = 0; i < 3; ++i) g[4 * q + i] = (h[3 * q + i] & kHighBits) | ((l[q] >> (2 * i)) & kLowBits);
        g[4 * q + 3] = (h[3 * q] & kLowBits) << 2 | (h[3 * q + 1] & kLowBits) << 4 | (h[3 * q + 2] & kLowBits) << 6 |
                       ((l[q] >> 6) & kLowBits);
      }
    }
    std::memcpy(row, c.data(), c.size() * 4);
  }
}

void head_planes_gemm(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  check_planes(W, K, "a GEMM");
  if (L.glu) {
    std::fprintf(stderr, "flyx-cuda: a GLU on a head held as planes\n");
    std::abort();
  }
  const Scratch& sc = scratch(L);
  if (rows > 16 && !L.round_rows) {  // a pass's rows, as k_stage_q8 leaves them
    const int runs = gemm_blocks_q8_runs(opts(L).tuning, W.rows, K);
    launch_dependent(k_planes_pass, dim3(unsigned(ceil_div(W.rows, kThreads)), unsigned(ceil_div(rows, kPassRows))),
                     dim3(kThreads), L, W.data, W.scales, W.rows, K, sc.q8, sc.q8_scale, rows, y, ldy, int(accumulate),
                     runs);
    return;
  }
  if (rows <= 16) return planes_rows(W, K, sc.q8, sc.q8_scale, rows, y, ldy, accumulate, L);
  // A wide round's rows as gemm_blocks_round_q8 takes them: a part a launch (round_parts), each on its own rows of the
  // scratch, a part of more than 16 rows k_planes_split's, which reads the head once for them (16 rows a launch where
  // it does not run).  A row's bits are those of a round of 1..16 rows either way.
  RoundPart parts[kRoundParts16];
  const int n_parts = round_parts(rows, L, parts);
  for (int p = 0; p < n_parts; ++p) {
    const int r0 = parts[p].row0, n = parts[p].rows;
    const Scratch from = round_rows_from(sc, size_t(r0), K);
    if (n > 16 && launch_planes_split(W, K, from, y + size_t(r0) * ldy, ldy, n, accumulate, L)) continue;
    for (int a = 0; a < n; a += 16) {
      const Scratch at = round_rows_from(sc, size_t(r0 + a), K);
      planes_rows(W, K, at.q8, at.q8_scale, std::min(16, n - a), y + size_t(r0 + a) * ldy, ldy, accumulate, L);
    }
  }
}

void head_planes_embed(const int* tokens, const BlockMat& W, int H, float* x, int rows, cudaStream_t st) {
  check_planes(W, H, "an embedding");
  if (rows <= 0) return;
  k_planes_embed<<<ceil_div(rows * (H / 8), 256), 256, 0, st>>>(tokens, W.data, W.scales, H, x, rows);
}

void head_planes_dots(const BlockMat& W, int K, const int* idx, const int* count, float* out, size_t ld, int cap,
                      const float* x, int ldx, int rows, cudaStream_t st, const Launch* L) {
  check_planes(W, K, "dots with rows of a table");
  if (rows <= 0 || cap <= 0) return;
  const dim3 grid(rows, ceil_div(cap, kDotsWarps)), block(32 * kDotsWarps);
  if (L) launch_dependent(k_planes_dots, grid, block, *L, W.data, W.scales, K, idx, count, out, ld, x, ldx);
  else k_planes_dots<<<grid, block, 0, st>>>(W.data, W.scales, K, idx, count, out, ld, x, ldx);
}

int head_screen_parts(int V) { return std::max(1, std::min(8 * device_sm_count(), ceil_div(V, 16))); }

void head_screen_pick(const BlockMat& W, int K, int V, int rows, float* hi, int ld, const HeadPick& p,
                      const Launch& L) {
  check_planes(W, K, "a head screen");
  if (rows < 1 || rows > kHeadScreenRows || V > W.rows || ld < V || !p.bounds || !p.part_v || !p.part_i || !p.choice) {
    std::fprintf(stderr, "flyx-cuda: a head screen of %d rows out of range\n", rows);
    std::abort();
  }
  const Scratch& sc = scratch(L);
  const int8_t* A = sc.q8;
  const float* dA = sc.q8_scale;
  const DevGen* G = p.G;
  if (G) {  // the logits of a request that does not screen, ahead of the screen (each returns at once where its
            // request is the other's), as the round without the screen has them right after the rows
    BlockMat head = W;
    head.rows = V;
    planes_dp4a(head, K, A, dA, rows, hi, ld, false, L, G);
  }
  const int grid = rows == 1   ? launch_screen<1, 4>(W, V, K, A, dA, rows, hi, ld, p.bounds, G, L)
                   : rows == 2 ? launch_screen<2, 4>(W, V, K, A, dA, rows, hi, ld, p.bounds, G, L)
                   : rows <= 4 ? launch_screen<4, 4>(W, V, K, A, dA, rows, hi, ld, p.bounds, G, L)
                               : launch_screen<8, 2>(W, V, K, A, dA, rows, hi, ld, p.bounds, G, L);
  // the rows' counts of chunks done: the scratch's counters, zero between launches (Scratch::round_count)
  if (!sc.round_count || sc.round_count_cap < size_t(rows)) {
    std::fprintf(stderr, "flyx-cuda: a head screen of %d rows without the scratch's counters\n", rows);
    std::abort();
  }
  const int chunks = ceil_div(V, kHeadPickChunk);
  launch_dependent(k_head_pick, dim3(rows, chunks), dim3(kThreads), L, W.data, W.scales, V, K, A, dA,
                   static_cast<const float*>(hi), ld, static_cast<const float*>(p.bounds), grid, p.part_v, p.part_i,
                   sc.round_count, p.choice, G);
}

}  // namespace flyx::cuda
