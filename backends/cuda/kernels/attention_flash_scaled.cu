// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill attention on tensor cores over caches with a scale a row (FP8, NVFP4) at head dims 128 and 256.
#include <algorithm>
#include <climits>
#include <cstring>
#include <type_traits>
#include "backends/cuda/kernels/attention_prefill.h"
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {
namespace {

using kv_storage::KvFormat;

// A block takes 64 to 192 queries of one KV head (WARPS), 16 a warp: (row, head) pairs in order, the heads of a row
// together, so a short pass fills its blocks at every number of heads a KV head.  Key tiles of 32 sit on absolute key
// positions and a query is computed alone in its warp, so its bits depend neither on its pass's rows, nor on where they
// start, nor on the warps of its block.
//
// The tiles: a tile's bytes (K and V, codes and block scales) are read by cp.async a tile ahead.  The block converts
// K and V once for its warps into binary16 tiles of its shared memory (exact): NVFP4's at head dim 128 into two, both
// before the scores, the next tile's bytes read once every warp is done with the last's (two barriers a tile); the
// others into one, V's after the softmax (four barriers; the blocks an SM holds fit only so).  The row scales stay out
// of them: a key's multiplies its score, a value's goes into P.  They are read from shared memory where they are used,
// for a lane's queries and output leave few registers free.
//
// Sum16: Q K^T and P V are summed in binary16, which GeForce tensor cores do at twice the rate of float32 sums
// (tensor_cores_halve_f32); the sums go into float32 every 64 dims of a score and every 32 keys of an output.  Each
// query is scaled by a power of two, and P too, so that no sum leaves binary16 (kQueryTop, kProbTop).
constexpr int kKeys = 32, kQueries = 16;
constexpr int kLoaders = 128;  // the block's threads that copy its tiles
constexpr int kSumSteps = 4;  // MMAs of 16 dims a binary16 sum of a score takes

// The binary16 tile holds a cache's values over 2^tile_shift, exactly: NVFP4's code times block scale (at most 6 x
// 448) would leave binary16's range in a sum; FP8's bytes have no conversion before sm_89 and come out of shifts over
// 2^8.  Under binary16 sums FP8's are over 2^8 too: values up to 448 would leave P room for probabilities of at most
// 4 (kProbTop), and the small ones of a long context's spread attention binary16 subnormals.
template <KvFormat F, bool Sum16>
__host__ __device__ constexpr int tile_shift() {
  if (F == KvFormat::nvfp4 || Sum16) return 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return 0;
#else
  return 8;
#endif
}
// The largest e with 2^e * most safely in binary16 (65504, less what rounding the factors adds).
constexpr int binary16_room(double most) {
  int e = 0;
  for (double x = 2 * most; x < 65000.; x *= 2) ++e;
  return e;
}
template <KvFormat F, bool Sum16>
constexpr double tile_most() {
  double most = F == KvFormat::nvfp4 ? 6. * 448. : 448.;
  for (int i = 0; i < tile_shift<F, Sum16>(); ++i) most /= 2;
  return most;
}
// |q| <= 2^kQueryTop: |q k| <= |q| |k|, and a key's 256 values have a norm of at most 16 times the largest.
template <KvFormat F, bool Sum16>
constexpr int kQueryTop = Sum16 ? binary16_room(16. * tile_most<F, Sum16>()) : 15;
// Each p times its value's scale is at most 2^kProbTop.
template <KvFormat F, bool Sum16>
constexpr int kProbTop = Sum16 ? binary16_room(kKeys * tile_most<F, Sum16>()) : 14;

template <int HD, KvFormat F>
constexpr int kRowBytes = F == KvFormat::nvfp4 ? HD / 2 + 16 : HD;  // a row's codes, then its chunk of block scales
// binary16 tiles: K's and V's apart (NVFP4 at head dim 128: three blocks an SM still fit), or one for both in turn
template <int HD, KvFormat F>
constexpr int kTiles = HD == 128 && F == KvFormat::nvfp4 ? 2 : 1;
// The warps that share a tile's conversion: kNarrow, and in passes with blocks enough for it kWide.  At head dim 128
// (`cuda_bench flash 32 2 65536 8192 128`) 12 take 9% off a prompt's passes on FP8 caches and 7% on NVFP4's on an RTX
// 5080; on an RTX 3090 they add 1% to FP8's and take 3% off NVFP4's.  At 256 (`24 4 65536 8192 256`) 8 take 10% and 9%
// off on the RTX 3090; on the RTX 5080 they add 3% to FP8's, whose passes keep kNarrow there, and take 2% off NVFP4's.
constexpr int kNarrow = 4;
template <int HD>
constexpr int kWide = HD == 256 ? 8 : 12;
template <int HD, KvFormat F>
constexpr size_t kSmem = size_t(kTiles<HD, F>) * kKeys * HD * sizeof(kv16) +
                         size_t(2) * 2 * kKeys * (kRowBytes<HD, F> + sizeof(float));

__device__ __forceinline__ float pow2_f32(int e) { return __int_as_float((e + 127) << 23); }
// 2^e for e <= 0, subnormal results too.
__device__ __forceinline__ float pow2_neg_f32(int e) {
  return e >= -126 ? pow2_f32(e) : (e >= -149 ? __int_as_float(1 << (e + 149)) : 0.f);
}
// The least e, -110 to 127, with 0 < x < 2^e.
__device__ __forceinline__ int exponent_above(float x) {
  return min(max(int((__float_as_uint(x) >> 23) & 0xFFu) - 126, -110), 127);
}
constexpr int kNoScale = -32768;  // no value scale yet: every one so far 0

// The dimension of a row that place i of a tile's row holds: NVFP4's codes are taken apart in pairs four apart.
template <KvFormat F>
__device__ __forceinline__ constexpr int tile_dim(int i) {
  return F == KvFormat::nvfp4 ? (i & ~7) | ((i & 1) << 2) | (i & 2) | ((i >> 2) & 1) : i;
}
// 16 codes of a row at `src` (their block's scale `sc`, NVFP4) as binary16 over 2^tile_shift, in tile order.
template <KvFormat F, bool Sum16>
__device__ __forceinline__ void convert16(const unsigned char* src, uint32_t sc, uint32_t w[8]) {
  if constexpr (F == KvFormat::nvfp4) {
    const uint2 c = *reinterpret_cast<const uint2*>(src);
    e2m1x8_to_f16x8_low(c.x, w);
    e2m1x8_to_f16x8_low(c.y, w + 4);
    uint32_t s[2];
    e4m3x4_to_f16bits_low(sc * 0x0101u, s);
    const uint32_t up = 0x74007400u;  // 2^14, of e2m1x8_to_f16x8_low
    const __half2 f = __hmul2(*reinterpret_cast<const __half2*>(&s[0]), *reinterpret_cast<const __half2*>(&up));
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const __half2 x = __hmul2(*reinterpret_cast<const __half2*>(&w[u]), f);
      w[u] = *reinterpret_cast<const uint32_t*>(&x);
    }
  } else {
    const uint4 c = *reinterpret_cast<const uint4*>(src);
    const uint32_t cw[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if constexpr (tile_shift<F, Sum16>() == 0) e4m3x4_to_f16bits(cw[u], w + 2 * u);
      else e4m3x4_to_f16bits_low(cw[u], w + 2 * u);
    }
  }
}

template <int HD, KvFormat F, bool Sum16, int WARPS>
__global__ void __launch_bounds__(32 * WARPS)
    k_flash_gqa_scaled(const float* __restrict__ q, KvRef kv, int nh, int nkv, int rows, float scale,
                       const DevParams* P, int pos_add, const float* __restrict__ gate, int ld_gate, Out out,
                       int ld_out, FlashWindow win, FlashSplit split) {
  static_assert(HD == 128 || HD == 256, "a tile's rows of 8 or 16 swizzled chunks, scores of one or two sums");
  constexpr bool NV = F == KvFormat::nvfp4;
  constexpr int NT = HD / 8, KQ = HD / 16, SG = kKeys / 8, RS = kRowBytes<HD, F>;
  constexpr int SH = tile_shift<F, Sum16>(), QTOP = kQueryTop<F, Sum16>, PTOP = kProbTop<F, Sum16>;
  constexpr int ROW = HD * int(sizeof(kv16));  // bytes of a tile's row, its 16-byte chunks swizzled by row & 7
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr bool APART = kTiles<HD, F> == 2;  // V's tile beside K's
  unsigned char* const tile = smem;             // K's, then (one tile) V's
  unsigned char* const raw = smem + size_t(kTiles<HD, F>) * kKeys * ROW;  // [2 buffers][K, V][kKeys][RS]
  auto row_scales = reinterpret_cast<float (*)[2][kKeys]>(raw + size_t(2) * 2 * kKeys * RS);  // [buffer][K, V][key]
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int group = nh / nkv, kvh = blockIdx.x;
  // The last rows see the most keys: they start first, the short blocks fill the tail.
  const int block0 = (int(gridDim.y) - 1 - int(blockIdx.y)) * WARPS * kQueries;
  const int query0 = block0 + (tid >> 5) * kQueries;
  const int row0 = query0 / group, row1 = (query0 + kQueries - 1) / group;  // the warp's rows: [row0, row1]
  const int row_at[2] = {(query0 + g) / group, (query0 + g + 8) / group};
  const int head_at[2] = {kvh * group + (query0 + g) % group, kvh * group + (query0 + g + 8) % group};
  const int base = P->position + pos_add;
  if (split.partial) {  // the prefix in parts, the last two of half a chunk; the last goes on over the pass's rows
    const int part = blockIdx.z, tail = split.count - 2, half = split.chunk / (2 * kKeys) * kKeys;
    win.k_lo = part <= tail ? part * split.chunk : tail * split.chunk + half;
    if (part + 1 < split.count) win.k_hi = win.k_lo + (part == tail ? half : split.chunk);
  }
  const int last_row = min(rows - 1, (block0 + WARPS * kQueries - 1) / group);
  const int kwin = min(base + last_row + 1, win.k_hi);  // the block's keys: [win.k_lo, kwin)
  const int key0 = win.k_lo / kKeys * kKeys;                             // the first tile's

  // A loading thread copies the same places of every tile: chunk cc of the rows cr, cr + CR, ... of K and of V, and for
  // NVFP4 one row's block scales (threads 0 to 2 kKeys - 1).
  constexpr int CC = (NV ? HD / 2 : HD) / 16, CR = kLoaders / CC, CN = kKeys / CR;
  static_assert(CC * CR == kLoaders && CN * CR == kKeys, "the loading threads take whole rows of chunks");
  const int pitch = NV ? int(KvRef::nvfp4_row(nkv, HD)) : nkv * HD;
  const int cc = tid % CC, cr = tid / CC;
  const uint8_t* const codes[2] = {static_cast<const uint8_t*>(kv.k) + size_t(kvh) * CC * 16 + 16 * cc,
                                   static_cast<const uint8_t*>(kv.v) + size_t(kvh) * CC * 16 + 16 * cc};
  const int scales_at = nkv * (HD / 2) + kvh * (HD / 16);  // NVFP4: a row's block scales of the KV head
  auto load = [&](int buf, int k0) {                       // keys from kwin on: zeros
    unsigned char* to = raw + size_t(buf) * 2 * kKeys * RS;
    const bool whole = k0 + kKeys <= kwin;
#pragma unroll
    for (int v = 0; v < 2 && tid < kLoaders; ++v) {
      const uint8_t* src = codes[v] + size_t(k0) * pitch;
      if (whole) {
#pragma unroll
        for (int u = 0; u < CN; ++u)
          cp_async16(to + (v * kKeys + cr + u * CR) * RS + 16 * cc, src + (cr + u * CR) * pitch);
      } else {
#pragma unroll
        for (int u = 0; u < CN; ++u) {
          const bool ok = k0 + cr + u * CR < kwin;
          cp_async16(to + (v * kKeys + cr + u * CR) * RS + 16 * cc, ok ? src + (cr + u * CR) * pitch : src, ok);
        }
      }
    }
    if (tid < 2 * kKeys) {
      const int v = tid / kKeys, r = tid % kKeys;
      const bool ok = k0 + r < kwin;
      const int key = ok ? k0 + r : k0;
      if constexpr (NV)
        cp_async16(to + tid * RS + HD / 2,
                   static_cast<const uint8_t*>(v ? kv.v : kv.k) + size_t(key) * pitch + (scales_at & ~15), ok);
      cp_async4(&row_scales[buf][v][r], (v ? kv.vscales(key) : kv.kscales(key)) + size_t(key) * nkv + kvh, ok);
    }
    cp_async_commit();
  };
  auto convert = [&](int buf, int v) {
#pragma unroll
    for (int i = tid; i < kKeys * (HD / 16); i += 32 * WARPS) {
      const int r = i / (HD / 16), b = i % (HD / 16);
      const unsigned char* src = raw + ((size_t(buf) * 2 + v) * kKeys + r) * RS;
      uint32_t w[8];
      if constexpr (NV) convert16<F, Sum16>(src + 8 * b, src[HD / 2 + (scales_at & 15) + b], w);
      else convert16<F, Sum16>(src + 16 * b, 0, w);
      unsigned char* to = tile + (APART && v ? size_t(kKeys) * ROW : 0) + size_t(r) * ROW;
      *reinterpret_cast<uint4*>(to + 16 * ((2 * b) ^ (r & 7))) = make_uint4(w[0], w[1], w[2], w[3]);
      *reinterpret_cast<uint4*>(to + 16 * ((2 * b + 1) ^ (r & 7))) = make_uint4(w[4], w[5], w[6], w[7]);
    }
  };
  if (win.k_lo < kwin) load(0, key0);

  uint32_t qa[KQ][4];  // the queries as A fragments, each times a power of two
  float unit[2];       // what a score times its key's scale is multiplied by: that power and the tile's undone, log2(e)
  {
    float fit[2];
    const float* at[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      at[half] = row_at[half] < rows ? q + (size_t(row_at[half]) * nh + head_at[half]) * HD : nullptr;
      float n2 = 0.f;
      if (at[half])
#pragma unroll 1
        for (int d = 2 * t; d < HD; d += 8)
          n2 = __fmaf_rn(at[half][d], at[half][d], __fmaf_rn(at[half][d + 1], at[half][d + 1], n2));
      n2 += __shfl_xor_sync(0xffffffffu, n2, 1);
      n2 += __shfl_xor_sync(0xffffffffu, n2, 2);
      const int e = int((__float_as_uint(n2) >> 23) & 0xFFu) - 127;  // |q|^2 < 2^(e + 1)
      const int k = max(min(QTOP - ((e + 2) >> 1), 100), -100);
      fit[half] = pow2_f32(k);
      unit[half] = scale * 1.4426950408889634f * pow2_f32(SH - k);
    }
#pragma unroll
    for (int kq = 0; kq < KQ; ++kq)
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        const int half = x & 1, i = 16 * kq + 2 * t + 8 * (x >> 1);
        qa[kq][x] = at[half] ? pack_f16(at[half][tile_dim<F>(i)] * fit[half], at[half][tile_dim<F>(i + 1)] * fit[half])
                             : 0u;
      }
  }
  // The online softmax: each query's maximum (of scores before `unit`) and exponent above the value scales so far, the
  // lane's share of its sum, and the output over 2^(ve - PTOP + SH).
  float o[NT][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  int ve[2] = {kNoScale, kNoScale};
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  auto carry = [&](bool store) {  // FlashWindow::state, exact both ways
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (row_at[half] >= rows) continue;
      float* p = win.state + (size_t(row_at[half]) * nh + head_at[half]) * kFlashStateFloats(HD);
      if (store) {
        if (t == 0) p[0] = m[half], p[5] = __int_as_float(ve[half]);
        p[1 + t] = l[half];
      } else {
        m[half] = p[0], ve[half] = __float_as_int(p[5]), l[half] = p[1 + t];
      }
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& x = p[8 + n * 8 + 2 * t + e];
          if (store) x = o[n][2 * half + e];
          else o[n][2 * half + e] = x;
        }
    }
  };
  if (!win.first) carry(false);

  const uint32_t tile_s = static_cast<uint32_t>(__cvta_generic_to_shared(tile));
  for (int k0 = key0; k0 < kwin; k0 += kKeys) {
    const int buf = (k0 - key0) / kKeys & 1;
    if constexpr (APART) {
      cp_async_wait<0>();
      __syncthreads();  // the tile is in; every warp is done with the tile before (its row scales too) and the tiles
      if (k0 + kKeys < kwin) load(buf ^ 1, k0 + kKeys);
      convert(buf, 0);
      convert(buf, 1);
    } else {
      if (k0 + kKeys < kwin) {
        load(buf ^ 1, k0 + kKeys);  // the tile before is converted: its buffer is free
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      convert(buf, 0);
    }
    __syncthreads();
    const bool sees = row0 < rows && base + min(row1, rows - 1) >= k0;  // some query of the warp a key of the tile
    uint32_t pa[2][4];
    if (sees) {
      float s[SG][4];
      uint32_t s16[SG][2];
#pragma unroll
      for (int j = 0; j < SG; ++j) s16[j][0] = s16[j][1] = 0u, s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
      const uint32_t row = tile_s + (lane & 7) * ROW, swizzle = 16u * (((lane >> 3) & 1) ^ (lane & 7));
#pragma unroll
      for (int kq = 0; kq < KQ; ++kq) {
#pragma unroll
        for (int j = 0; j < SG; j += 2) {  // key groups j and j + 1 in one load
          uint32_t b[4];
          ldmatrix_x4_s(b, row + (j + (lane >> 4)) * 8 * ROW + (((32u * kq) & 127u) ^ swizzle) + ((32u * kq) & ~127u));
          if constexpr (Sum16) {
            mma_f16_sum16(s16[j], qa[kq], b);
            mma_f16_sum16(s16[j + 1], qa[kq], b + 2);
          } else {
            mma_f16(s[j], qa[kq], b);
            mma_f16(s[j + 1], qa[kq], b + 2);
          }
        }
        if (Sum16 && (kq + 1) % kSumSteps == 0) {
#pragma unroll
          for (int j = 0; j < SG; ++j) {
            add_f16x2(s[j], s16[j]);
            s16[j][0] = s16[j][1] = 0u;
          }
        }
      }
      auto row_scale = [&](int v, int j, int e) { return row_scales[buf][v][j * 8 + 2 * t + e]; };
#pragma unroll
      for (int j = 0; j < SG; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float k = row_scale(0, j, e);
          s[j][e] *= k;
          s[j][2 + e] *= k;
        }
      // All: every query of the warp sees every key of the tile.  The same operations without the mask's tests, so a
      // query's bits do not depend on which of the two its warp runs.
      auto softmax = [&](auto all) {
        constexpr bool All = decltype(all)::value;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int seen = row_at[half] < rows ? min(base + row_at[half] + 1, kwin) : 0;  // its keys: [0, seen)
          float most = -INFINITY, vmost = 0.f;
#pragma unroll
          for (int j = 0; j < SG; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              float& x = s[j][2 * half + e];
              const bool keep = All || k0 + j * 8 + 2 * t + e < seen;
              if (!keep) x = -INFINITY;
              most = fmaxf(most, x);
              vmost = fmaxf(vmost, keep ? fabsf(row_scale(1, j, e)) : 0.f);
            }
          // Past the first tiles a tile seldom has a new maximum or a larger value scale: one vote skips the update,
          // which for a query without either changes nothing (times 1).
          const float below = ve[half] != kNoScale ? pow2_f32(ve[half]) : 0.f;
          if (__any_sync(0xffffffffu, !(most < m[half] && isfinite(m[half])) || (vmost > 0.f && vmost >= below))) {
            most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 1));
            most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
            vmost = fmaxf(vmost, __shfl_xor_sync(0xffffffffu, vmost, 1));
            vmost = fmaxf(vmost, __shfl_xor_sync(0xffffffffu, vmost, 2));
            const float mnew = fmaxf(m[half], most);
            float rescale = mnew == -INFINITY ? 1.f : ex2_ftz(__fmul_rn(__fsub_rn(m[half], mnew), unit[half]));
            m[half] = mnew;
            l[half] = __fmul_rn(l[half], rescale);
            const int e = vmost > 0.f ? exponent_above(vmost) : kNoScale;
            if (e > ve[half]) {
              if (ve[half] != kNoScale) rescale *= pow2_neg_f32(ve[half] - e);
              ve[half] = e;
            }
            if (__any_sync(0xffffffffu, rescale != 1.f)) {
#pragma unroll
              for (int n = 0; n < NT; ++n) {
                o[n][2 * half] = __fmul_rn(o[n][2 * half], rescale);
                o[n][2 * half + 1] = __fmul_rn(o[n][2 * half + 1], rescale);
              }
            }
          }
          const float ps = ve[half] != kNoScale ? pow2_f32(PTOP - ve[half]) : 1.f;
#pragma unroll
          for (int j = 0; j < SG; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              float& x = s[j][2 * half + e];
              x = !All && x == -INFINITY ? 0.f : ex2_ftz(__fmul_rn(__fsub_rn(x, m[half]), unit[half]));
              l[half] = __fadd_rn(l[half], x);
              // a key not seen may have a value scale past ve: 0, not 0 times infinity
              x = !All && x == 0.f ? 0.f : __fmul_rn(x, __fmul_rn(row_scale(1, j, e), ps));
            }
        }
      };
      if (base + row0 >= k0 + kKeys - 1 && k0 + kKeys <= kwin && row1 < rows) softmax(std::true_type{});
      else softmax(std::false_type{});
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        pa[i][0] = pack_f16(s[2 * i][0], s[2 * i][1]);
        pa[i][1] = pack_f16(s[2 * i][2], s[2 * i][3]);
        pa[i][2] = pack_f16(s[2 * i + 1][0], s[2 * i + 1][1]);
        pa[i][3] = pack_f16(s[2 * i + 1][2], s[2 * i + 1][3]);
      }
    }
    if constexpr (!APART) {
      __syncthreads();
      convert(buf, 1);
      __syncthreads();
    }
    if (sees) {
      const uint32_t row = tile_s + (APART ? kKeys * ROW : 0) + (lane & 15) * ROW,
                     swizzle = 16u * ((lane >> 4) ^ (lane & 7));
#pragma unroll
      for (int n = 0; n < NT; n += 2) {  // value columns 8 n to 8 n + 15
        uint32_t c[2][2] = {{0u, 0u}, {0u, 0u}};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint32_t b[4];
          ldmatrix_x4_t_s(b, row + i * 16 * ROW + (((16u * n) & 127u) ^ swizzle) + ((16u * n) & ~127u));
          if constexpr (Sum16) {
            mma_f16_sum16(c[0], pa[i], b);
            mma_f16_sum16(c[1], pa[i], b + 2);
          } else {
            mma_f16(o[n], pa[i], b);
            mma_f16(o[n + 1], pa[i], b + 2);
          }
        }
        if constexpr (Sum16) {
          add_f16x2(o[n], c[0]);
          add_f16x2(o[n + 1], c[1]);
        }
      }
    }
  }
  if (!win.last) {
    carry(true);
    return;
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int row = row_at[half], head = head_at[half];
    if (row >= rows) continue;
    float inv = (sum > 0.f ? 1.f / sum : 0.f) * pow2_f32(SH - PTOP);
    if (ve[half] != kNoScale) inv *= pow2_f32(ve[half]);
    float* partial = nullptr;
    if (split.partial) {
      partial = split.partial + ((size_t(row) * nh + head) * split.count + blockIdx.z) * (HD + 2);
      if (t == 0) partial[0] = m[half] * unit[half], partial[1] = sum;
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int d = tile_dim<F>(n * 8 + 2 * t + e);
        float v = o[n][2 * half + e] * inv;
        if (partial) {
          partial[2 + d] = v;
        } else {
          if (gate) v *= 1.f / (1.f + __expf(-gate[size_t(row) * ld_gate + head * HD + d]));
          put(out, size_t(row) * ld_out + head * HD + d, (size_t(row) * nh + head) * HD + d, v);
        }
      }
  }
}

// The parts of a query's softmax as one, in the keys' order: each thread an output column.
template <int HD>
__global__ void k_flash_gqa_combine(const float* __restrict__ partial, int nh, int count,
                                    const float* __restrict__ gate, int ld_gate, Out out, int ld_out) {
  pdl_trigger();
  const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
  const float* p = partial + (size_t(row) * nh + h) * count * (HD + 2);
  __shared__ float factors[kFlashGqaMaxSplits];
  if (d < 32) {
    const float score = d < count ? p[d * (HD + 2)] : -INFINITY;
    float max_score = score;
#pragma unroll
    for (int stride = kFlashGqaMaxSplits / 2; stride > 0; stride >>= 1)
      max_score = fmaxf(max_score, __shfl_xor_sync(0xffffffffu, max_score, stride));
    const float mass = score == -INFINITY ? 0.f : p[d * (HD + 2) + 1] * exp2f(score - max_score);
    float sum = 0.f;
    for (int s = 0; s < count; ++s) sum += __shfl_sync(0xffffffffu, mass, s);
    if (d < count) factors[d] = mass * (sum > 0.f ? 1.f / sum : 0.f);
  }
  __syncthreads();
  float value = 0.f;
  for (int s = 0; s < count; ++s)
    value += p[s * (HD + 2) + 2 + d] * factors[s];
  if (gate) value *= 1.f / (1.f + __expf(-gate[size_t(row) * ld_gate + h * HD + d]));
  put(out, size_t(row) * ld_out + h * HD + d, size_t(row) * nh * HD + h * HD + d, value);
}

template <int HD, KvFormat F, bool Sum16>
void launch(const float* q, const KvRef& kv, int nh, int nkv, int rows, float scale, const DevParams* P, int pos_add,
            const float* gate, int ld_gate, Out out, int ld_out, cudaStream_t st, const FlashWindow& win,
            const FlashSplit& split) {
  constexpr size_t smem = kSmem<HD, F>;
  const int queries = rows * (nh / nkv);
  auto go = [&](auto w) {
    constexpr int warps = decltype(w)::value;
    auto kernel = k_flash_gqa_scaled<HD, F, Sum16, warps>;
    static const bool attr = set_dynamic_smem(kernel, smem);
    (void)attr;
    kernel<<<dim3(nkv, ceil_div(queries, warps * kQueries), split.count), 32 * warps, smem, st>>>(
        q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, win, split);
  };
  constexpr int wide = kWide<HD>;
  if (HD == 128 || F == KvFormat::nvfp4 || compiled_arch() < 89) {
    // Two waves of wide blocks or more: fewer would leave SMs idle that narrow ones fill.
    static ResidentCache resident;
    const int wave = resident.get(k_flash_gqa_scaled<HD, F, Sum16, wide>, 32 * wide, smem);
    if (int64_t(nkv) * split.count * (queries / (wide * kQueries)) >= 2 * int64_t(wave))
      return go(std::integral_constant<int, wide>{});
  }
  go(std::integral_constant<int, kNarrow>{});
}
}  // namespace

bool attention_flash_scaled(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale,
                            const DevParams* P, const float* gate, int ld_gate, const Out& out, int ld_out,
                            const Launch& L, int pos_add, const FlashWindow& win, const FlashSplit& split) {
  if (!kv.scaled() || (hd != 128 && hd != 256) || nkv <= 0 || nh % nkv || win.sinks || win.sliding || win.ring)
    return false;
  if (attention_flash_fp8(q, kv, nh, nkv, hd, rows, scale, P, gate, ld_gate, out, ld_out, L, pos_add, win, split))
    return true;
  const int sums = opts(L).flash_sums;
  const bool sum16 = sums ? sums == 16 : tensor_cores_halve_f32();
  auto go = [&](auto dim, auto nvfp4, auto s16) {
    launch<decltype(dim)::value, decltype(nvfp4)::value ? KvFormat::nvfp4 : KvFormat::fp8, decltype(s16)::value>(
        q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, L.st, win, split);
  };
  auto by_sums = [&](auto dim, auto nvfp4) {
    if (sum16) go(dim, nvfp4, std::true_type{});
    else go(dim, nvfp4, std::false_type{});
  };
  auto by_format = [&](auto dim) {
    if (kv.nvfp4()) by_sums(dim, std::true_type{});
    else by_sums(dim, std::false_type{});
  };
  if (hd == 256) by_format(std::integral_constant<int, 256>{});
  else by_format(std::integral_constant<int, 128>{});
  return true;
}

bool attention_flash_gqa_split(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, int prefix, int count,
                               float scale, const DevParams* P, const float* gate, int ld_gate, float* out_f,
                               int ld_out, float* partial, const Launch& L, int pos_add) {
  if (L.round_rows || !kv.fp8() || kv.ring || kv.scale_split != INT_MAX || hd != 256 || !partial || count < 2 ||
      count > kFlashGqaMaxSplits || prefix < count * kAttnMinSplitKeys)
    return false;
  // The last chunk in two, so that its short blocks fill the places left at a wave's end.  Every cut is the prefix's
  // alone: the last part takes the pass's own keys too.  Chunks of whole kFlashWindowAlign keys: a tile of every
  // grouped kernel's (k_flash_gqa_fp8's too) starts on each.
  const FlashSplit split{partial, count, ceil_div(prefix, (count - 1) * kFlashWindowAlign) * kFlashWindowAlign};
  if (!attention_flash_scaled(q, kv, nh, nkv, hd, rows, scale, P, nullptr, 0, Out{}, 0, L, pos_add, FlashWindow{},
                              split))
    return false;
  const Out out = out_f ? Out{out_f, nullptr, nullptr} : split_out(L, rows, nh * hd);
  k_flash_gqa_combine<256><<<dim3(nh, rows), hd, 0, L.st>>>(partial, nh, count, gate, ld_gate, out, ld_out);
  return true;
}

}  // namespace flyx::cuda
