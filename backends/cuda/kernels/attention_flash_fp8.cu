// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill attention over FP8 and NVFP4 caches on FP8 tensor cores (KernelOptions::flash_fp8) at head dims 128 and 256.
#include <climits>
#include <type_traits>
#include "backends/cuda/kernels/attention_prefill.h"
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/mma_e4m3.cuh"
#include "backends/cuda/kernels/flash_packed.cuh"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {
namespace {

using kv_storage::KvFormat;

// 128 or 192 queries of one KV head a block (flash_packed.cuh), key tiles of 64 on absolute positions (windows and
// split parts start on multiples of kFlashWindowAlign).  The cache's e4m3 bytes go into mma.m16n8k32 as they are, the
// query and P rounded to e4m3, and the products summed in binary16, which GeForce tensor cores do at twice the rate of
// float32 sums and, on e4m3, twice that of binary16 inputs.  An FP8 tile is not converted: K's and V's bytes are read
// where cp.async leaves them, a key's 16-byte chunks swizzled by key & 7.  The queries' A fragments live in shared
// memory too (a lane reads back only its own), which keeps head dim 256 within 255 registers and without spills. What
// bounds the speed is the instructions beside the MMAs (the moves of binary16 sums into float32 above all), so a sum
// covers as much as binary16 holds: a whole score, a tile's P V.
//
// Q K^T: each query times the power of two that takes its norm to at most kE4m3QueryNorm, then rounded to e4m3 (the
// rounding the reference makes first); a score is one binary16 sum over the head's dims, moved into float32 once: a
// key's bytes have a norm of at most 16 x 448, so no partial sum leaves binary16.
// P V: a key's slot in P's A fragment is (2 t, 2 t + 1, 2 t + 8, 2 t + 9)[i] at 4 t + i (+16 for the second half) of
// its 32 keys, the keys a lane holds of the scores, so P needs no shuffle; V's B fragments read the same keys from
// ldmatrix.trans words (two byte_perms a pair of output dims).  Each query's p times its key's value scale, over the
// tile, is scaled to add up to kE4m3ProbSum and rounded to e4m3: 448 times their sum stays in binary16, and a key that
// carries a share of the tile's mass keeps e4m3's precision.  A tile's sums go into float32 at once.
//
// An NVFP4 value, its e2m1 code times its block's e4m3 scale (at most 6 x 448), goes in over kNvfp4Over, rounded to
// e4m3: exact for a code that is a power of two, five significant bits to four for the others (1.5, 3, 6).  A block
// scale has eight such magnitudes, in a table of the 256 scales in shared memory, which one byte_perm looks four codes
// up in.  The block's warps convert a tile once, into one e4m3 tile, K's and after the softmax V's: with two the
// blocks of head dim 128 would take more shared memory than FP8's, two of which fill an SM's.
constexpr int kKeys = 64;
constexpr int kLoaders = 256;  // the block's threads that copy its tiles
// A block's warps: kNarrow, and kWide at head dim 128 where an SM holds as many such blocks (sm_120 two), the tiles
// then loaded and converted for half as many queries more: RTX 5080, `cuda_bench flash 32 2 65536 8192 128 0 8`, 17%
// (FP8) and 8% (NVFP4) off a prompt's passes; one block of 16 or 20 is slower.
constexpr int kNarrow = 8, kWide = 12;
constexpr float kNvfp4Over = 8.f;
static_assert(kFlashWindowAlign % kKeys == 0, "windows and split parts start on a tile");

template <int HD, KvFormat F>
using Tiles = FlashCodeTiles<HD, F, kKeys, kLoaders, F == KvFormat::fp8>;
template <int HD, int WARPS>
constexpr size_t kQueryBytes = size_t(WARPS) * (HD / 32) * 32 * sizeof(uint4);  // [warp][32-dim step][lane]
template <int HD, KvFormat F>  // NVFP4: the e4m3 tile [key][HD] and the scales' magnitudes
constexpr size_t kConvertBytes = F == KvFormat::nvfp4 ? size_t(kKeys) * HD + 256 * sizeof(uint2) : 0;
template <int HD, KvFormat F, int WARPS>
constexpr size_t kSmemFp8 =
    Tiles<HD, F>::kBytes + kQueryBytes<HD, WARPS> + Tiles<HD, F>::kScaleBytes + kConvertBytes<HD, F>;

// The eight magnitudes of an e2m1 code (0, 0.5, 1, 1.5, 2, 3, 4, 6) times the e4m3 scale `byte` over kNvfp4Over, as
// e4m3 bytes in the codes' order.
__device__ __forceinline__ uint2 e2m1_magnitudes(uint32_t byte) {
  const uint32_t e = (byte >> 3) & 15u, m = byte & 7u;
  const float s = (e ? float(8u + m) * __int_as_float(int(e + 117u) << 23) : float(m) * 0x1p-9f) * (1.f / kNvfp4Over);
  return make_uint2(pack_e4m3x4(0.f, 0.5f * s, s, 1.5f * s), pack_e4m3x4(2.f * s, 3.f * s, 4.f * s, 6.f * s));
}
// Eight e2m1 codes (nibble i: value i) as e4m3 bytes, by their block scale's magnitudes.
__device__ __forceinline__ uint2 e2m1x8_to_e4m3(uint32_t w, uint2 magnitudes) {
  const uint32_t even = w << 4;  // a byte's top bit: the sign of code 2 b; w's own: of code 2 b + 1
  return make_uint2(__byte_perm(magnitudes.x, magnitudes.y, w & 0x7777u) |
                        (__byte_perm(even, w, 0x5140u) & 0x80808080u),
                    __byte_perm(magnitudes.x, magnitudes.y, (w >> 16) & 0x7777u) |
                        (__byte_perm(even, w, 0x7362u) & 0x80808080u));
}

template <int HD, KvFormat F, int WARPS>
__global__ void __launch_bounds__(32 * WARPS)
    k_flash_gqa_fp8(const float* __restrict__ q, KvRef kv, int nh, int nkv, int rows, float scale, const DevParams* P,
                    int pos_add, const float* __restrict__ gate, int ld_gate, Out out, int ld_out, FlashWindow win,
                    FlashSplit split) {
  static_assert(HD == 128 || HD == 256, "rows of 8 or 16 chunks, a key's norm within 16 x 448");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  __trap();
#else
  constexpr int KS = HD / 32;    // the 32-dim steps of a score
  constexpr int CH = HD / 16;    // a row's 16-byte chunks; the output's 16-dim chunks
  constexpr int SG = kKeys / 8;  // a tile's 8-key groups
  constexpr bool NV = F == KvFormat::nvfp4;
  constexpr float OVER = NV ? kNvfp4Over : 1.f;  // the e4m3 values are the cache's over it
  pdl_trigger();
  const FlashPackedBlock<kKeys, WARPS> block(nh, nkv, rows, P->position + pos_add, win, split);
  const FlashPackedLane& at = block.at;
  const int tid = threadIdx.x, lane = tid & 31, t = lane & 3, kwin = block.kwin, key0 = block.key0;
  // the tiles as cached (FP8's swizzled, as in the e4m3 tile), the queries, the row scales, NVFP4's conversion
  extern __shared__ __align__(16) unsigned char smem[];
  uint4* const qs = reinterpret_cast<uint4*>(smem + Tiles<HD, F>::kBytes) + (tid >> 5) * KS * 32;  // [step][lane]
  const Tiles<HD, F> tiles{kv, nkv, block.kvh, smem,
                           reinterpret_cast<float (*)[2][kKeys]>(smem + Tiles<HD, F>::kBytes + kQueryBytes<HD, WARPS>)};
  uint2* const magnitudes = reinterpret_cast<uint2*>(tiles.row_scales + 2);              // NVFP4: [block scale]
  unsigned char* const tile = reinterpret_cast<unsigned char*>(magnitudes + 256);  // NVFP4: [key][HD]
  auto convert = [&](int buf, int v) {  // NVFP4: K or V of a buffer into the e4m3 tile
#pragma unroll
    for (int i = tid; i < kKeys * (HD / 16); i += 32 * WARPS) {
      const int r = i / (HD / 16), c = i % (HD / 16);
      const unsigned char* src = tiles.row(buf, v, r);
      const uint2 w = *reinterpret_cast<const uint2*>(src + 8 * c);
      const uint2 by = magnitudes[tiles.block_scale(src, c)];
      const uint2 lo = e2m1x8_to_e4m3(w.x, by), hi = e2m1x8_to_e4m3(w.y, by);
      *reinterpret_cast<uint4*>(tile + r * HD + 16 * (c ^ (r & 7))) = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
  };
  if constexpr (NV) {
    static_assert(kLoaders == 256, "a thread a block scale");
    if (tid < kLoaders) magnitudes[tid] = e2m1_magnitudes(tid);
  }
  if (win.k_lo < kwin) tiles.load(0, key0, kwin);

  // The queries as A fragments: a lane's dims 32 s + 4 t .. + 3 (words 0, 1: rows g, g + 8) and 32 s + 16 + 4 t .. + 3
  // (words 2, 3) at qs[s][lane], each query times its power of two.
  float unit[2];  // what a score times its key's scale is multiplied by: that power undone, the scale, log2(e)
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = at.row(half);
    float fit;
    e4m3_query_fragments<CH>(
        row < rows ? q + (size_t(row) * nh + at.head(half)) * HD + 4 * t : nullptr, half, scale * OVER,
        [&](int s) { return reinterpret_cast<uint32_t*>(&qs[s * 32 + lane]); }, &fit, &unit[half]);
  }
  // The online softmax: each query's maximum (of scores before `unit`), the lane's share of its sum, and its output:
  // o[c][half][i] is dim 16 c + 4 t + i of row g (half 0) or g + 8.
  float o[CH][2][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
  for (int c = 0; c < CH; ++c)
#pragma unroll
    for (int half = 0; half < 2; ++half) o[c][half][0] = o[c][half][1] = o[c][half][2] = o[c][half][3] = 0.f;
  if (!win.first) flash_state(false, win.state, nh, HD, rows, at, o, m, l);

  for (int k0 = key0; k0 < kwin; k0 += kKeys) {
    const int buf = (k0 - key0) / kKeys & 1;
    if constexpr (NV) {
      if (k0 + kKeys < kwin) {
        tiles.load(buf ^ 1, k0 + kKeys, kwin);  // the tile before is converted: its buffer is free
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();  // the tile landed, and every warp is done with V's e4m3 tile
      convert(buf, 0);
      __syncthreads();
    } else {
      cp_async_wait<0>();
      __syncthreads();  // the tile landed, and every warp is done with the other buffer
      if (k0 + kKeys < kwin) tiles.load(buf ^ 1, k0 + kKeys, kwin);
    }
    if (!block.sees(k0, rows)) {
      if constexpr (NV) {
        __syncthreads();
        convert(buf, 1);
        __syncthreads();
      }
      continue;
    }
    const unsigned char* const kt = NV ? tile : tiles.row(buf, 0, 0);
    const unsigned char* const vt = NV ? tile : tiles.row(buf, 1, 0);

    // S = Q K^T: s[j] holds keys 8 j + 2 t (+1) of rows g (0, 1) and g + 8 (2, 3).
    float s[SG][4];
    {
      uint32_t c16[SG][2];
#pragma unroll
      for (int j = 0; j < SG; ++j) c16[j][0] = c16[j][1] = 0u;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint4 qv = qs[ks * 32 + lane];
        const uint32_t qa[4] = {qv.x, qv.y, qv.z, qv.w};
        e4m3_add_key_products<HD>(c16, qa, kt, ks, lane);
      }
      e4m3_products_to_f32(s, c16);
    }
    auto row_scale = [&](int v, int j, int e) { return tiles.row_scales[buf][v][j * 8 + 2 * t + e]; };
#pragma unroll
    for (int j = 0; j < SG; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float k = row_scale(0, j, e);
        s[j][e] *= k;
        s[j][2 + e] *= k;
      }

    // The online softmax, then P times the value scales, scaled to kE4m3ProbSum a query, as e4m3.  All: every query of
    // the warp sees every key of the tile, the same operations without the mask's tests.
    float alpha[2], undo[2];
    auto softmax = [&](auto all) {
      constexpr bool All = decltype(all)::value;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int seen = at.row(half) < rows ? min(block.base + at.row(half) + 1, kwin) : 0;  // its keys: [0, seen)
        float most = -INFINITY;
#pragma unroll
        for (int j = 0; j < SG; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& x = s[j][2 * half + e];
            if (!All && k0 + j * 8 + 2 * t + e >= seen) x = -INFINITY;
            most = fmaxf(most, x);
          }
        most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 1));
        most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
        const float mnew = fmaxf(m[half], most);
        alpha[half] = mnew == m[half] ? 1.f : ex2_ftz(__fmul_rn(__fsub_rn(m[half], mnew), unit[half]));
        m[half] = mnew;
        float sum = 0.f, mass = 0.f;
#pragma unroll
        for (int j = 0; j < SG; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& x = s[j][2 * half + e];
            const float p = !All && x == -INFINITY ? 0.f : ex2_ftz(__fmul_rn(__fsub_rn(x, mnew), unit[half]));
            sum = __fadd_rn(sum, p);
            x = __fmul_rn(p, row_scale(1, j, e));
            mass = __fadd_rn(mass, fabsf(x));
          }
        l[half] = __fadd_rn(__fmul_rn(l[half], alpha[half]), sum);
        undo[half] = e4m3_fit_probs(s, half, mass, OVER);
      }
    };
    if (block.sees_all(k0, rows)) softmax(std::true_type{});
    else softmax(std::false_type{});
    uint32_t pa[kKeys / 32][4];
    e4m3_prob_fragments(pa, s);
    flash_rescale(at, o, alpha);
    if constexpr (NV) {
      __syncthreads();  // every warp is done with K's e4m3 tile and the row scales
      convert(buf, 1);
      __syncthreads();
    }
    e4m3_add_values<HD>(o, pa, vt, undo, lane);
  }
  if (!win.last) {
    flash_state(true, win.state, nh, HD, rows, at, o, m, l);
    return;
  }
  flash_packed_out<HD>(out, ld_out, nh, rows, gate, ld_gate, split, at, o, l, m, unit,
                       [](int, float inv) { return inv; }, [](int column) { return column; });
#endif
}

// False (nothing launched) where the device refuses the block's shared memory, which at both head dims is past the
// 48 KB a block has without opting in.
template <int HD, KvFormat F>
bool launch(const float* q, const KvRef& kv, int nh, int nkv, int rows, float scale, const DevParams* P, int pos_add,
            const float* gate, int ld_gate, const Out& out, int ld_out, cudaStream_t st, const FlashWindow& win,
            const FlashSplit& split) {
  auto go = [&](auto w) {
    constexpr int warps = decltype(w)::value;
    auto kernel = k_flash_gqa_fp8<HD, F, warps>;
    constexpr size_t smem = kSmemFp8<HD, F, warps>;
    static const bool fits = set_dynamic_smem(kernel, smem);
    if (!fits) return false;
    kernel<<<dim3(nkv, ceil_div(rows * (nh / nkv), warps * 16), split.count), 32 * warps, smem, st>>>(
        q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, win, split);
    return true;
  };
  if constexpr (HD == 128) {
    static const bool wide =
        resident_blocks(k_flash_gqa_fp8<HD, F, kWide>, 32 * kWide, kSmemFp8<HD, F, kWide>) >=
        resident_blocks(k_flash_gqa_fp8<HD, F, kNarrow>, 32 * kNarrow, kSmemFp8<HD, F, kNarrow>);
    if (wide && go(std::integral_constant<int, kWide>{})) return true;
  }
  return go(std::integral_constant<int, kNarrow>{});
}
}  // namespace

bool attention_flash_fp8(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale, const DevParams* P,
                         const float* gate, int ld_gate, const Out& out, int ld_out, const Launch& L, int pos_add,
                         const FlashWindow& win, const FlashSplit& split) {
  if (!opts(L).flash_fp8 || !kv.scaled() || (hd != 128 && hd != 256) || nkv <= 0 || nh % nkv || win.sinks ||
      win.sliding || win.ring)
    return false;
  auto go = [&](auto dim, auto nvfp4) {
    return launch<decltype(dim)::value, decltype(nvfp4)::value ? KvFormat::nvfp4 : KvFormat::fp8>(
        q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, L.st, win, split);
  };
  auto by_format = [&](auto dim) { return kv.nvfp4() ? go(dim, std::true_type{}) : go(dim, std::false_type{}); };
  return hd == 256 ? by_format(std::integral_constant<int, 256>{}) : by_format(std::integral_constant<int, 128>{});
}

}  // namespace flyx::cuda
