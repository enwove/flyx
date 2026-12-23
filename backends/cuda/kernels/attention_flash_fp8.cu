// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill attention over FP8 caches on FP8 tensor cores (KernelOptions::flash_fp8) at head dims 128 and 256.
#include <climits>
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

// 128 queries of one KV head a block, 16 a warp, (row, head) pairs in order; key tiles of 64 on absolute positions
// (windows and split parts start on multiples of kFlashWindowAlign); a query computed alone in its warp, so its bits
// depend neither on its pass's rows nor on where they start.  The cache's e4m3 bytes go into mma.m16n8k32 as they
// are, the query and P rounded to e4m3, and the products summed in binary16, which GeForce tensor cores do at twice
// the rate of float32 sums and, on e4m3, twice that of binary16 inputs.  No tile is converted: K's and V's bytes are
// read where cp.async leaves them, a key's 16-byte chunks swizzled by key & 7.  The queries' A fragments live in shared
// memory too (a lane reads back only its own), which keeps head dim 256 within 255 registers and without spills.
// What bounds the speed is the instructions beside the MMAs (the moves of binary16 sums into float32 above all), so a
// sum covers as much as binary16 holds: a whole score, a tile's P V.
//
// Q K^T: each query times the power of two that takes its norm to at most kQueryNorm, then rounded to e4m3 (the
// rounding the reference makes first); a score is one binary16 sum over the head's dims, moved into float32 once: a
// key's bytes have a norm of at most 16 x 448, so no partial sum leaves binary16.
// P V: a key's slot in P's A fragment is (2 t, 2 t + 1, 2 t + 8, 2 t + 9)[i] at 4 t + i (+16 for the second half) of
// its 32 keys, the keys a lane holds of the scores, so P needs no shuffle; V's B fragments read the same keys from
// ldmatrix.trans words (two byte_perms a pair of output dims).  Each query's p times its key's value scale, over the
// tile, is scaled to add up to kProbSum and rounded to e4m3: 448 times their sum stays in binary16, and a key that
// carries a share of the tile's mass keeps e4m3's precision.  A tile's sums go into float32 at once.
constexpr int kKeys = 64, kQueries = 16, kWarps = 8;
static_assert(kFlashWindowAlign % kKeys == 0, "windows and split parts start on a tile");
constexpr float kQueryNorm = 8.f;   // 2^3: (8 + its e4m3 rounding) x 16 x 448 < 65504
constexpr float kProbSum = 128.f;   // (128 + its e4m3 rounding) x 448 < 65504
constexpr float kProbFloor = 1e-30f;  // a tile whose p v-scale sum is below it adds nothing (its inverse stays finite)

template <int HD>
constexpr size_t kTilesBytes = size_t(2) * 2 * kKeys * HD;  // [buffer][K, V][key][HD]
template <int HD>
constexpr size_t kQueryBytes = size_t(kWarps) * (HD / 32) * 32 * sizeof(uint4);  // [warp][32-dim step][lane]
template <int HD>
constexpr size_t kSmemFp8 = kTilesBytes<HD> + kQueryBytes<HD> + size_t(2) * 2 * kKeys * sizeof(float);

__device__ __forceinline__ float pow2_f32(int e) { return __int_as_float((e + 127) << 23); }

// D += A B on mma.m16n8k32: e4m3 inputs, binary16 accumulators two to a register.
__device__ __forceinline__ void mma_e4m3_sum16(uint32_t* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  (void)c, (void)a, (void)b;
  __trap();
#endif
}

// Four values as e4m3 bytes (nearest, saturated to 448), the first in the lowest.
__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

template <int HD>
__global__ void __launch_bounds__(32 * kWarps)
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
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* const raw = smem;  // [buffer][K, V][key][HD], chunk c of key r at 16 (c ^ (r & 7))
  uint4* const qs = reinterpret_cast<uint4*>(smem + kTilesBytes<HD>) + (threadIdx.x >> 5) * KS * 32;  // [step][lane]
  auto row_scales = reinterpret_cast<float (*)[2][kKeys]>(smem + kTilesBytes<HD> + kQueryBytes<HD>);  // [buffer][K, V][key]
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int group = nh / nkv, kvh = blockIdx.x;
  // The last rows see the most keys: they start first, the short blocks fill the tail.
  const int block0 = (int(gridDim.y) - 1 - int(blockIdx.y)) * kWarps * kQueries;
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
  const int last_row = min(rows - 1, (block0 + kWarps * kQueries - 1) / group);
  const int kwin = min(base + last_row + 1, win.k_hi);  // the block's keys: [win.k_lo, kwin)
  const int key0 = win.k_lo / kKeys * kKeys;            // the first tile's

  // A thread copies the same places of every tile: chunk cc of the keys cr, cr + CR, ... of K and of V.
  constexpr int CC = HD / 16, CR = 32 * kWarps / CC, CN = kKeys / CR;
  static_assert(CC * CR == 32 * kWarps && CN * CR == kKeys, "the block's threads take whole rows of chunks");
  const int pitch = nkv * HD;
  const int cc = tid % CC, cr = tid / CC;
  const uint8_t* const codes[2] = {static_cast<const uint8_t*>(kv.k) + size_t(kvh) * HD + 16 * cc,
                                   static_cast<const uint8_t*>(kv.v) + size_t(kvh) * HD + 16 * cc};
  auto load = [&](int buf, int k0) {  // keys from kwin on: zeros
    unsigned char* to = raw + size_t(buf) * 2 * kKeys * HD;
    const bool whole = k0 + kKeys <= kwin;
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const uint8_t* src = codes[v] + size_t(k0) * pitch;
#pragma unroll
      for (int u = 0; u < CN; ++u) {
        const int r = cr + u * CR;
        const bool ok = whole || k0 + r < kwin;
        cp_async16(to + (v * kKeys + r) * HD + 16 * (cc ^ (r & 7)), ok ? src + size_t(r) * pitch : src, ok);
      }
    }
    if (tid < 2 * kKeys) {
      const int v = tid / kKeys, r = tid % kKeys;
      const bool ok = k0 + r < kwin;
      const int key = ok ? k0 + r : k0;
      cp_async4(&row_scales[buf][v][r], (v ? kv.vscales(key) : kv.kscales(key)) + size_t(key) * nkv + kvh, ok);
    }
    cp_async_commit();
  };
  if (win.k_lo < kwin) load(0, key0);

  // The queries as A fragments: a lane's dims 32 s + 4 t .. + 3 (words 0, 1: rows g, g + 8) and 32 s + 16 + 4 t .. + 3
  // (words 2, 3) at qs[s][lane], each query times its power of two.
  float unit[2];  // what a score times its key's scale is multiplied by: that power undone, the scale, log2(e)
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const float* at = row_at[half] < rows ? q + (size_t(row_at[half]) * nh + head_at[half]) * HD + 4 * t : nullptr;
    auto part = [&](int s, int h) {
      return at ? *reinterpret_cast<const float4*>(at + 32 * s + 16 * h) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    float n2 = 0.f;
#pragma unroll
    for (int s = 0; s < KS; ++s)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float4 v = part(s, h);
        n2 = __fmaf_rn(v.x, v.x, __fmaf_rn(v.y, v.y, __fmaf_rn(v.z, v.z, __fmaf_rn(v.w, v.w, n2))));
      }
    n2 += __shfl_xor_sync(0xffffffffu, n2, 1);
    n2 += __shfl_xor_sync(0xffffffffu, n2, 2);
    const int e = int((__float_as_uint(n2) >> 23) & 0xFFu) - 127;  // |q|^2 < 2^(e + 1)
    const int k = max(min(3 - ((e + 2) >> 1), 100), -100);         // |q| 2^k <= kQueryNorm
    const float fit = pow2_f32(k);
    unit[half] = scale * 1.4426950408889634f * pow2_f32(-k);
#pragma unroll
    for (int s = 0; s < KS; ++s)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float4 v = part(s, h);
        reinterpret_cast<uint32_t*>(&qs[s * 32 + lane])[2 * h + half] =
            pack_e4m3x4(v.x * fit, v.y * fit, v.z * fit, v.w * fit);
      }
  }
  // The online softmax: each query's maximum (of scores before `unit`), the lane's share of its sum, and its output:
  // o[c][half][i] is dim 16 c + 4 t + i of row g (half 0) or g + 8.
  float o[CH][2][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
  for (int c = 0; c < CH; ++c)
#pragma unroll
    for (int half = 0; half < 2; ++half) o[c][half][0] = o[c][half][1] = o[c][half][2] = o[c][half][3] = 0.f;
  auto carry = [&](bool store) {  // FlashWindow::state, exact both ways
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (row_at[half] >= rows) continue;
      float* p = win.state + (size_t(row_at[half]) * nh + head_at[half]) * kFlashStateFloats(HD);
      if (store) {
        if (t == 0) p[0] = m[half];
        p[1 + t] = l[half];
      } else {
        m[half] = p[0], l[half] = p[1 + t];
      }
#pragma unroll
      for (int c = 0; c < CH; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float& x = p[8 + 16 * c + 4 * t + i];
          if (store) x = o[c][half][i];
          else o[c][half][i] = x;
        }
    }
  };
  if (!win.first) carry(false);

  for (int k0 = key0; k0 < kwin; k0 += kKeys) {
    const int buf = (k0 - key0) / kKeys & 1;
    cp_async_wait<0>();
    __syncthreads();  // the tile landed, and every warp is done with the other buffer
    if (k0 + kKeys < kwin) load(buf ^ 1, k0 + kKeys);
    const bool sees = row0 < rows && base + min(row1, rows - 1) >= k0;  // some query of the warp a key of the tile
    if (!sees) continue;
    const unsigned char* const kt = raw + size_t(buf) * 2 * kKeys * HD;
    const unsigned char* const vt = kt + kKeys * HD;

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
#pragma unroll
        for (int j = 0; j < SG; j += 2) {  // key groups j and j + 1 in one load: dims 32 ks .., 32 ks + 16 .. of each
          const int mi = lane >> 3, r = 8 * (j + (mi >> 1)) + (lane & 7), chunk = 2 * ks + (mi & 1);
          uint32_t b[4];
          ldmatrix_x4(b, kt + r * HD + 16 * (chunk ^ (r & 7)));
          mma_e4m3_sum16(c16[j], qa, b);
          mma_e4m3_sum16(c16[j + 1], qa, b + 2);
        }
      }
#pragma unroll
      for (int j = 0; j < SG; ++j) {
        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&c16[j][0]));
        const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&c16[j][1]));
        s[j][0] = x.x, s[j][1] = x.y, s[j][2] = y.x, s[j][3] = y.y;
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

    // The online softmax, then P times the value scales, scaled to kProbSum a query, as e4m3.  All: every query of the
    // warp sees every key of the tile, the same operations without the mask's tests.
    float alpha[2], undo[2];
    auto softmax = [&](auto all) {
      constexpr bool All = decltype(all)::value;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int seen = row_at[half] < rows ? min(base + row_at[half] + 1, kwin) : 0;  // its keys: [0, seen)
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
        mass = __fadd_rn(mass, __shfl_xor_sync(0xffffffffu, mass, 1));
        mass = __fadd_rn(mass, __shfl_xor_sync(0xffffffffu, mass, 2));
        const float fit = mass > kProbFloor ? kProbSum / mass : 0.f;
        undo[half] = mass > kProbFloor ? mass * (1.f / kProbSum) : 0.f;
#pragma unroll
        for (int j = 0; j < SG; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) s[j][2 * half + e] *= fit;
      }
    };
    if (base + row0 >= k0 + kKeys - 1 && k0 + kKeys <= kwin && row1 < rows) softmax(std::true_type{});
    else softmax(std::false_type{});
    // A fragments of P, one a 32 keys (key groups 4 h ..): rows g (0, 2) and g + 8 (1, 3), keys (2 t, 2 t + 1,
    // 2 t + 8, 2 t + 9) and the same + 16.
    uint32_t pa[kKeys / 32][4];
#pragma unroll
    for (int h = 0; h < kKeys / 32; ++h) {
      const float(*x)[4] = s + 4 * h;
      pa[h][0] = pack_e4m3x4(x[0][0], x[0][1], x[1][0], x[1][1]);
      pa[h][1] = pack_e4m3x4(x[0][2], x[0][3], x[1][2], x[1][3]);
      pa[h][2] = pack_e4m3x4(x[2][0], x[2][1], x[3][0], x[3][1]);
      pa[h][3] = pack_e4m3x4(x[2][2], x[2][3], x[3][2], x[3][3]);
    }
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
      for (int c = 0; c < CH; ++c)
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
          for (int i = 0; i < 4; ++i) o[c][half][i] = __fmul_rn(o[c][half][i], alpha[half]);
    }

    // O += P V, 16 dims at a time: ldmatrix.trans of keys 8 i .. 8 i + 7 (lanes 8 i ..) of 32 leaves word i holding
    // (key 8 i + 2 t, dims 2 g, 2 g + 1), (key 8 i + 2 t + 1, the same dims); bytes 0, 2, 4, 6 of two words are dim
    // 2 g's B fragment, 1, 3, 5, 7 dim 2 g + 1's.  Their outputs: dims 16 c + 4 t + (0, 2) and + (1, 3).
#pragma unroll
    for (int c = 0; c < CH; ++c) {
      uint32_t ce[2] = {0u, 0u}, co[2] = {0u, 0u};
#pragma unroll
      for (int h = 0; h < kKeys / 32; ++h) {
        const int key = 32 * h + lane;
        uint32_t rv[4];
        ldmatrix_x4_t(rv, vt + key * HD + 16 * (c ^ (key & 7)));
        const uint32_t even[2] = {__byte_perm(rv[0], rv[1], 0x6420u), __byte_perm(rv[2], rv[3], 0x6420u)};
        const uint32_t odd[2] = {__byte_perm(rv[0], rv[1], 0x7531u), __byte_perm(rv[2], rv[3], 0x7531u)};
        mma_e4m3_sum16(ce, pa[h], even);
        mma_e4m3_sum16(co, pa[h], odd);
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float2 ev = __half22float2(*reinterpret_cast<const __half2*>(&ce[half]));
        const float2 od = __half22float2(*reinterpret_cast<const __half2*>(&co[half]));
        o[c][half][0] = __fmaf_rn(ev.x, undo[half], o[c][half][0]);
        o[c][half][1] = __fmaf_rn(od.x, undo[half], o[c][half][1]);
        o[c][half][2] = __fmaf_rn(ev.y, undo[half], o[c][half][2]);
        o[c][half][3] = __fmaf_rn(od.y, undo[half], o[c][half][3]);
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
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
    float* partial = nullptr;
    if (split.partial) {
      partial = split.partial + ((size_t(row) * nh + head) * split.count + blockIdx.z) * (HD + 2);
      if (t == 0) partial[0] = m[half] * unit[half], partial[1] = sum;
    }
#pragma unroll
    for (int c = 0; c < CH; ++c)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = 16 * c + 4 * t + i;
        float v = o[c][half][i] * inv;
        if (partial) {
          partial[2 + d] = v;
        } else {
          if (gate) v *= 1.f / (1.f + __expf(-gate[size_t(row) * ld_gate + head * HD + d]));
          put(out, size_t(row) * ld_out + head * HD + d, (size_t(row) * nh + head) * HD + d, v);
        }
      }
  }
#endif
}

template <int HD>
void launch(const float* q, const KvRef& kv, int nh, int nkv, int rows, float scale, const DevParams* P, int pos_add,
            const float* gate, int ld_gate, const Out& out, int ld_out, cudaStream_t st, const FlashWindow& win,
            const FlashSplit& split) {
  auto kernel = k_flash_gqa_fp8<HD>;
  constexpr size_t smem = kSmemFp8<HD>;
  static const bool attr = set_dynamic_smem(kernel, smem);
  (void)attr;
  kernel<<<dim3(nkv, ceil_div(rows * (nh / nkv), kWarps * kQueries), split.count), 32 * kWarps, smem, st>>>(
      q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, win, split);
}
}  // namespace

bool attention_flash_fp8(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale, const DevParams* P,
                         const float* gate, int ld_gate, const Out& out, int ld_out, const Launch& L, int pos_add,
                         const FlashWindow& win, const FlashSplit& split) {
  if (!opts(L).flash_fp8 || !kv.fp8() || (hd != 128 && hd != 256) || nkv <= 0 || nh % nkv || win.sinks ||
      win.sliding || win.ring)
    return false;
  if (hd == 256) launch<256>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, L.st, win, split);
  else launch<128>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, L.st, win, split);
  return true;
}

}  // namespace flyx::cuda
