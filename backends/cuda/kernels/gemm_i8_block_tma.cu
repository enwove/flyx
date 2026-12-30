// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// y = A W^T on int8 operands with a scale every 256 values of K, W from GGML's blocks as they are stored
// (gemm_i8_block_tma.cuh).  Persistent and warp-specialized: a CTA an SM walks tiles of BT rows x BN columns.  Seven
// warps decode W's blocks into shared memory, a lane 32 weights of a block; one lane keeps a ring of A's stages (64
// values of K) filled by TMA; eight consumer warps multiply.  A block of K leaves int32 through one fused multiply-add
// by the two operands' scales.  setmaxnreg gives the decoders' registers to the consumers, whose sums do not fit an
// even share.
#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/mbarrier.cuh"
#include "backends/cuda/kernels/common/sm120a_probe.h"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/gemm_i8_block_tma.cuh"

namespace flyx::cuda {
namespace {

constexpr int kDecoders = 7, kProducers = kDecoders + 1;  // warps: two warpgroups (setmaxnreg is a warpgroup's)
constexpr int kWM = 4, kWN = 2, kConsumers = kWM * kWN;   // consumer warps by rows and columns
constexpr int kThreads = 32 * (kProducers + kConsumers);
constexpr int kStages = 3, kBK = 64, kSwizzle = 512;
constexpr int kSteps = kI8Block / kBK;  // A's stages a block
constexpr int kGroupM = 8;              // row tiles walked before the next columns: a wave shares W's blocks in L2

struct alignas(64) TmaMap {
  unsigned long long w[16];
};
struct Params {
  TmaMap a, a_scale;
  Tables tables;
  const uint8_t* W;
  const uint16_t* D;
  float* y;
  int ldy, M, N, K, tiles_m, tiles_n, accumulate;
};
template <class F, int BT, int BN>
struct Smem {
  static constexpr int kEach = BN / 64, kChunks = BN / (4 * kEach);  // a decoder's step: rows a lane; steps a block
  uint8_t a[kStages][BT * kBK];
  uint8_t w[2][BN * kI8Block];  // two blocks of K, decoded
  float a_scale[2][BT][4];      // of four blocks, and of the four before
  float w_scale[2][BN];
  unsigned long long a_full[kStages], a_empty[kStages], w_full[2], w_empty[2];
  alignas(16) typename F::Q8Local tables;
};
template <class F, int BT, int BN>
constexpr int kSmemBytes = int(sizeof(Smem<F, BT, BN>)) + kSwizzle;
constexpr int kSmemMost = 99 * 1024;  // a CTA's

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t max_u16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t min_u16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("min.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// threadIdx.x read where it is used, so that nothing derived from it lives through the K loop.
__device__ __forceinline__ int tid_now() {
  int v;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(v));
  return v;
}

// 32 weights of a block: their codes as pairs of 16-bit numbers q + 128 (a word's even bytes, its odd ones), and the
// factors of their one or two sub-groups.
template <class F>
struct Weights {
  static constexpr int kGroups = 32 / F::kSub, kWords = 8 / kGroups;
  uint32_t pair[8][2];
  float f[2], m[2];

  __device__ __forceinline__ Weights(const Tables& T, const typename F::Q8Local& local, const typename F::Unit& u,
                                     uint32_t scales, int G) {
    uint32_t w[8];
    F::unit_codes(T, local, u, G, w);
    F::unit_factors(u, G, scale_bits<F>(scales & 0xFFFFu), F::kScales > 1 ? scale_bits<F>(scales >> 16) : 0.f, f, m);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t v = w[i] ^ 0x80808080u;
      pair[i][0] = v & 0x00FF00FFu, pair[i][1] = pick(v, 0u, 0x4341u);
    }
  }
  // The largest |f q + m|: at a sub-group's largest or smallest code.
  __device__ __forceinline__ float largest() const {
    float most = 0.f;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      uint32_t hi = pair[g * kWords][0], lo = hi;
#pragma unroll
      for (int i = 0; i < 2 * kWords; ++i) {
        const uint32_t v = pair[g * kWords + (i >> 1)][i & 1];
        hi = max_u16x2(hi, v), lo = min_u16x2(lo, v);
      }
      const float a = float(int(max(hi & 0xFFFFu, hi >> 16)) - 128), b = float(int(min(lo & 0xFFFFu, lo >> 16)) - 128);
      const auto weight = [&](float q) { return __fadd_rn(__fmul_rn(f[g], q), F::kFlatRun ? m[g] : 0.f); };
      most = fmaxf(most, fmaxf(fabsf(weight(a)), fabsf(weight(b))));
    }
    return most;
  }
  // The int8 values under the block's scale, of which rcp is the reciprocal: q S + M + 128 in 16 bits, two a
  // multiplication, whose high bytes they are.  S and M are even, so the odd rounding term of a word's high half takes
  // in the borrow of a negative low half.
  __device__ __forceinline__ void to_i8(float rcp, uint32_t (&out)[8]) const {
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const auto even = [&](float v) { return uint32_t(2 * __float2int_rn(__fmul_rn(128.f, __fmul_rn(v, rcp)))); };
      const uint32_t s = even(f[g]), least = F::kFlatRun ? even(m[g]) * 0x00010001u : 0u;
      const uint32_t add = 0x00810080u + least - s * 0x00800080u;
#pragma unroll
      for (int i = g * kWords; i < (g + 1) * kWords; ++i)
        out[i] = pick(pair[i][0] * s + add, pair[i][1] * s + add, 0x7351u);
    }
  }
};

// The tiles of a CTA in turn: BT rows from t0 and BN columns from n0, kGroupM row tiles of the same columns side by
// side.
template <int BT, int BN>
struct Tiles {
  const int count, tiles_m, per_group;
  int i, t0 = 0, n0 = 0;
  __device__ __forceinline__ explicit Tiles(const Params& p)
      : count(p.tiles_m * p.tiles_n), tiles_m(p.tiles_m), per_group(kGroupM * p.tiles_n), i(int(blockIdx.x)) {
    place();
  }
  __device__ __forceinline__ bool live() const { return i < count; }
  __device__ __forceinline__ void next() { i += int(gridDim.x), place(); }

 private:
  __device__ __forceinline__ void place() {
    if (i >= count) return;
    const int group = i / per_group, first = group * kGroupM, rows = min(tiles_m - first, kGroupM);
    const int in = i - group * per_group;
    t0 = (first + in % rows) * BT, n0 = in / rows * BN;
  }
};

// ---- the three roles of a CTA's warps ----
// One lane: A's stages of 64 values of K, and with every fourth block of K the scales of four.
template <class F, int BT, int BN>
__device__ __forceinline__ void load_rows(const Params& p, Smem<F, BT, BN>& sm, int blocks) {
  pdl_wait();
  int stage = 0;
  unsigned phase = 0, slot = 1;  // the scales' slot in turn, across tiles (a tile may hold an odd number of them)
  for (Tiles<BT, BN> at(p); at.live(); at.next())
    for (int k = 0; k < kSteps * blocks; ++k) {
      mbar_wait(&sm.a_empty[stage], phase ^ 1u);
      const bool scales = k % (4 * kSteps) == 0;
      // Box rows past M land as zeros (and count in full): they feed only outputs never stored.
      mbar_expect_tx(&sm.a_full[stage], unsigned(BT) * (kBK + (scales ? 16 : 0)));
      tma_load_2d(sm.a[stage], &p.a, k * kBK, at.t0, &sm.a_full[stage]);
      if (scales) {
        slot ^= 1u;
        tma_load_2d(&sm.a_scale[slot][0][0], &p.a_scale, k / (4 * kSteps) * 16, at.t0, &sm.a_full[stage]);
      }
      if (++stage == kStages) stage = 0, phase ^= 1u;
    }
}

// Seven warps: W's blocks in int8.  A step is 4 kEach rows of W at one block of K, a lane the 32 weights of group
// lane & 7 of kEach rows' blocks; a warp takes every seventh step, across blocks and tiles, the next one's loads issued
// before this one's arithmetic.
template <class F, int BT, int BN>
__device__ __forceinline__ void decode_weights(const Params& p, Smem<F, BT, BN>& sm, int blocks, int warp, int lane) {
  constexpr int kEach = Smem<F, BT, BN>::kEach, kChunks = Smem<F, BT, BN>::kChunks;
  struct Step {
    Tiles<BT, BN> at;
    int before = 0, turn;  // blocks of K in the CTA's tiles before this one; the step within the tile
  };
  struct Loaded {
    typename F::Unit u[kEach];
    uint32_t scales[kEach];
  };
  const int G = lane & 7;
  const auto load = [&](const Step& s) {
    Loaded v;
#pragma unroll
    for (int e = 0; e < kEach; ++e) {
      const int row = s.at.n0 + 4 * (kEach * (s.turn % kChunks) + e) + (lane >> 3);
      const size_t b = size_t(row < p.N ? row : 0) * blocks + s.turn / kChunks;
      v.u[e] = block_unit<F>(p.W, p.D, b, G), v.scales[e] = block_scales_word<F>(p.W, p.D, b);
    }
    return v;
  };
  const auto advance = [&](Step& s) {
    s.turn += kDecoders;
    while (s.at.live() && s.turn >= blocks * kChunks) s.turn -= blocks * kChunks, s.before += blocks, s.at.next();
  };
  Step now{Tiles<BT, BN>(p), 0, warp};
  Loaded got = load(now);
  while (now.at.live()) {
    const int block = now.before + now.turn / kChunks, slot = block & 1;
    const int first = 4 * kEach * (now.turn % kChunks) + (lane >> 3);
    Loaded ahead = got;
    advance(now);
    if (now.at.live()) ahead = load(now);
    float d[kEach];
    uint32_t out[kEach][8];
#pragma unroll
    for (int e = 0; e < kEach; ++e) {
      const Weights<F> w(p.tables, sm.tables, got.u[e], got.scales[e], G);
      float most = w.largest();
#pragma unroll
      for (int o = 1; o < 8; o *= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
      d[e] = q8_scale_of(most);
      w.to_i8(d[e] > 0.f ? __frcp_rn(d[e]) : 0.f, out[e]);
    }
    mbar_wait(&sm.w_empty[slot], ((block >> 1) & 1) ^ 1u);
#pragma unroll
    for (int e = 0; e < kEach; ++e) {
      // Row r keeps its 16-byte chunk c at c ^ (r & 7), so the lanes of an ldmatrix read apart.
      const int r = first + 4 * e;
      if (G == 0) sm.w_scale[slot][r] = d[e];
      auto* const to = reinterpret_cast<uint4*>(sm.w[slot] + kI8Block * r);
      to[(2 * G) ^ (r & 7)] = make_uint4(out[e][0], out[e][1], out[e][2], out[e][3]);
      to[(2 * G + 1) ^ (r & 7)] = make_uint4(out[e][4], out[e][5], out[e][6], out[e][7]);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&sm.w_full[slot]);
    got = ahead;
  }
}

// Eight warps: the sums of 16 kMI rows and 8 kNI columns each.
template <class F, int BT, int BN>
__device__ __forceinline__ void multiply(const Params& p, Smem<F, BT, BN>& sm, int blocks, int warp, int lane) {
  using S = Smem<F, BT, BN>;
  constexpr int kMI = BT / (16 * kWM), kNI = BN / (8 * kWN);
  static_assert(kMI * 16 * kWM == BT && kNI * 8 * kWN == BN && kNI % 2 == 0, "whole fragments a warp");
  // The fragments' addresses: A's 64-byte row r keeps its 16-byte chunk c at c ^ ((r >> 1) & 3) (the map's swizzle).
  unsigned a0, b0;
  {
    const unsigned sbase = saddr(&sm);
    const int wm = (warp - kProducers) / kWN, wn = (warp - kProducers) % kWN;
    a0 = sbase + unsigned(offsetof(S, a)) + unsigned(wm * (16 * kMI) + (lane & 15)) * kBK +
         ((unsigned(lane >> 4) ^ (unsigned(lane >> 1) & 3u)) << 4);
    b0 = sbase + unsigned(offsetof(S, w)) + unsigned(wn * (8 * kNI) + (lane & 7) + ((lane >> 4) << 3)) * kI8Block;
  }
  const unsigned half = unsigned(lane >> 3) & 1u, b_swizzle = unsigned(lane) & 7u;
  unsigned it = 0, block = 0, a_slot = 1;  // the rings' positions, across tiles
  int acc[kMI][kNI][4];
  float sum[kMI][kNI][4];
  for (Tiles<BT, BN> at(p); at.live(); at.next()) {
#pragma unroll
    for (int e = 0; e < kMI * kNI * 4; ++e) (&sum[0][0][0])[e] = 0.f, (&acc[0][0][0])[e] = 0;
    for (int j = 0; j < blocks; ++j, ++block) {
      const unsigned slot = block & 1u;
      a_slot ^= unsigned((j & 3) == 0);
      mbar_wait(&sm.w_full[slot], (block >> 1) & 1u);
      for (int k = 0; k < kSteps; ++k, ++it) {
        const unsigned stage = it % unsigned(kStages);
        mbar_wait(&sm.a_full[stage], (it / kStages) & 1u);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const unsigned a_s = (a0 + stage * unsigned(BT * kBK)) ^ unsigned(32 * ks);
          const unsigned b_s = b0 + slot * unsigned(BN * kI8Block) + 16 * ((4 * k + 2 * ks + half) ^ b_swizzle);
          uint32_t bf[kNI][2];
#pragma unroll
          for (int np = 0; np < kNI / 2; ++np) {
            uint32_t b4[4];
            ldsm_x4(b4, b_s + unsigned(np * 16 * kI8Block));
            bf[2 * np][0] = b4[0], bf[2 * np][1] = b4[1], bf[2 * np + 1][0] = b4[2], bf[2 * np + 1][1] = b4[3];
          }
#pragma unroll
          for (int mi = 0; mi < kMI; ++mi) {
            uint32_t af[4];
            ldsm_x4(af, a_s + unsigned(mi * 16 * kBK));
            if (ks == 1 && mi == kMI - 1) {  // every fragment is in registers: the stage back before its last MMAs
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              __syncwarp();
              if ((tid_now() & 31) == 0) mbar_arrive(&sm.a_empty[stage]);
            }
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni) mma_s8(acc[mi][ni], af, bf[ni][0], bf[ni][1]);
          }
        }
      }
      // The block's end: its sums by its scales.
      const int te = tid_now() - 32 * kProducers, wm = (te >> 5) / kWN, wn = (te >> 5) % kWN;
      const float* const da = &sm.a_scale[a_slot][wm * 16 * kMI + ((te & 31) >> 2)][j & 3];
      const float* const dw = &sm.w_scale[slot][wn * 8 * kNI + 2 * (te & 3)];
      float w0[kNI], w1[kNI];
#pragma unroll
      for (int ni = 0; ni < kNI; ++ni) w0[ni] = dw[8 * ni], w1[ni] = dw[8 * ni + 1];
#pragma unroll
      for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float d = da[4 * (16 * mi + 8 * h)];
#pragma unroll
          for (int ni = 0; ni < kNI; ++ni) {
            float* const s = sum[mi][ni] + 2 * h;
            int* const c = acc[mi][ni] + 2 * h;
            s[0] = __fmaf_rn(__int2float_rn(c[0]), __fmul_rn(d, w0[ni]), s[0]);
            s[1] = __fmaf_rn(__int2float_rn(c[1]), __fmul_rn(d, w1[ni]), s[1]);
            c[0] = c[1] = 0;
          }
        }
      __syncwarp();
      if ((tid_now() & 31) == 0) mbar_arrive(&sm.w_empty[slot]);
    }
    const int te = tid_now() - 32 * kProducers, wm = (te >> 5) / kWN, wn = (te >> 5) % kWN;
    const int r0 = at.t0 + wm * 16 * kMI + ((te & 31) >> 2), c0 = at.n0 + wn * 8 * kNI + 2 * (te & 3);
#pragma unroll
    for (int ni = 0; ni < kNI; ++ni) {
      const int c = c0 + 8 * ni;
      if (c >= p.N) continue;
#pragma unroll
      for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = r0 + 16 * mi + 8 * h;
          if (r >= p.M) continue;
          float* const to = p.y + size_t(r) * p.ldy + c;
          const float* const v = sum[mi][ni] + 2 * h;
          to[0] = p.accumulate ? __fadd_rn(to[0], v[0]) : v[0];
          if (c + 1 < p.N) to[1] = p.accumulate ? __fadd_rn(to[1], v[1]) : v[1];
        }
    }
  }
}

template <class F, int BT, int BN>
__global__ void __launch_bounds__(kThreads, 1) k_gemm_i8_block(const __grid_constant__ Params p) {
  static_assert(F::kValues == kI8Block && kSmemBytes<F, BT, BN> <= kSmemMost, "whole blocks, in a CTA's shared memory");
  using S = Smem<F, BT, BN>;
  extern __shared__ unsigned char raw[];
  S& sm = *reinterpret_cast<S*>(raw + ((kSwizzle - (saddr(raw) & (kSwizzle - 1))) & (kSwizzle - 1)));
  const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31, blocks = p.K / kI8Block;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) mbar_init(&sm.a_full[s], 1), mbar_init(&sm.a_empty[s], kConsumers);
#pragma unroll
    for (int s = 0; s < 2; ++s) mbar_init(&sm.w_full[s], S::kChunks), mbar_init(&sm.w_empty[s], kConsumers);
    mbar_init_fence();
  }
  F::q8_tables(p.tables, sm.tables);
  __syncthreads();
  pdl_trigger();
  // Each role returns from its own branch: past a point both could reach, the compiler gives either the fewer
  // registers.
  if (warp < kProducers) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 80;" ::: "memory");
    if (warp < kDecoders) decode_weights(p, sm, blocks, warp, lane);
    else if (lane == 0) load_rows(p, sm, blocks);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 176;" ::: "memory");
  multiply(p, sm, blocks, warp, lane);
}

// ---- launching ----
// Two shapes of tile, the same bits: tall ones decode W once for 256 rows of A; square ones, for the types whose tables
// leave them room (not IQ1's codebook), waste less of a pass of few rows, or of one that ends just past a tall tile.
constexpr int kTallBT = 256, kTallBN = 64, kSquareBT = 128, kSquareBN = 128;
template <class F>
constexpr bool kSquareFits = kSmemBytes<F, kSquareBT, kSquareBN> <= kSmemMost;
// What a square tile's product costs of a tall one's: W is decoded twice as often (227 against 263 T int8 op/s on full
// tiles, IQ3_S, 39936 x 6656, RTX 5070 Ti).
constexpr double kSquareCost = 1.15;

// Calls fn(F{}) for the block type of 256 values `dtype` names; false for any other.
template <class F, class... Rest, class Fn>
bool with_type_among(int dtype, Fn& fn) {
  if (dtype == F::kDtype) return fn(F{}), true;
  if constexpr (sizeof...(Rest) > 0) return with_type_among<Rest...>(dtype, fn);
  return false;
}
template <class Fn>
bool with_type(int dtype, Fn&& fn) {
  return with_type_among<FQ2_K, FQ3_K, FQ4_K, FQ5_K, FQ6_K, FIQ1_S, FIQ1_M, FIQ2_XXS, FIQ2_XS, FIQ2_S, FIQ3_XXS, FIQ3_S,
                         FIQ4_XS>(dtype, fn);
}
template <class F, class Fn>
auto with_shape(bool tall, Fn&& fn) {
  if constexpr (kSquareFits<F>)
    if (!tall) return fn(k_gemm_i8_block<F, kSquareBT, kSquareBN>, kSmemBytes<F, kSquareBT, kSquareBN>);
  return fn(k_gemm_i8_block<F, kTallBT, kTallBN>, kSmemBytes<F, kTallBT, kTallBN>);
}

bool supported() {
  static Sm120aProbeCache cache;
  return cache.probe_tma(
      [](int tall) {
        return with_shape<FQ4_K>(tall != 0, [](auto* k, int) {
          cudaFuncAttributes a{};
          return cudaFuncGetAttributes(&a, k) == cudaSuccess;
        });
      },
      [](int tall) {
        bool ok = true;
        const auto set = [&](auto f) {
          ok = with_shape<decltype(f)>(tall != 0, [](auto* k, int bytes) {
                 return cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
               }) && ok;
        };
        for (int t = FLYX_DT_GGML_Q2_K; t <= FLYX_DT_GGML_IQ4_XS; ++t) with_type(t, set);
        return ok;
      });
}

}  // namespace

bool gemm_i8_block_takes(int dtype, int K) {
  return K >= kI8Block && K % kI8Block == 0 && with_type(dtype, [](auto) {}) && supported();
}

void gemm_i8_block_tma(const int8_t* A, const float* a_scale, const BlockMat& W, int K, float* y, int ldy, int rows,
                       bool accumulate, const Launch& L, int shape) {
  Params p{};
  const auto tiles = [&](int bt, int bn) { return double(ceil_div(rows, bt)) * bt * ceil_div(W.rows, bn) * bn; };
  bool square = false;
  with_type(W.dtype, [&](auto f) { square = kSquareFits<decltype(f)>; });
  const bool tall = !square || (shape ? shape == kTallBT
                                      : tiles(kTallBT, kTallBN) <= kSquareCost * tiles(kSquareBT, kSquareBN));
  const int bt = tall ? kTallBT : kSquareBT, bn = tall ? kTallBN : kSquareBN;
  const auto map = [&](TmaMap* m, const void* base, size_t cols, int box, CUtensorMapSwizzle swizzle) {
    return (reinterpret_cast<uintptr_t>(base) & 15) == 0 &&
           tma_encode_2d_u8(m, base, cols, uint64_t(rows), uint32_t(box), uint32_t(bt), swizzle,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  };
  if (rows < 1 || W.rows < 1 || ldy < W.rows || !y || !W.data || !gemm_i8_block_takes(W.dtype, K) ||
      !map(&p.a, A, size_t(K), kBK, CU_TENSOR_MAP_SWIZZLE_64B) ||
      !map(&p.a_scale, a_scale, size_t(i8_block_scales(K)) * sizeof(float), 16, CU_TENSOR_MAP_SWIZZLE_NONE))
    throw std::logic_error("flyx-cuda: the int8 block GEMM on a shape, an address or a GPU it does not take");
  p.tables = block_tables(), p.W = W.data, p.D = W.scales, p.y = y, p.ldy = ldy;
  p.M = rows, p.N = W.rows, p.K = K, p.accumulate = int(accumulate);
  p.tiles_m = ceil_div(rows, bt), p.tiles_n = ceil_div(W.rows, bn);
  const int grid = int(std::min<int64_t>(int64_t(p.tiles_m) * p.tiles_n, device_sm_count()));
  with_type(W.dtype, [&](auto f) {
    with_shape<decltype(f)>(tall, [&](auto* k, int bytes) {
      launch_dependent_smem(k, dim3(grid), dim3(kThreads), size_t(bytes), L, p);
    });
  });
}

}  // namespace flyx::cuda
