// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-row INT8 prefill GEMM on sm_120a (gemm_i8_row_tma.cuh): y [M][ldy] (=|+=) diag(a_row_scale) (A W^T)
// diag(w_row_scale), A [M][K] and W [N][K] int8 with one float32 scale a row.  With no scale inside K, every
// mma.m16n8k32.s8 adds straight into its int32 accumulators: the K loop is ldmatrix + MMA only (Q8_0's scale a block
// of 32 costs k_gemm_q8_0_tma_u 4 I2F + 4 FFMA + FMUL after every MMA), and each output is converted and scaled once,
// in the epilogue.  |a|, |w| <= 128 and K <= 131,008 keep every sum within int32.
//
// Persistent and warp-specialized (after Basalt's prompt INT8 GEMM, docs/prior-art.md): a CTA an SM (or two) walks
// tiles blockIdx.x, + gridDim.x, ... in groups of kGroupM row tiles (column tiles inside a group, row tiles fastest)
// so a wave of CTAs shares A's and W's tiles in L2.  The last warp is the producer: its lane 0 issues each stage's two
// TMA 2D loads (A's BT rows, W's BN rows, 64 bytes of K each, 64-byte swizzle) into a ring of STAGES mbarrier stages
// that runs on across tile boundaries, so the next tile's first stages land while the consumers run this tile's
// epilogue.  The other warps (WM x WN) each own a (16 MI) x (8 NI) block of the tile in int32 registers, read every
// fragment with ldmatrix.x4 and hand a stage back (one arrival a warp) once its last fragments are in registers,
// before that stage's last MMAs.  No setmaxnreg: __launch_bounds__ alone keeps every thread within its share of the
// register file, so no warp ever waits on another's registers.  A 9-warp block gets 168 registers a thread, not
// 65536 / 288 (one of the SM's four register-file quarters holds 3 of its warps), so the wide tile's consumers keep
// a step's B fragments and one A fragment at a time beside their 128 sums, and nothing else lives through the K loop
// (0 spills).  The kernels:
//   - k_gemm_i8_row_128x256: 9 warps (288 threads), 2 x 4 consumer warps of 64 x 64 (MI=4, NI=8: 128 int32 sums a
//     thread), 4 stages of 24 KiB, 1 CTA/SM: the wide and long layers.
//   - k_gemm_i8_row_64x128: 5 warps (160 threads), 2 x 2 consumer warps of 32 x 64 (MI=2, NI=8), 4 stages of 12 KiB,
//     2 CTAs/SM: narrow N (a Hyper-Connection's down/inject, QSA's index projection) and grids too small for the wide
//     tile's waves.
//   - k_gemm_i8_row_q8w: the narrow tile on W's Q8_0 codes and block scales as they are (WQ8), 1 x 4 consumer warps
//     of 64 x 32 (MI=4, NI=4) that convert each fragment of W in registers as i8_row_repack_w_q8_0 converts it (each
//     code once a tile), and where the tiles leave SMs idle K in runs on CTAs of their own, their int32 sums added by
//     the run that ends last: a pass's GEMM without W's per-row form in memory.
//   - k_gemm_i8_row_q8w128: the same on 128-row tiles (1 x 4 consumer warps of 128 x 32: MI=8), each code converted
//     once for twice the rows, 4 stages of 16 KiB, 1 CTA/SM (its 128 sums a thread and the conversion's registers
//     do not fit the 168 of two CTAs).
//   - k_gemm_i8_row_hc_down_split: a Hyper-Connection's down/inject (256 + streams columns) as one 128 x 264 tile,
//     10 warps (the wide tile's 8, an inject warp, the producer), A read once, hc_down_split's silu and act's per-row
//     INT8 in the epilogue.
// Also here: Q8_0 -> per-row INT8 repacking of W and of A (one pass over the codes, a warp a row), float32 rows to
// per-row INT8, the RMS norm and the GLU activation straight into it, and hc_down_split on a down/inject GEMM's rows
// (act's float32 and/or per-row INT8, inject).
#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/mbarrier.cuh"
#include "backends/cuda/kernels/common/sm120a_probe.h"
#include "backends/cuda/kernels/gemm_i8_block_tma.cuh"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/norm.cuh"

namespace flyx::cuda {
namespace {

constexpr int kBK = 64;         // values (bytes) of K a stage: one 64-byte swizzled row a TMA box row
constexpr int kAlign = 512;     // the 64-byte swizzle's period (8 rows of 64 bytes): stages start on it
constexpr int kGroupM = 8;      // row tiles a group of CTAs walks before the next group (L2 reuse of W's tiles)
constexpr int kMaxK = 131008;   // the largest multiple of 64 with 128 * 128 * K <= INT32_MAX

struct alignas(64) TmaMap {
  unsigned long long w[16];
};
static_assert(sizeof(TmaMap) == sizeof(CUtensorMap), "a map argument is the driver's map");

struct Params {
  TmaMap a, w;               // A [M][K] (boxes of BT rows x 64 bytes), W [N][K] (BN rows x 64 bytes)
  const float* a_rs;         // [M], written by the kernel before (plain loads after pdl_wait)
  const float* w_rs;         // [N], possibly also from the kernel before (plain loads too)
  const uint16_t* w_scale;   // [N][K / 32]: W's Q8_0 block scales where the kernel converts W's codes itself (WQ8)
  float* y;                 // [M][ldy] (!OUT_BF16)
  bf16* y16;                 // [M][ldy] (OUT_BF16)
  int ldy, M, N, K, tiles_m, tiles_n, accumulate;
  // WQ8: K in `splits` runs of kt_run 64-value steps, a tile's runs on CTAs of their own.  Each warp of a run stores
  // its int32 sums to part [tile][run][warp][e][lane] and counts itself at arrived [tile][warp]; the run that counts
  // last adds the others' (exact: integers) and stores y, then sets the count back to zero.  splits 1: neither.
  int splits, kt_run;
  int4* part;
  unsigned* arrived;
};

// The shared memory, from a kAlign boundary: the stages' codes as TMA leaves them, then the ring's barriers.
template <int BT, int BN, int STAGES>
struct Smem {
  uint8_t a[STAGES][BT * kBK];
  uint8_t w[STAGES][BN * kBK];
  unsigned long long full[STAGES], empty[STAGES];
};
template <int BT, int BN, int STAGES>
constexpr size_t kSmemBytes = sizeof(Smem<BT, BN, STAGES>) + kAlign;
// sm_120: 99 KiB a block, 100 KiB an SM, 1 KiB of each block's reserved by the system.
static_assert(kSmemBytes<128, 256, 4> <= 101376, "the 128 x 256 x 4-stage tile fits in a block's shared memory");
static_assert(2 * (kSmemBytes<64, 128, 4> + 1024) <= 102400, "two 64 x 128 x 4-stage tiles fit on an SM");
static_assert((128 * kBK) % kAlign == 0 && (64 * kBK) % kAlign == 0, "every stage starts on the swizzle's period");

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
// threadIdx.x read where it is used, so values derived from it are not held (and spilled) across the K loop.
__device__ __forceinline__ int tid_now() {
  int v;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(v));
  return v;
}
// The 128 threads of row half wm (warps 4 wm..4 wm + 3) meet at named barrier 1 + wm, an immediate (a register id
// would make ptxas reserve all 16).  wm is warp-uniform.
__device__ __forceinline__ void half_bar(int wm) {
  if (wm == 0)
    asm volatile("bar.sync 1, 128;" ::: "memory");
  else
    asm volatile("bar.sync 2, 128;" ::: "memory");
}
// c += a b (16 x 32 int8 by 32 x 8 int8, int32 sums in place)
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One CTA's tiles of y: BT = 16 MI WM rows by BN = 8 NI WN columns a tile, WM x WN consumer warps and one producer warp.
template <int BT, int BN, int WM, int WN, int STAGES, bool OUT_BF16, bool WQ8>
__device__ __forceinline__ void gemm_i8_row_body(const Params& p) {
  constexpr int MI = BT / (16 * WM), NI = BN / (8 * WN), kConsumers = WM * WN;
  static_assert(BT == 16 * MI * WM && BN == 8 * NI * WN && NI % 2 == 0 && BT <= 256 && BN <= 256,
                "whole fragments, B read in pairs, a TMA box at most 256 rows");
  using S = Smem<BT, BN, STAGES>;
  extern __shared__ unsigned char raw[];
  // Keep shared-space provenance: every ldmatrix address is a 32-bit shared address computed from sbase.
  S& sm = *reinterpret_cast<S*>(raw + ((kAlign - (saddr(raw) & (kAlign - 1))) & (kAlign - 1)));
  const unsigned sbase = saddr(&sm);
  const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  const int tiles = p.tiles_m * p.tiles_n, ktiles = p.K / kBK, splits = WQ8 ? p.splits : 1, units = tiles * splits;

  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&sm.full[s], 1);
      mbar_init(&sm.empty[s], kConsumers);
    }
    mbar_init_fence();
  }
  __syncthreads();
  pdl_trigger();
  pdl_wait();

  // Unit u: tile u / splits, its K run u % splits (a tile's runs on neighbouring CTAs).  Tile i's first row and
  // column: groups of kGroupM row tiles, the column tiles in turn inside a group.
  auto run_of = [&](int u, int& kt0, int& kt1) {
    const int r = u % splits;
    kt0 = WQ8 ? r * p.kt_run : 0;
    kt1 = WQ8 ? min(kt0 + p.kt_run, ktiles) : ktiles;
  };
  auto tile_at = [&](int u, int& t0, int& n0) {
    const int i = u / splits;
    const int per_group = kGroupM * p.tiles_n, group = i / per_group;
    const int first_m = group * kGroupM, group_m = min(p.tiles_m - first_m, kGroupM);
    const int in_group = i - group * per_group;
    t0 = (first_m + in_group % group_m) * BT;
    n0 = (in_group / group_m) * BN;
  };

  if (warp == kConsumers) {  // the producer warp: lane 0 keeps the ring full, the others have nothing to do
    if (lane != 0) return;
    int stage = 0;
    unsigned phase = 0;
    for (int i = int(blockIdx.x); i < units; i += int(gridDim.x)) {
      int t0, n0, kt0, kt1;
      tile_at(i, t0, n0);
      run_of(i, kt0, kt1);
      for (int kt = kt0; kt < kt1; ++kt) {
        // A stage's first use waits on the phase before the barrier's first (complete from init).
        mbar_wait(&sm.empty[stage], phase ^ 1u);
        // Box rows past M or N land as zeros (and count in full): they feed only outputs never stored.
        mbar_expect_tx(&sm.full[stage], unsigned(BT + BN) * kBK);
        tma_load_2d(sm.a[stage], &p.a, kt * kBK, t0, &sm.full[stage]);
        tma_load_2d(sm.w[stage], &p.w, kt * kBK, n0, &sm.full[stage]);
        if (++stage == STAGES) stage = 0, phase ^= 1u;
      }
    }
    return;
  }

  // ldmatrix rows: A's wm 16 MI + mi 16 + (lane & 15), 16-byte chunk 2 ks + (lane >> 4); W's wn 8 NI + np 16 +
  // (lane & 7) + 8 (lane >> 4), chunk 2 ks + ((lane >> 3) & 1).  The 64-byte swizzle stores row r's chunk c at
  // 16 (c ^ ((r >> 1) & 3)) of its 64 bytes (from a 512-byte boundary); every row base above is a multiple of 8 plus
  // lane & 7, so (r >> 1) & 3 is (lane >> 1) & 3 for both.  Rows r..r+7 of a matrix then cover all 32 banks.  A row
  // starts on 64 bytes and a stage on 512, so bits 4-5 of an address are its chunk alone: step ks = 1's chunk
  // (2 + h) ^ x is step 0's (h ^ x) ^ 2, its address step 0's ^ 32.  The K loop keeps two addresses and one counter.
  unsigned a0, b0;
  {
    const int w = warp, l = lane, wm = w / WN, wn = w % WN;
    const unsigned xs = unsigned(l >> 1) & 3u;
    a0 = sbase + unsigned(offsetof(S, a)) + unsigned(wm * (16 * MI) + (l & 15)) * kBK + ((unsigned(l >> 4) ^ xs) << 4);
    b0 = sbase + unsigned(offsetof(S, w)) + unsigned(wn * (8 * NI) + (l & 7) + ((l >> 4) << 3)) * kBK +
         ((unsigned((l >> 3) & 1) ^ xs) << 4);
  }

  unsigned it = 0;  // the ring's position: stage it % STAGES, phase (it / STAGES) & 1
  int acc[MI][NI][4];
  for (int i = int(blockIdx.x); i < units; i += int(gridDim.x)) {
    int t0, n0, kt0, kt1;
    tile_at(i, t0, n0);
    run_of(i, kt0, kt1);
    // A warp whose whole block of the tile lies past M or N stores nothing: it keeps its barrier duty only.
    const int wa = tid_now() >> 5;
    const bool active = t0 + (wa / WN) * (16 * MI) < p.M && n0 + (wa % WN) * (8 * NI) < p.N;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0;
    // WQ8: W's stages hold its Q8_0 codes.  This thread's B fragment ni holds W row 8 ni + lane / 4 of the warp's 32
    // (ldmatrix gives lane l row l / 4 of each 8-row matrix), and a k32 step is one Q8_0 block, so
    // i8_row_repack_w_q8_0's arithmetic runs on the fragments in registers: d = max |s_b| of the row (lane l takes the
    // warp's row l, the others get it by shuffle), rn(1 / d), then each code rn(q * rn(s_b * rn(1 / d))).  A stage's
    // two blocks are one 32-bit word of the row's scales (K / 32 is even), loaded two stages ahead so the loads'
    // latency hides behind the stages between.
    constexpr int kSc = WQ8 ? NI : 1;
    static_assert(!WQ8 || 8 * NI == 32, "WQ8: a lane a row of the warp's columns");
    float dmine = 0.f, winv[kSc];
    const uint32_t* wsc[kSc];
    uint32_t sc0[kSc], sc1[kSc];
    if constexpr (WQ8) {
      const int te = tid_now(), wbase = n0 + ((te >> 5) % WN) * (8 * NI), half_nb = p.K >> 6;
      const int mine = wbase + (te & 31);
      if (mine < p.N) {
        // |s_b| in pairs (__hmax2 keeps the other operand of a NaN, as fmaxf does): the same d as the repack's.
        // 16 bytes a load where rows are 16-byte aligned (w_scale is, K % 256 == 0), unrolled so the loads are in
        // flight together.
        const uint32_t* row = reinterpret_cast<const uint32_t*>(p.w_scale) + size_t(mine) * half_nb;
        __half2 m2 = __float2half2_rn(0.f);
        const auto take = [&](uint32_t v) { m2 = __hmax2(m2, __habs2(*reinterpret_cast<const __half2*>(&v))); };
        if ((half_nb & 3) == 0 && (reinterpret_cast<uintptr_t>(p.w_scale) & 15) == 0) {
          const uint4* row4 = reinterpret_cast<const uint4*>(row);
#pragma unroll 8
          for (int j = 0; j < (half_nb >> 2); ++j) {
            const uint4 v = __ldg(row4 + j);
            take(v.x), take(v.y), take(v.z), take(v.w);
          }
        } else {
#pragma unroll 8
          for (int j = 0; j < half_nb; ++j) take(__ldg(row + j));
        }
        dmine = fmaxf(__low2float(m2), __high2float(m2));
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = min(wbase + 8 * ni + ((te & 31) >> 2), p.N - 1);
        const float d = __shfl_sync(0xffffffffu, dmine, 8 * ni + ((te & 31) >> 2));
        winv[ni] = d > 0.f ? __frcp_rn(d) : 0.f;
        wsc[ni] = reinterpret_cast<const uint32_t*>(p.w_scale) + size_t(r) * half_nb;
        sc0[ni] = __ldg(wsc[ni] + kt0);
        sc1[ni] = kt0 + 1 < kt1 ? __ldg(wsc[ni] + kt0 + 1) : 0u;
      }
    }

    for (int kt = kt0; kt < kt1; ++kt, ++it) {
      const unsigned stage = it % unsigned(STAGES);
      uint32_t sc[kSc];
      if constexpr (WQ8) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          sc[ni] = sc0[ni], sc0[ni] = sc1[ni];
          sc1[ni] = kt + 2 < kt1 ? __ldg(wsc[ni] + kt + 2) : 0u;
        }
      }
      mbar_wait(&sm.full[stage], (it / STAGES) & 1u);
      if (active) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {  // two k32 steps a stage
          const unsigned a_s = (a0 + stage * unsigned(BT * kBK)) ^ unsigned(32 * ks);
          const unsigned b_s = (b0 + stage * unsigned(BN * kBK)) ^ unsigned(32 * ks);
          // The step's B fragments (2 NI registers) stay; A's come one 16-row fragment at a time (4 registers), so
          // the 128 x 256 tile's 128 sums, 16 B and 4 A registers fit the 168 a thread of a 9-warp block.
          uint32_t bf[NI][2];
#pragma unroll
          for (int np = 0; np < NI / 2; ++np) {
            uint32_t b4[4];
            ldsm_x4(b4, b_s + unsigned(np * 16 * kBK));
            bf[2 * np][0] = b4[0], bf[2 * np][1] = b4[1];
            bf[2 * np + 1][0] = b4[2], bf[2 * np + 1][1] = b4[3];
          }
          if constexpr (WQ8) {
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
              const float sb = __half2float(__ushort_as_half(uint16_t(sc[ni] >> (16 * ks))));
              const float f = __fmul_rn(sb, winv[ni]);
              bf[ni][0] = requant4(bf[ni][0], f), bf[ni][1] = requant4(bf[ni][1], f);
            }
          }
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) {
            uint32_t af[4];
            ldsm_x4(af, a_s + unsigned(mi * 16 * kBK));
            if (ks == 1 && mi == MI - 1) {
              // Every fragment of the stage is in registers: hand it back before its last MMAs, so the refill
              // overlaps them.  The generic-proxy reads are ordered before the next TMA's async-proxy writes.
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              __syncwarp();
              if ((tid_now() & 31) == 0) mbar_arrive(&sm.empty[stage]);
            }
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) mma_s8(acc[mi][ni], af, bf[ni][0], bf[ni][1]);
          }
        }
      } else {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if ((tid_now() & 31) == 0) mbar_arrive(&sm.empty[stage]);
      }
    }
    if (!active) continue;
    if constexpr (WQ8) {
      if (splits > 1) {
        // This run's sums out, a fence, then one count a warp; the warp whose count is the last adds the other runs'.
        const int tile = i / splits, run = i % splits, w = tid_now() >> 5, l = tid_now() & 31;
        constexpr int kE = MI * NI;  // int4s a thread
        int4* const base = p.part + size_t(tile) * size_t(splits) * kConsumers * kE * 32;
        int4* const mine = base + (size_t(run) * kConsumers + w) * kE * 32 + l;
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
          for (int ni = 0; ni < NI; ++ni)
            __stcg(mine + (mi * NI + ni) * 32,
                   make_int4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]));
        __threadfence();
        __syncwarp();
        unsigned before = 0;
        if (l == 0) before = atomicAdd(p.arrived + size_t(tile) * kConsumers + w, 1u);
        before = __shfl_sync(0xffffffffu, before, 0);
        if (before != unsigned(splits - 1)) continue;
        __threadfence();
        for (int o = 0; o < splits; ++o) {
          if (o == run) continue;
          const int4* const theirs = base + (size_t(o) * kConsumers + w) * kE * 32 + l;
#pragma unroll
          for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
              const int4 v = __ldcg(theirs + (mi * NI + ni) * 32);
              acc[mi][ni][0] += v.x, acc[mi][ni][1] += v.y, acc[mi][ni][2] += v.z, acc[mi][ni][3] += v.w;
            }
        }
        if (l == 0) p.arrived[size_t(tile) * kConsumers + w] = 0u;
      }
    }

    // The epilogue (the producer already fills the next tile's first stages): thread (g, t) holds rows g, g + 8 of
    // each 16-row fragment and columns 2 t, 2 t + 1 of each 8-column one.  The tile's corner is taken again here and
    // the row and column kept opaque, so nothing but the sums and the ring's counters lives through the K loop.
    tile_at(i, t0, n0);
    const int te = tid_now(), wm = (te >> 5) / WN, wn = (te >> 5) % WN, g = (te & 31) >> 2, t = te & 3;
    int r0 = t0 + wm * (16 * MI) + g, c0 = n0 + wn * (8 * NI) + 2 * t;
    asm volatile("" : "+r"(r0), "+r"(c0));
    float da[MI][2];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = r0 + mi * 16 + 8 * h;
        da[mi][h] = r < p.M ? p.a_rs[r] : 0.f;
      }
    // WQ8: column 8 ni + 2 t (+ 1) of the warp's is W row 8 ni + 2 t (+ 1), whose d its lane holds.
    float dwq[NI][2];
    if constexpr (WQ8) {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int j = 0; j < 2; ++j) dwq[ni][j] = __shfl_sync(0xffffffffu, dmine, 8 * ni + 2 * t + j);
    }
    // A full, aligned tile overwriting y needs no per-pair checks.  Every c is even, so an even
    // stride preserves the base alignment.  Keep the column order to free each fragment's registers.
    auto store = [&](auto full) {
      constexpr bool Full = decltype(full)::value;
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int c = c0 + ni * 8;
        if (!Full && c >= p.N) continue;
        const bool pair = Full || c + 1 < p.N;
        // Plain loads, never __ldg: w_rs may come from the kernel before (i8_row_repack_w_q8_0 in the same stream).
        const float dw0 = WQ8 ? dwq[ni][0] : p.w_rs[c], dw1 = pair ? (WQ8 ? dwq[ni][1] : p.w_rs[c + 1]) : 0.f;
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int r = r0 + mi * 16 + 8 * h;
            if (!Full && r >= p.M) continue;
            // Round each pair's scales first, then multiply by the rounded integer dots, lane by lane.
            const float a = da[mi][h];
            const float2 scale = __fmul2_rn(make_float2(a, a), make_float2(dw0, dw1));
            const float2 dot = make_float2(__int2float_rn(acc[mi][ni][2 * h]), __int2float_rn(acc[mi][ni][2 * h + 1]));
            const float2 v = __fmul2_rn(dot, scale);
            if constexpr (OUT_BF16) {
              bf16* dst = p.y16 + size_t(r) * p.ldy + c;
              if (Full || (pair && (reinterpret_cast<uintptr_t>(dst) & 3) == 0)) {
                *reinterpret_cast<uint32_t*>(dst) = pack_bf16(v.x, v.y);
              } else {
                dst[0] = __float2bfloat16_rn(v.x);
                if (pair) dst[1] = __float2bfloat16_rn(v.y);
              }
            } else {
              float* dst = p.y + size_t(r) * p.ldy + c;
              if (Full || (pair && (reinterpret_cast<uintptr_t>(dst) & 7) == 0)) {
                float2 o = v;
                if (!Full && p.accumulate) {
                  const float2 y0 = *reinterpret_cast<const float2*>(dst);
                  o.x = __fadd_rn(y0.x, v.x), o.y = __fadd_rn(y0.y, v.y);
                }
                *reinterpret_cast<float2*>(dst) = o;
              } else {
                dst[0] = p.accumulate ? __fadd_rn(dst[0], v.x) : v.x;
                if (pair) dst[1] = p.accumulate ? __fadd_rn(dst[1], v.y) : v.y;
              }
            }
          }
      }
    };
    const bool aligned = OUT_BF16 ? (reinterpret_cast<uintptr_t>(p.y16) & 3) == 0
                                  : (reinterpret_cast<uintptr_t>(p.y) & 7) == 0;
    if (!WQ8 && p.M - t0 >= BT && p.N - n0 >= BN && (p.ldy & 1) == 0 && aligned && !p.accumulate)
      store(std::true_type{});
    else
      store(std::false_type{});
  }
}

template <bool OUT_BF16>
__global__ void __launch_bounds__(288, 1) k_gemm_i8_row_128x256(const __grid_constant__ Params p) {
  gemm_i8_row_body<128, 256, 2, 4, 4, OUT_BF16, false>(p);
}
template <bool OUT_BF16>
__global__ void __launch_bounds__(160, 2) k_gemm_i8_row_64x128(const __grid_constant__ Params p) {
  gemm_i8_row_body<64, 128, 2, 2, 4, OUT_BF16, false>(p);
}
// W's Q8_0 codes converted in registers: 1 x 4 consumer warps of 64 x 32, so each code is converted once a tile.
template <bool OUT_BF16>
__global__ void __launch_bounds__(160, 2) k_gemm_i8_row_q8w(const __grid_constant__ Params p) {
  gemm_i8_row_body<64, 128, 1, 4, 4, OUT_BF16, true>(p);
}
// The same on 128-row tiles (1 x 4 consumer warps of 128 x 32): each code converted once for 128 rows of A.
template <bool OUT_BF16>
__global__ void __launch_bounds__(160, 1) k_gemm_i8_row_q8w128(const __grid_constant__ Params p) {
  gemm_i8_row_body<128, 128, 1, 4, 4, OUT_BF16, true>(p);
}
constexpr size_t kSmemWide = kSmemBytes<128, 256, 4>, kSmemNarrow = kSmemBytes<64, 128, 4>,
                 kSmemQ8w128 = kSmemBytes<128, 128, 4>;

// ---- a Hyper-Connection's down/inject projection with its split fused ----
// W [256 + streams][K] in one pass over A: 128-row tiles of all 256 + streams columns, so A is read once (the
// 64 x 128 tile reads it three times for N = 260).  10 warps (320 threads, 168 registers a thread as 9 warps get:
// two of the SM's register-file quarters hold 3 of them): warps 0..7 the 128 x 256 tile's consumers exactly as
// k_gemm_i8_row_128x256's (2 x 4 of 64 x 64), warp 8 the inject columns (128 x 8, its A fragments from the same
// stage, W's 8 inject rows one ldmatrix.x4 a stage), warp 9's lane 0 the TMA producer (A's 128 rows, W's 256 rank
// rows, its 8 inject rows: past streams they land as zeros).  The epilogue writes act = silu(val / streams) (float32
// and/or per-row INT8, k_i8_row_quant_f32's rounding over the row's 256 values) and inject = val.
constexpr int kDownRank = 256, kDownMaxStreams = 8, kDownStages = 4;
struct DownSplitParams {
  TmaMap a, w, w_inj;    // A [M][K] (128-row boxes), W's rank rows [256][K] (256-row boxes), inject rows (8-row boxes)
  const float* a_rs;     // [M]
  const float* w_rs;     // [256 + streams]
  float* act;            // [M][256] or null
  int8_t* act_i8;        // [M][256] or null (WRITE_I8)
  float* act_rs;         // [M] (WRITE_I8)
  float* inject;         // [M][streams] or null
  int M, K, streams, tiles_m;
};
struct DownSplitSmem {
  uint8_t a[kDownStages][128 * kBK];
  uint8_t w[kDownStages][kDownRank * kBK];
  uint8_t w_inj[kDownStages][kDownMaxStreams * kBK];  // 512 bytes a stage: the swizzle's period
  unsigned long long full[kDownStages], empty[kDownStages];
  float row_max[2][8][4];  // [wm][g][wn]: a consumer warp's largest |act| of its 16 columns of row g of a step
};
constexpr size_t kSmemDownSplit = sizeof(DownSplitSmem) + kAlign;
static_assert(kSmemDownSplit <= 101376, "the fused down/inject tile fits in a block's shared memory");
static_assert(offsetof(DownSplitSmem, w_inj) % kAlign == 0 && offsetof(DownSplitSmem, row_max) % 16 == 0,
              "the inject stages start on the swizzle's period; a row's four maxima load as one float4");

template <bool WRITE_I8>
__global__ void __launch_bounds__(320, 1) k_gemm_i8_row_hc_down_split(const __grid_constant__ DownSplitParams p) {
  constexpr int BT = 128, BN = kDownRank, WN = 4, MI = 4, NI = 8, kConsumers = 8, STAGES = kDownStages;
  using S = DownSplitSmem;
  extern __shared__ unsigned char raw[];
  S& sm = *reinterpret_cast<S*>(raw + ((kAlign - (saddr(raw) & (kAlign - 1))) & (kAlign - 1)));
  const unsigned sbase = saddr(&sm);
  const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  const int tiles = p.tiles_m, ktiles = p.K / kBK;

  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&sm.full[s], 1);
      mbar_init(&sm.empty[s], kConsumers + 1);  // the 8 rank warps and the inject warp
    }
    mbar_init_fence();
  }
  __syncthreads();
  pdl_trigger();
  pdl_wait();

  if (warp == kConsumers + 1) {  // the producer warp
    if (lane != 0) return;
    int stage = 0;
    unsigned phase = 0;
    for (int i = int(blockIdx.x); i < tiles; i += int(gridDim.x)) {
      for (int kt = 0; kt < ktiles; ++kt) {
        mbar_wait(&sm.empty[stage], phase ^ 1u);
        mbar_expect_tx(&sm.full[stage], unsigned(BT + BN + kDownMaxStreams) * kBK);
        tma_load_2d(sm.a[stage], &p.a, kt * kBK, i * BT, &sm.full[stage]);
        tma_load_2d(sm.w[stage], &p.w, kt * kBK, 0, &sm.full[stage]);
        tma_load_2d(sm.w_inj[stage], &p.w_inj, kt * kBK, 0, &sm.full[stage]);
        stage = (stage + 1) & (STAGES - 1);
        phase ^= stage == 0 ? 1u : 0u;
      }
    }
    return;
  }

  if (warp == kConsumers) {  // the inject warp: all 128 rows (MI = 8) by the 8 inject columns (NI = 1)
    // A as the rank warps read it (rows mi 16 + (lane & 15), chunk 2 ks + (lane >> 4)); W's 8 inject rows as one
    // ldmatrix.x4 a stage: lanes 8 j..8 j + 7 give matrix j's rows (lane & 7) at chunk j, so b4[0], b4[1] are step
    // ks = 0's two k16 halves and b4[2], b4[3] step 1's.  Row r's chunk c sits at 16 (c ^ ((r >> 1) & 3)).
    const unsigned xs = unsigned(lane >> 1) & 3u;
    const unsigned a0 = sbase + unsigned(offsetof(S, a)) + unsigned(lane & 15) * kBK + ((unsigned(lane >> 4) ^ xs) << 4);
    const unsigned bi = sbase + unsigned(offsetof(S, w_inj)) + unsigned(lane & 7) * kBK +
                        ((unsigned(lane >> 3) ^ xs) << 4);
    unsigned it = 0;
    for (int i = int(blockIdx.x); i < tiles; i += int(gridDim.x)) {
      int acc[8][4];
#pragma unroll
      for (int mi = 0; mi < 8; ++mi)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[mi][e] = 0;
      for (int kt = 0; kt < ktiles; ++kt, ++it) {
        const unsigned stage = it & unsigned(STAGES - 1);
        mbar_wait(&sm.full[stage], (it / STAGES) & 1u);
        uint32_t b4[4];
        ldsm_x4(b4, bi + stage * unsigned(kDownMaxStreams * kBK));
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const unsigned a_s = (a0 + stage * unsigned(BT * kBK)) ^ unsigned(32 * ks);
#pragma unroll
          for (int mi = 0; mi < 8; ++mi) {
            uint32_t af[4];
            ldsm_x4(af, a_s + unsigned(mi * 16 * kBK));
            if (ks == 1 && mi == 7) {
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              __syncwarp();
              if ((tid_now() & 31) == 0) mbar_arrive(&sm.empty[stage]);
            }
            mma_s8(acc[mi], af, b4[2 * ks], b4[2 * ks + 1]);
          }
        }
      }
      if (!p.inject) continue;
      // Thread (g, t): rows 16 mi + g (+ 8), columns 2 t, 2 t + 1; w_rs read only within its 256 + streams entries.
      const int l = tid_now() & 31, g = l >> 2, t = l & 3, c = 2 * t;
      const float dw0 = c < p.streams ? p.w_rs[kDownRank + c] : 0.f;
      const float dw1 = c + 1 < p.streams ? p.w_rs[kDownRank + c + 1] : 0.f;
#pragma unroll
      for (int mi = 0; mi < 8; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = i * BT + mi * 16 + 8 * h + g;
          if (r >= p.M) continue;
          const float da = p.a_rs[r];
          float* dst = p.inject + size_t(r) * p.streams + c;
          if (c < p.streams) dst[0] = __fmul_rn(__int2float_rn(acc[mi][2 * h]), __fmul_rn(da, dw0));
          if (c + 1 < p.streams) dst[1] = __fmul_rn(__int2float_rn(acc[mi][2 * h + 1]), __fmul_rn(da, dw1));
        }
    }
    return;
  }

  // The rank warps: k_gemm_i8_row_128x256's K loop (gemm_i8_row_body's addressing, n0 = 0).
  unsigned a0, b0;
  {
    const int w = warp, l = lane, wm = w / WN, wn = w % WN;
    const unsigned xs = unsigned(l >> 1) & 3u;
    a0 = sbase + unsigned(offsetof(S, a)) + unsigned(wm * (16 * MI) + (l & 15)) * kBK + ((unsigned(l >> 4) ^ xs) << 4);
    b0 = sbase + unsigned(offsetof(S, w)) + unsigned(wn * (8 * NI) + (l & 7) + ((l >> 4) << 3)) * kBK +
         ((unsigned((l >> 3) & 1) ^ xs) << 4);
  }

  unsigned it = 0;
  int acc[MI][NI][4];
  for (int i = int(blockIdx.x); i < tiles; i += int(gridDim.x)) {
    // A row half wholly past M stores nothing (its 4 warps alike: the tile spans every column), barrier duty only.
    const bool active = i * BT + ((tid_now() >> 5) / WN) * (16 * MI) < p.M;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0;

    for (int kt = 0; kt < ktiles; ++kt, ++it) {
      const unsigned stage = it & unsigned(STAGES - 1);
      mbar_wait(&sm.full[stage], (it / STAGES) & 1u);
      if (active) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const unsigned a_s = (a0 + stage * unsigned(BT * kBK)) ^ unsigned(32 * ks);
          const unsigned b_s = (b0 + stage * unsigned(BN * kBK)) ^ unsigned(32 * ks);
          uint32_t bf[NI][2];
#pragma unroll
          for (int np = 0; np < NI / 2; ++np) {
            uint32_t b4[4];
            ldsm_x4(b4, b_s + unsigned(np * 16 * kBK));
            bf[2 * np][0] = b4[0], bf[2 * np][1] = b4[1];
            bf[2 * np + 1][0] = b4[2], bf[2 * np + 1][1] = b4[3];
          }
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) {
            uint32_t af[4];
            ldsm_x4(af, a_s + unsigned(mi * 16 * kBK));
            if (ks == 1 && mi == MI - 1) {
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              __syncwarp();
              if ((tid_now() & 31) == 0) mbar_arrive(&sm.empty[stage]);
            }
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) mma_s8(acc[mi][ni], af, bf[ni][0], bf[ni][1]);
          }
        }
      } else {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if ((tid_now() & 31) == 0) mbar_arrive(&sm.empty[stage]);
      }
    }
    if (!active) continue;

    // Thread (g, t) of warp (wm, wn): rows wm 64 + 16 mi + g (+ 8), columns wn 64 + 8 ni + 2 t (+ 1).  val as
    // gemm_i8_row_body rounds it, act = silu(val / streams) as k_hc_down_split computes it.
    const int te = tid_now(), wm = (te >> 5) / WN, wn = (te >> 5) % WN, g = (te & 31) >> 2, t = te & 3;
    int r0 = i * BT + wm * (16 * MI) + g, c0 = wn * (8 * NI) + 2 * t;
    asm volatile("" : "+r"(r0), "+r"(c0));
    const float fs = float(p.streams);
    if constexpr (!WRITE_I8) {
      float da[MI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = r0 + mi * 16 + 8 * h;
          da[mi][h] = r < p.M ? p.a_rs[r] : 0.f;
        }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int c = c0 + ni * 8;
        const float dw0 = p.w_rs[c], dw1 = p.w_rs[c + 1];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int r = r0 + mi * 16 + 8 * h;
            if (r >= p.M) continue;
            const float v0 = __fmul_rn(__int2float_rn(acc[mi][ni][2 * h]), __fmul_rn(da[mi][h], dw0));
            const float v1 = __fmul_rn(__int2float_rn(acc[mi][ni][2 * h + 1]), __fmul_rn(da[mi][h], dw1));
            float* dst = p.act + size_t(r) * kDownRank + c;
            const float2 o = make_float2(silu(v0 / fs), silu(v1 / fs));
            if ((reinterpret_cast<uintptr_t>(dst) & 7) == 0) {
              *reinterpret_cast<float2*>(dst) = o;
            } else {
              dst[0] = o.x, dst[1] = o.y;
            }
          }
      }
    } else {
      // A step (mi, h) at a time: the row's 256 values lie across the 4 warps of this row half (16 each, 4 threads a
      // warp), so the largest magnitude goes t through shuffles, wn through row_max, the 4 warps alone meeting at a
      // named barrier (1 + wm; the inject and producer warps never wait on it).  The second barrier keeps row_max
      // until every warp of the half has read it.
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = r0 + mi * 16 + 8 * h;
          const float da = r < p.M ? p.a_rs[r] : 0.f;
          float v[NI][2];
          float m = 0.f;
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            const int c = c0 + ni * 8;
            const float dw0 = p.w_rs[c], dw1 = p.w_rs[c + 1];
            v[ni][0] = silu(__fmul_rn(__int2float_rn(acc[mi][ni][2 * h]), __fmul_rn(da, dw0)) / fs);
            v[ni][1] = silu(__fmul_rn(__int2float_rn(acc[mi][ni][2 * h + 1]), __fmul_rn(da, dw1)) / fs);
            m = fmaxf(m, fmaxf(fabsf(v[ni][0]), fabsf(v[ni][1])));
          }
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
          if (t == 0) sm.row_max[wm][g][wn] = m;
          half_bar(wm);
          const float4 rm = *reinterpret_cast<const float4*>(sm.row_max[wm][g]);
          const float dg = q8_scale_of(fmaxf(fmaxf(rm.x, rm.y), fmaxf(rm.z, rm.w)));
          const float rcp = (dg > 0.f && dg <= 3.402823466e38f) ? __frcp_rn(dg) : 0.f;
          if (r < p.M) {
            if (wn == 0 && t == 0) p.act_rs[r] = dg;
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
              const int c = c0 + ni * 8;
              bool ok0 = rcp > 0.f, ok1 = ok0;
              int n0 = q8_of_rcp(v[ni][0], rcp, ok0), n1 = q8_of_rcp(v[ni][1], rcp, ok1);
              if (!ok0) n0 = q8_of(v[ni][0], dg);
              if (!ok1) n1 = q8_of(v[ni][1], dg);
              *reinterpret_cast<uint16_t*>(p.act_i8 + size_t(r) * kDownRank + c) =
                  uint16_t(uint32_t(uint8_t(int8_t(n0))) | (uint32_t(uint8_t(int8_t(n1))) << 8));
              if (p.act) {
                float* dst = p.act + size_t(r) * kDownRank + c;
                if ((reinterpret_cast<uintptr_t>(dst) & 7) == 0) {
                  *reinterpret_cast<float2*>(dst) = make_float2(v[ni][0], v[ni][1]);
                } else {
                  dst[0] = v[ni][0], dst[1] = v[ni][1];
                }
              }
            }
          }
          half_bar(wm);
        }
    }
  }
}

// ---- Q8_0 -> per-row INT8 ----

__device__ __forceinline__ uint4 requant16(uint4 v, float r) {
  return make_uint4(requant4(v.x, r), requant4(v.y, r), requant4(v.z, r), requant4(v.w, r));
}
// Block b's scale: W's binary16 ones are weights (read-only for the kernel's life); A's float32 ones come from the
// kernel before, so plain loads after pdl_wait (never __ldg: device.cuh's pdl_trigger).
__device__ __forceinline__ float block_scale(const uint16_t* s, int b) { return __half2float(__ushort_as_half(__ldg(s + b))); }
__device__ __forceinline__ float block_scale(const float* s, int b) { return s[b]; }

constexpr int kRowWarps = 8;  // rows (warps) a block of the per-row kernels

// One warp a row: the row's scale d = max |s_b| from its block scales, then each code rn(q * (s_b * rn(1 / d))).
// In place (dst == src) is safe: the warp reads all of the row's scales before any code, and each lane then reads and
// writes only its own bytes (no other lane or warp touches them).  src and dst 16-byte aligned: a lane takes 16 bytes
// of one block, 512 bytes a warp step, two steps loaded before either is stored; the rest of the row 4 bytes a lane,
// 128 a warp step.
template <class ScaleT>
__global__ void __launch_bounds__(32 * kRowWarps) k_i8_row_repack_q8_0(const int8_t* src, const ScaleT* scale, int rows,
                                                                      int K, int8_t* dst, float* row_scale) {
  pdl_trigger();
  pdl_wait();
  const int lane = int(threadIdx.x) & 31, row = int(blockIdx.x) * kRowWarps + (int(threadIdx.x) >> 5);
  if (row >= rows) return;
  const int nb = K >> 5;
  const ScaleT* sc = scale + size_t(row) * nb;
  float m = 0.f;
  for (int b = lane; b < nb; b += 32) m = fmaxf(m, fabsf(block_scale(sc, b)));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float inv = m > 0.f ? __frcp_rn(m) : 0.f;
  if (lane == 0) row_scale[row] = m;
  const int8_t* s = src + size_t(row) * K;
  int8_t* d = dst + size_t(row) * K;
  int off = 0;
  for (; off + 1024 <= K; off += 1024) {
    const int o0 = off + 16 * lane, o1 = o0 + 512;
    const uint4 v0 = *reinterpret_cast<const uint4*>(s + o0), v1 = *reinterpret_cast<const uint4*>(s + o1);
    const float r0 = __fmul_rn(block_scale(sc, o0 >> 5), inv), r1 = __fmul_rn(block_scale(sc, o1 >> 5), inv);
    *reinterpret_cast<uint4*>(d + o0) = requant16(v0, r0);
    *reinterpret_cast<uint4*>(d + o1) = requant16(v1, r1);
  }
  if (off + 512 <= K) {
    const int o = off + 16 * lane;
    const uint4 v = *reinterpret_cast<const uint4*>(s + o);
    *reinterpret_cast<uint4*>(d + o) = requant16(v, __fmul_rn(block_scale(sc, o >> 5), inv));
    off += 512;
  }
  for (; off < K; off += 128) {
    const int o = off + 4 * lane;
    if (o >= K) break;
    const uint32_t v = *reinterpret_cast<const uint32_t*>(s + o);
    *reinterpret_cast<uint32_t*>(d + o) = requant4(v, __fmul_rn(block_scale(sc, o >> 5), inv));
  }
}

// Four values' codes at one row scale dg (rcp: its reciprocal, 0 where none): k_stage_q8's rounding.
__device__ __forceinline__ uint32_t q8_codes4(const float (&f)[4], float dg, float rcp) {
  uint32_t w = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    bool ok = rcp > 0.f;
    int n = q8_of_rcp(f[j], rcp, ok);
    if (!ok) n = q8_of(f[j], dg);
    w |= uint32_t(uint8_t(int8_t(n))) << (8 * j);
  }
  return w;
}
__device__ __forceinline__ float q8_rcp_of(float dg) {
  return (dg > 0.f && dg <= 3.402823466e38f) ? __frcp_rn(dg) : 0.f;
}

// float32 rows to per-row INT8: TPR threads a row (256 / TPR rows a block), x read twice (its largest magnitude, then
// the codes; the second read mostly from L1/L2), 16 bytes a thread in, 4 out.  The largest magnitude is an fmaxf
// reduction: the same value in any order (fmaxf passes over a NaN, and m starts at 0).
template <int TPR>
__global__ void __launch_bounds__(256) k_i8_row_quant_f32(const float* x, int rows, int K, int8_t* out,
                                                         float* row_scale) {
  constexpr int kRows = 256 / TPR, kWarps = TPR / 32;
  static_assert(TPR % 32 == 0 && 256 % TPR == 0, "whole warps, whole rows a block");
  __shared__ float part[kRows][kWarps];
  pdl_trigger();
  pdl_wait();
  const int t = int(threadIdx.x) % TPR, sub = int(threadIdx.x) / TPR, row = int(blockIdx.x) * kRows + sub;
  const bool live = row < rows;  // no return before the block's barrier
  const float* xr = x + size_t(live ? row : 0) * K;
  float m = 0.f;
  if (live)
    for (int o = 4 * t; o < K; o += 4 * TPR) {
      const float4 v = *reinterpret_cast<const float4*>(xr + o);
      m = fmaxf(fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y))), fmaxf(fabsf(v.z), fabsf(v.w)));
    }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if constexpr (kWarps > 1) {
    if ((t & 31) == 0) part[sub][t >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kWarps; ++w) m = fmaxf(m, part[sub][w]);
  }
  if (!live) return;
  const float dg = q8_scale_of(m), rcp = q8_rcp_of(dg);
  if (t == 0) row_scale[row] = dg;
  int8_t* q = out + size_t(row) * K;
  for (int o = 4 * t; o < K; o += 4 * TPR) {
    const float4 v = *reinterpret_cast<const float4*>(xr + o);
    const float f[4] = {v.x, v.y, v.z, v.w};
    *reinterpret_cast<uint32_t*>(q + o) = q8_codes4(f, dg, rcp);
  }
}

// A CTA's row to int8 from the registers that hold its values: thread t the values 4 t + 4 T u (u < C, T the CTA's
// threads) below n, in v[u]; one scale for the row, or (BLOCKS) one every 256 values, which are 64 threads' v[u].
// k_i8_row_quant_f32's scale and codes over those values.
template <int T, bool BLOCKS, int C>
__device__ __forceinline__ void put_i8(const float (&v)[C][4], int n, int8_t* q, float* scale) {
  constexpr int kWarps = T / 32, kGroups = BLOCKS ? C : 1, kShare = BLOCKS ? 2 : kWarps;  // warps that share a scale
  static_assert(kWarps % kShare == 0);
  __shared__ float part[kGroups][kWarps];
  const int t = int(threadIdx.x), warp = t >> 5, first = warp / kShare * kShare;
  float m[kGroups];
#pragma unroll
  for (int g = 0; g < kGroups; ++g) m[g] = 0.f;
#pragma unroll
  for (int u = 0; u < C; ++u)
    if (float& most = m[BLOCKS ? u : 0]; 4 * (t + T * u) < n)
      most = fmaxf(fmaxf(most, fmaxf(fabsf(v[u][0]), fabsf(v[u][1]))), fmaxf(fabsf(v[u][2]), fabsf(v[u][3])));
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m[g] = fmaxf(m[g], __shfl_xor_sync(0xffffffffu, m[g], o));
    if ((t & 31) == 0) part[g][warp] = m[g];
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
#pragma unroll
    for (int w = 0; w < kShare; ++w) m[g] = fmaxf(m[g], part[g][first + w]);
    const float dg = q8_scale_of(m[g]), rcp = q8_rcp_of(dg);
    if (BLOCKS ? t % 64 == 0 && 4 * (t + T * g) < n : t == 0) scale[BLOCKS ? (t + T * g) / 64 : 0] = dg;
#pragma unroll
    for (int u = BLOCKS ? g : 0; u < (BLOCKS ? g + 1 : C); ++u)
      if (const int i = 4 * (t + T * u); i < n) *reinterpret_cast<uint32_t*>(q + i) = q8_codes4(v[u], dg, rcp);
  }
}

// float32 rows to int8 with a scale every 256 values: 4 of them a warpgroup's half and step, whose values stay in
// registers.
__global__ void __launch_bounds__(256) k_i8_block_quant_f32(const float* x, int ldx, int rows, int K, int8_t* out,
                                                            float* scale) {
  constexpr int C = 4;  // blocks a warp pair
  __shared__ float part[C][8];
  pdl_trigger();
  pdl_wait();
  const int t = int(threadIdx.x), warp = t >> 5, per = K / kI8Block;
  const int64_t first = (int64_t(blockIdx.x) * 4 + (t >> 6)) * C, blocks = int64_t(rows) * per;
  float v[C][4], m[C];
#pragma unroll
  for (int c = 0; c < C; ++c) {
    m[c] = 0.f;
    if (first + c < blocks) {
      const int r = int((first + c) / per), j = int((first + c) % per);
      const float4 f = *reinterpret_cast<const float4*>(x + size_t(r) * ldx + kI8Block * j + 4 * (t & 63));
      v[c][0] = f.x, v[c][1] = f.y, v[c][2] = f.z, v[c][3] = f.w;
      m[c] = fmaxf(fmaxf(0.f, fmaxf(fabsf(f.x), fabsf(f.y))), fmaxf(fabsf(f.z), fabsf(f.w)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m[c] = fmaxf(m[c], __shfl_xor_sync(0xffffffffu, m[c], o));
    if ((t & 31) == 0) part[c][warp] = m[c];
  }
  __syncthreads();
#pragma unroll
  for (int c = 0; c < C; ++c)
    if (first + c < blocks) {
      const int r = int((first + c) / per), j = int((first + c) % per);
      const float dg = q8_scale_of(fmaxf(m[c], part[c][warp ^ 1])), rcp = q8_rcp_of(dg);
      if ((t & 63) == 0) scale[size_t(r) * i8_block_scales(K) + j] = dg;
      *reinterpret_cast<uint32_t*>(out + size_t(r) * K + kI8Block * j + 4 * (t & 63)) = q8_codes4(v[c], dg, rcp);
    }
}

// rmsnorm's row (k_rmsnorm's sums and values) straight to int8 (put_i8): a row a CTA, C float4s a thread (n <= 512 C).
constexpr int kNormRowThreads = 128;
template <int C, bool BLOCKS>
__global__ void __launch_bounds__(kNormRowThreads, 2)
    k_rmsnorm_i8(const float* x, int ldx, const float* w, float offset, float eps, int n, int8_t* out, float* scale) {
  pdl_trigger();
  const int r = int(blockIdx.x), t = int(threadIdx.x);
  float gain[C][4], v[C][4];
#pragma unroll
  for (int u = 0; u < C; ++u)
    if (const int i = 4 * t + 512 * u; i < n) {
      const float4 g = *reinterpret_cast<const float4*>(w + i);
      gain[u][0] = __fadd_rn(offset, g.x), gain[u][1] = __fadd_rn(offset, g.y);
      gain[u][2] = __fadd_rn(offset, g.z), gain[u][3] = __fadd_rn(offset, g.w);
    }
  pdl_wait();
  const float* xr = x + size_t(r) * ldx;
#pragma unroll
  for (int u = 0; u < C; ++u)
    if (const int i = 4 * t + 512 * u; i < n) {
      const float4 f = *reinterpret_cast<const float4*>(xr + i);
      v[u][0] = f.x, v[u][1] = f.y, v[u][2] = f.z, v[u][3] = f.w;
    }
  float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int u = 0; u < C; ++u)
    if (4 * t + 512 * u < n)
#pragma unroll
      for (int j = 0; j < 4; ++j) s[j] = __fmaf_rn(v[u][j], v[u][j], s[j]);
  __shared__ float sh[16];
  const float inv = rsqrtf(block512_sum_from128(s[0], s[1], s[2], s[3], sh) / n + eps);
#pragma unroll
  for (int u = 0; u < C; ++u)
    if (4 * t + 512 * u < n)
#pragma unroll
      for (int j = 0; j < 4; ++j) v[u][j] = rms_value_gain(v[u][j], inv, gain[u][j]);
  put_i8<kNormRowThreads, BLOCKS>(v, n, out + size_t(r) * n, scale + size_t(r) * (BLOCKS ? i8_block_scales(n) : 1));
}

// swiglu's row (k_swiglu_vec4's values of a gated activation) straight to int8 (put_i8): a row a CTA, C float4s of the
// gate and of up a thread (I <= 2,048 C).
constexpr int kGluRowThreads = 512;
template <int C, bool BLOCKS>
__global__ void __launch_bounds__(kGluRowThreads, 1)
    k_swiglu_i8(const float* gu, int ld, int I, int act, int8_t* out, float* scale) {
  pdl_trigger();
  pdl_wait();
  const int r = int(blockIdx.x), t = int(threadIdx.x);
  const float* g = gu + size_t(r) * ld;
  float v[C][4];
#pragma unroll
  for (int u = 0; u < C; ++u)
    if (const int i = 4 * (t + kGluRowThreads * u); i < I) {
      const float4 a = *reinterpret_cast<const float4*>(g + i), b = *reinterpret_cast<const float4*>(g + I + i);
      v[u][0] = eval_glu_act(act, false, a.x, b.x), v[u][1] = eval_glu_act(act, false, a.y, b.y);
      v[u][2] = eval_glu_act(act, false, a.z, b.z), v[u][3] = eval_glu_act(act, false, a.w, b.w);
    }
  put_i8<kGluRowThreads, BLOCKS>(v, I, out + size_t(r) * I, scale + size_t(r) * (BLOCKS ? i8_block_scales(I) : 1));
}

// hc_down_split on a down/inject GEMM's rows (proj [M][ld]: rank values, then streams): act = silu(val / streams)
// (k_hc_down_split's arithmetic) into act [M][rank] and/or act_i8 [M][rank] with act_rs [M] (k_i8_row_quant_f32's
// rounding over the row), inject [M][streams] = the row's last streams values.  A warp a row, 4 values a lane a step;
// silu taken again for the codes (the same value).
__global__ void __launch_bounds__(32 * kRowWarps) k_hc_down_split_rows(const float* proj, int ld, int rank, int streams,
                                                                      int M, float* act, int8_t* act_i8, float* act_rs,
                                                                      float* inject) {
  pdl_trigger();
  pdl_wait();
  const int lane = int(threadIdx.x) & 31, row = int(blockIdx.x) * kRowWarps + (int(threadIdx.x) >> 5);
  if (row >= M) return;
  const float* pr = proj + size_t(row) * ld;
  const float fs = float(streams);
  const auto act4 = [&](int o, float (&v)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = silu(pr[o + j] / fs);
  };
  float m = 0.f;
  for (int o = 4 * lane; o < rank; o += 128) {
    float v[4];
    act4(o, v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (act) act[size_t(row) * rank + o + j] = v[j];
      m = fmaxf(m, fabsf(v[j]));
    }
  }
  if (inject && lane < streams) inject[size_t(row) * streams + lane] = pr[rank + lane];
  if (!act_i8) return;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float dg = q8_scale_of(m), rcp = q8_rcp_of(dg);
  if (lane == 0) act_rs[row] = dg;
  for (int o = 4 * lane; o < rank; o += 128) {
    float v[4];
    act4(o, v);
    *reinterpret_cast<uint32_t*>(act_i8 + size_t(row) * rank + o) = q8_codes4(v, dg, rcp);
  }
}

// Codes [rows][K] (bytes), boxes of box_rows rows x 64 bytes swizzled by 64 bytes; rows past the matrix read as zeros.
bool map_codes(TmaMap* m, const void* base, int K, int rows, int box_rows) {
  return tma_encode_2d_u8(m, base, uint64_t(K), uint64_t(rows), uint32_t(kBK), uint32_t(box_rows),
                          CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
}

// y (float32, onto it or not) or y16 (OUT_BF16), the tile chosen by the wave estimate unless forced.
template <bool OUT_BF16>
bool launch_i8_row(const int8_t* A, const float* a_rs, const int8_t* W, const float* w_rs, int N, int K, float* y,
                   bf16* y16, int ldy, int M, bool accumulate, cudaStream_t st, int tile) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  if (M < 1 || N < 1 || K < kBK || K % kBK || K > kMaxK || ldy < N || !A || !W || !a_rs || !w_rs || !al16(A) ||
      !al16(W) || (tile != 0 && tile != 64 && tile != 128) || (OUT_BF16 ? (!y16 || accumulate) : !y) ||
      !gemm_i8_row_tma_supported())
    return false;
  // Time in units of a 64 x 128 tile's K loop: a 128 x 256 tile is 4, one an SM; two co-resident 64 x 128 tiles
  // take about 2.5 together (each a quarter of the work at ~1.25x the cost a product: twice the L2 bytes and
  // more fragment loads a MMA).  The wide tile unless its waves leave enough SMs idle that the narrow one is sooner.
  const int64_t sms = device_sm_count();
  const int64_t tm_l = (M + 127) / 128, tn_l = (N + 255) / 256, tm_s = (M + 63) / 64, tn_s = (N + 127) / 128;
  if (tm_s * tn_s > INT32_MAX) return false;
  const int64_t waves_l = (tm_l * tn_l + sms - 1) / sms, waves_s = (tm_s * tn_s + 2 * sms - 1) / (2 * sms);
  const bool wide = tile ? tile == 128 : waves_l * 8 <= waves_s * 5;
  Params p{};
  if (!map_codes(&p.a, A, K, M, wide ? 128 : 64) || !map_codes(&p.w, W, K, N, wide ? 256 : 128)) return false;
  p.a_rs = a_rs, p.w_rs = w_rs, p.y = y, p.y16 = y16;
  p.ldy = ldy, p.M = M, p.N = N, p.K = K, p.accumulate = int(accumulate);
  p.tiles_m = int(wide ? tm_l : tm_s), p.tiles_n = int(wide ? tn_l : tn_s);
  const int64_t tiles = int64_t(p.tiles_m) * p.tiles_n;
  if (wide) {
    const unsigned grid = unsigned(std::min<int64_t>(tiles, sms));
    k_gemm_i8_row_128x256<OUT_BF16><<<grid, 288, kSmemWide, st>>>(p);
  } else {
    const unsigned grid = unsigned(std::min<int64_t>(tiles, 2 * sms));
    k_gemm_i8_row_64x128<OUT_BF16><<<grid, 160, kSmemNarrow, st>>>(p);
  }
  return true;
}

// W's Q8_0 codes and block scales straight into the 1 x 4 tiles (WQ8): their consumers take W's per-row scales and
// convert each fragment of codes as i8_row_repack_w_q8_0 converts them.  Tiles of 64 rows, or of 128 (each code
// converted once for twice the rows) from 256 rows where K is 1024 or more: 0.75-0.95x the 64-row tile's time at 256 to
// 1024 rows on Qwen4-35B-A3B's Q8_0 projections of K 2048 to 8192, 1.1-1.15x on its HC up projection's K of 256,
// whose few steps end before the conversion sets the pace (`cuda_bench qwen4 --ops q8_prefill`, i8_row_q8w64 /
// i8_row_q8w128, RTX 5090).  K splits into runs only where the tiles fill less than half the SMs' slots (more tiles
// keep the memory busy enough): as many runs as fill them, at least 8 steps (512 values of K) a run, within the
// split's room.
constexpr int kQ8w128Rows = 256, kQ8w128K = 1024;
int64_t q8w_slots(int bt) { return (bt == 128 ? 1 : 2) * int64_t(device_sm_count()); }  // CTAs an SM by tile
struct Q8wPlan {
  int bt = 64, tiles_m = 0, tiles_n = 0, splits = 0;  // splits 0: want_splits does not fit the split's room
};
Q8wPlan q8w_plan(int M, int N, int K, const I8RowSplit& split, int want_splits, int tile) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  Q8wPlan q;
  q.bt = tile ? tile : (M >= kQ8w128Rows && K >= kQ8w128K ? 128 : 64);
  q.tiles_m = (M + q.bt - 1) / q.bt, q.tiles_n = (N + 127) / 128;
  const int64_t tiles = int64_t(q.tiles_m) * q.tiles_n, slots = q8w_slots(q.bt);
  const int ktiles = K / kBK;
  const size_t unit_bytes = size_t(q.bt) * 128 * sizeof(int32_t);  // a run's sums of a tile
  const auto fits = [&](int64_t s) {
    return split.parts && split.counts && al16(split.parts) && tiles * 4 <= split.count_n &&
           size_t(tiles * s) * unit_bytes <= split.parts_bytes;
  };
  int splits = 1;
  if (want_splits > 0) {
    splits = std::min(want_splits, ktiles);
    if (splits > 1 && !fits(splits)) return q;
  } else if (2 * tiles <= slots) {
    splits = int(std::min<int64_t>(slots / tiles, ktiles / 8));
    while (splits > 1 && !fits(splits)) --splits;
  }
  q.splits = std::max(splits, 1);
  return q;
}
// want_splits > 0: that many runs; tile 64 or 128: those tiles (tests, benchmarks).
bool launch_i8_row_q8w(const int8_t* A, const float* a_rs, const uint8_t* W, const uint16_t* w_scale, int N, int K,
                       float* y, bf16* y16, int ldy, int M, bool accumulate, const I8RowSplit& split, cudaStream_t st,
                       int want_splits, int tile) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  if (M < 1 || N < 1 || K < kBK || K % kBK || K > kMaxK || ldy < N || !A || !W || !w_scale || !a_rs ||
      (y16 ? accumulate || y : !y) || !al16(A) || !al16(W) || (reinterpret_cast<uintptr_t>(w_scale) & 3) ||
      (tile != 0 && tile != 64 && tile != 128) || !gemm_i8_row_tma_supported())
    return false;
  const Q8wPlan q = q8w_plan(M, N, K, split, want_splits, tile);
  if (q.splits < 1) return false;
  Params p{};
  if (!map_codes(&p.a, A, K, M, q.bt) || !map_codes(&p.w, W, K, N, 128)) return false;
  p.a_rs = a_rs, p.w_scale = w_scale, p.y = y, p.y16 = y16;
  p.ldy = ldy, p.M = M, p.N = N, p.K = K, p.accumulate = int(accumulate);
  p.tiles_m = q.tiles_m, p.tiles_n = q.tiles_n;
  const int ktiles = K / kBK;
  p.kt_run = (ktiles + q.splits - 1) / q.splits;
  p.splits = (ktiles + p.kt_run - 1) / p.kt_run;  // no empty run
  if (p.splits > 1) {
    p.part = static_cast<int4*>(split.parts);
    p.arrived = reinterpret_cast<unsigned*>(split.counts);
  }
  const int64_t tiles = int64_t(p.tiles_m) * p.tiles_n;
  const unsigned grid = unsigned(std::min<int64_t>(tiles * p.splits, q8w_slots(q.bt)));
  if (q.bt == 128) {
    if (y16)
      k_gemm_i8_row_q8w128<true><<<grid, 160, kSmemQ8w128, st>>>(p);
    else
      k_gemm_i8_row_q8w128<false><<<grid, 160, kSmemQ8w128, st>>>(p);
  } else if (y16) {
    k_gemm_i8_row_q8w<true><<<grid, 160, kSmemNarrow, st>>>(p);
  } else {
    k_gemm_i8_row_q8w<false><<<grid, 160, kSmemNarrow, st>>>(p);
  }
  return true;
}

}  // namespace

bool gemm_i8_row_tma_supported() {
  // Per device, as gemm_q8_0_tma_supported.
  // Image 0 the wide tile's kernels (and the fused down/inject ones), image 1 the narrow tile's, each given the
  // shared memory it launches with.
  static Sm120aProbeCache cache;
  return cache.probe_tma(
      [](int i) {
        cudaFuncAttributes a{};
        auto has = [&](auto k) { return cudaFuncGetAttributes(&a, k) == cudaSuccess; };
        return i == 0 ? has(k_gemm_i8_row_128x256<false>) && has(k_gemm_i8_row_128x256<true>) &&
                            has(k_gemm_i8_row_hc_down_split<false>) && has(k_gemm_i8_row_hc_down_split<true>)
                      : has(k_gemm_i8_row_64x128<false>) && has(k_gemm_i8_row_64x128<true>) &&
                            has(k_gemm_i8_row_q8w<false>) && has(k_gemm_i8_row_q8w<true>) &&
                            has(k_gemm_i8_row_q8w128<false>) && has(k_gemm_i8_row_q8w128<true>);
      },
      [](int i) {
        auto set = [](auto k, size_t sm) {
          return cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm)) == cudaSuccess;
        };
        return i == 0 ? set(k_gemm_i8_row_128x256<false>, kSmemWide) && set(k_gemm_i8_row_128x256<true>, kSmemWide) &&
                            set(k_gemm_i8_row_hc_down_split<false>, kSmemDownSplit) &&
                            set(k_gemm_i8_row_hc_down_split<true>, kSmemDownSplit)
                      : set(k_gemm_i8_row_64x128<false>, kSmemNarrow) &&
                            set(k_gemm_i8_row_64x128<true>, kSmemNarrow) &&
                            set(k_gemm_i8_row_q8w<false>, kSmemNarrow) && set(k_gemm_i8_row_q8w<true>, kSmemNarrow) &&
                            set(k_gemm_i8_row_q8w128<false>, kSmemQ8w128) &&
                            set(k_gemm_i8_row_q8w128<true>, kSmemQ8w128);
      });
}

bool i8_row_repack_w_q8_0(const uint8_t* W, const uint16_t* w_scale, int N, int K, int8_t* W_out, float* w_row_scale,
                          cudaStream_t st) {
  if (N < 1 || K < 32 || K % 32 || !W || !w_scale || !W_out || !w_row_scale ||
      ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(W_out)) & 15))
    return false;
  const auto src = reinterpret_cast<const int8_t*>(W);
  const unsigned grid = unsigned((N + kRowWarps - 1) / kRowWarps);
  k_i8_row_repack_q8_0<uint16_t><<<grid, 32 * kRowWarps, 0, st>>>(src, w_scale, N, K, W_out, w_row_scale);
  return true;
}

bool i8_row_repack_a_q8_0(const int8_t* A, const float* a_scale, int M, int K, int8_t* A_out, float* a_row_scale,
                          cudaStream_t st) {
  if (M < 1 || K < 32 || K % 32 || !A || !a_scale || !A_out || !a_row_scale ||
      ((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(A_out)) & 15))
    return false;
  // A_out is A itself or apart from it; a_row_scale apart from a_scale (a row's scale is written before other warps
  // have read their rows' block scales).
  const auto apart = [](const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
    return pa + a_bytes <= pb || pb + b_bytes <= pa;
  };
  const size_t codes = size_t(M) * size_t(K);
  if ((A_out != A && !apart(A_out, codes, A, codes)) ||
      !apart(a_row_scale, size_t(M) * sizeof(float), a_scale, codes / 32 * sizeof(float)))
    return false;
  const unsigned grid = unsigned((M + kRowWarps - 1) / kRowWarps);
  k_i8_row_repack_q8_0<float><<<grid, 32 * kRowWarps, 0, st>>>(A, a_scale, M, K, A_out, a_row_scale);
  return true;
}

bool i8_row_quant_f32(const float* x, int M, int K, int8_t* out, float* row_scale, cudaStream_t st) {
  if (M < 1 || K < 4 || K % 4 || !x || !out || !row_scale || (reinterpret_cast<uintptr_t>(x) & 15) ||
      (reinterpret_cast<uintptr_t>(out) & 3))
    return false;
  // At least 4 float4s a thread where K has them, a block's 256 threads on 1 to 8 rows.
  const auto go = [&](auto k, int tpr) {
    const int per = 256 / tpr;
    k<<<unsigned((M + per - 1) / per), 256, 0, st>>>(x, M, K, out, row_scale);
  };
  if (K < 512)
    go(k_i8_row_quant_f32<32>, 32);
  else if (K < 1024)
    go(k_i8_row_quant_f32<64>, 64);
  else if (K < 2048)
    go(k_i8_row_quant_f32<128>, 128);
  else
    go(k_i8_row_quant_f32<256>, 256);
  return true;
}

void i8_quant(const float* x, int ldx, int rows, int K, const I8Rows& out, const Launch& L) {
  if (out.blocks && rows > 0 && K % kI8Block == 0 && norm_aligned(x, 16) && ldx % 4 == 0 && norm_aligned(out.q, 4)) {
    const int blocks = ceil_div(int(int64_t(rows) * (K / kI8Block)), 16);
    return launch_dependent(k_i8_block_quant_f32, dim3(blocks), dim3(256), L, x, ldx, rows, K, out.q, out.scale);
  }
  if (out.blocks || ldx != K || !i8_row_quant_f32(x, rows, K, out.q, out.scale, L.st))
    throw std::logic_error("flyx-cuda: a pass's float32 rows to int8 at a shape or an address not taken");
}

namespace {
// Whether a producer writes rows of n values as `out` has them, C float4s a thread of T.
bool puts_i8(const I8Rows& out, int rows, int n, int T, int C) {
  return out && out.scale && rows >= 1 && n >= 4 && n % (out.blocks ? kI8Block : 4) == 0 && n <= 4 * T * C &&
         norm_aligned(out.q, 4);
}
}  // namespace

bool rmsnorm_i8(const float* x, int ldx, const float* w, float offset, float eps, int rows, int n, const I8Rows& out,
                const Launch& L) {
  if (!x || !w || !puts_i8(out, rows, n, kNormRowThreads, 16) || ldx % 4 || !norm_aligned(x, 16) ||
      !norm_aligned(w, 16))
    return false;
  const auto go = [&](auto* k) {
    launch_dependent(k, dim3(rows), dim3(kNormRowThreads), L, x, ldx, w, offset, eps, n, out.q, out.scale);
  };
  if (n <= 512 * 8) go(out.blocks ? k_rmsnorm_i8<8, true> : k_rmsnorm_i8<8, false>);
  else go(out.blocks ? k_rmsnorm_i8<16, true> : k_rmsnorm_i8<16, false>);
  return true;
}

bool swiglu_i8(const float* gu, int ld, int I, int rows, int act, const I8Rows& out, const Launch& L) {
  if (!gu || !puts_i8(out, rows, I, kGluRowThreads, 16) || ld % 4 || act == FLYX_MOE_RELU2 || !norm_aligned(gu, 16))
    return false;
  const auto go = [&](auto* k) {
    launch_dependent(k, dim3(rows), dim3(kGluRowThreads), L, gu, ld, I, act, out.q, out.scale);
  };
  if (I <= 2048 * 4) go(out.blocks ? k_swiglu_i8<4, true> : k_swiglu_i8<4, false>);
  else if (I <= 2048 * 8) go(out.blocks ? k_swiglu_i8<8, true> : k_swiglu_i8<8, false>);
  else go(out.blocks ? k_swiglu_i8<16, true> : k_swiglu_i8<16, false>);
  return true;
}

bool gemm_i8_row_tma(const int8_t* A, const float* a_row_scale, const int8_t* W, const float* w_row_scale, int N, int K,
                     float* y, int ldy, int M, bool accumulate, cudaStream_t st, int tile) {
  return launch_i8_row<false>(A, a_row_scale, W, w_row_scale, N, K, y, nullptr, ldy, M, accumulate, st, tile);
}

bool gemm_i8_row_tma_q8w(const int8_t* A, const float* a_row_scale, const uint8_t* W, const uint16_t* w_scale, int N,
                         int K, float* y, bf16* y16, int ldy, int M, bool accumulate, const I8RowSplit& split,
                         cudaStream_t st, int splits, int tile) {
  return launch_i8_row_q8w(A, a_row_scale, W, w_scale, N, K, y, y16, ldy, M, accumulate, split, st, splits, tile);
}

bool gemm_i8_row_tma_bf16(const int8_t* A, const float* a_row_scale, const int8_t* W, const float* w_row_scale, bf16* y16,
                          int ld_y, int M, int N, int K, cudaStream_t st, int tile) {
  return launch_i8_row<true>(A, a_row_scale, W, w_row_scale, N, K, nullptr, y16, ld_y, M, false, st, tile);
}

namespace {
// The fused tile's parameters, its tensor maps encoded (nothing launched): false where the shape, the alignment or the
// GPU is not taken.  W's codes need not be there yet: a map holds its address alone.
bool down_split_params(const int8_t* A, const float* a_row_scale, const int8_t* W, const float* w_row_scale, int rank,
                       int streams, int K, float* act_f32, int8_t* act_i8, float* act_row_scale, float* inject_out,
                       int M, DownSplitParams& p) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  if (M < 1 || rank != kDownRank || streams < 1 || streams > kDownMaxStreams || K < kBK || K % kBK != 0 ||
      K > kMaxK || !A || !W || !a_row_scale || !w_row_scale || !al16(A) || !al16(W) || (!act_f32 && !act_i8) ||
      (act_i8 && (!act_row_scale || (reinterpret_cast<uintptr_t>(act_i8) & 3) != 0)) || !gemm_i8_row_tma_supported())
    return false;
  p = {};
  // W's inject rows start 256 K bytes in: 16-byte aligned as W is (K a multiple of 64).
  if (!map_codes(&p.a, A, K, M, 128) || !map_codes(&p.w, W, K, kDownRank, kDownRank) ||
      !map_codes(&p.w_inj, W + size_t(kDownRank) * K, K, streams, kDownMaxStreams))
    return false;
  p.a_rs = a_row_scale, p.w_rs = w_row_scale;
  p.act = act_f32, p.act_i8 = act_i8, p.act_rs = act_row_scale, p.inject = inject_out;
  p.M = M, p.K = K, p.streams = streams, p.tiles_m = (M + 127) / 128;
  return true;
}
void launch_down_split(const DownSplitParams& p, cudaStream_t st) {
  const unsigned grid = unsigned(std::min<int64_t>(p.tiles_m, device_sm_count()));
  if (p.act_i8)
    k_gemm_i8_row_hc_down_split<true><<<grid, 320, kSmemDownSplit, st>>>(p);
  else
    k_gemm_i8_row_hc_down_split<false><<<grid, 320, kSmemDownSplit, st>>>(p);
}
}  // namespace

bool gemm_i8_row_tma_hc_down(const int8_t* A, const float* a_row_scale, const uint8_t* W, const uint16_t* w_scale,
                             int rank, int streams, int K, int8_t* w_row, float* w_row_scale, float* proj,
                             const I8RowSplit& split, float* act_f32, int8_t* act_i8, float* act_row_scale,
                             float* inject_out, int M, cudaStream_t st, int route) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  const int N = rank + streams;
  if (M < 1 || rank != kDownRank || streams < 1 || streams > kDownMaxStreams || K < kBK || K % kBK != 0 ||
      K > kMaxK || !A || !a_row_scale || !W || !w_scale || !al16(A) || !al16(W) ||
      (reinterpret_cast<uintptr_t>(w_scale) & 3) || (!act_f32 && !act_i8) ||
      (act_i8 && (!act_row_scale || (reinterpret_cast<uintptr_t>(act_i8) & 3) != 0)) || route < 0 || route > 2 ||
      !gemm_i8_row_tma_supported())
    return false;
  // The fused tile takes an SM for each 128 rows; the q8w GEMM's 128 x 128 tiles, three to its 260 columns, take
  // about two thirds of the fused tile's time a wave (87 and 134 us at K 8192, RTX 5090).  So the q8w GEMM is sooner
  // where its tiles fit one wave of the SMs' slots (Qwen4-35B-A3B's HC down | inject: 21-93 us to 134 at 150 to 6144
  // rows; at 8192, two waves, 181 to 134; `cuda_bench qwen4 --ops hc_down_inj`, hc_down_q8w / hc_down_fused).
  // Where w_row cannot take W's per-row form, the GEMM and the split at any rows: the same bits.
  const Q8wPlan q = q8w_plan(M, N, K, split, 0, 0);
  const bool room = w_row && w_row_scale && al16(w_row);
  const bool fused = route ? route == 1 : room && int64_t(q.tiles_m) * q.tiles_n > q8w_slots(q.bt);
  if (fused) {
    DownSplitParams p;
    if (!room || !down_split_params(A, a_row_scale, w_row, w_row_scale, rank, streams, K, act_f32, act_i8,
                                    act_row_scale, inject_out, M, p) ||
        !i8_row_repack_w_q8_0(W, w_scale, N, K, w_row, w_row_scale, st))
      return false;
    launch_down_split(p, st);
    return true;
  }
  if (!proj || !launch_i8_row_q8w(A, a_row_scale, W, w_scale, N, K, proj, nullptr, N, M, false, split, st, 0, 0))
    return false;
  k_hc_down_split_rows<<<unsigned((M + kRowWarps - 1) / kRowWarps), 32 * kRowWarps, 0, st>>>(
      proj, N, rank, streams, M, act_f32, act_i8, act_row_scale, inject_out);
  return true;
}

}  // namespace flyx::cuda
