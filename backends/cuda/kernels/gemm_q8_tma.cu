// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Q8_0 weights' prefill GEMM on 8-bit inputs with TMA loads (option q8_tma, sm_120a): y [M][ldy] (=|+=) A W^T, A the
// pass's rows as blocks_stage leaves them (codes [M][K], float32 scales [M][K/32]), W the packed Q8_0 planes (codes
// [N][K], binary16 scales [N][K/32]).  The bits of k_gemm_blocks_q8<FQ8_0> (every configuration): each output adds
// its 32-value blocks in ascending K as fmaf(float(exact integer dot), d_a * d_w, acc) within the runs of K
// gemm_blocks_q8_runs fixes, and the runs onto y in order ((y +) run 0 + run 1 + ...).
//
// Unified-warp TMA design (extending Basalt's prompt Q8 GEMM, docs/prior-art.md): every warp computes MMA tiles;
// tid == 0 issues 128-byte-swizzled TMA 2D code loads into an mbarrier ring, and the first BT + BN threads (whole
// warps: BT rows' A scales, then BN columns' W scales) load the stage's scales into registers when it is issued and
// store them, as float32 (W's converted once a CTA, not once a reader), in the order each thread reads them a quarter
// of a stage before the ring hands the stage over.  A thread then reads a block's 2 MI row scales and 2 NI column
// scales with 16-byte ld.shared, and the shared-space provenance of the tile's base is kept so every such read is a
// 32-bit ld.shared.  With more than one run of K (RUNS) the runs' totals stay on chip: a run's end folds the tile's
// sums into them (from y's values when the GEMM adds onto y, read once before the K loop) and y is written once, after
// the last run, with the same float32 additions in the same order as folding each run onto y in place.  CTAs walk the
// tiles in groups of kGroupM row tiles (column tiles inside a group, row tiles fastest) so a wave shares A's and W's
// tiles in L2.  OUT_BF16 instances (gemm_q8_0_tma_bf16: a GDN in-projection's rows in a fused prefill pass) store each
// output rounded once to bf16, never onto y.  Four tile shapes:
//   - 128 x 128 (16 warps = 512 threads, WM=4, WN=4, MI=2, NI=4, 2 stages, 1 CTA/SM = 16 warps/SM, <= 128 regs/thread,
//     73 KiB SMEM): long one-run passes, twice the A and W reuse a byte of the 64 x 64 tile.
//   - 128 x 64 (16 warps = 512 threads, WM=4, WN=4, MI=2, NI=2, 3 stages, 1 CTA/SM = 16 warps/SM, <= 128 regs/thread,
//     82 KiB SMEM): long RUNS passes; keeps all 16 totals a thread in registers alongside 3 full 128-value stages.
//   - 64 x 64 x 128 (8 warps = 256 threads, WM=4, WN=2, MI=1, NI=4, 2 stages, 37 KiB SMEM, 2 CTAs/SM = 16 warps/SM,
//     <= 128 regs/thread): grids whose wider waves would leave SMs idle (gemm_q8_0_tma's wave estimate).  RUNS: a
//     thread's 16 totals in registers.
//   - 128 x 256 and 256 x 128 (8 warps = 256 threads, WM/WN 2/4 or 4/2, MI=4, NI=8, 64 x 64 warp tiles, BK=64,
//     3 stages, 84 KiB SMEM, 1 CTA/SM, one run): grids of at least two full waves where the wider BN or taller BT
//     halves A or W reads; 64-byte swizzled TMA, 0.25 ldmatrix x4 a MMA, and the stage handed back after block 1's
//     fragments and scales are in registers so the refill overlaps block 1's MMAs.
// Warps whose whole output tile lies past M or N skip the fragment/scale reads and MMAs while keeping their producer
// and barrier duties, so a partial final tile only pays for its valid warps.
// k_gemm_q8_0_tma_hc_mix: the 64 x 64 tile for a Hyper-Connection block's up projection in a prefill pass, its
// streams' gains mixed in the epilogue (gemm_q8_0_tma_hc_mix): 16 warps (512 threads, WM=4, WN=4, NI=2, 2 CTAs/SM =
// 32 warps/SM, <= 64 regs/thread, 0 spills) when RUNS=false and 8 warps (256 threads, WM=4, WN=2, NI=4, 2 CTAs/SM =
// 16 warps/SM, <= 128 regs/thread, 0 spills) when RUNS=true; prefetches each stream's wide / hc_norm and inv_rms
// ahead of the MMA loop with L1::no_allocate + L2::256B + L2::evict_first streaming hints.
#include <cuda.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/sm120a_probe.h"
#include "backends/cuda/kernels/gdn_prefill_fast.cuh"
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {
namespace {

constexpr int kBK = 128;         // values of K a stage: four Q8_0 blocks, one 128-byte swizzled row
constexpr int kBigBK = 64;       // values of K a big stage: two Q8_0 blocks, one 64-byte swizzled row
constexpr int kWindowK = 256;    // gemm_blocks_q8_runs's window: runs are whole windows (two stages)

struct alignas(64) TmaMap {
  unsigned long long w[16];
};
static_assert(sizeof(TmaMap) == sizeof(CUtensorMap), "a map argument is the driver's map");

struct Params {
  TmaMap a, w;             // codes of A [M][K] and W [N][K], boxes of 64 rows x 128 bytes
  const float* a_scale;    // [M][K / 32]
  const uint16_t* w_scale; // [N][K / 32] binary16
  float* y;
  bf16* y16;               // OUT_BF16: the outputs rounded to bf16 here instead of y (never onto y)
  int ldy, M, N, K, runs, accumulate;
};

// The shared memory, from a 1024-byte boundary (the 128-byte swizzle's period).
template <int BT, int BN, int STAGES>
struct SmemT {
  uint8_t a[STAGES][BT * kBK];
  uint8_t w[STAGES][BN * kBK];
  float as[STAGES][BT][4];     // the stage's four A scales a row
  uint16_t ws[STAGES][BN][4];  // the stage's four W scales a row
  unsigned long long full[STAGES], empty[STAGES];
};
template <int BT, int BN, int STAGES>
constexpr size_t kSmemBytes = sizeof(SmemT<BT, BN, STAGES>) + 1024;

__device__ __forceinline__ unsigned saddr(const void* p) { return unsigned(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(saddr(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
  asm volatile(
      "{\n .reg .pred done;\n wait_%=:\n mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
      " @!done bra wait_%=;\n}\n" ::"r"(saddr(b)),
      "r"(phase)
      : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(saddr(b)) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(unsigned long long* b, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(saddr(b)), "r"(bytes) : "memory");
}
// This thread's earlier cp.async copies signal one arrival on b when they land, without stalling the issuing thread.
__device__ __forceinline__ void cp_async_arrive_noinc(unsigned long long* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(saddr(b)) : "memory");
}
__device__ __forceinline__ void cp_async_n(void* dst, const void* src, int bytes, bool ok) {
  if (bytes == 16)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(saddr(dst)), "l"(src), "r"(ok ? 16 : 0)
                 : "memory");
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(saddr(dst)), "l"(src), "r"(ok ? 8 : 0)
                 : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const TmaMap* map, int x, int y, unsigned long long* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          saddr(dst)),
      "l"(map), "r"(x), "r"(y), "r"(saddr(bar))
      : "memory");
}
__device__ __forceinline__ void mma_s8_zero(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}


__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

constexpr int kGroupM = 8;  // row tiles a group of CTAs walks before the next group (L2 reuse of W's tiles)

// k_gemm_q8_0_tma_u's shared memory, from a 1024-byte boundary (the 128-byte swizzle's period): the codes as TMA leaves
// them (stages of 128 values of K), and the scales as float32 in the order the threads read them (a warp's rows by
// row_slot, its columns by col_slot).
template <int BT, int BN, int STAGES>
struct USmem {
  uint8_t a[STAGES][BT * kBK];
  uint8_t w[STAGES][BN * kBK];
  float as[STAGES][4][BT];  // block u's A scales, row r at row_slot(r)
  float ws[STAGES][4][BN];  // block u's W scales, column c at col_slot(c)
  unsigned long long full[STAGES], empty[STAGES];
};
template <int BT, int BN, int STAGES>
constexpr size_t kUSmemBytes = sizeof(USmem<BT, BN, STAGES>) + 1024;
static_assert(kUSmemBytes<128, 64, 3> <= 101376, "the 128 x 64 x 3-stage tile fits in sm_120a's shared memory");

// k_gemm_q8_0_tma_big's shared memory, from a 1024-byte boundary: stages of 64 values of K (two Q8_0 blocks, 64-byte
// swizzled rows), and the scales as float32 in the order each warp reads them (row_slot, col_slot).
template <int BT, int BN, int STAGES>
struct BigSmem {
  uint8_t a[STAGES][BT * kBigBK];
  uint8_t w[STAGES][BN * kBigBK];
  float as[STAGES][2][BT];  // block u's A scales, row r at row_slot<MI>(r)
  float ws[STAGES][2][BN];  // block u's W scales, column c at col_slot<NI>(c)
  unsigned long long full[STAGES], empty[STAGES];
};
template <int BT, int BN, int STAGES>
constexpr size_t kBigSmemBytes = sizeof(BigSmem<BT, BN, STAGES>) + 1024;
static_assert(kBigSmemBytes<128, 256, 3> <= 101376, "the 128 x 256 x 3-stage tile fits in sm_120a's shared memory");
static_assert(kBigSmemBytes<256, 128, 3> <= 101376, "the 256 x 128 x 3-stage tile fits in sm_120a's shared memory");

// A warp's 16 MI rows in the order of their scales' reads: lane group g's rows (g, g + 8 of each 16) together.
template <int MI>
__device__ __forceinline__ int row_slot(int r) {
  const int o = r % (16 * MI);
  return r - o + (o & 7) * 2 * MI + (o >> 3);
}
// A warp's 8 NI columns likewise: lane t's (2 t, 2 t + 1 of each 8) together.
template <int NI>
__device__ __forceinline__ int col_slot(int c) {
  const int o = c % (8 * NI);
  return c - o + ((o & 7) >> 1) * 2 * NI + (o >> 3) * 2 + (o & 1);
}
// n floats from shared memory at p (16-byte aligned when n % 4 == 0, else 8-byte).
template <int n>
__device__ __forceinline__ void lds_floats(const float* p, float* v) {
  if constexpr (n % 4 == 0) {
#pragma unroll
    for (int i = 0; i < n; i += 4) {
      const float4 q = *reinterpret_cast<const float4*>(p + i);
      v[i] = q.x, v[i + 1] = q.y, v[i + 2] = q.z, v[i + 3] = q.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < n; i += 2) {
      const float2 q = *reinterpret_cast<const float2*>(p + i);
      v[i] = q.x, v[i + 1] = q.y;
    }
  }
}

// Unified-warp TMA Q8_0 GEMM: BT = 16 * MI * WM, BN = 8 * NI * WN (NI even), one CTA a BT x BN tile of y, stages of
// 128 values of K (128-byte swizzle).  A 1D grid of tiles_m x tiles_n CTAs in groups of kGroupM row tiles.  Every warp
// computes; tid == 0 issues the stage's TMA code loads and threads tid < BT + BN its scales (the scale loads go out
// when the stage is issued, their stores before the stage's last block's MMAs, ahead of the ring handing it over).
// RUNS: the runs' totals stay in registers, and y is written once.  OUT_BF16: each output rounded once to bf16 (to
// nearest) as it is stored, into y16 (the same float32 values; p.accumulate is 0).
template <bool RUNS, int BT, int BN, int WM, int WN, int STAGES, int MIN_CTAS, bool OUT_BF16 = false>
__global__ void __launch_bounds__(32 * WM * WN, MIN_CTAS) k_gemm_q8_0_tma_u(const __grid_constant__ Params p) {
  constexpr int MI = BT / (16 * WM), NI = BN / (8 * WN);
  constexpr int kWarps = WM * WN, kProducers = BT + BN, kThreads = 32 * kWarps;
  constexpr int kTot = MI * NI * 4;
  static_assert(BT == 16 * MI * WM && BN == 8 * NI * WN && (NI % 2) == 0 && (BT % 64) == 0 && (BN % 64) == 0 &&
                STAGES >= 2 && kProducers <= kThreads && (BT % 32) == 0 && (BN % 32) == 0);
  using Smem = USmem<BT, BN, STAGES>;
  extern __shared__ unsigned char raw[];
  // Keep shared-space address provenance on sm so scale reads emit 32-bit ld.shared instead of 64-bit generic loads.
  Smem& sm = *reinterpret_cast<Smem*>(raw + ((1024u - (saddr(raw) & 1023u)) & 1023u));
  const unsigned sbase = saddr(&sm);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  // This CTA's tile: groups of kGroupM row tiles, the column tiles in turn inside a group, row tiles fastest.
  const int tiles_m = (p.M + BT - 1) / BT, tiles_n = (p.N + BN - 1) / BN;
  const int per_group = kGroupM * tiles_n, group = int(blockIdx.x) / per_group;
  const int first_m = group * kGroupM, group_m = min(tiles_m - first_m, kGroupM);
  const int in_group = int(blockIdx.x) - group * per_group;
  const int t0 = (first_m + in_group % group_m) * BT, n0 = (in_group / group_m) * BN;
  const int ktiles = p.K / kBK, units = p.K / 32;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mb_init(&sm.full[s], 1 + kProducers);
      mb_init(&sm.empty[s], kWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_trigger();
  pdl_wait();

  // A producer thread's row of A (tid < BT) or column of W (BT <= tid < BT + BN), zero scales past the matrix.
  const bool producer = tid < kProducers, a_side = tid < BT;
  const int prow = a_side ? tid : tid - BT;
  const bool p_in = producer && (a_side ? t0 + prow < p.M : n0 + prow < p.N);
  const int p_slot = a_side ? row_slot<MI>(prow) : col_slot<NI>(prow % BN);
  // The row's scales (A: 4 bytes each) or the column's (W: 2 bytes each).  K is whole windows of 256 (rows of 32 or
  // 16 bytes' multiples) and gemm_q8_0_tma takes A's scales 16-byte aligned and W's 8-byte, so a stage's four scales
  // are 16-byte (A) or 8-byte (W) aligned.
  const char* p_src = a_side ? reinterpret_cast<const char*>(p.a_scale + size_t(p_in ? t0 + prow : 0) * units)
                             : reinterpret_cast<const char*>(p.w_scale + size_t(p_in ? n0 + prow : 0) * units);
  uint32_t pend[4];  // the scales of the stage last issued: A's four floats, or W's four binary16
  auto issue_stage = [&](int kt) {  // producers only
    const int s = kt % STAGES;
    if (kt >= STAGES) mb_wait(&sm.empty[s], ((kt / STAGES) - 1) & 1);
    if (tid == 0) {
      // Boxes of 64 rows wholly past the matrix are not issued: they would only feed outputs never stored, whatever
      // the stage's stale bytes hold there.
      const int a_boxes = min(BT / 64, (p.M - t0 + 63) / 64), w_boxes = min(BN / 64, (p.N - n0 + 63) / 64);
      mb_expect_tx(&sm.full[s], unsigned(a_boxes + w_boxes) * 64u * kBK);
      for (int b = 0; b < a_boxes; ++b) tma_2d(sm.a[s] + b * 64 * kBK, &p.a, kt * kBK, t0 + b * 64, &sm.full[s]);
      for (int b = 0; b < w_boxes; ++b) tma_2d(sm.w[s] + b * 64 * kBK, &p.w, kt * kBK, n0 + b * 64, &sm.full[s]);
    }
    // A's scales come from the kernel before (blocks_stage): a plain load after pdl_wait, never ld.global.nc.
    if (a_side) {
      const float4 v = p_in ? *reinterpret_cast<const float4*>(p_src + 16 * kt) : make_float4(0.f, 0.f, 0.f, 0.f);
      pend[0] = __float_as_uint(v.x), pend[1] = __float_as_uint(v.y);
      pend[2] = __float_as_uint(v.z), pend[3] = __float_as_uint(v.w);
    } else {
      const uint2 v = p_in ? __ldg(reinterpret_cast<const uint2*>(p_src + 8 * kt)) : make_uint2(0u, 0u);
      pend[0] = v.x & 0xFFFFu, pend[1] = v.x >> 16, pend[2] = v.y & 0xFFFFu, pend[3] = v.y >> 16;
    }
  };
  auto store_scales = [&](int kt) {  // producers only: the scales issue_stage(kt) loaded, then this thread's arrival
    const int s = kt % STAGES;
    if (a_side) {
#pragma unroll
      for (int u = 0; u < 4; ++u) sm.as[s][u][p_slot] = __uint_as_float(pend[u]);
    } else {
#pragma unroll
      for (int u = 0; u < 4; ++u) sm.ws[s][u][p_slot] = __half2float(__ushort_as_half(uint16_t(pend[u])));
    }
    mb_arrive(&sm.full[s]);
  };

  if (producer) {
#pragma unroll
    for (int kt = 0; kt < STAGES - 1; ++kt)
      if (kt < ktiles) {
        issue_stage(kt);
        store_scales(kt);
      }
  }

  const int wm = warp / WN, wn = warp % WN, g = lane >> 2, t = lane & 3;
  // A warp whose whole output tile lies past M or N stores nothing: it keeps its producer and barrier duties, but
  // skips the stage's fragment and scale reads and MMAs (a partial tail tile then costs only its valid warps).
  const int wm_row = t0 + wm * (16 * MI), wn_col = n0 + wn * (8 * NI);
  const bool warp_active = wm_row < p.M && wn_col < p.N;
  const bool warp_full = wm_row + 16 * MI <= p.M && wn_col + 8 * NI <= p.N;
  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.f;
  // The thread's outputs by one index i = (mi NI + ni) 4 + e: acc[mi][ni][e], row 8 (e >> 1) + g of tile mi, column
  // 2 t + (e & 1) of tile ni.
  auto acc_at = [&](int i) -> float& { return acc[i / (4 * NI)][(i / 4) % NI][i % 4]; };

  // RUNS: the runs' totals of the thread's outputs, kept in registers.
  float tot[RUNS ? kTot : 1] = {};

  // K is whole windows: run i ends at window (i + 1) windows / runs (gemm_blocks_q8_runs's runs).
  auto run_end_tile = [&](int i) { return (i + 1) * (p.K / kWindowK) / p.runs * (kWindowK / kBK); };
  int run = 0, run_end = RUNS ? run_end_tile(0) : 0;

  // ldmatrix addresses in stage 0: A rows wm 16 MI + mi 16 + (lane & 15), chunk 2 u + (lane >> 4); codes of columns
  // wn 8 NI + np 16 + (lane & 7) + 8 (lane >> 4), chunk 2 u + ((lane >> 3) & 1); each row & 7 is lane & 7, so over
  // 1024-byte-aligned boxes block u's 16-byte chunk is at 16 ((2 u + h) ^ (lane & 7)).
  const int ha = lane >> 4, hb = (lane >> 3) & 1, x7 = lane & 7;
  const unsigned a_ld = sbase + unsigned(offsetof(Smem, a)) + unsigned(wm * (16 * MI) + (lane & 15)) * kBK;
  const unsigned b_ld =
      sbase + unsigned(offsetof(Smem, w)) + unsigned(wn * (8 * NI) + (lane & 7) + ((lane >> 4) << 3)) * kBK;
  const int da_at = wm * (16 * MI) + g * 2 * MI, dw_at = wn * (8 * NI) + t * 2 * NI;

  // y [r][c..c+1] (=|+=) v(i), v(i + 1) for this thread's outputs (i of e = 2 h): in place, 8-byte stores where
  // aligned.
  auto store_y = [&](bool add_y, auto&& v) {
    // The thread's first row and column, opaque to the compiler: its addresses are computed where y is written
    // instead of held in registers across the K loop.
    int r0 = t0 + wm * (16 * MI) + g, c0 = n0 + wn * (8 * NI) + 2 * t;
    asm volatile("" : "+r"(r0), "+r"(c0));
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = r0 + mi * 16 + 8 * h;
        if (r >= p.M) continue;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const int c = c0 + ni * 8, i = (mi * NI + ni) * 4 + 2 * h;
          if constexpr (OUT_BF16) {  // a bf16 pair, 4-byte stores where aligned
            bf16* dst = p.y16 + size_t(r) * p.ldy + c;
            const float v0 = v(i), v1 = v(i + 1);
            if (c + 1 < p.N && (reinterpret_cast<uintptr_t>(dst) & 3) == 0) {
              *reinterpret_cast<uint32_t*>(dst) = pack_bf16(v0, v1);
            } else {
              if (c < p.N) dst[0] = __float2bfloat16_rn(v0);
              if (c + 1 < p.N) dst[1] = __float2bfloat16_rn(v1);
            }
            continue;
          }
          float* dst = p.y + size_t(r) * p.ldy + c;
          float v0 = v(i), v1 = v(i + 1);
          if (c + 1 < p.N && (reinterpret_cast<uintptr_t>(dst) & 7) == 0) {
            if (add_y) {
              const float2 y0 = *reinterpret_cast<const float2*>(dst);
              v0 = y0.x + v0, v1 = y0.y + v1;
            }
            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
          } else {
            if (c < p.N) dst[0] = add_y ? dst[0] + v0 : v0;
            if (c + 1 < p.N) dst[1] = add_y ? dst[1] + v1 : v1;
          }
        }
      }
  };

  if constexpr (RUNS && !OUT_BF16) {
    if (p.accumulate) {
      // Onto y: the totals start from y's values, read once here (8-byte loads where aligned) while the first stages
      // land; outputs past the matrix are neither read nor stored.  The row and column are opaque as in store_y.
      int r0 = t0 + wm * (16 * MI) + g, c0 = n0 + wn * (8 * NI) + 2 * t;
      asm volatile("" : "+r"(r0), "+r"(c0));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = r0 + mi * 16 + 8 * h;
          if (r >= p.M) continue;
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            const int c = c0 + ni * 8, i = (mi * NI + ni) * 4 + 2 * h;
            const float* src = p.y + size_t(r) * p.ldy + c;
            if (c + 1 < p.N && (reinterpret_cast<uintptr_t>(src) & 7) == 0) {
              const float2 y0 = *reinterpret_cast<const float2*>(src);
              tot[i] = y0.x;
              tot[i + 1] = y0.y;
            } else {
              if (c < p.N) tot[i] = src[0];
              if (c + 1 < p.N) tot[i + 1] = src[1];
            }
          }
        }
    }
  }

  for (int kt = 0; kt < ktiles; ++kt) {
    const bool issue_next = producer && kt + STAGES - 1 < ktiles;
    if (issue_next) issue_stage(kt + STAGES - 1);
    const int s = kt % STAGES;
    mb_wait(&sm.full[s], (kt / STAGES) & 1);
    const unsigned a_s = a_ld + unsigned(s * BT * kBK), b_s = b_ld + unsigned(s * BN * kBK);
    // Read the next block's fragments while the current block feeds the tensor cores.
    uint32_t af[2][MI][4], bf[2][NI][2];
    auto load = [&](int u, int buf) {  // block u's fragments
      const unsigned a_col = unsigned(((2 * u + ha) ^ x7) << 4), b_col = unsigned(((2 * u + hb) ^ x7) << 4);
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) ldsm_x4(af[buf][mi], a_s + unsigned(mi * 16 * kBK) + a_col);
#pragma unroll
      for (int np = 0; np < NI / 2; ++np) {
        uint32_t b4[4];
        ldsm_x4(b4, b_s + unsigned(np * 16 * kBK) + b_col);
        bf[buf][2 * np][0] = b4[0], bf[buf][2 * np][1] = b4[1];
        bf[buf][2 * np + 1][0] = b4[2], bf[buf][2 * np + 1][1] = b4[3];
      }
    };
    auto mma_block = [&](int cur, const float (&da)[2 * MI], const float (&dw)[2 * NI]) {
      // da[2 mi + h]: row g + 8 h of tile mi; dw[2 ni + j]: column 2 t + j of tile ni
      if (warp_full) {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          int c[NI][4];
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) mma_s8_zero(c[ni], af[cur][mi], bf[cur][ni][0], bf[cur][ni][1]);
#pragma unroll
          for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              // Adjacent columns share the row scale. Each lane keeps its own FP32 rounding and K order.
              const float a = da[2 * mi + h];
              const float2 scale = __fmul2_rn(make_float2(a, a), make_float2(dw[2 * ni], dw[2 * ni + 1]));
              const float2 d = make_float2(__int2float_rn(c[ni][2 * h]), __int2float_rn(c[ni][2 * h + 1]));
              float* v = acc[mi][ni] + 2 * h;
              const float2 r = __ffma2_rn(d, scale, make_float2(v[0], v[1]));
              v[0] = r.x, v[1] = r.y;
            }
        }
      } else {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          if (wm_row + mi * 16 >= p.M) continue;
          int c[NI][4];
#pragma unroll
          for (int ni = 0; ni < NI; ++ni)
            if (wn_col + ni * 8 < p.N) mma_s8_zero(c[ni], af[cur][mi], bf[cur][ni][0], bf[cur][ni][1]);
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            if (wn_col + ni * 8 >= p.N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float a = da[2 * mi + h];
              const float2 scale = __fmul2_rn(make_float2(a, a), make_float2(dw[2 * ni], dw[2 * ni + 1]));
              const float2 d = make_float2(__int2float_rn(c[ni][2 * h]), __int2float_rn(c[ni][2 * h + 1]));
              float* v = acc[mi][ni] + 2 * h;
              const float2 r = __ffma2_rn(d, scale, make_float2(v[0], v[1]));
              v[0] = r.x, v[1] = r.y;
            }
          }
        }
      }
    };
    if (warp_active) {
      load(0, 0);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (u + 1 < 4) load(u + 1, (u & 1) ^ 1);
        float da[2 * MI], dw[2 * NI];
        lds_floats<2 * MI>(&sm.as[s][u][da_at], da);
        lds_floats<2 * NI>(&sm.ws[s][u][dw_at], dw);
        if (u == 3) {
          if (issue_next) store_scales(kt + STAGES - 1);
          // The stage's generic-proxy reads (fragments and scales) are ordered before the next TMA
          // (async-proxy) writes into it, while block 3's MMAs (from registers) still run.
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncwarp();
          if (lane == 0) mb_arrive(&sm.empty[s]);
        }
        mma_block(u & 1, da, dw);
      }
    } else {
      if (issue_next) store_scales(kt + STAGES - 1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) mb_arrive(&sm.empty[s]);
    }
    if constexpr (RUNS) {
      if (kt + 1 == run_end && run + 1 < p.runs) {
        // A run before the last ends with this stage: its sums into the totals (y + run 0 + run 1 + ..., or
        // run 0 + run 1 + ...), then from zero again.
        const bool add = run > 0 || p.accumulate;
#pragma unroll
        for (int i = 0; i < kTot; ++i) {
          const float sum = acc_at(i);
          tot[i] = add ? __fadd_rn(tot[i], sum) : sum;
          acc_at(i) = 0.f;
        }
        ++run;
        run_end = run_end_tile(run);
      }
    }
  }
  if constexpr (RUNS) {
    // The last run's sums onto the totals, into y.
    const bool add = p.runs > 1 || p.accumulate;
    store_y(false, [&](int i) { return add ? __fadd_rn(tot[i], acc_at(i)) : acc_at(i); });
  } else {
    store_y(!OUT_BF16 && p.accumulate, acc_at);
  }
}

// Big-tile one-run TMA Q8_0 GEMM (runs == 1): stages of 64 values of K (two Q8_0 blocks, 64-byte swizzle) and
// 8-warp 64 x 64 warp tiles (BT = 16 MI WM, BN = 8 NI WN), 256 threads, 1 CTA/SM, every thread loading a share of the
// stage's scales.  Its warp tile has four ldmatrix x4 for A and four for B per block for 32 MMAs (0.25 a load a MMA),
// and three stages keep 128 x 256 and 256 x 128 tiles within 84 KiB of shared memory.  The stage's mbarrier is handed
// back right after block 1's fragments and scales are in registers, so the next TMA overlaps block 1's MMAs.
template <int BT, int BN, int WM, int WN, int STAGES, bool OUT_BF16>
__global__ void __launch_bounds__(32 * WM * WN, 1) k_gemm_q8_0_tma_big(const __grid_constant__ Params p) {
  constexpr int MI = BT / (16 * WM), NI = BN / (8 * WN);
  constexpr int kWarps = WM * WN, kThreads = 32 * kWarps;
  constexpr int kScaleEntries = BT + BN;
  constexpr int kPerThread = (kScaleEntries + kThreads - 1) / kThreads;
  static_assert(BT == 16 * MI * WM && BN == 8 * NI * WN && (NI % 2) == 0 && MI >= 2 && NI >= 2 &&
                    (BT % 64) == 0 && (BN % 64) == 0 && STAGES >= 3 && kScaleEntries <= 2 * kThreads,
                "the big tile");
  using Smem = BigSmem<BT, BN, STAGES>;
  extern __shared__ unsigned char raw[];
  // Keep shared-space address provenance on sm so scale reads emit 32-bit ld.shared instead of 64-bit generic loads.
  Smem& sm = *reinterpret_cast<Smem*>(raw + ((1024u - (saddr(raw) & 1023u)) & 1023u));
  const unsigned sbase = saddr(&sm);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  // This CTA's tile: groups of kGroupM row tiles, the column tiles in turn inside a group, row tiles fastest.
  const int tiles_m = (p.M + BT - 1) / BT, tiles_n = (p.N + BN - 1) / BN;
  const int per_group = kGroupM * tiles_n, group = int(blockIdx.x) / per_group;
  const int first_m = group * kGroupM, group_m = min(tiles_m - first_m, kGroupM);
  const int in_group = int(blockIdx.x) - group * per_group;
  const int t0 = (first_m + in_group % group_m) * BT, n0 = (in_group / group_m) * BN;
  const int ktiles = p.K / kBigBK, units = p.K / 32;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mb_init(&sm.full[s], 1 + kThreads);
      mb_init(&sm.empty[s], kWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_trigger();
  pdl_wait();

  // Each thread's scale entries: A's rows (idx < BT), then W's columns.  Each entry is the two scales of a stage's
  // blocks 0 and 1: float32 for A, binary16 for W.
  const char* p_src[kPerThread];
  bool p_a[kPerThread], p_in[kPerThread];
  int p_slot[kPerThread];
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int idx = tid + i * kThreads;
    const bool valid = idx < kScaleEntries;
    const bool a_side = valid && idx < BT;
    const int prow = a_side ? idx : idx - BT;
    p_a[i] = a_side;
    p_in[i] = valid && (a_side ? t0 + prow < p.M : n0 + prow < p.N);
    p_slot[i] = valid ? (a_side ? row_slot<MI>(prow) : col_slot<NI>(prow % BN)) : 0;
    p_src[i] = valid ? (a_side ? reinterpret_cast<const char*>(p.a_scale + size_t(p_in[i] ? t0 + prow : 0) * units)
                               : reinterpret_cast<const char*>(p.w_scale + size_t(p_in[i] ? n0 + prow : 0) * units))
                     : nullptr;
  }
  uint32_t pend[kPerThread][2];
  auto issue_stage = [&](int kt) {
    const int s = kt % STAGES;
    if (kt >= STAGES) mb_wait(&sm.empty[s], ((kt / STAGES) - 1) & 1);
    if (tid == 0) {
      const int a_boxes = min(BT / 64, (p.M - t0 + 63) / 64);
      const int w_boxes = min(BN / 64, (p.N - n0 + 63) / 64);
      mb_expect_tx(&sm.full[s], unsigned(a_boxes + w_boxes) * 64u * 64u);
      for (int b = 0; b < a_boxes; ++b) tma_2d(sm.a[s] + b * 64 * 64, &p.a, kt * 64, t0 + b * 64, &sm.full[s]);
      for (int b = 0; b < w_boxes; ++b) tma_2d(sm.w[s] + b * 64 * 64, &p.w, kt * 64, n0 + b * 64, &sm.full[s]);
    }
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      if (tid + i * kThreads >= kScaleEntries) continue;
      if (p_a[i]) {
        const float2 v = p_in[i] ? *reinterpret_cast<const float2*>(p_src[i] + 8 * kt) : make_float2(0.f, 0.f);
        pend[i][0] = __float_as_uint(v.x);
        pend[i][1] = __float_as_uint(v.y);
      } else {
        const uint32_t v = p_in[i] ? __ldg(reinterpret_cast<const uint32_t*>(p_src[i] + 4 * kt)) : 0u;
        pend[i][0] = v & 0xFFFFu;
        pend[i][1] = v >> 16;
      }
    }
  };
  auto store_scales = [&](int kt) {
    const int s = kt % STAGES;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      if (tid + i * kThreads >= kScaleEntries) continue;
      if (p_a[i]) {
        sm.as[s][0][p_slot[i]] = __uint_as_float(pend[i][0]);
        sm.as[s][1][p_slot[i]] = __uint_as_float(pend[i][1]);
      } else {
        sm.ws[s][0][p_slot[i]] = __half2float(__ushort_as_half(uint16_t(pend[i][0])));
        sm.ws[s][1][p_slot[i]] = __half2float(__ushort_as_half(uint16_t(pend[i][1])));
      }
    }
    mb_arrive(&sm.full[s]);
  };

#pragma unroll
  for (int kt = 0; kt < STAGES - 1; ++kt)
    if (kt < ktiles) {
      issue_stage(kt);
      store_scales(kt);
    }

  const int wm = warp / WN, wn = warp % WN, g = lane >> 2, t = lane & 3;
  // A warp whose whole output tile lies past M or N stores nothing: it keeps its producer and barrier duties, but
  // skips the stage's fragment and scale reads and MMAs (a partial tail tile then costs only its valid warps).
  const bool warp_active = t0 + wm * (16 * MI) < p.M && n0 + wn * (8 * NI) < p.N;
  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.f;
  // The thread's outputs by one index i = (mi NI + ni) 4 + e: acc[mi][ni][e], row 8 (e >> 1) + g of tile mi, column
  // 2 t + (e & 1) of tile ni.
  auto acc_at = [&](int i) -> float& { return acc[i / (4 * NI)][(i / 4) % NI][i % 4]; };

  // ldmatrix addresses in stage 0: A rows wm 16 MI + mi 16 + (lane & 15), chunk 2 u + (lane >> 4); codes of columns
  // wn 8 NI + np 16 + (lane & 7) + 8 (lane >> 4), chunk 2 u + ((lane >> 3) & 1); each row & 7 is lane & 7, so over
  // 1024-byte-aligned boxes a 64-byte-swizzled block u's 16-byte chunk is at 16 ((2 u + h) ^ ((lane & 7) >> 1)): TMA's
  // 64B swizzle XORs chunk bits [5:4] with offset bits [8:7], row bits 1..2 (the two rows of a 16-byte chunk pair).
  const int sw = (lane & 7) >> 1, ha = lane >> 4, hb = (lane >> 3) & 1;
  const unsigned a_ld =
      sbase + unsigned(offsetof(Smem, a)) + unsigned(wm * (16 * MI) + (lane & 15)) * unsigned(kBigBK);
  const unsigned b_ld = sbase + unsigned(offsetof(Smem, w)) +
                        unsigned(wn * (8 * NI) + (lane & 7) + ((lane >> 4) << 3)) * unsigned(kBigBK);
  const int da_at = wm * (16 * MI) + g * (2 * MI), dw_at = wn * (8 * NI) + t * (2 * NI);

  uint32_t af[MI][4], bf[NI][2];
  auto load_block = [&](int u, unsigned a_s, unsigned b_s) {
    const unsigned a_col = unsigned(((2 * u + ha) ^ sw) << 4);
    const unsigned b_col = unsigned(((2 * u + hb) ^ sw) << 4);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm_x4(af[mi], a_s + unsigned(mi * 16 * kBigBK) + a_col);
#pragma unroll
    for (int np = 0; np < NI / 2; ++np) {
      uint32_t b4[4];
      ldsm_x4(b4, b_s + unsigned(np * 16 * kBigBK) + b_col);
      bf[2 * np][0] = b4[0], bf[2 * np][1] = b4[1];
      bf[2 * np + 1][0] = b4[2], bf[2 * np + 1][1] = b4[3];
    }
  };
  auto load_scales = [&](int s, int u, float (&da)[2 * MI], float (&dw)[2 * NI]) {
    lds_floats<2 * MI>(&sm.as[s][u][da_at], da);
    lds_floats<2 * NI>(&sm.ws[s][u][dw_at], dw);
  };
  auto mma_block = [&](const float (&da)[2 * MI], const float (&dw)[2 * NI]) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        int c[4];
        mma_s8_zero(c, af[mi], bf[ni][0], bf[ni][1]);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float a = da[2 * mi + h];
          const float2 scale = __fmul2_rn(make_float2(a, a), make_float2(dw[2 * ni], dw[2 * ni + 1]));
          const float2 d = make_float2(__int2float_rn(c[2 * h]), __int2float_rn(c[2 * h + 1]));
          float* v = acc[mi][ni] + 2 * h;
          const float2 r = __ffma2_rn(d, scale, make_float2(v[0], v[1]));
          v[0] = r.x, v[1] = r.y;
        }
      }
  };

  // y [r][c..c+1] v(i), v(i + 1) for this thread's outputs (i of e = 2 h): in place, pairs where aligned.
  auto store_y = [&](bool add_y, auto&& v) {
    int r0 = t0 + wm * (16 * MI) + g, c0 = n0 + wn * (8 * NI) + 2 * t;
    asm volatile("" : "+r"(r0), "+r"(c0));
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = r0 + mi * 16 + 8 * h;
        if (r >= p.M) continue;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const int c = c0 + ni * 8, i = (mi * NI + ni) * 4 + 2 * h;
          if constexpr (OUT_BF16) {  // a bf16 pair, 4-byte stores where aligned
            bf16* dst = p.y16 + size_t(r) * p.ldy + c;
            const float v0 = v(i), v1 = v(i + 1);
            if (c + 1 < p.N && (reinterpret_cast<uintptr_t>(dst) & 3) == 0) {
              *reinterpret_cast<uint32_t*>(dst) = pack_bf16(v0, v1);
            } else {
              if (c < p.N) dst[0] = __float2bfloat16_rn(v0);
              if (c + 1 < p.N) dst[1] = __float2bfloat16_rn(v1);
            }
            continue;
          }
          float* dst = p.y + size_t(r) * p.ldy + c;
          float v0 = v(i), v1 = v(i + 1);
          if (c + 1 < p.N && (reinterpret_cast<uintptr_t>(dst) & 7) == 0) {
            if (add_y) {
              const float2 y0 = *reinterpret_cast<const float2*>(dst);
              v0 = y0.x + v0, v1 = y0.y + v1;
            }
            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
          } else {
            if (c < p.N) dst[0] = add_y ? dst[0] + v0 : v0;
            if (c + 1 < p.N) dst[1] = add_y ? dst[1] + v1 : v1;
          }
        }
      }
  };

  for (int kt = 0; kt < ktiles; ++kt) {
    const bool issue_next = kt + STAGES - 1 < ktiles;
    if (issue_next) issue_stage(kt + STAGES - 1);
    const int s = kt % STAGES;
    mb_wait(&sm.full[s], (kt / STAGES) & 1);
    if (warp_active) {
      const unsigned a_s = a_ld + unsigned(s * BT * kBigBK), b_s = b_ld + unsigned(s * BN * kBigBK);
      float da[2 * MI], dw[2 * NI];
      load_block(0, a_s, b_s);
      load_scales(s, 0, da, dw);
      mma_block(da, dw);
      load_block(1, a_s, b_s);
      load_scales(s, 1, da, dw);
      if (issue_next) store_scales(kt + STAGES - 1);
      // The stage's generic-proxy reads are ordered before the next TMA (async-proxy) writes into it, while block 1's
      // MMAs (from registers) overlap the refill.
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) mb_arrive(&sm.empty[s]);
      mma_block(da, dw);
    } else {
      if (issue_next) store_scales(kt + STAGES - 1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) mb_arrive(&sm.empty[s]);
    }
  }
  if (warp_active) store_y(!OUT_BF16 && p.accumulate, acc_at);
}


// A Hyper-Connection block's up projection fused with its stream mix, for prefill passes (regions/layers.cpp
// hc_layer): x [M][H] = (sum over c = 0, 1, ... of norm[r][c][i] / (1 + exp(-gain[r][c][i]))) / streams, where gain
// is column c H + i of A W^T (W [streams H][K]) and norm is hc_norm's value, or wide * inv_rms * (offset + w) rounded
// as k_hc_scatter_rmsnorm rounds hc_norm.  The bits of k_gemm_q8_0_tma_u at the same runs (the same MMAs, the same
// fmaf chain over K's blocks, the same runs) followed by k_hc_rows, without the gains' [M][streams H] round trip.
struct HcMixParams {
  TmaMap a, w;             // codes of A [M][K] and W [streams H][K], boxes of 64 rows x 128 bytes
  const float* a_scale;    // [M][K / 32]
  const uint16_t* w_scale; // [streams H][K / 32] binary16
  const float* wide;       // [M][streams][H] (inv_rms non-null)
  const bf16* wide16;      // [M][streams][H] in bf16 (WIDE16, inv_rms non-null; gemm_q8_0_tma_hc_mix_wide16)
  const float* norm_w;     // [streams][H] (inv_rms non-null)
  const float* inv_rms;    // [M][streams], or null: norm from hc_norm
  const float* hc_norm;    // [M][streams][H] (inv_rms null)
  float* x;                // [M][H]
  float norm_offset;
  int M, streams, H, K, runs;
};

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ float2 ld_stream_v2(const float* ptr, uint64_t pol) {
  float2 v;
  asm volatile("ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v2.f32 {%0, %1}, [%2], %3;"
               : "=f"(v.x), "=f"(v.y)
               : "l"(ptr), "l"(pol));
  return v;
}
__device__ __forceinline__ float ld_stream_f32(const float* ptr, uint64_t pol) {
  float v;
  asm volatile("ld.global.L1::no_allocate.L2::256B.L2::cache_hint.f32 %0, [%1], %2;"
               : "=f"(v)
               : "l"(ptr), "l"(pol));
  return v;
}
// Two bf16 stream values (4-byte aligned) and one, with the same streaming hints, converted exactly to float32.
__device__ __forceinline__ float2 ld_stream_bf16x2(const bf16* ptr, uint64_t pol) {
  uint32_t u;
  asm volatile("ld.global.L1::no_allocate.L2::256B.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(u) : "l"(ptr), "l"(pol));
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ float ld_stream_bf16(const bf16* ptr, uint64_t pol) {
  unsigned short u;
  asm volatile("ld.global.L1::no_allocate.L2::256B.L2::cache_hint.b16 %0, [%1], %2;" : "=h"(u) : "l"(ptr), "l"(pol));
  return __uint_as_float(uint32_t(u) << 16);
}
__device__ __forceinline__ float ld_nc_f32(const float* ptr) {
  float v;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
  return v;
}

// A CTA computes a 64 x 64 tile of x (rows t0.., columns i0..): 16 warps (WM = 4, WN = 4, NI = 2, 2 CTAs/SM = 32
// warps/SM, <= 64 regs/thread) when RUNS is false, and 8 warps (WM = 4, WN = 2, NI = 4, 2 CTAs/SM = 16 warps/SM,
// <= 128 regs/thread) when RUNS is true.  For stream c it multiplies W's rows c H + i0 .. + 63: where i0 + 64 > H the
// box reads stream c + 1's first rows (or zeros past the matrix), columns that are never stored.  Each stream's
// cold wide / hc_norm (and inv_rms) are prefetched into registers ahead of its last two K tiles with L1::no_allocate
// + L2::256B + L2::evict_first streaming hints so DRAM latency overlaps MMA/TMA without thrashing L1/L2 where A, W,
// norm_w, and x live; norm_w is loaded once per stream and reused across both MMA row halves.  KEEP_A (K = 256: A's
// two K tiles fill the ring's two A stages) loads A and its scales once before the stream loop.  Streams add up in
// ascending c, each element's sum k_hc_rows's.  WIDE16 (FROM_INV): the streams in bf16 (wide16), each value converted
// exactly to float32 where it is loaded; everything after is the float32 kernel's.
template <bool RUNS, bool KEEP_A, bool FROM_INV, bool WIDE16 = false>
__global__ void __launch_bounds__(RUNS ? 256 : 512, 2)
    k_gemm_q8_0_tma_hc_mix(const __grid_constant__ HcMixParams p) {
  static_assert(!WIDE16 || FROM_INV, "bf16 streams: the norm recomputed from them");
  constexpr int BT = 64, BN = 64, WM = 4, WN = RUNS ? 2 : 4, STAGES = 2, kScaleThreads = 64;
  constexpr int NI = BN / (8 * WN);
  constexpr int kWarps = WM * WN;
  static_assert(BT == 16 * WM && BN == 8 * NI * WN && (NI % 2) == 0);
  using Smem = SmemT<BT, BN, STAGES>;
  extern __shared__ unsigned char raw[];
  // Keep shared-space address provenance on sm so scale reads emit 32-bit ld.shared instead of 64-bit generic loads.
  const unsigned raw_off = (1024u - (saddr(raw) & 1023u)) & 1023u;
  Smem& sm = *reinterpret_cast<Smem*>(raw + raw_off);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int i0 = blockIdx.x * BN, t0 = blockIdx.y * BT;
  const int ktiles = KEEP_A ? 2 : (p.K / kBK);
  const int units = KEEP_A ? 8 : (p.K / 32);
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mb_init(&sm.full[s], 1 + kScaleThreads);
      mb_init(&sm.empty[s], kWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_trigger();
  pdl_wait();

  auto issue_tile = [&](int s, int c, int kt, bool with_a, bool wait_empty, unsigned empty_phase) {
    if (tid < kScaleThreads) {
      if (wait_empty) mb_wait(&sm.empty[s], empty_phase);
      if (tid == 0) {
        mb_expect_tx(&sm.full[s], with_a ? unsigned(BT + BN) * kBK : unsigned(BN) * kBK);
        if (with_a) tma_2d(sm.a[s], &p.a, kt * kBK, t0, &sm.full[s]);
        tma_2d(sm.w[s], &p.w, kt * kBK, c * p.H + i0, &sm.full[s]);
      }
      if (with_a) {
        const bool ta = t0 + tid < p.M;
        cp_async_n(sm.as[s][tid], p.a_scale + size_t(ta ? t0 + tid : 0) * units + 4 * kt, 16, ta);
      }
      const bool tw = i0 + tid < p.H;
      cp_async_n(sm.ws[s][tid], p.w_scale + (tw ? size_t(c) * p.H + i0 + tid : size_t(0)) * units + 4 * kt, 8, tw);
      cp_async_arrive_noinc(&sm.full[s]);
    }
  };
  issue_tile(0, 0, 0, true, false, 0);
  if constexpr (KEEP_A) issue_tile(1, 0, 1, true, false, 0);

  const int wm = warp / WN, wn = warp % WN, g = lane >> 2, t = lane & 3;
  float acc[NI][4], sum[NI][4];
  float total[RUNS ? NI : 1][4];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[ni][e] = 0.f;
      sum[ni][e] = 0.f;
      if constexpr (RUNS) total[ni][e] = 0.f;
    }

  const int windows = (p.K + kWindowK - 1) / kWindowK;
  auto run_end_tile = [&](int i) { return min((i + 1) * windows / p.runs * kWindowK, p.K) / kBK; };
  int run = 0, run_end = RUNS ? run_end_tile(0) : 0;

  const int a_row = wm * 16 + (lane & 15), ha = lane >> 4, x7 = lane & 7;
  const int b_row0 = wn * (8 * NI) + (lane & 7) + ((lane >> 4) << 3), hb = (lane >> 3) & 1;

  auto mma_stage = [&](int s) {
#pragma unroll 1
    for (int u = 0; u < 4; ++u) {
      uint32_t af[4], bf[NI][2];
      const int a_col = ((2 * u + ha) ^ x7) << 4;
      const int b_col = ((2 * u + hb) ^ x7) << 4;
      ldmatrix_x4(af, sm.a[s] + a_row * kBK + a_col);
#pragma unroll
      for (int np = 0; np < NI / 2; ++np) {
        uint32_t b4[4];
        ldmatrix_x4(b4, sm.w[s] + (b_row0 + np * 16) * kBK + b_col);
        bf[2 * np][0] = b4[0], bf[2 * np][1] = b4[1], bf[2 * np + 1][0] = b4[2], bf[2 * np + 1][1] = b4[3];
      }
      const float da0 = sm.as[s][wm * 16 + g][u];
      const float da1 = sm.as[s][wm * 16 + g + 8][u];
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const float dw0 = __half2float(__ushort_as_half(sm.ws[s][wn * (8 * NI) + ni * 8 + 2 * t][u]));
        const float dw1 = __half2float(__ushort_as_half(sm.ws[s][wn * (8 * NI) + ni * 8 + 2 * t + 1][u]));
        int cc[4];
        mma_s8_zero(cc, af, bf[ni][0], bf[ni][1]);
        acc[ni][0] = fmaf(__int2float_rn(cc[0]), da0 * dw0, acc[ni][0]);
        acc[ni][1] = fmaf(__int2float_rn(cc[1]), da0 * dw1, acc[ni][1]);
        acc[ni][2] = fmaf(__int2float_rn(cc[2]), da1 * dw0, acc[ni][2]);
        acc[ni][3] = fmaf(__int2float_rn(cc[3]), da1 * dw1, acc[ni][3]);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) mb_arrive(&sm.empty[s]);
  };

  auto prefetch_stream = [&](int c, float2 (&wp)[2][NI], float (&inv)[2]) {
    const uint64_t pol = l2_evict_first_policy();
    const int r0 = t0 + wm * 16 + g, col0 = i0 + wn * (8 * NI) + 2 * t;
    if constexpr (WIDE16) {
      // col0 is even: with H even and wide16 4-byte aligned every pair is one aligned 32-bit load.
      const bool fast16 = (t0 + BT <= p.M) && (i0 + BN <= p.H) && ((p.H & 1) == 0) &&
                          ((reinterpret_cast<uintptr_t>(p.wide16) & 3) == 0);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = r0 + 8 * h;
        if (!fast16 && r >= p.M) {
          inv[h] = 0.f;
          continue;
        }
        const size_t st_idx = size_t(r) * p.streams + c;
        inv[h] = ld_nc_f32(p.inv_rms + st_idx);
        const bf16* row_ptr = p.wide16 + st_idx * p.H;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const int col = col0 + ni * 8;
          if (fast16) {
            wp[h][ni] = ld_stream_bf16x2(row_ptr + col, pol);
            continue;
          }
          if (col >= p.H) continue;
          const bf16* ptr = row_ptr + col;
          const bool pair = col + 1 < p.H;
          if (pair && (reinterpret_cast<uintptr_t>(ptr) & 3) == 0) {
            wp[h][ni] = ld_stream_bf16x2(ptr, pol);
          } else {
            wp[h][ni].x = ld_stream_bf16(ptr, pol);
            wp[h][ni].y = pair ? ld_stream_bf16(ptr + 1, pol) : 0.f;
          }
        }
      }
      return;
    }
    const float* src = FROM_INV ? p.wide : p.hc_norm;
    const bool fast = (t0 + BT <= p.M) && (i0 + BN <= p.H) && ((p.H & 1) == 0) &&
                      ((reinterpret_cast<uintptr_t>(src) & 7) == 0);
    if (fast) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const size_t st_idx = size_t(r0 + 8 * h) * p.streams + c;
        if constexpr (FROM_INV) inv[h] = ld_nc_f32(p.inv_rms + st_idx);
        const float* row_ptr = src + st_idx * p.H + col0;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) wp[h][ni] = ld_stream_v2(row_ptr + ni * 8, pol);
      }
    } else {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = r0 + 8 * h;
        if (r >= p.M) {
          if constexpr (FROM_INV) inv[h] = 0.f;
          continue;
        }
        const size_t st_idx = size_t(r) * p.streams + c;
        if constexpr (FROM_INV) inv[h] = ld_nc_f32(p.inv_rms + st_idx);
        const float* row_ptr = src + st_idx * p.H;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const int col = col0 + ni * 8;
          if (col >= p.H) continue;
          const float* ptr = row_ptr + col;
          const bool pair = col + 1 < p.H;
          if (pair && (reinterpret_cast<uintptr_t>(ptr) & 7) == 0) {
            wp[h][ni] = ld_stream_v2(ptr, pol);
          } else {
            wp[h][ni].x = ld_stream_f32(ptr, pol);
            wp[h][ni].y = pair ? ld_stream_f32(ptr + 1, pol) : 0.f;
          }
        }
      }
    }
  };

  auto epilogue_stream = [&](int c, const float2 (&wp)[2][NI], const float (&inv)[2]) {
    const int r0 = t0 + wm * 16 + g, col0 = i0 + wn * (8 * NI) + 2 * t;
    const bool fast = (t0 + BT <= p.M) && (i0 + BN <= p.H) && ((p.H & 1) == 0) &&
                      (!FROM_INV || (reinterpret_cast<uintptr_t>(p.norm_w) & 7) == 0);
    if (fast) {
      const float* nw_row = FROM_INV ? (p.norm_w + size_t(c) * p.H + col0) : nullptr;
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        float s0 = 0.f, s1 = 0.f;
        if constexpr (FROM_INV) {
          const float2 gv = __ldg(reinterpret_cast<const float2*>(nw_row + ni * 8));
          s0 = p.norm_offset + gv.x;
          s1 = p.norm_offset + gv.y;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float n0 = FROM_INV ? __fmul_rn(wp[h][ni].x * inv[h], s0) : wp[h][ni].x;
          const float n1 = FROM_INV ? __fmul_rn(wp[h][ni].y * inv[h], s1) : wp[h][ni].y;
          const float g0 = RUNS ? total[ni][2 * h] : acc[ni][2 * h];
          const float g1 = RUNS ? total[ni][2 * h + 1] : acc[ni][2 * h + 1];
          sum[ni][2 * h] += hc_mix_term(n0, g0);
          sum[ni][2 * h + 1] += hc_mix_term(n1, g1);
        }
      }
    } else {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int col = col0 + ni * 8;
        if (col >= p.H) continue;
        const bool pair = col + 1 < p.H;
        float s0 = 0.f, s1 = 0.f;
        if constexpr (FROM_INV) {
          const float* ptr = p.norm_w + size_t(c) * p.H + col;
          if (pair && (reinterpret_cast<uintptr_t>(ptr) & 7) == 0) {
            const float2 gv = __ldg(reinterpret_cast<const float2*>(ptr));
            s0 = p.norm_offset + gv.x;
            s1 = p.norm_offset + gv.y;
          } else {
            s0 = p.norm_offset + __ldg(ptr);
            if (pair) s1 = p.norm_offset + __ldg(ptr + 1);
          }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (r0 + 8 * h >= p.M) continue;
          const float n0 = FROM_INV ? __fmul_rn(wp[h][ni].x * inv[h], s0) : wp[h][ni].x;
          const float g0 = RUNS ? total[ni][2 * h] : acc[ni][2 * h];
          sum[ni][2 * h] += hc_mix_term(n0, g0);
          if (pair) {
            const float n1 = FROM_INV ? __fmul_rn(wp[h][ni].y * inv[h], s1) : wp[h][ni].y;
            const float g1 = RUNS ? total[ni][2 * h + 1] : acc[ni][2 * h + 1];
            sum[ni][2 * h + 1] += hc_mix_term(n1, g1);
          }
        }
      }
    }
  };

  if constexpr (KEEP_A) {
    for (int c = 0; c < p.streams; ++c) {
      float2 wp[2][NI];
      float inv[2];
      prefetch_stream(c, wp, inv);
#pragma unroll 1
      for (int kt = 0; kt < 2; ++kt) {
        const bool do_issue = (kt == 0) ? (c > 0) : (c + 1 < p.streams);
        if (do_issue) issue_tile(kt ^ 1, c + kt, kt ^ 1, false, true, unsigned(c - 1 + kt) & 1u);
        mb_wait(&sm.full[kt], unsigned(c) & 1u);
        mma_stage(kt);
      }
      epilogue_stream(c, wp, inv);
#pragma unroll
      for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[ni][e] = 0.f;
    }
  } else {
    // ktiles = K / 128 is always even (K % 256 == 0), so tile q = c * ktiles + kt has stage kt & 1 and parity
    // (c * (ktiles / 2) + (kt >> 1)) & 1.
    const int half_kt = ktiles >> 1;
    for (int c = 0; c < p.streams; ++c) {
      float2 wp[2][NI];
      float inv[2];
      const int c_phase = c * half_kt;
#pragma unroll 1
      for (int kt = 0; kt < ktiles; ++kt) {
        const bool last_kt = (kt + 1 == ktiles);
        if (!last_kt || c + 1 < p.streams) {
          const int ns = (kt ^ 1) & 1;
          const int nc = last_kt ? c + 1 : c;
          const int nkt = last_kt ? 0 : kt + 1;
          const unsigned ep = unsigned(c_phase + ((kt + 1) >> 1) - 1) & 1u;
          issue_tile(ns, nc, nkt, true, (c > 0 || kt > 0), ep);
        }
        if (kt == ktiles - 2) prefetch_stream(c, wp, inv);
        const int s = kt & 1;
        mb_wait(&sm.full[s], unsigned(c_phase + (kt >> 1)) & 1u);
        mma_stage(s);
        if constexpr (RUNS) {
          if (kt + 1 == run_end) {
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                total[ni][e] = run == 0 ? acc[ni][e] : total[ni][e] + acc[ni][e];
                acc[ni][e] = 0.f;
              }
            ++run;
            if (run < p.runs) run_end = run_end_tile(run);
          }
        }
      }
      epilogue_stream(c, wp, inv);
      if constexpr (!RUNS) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[ni][e] = 0.f;
      } else {
        run = 0;
        run_end = run_end_tile(0);
      }
    }
  }

  const int r0 = t0 + wm * 16 + g, col0 = i0 + wn * (8 * NI) + 2 * t;
  const bool fast_out = (t0 + BT <= p.M) && (i0 + BN <= p.H) && ((p.H & 1) == 0) &&
                        ((reinterpret_cast<uintptr_t>(p.x) & 7) == 0);
  if (fast_out) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float* row_dst = p.x + size_t(r0 + 8 * h) * p.H + col0;
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const float v0 = sum[ni][2 * h] / p.streams, v1 = sum[ni][2 * h + 1] / p.streams;
        *reinterpret_cast<float2*>(row_dst + ni * 8) = make_float2(v0, v1);
      }
    }
  } else {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = r0 + 8 * h;
      if (r >= p.M) continue;
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int col = col0 + ni * 8;
        if (col >= p.H) continue;
        float* dst = p.x + size_t(r) * p.H + col;
        const float v0 = sum[ni][2 * h] / p.streams, v1 = sum[ni][2 * h + 1] / p.streams;
        if (col + 1 < p.H && (reinterpret_cast<uintptr_t>(dst) & 7) == 0) {
          *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
        } else {
          dst[0] = v0;
          if (col + 1 < p.H) dst[1] = v1;
        }
      }
    }
  }
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                              const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                              CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
  static const EncodeFn f = [] {
    void* q = nullptr;
    cudaDriverEntryPointQueryResult r{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
        r != cudaDriverEntryPointSuccess) {
      cudaGetLastError();
      return EncodeFn(nullptr);
    }
    return reinterpret_cast<EncodeFn>(q);
  }();
  return f;
}
// Codes [rows][K] (bytes), boxes of 64 rows x 128 bytes swizzled by 128 bytes; rows past the matrix read as zeros.
bool map_codes(TmaMap* m, const void* base, int K, int rows) {
  const EncodeFn f = encode_fn();
  if (!f) return false;
  CUtensorMap cm;
  const cuuint64_t dim[2] = {cuuint64_t(K), cuuint64_t(rows)}, stride[1] = {cuuint64_t(K)};
  const cuuint32_t box[2] = {kBK, 64}, es[2] = {1, 1};
  if (f(&cm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, stride, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return false;
  std::memcpy(m, &cm, sizeof(*m));
  return true;
}
// Codes [rows][K] (bytes), boxes of 64 rows x 64 bytes swizzled by 64 bytes; rows past the matrix read as zeros.
bool map_codes64(TmaMap* m, const void* base, int K, int rows) {
  const EncodeFn f = encode_fn();
  if (!f) return false;
  CUtensorMap cm;
  const cuuint64_t dim[2] = {cuuint64_t(K), cuuint64_t(rows)}, stride[1] = {cuuint64_t(K)};
  const cuuint32_t box[2] = {kBigBK, 64}, es[2] = {1, 1};
  if (f(&cm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, stride, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return false;
  std::memcpy(m, &cm, sizeof(*m));
  return true;
}

constexpr int kMaxDevices = 64;

}  // namespace

bool gemm_q8_0_tma_supported() {
  // Per device: on a mixed host (a 12.0 card beside a 12.1 one) each answers for itself, and the shared-memory
  // attribute the probe sets applies to the current device only.  0 not probed yet, 1 no, 2 yes.
  static std::atomic<int8_t> known[kMaxDevices] = {};
  static std::mutex mu;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
    cudaGetLastError();
    return false;
  }
  if (const int8_t k = known[dev].load(std::memory_order_acquire)) return k == 2;
  std::lock_guard<std::mutex> lock(mu);
  if (const int8_t k = known[dev].load(std::memory_order_relaxed)) return k == 2;
  const bool ok = [dev] {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    // Image 0 the one-run kernels, image 1 the RUNS ones; every kernel gemm_q8_0_tma and gemm_q8_0_tma_hc_mix launch,
    // each given the dynamic shared memory it launches with.
    return gemm_q8_0_tma_probe_ok(
        major, minor, [] { return encode_fn() != nullptr; },
        [](int i) {
          cudaFuncAttributes a{};
          auto has = [&](auto k) { return cudaFuncGetAttributes(&a, k) == cudaSuccess; };
          return i == 0 ? has(k_gemm_q8_0_tma_u<false, 64, 64, 4, 2, 2, 2>) &&
                              has(k_gemm_q8_0_tma_u<false, 128, 128, 4, 4, 2, 1>) &&
                              has(k_gemm_q8_0_tma_u<false, 64, 64, 4, 2, 2, 2, true>) &&
                              has(k_gemm_q8_0_tma_u<false, 128, 128, 4, 4, 2, 1, true>) &&
                              has(k_gemm_q8_0_tma_big<128, 256, 2, 4, 3, false>) &&
                              has(k_gemm_q8_0_tma_big<128, 256, 2, 4, 3, true>) &&
                              has(k_gemm_q8_0_tma_big<256, 128, 4, 2, 3, false>) &&
                              has(k_gemm_q8_0_tma_big<256, 128, 4, 2, 3, true>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, false, false>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, false, true>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, true, false>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, true, true>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, false, true, true>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, true, true, true>)
                        : has(k_gemm_q8_0_tma_u<true, 64, 64, 4, 2, 2, 2>) &&
                              has(k_gemm_q8_0_tma_u<true, 128, 64, 4, 4, 3, 1>) &&
                              has(k_gemm_q8_0_tma_u<true, 64, 64, 4, 2, 2, 2, true>) &&
                              has(k_gemm_q8_0_tma_u<true, 128, 64, 4, 4, 3, 1, true>) &&
                              has(k_gemm_q8_0_tma_hc_mix<true, false, false>) &&
                              has(k_gemm_q8_0_tma_hc_mix<true, false, true>) &&
                              has(k_gemm_q8_0_tma_hc_mix<true, false, true, true>);
        },
        [](int i) {
          auto set = [](auto k, size_t sm) {
            return cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm)) == cudaSuccess;
          };
          return i == 0 ? set(k_gemm_q8_0_tma_u<false, 64, 64, 4, 2, 2, 2>, kUSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_u<false, 128, 128, 4, 4, 2, 1>, kUSmemBytes<128, 128, 2>) &&
                              set(k_gemm_q8_0_tma_u<false, 64, 64, 4, 2, 2, 2, true>, kUSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_u<false, 128, 128, 4, 4, 2, 1, true>, kUSmemBytes<128, 128, 2>) &&
                              set(k_gemm_q8_0_tma_big<128, 256, 2, 4, 3, false>, kBigSmemBytes<128, 256, 3>) &&
                              set(k_gemm_q8_0_tma_big<128, 256, 2, 4, 3, true>, kBigSmemBytes<128, 256, 3>) &&
                              set(k_gemm_q8_0_tma_big<256, 128, 4, 2, 3, false>, kBigSmemBytes<256, 128, 3>) &&
                              set(k_gemm_q8_0_tma_big<256, 128, 4, 2, 3, true>, kBigSmemBytes<256, 128, 3>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, false, false>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, false, true>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, true, false>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, true, true>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, false, true, true>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, true, true, true>, kSmemBytes<64, 64, 2>)
                        : set(k_gemm_q8_0_tma_u<true, 64, 64, 4, 2, 2, 2>, kUSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_u<true, 128, 64, 4, 4, 3, 1>, kUSmemBytes<128, 64, 3>) &&
                              set(k_gemm_q8_0_tma_u<true, 64, 64, 4, 2, 2, 2, true>, kUSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_u<true, 128, 64, 4, 4, 3, 1, true>, kUSmemBytes<128, 64, 3>) &&
                              set(k_gemm_q8_0_tma_hc_mix<true, false, false>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<true, false, true>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<true, false, true, true>, kSmemBytes<64, 64, 2>);
        },
        [] { cudaGetLastError(); });
  }();
  known[dev].store(ok ? 2 : 1, std::memory_order_release);
  return ok;
}

namespace {
// gemm_q8_0_tma's launch, into y (float32, onto y or not) or y16 (OUT_BF16: bf16, never onto it).
template <bool OUT_BF16>
bool launch_q8_0_tma(const int8_t* A, const float* a_scale, const uint8_t* W, const uint16_t* w_scale, int N, int K,
                     float* y, bf16* y16, int ldy, int M, bool accumulate, int runs, cudaStream_t st, int tile) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  if (M < 1 || N < 1 || K % kWindowK || runs < 1 || runs > K / kWindowK || !al16(A) || !al16(W) || !al16(a_scale) ||
      (reinterpret_cast<uintptr_t>(w_scale) & 7) || (tile != 0 && tile != 64 && tile != 128) ||
      (OUT_BF16 && (accumulate || !y16)) || !gemm_q8_0_tma_supported())
    return false;
  // Choose a big 64 x 64 warp-tile BK = 64 kernel for one-run grids that fill at least two waves of CTAs (a wave is
  // one CTA an SM, 8 warps, 1 CTA/SM), else the previous wide tile (128 x 128 for one run, 128 x 64 x 3-stage for
  // RUNS; 1 CTA/SM) unless its waves leave enough SMs idle that the 64 x 64 tile (2 CTAs/SM) finishes sooner.
  // Estimated time in units of a 64 x 64 tile's stage:
  //   - one run: 128 x 128 is 8 a stage plus about one stage (8) for its prologue/epilogue; a pair of co-resident
  //     64 x 64 tiles is 5 a stage (each a quarter of the work at ~1.25x cost a product: twice the L2 bytes and more
  //     fragment loads a MMA), their ends hidden by each other.
  //   - RUNS: 128 x 64 is half of 128 x 128 (4 a stage + 4 prologue/epilogue, 3 stages, 25% less TMA/L2 traffic than
  //     64 x 64); each single-CTA half-wave of 64 x 64 is 2.5 a stage (5 for two co-resident CTAs/SM).
  const int64_t sms = device_sm_count(), ktiles = K / kBK;
  const int64_t tiles_s = int64_t((M + 63) / 64) * ((N + 63) / 64);
  if (tiles_s > INT32_MAX) return false;
  const int64_t tiles_l =
      runs > 1 ? int64_t((M + 127) / 128) * ((N + 63) / 64) : int64_t((M + 127) / 128) * ((N + 127) / 128);
  const int64_t waves_l = (tiles_l + sms - 1) / sms;
  int64_t big_tiles = 0;
  int big = 0;  // 1: 128 x 256, 2: 256 x 128
  if (tile == 0 && runs == 1) {
    const int64_t t_a = int64_t((M + 127) / 128) * ((N + 255) / 256);
    const int64_t t_b = int64_t((M + 255) / 256) * ((N + 127) / 128);
    const int64_t min_tiles = 2 * sms;
    const bool ok_a = t_a >= min_tiles && t_a <= INT32_MAX;
    const bool ok_b = t_b >= min_tiles && t_b <= INT32_MAX;
    if (ok_a && ok_b) {
      const int64_t w_a = (t_a + sms - 1) / sms, w_b = (t_b + sms - 1) / sms;
      // Fewer waves, then fewer tiles; an even split takes the wide tile when the columns are at least the rows.
      const bool take_a = w_a < w_b || (w_a == w_b && (t_a < t_b || (t_a == t_b && N >= M)));
      big = take_a ? 1 : 2, big_tiles = take_a ? t_a : t_b;
    } else if (ok_a) {
      big = 1, big_tiles = t_a;
    } else if (ok_b) {
      big = 2, big_tiles = t_b;
    }
  }
  bool large;
  if (tile) {
    large = tile == 128;
  } else if (runs > 1) {
    const int64_t half_waves_s = (tiles_s + sms - 1) / sms;
    large = waves_l * (8 * ktiles + 8) <= half_waves_s * 5 * ktiles;
  } else {
    const int64_t waves_s = (tiles_s + 2 * sms - 1) / (2 * sms);
    large = waves_l * (8 * ktiles + 8) <= waves_s * 5 * ktiles;
  }
  Params p{};
  if (!(big ? (map_codes64(&p.a, A, K, M) && map_codes64(&p.w, W, K, N))
            : (map_codes(&p.a, A, K, M) && map_codes(&p.w, W, K, N))))
    return false;
  p.a_scale = a_scale, p.w_scale = w_scale, p.y = y, p.y16 = y16;
  p.ldy = ldy, p.M = M, p.N = N, p.K = K, p.runs = runs, p.accumulate = int(accumulate);
  if (big == 1) {
    const dim3 grid{unsigned(big_tiles)}, block{256};
    k_gemm_q8_0_tma_big<128, 256, 2, 4, 3, OUT_BF16><<<grid, block, kBigSmemBytes<128, 256, 3>, st>>>(p);
  } else if (big == 2) {
    const dim3 grid{unsigned(big_tiles)}, block{256};
    k_gemm_q8_0_tma_big<256, 128, 4, 2, 3, OUT_BF16><<<grid, block, kBigSmemBytes<256, 128, 3>, st>>>(p);
  } else if (large) {
    const dim3 grid{unsigned(tiles_l)}, block{512};
    if (runs > 1)
      k_gemm_q8_0_tma_u<true, 128, 64, 4, 4, 3, 1, OUT_BF16><<<grid, block, kUSmemBytes<128, 64, 3>, st>>>(p);
    else
      k_gemm_q8_0_tma_u<false, 128, 128, 4, 4, 2, 1, OUT_BF16><<<grid, block, kUSmemBytes<128, 128, 2>, st>>>(p);
  } else {
    const dim3 grid{unsigned(tiles_s)}, block{256};
    constexpr size_t smem = kUSmemBytes<64, 64, 2>;
    if (runs > 1) k_gemm_q8_0_tma_u<true, 64, 64, 4, 2, 2, 2, OUT_BF16><<<grid, block, smem, st>>>(p);
    else k_gemm_q8_0_tma_u<false, 64, 64, 4, 2, 2, 2, OUT_BF16><<<grid, block, smem, st>>>(p);
  }
  return true;
}
}  // namespace

bool gemm_q8_0_tma(const int8_t* A, const float* a_scale, const uint8_t* W, const uint16_t* w_scale, int N, int K,
                   float* y, int ldy, int M, bool accumulate, int runs, cudaStream_t st, int tile) {
  return launch_q8_0_tma<false>(A, a_scale, W, w_scale, N, K, y, nullptr, ldy, M, accumulate, runs, st, tile);
}

bool gemm_q8_0_tma_bf16(const int8_t* A, const float* a_scale, const uint8_t* W, const uint16_t* w_scale, bf16* y16,
                        int ld_y, int M, int N, int K, int runs, cudaStream_t st, int tile) {
  return launch_q8_0_tma<true>(A, a_scale, W, w_scale, N, K, nullptr, y16, ld_y, M, false, runs, st, tile);
}

bool gemm_q8_0_tma_hc_mix(const int8_t* A, const float* a_scale, const uint8_t* W, const uint16_t* w_scale,
                          const float* wide, const float* norm_w, float norm_offset, const float* inv_rms,
                          const float* hc_norm, float* x, int M, int streams, int H, int K, int runs, cudaStream_t st) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  const int64_t N = int64_t(streams) * H;
  if (M < 1 || streams < 1 || H < 1 || K < kWindowK || K % kWindowK || runs < 1 || runs > K / kWindowK || !x ||
      (inv_rms ? !wide || !norm_w : !hc_norm) || N + 64 > INT32_MAX || (M + 63) / 64 > 65535 || !al16(A) ||
      !al16(W) || !al16(a_scale) || (reinterpret_cast<uintptr_t>(w_scale) & 7) || !gemm_q8_0_tma_supported())
    return false;
  HcMixParams p{};
  if (!map_codes(&p.a, A, K, M) || !map_codes(&p.w, W, K, int(N))) return false;
  p.a_scale = a_scale, p.w_scale = w_scale, p.wide = wide, p.norm_w = norm_w, p.inv_rms = inv_rms;
  p.hc_norm = hc_norm, p.x = x, p.norm_offset = norm_offset;
  p.M = M, p.streams = streams, p.H = H, p.K = K, p.runs = runs;
  const dim3 grid((H + 63) / 64, (M + 63) / 64);
  constexpr size_t smem = kSmemBytes<64, 64, 2>;
  if (K == 2 * kBK) {  // one window: runs == 1
    if (inv_rms) k_gemm_q8_0_tma_hc_mix<false, true, true><<<grid, 512, smem, st>>>(p);
    else k_gemm_q8_0_tma_hc_mix<false, true, false><<<grid, 512, smem, st>>>(p);
  } else if (runs > 1) {
    if (inv_rms) k_gemm_q8_0_tma_hc_mix<true, false, true><<<grid, 256, smem, st>>>(p);
    else k_gemm_q8_0_tma_hc_mix<true, false, false><<<grid, 256, smem, st>>>(p);
  } else {
    if (inv_rms) k_gemm_q8_0_tma_hc_mix<false, false, true><<<grid, 512, smem, st>>>(p);
    else k_gemm_q8_0_tma_hc_mix<false, false, false><<<grid, 512, smem, st>>>(p);
  }
  return true;
}


bool gemm_q8_0_tma_hc_mix_wide16(const int8_t* A, const float* a_scale, const uint8_t* W, const uint16_t* w_scale,
                                 const bf16* wide16, const float* norm_w, float norm_offset, const float* inv_rms,
                                 float* x, int M, int streams, int H, int K, int runs, cudaStream_t st) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  const int64_t N = int64_t(streams) * H;
  if (M < 1 || streams < 1 || H < 1 || K < kWindowK || K % kWindowK || runs < 1 || runs > K / kWindowK || !x ||
      !wide16 || !norm_w || !inv_rms || N + 64 > INT32_MAX || (M + 63) / 64 > 65535 || !al16(A) || !al16(W) ||
      !al16(a_scale) || (reinterpret_cast<uintptr_t>(w_scale) & 7) || !gemm_q8_0_tma_supported())
    return false;
  HcMixParams p{};
  if (!map_codes(&p.a, A, K, M) || !map_codes(&p.w, W, K, int(N))) return false;
  p.a_scale = a_scale, p.w_scale = w_scale, p.wide16 = wide16, p.norm_w = norm_w, p.inv_rms = inv_rms;
  p.x = x, p.norm_offset = norm_offset;
  p.M = M, p.streams = streams, p.H = H, p.K = K, p.runs = runs;
  const dim3 grid((H + 63) / 64, (M + 63) / 64);
  constexpr size_t smem = kSmemBytes<64, 64, 2>;
  if (K == 2 * kBK) k_gemm_q8_0_tma_hc_mix<false, true, true, true><<<grid, 512, smem, st>>>(p);  // one window
  else if (runs > 1) k_gemm_q8_0_tma_hc_mix<true, false, true, true><<<grid, 256, smem, st>>>(p);
  else k_gemm_q8_0_tma_hc_mix<false, false, true, true><<<grid, 512, smem, st>>>(p);
  return true;
}
}  // namespace flyx::cuda
