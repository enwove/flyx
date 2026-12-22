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
// k_gemm_q8_0_tma_u hands a stage back right after block 3's scales are read (before block 3's MMAs), stores the next
// stage's scales after block kStoreU, and lets warps whose whole output tile lies past M or N skip fragment and
// scale reads and MMAs while keeping their producer and barrier duties.
// k_gemm_q8_0_tma_hc_mix: the 64 x 64 tile for a Hyper-Connection block's up projection in a prefill pass, its
// streams' gains mixed in the epilogue (gemm_q8_0_tma_hc_mix): 16 warps (512 threads, WM=4, WN=4, NI=2, 2 CTAs/SM =
// 32 warps/SM, <= 64 regs/thread, 0 spills) when RUNS=false and 8 warps (256 threads, WM=4, WN=2, NI=4, 2 CTAs/SM =
// 16 warps/SM, <= 128 regs/thread, 0 spills) when RUNS=true; prefetches each stream's wide / hc_norm and inv_rms
// ahead of the MMA loop with L1::no_allocate + L2::256B (L2::128B for WIDE16's 64 bf16 columns) + L2::evict_first
// streaming hints.  Its one-run bf16-stream instances may also stage x's rows in 8 bits for the next block's GEMM
// (STAGE_Q8: k_stage_q8's bits, no second read of x), still <= 64 regs/thread with 0 spills.
// k_gemm_i8_row_tma_hc_mix (Wave 12B, gemm_i8_row_tma_hc_mix_wide16): the K = 256 per-row INT8 variant of the same
// 64 x 64 hc_mix tile.  A one-pass warp-per-row converter (k_q8_row_i8_repack) turns each Q8_0 row into 256 int8 codes
// and one float scale; the kernel accumulates exact int32 sums over the eight k = 32 MMAs and scales each stream's
// gains once in the epilogue, keeping the same bf16-stream prefetch, mix term, STAGE_Q8 staging and dead-x skip
// (16 warps, 512 threads, 2 CTAs/SM = 32 warps/SM, <= 64 regs/thread, 0 spills, 33 KiB SMEM).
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
#include "backends/cuda/kernels/launchers/gemm.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {
namespace {

constexpr int kBK = 128;         // values of K a stage: four Q8_0 blocks, one 128-byte swizzled row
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
// D += A B on mma.m16n8k32: signed 8-bit inputs, exact int32 sums.
__device__ __forceinline__ void mma_s8_acc(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}


__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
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
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int np = 0; np < NI / 2; ++np) {
          int c[2][4];
          mma_s8_zero(c[0], af[cur][mi], bf[cur][2 * np][0], bf[cur][2 * np][1]);
          mma_s8_zero(c[1], af[cur][mi], bf[cur][2 * np + 1][0], bf[cur][2 * np + 1][1]);
#pragma unroll
          for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int ni = 2 * np + j;
              // Adjacent columns share the row scale. Each lane keeps its own FP32 rounding and K order.
              const float a = da[2 * mi + h];
              const float2 scale = __fmul2_rn(make_float2(a, a), make_float2(dw[2 * ni], dw[2 * ni + 1]));
              const float2 d = make_float2(__int2float_rn(c[j][2 * h]), __int2float_rn(c[j][2 * h + 1]));
              float* v = acc[mi][ni] + 2 * h;
              const float2 r = __ffma2_rn(d, scale, make_float2(v[0], v[1]));
              v[0] = r.x, v[1] = r.y;
            }
        }
    };
    constexpr int kStoreU = (MI * NI >= 8) ? 1 : 2;
    if (warp_active) load(0, 0);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (warp_active && u + 1 < 4) load(u + 1, (u & 1) ^ 1);
      if (u == kStoreU && issue_next) store_scales(kt + STAGES - 1);
      if (warp_active) {
        float da[2 * MI], dw[2 * NI];
        lds_floats<2 * MI>(&sm.as[s][u][da_at], da);
        lds_floats<2 * NI>(&sm.ws[s][u][dw_at], dw);
        if (u == 3) {
          // This warp's reads of the stage are done: hand it back before block 3's MMAs (from registers), so the
          // refill overlaps them.  The stage's generic-proxy reads are ordered before the next TMA's writes.
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncwarp();
          if (lane == 0) mb_arrive(&sm.empty[s]);
        }
        mma_block(u & 1, da, dw);
      } else if (u == 3) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mb_arrive(&sm.empty[s]);
      }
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
  // STAGE_Q8: x's rows in 8 bits as k_stage_q8 stages them (act_group 32, no act_fp4): codes [M][H], one d = (the
  // group's largest magnitude) / 127 a group of 32, [M][H / 32].  Neither overlaps A or a_scale (the launcher).
  int8_t* q8_out;
  float* q8_scale_out;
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
// Two bf16 stream values (4-byte aligned) and one, with the same streaming hints, kept packed in 32 bits across the
// MMA loop so KEEP_A stays well under 64 regs/thread (0 spills).  A CTA's 64 bf16 columns of a stream row are 128
// bytes: L2::128B fetches exactly that (L2::256B doubled the overfetch).
__device__ __forceinline__ uint32_t ld_stream_b32(const bf16* ptr, uint64_t pol) {
  uint32_t u;
  asm volatile("ld.global.L1::no_allocate.L2::128B.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(u) : "l"(ptr), "l"(pol));
  return u;
}
__device__ __forceinline__ uint16_t ld_stream_b16(const bf16* ptr, uint64_t pol) {
  uint16_t u;
  asm volatile("ld.global.L1::no_allocate.L2::128B.L2::cache_hint.b16 %0, [%1], %2;" : "=h"(u) : "l"(ptr), "l"(pol));
  return u;
}
// Fast sigmoid mix term for bf16-stream prefill passes (WIDE16): ex2.approx + rcp.approx (~2e-7 rel err, 5000x finer
// than bf16, 4 instructions vs ~34 for IEEE expf + div.rn).
__device__ __forceinline__ float hc_mix_term_fast(float norm, float gain) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-gain * 1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
  return norm * r;
}
template <bool WIDE16>
struct HcWpType {
  using type = float2;
};
template <>
struct HcWpType<true> {
  using type = uint32_t;
};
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
// + L2::256B (L2::128B for WIDE16's 64 bf16 columns, exactly one row's bytes) + L2::evict_first streaming hints so
// DRAM latency overlaps MMA/TMA without thrashing L1/L2 where A, W, norm_w, and x live; norm_w is loaded once per
// stream and reused across both MMA row halves.  KEEP_A (K = 256: A's
// two K tiles fill the ring's two A stages) loads A and its scales once before the stream loop.  Streams add up in
// ascending c, each element's sum k_hc_rows's.  WIDE16 (FROM_INV): the streams in bf16 (wide16), each value converted
// exactly to float32 where it is loaded; everything after is the float32 kernel's.  STAGE_Q8 (one run, 16 warps):
// x's rows also in 8 bits for the next block's GEMM, k_stage_q8's bits from the values stored into x: a group of 32
// columns is the 16 of warps wn = 2 q and 2 q + 1 (same wm), each warp's row maxima over its 4 lanes t by two
// shuffles, then across the pair through 1 KiB of the A scales' shared memory (free once every warp's MMAs are done).
template <bool RUNS, bool KEEP_A, bool FROM_INV, bool WIDE16 = false, bool STAGE_Q8 = false>
__global__ void __launch_bounds__(RUNS ? 256 : 512, 2)
    k_gemm_q8_0_tma_hc_mix(const __grid_constant__ HcMixParams p) {
  static_assert(!WIDE16 || FROM_INV, "bf16 streams: the norm recomputed from them");
  static_assert(!STAGE_Q8 || (!RUNS && WIDE16), "x staged in 8 bits: the one-run bf16-stream kernels alone");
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

  using WpPair = typename HcWpType<WIDE16>::type;

  auto prefetch_stream = [&](int c, WpPair (&wp)[2][NI], float (&inv)[2]) {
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
            wp[h][ni] = ld_stream_b32(row_ptr + col, pol);
            continue;
          }
          if (col >= p.H) continue;
          const bf16* ptr = row_ptr + col;
          const bool pair = col + 1 < p.H;
          if (pair && (reinterpret_cast<uintptr_t>(ptr) & 3) == 0) {
            wp[h][ni] = ld_stream_b32(ptr, pol);
          } else {
            const uint32_t lo = ld_stream_b16(ptr, pol);
            const uint32_t hi = pair ? ld_stream_b16(ptr + 1, pol) : 0u;
            wp[h][ni] = lo | (hi << 16);
          }
        }
      }
      return;
    } else {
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
    }
  };

  auto epilogue_stream = [&](int c, const WpPair (&wp)[2][NI], const float (&inv)[2]) {
    const int r0 = t0 + wm * 16 + g, col0 = i0 + wn * (8 * NI) + 2 * t;
    const bool fast = (t0 + BT <= p.M) && (i0 + BN <= p.H) && ((p.H & 1) == 0) &&
                      (!FROM_INV || (reinterpret_cast<uintptr_t>(p.norm_w) & 7) == 0);
    auto unpack = [](const WpPair& v, float& x, float& y) {
      if constexpr (WIDE16) {
        x = __uint_as_float(v << 16);
        y = __uint_as_float(v & 0xffff0000u);
      } else {
        x = v.x;
        y = v.y;
      }
    };
    auto mix_term = [](float n, float gval) {
      if constexpr (WIDE16) return hc_mix_term_fast(n, gval);
      else return hc_mix_term(n, gval);
    };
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
          float wx, wy;
          unpack(wp[h][ni], wx, wy);
          const float n0 = FROM_INV ? __fmul_rn(wx * inv[h], s0) : wx;
          const float n1 = FROM_INV ? __fmul_rn(wy * inv[h], s1) : wy;
          const float g0 = RUNS ? total[ni][2 * h] : acc[ni][2 * h];
          const float g1 = RUNS ? total[ni][2 * h + 1] : acc[ni][2 * h + 1];
          sum[ni][2 * h] += mix_term(n0, g0);
          sum[ni][2 * h + 1] += mix_term(n1, g1);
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
          float wx, wy;
          unpack(wp[h][ni], wx, wy);
          const float n0 = FROM_INV ? __fmul_rn(wx * inv[h], s0) : wx;
          const float g0 = RUNS ? total[ni][2 * h] : acc[ni][2 * h];
          sum[ni][2 * h] += mix_term(n0, g0);
          if (pair) {
            const float n1 = FROM_INV ? __fmul_rn(wy * inv[h], s1) : wy;
            const float g1 = RUNS ? total[ni][2 * h + 1] : acc[ni][2 * h + 1];
            sum[ni][2 * h + 1] += mix_term(n1, g1);
          }
        }
      }
    }
  };

  if constexpr (KEEP_A) {
    for (int c = 0; c < p.streams; ++c) {
      WpPair wp[2][NI];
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
      WpPair wp[2][NI];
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

  int r0 = t0 + wm * 16 + g, col0 = i0 + wn * (8 * NI) + 2 * t;
  asm volatile("" : "+r"(r0), "+r"(col0));
  // x's values, kept in sum (STAGE_Q8 stages them below; x may be null when the next block reads only q8_out).
#pragma unroll
  for (int ni = 0; ni < NI; ++ni)
#pragma unroll
    for (int e = 0; e < 4; ++e) sum[ni][e] = sum[ni][e] / p.streams;
  if (!STAGE_Q8 || p.x) {
    const bool fast_out = (t0 + BT <= p.M) && (i0 + BN <= p.H) && ((p.H & 1) == 0) &&
                          ((reinterpret_cast<uintptr_t>(p.x) & 7) == 0);
    if (fast_out) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float* row_dst = p.x + size_t(r0 + 8 * h) * p.H + col0;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          *reinterpret_cast<float2*>(row_dst + ni * 8) = make_float2(sum[ni][2 * h], sum[ni][2 * h + 1]);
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
          const float v0 = sum[ni][2 * h], v1 = sum[ni][2 * h + 1];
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
  if constexpr (STAGE_Q8) {
    // H % 32 == 0 and q8_out 16-byte aligned (the launcher): a group lies wholly inside or past H.  The last tile
    // issued was waited for by every thread, so past the first barrier no MMA reads sm.a / sm.as and no copy writes
    // them.  Stage quantized bytes in sm.a[0] using 32-bit shared addresses and drain with coalesced 16-byte uint4
    // stores so every 32-byte L2 sector is written whole.
    static_assert(WN == 4 && NI == 2, "a group of 32 columns: two warps' 16");
    static_assert(sizeof(sm.a[0]) >= BT * BN);
    __syncthreads();
    float(*row_max)[4] = sm.as[0];  // [BT][WN]: each warp's 16-column maxima of each row
    float m[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      m[h] = fmaxf(fmaxf(fabsf(sum[0][2 * h]), fabsf(sum[0][2 * h + 1])),
                   fmaxf(fabsf(sum[1][2 * h]), fabsf(sum[1][2 * h + 1])));
      m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], 1));
      m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], 2));
    }
    if (t == 0) {
      row_max[wm * 16 + g][wn] = m[0];
      row_max[wm * 16 + g + 8][wn] = m[1];
    }
    __syncthreads();
    const unsigned sm_q = saddr(sm.a[0]);
    const int gw = wn & ~1, col_g = i0 + gw * 16;
    if (col_g < p.H) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = r0 + 8 * h;
        if (r >= p.M) continue;
        const int lr = wm * 16 + g + 8 * h;
        const float* rm = row_max[lr];
        const float dg = q8_scale_of(fmaxf(rm[gw], rm[gw + 1]));
        const float rcp_d = (dg > 0.f && dg <= 3.402823466e38f) ? __frcp_rn(dg) : 0.f;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          bool ok = rcp_d > 0.f;
          int i0q = q8_of_rcp(sum[ni][2 * h], rcp_d, ok), i1q = q8_of_rcp(sum[ni][2 * h + 1], rcp_d, ok);
          if (!ok) i0q = q8_of(sum[ni][2 * h], dg), i1q = q8_of(sum[ni][2 * h + 1], dg);
          const uint16_t pack = uint16_t(uint8_t(int8_t(i0q)) | (uint32_t(uint8_t(int8_t(i1q))) << 8));
          const unsigned addr = sm_q + unsigned(lr * BN + wn * 16 + ni * 8 + 2 * t);
          asm volatile("st.shared.u16 [%0], %1;" ::"r"(addr), "h"(pack) : "memory");
        }
        if (wn == gw && t == 0) p.q8_scale_out[size_t(r) * (p.H >> 5) + (col_g >> 5)] = dg;
      }
    }
    __syncthreads();
    const int etid = int(threadIdx.x);
    if (etid < 256) {
      const int lr = etid >> 2, c4 = etid & 3;
      const int r = int(blockIdx.y) * BT + lr, col = int(blockIdx.x) * BN + (c4 << 4);
      if (r < p.M && col < p.H) {
        uint4 v;
        const unsigned addr = sm_q + unsigned(lr * BN + (c4 << 4));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(addr));
        *reinterpret_cast<uint4*>(p.q8_out + size_t(r) * p.H + col) = v;
      }
    }
  }
}

// ---- Wave 12B: per-row INT8 K = 256 HC mix (gemm_i8_row_tma_hc_mix_wide16) ----
// A Q8_0 row (8 blocks of 32 values, one block scale each) is repacked in one pass to a single per-row scale d = m / 127
// (m the row's largest dequantized magnitude) and int8 codes round(code * block_scale / d).  The 64 x 64 tile then
// accumulates exact int32 dot products with eight k = 32 MMAs per stream and multiplies float(sum) * d_a * d_w once in
// the epilogue, before the same bf16-stream mix term, STAGE_Q8 staging and dead-x skip as k_gemm_q8_0_tma_hc_mix.
template <bool F16_SCALE>
__global__ void __launch_bounds__(256) k_q8_row_i8_repack(const void* __restrict__ codes,
                                                          const void* __restrict__ scales, int rows,
                                                          int8_t* __restrict__ out_codes,
                                                          float* __restrict__ out_scale) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row = int(blockIdx.x) * 8 + warp;
  if (row >= rows) return;
  const int blk = lane >> 2;  // each lane's 8 bytes lie in one block of 32 values
  const uint2 c = *reinterpret_cast<const uint2*>(static_cast<const int8_t*>(codes) + size_t(row) * 256 + lane * 8);
  float s;
  if constexpr (F16_SCALE)
    s = __half2float(__ushort_as_half(static_cast<const uint16_t*>(scales)[size_t(row) * 8 + blk]));
  else
    s = static_cast<const float*>(scales)[size_t(row) * 8 + blk];
  int v[8];
  v[0] = int(int8_t(uint8_t(c.x))), v[1] = int(int8_t(uint8_t(c.x >> 8)));
  v[2] = int(int8_t(uint8_t(c.x >> 16))), v[3] = int(int8_t(uint8_t(c.x >> 24)));
  v[4] = int(int8_t(uint8_t(c.y))), v[5] = int(int8_t(uint8_t(c.y >> 8)));
  v[6] = int(int8_t(uint8_t(c.y >> 16))), v[7] = int(int8_t(uint8_t(c.y >> 24)));
  int amax = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int a = v[i] < 0 ? -v[i] : v[i];
    amax = max(amax, a);
  }
  float m = fabsf(s) * float(amax);
#pragma unroll
  for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
  const bool live = (m > 0.f) && (m <= 3.402823466e38f) && isfinite(s);
  const float d0 = live ? q8_scale_of(m) : 0.f;
  const bool ok = live && d0 > 0.f && isfinite(d0);
  const float d = ok ? d0 : 0.f;
  const float ratio = ok ? s / d : 0.f;
  uint32_t lo = 0, hi = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int q = max(-127, min(127, __float2int_rn(float(v[i]) * ratio)));
    lo |= uint32_t(uint8_t(int8_t(q))) << (8 * i);
  }
#pragma unroll
  for (int i = 4; i < 8; ++i) {
    const int q = max(-127, min(127, __float2int_rn(float(v[i]) * ratio)));
    hi |= uint32_t(uint8_t(int8_t(q))) << (8 * (i - 4));
  }
  *reinterpret_cast<uint2*>(out_codes + size_t(row) * 256 + lane * 8) = make_uint2(lo, hi);
  if (lane == 0) out_scale[row] = d;
}

struct HcI8MixParams {
  TmaMap a, w;             // per-row INT8 codes [M][256] and [streams H][256], boxes of 64 rows x 128 bytes
  const float* a_scale;    // [M]
  const float* w_scale;    // [streams H]
  const bf16* wide16;      // [M][streams][H] in bf16
  const float* norm_w;     // [streams][H]
  const float* inv_rms;    // [M][streams]
  float* x;                // [M][H] (may be null with STAGE_Q8: the next block reads only q8_out)
  int8_t* q8_out;          // STAGE_Q8: k_stage_q8's bits [M][H], disjoint from tmp_a / tmp_as (the launcher)
  float* q8_scale_out;     // [M][H / 32]
  float norm_offset;
  int M, streams, H;
};

struct I8MixSmem {
  uint8_t a[2][64 * kBK];  // A's two K tiles, kept across all streams
  uint8_t w[2][64 * kBK];  // W's ping-pong K tiles per stream
  unsigned long long full[2], empty[2];
};
constexpr size_t kI8MixSmemBytes = sizeof(I8MixSmem) + 1024;

// A CTA computes a 64 x 64 tile of x: 16 warps (WM = 4, WN = 4, NI = 2, 2 CTAs/SM = 32 warps/SM, <= 64 regs/thread,
// 0 spills).  K is always 256 (two 128-byte TMA stages, four k = 32 blocks a stage); A's stages stay resident while W's
// stages ping-pong from stream to stream, with no scale cp.async and no I2F/FMA inside the K loop.  The wide16 / inv_rms
// prefetch, streaming hints, mix term, STAGE_Q8 staging and dead-x skip are those of k_gemm_q8_0_tma_hc_mix.
template <bool STAGE_Q8>
__global__ void __launch_bounds__(512, 2) k_gemm_i8_row_tma_hc_mix(const __grid_constant__ HcI8MixParams p) {
  constexpr int BT = 64, BN = 64, WM = 4, WN = 4, STAGES = 2, NI = 2;
  constexpr int kWarps = WM * WN;
  static_assert(BT == 16 * WM && BN == 8 * NI * WN && (NI % 2) == 0);
  using Smem = I8MixSmem;
  extern __shared__ unsigned char raw[];
  // Keep shared-space address provenance on sm so fragment reads stay 32-bit shared loads.
  const unsigned raw_off = (1024u - (saddr(raw) & 1023u)) & 1023u;
  Smem& sm = *reinterpret_cast<Smem*>(raw + raw_off);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int i0 = blockIdx.x * BN, t0 = blockIdx.y * BT;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mb_init(&sm.full[s], 1);
      mb_init(&sm.empty[s], kWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_trigger();
  pdl_wait();

  auto issue_stage = [&](int s, int c, int kt, bool with_a, bool wait_empty, unsigned empty_phase) {
    if (tid == 0) {
      if (wait_empty) mb_wait(&sm.empty[s], empty_phase);
      mb_expect_tx(&sm.full[s], with_a ? unsigned(BT + BN) * kBK : unsigned(BN) * kBK);
      if (with_a) tma_2d(sm.a[s], &p.a, kt * kBK, t0, &sm.full[s]);
      tma_2d(sm.w[s], &p.w, kt * kBK, c * p.H + i0, &sm.full[s]);
    }
  };
  issue_stage(0, 0, 0, true, false, 0);
  issue_stage(1, 0, 1, true, false, 0);

  const int wm = warp / WN, wn = warp % WN, g = lane >> 2, t = lane & 3;
  int cacc[NI][4];
  float sum[NI][4];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      cacc[ni][e] = 0;
      sum[ni][e] = 0.f;
    }

  const int a_row = wm * 16 + (lane & 15), ha = lane >> 4, x7 = lane & 7;
  const int b_row0 = wn * (8 * NI) + (lane & 7) + ((lane >> 4) << 3), hb = (lane >> 3) & 1;
  // A's row scales are constant across streams; plain loads after pdl_wait (tmp_as is the repack kernel's output).
  float da[2];
  {
    const int r = t0 + wm * 16 + g;
    da[0] = r < p.M ? p.a_scale[r] : 0.f;
    da[1] = r + 8 < p.M ? p.a_scale[r + 8] : 0.f;
  }

  auto mma_stage = [&](int s) {
#pragma unroll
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
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) mma_s8_acc(cacc[ni], af, bf[ni][0], bf[ni][1]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) mb_arrive(&sm.empty[s]);
  };

  auto prefetch_stream = [&](int c, uint32_t (&wp)[2][NI], float (&inv)[2], float (&dw)[NI][2]) {
    const uint64_t pol = l2_evict_first_policy();
    const int r0 = t0 + wm * 16 + g, col0 = i0 + wn * (8 * NI) + 2 * t;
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
          wp[h][ni] = ld_stream_b32(row_ptr + col, pol);
          continue;
        }
        if (col >= p.H) continue;
        const bf16* ptr = row_ptr + col;
        const bool pair = col + 1 < p.H;
        if (pair && (reinterpret_cast<uintptr_t>(ptr) & 3) == 0) {
          wp[h][ni] = ld_stream_b32(ptr, pol);
        } else {
          const uint32_t lo = ld_stream_b16(ptr, pol);
          const uint32_t hi = pair ? ld_stream_b16(ptr + 1, pol) : 0u;
          wp[h][ni] = lo | (hi << 16);
        }
      }
    }
    const bool fast_w = (i0 + BN <= p.H) && ((p.H & 1) == 0);
    if (fast_w) {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const float2 v = *reinterpret_cast<const float2*>(p.w_scale + size_t(c) * p.H + col0 + ni * 8);
        dw[ni][0] = v.x, dw[ni][1] = v.y;
      }
    } else {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int col = col0 + ni * 8;
        if (col >= p.H) {
          dw[ni][0] = 0.f, dw[ni][1] = 0.f;
          continue;
        }
        const float* ptr = p.w_scale + size_t(c) * p.H + col;
        dw[ni][0] = ptr[0];
        dw[ni][1] = col + 1 < p.H ? ptr[1] : 0.f;
      }
    }
  };

  auto epilogue_stream = [&](int c, const uint32_t (&wp)[2][NI], const float (&inv)[2],
                             const float (&dw)[NI][2]) {
    const int r0 = t0 + wm * 16 + g, col0 = i0 + wn * (8 * NI) + 2 * t;
    const bool fast = (t0 + BT <= p.M) && (i0 + BN <= p.H) && ((p.H & 1) == 0) &&
                      ((reinterpret_cast<uintptr_t>(p.norm_w) & 7) == 0);
    auto unpack = [](uint32_t v, float& x, float& y) {
      x = __uint_as_float(v << 16);
      y = __uint_as_float(v & 0xffff0000u);
    };
    if (fast) {
      const float* nw_row = p.norm_w + size_t(c) * p.H + col0;
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const float2 gv = __ldg(reinterpret_cast<const float2*>(nw_row + ni * 8));
        const float s0 = p.norm_offset + gv.x, s1 = p.norm_offset + gv.y;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float wx, wy;
          unpack(wp[h][ni], wx, wy);
          const float n0 = __fmul_rn(wx * inv[h], s0);
          const float n1 = __fmul_rn(wy * inv[h], s1);
          const float g0 = float(cacc[ni][2 * h]) * da[h] * dw[ni][0];
          const float g1 = float(cacc[ni][2 * h + 1]) * da[h] * dw[ni][1];
          sum[ni][2 * h] += hc_mix_term_fast(n0, g0);
          sum[ni][2 * h + 1] += hc_mix_term_fast(n1, g1);
        }
      }
    } else {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int col = col0 + ni * 8;
        if (col >= p.H) continue;
        const bool pair = col + 1 < p.H;
        const float* ptr = p.norm_w + size_t(c) * p.H + col;
        float s0, s1 = 0.f;
        if (pair && (reinterpret_cast<uintptr_t>(ptr) & 7) == 0) {
          const float2 gv = __ldg(reinterpret_cast<const float2*>(ptr));
          s0 = p.norm_offset + gv.x;
          s1 = p.norm_offset + gv.y;
        } else {
          s0 = p.norm_offset + __ldg(ptr);
          if (pair) s1 = p.norm_offset + __ldg(ptr + 1);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (r0 + 8 * h >= p.M) continue;
          float wx, wy;
          unpack(wp[h][ni], wx, wy);
          const float n0 = __fmul_rn(wx * inv[h], s0);
          const float g0 = float(cacc[ni][2 * h]) * da[h] * dw[ni][0];
          sum[ni][2 * h] += hc_mix_term_fast(n0, g0);
          if (pair) {
            const float n1 = __fmul_rn(wy * inv[h], s1);
            const float g1 = float(cacc[ni][2 * h + 1]) * da[h] * dw[ni][1];
            sum[ni][2 * h + 1] += hc_mix_term_fast(n1, g1);
          }
        }
      }
    }
  };

  for (int c = 0; c < p.streams; ++c) {
    uint32_t wp[2][NI];
    float inv[2], dw[NI][2];
    prefetch_stream(c, wp, inv, dw);
#pragma unroll 1
    for (int kt = 0; kt < 2; ++kt) {
      const bool do_issue = (kt == 0) ? (c > 0) : (c + 1 < p.streams);
      if (do_issue) issue_stage(kt ^ 1, c + kt, kt ^ 1, false, true, unsigned(c - 1 + kt) & 1u);
      mb_wait(&sm.full[kt], unsigned(c) & 1u);
      mma_stage(kt);
    }
    epilogue_stream(c, wp, inv, dw);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) cacc[ni][e] = 0;
  }

  int r0 = t0 + wm * 16 + g, col0 = i0 + wn * (8 * NI) + 2 * t;
  asm volatile("" : "+r"(r0), "+r"(col0));
  // x's values, kept in sum (STAGE_Q8 stages them below; x may be null when the next block reads only q8_out).
#pragma unroll
  for (int ni = 0; ni < NI; ++ni)
#pragma unroll
    for (int e = 0; e < 4; ++e) sum[ni][e] = sum[ni][e] / p.streams;
  if (!STAGE_Q8 || p.x) {
    const bool fast_out = (t0 + BT <= p.M) && (i0 + BN <= p.H) && ((p.H & 1) == 0) &&
                          ((reinterpret_cast<uintptr_t>(p.x) & 7) == 0);
    if (fast_out) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float* row_dst = p.x + size_t(r0 + 8 * h) * p.H + col0;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          *reinterpret_cast<float2*>(row_dst + ni * 8) = make_float2(sum[ni][2 * h], sum[ni][2 * h + 1]);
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
          const float v0 = sum[ni][2 * h], v1 = sum[ni][2 * h + 1];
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
  if constexpr (STAGE_Q8) {
    // Same staging as k_gemm_q8_0_tma_hc_mix: a group of 32 columns is two warps' 16, maxima shared through 1 KiB of
    // sm.w[0] (free once every warp's MMAs are done), bytes staged in sm.a[0] and drained as coalesced uint4 stores.
    static_assert(WN == 4 && NI == 2, "a group of 32 columns: two warps' 16");
    static_assert(sizeof(sm.a[0]) >= BT * BN);
    __syncthreads();
    float(*row_max)[4] = reinterpret_cast<float(*)[4]>(sm.w[0]);  // [BT][WN]
    float m[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      m[h] = fmaxf(fmaxf(fabsf(sum[0][2 * h]), fabsf(sum[0][2 * h + 1])),
                   fmaxf(fabsf(sum[1][2 * h]), fabsf(sum[1][2 * h + 1])));
      m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], 1));
      m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], 2));
    }
    if (t == 0) {
      row_max[wm * 16 + g][wn] = m[0];
      row_max[wm * 16 + g + 8][wn] = m[1];
    }
    __syncthreads();
    const unsigned sm_q = saddr(sm.a[0]);
    const int gw = wn & ~1, col_g = i0 + gw * 16;
    if (col_g < p.H) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = r0 + 8 * h;
        if (r >= p.M) continue;
        const int lr = wm * 16 + g + 8 * h;
        const float* rm = row_max[lr];
        const float dg = q8_scale_of(fmaxf(rm[gw], rm[gw + 1]));
        const float rcp_d = (dg > 0.f && dg <= 3.402823466e38f) ? __frcp_rn(dg) : 0.f;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          bool ok = rcp_d > 0.f;
          int i0q = q8_of_rcp(sum[ni][2 * h], rcp_d, ok), i1q = q8_of_rcp(sum[ni][2 * h + 1], rcp_d, ok);
          if (!ok) i0q = q8_of(sum[ni][2 * h], dg), i1q = q8_of(sum[ni][2 * h + 1], dg);
          const uint16_t pack = uint16_t(uint8_t(int8_t(i0q)) | (uint32_t(uint8_t(int8_t(i1q))) << 8));
          const unsigned addr = sm_q + unsigned(lr * BN + wn * 16 + ni * 8 + 2 * t);
          asm volatile("st.shared.u16 [%0], %1;" ::"r"(addr), "h"(pack) : "memory");
        }
        if (wn == gw && t == 0) p.q8_scale_out[size_t(r) * (p.H >> 5) + (col_g >> 5)] = dg;
      }
    }
    __syncthreads();
    const int etid = int(threadIdx.x);
    if (etid < 256) {
      const int lr = etid >> 2, c4 = etid & 3;
      const int r = int(blockIdx.y) * BT + lr, col = int(blockIdx.x) * BN + (c4 << 4);
      if (r < p.M && col < p.H) {
        uint4 v;
        const unsigned addr = sm_q + unsigned(lr * BN + (c4 << 4));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(addr));
        *reinterpret_cast<uint4*>(p.q8_out + size_t(r) * p.H + col) = v;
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
                              has(k_gemm_q8_0_tma_hc_mix<false, false, false>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, false, true>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, true, false>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, true, true>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, false, true, true>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, true, true, true>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, false, true, true, true>) &&
                              has(k_gemm_q8_0_tma_hc_mix<false, true, true, true, true>) &&
                              has(k_gemm_i8_row_tma_hc_mix<false>) &&
                              has(k_gemm_i8_row_tma_hc_mix<true>)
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
                              set(k_gemm_q8_0_tma_hc_mix<false, false, false>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, false, true>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, true, false>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, true, true>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, false, true, true>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, true, true, true>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, false, true, true, true>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_q8_0_tma_hc_mix<false, true, true, true, true>, kSmemBytes<64, 64, 2>) &&
                              set(k_gemm_i8_row_tma_hc_mix<false>, kI8MixSmemBytes) &&
                              set(k_gemm_i8_row_tma_hc_mix<true>, kI8MixSmemBytes)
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
  // Choose the wide tile (128 x 128 for one run, 128 x 64 x 3-stage for RUNS; 1 CTA/SM) unless its waves leave enough
  // SMs idle that the 64 x 64 tile (2 CTAs/SM) finishes sooner.  Estimated time in units of a 64 x 64 tile's stage:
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
  if (!map_codes(&p.a, A, K, M) || !map_codes(&p.w, W, K, N)) return false;
  p.a_scale = a_scale, p.w_scale = w_scale, p.y = y, p.y16 = y16;
  p.ldy = ldy, p.M = M, p.N = N, p.K = K, p.runs = runs, p.accumulate = int(accumulate);
  if (large) {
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
                                 float* x, int M, int streams, int H, int K, int runs, cudaStream_t st, int8_t* q8_out,
                                 float* q8_scale_out) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  const int64_t N = int64_t(streams) * H;
  if (M < 1 || streams < 1 || H < 1 || K < kWindowK || K % kWindowK || runs < 1 || runs > K / kWindowK ||
      (!x && !q8_out) || !wide16 || !norm_w || !inv_rms || N + 64 > INT32_MAX || (M + 63) / 64 > 65535 || !al16(A) ||
      !al16(W) || !al16(a_scale) || (reinterpret_cast<uintptr_t>(w_scale) & 7) || !gemm_q8_0_tma_supported())
    return false;
  // x staged in 8 bits: the one-run kernels (16 warps), whole groups of 32, and outputs no CTA reads as A or its
  // scales while another writes them (disjoint byte ranges).
  const bool stage = q8_out != nullptr;
  if (stage) {
    const auto disjoint = [](const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
      const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
      return pa + a_bytes <= pb || pb + b_bytes <= pa;
    };
    const size_t codes = size_t(M) * size_t(H), a_codes = size_t(M) * size_t(K);
    if (!q8_scale_out || H % 32 || (K != 2 * kBK && runs > 1) || !al16(q8_out) ||
        (reinterpret_cast<uintptr_t>(q8_scale_out) & 3) || !disjoint(q8_out, codes, A, a_codes) ||
        !disjoint(q8_scale_out, codes / 32 * sizeof(float), a_scale, a_codes / 32 * sizeof(float)) ||
        !disjoint(q8_out, codes, a_scale, a_codes / 32 * sizeof(float)) ||
        !disjoint(q8_scale_out, codes / 32 * sizeof(float), A, a_codes))
      return false;
  }
  HcMixParams p{};
  if (!map_codes(&p.a, A, K, M) || !map_codes(&p.w, W, K, int(N))) return false;
  p.a_scale = a_scale, p.w_scale = w_scale, p.wide16 = wide16, p.norm_w = norm_w, p.inv_rms = inv_rms;
  p.x = x, p.norm_offset = norm_offset;
  p.q8_out = q8_out, p.q8_scale_out = q8_scale_out;
  p.M = M, p.streams = streams, p.H = H, p.K = K, p.runs = runs;
  const dim3 grid((H + 63) / 64, (M + 63) / 64);
  constexpr size_t smem = kSmemBytes<64, 64, 2>;
  if (K == 2 * kBK) {  // one window
    if (stage) k_gemm_q8_0_tma_hc_mix<false, true, true, true, true><<<grid, 512, smem, st>>>(p);
    else k_gemm_q8_0_tma_hc_mix<false, true, true, true><<<grid, 512, smem, st>>>(p);
  } else if (runs > 1) {
    k_gemm_q8_0_tma_hc_mix<true, false, true, true><<<grid, 256, smem, st>>>(p);
  } else if (stage) {
    k_gemm_q8_0_tma_hc_mix<false, false, true, true, true><<<grid, 512, smem, st>>>(p);
  } else {
    k_gemm_q8_0_tma_hc_mix<false, false, true, true><<<grid, 512, smem, st>>>(p);
  }
  return true;
}

// Wave 12B/13C: K = 256 per-row INT8 HC mix.  Repacks W (binary16 block scales) and, when A_q8 is non-null, A (float32
// block scales) in one pass each into tmp_w / tmp_ws and tmp_a / tmp_as, then launches the 64 x 64 TMA kernel.  When
// A_q8 and a_scale are both null, tmp_a / tmp_as already hold per-row INT8 A and row scales (from
// gemm_i8_row_tma_hc_down_split), skipping the A repack.  STAGE_Q8 instances handle both writing x and skipping dead x
// when only q8_out is read by the next block.
bool gemm_i8_row_tma_hc_mix_wide16(const int8_t* A_q8, const float* a_scale, const uint8_t* W_q8,
                                   const uint16_t* w_scale, const bf16* wide16, const float* norm_w,
                                   float norm_offset, const float* inv_rms, float* x, int M, int streams, int H,
                                   int K, int8_t* tmp_a, float* tmp_as, int8_t* tmp_w, float* tmp_ws,
                                   cudaStream_t st, int8_t* q8_out, float* q8_scale_out) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  const int64_t N = int64_t(streams) * H;
  const bool repack_a = A_q8 != nullptr;
  if (K != 256 || M < 1 || streams < 1 || H < 1 || (!x && !q8_out) ||
      (repack_a ? (!a_scale || !al16(A_q8) || !al16(a_scale)) : (a_scale != nullptr)) || !W_q8 || !w_scale ||
      !wide16 || !norm_w || !inv_rms || !tmp_a || !tmp_as || !tmp_w || !tmp_ws || N + 64 > INT32_MAX ||
      (M + 63) / 64 > 65535 || !al16(W_q8) || (reinterpret_cast<uintptr_t>(w_scale) & 7) || !al16(tmp_a) ||
      !al16(tmp_as) || !al16(tmp_w) || !al16(tmp_ws) || !gemm_q8_0_tma_supported())
    return false;
  // x staged in 8 bits: whole groups of 32, and outputs disjoint from the per-row A codes / scales the kernel reads
  // while other CTAs write them (tmp_a / tmp_as, not the original Q8_0 inputs the repack already consumed).
  const bool stage = q8_out != nullptr;
  if (stage) {
    const auto disjoint = [](const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
      const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
      return pa + a_bytes <= pb || pb + b_bytes <= pa;
    };
    const size_t codes = size_t(M) * size_t(H), a_codes = size_t(M) * size_t(K);
    const size_t a_sc_bytes = size_t(M) * sizeof(float);
    if (!q8_scale_out || H % 32 || !al16(q8_out) || (reinterpret_cast<uintptr_t>(q8_scale_out) & 3) ||
        !disjoint(q8_out, codes, tmp_a, a_codes) ||
        !disjoint(q8_scale_out, codes / 32 * sizeof(float), tmp_as, a_sc_bytes) ||
        !disjoint(q8_out, codes, tmp_as, a_sc_bytes) ||
        !disjoint(q8_scale_out, codes / 32 * sizeof(float), tmp_a, a_codes))
      return false;
  }
  HcI8MixParams p{};
  if (!map_codes(&p.a, tmp_a, K, M) || !map_codes(&p.w, tmp_w, K, int(N))) return false;
  p.a_scale = tmp_as, p.w_scale = tmp_ws, p.wide16 = wide16, p.norm_w = norm_w, p.inv_rms = inv_rms;
  p.x = x, p.q8_out = q8_out, p.q8_scale_out = q8_scale_out, p.norm_offset = norm_offset;
  p.M = M, p.streams = streams, p.H = H;
  const int rw = int(N);
  if (repack_a) k_q8_row_i8_repack<false><<<unsigned((M + 7) / 8), 256, 0, st>>>(A_q8, a_scale, M, tmp_a, tmp_as);
  k_q8_row_i8_repack<true><<<unsigned((rw + 7) / 8), 256, 0, st>>>(W_q8, w_scale, rw, tmp_w, tmp_ws);
  const dim3 grid((H + 63) / 64, (M + 63) / 64);
  constexpr size_t smem = kI8MixSmemBytes;
  if (stage)
    k_gemm_i8_row_tma_hc_mix<true><<<grid, 512, smem, st>>>(p);
  else
    k_gemm_i8_row_tma_hc_mix<false><<<grid, 512, smem, st>>>(p);
  return true;
}
}  // namespace flyx::cuda
