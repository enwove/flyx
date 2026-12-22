// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NVFP4 weights' 1..16-row GEMM on wide tiles with TMA loads (sm_120a; gemm_fp4_tma): y [rows][ldy] (=|+=) X W^T with
// the bits of k_gemm_skinny_fp4 of the same K partition (spans of 128 values, the configuration's chunks), for every
// row count, every tile and either schedule.
//
// k_gemm_skinny_fp4 feeds its MMAs 16 rows (the A operand: rows past the call's are zeros) against 8 weight rows, one
// m16n8k16 for each 72 bytes of weights, and every warp reads its rows from L1.  At decode's 1..8 rows the tensor
// cores then do 16 times the work the rows need and set the pace (GeForce Blackwell: about 4.5 bytes of weights a
// clock an SM), and at 9..16 rows a power-capped card clocks down under them.  Here the weights are the A operand (16
// weight rows of a tile) and the rows the B operand (8 of them, NA = 2 tiles of 8 for 9..16 rows), so 1..8 rows take
// half the MMAs; the MMA's D = A B + C is the same 16 products and C for every output whichever operand holds the
// rows, and each lane holds the same K positions as there, so the sums are the same (op_test_gemm checks it bit for
// bit against the plain kernel).  A block's tile of BN weight rows reads the rows from shared memory once a stage.
//
// One producer warp (lane 0) issues the TMA copies of a stage (256 values of K, from a multiple of 256): the tile's
// codes (BN rows x 128 bytes, 128-byte swizzle), its e4m3 scales (BN x 16 bytes) and the rows' high parts (four boxes
// of 8 NA rows x 64 values, 128-byte swizzle; rows past the call's read as zeros) into a ring of STAGES full / empty
// mbarriers (the warp-specialized ring of gemm_w4a4.cu's and gemm_q8_tma.cu's TMA kernels, docs/prior-art.md); its
// first STAGES stages' weights before pdl_wait (no kernel writes them), every stage's rows after it.  CW
// consumer warps take BN / CW weight rows each: TILES = BN / CW / 16 MMA tiles of 16 (1, 2 or 4) against one read
// of the rows' B fragments from shared memory a span.  Those reads are most of a warp's shared-memory traffic: at
// 9..16 rows 8 of the 10 128-bit reads a lane makes a span for one tile (its weights' codes the other 2), so two
// tiles take 12 such reads rather than 20 and four 16 rather than 40.  Each tile's accumulators take their MMAs in
// the order one tile's do (a tile's products and sums are its own), so TILES changes no bit.  A chunk's spans are
// added from zero in order, its k16 steps in the plain kernel's order; then the chunks in order onto 0, the row
// scale, and y (k_gemm_skinny_fp4's store, skinny_store: y + v * RS as one fma when it adds, __fmaf_rn there too).
//
// Persistent blocks (as many as are resident) walk units of (tile, chunk), tiles first.  whole: each block whole
// tiles, its totals in registers, so a GEMM of fewer tiles than SMs leaves SMs idle (Muse Glimmer's down projection,
// 6656 columns: 104 tiles of 64 on an RTX 5090's 170 SMs) and its consumer warps are N / 16 whatever the tile.  split
// (Fp4Config::split, with the scratch's fp4_parts and round_count): each block an even share of the units (1664 of
// them there at 16 chunks: 9 or 10 a block, every SM busy), its run of a tile's chunks [c_a, c_b) handled as a whole
// tile handles them where c_a == 0 (added in order from zero in registers: the tile's prefix), each other chunk's sums
// left in its slot of fp4_parts (a warp's accumulators as its lanes hold them, 512 contiguous bytes a store), the
// prefix's sum so far in the slot of its last chunk.  The warp whose chunks bring its tile's count to the chunks
// (round_count: chunks added, and the prefix's end above kPrefixShift; back to zero for the next launch) adds the
// tile up: the prefix's sum, then each later chunk's in order, as one block adds a whole tile's.  Neither schedule
// changes a bit.
//
// GLU (gemm_fp4_tma_glu: an MLP's gate|up weights W [2 I, K], out [rows][I] = bf16(act(gate) up), whole tiles): tile
// T's BN shared-memory rows are gates T BN / 2 .. + BN / 2 - 1 (rows 0 .. BN / 2 - 1, from one TMA box of BN / 2 rows)
// and the ups I rows on (rows BN / 2 .., a second box; past W's 2 I rows zeros), a stage's bytes as before.  A
// consumer warp's MMA tile i takes gate rows w = BN / 2 / CW w' + 8 i + g as its A rows g and their ups w + BN / 2 as
// rows g + 8 (both w & 7 == g), so a lane's D elements e and e + 2 are gate and up of one output and row, and the
// epilogue is registers alone: each times its row scale as the direct store's product, then swiglu_split's
// activation (eval_glu_act) and bf16 rounding.  A weight row's loads, K positions, MMAs and sums are its own wherever
// its tile puts it, so g and u are gemm_fp4_tma's (and the plain kernel's) bits.
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/sm120a_probe.h"
#include "backends/cuda/kernels/launchers/gemm.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {
namespace {

constexpr int kSpan = 128;              // values of K a lane group's step: lane t holds 32 of them (the plain kernel's)
constexpr int kStageK = 256;            // values of K a stage: 16 bytes of scales a weight row, TMA's least box
constexpr int kSpansAStage = kStageK / kSpan;

struct alignas(64) TmaMap {
  unsigned long long w[16];
};
static_assert(sizeof(TmaMap) == sizeof(CUtensorMap), "a map argument is the driver's map");

// split: a tile's warp's count (Params::count) holds the chunks added so far below kPrefixShift and the end of the
// tile's prefix (the chunks one block adds from zero) above it.
constexpr int kPrefixShift = 16, kChunkMask = (1 << kPrefixShift) - 1;

struct Params {
  TmaMap q, s, x;     // codes [N][K/2], scales [N][K/16], the rows' high parts [rows][K] (bf16)
  const float* rs;    // [N]
  float* y;
  float4* parts;      // split: the chunk sums [chunks][tiles][CW][kTiles x NA][32 lanes] (gemm_fp4_tma_split_floats)
  int* count;         // split: a tile's warp's count [tiles][CW] (kPrefixShift), zero between launches
  int ldy, N, K, rows, chunks, tiles, accumulate, whole;
  bf16* glu;          // GLU: out [rows][glu_I] (the instance's GLU set)
  int glu_I, glu_act, glu_exact;
};

__device__ __forceinline__ unsigned saddr(const void* p) { return unsigned(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(unsigned b, unsigned n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned b, unsigned phase) {
  asm volatile(
      "{\n .reg .pred done;\n wait_%=:\n mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
      " @!done bra wait_%=;\n}\n" ::"r"(b),
      "r"(phase)
      : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(unsigned b, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
}
// A box of `map` at (x, y) into shared memory at dst; its bytes complete a transaction on bar.  x times the element's
// bytes must be a multiple of 16 (a stage's 256 values of K from a multiple of 256 keep every box so).
__device__ __forceinline__ void tma_2d(unsigned dst, const TmaMap* map, int x, int y, unsigned bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          dst),
      "l"(map), "r"(x), "r"(y), "r"(bar)
      : "memory");
}
__device__ __forceinline__ uint4 lds128(unsigned a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds16(unsigned a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}

// A stage's shared memory: the codes (BN rows x 128 bytes) and the rows' values (four boxes of 8 NA rows x 64 values),
// both 128-byte swizzled from 1024-byte boundaries, then the scales (BN x 16 bytes); after the STAGES stages the
// barriers.  A swizzled row r's 16-byte piece c lies at r * 128 + ((c ^ (r & 7)) << 4).
template <int BN, int NA, int STAGES>
struct Layout {
  static constexpr int kCodes = BN * 128, kRowBox = 8 * NA * 128, kRows = 4 * kRowBox, kScales = BN * 16;
  static constexpr unsigned kTx = kCodes + kRows + kScales;
  static constexpr size_t kBytes = size_t(STAGES) * (kCodes + kRows + kScales) + 2 * STAGES * 8 + 1024;
  static_assert(kBytes <= 101376, "a block's shared memory on sm_120a");
  static_assert(BN % 16 == 0 && BN <= 256, "a tile's weight rows: a TMA box's outer size, 256 at most");
};

template <int BN, int CW, int STAGES, int NA, bool GLU>
__global__ void __launch_bounds__(32 * (CW + 1), 1) k_gemm_fp4_tma(const __grid_constant__ Params p) {
  using L = Layout<BN, NA, STAGES>;
  // A consumer warp's weight rows: kTiles MMA tiles of 16, side by side; a lane's fp4 words (8 values each) a span.
  // GLU: kHalf gates and their ups a tile.
  constexpr int kRowsAWarp = BN / CW, kTiles = kRowsAWarp / 16, kWords = kSpan / 32, kHalf = BN / 2;
  static_assert(BN % CW == 0 && (kTiles == 1 || kTiles == 2 || kTiles == 4) && kRowsAWarp == 16 * kTiles,
                "a consumer warp's weight rows: 1, 2 or 4 MMA tiles of 16");
  static_assert(kWords == 4, "a lane's codes a span: one 128-bit read a weight row");
  extern __shared__ unsigned char raw[];
  const unsigned base = (saddr(raw) + 1023u) & ~1023u;
  const unsigned codes0 = base, rows0 = base + STAGES * L::kCodes, scales0 = rows0 + STAGES * L::kRows;
  const unsigned bars = scales0 + STAGES * L::kScales;  // full[s] at bars + 8 s, empty[s] at bars + 8 (STAGES + s)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (STAGES + s), CW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_trigger();

  const int CH = p.chunks, spans = p.K / kSpan;
  // This block's run of units [u_lo, u_hi): unit tile * CH + chunk.
  int u_lo, u_hi;
  {
    const long long G = gridDim.x, b = blockIdx.x;
    if (p.whole) {
      u_lo = int(b * p.tiles / G) * CH;
      u_hi = int((b + 1) * p.tiles / G) * CH;
    } else {
      const long long units = (long long)p.tiles * CH;
      u_lo = int(b * units / G);
      u_hi = int((b + 1) * units / G);
    }
  }
  // fn(stage, tile, k) for each of the block's stages in order (a segment of a tile's chunks [c_a, c_b): its spans'
  // windows of 256 values), until fn returns false.
  auto walk = [&](auto&& fn) {
    int stage = 0;
    for (int u = u_lo; u < u_hi;) {
      const int tile = u / CH, c_a = u - tile * CH, c_b = min(CH, c_a + (u_hi - u));
      const int sp_b = c_b * spans / CH;
      for (int sp = c_a * spans / CH / kSpansAStage * kSpansAStage; sp < sp_b; sp += kSpansAStage, ++stage)
        if (!fn(stage, tile, sp * kSpan)) return;
      u += c_b - c_a;
    }
  };

  if (warp == CW) {  // the producer
    if (lane == 0) {
      auto weights = [&](int slot, int tile, int k) {
        if constexpr (GLU) {  // the tile's gates, then their ups (boxes of kHalf rows; kHalf 128 bytes from 1024)
          const int j0 = tile * kHalf;
          tma_2d(codes0 + slot * L::kCodes, &p.q, k >> 1, j0, bars + 8 * slot);
          tma_2d(codes0 + slot * L::kCodes + kHalf * 128, &p.q, k >> 1, p.glu_I + j0, bars + 8 * slot);
          tma_2d(scales0 + slot * L::kScales, &p.s, k >> 4, j0, bars + 8 * slot);
          tma_2d(scales0 + slot * L::kScales + kHalf * 16, &p.s, k >> 4, p.glu_I + j0, bars + 8 * slot);
        } else {
          tma_2d(codes0 + slot * L::kCodes, &p.q, k >> 1, tile * BN, bars + 8 * slot);
          tma_2d(scales0 + slot * L::kScales, &p.s, k >> 4, tile * BN, bars + 8 * slot);
        }
      };
      walk([&](int stage, int tile, int k) {
        if (stage >= STAGES) return false;
        mb_expect_tx(bars + 8 * stage, L::kTx);
        weights(stage, tile, k);
        return true;
      });
      pdl_wait();  // the rows come from the kernel before
      walk([&](int stage, int tile, int k) {
        const int slot = stage % STAGES;
        if (stage >= STAGES) {
          mb_wait(bars + 8 * (STAGES + slot), ((stage / STAGES) - 1) & 1);
          mb_expect_tx(bars + 8 * slot, L::kTx);
          weights(slot, tile, k);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) tma_2d(rows0 + slot * L::kRows + b * L::kRowBox, &p.x, k + 64 * b, 0, bars + 8 * slot);
        return true;
      });
    }
    return;
  }
  pdl_wait();  // y (adding onto it) and the scratch: kernels before wrote them

  // Consumer warp w: the block's weight rows from wrow0 = kRowsAWarp w, its MMA tile i the 16 from wrow0 + 16 i (lane
  // group g: rows g and g + 8 of it) against NA tiles of 8 rows (lane group g: row 8 a + g); lane t's K positions in
  // a span are the plain kernel's, 32 t .. 32 t + 31.
  const int g = lane >> 2, t = lane & 3, wrow0 = warp * kRowsAWarp;
  // A lane's accumulators: a float4 for each MMA tile and tile of 8 rows (its D elements 0..3).  split: chunk c's of
  // tile `tile` in their slot (part), vector v of every lane 512 contiguous bytes; the tile's warp adds kBatch slots
  // at once (32 floats a lane in flight).
  constexpr int kVecs = kTiles * NA, kBatch = kVecs >= 8 ? 1 : 8 / kVecs;
  auto part = [&](int c, int tile) {
    return p.parts + ((size_t(c) * p.tiles + tile) * CW + warp) * size_t(32 * kVecs) + lane;
  };
  float acc[kTiles][NA][4], tot[kTiles][NA][4];
  int stage = 0;
  for (int u = u_lo; u < u_hi;) {
    const int tile = u / CH, c_a = u - tile * CH, c_b = min(CH, c_a + (u_hi - u));
    const int sp_a = c_a * spans / CH, sp_b = c_b * spans / CH;
    // prefix: the block has the tile's first chunk, so it adds its chunks in order from zero in registers, as a whole
    // tile's are (GLU: whole tiles); whole: it has them all, its sums go onto y.
    const bool prefix = GLU || c_a == 0, whole = GLU || (prefix && c_b == CH);
    const int col0 = tile * BN + wrow0;  // the warp's first output column
#pragma unroll
    for (int i = 0; i < kTiles; ++i)
#pragma unroll
      for (int a = 0; a < NA; ++a)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][a][e] = tot[i][a][e] = 0.f;
    // A chunk's sums: onto the tile's totals (prefix) or into the chunk's slot.
    auto fold = [&](int c) {
#pragma unroll
      for (int i = 0; i < kTiles; ++i)
#pragma unroll
        for (int a = 0; a < NA; ++a) {
          if (prefix) {
#pragma unroll
            for (int e = 0; e < 4; ++e) tot[i][a][e] += acc[i][a][e];
          } else {
            __stcg(part(c, tile) + 32 * (i * NA + a),
                   make_float4(acc[i][a][0], acc[i][a][1], acc[i][a][2], acc[i][a][3]));
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[i][a][e] = 0.f;
        }
    };
    int chunk = c_a, cend = (c_a + 1) * spans / CH;
    for (int sp0 = sp_a / kSpansAStage * kSpansAStage; sp0 < sp_b; sp0 += kSpansAStage, ++stage) {
      const int slot = stage % STAGES;
      mb_wait(bars + 8 * slot, (stage / STAGES) & 1);
      const unsigned cb = codes0 + slot * L::kCodes, sb = scales0 + slot * L::kScales, rb = rows0 + slot * L::kRows;
#pragma unroll
      for (int j = 0; j < kSpansAStage; ++j) {
        const int s = sp0 + j;
        if (s < sp_a) continue;  // a window from a multiple of 256 before the segment's first span
        if (s >= sp_b) break;
        while (s == cend) {
          fold(chunk);
          ++chunk;
          cend = (chunk + 1) * spans / CH;
        }
        // The lane's rows' values j 128 + 32 t + 8 q .. + 7 (row 8 a + g): the B fragments of every tile of the warp.
        uint4 xv[NA][kWords];
#pragma unroll
        for (int a = 0; a < NA; ++a)
#pragma unroll
          for (int q = 0; q < kWords; ++q) {
            const int v = j * kSpan + 32 * t + 8 * q;
            xv[a][q] = lds128(rb + (v >> 6) * L::kRowBox + (8 * a + g) * 128 + ((((v & 63) >> 3) ^ g) << 4));
          }
        // Each tile's weight rows' codes and scales: rows w = wrow0 + 16 i + g and w8 = w + 8 (GLU: gate row
        // wrow0 / 2 + 8 i + g and its up w + kHalf), both w & 7 == g (the swizzle's phase: wrow0, 16 i, 8 i and kHalf
        // are multiples of 8).
        const unsigned off = ((j * 4 + t) ^ g) << 4;
        uint32_t c0[kTiles][kWords], c1[kTiles][kWords], s0[kTiles], s1[kTiles];
#pragma unroll
        for (int i = 0; i < kTiles; ++i) {
          const int w = (GLU ? wrow0 / 2 + 8 * i : wrow0 + 16 * i) + g, w8 = w + (GLU ? kHalf : 8);
          const uint4 q0 = lds128(cb + w * 128 + off), q1 = lds128(cb + w8 * 128 + off);
          c0[i][0] = q0.x, c0[i][1] = q0.y, c0[i][2] = q0.z, c0[i][3] = q0.w;
          c1[i][0] = q1.x, c1[i][1] = q1.y, c1[i][2] = q1.z, c1[i][3] = q1.w;
          s0[i] = lds16(sb + w * 16 + j * 8 + 2 * t), s1[i] = lds16(sb + w8 * 16 + j * 8 + 2 * t);
        }
#pragma unroll
        for (int q = 0; q < kWords; ++q)
#pragma unroll
          for (int i = 0; i < kTiles; ++i) {
            uint32_t w0[4], w1[4];
            fp4x8_to_bf16(c0[i][q], w0);
            fp4x8_to_bf16(c1[i][q], w1);
            const __nv_bfloat162 k0 = e4m3_bf16x2((s0[i] >> (8 * (q >> 1))) & 0xFF);  // one scale per 16 values
            const __nv_bfloat162 k1 = e4m3_bf16x2((s1[i] >> (8 * (q >> 1))) & 0xFF);
#pragma unroll
            for (int e = 0; e < 4; ++e) w0[e] = bf16x2_mul(w0[e], k0), w1[e] = bf16x2_mul(w1[e], k1);
#pragma unroll
            for (int h = 0; h < 2; ++h) {  // the k16 step 2 q + h: values 4 (2 q + h) + {0, 1} and + {2, 3}
              const uint32_t A[4] = {w0[2 * h], w1[2 * h], w0[2 * h + 1], w1[2 * h + 1]};
#pragma unroll
              for (int a = 0; a < NA; ++a) {
                const uint32_t B[2] = {h ? xv[a][q].z : xv[a][q].x, h ? xv[a][q].w : xv[a][q].y};
                mma_bf16(acc[i][a], A, B);  // tile i's k16 steps in one tile's order, whatever the other tiles'
              }
            }
          }
      }
      // This warp's reads of the stage are done: they come before the next TMA's writes into it.
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (STAGES + slot));
    }
    while (chunk < c_b) {
      fold(chunk);
      ++chunk;
    }
    // Tile i's D element e: row 8 a + 2 t + (e & 1), weight row 16 i + g + 8 (e >> 1) of the warp's (GLU: e < 2 gate
    // j = tile kHalf + wrow0 / 2 + 8 i + g, e + 2 its up).  The totals onto y: the row scale as one product, fused into
    // the add onto y (skinny_store's).
    auto store_y = [&] {
#pragma unroll
      for (int i = 0; i < kTiles; ++i)
#pragma unroll
        for (int a = 0; a < NA; ++a)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int r = 8 * a + 2 * t + (e & 1), col = col0 + 16 * i + g + 8 * (e >> 1);
            if (r < p.rows && col < p.N) {
              float* dst = p.y + size_t(r) * p.ldy + col;
              const float v = tot[i][a][e], k = p.rs[col];
              *dst = p.accumulate ? __fmaf_rn(v, k, *dst) : __fmul_rn(v, k);
            }
          }
    };
    if constexpr (GLU) {
#pragma unroll
      for (int i = 0; i < kTiles; ++i) {
        const int j = tile * kHalf + wrow0 / 2 + 8 * i + g;
#pragma unroll
        for (int a = 0; a < NA; ++a)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int r = 8 * a + 2 * t + e;
            if (r < p.rows && j < p.glu_I) {
              const float gate = __fmul_rn(tot[i][a][e], p.rs[j]), up = __fmul_rn(tot[i][a][e + 2], p.rs[p.glu_I + j]);
              p.glu[size_t(r) * p.glu_I + j] = __float2bfloat16_rn(eval_glu_act(p.glu_act, p.glu_exact != 0, gate, up));
            }
          }
      }
    } else if (whole) {
      store_y();
    } else {
      // A prefix leaves its sum so far in its last chunk's slot.  The warp whose chunks bring the tile's count to CH
      // (its kTiles tiles: one count a warp, as their chunks are always the same) adds the tile up from there.
      if (prefix) {
#pragma unroll
        for (int i = 0; i < kTiles; ++i)
#pragma unroll
          for (int a = 0; a < NA; ++a)
            __stcg(part(c_b - 1, tile) + 32 * (i * NA + a),
                   make_float4(tot[i][a][0], tot[i][a][1], tot[i][a][2], tot[i][a][3]));
      }
      __threadfence();
      __syncwarp();
      int from = 0;  // the warp adds the tile up: the prefix's end, the first chunk after it (at least 1)
      if (lane == 0) {
        int* cnt = p.count + tile * CW + warp;
        const int add = (c_b - c_a) + (prefix ? c_b << kPrefixShift : 0);
        const int now = atomicAdd(cnt, add) + add;
        if ((now & kChunkMask) == CH) {
          from = now >> kPrefixShift;
          *cnt = 0;
        }
      }
      from = __shfl_sync(0xffffffffu, from, 0);
      if (from) {
        __threadfence();
        // The prefix's sum (this block's own where it is the prefix), then each later chunk's in order: the additions
        // one block makes over a whole tile.
        if (!prefix) {
#pragma unroll
          for (int i = 0; i < kTiles; ++i)
#pragma unroll
            for (int a = 0; a < NA; ++a) {
              const float4 v = __ldcg(part(from - 1, tile) + 32 * (i * NA + a));
              tot[i][a][0] = v.x, tot[i][a][1] = v.y, tot[i][a][2] = v.z, tot[i][a][3] = v.w;
            }
        }
        for (int c = from; c < CH; c += kBatch) {
          float4 v[kBatch][kVecs];
#pragma unroll
          for (int b = 0; b < kBatch; ++b)
#pragma unroll
            for (int x = 0; x < kVecs; ++x)
              if (c + b < CH) v[b][x] = __ldcg(part(c + b, tile) + 32 * x);
#pragma unroll
          for (int b = 0; b < kBatch; ++b)
            if (c + b < CH) {
#pragma unroll
              for (int i = 0; i < kTiles; ++i)
#pragma unroll
                for (int a = 0; a < NA; ++a) {
                  const float4 w = v[b][i * NA + a];
                  tot[i][a][0] += w.x, tot[i][a][1] += w.y, tot[i][a][2] += w.z, tot[i][a][3] += w.w;
                }
            }
        }
        store_y();
      }
    }
    u += c_b - c_a;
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
// A 2D map of `outer` rows of `inner` elements (`pitch` bytes apart), boxes of box_outer x box_inner; rows and
// values past the matrix read as zeros.
bool map_2d(TmaMap* m, CUtensorMapDataType type, const void* base, uint64_t inner, uint64_t outer, uint64_t pitch,
            uint32_t box_inner, uint32_t box_outer, CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2) {
  const EncodeFn f = encode_fn();
  if (!f) return false;
  CUtensorMap cm;
  const cuuint64_t dim[2] = {inner, outer}, stride[1] = {pitch};
  const cuuint32_t box[2] = {box_inner, box_outer}, es[2] = {1, 1};
  if (f(&cm, type, 2, const_cast<void*>(base), dim, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return false;
  std::memcpy(m, &cm, sizeof(*m));
  return true;
}

// The instances (BN, CW, STAGES), each for 1..8 rows (NA 1) and 9..16 (NA 2): one MMA tile a consumer warp on a wide
// tile (128 weight rows, 8 consumer warps, 3 stages) and a narrow one (64, 4, 4); two tiles a warp on the wide tile
// (128, 4, 3) and on one of 256 rows (256, 8, 2), four on that one (256, 4, 2): fewer reads of the rows from shared
// memory a weight byte, the same bits.  Shared memory a block (Layout::kBytes, NA 1 / NA 2): 68656 / 80944 bytes
// for (128, *, 3), 54336 / 70720 for (64, 4, 4), 82976 / 91168 for (256, *, 2).  gen_gemm_tables.py's FP4_TMA lists
// the same (gen_gemm_tables_test checks it).
#define FLYX_FP4_TMA_INSTANCES(X) X(128, 8, 3) X(64, 4, 4) X(128, 4, 3) X(256, 8, 2) X(256, 4, 2)

template <int BN, int CW, int STAGES, int NA, bool GLU = false>
constexpr auto kKernel = k_gemm_fp4_tma<BN, CW, STAGES, NA, GLU>;

template <int BN, int CW, int STAGES, int NA, bool GLU>
int resident_ctas() {
  static const int n =
      resident_blocks(kKernel<BN, CW, STAGES, NA, GLU>, 32 * (CW + 1), Layout<BN, NA, STAGES>::kBytes);
  return n;
}

// GLU (glu set: N = 2 I, y unused): boxes of BN / 2 weight rows, BN / 2 outputs a tile, whole tiles a block.
template <int BN, int CW, int STAGES, int NA, bool GLU = false>
bool launch_fp4_tma(const bf16* xh, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y,
                    int ldy, int rows, bool accumulate, int chunks, bool split, const Launch& L, bf16* glu = nullptr,
                    int act = FLYX_MOE_SWIGLU, bool exact = false) {
  constexpr int kBoxRows = GLU ? BN / 2 : BN;
  Params p{};
  if (!map_2d(&p.q, CU_TENSOR_MAP_DATA_TYPE_UINT8, Q, uint64_t(K) / 2, N, uint64_t(K) / 2, 128, kBoxRows,
              CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B) ||
      !map_2d(&p.s, CU_TENSOR_MAP_DATA_TYPE_UINT8, S, uint64_t(K) / 16, N, uint64_t(K) / 16, 16, kBoxRows,
              CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B) ||
      !map_2d(&p.x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, xh, K, rows, uint64_t(K) * 2, 64, 8 * NA,
              CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B))
    return false;
  p.rs = RS, p.y = y;
  p.ldy = ldy, p.N = N, p.K = K, p.rows = rows, p.chunks = chunks;
  p.tiles = GLU ? ceil_div(N / 2, BN / 2) : ceil_div(N, BN);
  p.accumulate = int(accumulate);
  if constexpr (GLU) {
    p.glu = glu, p.glu_I = N / 2, p.glu_act = act, p.glu_exact = int(exact);
    split = false;  // whole tiles: the split schedule's bits, a tile's gates and ups in one block's registers
  }
  // split where the launch's scratch holds the partial sums and the tiles' counters (gemm_fp4_tma_split_floats).
  const Scratch* sc = L.scratch;
  const Fp4Config shape{kSpan, chunks, 0, 0, 0, BN, CW, STAGES, 1, 0};
  const size_t parts = split ? gemm_fp4_tma_split_floats(N, rows, shape) : 0;
  split = parts && sc && sc->fp4_parts && sc->round_count && parts <= sc->fp4_parts_cap &&
          size_t(p.tiles) * CW <= sc->round_count_cap;
  p.whole = !split;
  if (split) p.parts = reinterpret_cast<float4*>(sc->fp4_parts), p.count = sc->round_count;
  const long long units = split ? (long long)p.tiles * chunks : p.tiles;
  const int grid = int(std::min<long long>(units, resident_ctas<BN, CW, STAGES, NA, GLU>()));
  launch_dependent_smem(kKernel<BN, CW, STAGES, NA, GLU>, dim3(grid), dim3(32 * (CW + 1)),
                        Layout<BN, NA, STAGES>::kBytes, L, p);
  return true;
}

constexpr int kMaxDevices = 64;

}  // namespace

bool gemm_fp4_tma_supported() {
  // Per device, as gemm_q8_0_tma_supported: the shared-memory attribute the probe sets is the current device's.
  // 0 not probed yet, 1 no, 2 yes.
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
    // Image i: the instances for NA = i + 1, each given the dynamic shared memory it launches with.
    return gemm_q8_0_tma_probe_ok(
        major, minor, [] { return encode_fn() != nullptr; },
        [](int i) {
          cudaFuncAttributes a{};
          bool ok = true;
#define X(BN, CW, ST) \
  ok = ok && cudaFuncGetAttributes(&a, i == 0 ? kKernel<BN, CW, ST, 1> : kKernel<BN, CW, ST, 2>) == cudaSuccess;
          FLYX_FP4_TMA_INSTANCES(X)
#undef X
          return ok;
        },
        [](int i) {
          bool ok = true;
#define X(BN, CW, ST)                                                                                              \
  ok = ok && (i == 0 ? set_dynamic_smem(kKernel<BN, CW, ST, 1>, Layout<BN, 1, ST>::kBytes)                         \
                     : set_dynamic_smem(kKernel<BN, CW, ST, 2>, Layout<BN, 2, ST>::kBytes));
          FLYX_FP4_TMA_INSTANCES(X)
#undef X
          return ok;
        },
        [] { cudaGetLastError(); });
  }();
  known[dev].store(ok ? 2 : 1, std::memory_order_release);
  return ok;
}

namespace {
// Whether the current device runs the GLU instances (gemm_fp4_tma_supported, and each given the dynamic shared memory
// it launches with), per device as that probe; their own, so a failure here leaves the plain instances running.
bool gemm_fp4_tma_glu_supported() {
  static std::atomic<int8_t> known[kMaxDevices] = {};
  static std::mutex mu;
  if (!gemm_fp4_tma_supported()) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
    cudaGetLastError();
    return false;
  }
  if (const int8_t k = known[dev].load(std::memory_order_acquire)) return k == 2;
  std::lock_guard<std::mutex> lock(mu);
  if (const int8_t k = known[dev].load(std::memory_order_relaxed)) return k == 2;
  bool ok = true;
#define X(BN, CW, ST)                                                                                                \
  ok = ok && set_dynamic_smem(kKernel<BN, CW, ST, 1, true>, Layout<BN, 1, ST>::kBytes) &&                           \
       set_dynamic_smem(kKernel<BN, CW, ST, 2, true>, Layout<BN, 2, ST>::kBytes);
  FLYX_FP4_TMA_INSTANCES(X)
#undef X
  if (!ok) cudaGetLastError();
  known[dev].store(ok ? 2 : 1, std::memory_order_release);
  return ok;
}

bool fp4_tma_takes(const bf16* xh, const uint8_t* Q, const uint8_t* S, int N, int K, int rows, const Fp4Config& c) {
  const auto al16 = [](const void* v) { return (reinterpret_cast<uintptr_t>(v) & 15) == 0; };
  return c.bn && rows >= 1 && rows <= 16 && N >= 1 && c.span == kSpan && c.chunks >= 1 && K % kStageK == 0 &&
         al16(xh) && al16(Q) && al16(S);
}
}  // namespace

bool gemm_fp4_tma(const bf16* xh, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y,
                  int ldy, int rows, bool accumulate, const Fp4Config& c, const Launch& L) {
  if (!fp4_tma_takes(xh, Q, S, N, K, rows, c) || !gemm_fp4_tma_supported()) return false;
#define X(BN, CW, ST)                                                                                               \
  if (c.bn == BN && c.cw == CW && c.stages == ST)                                                                  \
    return rows <= 8 ? launch_fp4_tma<BN, CW, ST, 1>(xh, Q, S, RS, N, K, y, ldy, rows, accumulate, c.chunks,       \
                                                     c.split != 0, L)                                               \
                     : launch_fp4_tma<BN, CW, ST, 2>(xh, Q, S, RS, N, K, y, ldy, rows, accumulate, c.chunks,       \
                                                     c.split != 0, L);
  FLYX_FP4_TMA_INSTANCES(X)
#undef X
  return false;
}

bool gemm_fp4_tma_glu(const bf16* xh, const uint8_t* Q, const uint8_t* S, const float* RS, int I, int K, bf16* out,
                      int rows, int act, bool exact, const Fp4Config& c, const Launch& L) {
  if (I < 1 || !out || !fp4_tma_takes(xh, Q, S, 2 * I, K, rows, c) || !gemm_fp4_tma_glu_supported()) return false;
#define X(BN, CW, ST)                                                                                               \
  if (c.bn == BN && c.cw == CW && c.stages == ST)                                                                  \
    return rows <= 8 ? launch_fp4_tma<BN, CW, ST, 1, true>(xh, Q, S, RS, 2 * I, K, nullptr, 0, rows, false,        \
                                                           c.chunks, false, L, out, act, exact)                     \
                     : launch_fp4_tma<BN, CW, ST, 2, true>(xh, Q, S, RS, 2 * I, K, nullptr, 0, rows, false,        \
                                                           c.chunks, false, L, out, act, exact);
  FLYX_FP4_TMA_INSTANCES(X)
#undef X
  return false;
}

}  // namespace flyx::cuda
