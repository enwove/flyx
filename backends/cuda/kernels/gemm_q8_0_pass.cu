// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill passes of many rows on Q8_0, Q5_0, Q4_0 and IQ4_NL weights with 8-bit inputs: k_gemm_blocks_q8's sums, bit
// for bit, on tiles that keep the tensor cores busier.  Every output takes, for each block of 32 values of K in order,
// the exact integer sum of its 32 products (mma.sync m16n8k32 s8) as fmaf(sum, row scale * weight scale, acc), from
// zero again at each run of K (gemm_blocks_q8_runs: the shape's), each run then added onto y in order (y = [y +] run 0,
// + run 1, ...): what k_gemm_blocks_q8 adds, in its order, whatever its tile, so a row's bits are the same whichever of
// the two kernels a pass takes (numerics.md C and K).  A linear's bias, where the caller gives one, is added onto y
// after the last run in the same epilogue (BIAS, the kernel's instance of its own): y = (... + run n) + b, the float32
// add add_bias makes after the GEMM.
//
// A block: BM rows x BN columns, WM x WN warps of 16 MI rows x 8 NI columns; spans of SU blocks of K in NS stages:
// the rows (int8 [M][K]) and the weights' codes (int8 [N][K]) by cp.async, 16-byte chunks of a row swizzled by its
// row (chunk c at c ^ (r & 7)) so ldmatrix reads them without bank conflicts; the row scales by cp.async and the
// weight scales loaded, converted to float32 and stored, both where a thread reads its own of a block of K together
// (its 2 MI row scales and 2 NI weight scales, in 16-byte loads).  A span's copies go out in three parts while the
// span before it is read, part p between block p's fragment loads and its MMAs (p = 0..2): issued at once after the
// wait for a stage, they fill the load queues ahead of the fragments' loads.  The stages are handed over by mbarriers
// (MBAR, sm_90 on: a thread waits for a stage's copies to land and for its readers to be done with it) or by a barrier
// a span; the launcher takes the mbarriers from sm_90 on, the tests either; the same arithmetic, the same bits.  RTX
// PRO 6000, gpt-oss-20b's QKV (N 5120, K 2880) and O (N 2880, K 4096) projections: at 8192 rows the pass reads L2 at
// about 80% of its throughput, so the tile is the most the registers hold (512 threads, 124 registers; 256 x 128
// spills); the mbarriers 5 to 12% faster than a barrier a span at 4096 to 16384 rows.
//
// The order of the tiles (pass_band; it moves no bit, every tile's sums are its own): the column tiles fastest, a
// tile of rows against every weight before the next, while the weights stay in the L2 from one tile of rows to the
// next; weights the L2 does not hold would come from memory again every 128 rows, so their pass goes by bands, as
// many tiles of rows as the L2 keeps (gemm_blocks_q8_band_tiles) against every column tile, a column tile's rows of
// the band in consecutive blocks: the weights from memory once a band.  The grid says it: x a band's tiles of rows, y
// the column tiles, z the bands.
//
// An MLP's gate|up pass with the activation in the epilogue (GLU, the kernel's instances of its own;
// gemm_q8_0_pass_glu): a tile is BN / 2 columns of gate and the same of up, in 8-column groups that alternate
// (glu_col), so a thread's sums ni (gate) and ni + 1 (up) are one output's.  It writes no gate|up rows: after the
// last span, eval_glu_act of each pair and the rows in 8 bits as swiglu_split leaves a pass's for the down projection
// (a group of 32 columns its largest magnitude / 127 and the codes q8_of gives; two warps' columns, each warp's
// largest through shared memory).  The same sums, the same expression, the same rounding: gemm_q8_0_pass then
// swiglu_split, bit for bit, without their float32 rows written and read (8 I bytes a row each way).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/mbarrier.cuh"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/launchers/gemm.cuh"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/variants/prefill_shapes.h"

namespace flyx::cuda {
namespace {

constexpr int kQ8Window = 256;  // k_gemm_blocks_q8's window: runs start at multiples of it

// B's 16-byte chunks of a column and a span: Q8_0's codes, or Q5_0's / Q4_0's / IQ4_NL's packed blocks (20 / 16 / 16
// bytes each), decoded by the lane that multiplies them.  The packed types' spans are copied whole (K % 128 == 0),
// but in the kernel's PART instances, Q4_0's: a block of 16 bytes is a chunk, so a last span of fewer than SU blocks
// copies its own alone (K in whole blocks; the instance of its own, because the copies' test a span costs the whole
// spans' passes 3 to 5%: RTX 5080, Gemma 4 12B's projections at 128 to 8192 rows).  Q5_0's 80-byte rows are 20 banks
// apart: 8 columns' words of one block and quarter never share a bank; Q4_0's and IQ4_NL's 64-byte rows swizzle chunk
// c to c ^ (r & 3) ^ ((r >> 2) & 1), spreading all 8 columns x 4 word lanes across all 32 banks with zero conflicts.
template <class F, int SU>
constexpr int kPassChunks = std::is_same_v<F, FQ8_0> ? SU * 2 : SU * F::kStride / 16;

template <class F>
__device__ __forceinline__ int b_chunk_swizzle(int r, int c) {
  if constexpr (std::is_same_v<F, FQ5_0>) return c;
  else if constexpr (std::is_same_v<F, FIQ4_NL> || std::is_same_v<F, FQ4_0>) return c ^ (r & 3) ^ ((r >> 2) & 1);
  else return c ^ (r & 7);
}

template <class F, int BM, int BN, int NS, int SU>
struct Q8PassSmem {
  struct Stage {
    alignas(16) int8_t a[BM][SU * 32];  // chunk c of row r at c ^ (r & 7)
    alignas(16) int8_t b[BN][16 * kPassChunks<F, SU>];  // Q8_0: likewise; Q5_0: in order
    alignas(16) float da[SU][BM];  // row r at row_slot(r)
    alignas(16) float fw[SU][BN];  // column c at col_slot(c)
  };
  Stage st[NS];
  uint64_t full[NS], empty[NS];  // mbarriers: a stage's data landed; its readers done
};

// The GLU instances' shared memory: the stages, then each row's largest activated magnitude in each warp's columns.
template <class F, int BM, int BN, int WN, int NS, int SU>
struct Q8PassGluSmem {
  Q8PassSmem<F, BM, BN, NS, SU> pass;
  float row_max[BM][WN];
};
// A gate|up pass's activation in its epilogue (the GLU instances): up's weights and scales (gate's are the kernel's W
// and D, its N their rows I), where the activated rows go in 8 bits (int8 [M][I], a scale a group of 32 [M][I / 32]),
// and the activation (a flyx_moe_act of eval_glu_act's).
struct PassGlu {
  const int8_t* w_up = nullptr;
  const uint16_t* d_up = nullptr;
  int8_t* q8 = nullptr;
  float* q8_d = nullptr;
  int act = 0;
};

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

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
// n floats at p (16-byte aligned when n % 4 == 0) into v.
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

template <class F, int BM, int BN, int WM, int WN, int NS, int SU, bool MBAR, bool BIAS, bool PART, bool GLU>
__global__ void __launch_bounds__(32 * WM * WN)
    k_gemm_q8_0_pass(const int8_t* A, const float* d_a, const int8_t* __restrict__ W, const uint16_t* __restrict__ D,
                     int N, int K, float* y, int ldy, int M, int accumulate, int runs,
                     const float* __restrict__ bias, PassGlu glu) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  if constexpr (MBAR) {  // mbarrier.try_wait is sm_90's: the launcher takes this kernel from sm_90 on alone
    __trap();
  } else {
#endif
  constexpr int NTH = 32 * WM * WN, MI = BM / (16 * WM), NI = BN / (8 * WN), CH = SU * 2, ROW = SU * 32;
  static_assert(MI >= 1 && NI >= 2 && NI % 2 == 0, "the tile");
  static constexpr bool PACKED = !std::is_same_v<F, FQ8_0>;
  constexpr int CHB = kPassChunks<F, SU>, ROWB = 16 * CHB;
  static_assert(!PACKED || ((std::is_same_v<F, FQ5_0> || std::is_same_v<F, FQ4_0> || std::is_same_v<F, FIQ4_NL>) &&
                            SU * F::kStride % 16 == 0),
                "the weights' chunks");
  static_assert(!PART || (PACKED && F::kStride == 16), "a last span's own blocks: a chunk a block");
  static_assert(CH % 8 == 0, "a row's chunks in groups of 8 (the swizzle)");
  static_assert(SU >= 3 && kQ8Window / 32 % SU == 0, "three parts of staging; runs end with a span");
  static_assert(!GLU || (NI == 4 && WN % 2 == 0 && !BIAS), "GLU: a warp 16 outputs, two warps a group of 32");
  using S_t = Q8PassSmem<F, BM, BN, NS, SU>;
  using Stage = typename S_t::Stage;
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S_t*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp / WN, wn = warp % WN;
  const int g = lane >> 2, t = lane & 3;
  // Bands (z) of gridDim.x tiles of rows, each against every column tile (y) before the next band; in a band a column
  // tile's rows (x) are consecutive blocks.  A band of one tile: the column tiles fastest.
  const int m0 = (int(blockIdx.z) * int(gridDim.x) + int(blockIdx.x)) * BM, n0 = int(blockIdx.y) * BN;
  if (m0 >= M) return;  // the last band's tiles past the rows
  // The tile's column r: its weight row (gate's or up's: GLU) and whether the weights have it.
  auto w_row = [&](int r) { return GLU ? glu_col(n0 + r) : n0 + r; };
  auto w_up = [&](int r) { return GLU && ((n0 + r) >> 3 & 1); };
  const int units = K >> 5, spans = (units + SU - 1) / SU;
  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  // This thread's share of a span: chunks tid + i NTH of the rows' BM x CH chunks and of the codes' BN x CH, a row
  // scale, a weight scale.  A chunk's place in the stage; its index (CH: zero, past M or N; 2 CH: not this thread's).
  constexpr int RA = (BM * CH + NTH - 1) / NTH, RB = (BN * CHB + NTH - 1) / NTH, PA = (BM * SU + NTH - 1) / NTH,
                PB = (BN * SU + NTH - 1) / NTH;
  const int8_t* a_src[RA];
  const int8_t* b_src[RB];
  int a_dst[RA], b_dst[RB], a_c[RA], b_c[RB];
#pragma unroll
  for (int i = 0; i < RA; ++i) {
    const int x = tid + i * NTH, r = x / CH, c = x % CH;
    const bool in = x < BM * CH && m0 + r < M;
    a_c[i] = x < BM * CH ? (in ? c : CH) : 2 * CH;
    a_dst[i] = r * ROW + 16 * (c ^ (r & 7));
    a_src[i] = A + size_t(in ? m0 + r : 0) * K + 16 * c;
  }
#pragma unroll
  for (int i = 0; i < RB; ++i) {
    const int x = tid + i * NTH, r = x / CHB, c = x % CHB;
    const bool in = x < BN * CHB && w_row(r) < N;
    b_c[i] = x < BN * CHB ? (in ? c : CHB) : 2 * CHB;
    b_dst[i] = r * ROWB + 16 * b_chunk_swizzle<F>(r, c);
    b_src[i] = (w_up(r) ? glu.w_up : W) + size_t(in ? w_row(r) : 0) * (size_t(units) * F::kStride) + 16 * c;
  }
  uint16_t fw_next[PB];  // the weight scales of the span being staged
  // Part p of span j's staging: 0 the scales (the weights' into fw_next), 1 the rows, 2 the codes; zero past M, N and
  // the span.
  auto stage_part = [&](int j, int part) {
    Stage& S = sm.st[j % NS];
    const int n_s = min(SU, units - SU * j);
    if (part == 0) {
#pragma unroll
      for (int i = 0; i < PB; ++i) {
        const int x = tid + i * NTH, r = x / SU, u = x % SU;
        fw_next[i] = 0;
        if ((BN * SU % NTH == 0 || x < BN * SU) && w_row(r) < N && u < n_s)
          fw_next[i] = (w_up(r) ? glu.d_up : D)[size_t(w_row(r)) * units + size_t(SU) * j + u];
      }
#pragma unroll
      for (int i = 0; i < PA; ++i) {
        const int x = tid + i * NTH, r = x / SU, u = x % SU;
        if (BM * SU % NTH == 0 || x < BM * SU) {
          const bool ok = m0 + r < M && u < n_s;
          cp_async4(&S.da[u][row_slot<MI>(r)], d_a + (ok ? size_t(m0 + r) * units + size_t(SU) * j + u : 0), ok);
        }
      }
    } else if (part == 1) {
#pragma unroll
      for (int i = 0; i < RA; ++i)
        if (BM * CH % NTH == 0 || a_c[i] < 2 * CH)
          cp_async16(&S.a[0][0] + a_dst[i], a_src[i] + size_t(ROW) * j, a_c[i] < 2 * n_s);
    } else {
#pragma unroll
      for (int i = 0; i < RB; ++i)
        if (BN * CHB % NTH == 0 || b_c[i] < 2 * CHB)
          cp_async16(&S.b[0][0] + b_dst[i], b_src[i] + size_t(ROWB) * j,
                     b_c[i] < (!PACKED ? 2 * n_s : PART ? n_s : CHB));
    }
  };
  auto store_fw = [&](int j) {  // the weight scales part 0 loaded, as float32
    Stage& S = sm.st[j % NS];
#pragma unroll
    for (int i = 0; i < PB; ++i) {
      const int x = tid + i * NTH, r = x / SU, u = x % SU;
      if (BN * SU % NTH == 0 || x < BN * SU) S.fw[u][col_slot<NI>(r)] = __half2float(__ushort_as_half(fw_next[i]));
    }
  };
  // run boundaries in units: k_gemm_blocks_q8's run_start / 32 (multiples of 8 but the last: a span's end)
  const int windows = (K + kQ8Window - 1) / kQ8Window;
  auto run_end_unit = [&](int i) { return min(i * windows / runs * kQ8Window, K) >> 5; };
  [[maybe_unused]] int run = 0, run_end = run_end_unit(1);
  // two columns a store where y's rows keep pairs 8-byte aligned and N is even
  [[maybe_unused]] const bool pairs = !(ldy & 1) && !(N & 1) && !(reinterpret_cast<uintptr_t>(y) & 7);
  [[maybe_unused]] auto fold = [&] {  // a run's sums onto y, then from zero again; the last run's, then the bias (BIAS)
    const bool with_bias = BIAS && bias && run == runs - 1;
    float b[NI][2];  // the thread's columns' biases
#pragma unroll
    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int c = n0 + wn * 8 * NI + ni * 8 + 2 * t + j;
        b[ni][j] = with_bias && c < N ? bias[c] : 0.f;
      }
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int r = m0 + wm * 16 * MI + mi * 16 + g + (e >> 1) * 8;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const int c = n0 + wn * 8 * NI + ni * 8 + 2 * t;
          float* dst = y + size_t(r) * ldy + c;
          float& v0 = acc[mi][ni][e];
          float& v1 = acc[mi][ni][e + 1];
          if (pairs) {
            if (r < M && c < N) {
              float2 o = make_float2(v0, v1);
              if (run != 0 || accumulate) {
                const float2 p = *reinterpret_cast<const float2*>(dst);
                o.x = p.x + v0, o.y = p.y + v1;
              }
              if (with_bias) o.x = o.x + b[ni][0], o.y = o.y + b[ni][1];
              *reinterpret_cast<float2*>(dst) = o;
            }
          } else {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const float v = acc[mi][ni][e + j];
              if (r < M && c + j < N) {
                const float o = run == 0 && !accumulate ? v : dst[j] + v;
                dst[j] = with_bias ? o + b[ni][j] : o;
              }
            }
          }
          v0 = v1 = 0.f;
        }
      }
  };
  // ldmatrix addresses in stage 0: A rows wm 16 MI + mi 16 + (lane & 15), chunk 2 s + (lane >> 4); codes of columns
  // wn 8 NI + ni 8 + (lane & 7) + 8 (lane >> 4), chunk 2 s + ((lane >> 3) & 1) (two n8 tiles a load); each row & 7 is
  // lane & 7, so block s's chunk is 16 ((2 s + h) ^ (lane & 7)).
  const uint32_t smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  uint32_t a_ld[MI], b_ld[NI / 2];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
    a_ld[mi] = smem0 + uint32_t(offsetof(Stage, a)) + (wm * 16 * MI + mi * 16 + (lane & 15)) * ROW;
#pragma unroll
  for (int p = 0; p < NI / 2; ++p)
    b_ld[p] = smem0 + uint32_t(offsetof(Stage, b)) + (wn * 8 * NI + p * 16 + (lane & 7) + ((lane >> 4) << 3)) * ROWB;
  const int ha = lane >> 4, hb = (lane >> 3) & 1, x7 = lane & 7;
  const int da_at = wm * 16 * MI + g * 2 * MI, fw_at = wn * 8 * NI + t * 2 * NI;
  const uint32_t full0 = smem0 + uint32_t(offsetof(S_t, full)), empty0 = smem0 + uint32_t(offsetof(S_t, empty));

  if constexpr (MBAR) {  // full: each thread's copies and its weight scales (2 NTH arrivals); empty: NTH readers
    if (tid == 0) {
#pragma unroll
      for (int k = 0; k < NS; ++k) mbar_init(full0 + 8 * k, 2 * NTH), mbar_init(empty0 + 8 * k, NTH);
      mbar_init_fence();
    }
    __syncthreads();
  }
  pdl_wait();  // the rows come from the kernel before
#pragma unroll
  for (int p = 0; p < NS - 1; ++p) {
    if (p < spans) {
#pragma unroll
      for (int part = 0; part < 3; ++part) stage_part(p, part);
    }
    if constexpr (MBAR) {
      if (p < spans) {
        mbar_arrive_copies(full0 + 8 * p);
        store_fw(p);
        mbar_arrive(full0 + 8 * p);
      }
    } else {
      cp_async_commit();
      if (p < spans) store_fw(p);
    }
  }
  for (int j = 0; j < spans; ++j) {
    if constexpr (MBAR) {
      mbar_wait(full0 + 8 * (j % NS), (j / NS) & 1);
    } else {
      cp_async_wait<NS - 2>();
      __syncthreads();
    }
    const Stage& S = sm.st[j % NS];
    const uint32_t so = uint32_t(j % NS) * uint32_t(sizeof(Stage));
    const int n_s = min(SU, units - SU * j);
    const int jn = j + NS - 1, kn = jn % NS;  // the span staged meanwhile, its stage
    uint32_t af[MI][4], bf[NI][2];
    float da[2 * MI], fw[2 * NI];  // da[2 mi + h]: row g + 8 h of tile mi; fw[2 ni + jj]: column 2 t + jj of tile ni
    auto load = [&](int s) {  // block s's fragments and scales
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) ldsm_x4(af[mi], a_ld[mi] + so + 16 * ((2 * s + ha) ^ x7));
      if constexpr (PACKED) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const int r = wn * 8 * NI + ni * 8 + g;
          if constexpr (std::is_same_v<F, FQ5_0>) {
            const int8_t* blk = &S.b[r][s * F::kStride];
            fragment_of_fifths(reinterpret_cast<const uint8_t*>(blk), t, 0x10101010u, bf[ni]);
          } else if constexpr (std::is_same_v<F, FQ4_0>) {
            const int8_t* blk = &S.b[r][16 * b_chunk_swizzle<FQ4_0>(r, s)];
            fragment_of_nibbles(reinterpret_cast<const uint8_t*>(blk), t, 0x08080808u, bf[ni]);
          } else {
            const int8_t* blk = &S.b[r][16 * b_chunk_swizzle<FIQ4_NL>(r, s)];
            fragment_of_iq4_nl(reinterpret_cast<const uint8_t*>(blk), t, bf[ni]);
          }
        }
      } else {
#pragma unroll
        for (int p = 0; p < NI / 2; ++p) {
          uint32_t q[4];
          ldsm_x4(q, b_ld[p] + so + 16 * ((2 * s + hb) ^ x7));
          bf[2 * p][0] = q[0], bf[2 * p][1] = q[1], bf[2 * p + 1][0] = q[2], bf[2 * p + 1][1] = q[3];
        }
      }
      lds_floats<2 * MI>(&S.da[s][da_at], da);
      lds_floats<2 * NI>(&S.fw[s][fw_at], fw);
    };
    auto compute = [&] {
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        int C[NI][4];
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) mma_s8_k32_zero(C[ni], af[mi], bf[ni]);
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float d = da[2 * mi + (e >> 1)] * fw[2 * ni + (e & 1)];
            acc[mi][ni][e] = fmaf(__int2float_rn(C[ni][e]), d, acc[mi][ni][e]);
          }
      }
    };
#pragma unroll
    for (int s = 0; s < SU; ++s) {
      if (s < n_s) load(s);
      if constexpr (MBAR) {
        if (s == SU - 1) mbar_arrive(empty0 + 8 * (j % NS));  // this span's stage read
        if (s == 0 && jn < spans && jn >= NS) mbar_wait(empty0 + 8 * kn, (jn / NS - 1) & 1);  // kn's readers done
      }
      if (s < 3 && jn < spans) stage_part(jn, s);
      if constexpr (MBAR) {
        if (s == 2 && jn < spans) mbar_arrive_copies(full0 + 8 * kn);
      }
      if (s < n_s) compute();
      if constexpr (MBAR) {
        if (s == 2 && jn < spans) {
          store_fw(jn);
          mbar_arrive(full0 + 8 * kn);
        }
      }
    }
    if constexpr (!MBAR) {
      cp_async_commit();
      if (jn < spans) store_fw(jn);
    }
    if constexpr (!GLU) {
      if (SU * j + n_s == run_end) {  // a run ends with this span
        fold();
        run_end = run_end_unit(++run + 1);
      }
    }
  }
  if constexpr (GLU) {  // (one run: the launcher's)
    // This thread's 2 MI rows x NI outputs (sums ni gate, ni + 1 up); a row's largest magnitude among the warp's 16.
    float (*row_max)[WN] = reinterpret_cast<Q8PassGluSmem<F, BM, BN, WN, NS, SU>*>(smem_raw)->row_max;
    float a[MI][2][NI / 2][2], m[MI][2];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int p = 0; p < NI / 2; ++p)
#pragma unroll
          for (int jj = 0; jj < 2; ++jj)
            a[mi][h][p][jj] = eval_glu_act(glu.act, false, acc[mi][2 * p][2 * h + jj], acc[mi][2 * p + 1][2 * h + jj]);
        float v = fmaxf(fabsf(a[mi][h][0][0]), fabsf(a[mi][h][0][1]));
#pragma unroll
        for (int p = 1; p < NI / 2; ++p) v = fmaxf(v, fmaxf(fabsf(a[mi][h][p][0]), fabsf(a[mi][h][p][1])));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));  // the row's four lanes
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
        m[mi][h] = v;
        if (t == 0) row_max[wm * 16 * MI + mi * 16 + g + 8 * h][wn] = v;
      }
    __syncthreads();
    const int units_out = N >> 5, c0 = glu_col(n0 + wn * 8 * NI);  // the warp's first output
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int rt = wm * 16 * MI + mi * 16 + g + 8 * h, r = m0 + rt;
        const float dg = fmaxf(m[mi][h], row_max[rt][wn ^ 1]) / 127.f;  // the group's: this warp's and its pair's
        if (r >= M) continue;
#pragma unroll
        for (int p = 0; p < NI / 2; ++p) {
          const int c = c0 + 8 * p + 2 * t;
          if (c >= N) continue;
          const int pa = q8_of(a[mi][h][p][0], dg), pb = q8_of(a[mi][h][p][1], dg);
          *reinterpret_cast<uint16_t*>(glu.q8 + size_t(r) * N + c) =
              static_cast<uint16_t>(static_cast<uint8_t>(pa) | (static_cast<uint16_t>(static_cast<uint8_t>(pb)) << 8));
        }
        if (t == 0 && !(wn & 1) && c0 < N) glu.q8_d[size_t(r) * units_out + (c0 >> 5)] = dg;
      }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  }
#endif
}

// The share of the L2, in eighths, the weights and a wave's own may take for the weights to stay in it from one tile
// of rows to the next: a cache's placement keeps less than its size.  RTX 5080 (L2 of 64 MiB), Q4_0 with K 3840 at
// 8192 rows (cuda_bench passbands), the column tiles fastest against the bands: the two equal with 0.84 of the L2
// taken (N 20480: 7431 and 7432 us), the bands 8% faster with 0.97 (N 24576: 9656 and 8889) and 16% with 1.17
// (N 30720: 13193 and 11141).
constexpr int kPassL2Eighths = 7;

// The most tiles of rows a band of the pass (the header has the two orders).  The column tiles fastest (1), the
// blocks read the whole of the weights between two reads of one of them, with a wave's outputs and tiles of rows: the
// weights stay in the L2 where all of that is within kPassL2Eighths of it.  Otherwise gemm_blocks_q8_band_tiles' band,
// the most rows the L2 keeps beside a wave's weights and outputs.
inline int pass_band(int dtype, int N, int K, int rows, int bm, int bn, int slots) {
  const int m_tiles = ceil_div(rows, bm), n_tiles = ceil_div(N, bn);
  const size_t l2 = device_l2_cache_bytes();
  if (m_tiles < 2 || n_tiles < 2 || l2 == 0) return 1;
  const BlockLayout w = blocks_layout(dtype);
  const size_t weights = size_t(N) * (K / w.values) * (w.stride + w.scales * sizeof(uint16_t));
  const size_t rows_tile = bm * (size_t(K) + (K / 32) * sizeof(float));
  const size_t wave =
      size_t(1 + ceil_div(slots - 1, n_tiles)) * rows_tile + 2 * size_t(slots) * bm * bn * sizeof(float);
  if (weights + wave <= l2 / 8 * kPassL2Eighths) return 1;
  const int band = gemm_blocks_q8_band_tiles(dtype, n_tiles, K, bm, bn, slots, 0);
  return band > 1 ? std::min(band, m_tiles) : 1;
}

template <class F, int BM, int BN, int WM, int WN, int NS, int SU, bool MBAR, bool BIAS, bool PART = false>
void launch_cfg(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, int runs, const float* bias,
                int band, const Launch& L) {
  using S_t = Q8PassSmem<F, BM, BN, NS, SU>;
  auto* kernel = k_gemm_q8_0_pass<F, BM, BN, WM, WN, NS, SU, MBAR, BIAS, PART, false>;
  static const bool ready = set_dynamic_smem(kernel, sizeof(S_t));
  if (!ready) throw std::runtime_error("gemm_q8_0_pass: the device refused its shared memory");
  static const int slots = resident_blocks(kernel, 32 * WM * WN, sizeof(S_t));
  const Scratch& sc = scratch(L);
  // the tiles of rows in bands of the same height, as few as hold `most` tiles each
  const int m_tiles = ceil_div(rows, BM), most = band > 0 ? band : pass_band(F::kDtype, W.rows, K, rows, BM, BN, slots);
  const int bands = ceil_div(m_tiles, most);
  launch_dependent_smem(kernel, dim3(ceil_div(m_tiles, bands), ceil_div(W.rows, BN), bands), dim3(32 * WM * WN),
                        sizeof(S_t), L, static_cast<const int8_t*>(sc.q8), static_cast<const float*>(sc.q8_scale),
                        reinterpret_cast<const int8_t*>(W.data), W.scales, W.rows, K, y, ldy, rows, int(accumulate),
                        runs, bias, PassGlu{});
}

// The GLU instance on a gate|up matrix (gate's I rows, then up's): the same tiles in the same order, each BN / 2
// columns of both.
template <class F, int BM, int BN, int WM, int WN, int NS, int SU, bool MBAR>
void launch_glu_cfg(const BlockMat& W, int K, int I, int8_t* q8, float* q8_d, int rows, int act, int band,
                    const Launch& L) {
  using S_t = Q8PassGluSmem<F, BM, BN, WN, NS, SU>;
  auto* kernel = k_gemm_q8_0_pass<F, BM, BN, WM, WN, NS, SU, MBAR, false, false, true>;
  static const bool ready = set_dynamic_smem(kernel, sizeof(S_t));
  if (!ready) throw std::runtime_error("gemm_q8_0_pass_glu: the device refused its shared memory");
  static const int slots = resident_blocks(kernel, 32 * WM * WN, sizeof(S_t));
  const Scratch& sc = scratch(L);
  const int units = K / 32;
  const int m_tiles = ceil_div(rows, BM), most = band > 0 ? band : pass_band(F::kDtype, W.rows, K, rows, BM, BN, slots);
  const int bands = ceil_div(m_tiles, most);
  const PassGlu glu{reinterpret_cast<const int8_t*>(W.data) + size_t(I) * units * F::kStride,
                    W.scales + size_t(I) * units, q8, q8_d, act};
  launch_dependent_smem(kernel, dim3(ceil_div(m_tiles, bands), ceil_div(W.rows, BN), bands), dim3(32 * WM * WN),
                        sizeof(S_t), L, static_cast<const int8_t*>(sc.q8), static_cast<const float*>(sc.q8_scale),
                        reinterpret_cast<const int8_t*>(W.data), W.scales, I, K, static_cast<float*>(nullptr), 0, rows,
                        0, 1, static_cast<const float*>(nullptr), glu);
}

}  // namespace

// Passes from the GPU's table's rows (q8_0_pass; candidates.toml and the tables carry the measurements) on weights of
// 1,024 columns or more.  Where the pass pays moves with the columns and K: roughly where its tiles of 128 x 128 reach
// 0.3 to 0.5 of the GPU's SMs.  ms of one GEMM, this kernel against the table's blocks_q8 tiles (cuda_bench, the two
// alternating, driver 620.70.06): 1,024 columns over 2,880 on an RTX PRO 6000 Server 0.0504 / 0.0244 at 256 rows,
// 0.0516 / 0.0512 at 1,024, 0.0654 / 0.0929 at 2,048; on an L40S 0.0534 / 0.0248 at 256, 0.0645 / 0.0635 at 1,024,
// 0.0877 / 0.1190 at 2,048; on an L4 0.0663 / 0.0555 at 256, 0.0773 / 0.0893 at 512.  gpt-oss-20b's out projection
// (2,880 columns over 4,096) on the RTX PRO 6000 0.0601 / 0.0309 at 256 rows, 0.0639 / 0.0951 at 600; its q|k|v (5,120
// over 2,880) 0.0514 / 0.0522 at 256, 0.0506 / 0.0854 at 320.  Narrower weights take it faster only in long passes (768
// columns from 600 rows on the L4 and 2,048 on the RTX PRO 6000 and the L40S, 16-43%; 512 from 1,024 and 4,096 rows;
// 200 columns at no row count measured: on the RTX PRO 6000 twice the tiles' time at 600 rows, 0.0487 / 0.0470 at
// 4,096), and 1,024 to 2,048 columns lose 3-116% to the tiles at 256 to 768 rows on the RTX PRO 6000 and the L40S: no
// one count of columns or rows is as good on every shape and GPU, and gpt-oss-20b's prompts take the same time with the
// cut at 512 columns (two RTX 5090s and the RTX PRO 6000, 96 to 4,096 tokens, within 1%).  K % 64 == 0: the shapes it
// is measured and tested at (its copies take any whole blocks of 32: 16-byte rows, scales one by one).
bool gemm_q8_0_pass_takes(int tuning, const BlockMat& W, int K, int rows) {
  if (!W.q8 || W.rows < 1024) return false;
  if (W.dtype == FLYX_DT_GGML_Q5_0) return K % 128 == 0 && q5_0_pass(tuning, W.rows, K, rows);
  if (W.dtype == FLYX_DT_GGML_Q4_0) return K % 64 == 0 && q4_0_pass(tuning, W.rows, K, rows);
  if (W.dtype == FLYX_DT_GGML_IQ4_NL) return K % 128 == 0 && iq4_nl_pass(tuning, W.rows, K, rows);
  return W.dtype == FLYX_DT_GGML_Q8_0 && rows >= gemm_tuning_q8_0_pass_rows(tuning) && K % 64 == 0;
}

void gemm_q8_0_pass(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L, int mbar,
                    int runs, const float* bias, int band) {
  const bool mb = mbar < 0 ? sm90_or_newer() : mbar != 0;
  if (mb && !sm90_or_newer()) throw std::runtime_error("gemm_q8_0_pass: stages handed over by mbarriers need sm_90");
  const bool spans = W.dtype == FLYX_DT_GGML_Q5_0 || W.dtype == FLYX_DT_GGML_IQ4_NL;  // whole ones: K % 128 == 0
  if (W.dtype != FLYX_DT_GGML_Q8_0 && W.dtype != FLYX_DT_GGML_Q4_0 && !(spans && K % 128 == 0))
    throw std::runtime_error("gemm_q8_0_pass: Q8_0 or Q4_0 weights, or Q5_0/IQ4_NL with K a multiple of 128");
  const int n_runs = runs > 0 ? std::min(runs, (K + kQ8Window - 1) / kQ8Window)
                              : gemm_blocks_q8_runs(opts(L).tuning, W.rows, K);
  auto go = [&](auto mbar_tag, auto bias_tag) {
    if (W.dtype == FLYX_DT_GGML_Q5_0)
      launch_cfg<FQ5_0, 128, 128, 4, 4, 2, 4, mbar_tag.value, bias_tag.value>(W, K, y, ldy, rows, accumulate, n_runs,
                                                                              bias, band, L);
    else if (W.dtype == FLYX_DT_GGML_Q4_0 && K % 128 == 0)
      launch_cfg<FQ4_0, 128, 128, 4, 4, 2, 4, mbar_tag.value, bias_tag.value>(W, K, y, ldy, rows, accumulate, n_runs,
                                                                              bias, band, L);
    else if (W.dtype == FLYX_DT_GGML_Q4_0)
      launch_cfg<FQ4_0, 128, 128, 4, 4, 2, 4, mbar_tag.value, bias_tag.value, true>(W, K, y, ldy, rows, accumulate,
                                                                                    n_runs, bias, band, L);
    else if (W.dtype == FLYX_DT_GGML_IQ4_NL)
      launch_cfg<FIQ4_NL, 128, 128, 4, 4, 2, 4, mbar_tag.value, bias_tag.value>(W, K, y, ldy, rows, accumulate, n_runs,
                                                                                bias, band, L);
    else
      launch_cfg<FQ8_0, 128, 128, 4, 4, 2, 4, mbar_tag.value, bias_tag.value>(W, K, y, ldy, rows, accumulate, n_runs,
                                                                              bias, band, L);
  };
  if (mb && bias) go(std::true_type{}, std::true_type{});
  else if (mb) go(std::true_type{}, std::false_type{});
  else if (bias) go(std::false_type{}, std::true_type{});
  else go(std::false_type{}, std::false_type{});
}

// The activation in the epilogue where the pass's sums are one run's (the fold of a run onto y is in memory: more
// runs keep gemm_q8_0_pass and swiglu_split), the weights are gate's I rows then up's in whole spans (no PART
// instance of it) and the outputs come in whole groups of 64 (a tile's).
bool gemm_q8_0_pass_glu_takes(int tuning, const BlockMat& W, int K, int I, int rows) {
  return W.rows == 2 * I && I % 64 == 0 && K % 128 == 0 && gemm_q8_0_pass_takes(tuning, W, K, rows) &&
         gemm_blocks_q8_runs(tuning, W.rows, K) == 1;
}

void gemm_q8_0_pass_glu(const BlockMat& W, int K, int I, int8_t* q8, float* q8_d, int rows, int act, const Launch& L,
                        int mbar, int band) {
  const bool mb = mbar < 0 ? sm90_or_newer() : mbar != 0;
  if (mb && !sm90_or_newer())
    throw std::runtime_error("gemm_q8_0_pass_glu: stages handed over by mbarriers need sm_90");
  const bool known = W.dtype == FLYX_DT_GGML_Q8_0 || W.dtype == FLYX_DT_GGML_Q4_0 || W.dtype == FLYX_DT_GGML_Q5_0 ||
                     W.dtype == FLYX_DT_GGML_IQ4_NL;
  if (!known || W.rows != 2 * I || I % 64 || K % 128 || reinterpret_cast<uintptr_t>(q8) % 16)
    throw std::runtime_error("gemm_q8_0_pass_glu: gate | up of Q8_0, Q5_0, Q4_0 or IQ4_NL blocks, I a multiple of "
                             "64 and K of 128, the 8-bit rows on 16 bytes");
  auto go = [&](auto mbar_tag) {
    if (W.dtype == FLYX_DT_GGML_Q5_0)
      launch_glu_cfg<FQ5_0, 128, 128, 4, 4, 2, 4, mbar_tag.value>(W, K, I, q8, q8_d, rows, act, band, L);
    else if (W.dtype == FLYX_DT_GGML_Q4_0)
      launch_glu_cfg<FQ4_0, 128, 128, 4, 4, 2, 4, mbar_tag.value>(W, K, I, q8, q8_d, rows, act, band, L);
    else if (W.dtype == FLYX_DT_GGML_IQ4_NL)
      launch_glu_cfg<FIQ4_NL, 128, 128, 4, 4, 2, 4, mbar_tag.value>(W, K, I, q8, q8_d, rows, act, band, L);
    else
      launch_glu_cfg<FQ8_0, 128, 128, 4, 4, 2, 4, mbar_tag.value>(W, K, I, q8, q8_d, rows, act, band, L);
  };
  if (mb) go(std::true_type{});
  else go(std::false_type{});
}

}  // namespace flyx::cuda
