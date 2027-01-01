// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt pass of 8-bit rows on weights of int8 codes with a scale a sub-block of K, on tiles that keep the tensor
// cores busy: k_gemm_blocks_q8's sums, bit for bit.  Every output takes, for each sub-block of K in order, the exact
// integer sum of its products (mma.sync s8) as fmaf(sum, row scale * weight scale, acc), from zero again at each run of
// K (gemm_blocks_q8_runs: the shape's), each run then added onto y in order (y = [y +] run 0, + run 1, ...): what
// k_gemm_blocks_q8 adds, in its order, whatever its tile, so a row's bits are the same whichever of the kernels a pass
// takes (numerics.md C and K).  A linear's bias, where the caller gives one, is added onto y after the last run in the
// same epilogue (BIAS, the kernel's instance of its own): y = (... + run n) + b, the float32 add add_bias makes.
//
// A block: BM rows x BN columns, WM x WN warps of 16 MI rows x 8 NI columns; spans of SU units of 32 values of K in NS
// stages: the rows (int8 [M][K]) and the weights' codes by cp.async, 16-byte chunks of a row swizzled by its row so
// ldmatrix reads them without bank conflicts, and both's scales where a thread reads its own of a unit together (its
// 2 MI row scales and 2 NI weight scales, in 16-byte loads).  A span's copies go out in three parts while the span
// before it is read, part p between unit p's fragment loads and its MMAs (p = 0..2): issued at once after the wait for
// a stage, they fill the load queues ahead of the fragments' loads.  The stages are handed over by mbarriers (MBAR,
// sm_90 on: a thread waits for a stage's copies to land and for its readers to be done with it) or by a barrier a span;
// the same arithmetic, the same bits.
//
// The weights (W, a type of the kernel's): where their codes and scales lie, and how a unit's codes become fragments.
// gemm_q8_0_pass.cu's are the blocks as the file has them; gemm_blocks_decode_once.cu's were decoded by the kernel
// before.
//
// The order of the tiles moves no bit, every tile's sums being its own.  The grid says it: x a band's tiles of rows, y
// the column tiles, z the bands: each band against every column tile before the next, a column tile's rows of the band
// in consecutive blocks.  A band of one tile: the column tiles fastest.
//
// An MLP's gate|up pass with the activation in the epilogue (GLU): a tile is BN / 2 columns of gate and the same of up,
// in 8-column groups that alternate (glu_col), so a thread's sums ni (gate) and ni + 1 (up) are one output's.  It
// writes no gate|up rows: after the last span, eval_glu_act of each pair and the rows in 8 bits as swiglu_split leaves
// a pass's for the down projection (glu_tile_q8).  The same sums, the same expression, the same rounding: the pass
// without GLU then swiglu_split, bit for bit, without their float32 rows written and read (8 I bytes a row each way).
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/int8_tile.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/mbarrier.cuh"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {
namespace {

constexpr int kPassWindow = 256;  // k_gemm_blocks_q8's window: runs start at multiples of it
constexpr int kPassSpan = 4;      // SU: the units of 32 values of K a stage holds

// The weights of a pass: their rows' codes and scales (up's of their own: GLU), the minimums' plane `mins` scales on.
template <class Scale>
struct PassWeights {
  const int8_t* codes[2] = {};
  const Scale* scales[2] = {};
  size_t mins = 0;
};
// Where a GLU pass's activated rows go: int8 [M][I] and a scale a group of 32, [M][I / 32]; the activation a
// flyx_moe_act of eval_glu_act's.
struct PassGlu {
  int8_t* q8 = nullptr;
  float* q8_d = nullptr;
  int act = 0;
};

// What a type W of weights has (kPassSpan = SU):
//   Scale: float (copied as it lies) or uint16_t (binary16, converted as it is staged);
//   HALVES: the sub-blocks a unit of 32 values; MINS: a minimum beside each scale;
//   CHUNKS: the 16-byte chunks of codes a row has in a span; place(r, c): where chunk c of tile row r is staged;
//   row_bytes(K): a row's bytes of codes; span_at(j): where span j's start among them;
//   has(c, n): whether a span of n units has chunk c (no for CHUNKS, a chunk past the weights);
//   fragments(b, b_ld, stage, lane, s, out): a lane's B fragments of unit s: b the warp's first row of the staged
//   codes, b_ld + stage its ldmatrix addresses there.

// fragments() of codes staged as int8 with chunk c of row r at c ^ (r & 7): two n8 tiles a load.
template <int NI>
__device__ __forceinline__ void code_fragments(const uint32_t* b_ld, uint32_t stage, int lane, int s,
                                               uint32_t (&out)[NI][2]) {
#pragma unroll
  for (int p = 0; p < NI / 2; ++p) {
    uint32_t q[4];
    ldmatrix_x4_s(q, b_ld[p] + stage + 16 * ((2 * s + ((lane >> 3) & 1)) ^ (lane & 7)));
    out[2 * p][0] = q[0], out[2 * p][1] = q[1], out[2 * p + 1][0] = q[2], out[2 * p + 1][1] = q[3];
  }
}

// da: a span's row scales; with minimums (MINS) each row's d sum p after them.  fw: the weight scales a sub-block; with
// minimums those after them.
template <class W, int BM, int BN, int NS>
struct Int8PassSmem {
  static constexpr int SU = kPassSpan, PL = W::MINS ? 2 : 1;
  struct Stage {
    alignas(16) int8_t a[BM][SU * 32];  // chunk c of row r at c ^ (r & 7)
    alignas(16) int8_t b[BN][16 * W::CHUNKS];
    alignas(16) float da[PL * SU][BM];              // row r at row_slot(r)
    alignas(16) float fw[PL * SU * W::HALVES][BN];  // column c at col_slot(c)
  };
  Stage st[NS];
  uint64_t full[NS], empty[NS];  // mbarriers: a stage's data landed; its readers done
};
// The bytes of a pass's shared memory; GLU: each row's largest activated magnitude in each warp's columns last.
template <class W, int BM, int BN, int WN, int NS, bool GLU>
constexpr size_t int8_pass_bytes() {
  return sizeof(Int8PassSmem<W, BM, BN, NS>) + (GLU ? sizeof(float) * BM * WN : 0);
}

// Note: A, d_a and the weights are not __restrict__ (device.cuh's pdl_wait rule: what a kernel before writes must not
// be read ahead of pdl_wait() as read-only memory).  N: the weights' rows (GLU: gate's).
// With minimums a sub-block's part is k_gemm_blocks_q8's: d (f sum c p) then (d sum p) m, where d sum p is the row's
// scale times each 16 values' sum, the two added (its store_rows and step).  A span's d sum p are made once a row and
// unit, by the warps of the rows' band from the span's rows in shared memory, then shared at the band's barrier.
template <class W, int BM, int BN, int WM, int WN, int NS, bool MBAR, bool BIAS, bool GLU>
__global__ void __launch_bounds__(32 * WM * WN, 1)
    k_int8_pass(const int8_t* A, const float* d_a, PassWeights<typename W::Scale> w, int N, int K, float* y, int ldy,
                int M, int accumulate, int runs, const float* __restrict__ bias, PassGlu glu) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  if constexpr (MBAR) {  // mbarrier.try_wait is sm_90's: the launchers take this kernel from sm_90 on alone
    __trap();
  } else {
#endif
  constexpr int SU = kPassSpan, NTH = 32 * WM * WN, MI = BM / (16 * WM), NI = BN / (8 * WN), CH = SU * 2, ROW = SU * 32;
  constexpr int HALVES = W::HALVES, FWS = SU * HALVES, CHB = W::CHUNKS, PL = W::MINS ? 2 : 1;
  constexpr bool CONVERT = std::is_same_v<typename W::Scale, uint16_t>;  // the weights' scales: loaded, then stored
  static_assert(MI >= 1 && NI >= 2 && NI % 2 == 0, "the tile");
  static_assert(CH % 8 == 0, "a row's chunks in groups of 8 (the swizzle)");
  static_assert(SU >= 3 && kPassWindow / 32 % SU == 0, "three parts of staging; runs end with a span");
  static_assert(!W::MINS || (HALVES == 1 && !CONVERT), "minimums: a unit's");
  static_assert(!GLU || (NI == 4 && WN % 2 == 0 && !BIAS), "GLU: a warp 16 outputs, two warps a group of 32");
  using S_t = Int8PassSmem<W, BM, BN, NS>;
  using Stage = typename S_t::Stage;
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S_t*>(smem_raw);
  const uint32_t smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  const uint32_t full0 = smem0 + uint32_t(offsetof(S_t, full)), empty0 = smem0 + uint32_t(offsetof(S_t, empty));
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, wm = warp / WN, wn = warp % WN;
  const int g = lane >> 2, t = lane & 3;
  const int m0 = (int(blockIdx.z) * int(gridDim.x) + int(blockIdx.x)) * BM, n0 = int(blockIdx.y) * BN;
  if (m0 >= M) return;  // the last band's tiles past the rows
  // The tile's column r: its weight row; what gate's rows or up's (GLU) have, as the row is one of.
  auto w_row = [&](int r) { return GLU ? glu_col(n0 + r) : n0 + r; };
  auto half = [&](int r, auto* const (&of)[2]) { return GLU && ((n0 + r) >> 3 & 1) ? of[1] : of[0]; };
  const int units = K >> 5, spans = (units + SU - 1) / SU;
  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  // This thread's share of a span: chunks tid + i NTH of the rows' BM x CH chunks and of the codes' BN x CHB, row
  // scales, weight scales.  A chunk's place in the stage; its index (CH: zero, past M or N; 2 CH: not this thread's).
  constexpr int RA = (BM * CH + NTH - 1) / NTH, RB = (BN * CHB + NTH - 1) / NTH, PA = (BM * SU + NTH - 1) / NTH,
                PB = (BN * PL * FWS + NTH - 1) / NTH;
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
    b_dst[i] = 16 * (r * CHB + W::place(r, c));
    b_src[i] = half(r, w.codes) + size_t(in ? w_row(r) : 0) * W::row_bytes(K) + 16 * c;
  }
  [[maybe_unused]] uint16_t fw_next[PB];  // the weight scales of the span being staged (CONVERT)
  // Part p of span j's staging: 0 the scales, 1 the rows, 2 the codes; zero past M, N and the span.
  auto stage_part = [&](int j, int part) {
    Stage& S = sm.st[j % NS];
    const int n_s = min(SU, units - SU * j);
    if (part == 0) {
#pragma unroll
      for (int i = 0; i < PB; ++i) {
        const int x = tid + i * NTH, r = x / (PL * FWS), v = x % (PL * FWS), u = v % FWS;
        if constexpr (CONVERT) fw_next[i] = 0;
        if (BN * PL * FWS % NTH != 0 && x >= BN * PL * FWS) continue;
        const bool ok = w_row(r) < N && u < HALVES * n_s;
        const size_t at = ok ? size_t(v / FWS) * w.mins + size_t(w_row(r)) * (units * HALVES) + size_t(FWS) * j + u : 0;
        if constexpr (CONVERT) {
          if (ok) fw_next[i] = half(r, w.scales)[at];
        } else {
          cp_async4(&S.fw[v][col_slot<NI>(r)], half(r, w.scales) + at, ok);
        }
      }
#pragma unroll
      for (int i = 0; i < PA; ++i) {
        const int x = tid + i * NTH, r = x / SU, u = x % SU;
        if (BM * SU % NTH != 0 && x >= BM * SU) continue;
        const bool ok = m0 + r < M && u < n_s;
        cp_async4(&S.da[u][row_slot<MI>(r)], d_a + (ok ? size_t(m0 + r) * units + size_t(SU) * j + u : 0), ok);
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
          cp_async16(&S.b[0][0] + b_dst[i], b_src[i] + W::span_at(j), W::has(b_c[i], n_s));
    }
  };
  // CONVERT: the weight scales part 0 loaded for span j, into its stage as float32.
  auto store_scales = [&](int j) {
    if constexpr (CONVERT) {
      Stage& S = sm.st[j % NS];
#pragma unroll
      for (int i = 0; i < PB; ++i) {
        const int x = tid + i * NTH, r = x / SU, u = x % SU;
        if (BN * SU % NTH == 0 || x < BN * SU) S.fw[u][col_slot<NI>(r)] = __half2float(__ushort_as_half(fw_next[i]));
      }
      if constexpr (MBAR) mbar_arrive(full0 + 8 * (j % NS));
    }
  };
  // run boundaries in units: k_gemm_blocks_q8's run_start / 32 (multiples of 8 but the last: a span's end)
  const int windows = (K + kPassWindow - 1) / kPassWindow;
  auto run_end_unit = [&](int i) { return min(i * windows / runs * kPassWindow, K) >> 5; };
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
  // wn 8 NI + ni 8 + (lane & 7) + 8 (lane >> 4) (two n8 tiles a load); each row & 7 is lane & 7, so the rows' chunk of
  // unit s is at 16 ((2 s + ha) ^ x7).
  uint32_t a_ld[MI], b_ld[NI / 2];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
    a_ld[mi] = smem0 + uint32_t(offsetof(Stage, a)) + (wm * 16 * MI + mi * 16 + (lane & 15)) * ROW;
#pragma unroll
  for (int p = 0; p < NI / 2; ++p)
    b_ld[p] =
        smem0 + uint32_t(offsetof(Stage, b)) + (wn * 8 * NI + p * 16 + (lane & 7) + ((lane >> 4) << 3)) * (16 * CHB);
  const int ha = lane >> 4, x7 = lane & 7;
  const int da_at = wm * 16 * MI + g * 2 * MI, fw_at = wn * 8 * NI + t * 2 * NI;

  if constexpr (MBAR) {  // full: each thread's copies, and its stores of scales (CONVERT); empty: the readers
    if (tid == 0) {
#pragma unroll
      for (int k = 0; k < NS; ++k) mbar_init(full0 + 8 * k, (CONVERT ? 2 : 1) * NTH), mbar_init(empty0 + 8 * k, NTH);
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
    if constexpr (!MBAR) cp_async_commit();
    else if (p < spans) mbar_arrive_copies(full0 + 8 * p);
    if (p < spans) store_scales(p);
  }
  for (int j = 0; j < spans; ++j) {
    if constexpr (MBAR) {
      mbar_wait(full0 + 8 * (j % NS), (j / NS) & 1);
    } else {
      cp_async_wait<NS - 2>();
      __syncthreads();
    }
    Stage& S = sm.st[j % NS];
    const uint32_t so = uint32_t(j % NS) * uint32_t(sizeof(Stage));
    const int n_s = min(SU, units - SU * j);
    if constexpr (W::MINS) {
#pragma unroll
      for (int x = wn * 32 + lane; x < 16 * MI * SU; x += 32 * WN) {
        const int r = wm * 16 * MI + x / SU, u = x % SU, slot = row_slot<MI>(r);
        auto sum = [&](int c) {  // of the row's chunk c: 16 values
          const uint4 v = *reinterpret_cast<const uint4*>(&S.a[r][16 * (c ^ (r & 7))]);
          constexpr int ones = 0x01010101;
          return __dp4a(int(v.x), ones, __dp4a(int(v.y), ones, __dp4a(int(v.z), ones, __dp4a(int(v.w), ones, 0))));
        };
        const float d = S.da[u][slot];  // products and sum rounded each, as k_gemm_blocks_q8 stores and adds them
        S.da[SU + u][slot] = __fadd_rn(__fmul_rn(d, float(sum(2 * u))), __fmul_rn(d, float(sum(2 * u + 1))));
      }
      asm volatile("bar.sync %0, %1;" ::"r"(1 + wm), "r"(32 * WN) : "memory");
    }
    const int jn = j + NS - 1, kn = jn % NS;  // the span staged meanwhile, its stage
    uint32_t af[MI][4], bf[NI][2];
    // da[2 mi + h]: row g + 8 h of tile mi; fw[u][2 ni + jj]: column 2 t + jj of tile ni in sub-block u; with minimums
    // those, and the rows' d sum p.
    float da[2 * MI], fw[HALVES][2 * NI];
    [[maybe_unused]] float mins[W::MINS ? 2 * NI : 1], ds[W::MINS ? 2 * MI : 1];
    auto load = [&](int s) {  // unit s's fragments and scales
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) ldmatrix_x4_s(af[mi], a_ld[mi] + so + 16 * ((2 * s + ha) ^ x7));
      W::fragments(S.b + wn * 8 * NI, b_ld, so, lane, s, bf);
      lds_floats<2 * MI>(&S.da[s][da_at], da);
#pragma unroll
      for (int u = 0; u < HALVES; ++u) lds_floats<2 * NI>(&S.fw[HALVES * s + u][fw_at], fw[u]);
      if constexpr (W::MINS) {
        lds_floats<2 * MI>(&S.da[SU + s][da_at], ds);
        lds_floats<2 * NI>(&S.fw[SU + s][fw_at], mins);
      }
    };
    auto compute = [&] {
#pragma unroll
      for (int u = 0; u < HALVES; ++u)
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          int C[NI][4];
#pragma unroll
          for (int ni = 0; ni < NI; ++ni)
            if constexpr (HALVES == 1) mma_s8_k32_sums(C[ni], af[mi], bf[ni]);
            else mma_s8_k16_sums(C[ni], af[mi] + 2 * u, bf[ni][u]);
#pragma unroll
          for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              float& v = acc[mi][ni][e];
              v = fmaf(mma_sum_float(C[ni][e]), da[2 * mi + (e >> 1)] * fw[u][2 * ni + (e & 1)], v);
              if constexpr (W::MINS) v = fmaf(ds[2 * mi + (e >> 1)], mins[2 * ni + (e & 1)], v);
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
        if (s == 2 && jn < spans) store_scales(jn);
      }
    }
    if constexpr (!MBAR) {
      cp_async_commit();
      if (jn < spans) store_scales(jn);
    }
    if constexpr (!GLU) {
      if (SU * j + n_s == run_end) {  // a run ends with this span
        fold();
        run_end = run_end_unit(++run + 1);
      }
    }
  }
  if constexpr (GLU) {  // (one run: the launcher's)
    float(*row_max)[WN] = reinterpret_cast<float(*)[WN]>(smem_raw + sizeof(S_t));
    glu_tile_q8(acc, row_max, glu.act, m0, n0, wm, wn, g, t, M, N, glu.q8, glu.q8_d);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  }
#endif
}

// Where a pass's sums go: onto y in `runs` runs, or (GLU) activated to glu.
struct Int8PassOut {
  float* y = nullptr;
  int ldy = 0;
  bool accumulate = false;
  int runs = 1;
  const float* bias = nullptr;
  PassGlu glu;
};
// A pass's launch, its rows in 8 bits in the launch's scratch.
// band(m_tiles, slots): a band's tiles of rows, of m_tiles, where the GPU runs `slots` blocks at once.
template <class W, int BM, int BN, int WM, int WN, int NS, bool MBAR, bool BIAS, bool GLU, class Band>
void launch_int8_pass(const PassWeights<typename W::Scale>& w, int N, int K, int rows, const Int8PassOut& out,
                      bool max_carveout, Band band, const Launch& L) {
  constexpr size_t bytes = int8_pass_bytes<W, BM, BN, WN, NS, GLU>();
  auto* kernel = k_int8_pass<W, BM, BN, WM, WN, NS, MBAR, BIAS, GLU>;
  static const bool ready = set_dynamic_smem(kernel, bytes, max_carveout);
  if (!ready) throw std::runtime_error("int8 pass: the device refused its shared memory");
  static const int slots = resident_blocks(kernel, 32 * WM * WN, bytes);
  const Scratch& sc = scratch(L);
  const int m_tiles = ceil_div(rows, BM), n_tiles = ceil_div(GLU ? 2 * N : N, BN), height = band(m_tiles, slots);
  launch_dependent_smem(kernel, dim3(height, n_tiles, ceil_div(m_tiles, height)), dim3(32 * WM * WN), bytes, L,
                        static_cast<const int8_t*>(sc.q8), static_cast<const float*>(sc.q8_scale), w, N, K, out.y,
                        out.ldy, rows, int(out.accumulate), out.runs, out.bias, out.glu);
}

}  // namespace
}  // namespace flyx::cuda
