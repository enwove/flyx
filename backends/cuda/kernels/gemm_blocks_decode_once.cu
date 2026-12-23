// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Decode-once + exact block-scaled int8 GEMM for large prefill passes on GGML block weights of 256 values
// (kSub=32: IQ3_XXS, IQ3_S, IQ4_XS, IQ2_XXS, IQ1_S, and Q4_K and Q5_K, which have a minimum; kSub=16: IQ2_S, IQ2_XS,
// Q3_K, Q6_K, IQ1_M).
//
// Stage 1 (k_decode_once<F>) decodes the packed weight matrix [N, K] once per pass into contiguous int8 codes
// [N][K] and per-subblock float32 scales [N][K/kSub] in the prefill workspace (Scratch::w_stage_q8 / w_stage_scale),
// for the types with a minimum its factors [N][K/kSub] after them (gemm_blocks_decode_once_planes), reusing
// F::tables / block_load<F> / F::share / F::codes / F::factors verbatim from gemm_blocks_types.cuh.  Q4_K's codes
// are its blocks' own 4-bit values, which stage 2 reads where they are (codes_in_blocks): its stage 1 writes the
// factors alone.
// Stage 2 (k_gemm_q8_f32_pass) runs L2-swizzled cp.async + mbarrier (sm_90+) / barrier (<sm_90) int8 tensor-core
// tiles on 128x128, 16 warps of 32x32 (8 of 64x32 for the types with a minimum), with exact float32 sub-block
// scaling and the exact same runs-of-K partition as k_gemm_blocks_q8, guaranteeing 0 bit diffs vs
// k_gemm_blocks_q8 (Gate 4: speculation never changes output).
//
// An MLP's gate|up pass with the activation in stage 2's epilogue (GLU, gemm_blocks_decode_once_glu): a tile is 64
// columns of gate and the same 64 of up in 8-column groups that alternate (glu_row), so a thread's sums ni (gate) and
// ni + 1 (up) are one output's; after the last span, eval_glu_act of each pair and the rows in 8 bits as swiglu_split
// leaves a pass's for the down projection (a group of 32 outputs, two warps' columns: its largest magnitude / 127, each
// warp's through shared memory, and the codes q8_of gives), as gemm_q8_0_pass_glu writes them on its tiles.
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/mbarrier.cuh"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/launchers/vision.cuh"
#include "flyx/gemm_tables.inc"

namespace flyx::cuda {
namespace {

constexpr int kDecodeOnceWindow = 256;  // k_gemm_blocks_q8's window: runs start at multiples of it

// A type whose blocks hold its codes as 4-bit values from 0, each 64 weights' 32 bytes the low nibbles then the high
// ones (Q4_K): stage 2 copies a span's bytes from the blocks and takes a unit's nibbles out of them, so stage 1
// writes no codes.  A span of 4 units is half a block: 64 bytes at 16 + 64 (span & 1) of block span / 2.
__host__ __device__ constexpr bool codes_in_blocks(int dtype) { return dtype == FLYX_DT_GGML_Q4_K; }
constexpr int kQ4kBlockBytes = 144, kQ4kCodesAt = 16;
static_assert(FQ4_K::kBytes == kQ4kBlockBytes, "Q4_K's block");

size_t decode_once_l2_bytes() {
  static const size_t l2 = [] {
    int dev = 0, bytes = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&bytes, cudaDevAttrL2CacheSize, dev) == cudaSuccess && bytes > 0)
      return size_t(bytes);
    return size_t(0);
  }();
  return l2;
}

__device__ __forceinline__ void mma_s8_k16_zero(int* d, uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

// ---- Stage 1: Decode-Once Packed GGML Blocks -> int8 [N][K] + float32 [N][K/F::kSub] ---------------------------
// 4 consecutive lanes (t = lane & 3) cooperate on one 256-weight superblock (matching F::share's warp shuffle).
// Each superblock writes 8 coalesced 32-byte sectors (4 lanes x 8 bytes) of int8 codes and 8 (kSub=32) or 16
// (kSub=16) float32 scales.  All 32 lanes of every warp remain active through F::share (clamping out-of-range
// blocks to block 0 and predicating stores).
template <class F>
__global__ void __launch_bounds__(256, 2)
    k_decode_once(Tables T, const uint8_t* __restrict__ W, const uint16_t* __restrict__ D, size_t total_blocks,
                  int8_t* __restrict__ out_q8, float* __restrict__ out_scale, float* __restrict__ out_min) {
  constexpr bool MINS = F::kFlatRun != 0;
  static_assert(F::kValues == 256 && (F::kSub == 32 || F::kSub == 16) && (!MINS || F::kSub == 32),
                "k_decode_once requires 256-weight block types with kSub 32 or 16 (32 where they have a minimum)");
  pdl_trigger();
  __shared__ __align__(16) typename F::Local local;
  F::tables(T, local);
  __syncthreads();
  // The staging buffers (Scratch::w_stage_q8 / w_stage_scale) are one allocation every decode-once matrix of a pass
  // shares, stream-ordered: this kernel writes what the previous matrix's k_gemm_q8_f32_pass reads, and that kernel
  // calls pdl_trigger() on entry, so under PDL this one may start while it still runs.  Nothing below (a weight, a
  // store to the staging) may run before pdl_wait(): it returns once the grid before this one has completed and
  // flushed, and that grid in turn ran its own pdl_wait() before it read the staging, so completion chains back through
  // every earlier kernel (the activations stage 2 reads come from before it).  Only the table set-up above, which
  // reads nothing an earlier kernel wrote, overlaps the tail of the kernel before.
  pdl_wait();

  const int tid = int(threadIdx.x), lane = tid & 31, t = lane & 3;
  const size_t blocks_per_cta = size_t(blockDim.x >> 2);  // 64 superblocks per CTA per step
  const size_t step = size_t(gridDim.x) * blocks_per_cta;
  const size_t first = size_t(blockIdx.x) * blocks_per_cta + size_t(tid >> 2);
  const size_t limit = ((total_blocks + 7) / 8) * 8;  // whole-warp bound so F::share never diverges
  for (size_t blk = first; blk < limit; blk += step) {
    const bool in = blk < total_blocks;
    const size_t at = in ? blk : size_t(0);
    const typename F::Raw raw = block_load<F>(W, D, at, t);
    const uint32_t ds = block_scales_word<F>(W, D, at);
    const typename F::Lane ln = F::share(raw, t, lane);
    const float d0 = scale_bits<F>(ds & 0xFFFFu);
    const float d1 = F::kScales > 1 ? scale_bits<F>(ds >> 16) : 0.f;
#pragma unroll
    for (int G = 0; G < 8; ++G) {
      uint32_t w[2];
      F::codes(T, local, ln, G, w);
      float f, m;
      F::factors(ln, G, d0, d1, &f, &m);
      if (in) {
        if constexpr (!codes_in_blocks(F::kDtype))
          *reinterpret_cast<uint2*>(out_q8 + (blk << 8) + 32 * G + 8 * t) = make_uint2(w[0], w[1]);
        if constexpr (F::kSub == 32) {
          if (!t) {
            out_scale[(blk << 3) + G] = f;
            if constexpr (MINS) out_min[(blk << 3) + G] = m;
          }
        } else {
          if (!(t & 1)) out_scale[(blk << 4) + 2 * G + (t >> 1)] = f;
        }
      }
    }
  }
}

// ---- Stage 2: L2-Swizzled Block-Scaled Int8 GEMM (Exact FP32 Scales) --------------------------------------------
// da: a span's row scales, SU rows of the tile's rows; with a minimum (MINS) each row's d sum p after them.  fw: its
// scales, SU * HALVES rows of the tile's columns; with a minimum its minimums after them.
template <int BM, int BN, int NS, int SU, int SUB, bool MINS>
struct DecodeOnceSmem {
  static constexpr int HALVES = 32 / SUB;
  struct Stage {
    alignas(16) int8_t a[BM][SU * 32];
    alignas(16) int8_t b[BN][SU * 32];
    alignas(16) float da[(MINS ? 2 : 1) * SU][BM];
    alignas(16) float fw[(MINS ? 2 : 1) * SU * HALVES][BN];
  };
  Stage st[NS];
  uint64_t full[NS], empty[NS];
};

// Where a gate|up pass's activated rows go (GLU): int8 [M][I] and a scale a group of 32, [M][I / 32]; the activation a
// flyx_moe_act of eval_glu_act's.
struct DecodeOnceGlu {
  int8_t* q8 = nullptr;
  float* q8_d = nullptr;
  int act = 0;
};

template <int MI>
__device__ __forceinline__ int do_row_slot(int r) {
  const int o = r % (16 * MI);
  return r - o + (o & 7) * 2 * MI + (o >> 3);
}
template <int NI>
__device__ __forceinline__ int do_col_slot(int c) {
  const int o = c % (8 * NI);
  return c - o + ((o & 7) >> 1) * 2 * NI + (o >> 3) * 2 + (o & 1);
}
__device__ __forceinline__ void do_ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
template <int n>
__device__ __forceinline__ void do_lds_floats(const float* p, float* v) {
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

// Note: A, d_a, W, d_w are intentionally NOT __restrict__ (device.cuh pdl_wait rule: outputs of prior kernels
// must not be hoisted ahead of pdl_wait() via read-only cache / __restrict__).
// With a minimum (MINS, kSub 32), a sub-block's part is k_gemm_blocks_q8's: d (f sum c p) then (d sum p) m, where
// d sum p is the row's scale times each 16 values' sum, the two added (its store_rows and step); the minimums are
// d_w's second plane, N * K / 32 floats on.  A span's d sum p are made once a row and unit, by the warps of the rows'
// band from the span's rows in shared memory, then shared at the band's barrier.  BLOCKS (codes_in_blocks): W
// is the blocks, rows of K / 256 blocks, and a span's codes are its 64 bytes of each row's block.  GLU: W is gate's
// N / 2 rows then up's, the sums one run, and the rows in 8 bits go to glu (y unused); each row's largest magnitude in
// each warp's columns, [BM][WN] floats, follows the stages in shared memory.
template <int BM, int BN, int WM, int WN, int NS, int SU, int SUB, bool MBAR, bool MINS, bool BLOCKS, bool GLU>
__global__ void __launch_bounds__(32 * WM * WN, 1)
    k_gemm_q8_f32_pass(const int8_t* A, const float* d_a, const int8_t* W, const float* d_w, int N, int K, float* y,
                       int ldy, int M, int accumulate, int runs, int swizzle_m, DecodeOnceGlu glu) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  if constexpr (MBAR) {
    __trap();
  } else {
#endif
  constexpr int NTH = 32 * WM * WN, MI = BM / (16 * WM), NI = BN / (8 * WN), CH = SU * 2, ROW = SU * 32;
  constexpr int HALVES = 32 / SUB, FWS = SU * HALVES, PL = MINS ? 2 : 1;
  static_assert(MI >= 1 && NI >= 2 && NI % 2 == 0, "the tile");
  static_assert(CH % 8 == 0 && (SUB == 32 || SUB == 16) && (!MINS || SUB == 32), "swizzle and subblock size");
  static_assert(SU >= 3 && kDecodeOnceWindow / 32 % SU == 0, "three parts of staging; runs end with a span");
  static_assert(!BLOCKS || (SU == 4 && SUB == 32), "a span of codes in the blocks is half a block");
  static_assert(!GLU || (NI == 4 && WN % 2 == 0), "GLU: a warp 16 outputs, two warps a group of 32");
  // A row's 16-byte chunks of codes a span: SU * 2 int8 ones, or SU of the blocks' nibbles (64 bytes, swizzled by
  // (row >> 1) & 3 so that 8 rows' ldmatrix reads take every bank once).
  constexpr int CHB = BLOCKS ? SU : CH, ROWB = 16 * CHB;
  using S_t = DecodeOnceSmem<BM, BN, NS, SU, SUB, MINS>;
  using Stage = typename S_t::Stage;
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S_t*>(smem_raw);

  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, wm = warp / WN, wn = warp % WN;
  const int g = lane >> 2, t = lane & 3;
  const int m_tiles = (M + BM - 1) / BM, n_tiles = (N + BN - 1) / BN;
  const int linear = int(blockIdx.x);
  const int full_bands = m_tiles / swizzle_m;
  const int tiles_per_band = swizzle_m * n_tiles;
  int tm, tn;
  if (linear < full_bands * tiles_per_band) {
    const int band = linear / tiles_per_band, rem = linear - band * tiles_per_band;
    tn = rem / swizzle_m;
    tm = band * swizzle_m + (rem - tn * swizzle_m);
  } else {
    const int rem = linear - full_bands * tiles_per_band, rem_m = m_tiles - full_bands * swizzle_m;
    tn = rem / rem_m;
    tm = full_bands * swizzle_m + (rem - tn * rem_m);
  }
  const int m0 = tm * BM, n0 = tn * BN;
  const int units = K >> 5, w_units = K / SUB, spans = (units + SU - 1) / SU;
  auto w_row = [&](int r) { return GLU ? glu_row(n0 + r, N >> 1) : n0 + r; };  // the tile's column r's weight row

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  constexpr int RA = (BM * CH + NTH - 1) / NTH, RB = (BN * CHB + NTH - 1) / NTH;
  constexpr int PA = (BM * SU + NTH - 1) / NTH, PB = (BN * PL * FWS + NTH - 1) / NTH;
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
    const bool in = x < BN * CHB && n0 + r < N;
    b_c[i] = x < BN * CHB ? (in ? c : CHB) : 2 * CHB;
    if constexpr (BLOCKS) {
      b_dst[i] = r * ROWB + 16 * (c ^ ((r >> 1) & 3));
      b_src[i] = W + size_t(in ? w_row(r) : 0) * (K / 256) * kQ4kBlockBytes + kQ4kCodesAt + 16 * c;
    } else {
      b_dst[i] = r * ROW + 16 * (c ^ (r & 7));
      b_src[i] = W + size_t(in ? w_row(r) : 0) * K + 16 * c;
    }
  }

  auto stage_part = [&](int j, int part) {
    Stage& S = sm.st[j % NS];
    const int n_s = min(SU, units - SU * j);
    const int n_fw = min(FWS, w_units - FWS * j);
    if (part == 0) {
#pragma unroll
      for (int i = 0; i < PB; ++i) {
        const int x = tid + i * NTH, r = x / (PL * FWS), v = x % (PL * FWS), u = v % FWS;
        if (BN * PL * FWS % NTH == 0 || x < BN * PL * FWS) {
          const bool ok = n0 + r < N && u < n_fw;
          const size_t at = size_t(v / FWS) * N * w_units + size_t(w_row(r)) * w_units + size_t(FWS) * j + u;
          cp_async4(&S.fw[v][do_col_slot<NI>(r)], d_w + (ok ? at : 0), ok);
        }
      }
#pragma unroll
      for (int i = 0; i < PA; ++i) {
        const int x = tid + i * NTH, r = x / SU, u = x % SU;
        if (BM * SU % NTH == 0 || x < BM * SU) {
          const bool ok = m0 + r < M && u < n_s;
          cp_async4(&S.da[u][do_row_slot<MI>(r)], d_a + (ok ? size_t(m0 + r) * units + size_t(SU) * j + u : 0), ok);
        }
      }
    } else if (part == 1) {
#pragma unroll
      for (int i = 0; i < RA; ++i)
        if (BM * CH % NTH == 0 || a_c[i] < 2 * CH)
          cp_async16(&S.a[0][0] + a_dst[i], a_src[i] + size_t(ROW) * j, a_c[i] < 2 * n_s);
    } else {
#pragma unroll
      for (int i = 0; i < RB; ++i) {
        if (BN * CHB % NTH != 0 && b_c[i] >= 2 * CHB) continue;
        if constexpr (BLOCKS)  // chunk c: units 2 (c / 2) and the next
          cp_async16(&S.b[0][0] + b_dst[i], b_src[i] + size_t(j / 2) * kQ4kBlockBytes + 64 * (j & 1),
                     2 * (b_c[i] / 2) < n_s);
        else
          cp_async16(&S.b[0][0] + b_dst[i], b_src[i] + size_t(ROW) * j, b_c[i] < 2 * n_s);
      }
    }
  };

  const int windows = (K + kDecodeOnceWindow - 1) / kDecodeOnceWindow;
  auto run_end_unit = [&](int i) { return min(i * windows / runs * kDecodeOnceWindow, K) >> 5; };
  [[maybe_unused]] int run = 0, run_end = run_end_unit(1);
  [[maybe_unused]] const bool pairs = !(ldy & 1) && !(N & 1) && !(reinterpret_cast<uintptr_t>(y) & 7);
  [[maybe_unused]] auto fold = [&] {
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
                const float2 prev = *reinterpret_cast<const float2*>(dst);
                o.x = prev.x + v0;
                o.y = prev.y + v1;
              }
              *reinterpret_cast<float2*>(dst) = o;
            }
          } else {
            if (r < M && c < N) dst[0] = (run == 0 && !accumulate) ? v0 : dst[0] + v0;
            if (r < M && c + 1 < N) dst[1] = (run == 0 && !accumulate) ? v1 : dst[1] + v1;
          }
          v0 = v1 = 0.f;
        }
      }
  };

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

  if constexpr (MBAR) {
    if (tid == 0) {
#pragma unroll
      for (int k = 0; k < NS; ++k) {
        mbar_init(full0 + 8 * k, NTH);
        mbar_init(empty0 + 8 * k, NTH);
      }
      mbar_init_fence();
    }
    __syncthreads();
  }
  pdl_wait();
#pragma unroll
  for (int p = 0; p < NS - 1; ++p) {
    if (p < spans) {
#pragma unroll
      for (int part = 0; part < 3; ++part) stage_part(p, part);
    }
    if constexpr (MBAR) {
      if (p < spans) mbar_arrive_copies(full0 + 8 * p);
    } else {
      cp_async_commit();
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
    if constexpr (MINS) {
      Stage& span = sm.st[j % NS];
#pragma unroll
      for (int x = wn * 32 + lane; x < 16 * MI * SU; x += 32 * WN) {
        const int r = wm * 16 * MI + x / SU, u = x % SU, slot = do_row_slot<MI>(r);
        const uint4 v0 = *reinterpret_cast<const uint4*>(&span.a[r][16 * ((2 * u) ^ (r & 7))]);
        const uint4 v1 = *reinterpret_cast<const uint4*>(&span.a[r][16 * ((2 * u + 1) ^ (r & 7))]);
        const int s0 = __dp4a(int(v0.x), 0x01010101, __dp4a(int(v0.y), 0x01010101,
                              __dp4a(int(v0.z), 0x01010101, __dp4a(int(v0.w), 0x01010101, 0))));
        const int s1 = __dp4a(int(v1.x), 0x01010101, __dp4a(int(v1.y), 0x01010101,
                              __dp4a(int(v1.z), 0x01010101, __dp4a(int(v1.w), 0x01010101, 0))));
        const float d = span.da[u][slot];  // products and sum rounded each, as k_gemm_blocks_q8 stores and adds them
        span.da[SU + u][slot] = __fadd_rn(__fmul_rn(d, float(s0)), __fmul_rn(d, float(s1)));
      }
      asm volatile("bar.sync %0, %1;" ::"r"(1 + wm), "r"(32 * WN) : "memory");
    }
    const int jn = j + NS - 1, kn = jn % NS;
    uint32_t af[MI][4], bf[NI][2];
    float da[2 * MI];
    float fw[HALVES][2 * NI];
    [[maybe_unused]] float mw[MINS ? HALVES : 1][2 * NI], ds[MINS ? 2 * MI : 1];  // the minimums; each row's d sum p
    auto load = [&](int s) {
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) do_ldsm_x4(af[mi], a_ld[mi] + so + 16 * ((2 * s + ha) ^ x7));
#pragma unroll
      for (int p = 0; p < NI / 2; ++p) {
        uint32_t q[4];
        if constexpr (BLOCKS) {  // unit s: the nibbles s & 1 of its pair's 32 bytes, codes 0 to 15 in place
          do_ldsm_x4(q, b_ld[p] + so + 16 * ((2 * (s >> 1) + hb) ^ (x7 >> 1)));
#pragma unroll
          for (int k = 0; k < 4; ++k) q[k] = (q[k] >> (4 * (s & 1))) & 0x0F0F0F0Fu;
        } else {
          do_ldsm_x4(q, b_ld[p] + so + 16 * ((2 * s + hb) ^ x7));
        }
        bf[2 * p][0] = q[0];
        bf[2 * p][1] = q[1];
        bf[2 * p + 1][0] = q[2];
        bf[2 * p + 1][1] = q[3];
      }
      do_lds_floats<2 * MI>(&S.da[s][da_at], da);
#pragma unroll
      for (int u = 0; u < HALVES; ++u) do_lds_floats<2 * NI>(&S.fw[HALVES * s + u][fw_at], fw[u]);
      if constexpr (MINS) {
        do_lds_floats<2 * MI>(&S.da[SU + s][da_at], ds);
#pragma unroll
        for (int u = 0; u < HALVES; ++u) do_lds_floats<2 * NI>(&S.fw[FWS + HALVES * s + u][fw_at], mw[u]);
      }
    };
    auto compute = [&] {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
      constexpr bool from_zero = true;
#else
      constexpr bool from_zero = false;
#endif
#pragma unroll
      for (int u = 0; u < HALVES; ++u) {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          int C[NI][4];
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            if constexpr (from_zero) {
              if constexpr (SUB == 32) mma_s8_k32_zero(C[ni], af[mi], bf[ni]);
              else mma_s8_k16_zero(C[ni], af[mi][2 * u], af[mi][2 * u + 1], bf[ni][u]);
            } else {
              C[ni][0] = C[ni][1] = C[ni][2] = C[ni][3] = kMagicBits;
              if constexpr (SUB == 32) mma_s8_k32(C[ni], af[mi], bf[ni]);
              else mma_s8_k16(C[ni], af[mi][2 * u], af[mi][2 * u + 1], bf[ni][u]);
            }
          }
#pragma unroll
          for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float d = da[2 * mi + (e >> 1)] * fw[u][2 * ni + (e & 1)];
              const float sum = from_zero ? __int2float_rn(C[ni][e]) : __int_as_float(C[ni][e]) - kMagic;
              acc[mi][ni][e] = fmaf(sum, d, acc[mi][ni][e]);
              if constexpr (MINS)
                acc[mi][ni][e] = fmaf(ds[2 * mi + (e >> 1)], mw[u][2 * ni + (e & 1)], acc[mi][ni][e]);
            }
        }
      }
    };
#pragma unroll
    for (int s = 0; s < SU; ++s) {
      if (s < n_s) load(s);
      if constexpr (MBAR) {
        if (s == SU - 1) mbar_arrive(empty0 + 8 * (j % NS));
        if (s == 0 && jn < spans && jn >= NS) mbar_wait(empty0 + 8 * kn, (jn / NS - 1) & 1);
      }
      if (s < 3 && jn < spans) stage_part(jn, s);
      if constexpr (MBAR) {
        if (s == 2 && jn < spans) mbar_arrive_copies(full0 + 8 * kn);
      }
      if (s < n_s) compute();
    }
    if constexpr (!MBAR) cp_async_commit();
    if constexpr (!GLU) {
      if (SU * j + n_s == run_end) {
        fold();
        run_end = run_end_unit(++run + 1);
      }
    }
  }
  if constexpr (GLU) {  // (one run: the launcher's)
    // This thread's 2 MI rows x NI / 2 outputs (sums ni gate, ni + 1 up); a row's largest magnitude of the warp's 16.
    float(*row_max)[WN] = reinterpret_cast<float(*)[WN]>(smem_raw + sizeof(S_t));
    float m[MI][2];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int p = 0; p < NI / 2; ++p)
#pragma unroll
          for (int jj = 0; jj < 2; ++jj)
            acc[mi][2 * p][2 * h + jj] =
                eval_glu_act(glu.act, false, acc[mi][2 * p][2 * h + jj], acc[mi][2 * p + 1][2 * h + jj]);
        float v = fmaxf(fabsf(acc[mi][0][2 * h]), fabsf(acc[mi][0][2 * h + 1]));
#pragma unroll
        for (int p = 1; p < NI / 2; ++p)
          v = fmaxf(v, fmaxf(fabsf(acc[mi][2 * p][2 * h]), fabsf(acc[mi][2 * p][2 * h + 1])));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));  // the row's four lanes
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
        m[mi][h] = v;
        if (t == 0) row_max[wm * 16 * MI + mi * 16 + g + 8 * h][wn] = v;
      }
    __syncthreads();
    const int I = N >> 1, c0 = glu_col(n0 + wn * 8 * NI);  // the warp's first output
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
          const int qa = q8_of(acc[mi][2 * p][2 * h], dg), qb = q8_of(acc[mi][2 * p][2 * h + 1], dg);
          *reinterpret_cast<uint16_t*>(glu.q8 + size_t(r) * I + c) =
              static_cast<uint16_t>(static_cast<uint8_t>(qa) | (static_cast<uint16_t>(static_cast<uint8_t>(qb)) << 8));
        }
        if (t == 0 && !(wn & 1)) glu.q8_d[size_t(r) * (I >> 5) + (c0 >> 5)] = dg;
      }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  }
#endif
}

// CTA order of stage 2: a band of `swizzle_m` consecutive 128-row tiles of the activations is taken against every N
// tile before the next band (the band and tn mapping at the top of k_gemm_q8_f32_pass).  Each activation tile (a_tile: 128 rows of int8 codes plus a
// float scale per 32 values) is then read by every N tile of its band, and a CTA wave of resident CTAs shares one
// weight tile among `swizzle_m` CTAs: the band's activations must stay in the L2 while the wave streams the weights,
// so a taller band is better until the L2 cannot hold it.  The wave is one CTA a SM by shared memory, not by the
// launch bound (`__launch_bounds__(.., 1)` is a minimum the compiler plans registers for, no cap on residency): a
// CTA's DecodeOnceSmem is 73,760 bytes (SUB 32), 77,856 (SUB 16) or 81,952 (with a minimum), 2,048 more with an
// activation (GLU), and the driver keeps 1 KiB of each CTA's, so two need at least 149,568 bytes against the 102,400 of
// an sm_120 SM (100 KiB).
//
// What the budget is made of (no sweep of it was run: the order of tiles moves no bit, each tile's sums are the
// same, and the crossovers in the GPU's table were measured with this rule):
//  * the band's activations, swizzle_m x a_tile (Qwen3.8's K = 5,120: 0.70 MiB a tile; K = 17,408: 2.39 MiB);
//  * the wave's weight tiles, (SMs / swizzle_m) x 0.70 to 0.78 MiB (K = 5,120): about 3 MiB for a band of 16 on 70 SMs;
//  * the 128 x 128 float outputs in flight (64 KiB a CTA, 4.4 MiB for 70) and the next bands' lines the hardware
//    fetches ahead.
// Those last two and the L2's hashed placement (a reuse set fills sets unevenly, so it holds less than its nominal
// size) leave the activations under half of the L2: 45% of it, a power-of-two band.  On the RTX 5070 Ti (48 MiB L2:
// 21.6 MiB) K = 5,120 takes a band of 16 tiles (11.25 MiB) and K = 17,408 a band of 8 (19.1 MiB).
constexpr size_t kSwizzleL2Percent = 45;

int choose_swizzle_m(int M, int K) {
  const int m_tiles = ceil_div(M, 128);
  const size_t l2 = decode_once_l2_bytes();
  if (l2 == 0) return 1;
  const size_t a_tile = size_t(128) * (size_t(K) + size_t(K / 32) * sizeof(float));
  const size_t budget = (l2 * kSwizzleL2Percent) / 100;
  int cap = 1;
  while (size_t(cap * 2) * a_tile <= budget && cap * 2 <= m_tiles) cap *= 2;
  return std::max(1, std::min(cap, m_tiles));
}

template <class F>
void launch_decode(const BlockMat& W, int K, int8_t* out_q8, float* out_scale, const Launch& L) {
  if constexpr (codes_in_blocks(F::kDtype)) out_q8 = nullptr;
  // the minimums' plane after the scales' (gemm_blocks_decode_once_planes)
  float* out_min = F::kFlatRun ? out_scale + size_t(W.rows) * size_t(K / F::kSub) : nullptr;
  const size_t total_blocks = size_t(W.rows) * size_t(K / 256);
  if (total_blocks == 0) return;
  static const int resident = resident_blocks(k_decode_once<F>, 256, 0);
  const int grid = std::max(1, std::min(resident, int(ceil_div(int(std::min<size_t>(total_blocks, INT_MAX)), 64))));
  // Note: when total_blocks > INT_MAX (never on current models), resident caps grid anyway.
  launch_dependent(k_decode_once<F>, dim3(grid), dim3(256), L, block_tables(), W.data, W.scales, total_blocks, out_q8,
                   out_scale, out_min);
}

int gemm_blocks_decode_once_sub(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ3_XXS:
    case FLYX_DT_GGML_IQ3_S:
    case FLYX_DT_GGML_IQ4_XS:
    case FLYX_DT_GGML_IQ2_XXS:
    case FLYX_DT_GGML_IQ1_S:
    case FLYX_DT_GGML_Q4_K:
    case FLYX_DT_GGML_Q5_K: return 32;
    case FLYX_DT_GGML_IQ2_S:
    case FLYX_DT_GGML_IQ2_XS:
    case FLYX_DT_GGML_Q3_K:
    case FLYX_DT_GGML_Q6_K:
    case FLYX_DT_GGML_IQ1_M: return 16;
    default: return 0;
  }
}

// The planes of factors a row keeps a sub-block: its scale, and for the types with a minimum the minimum.
int gemm_blocks_decode_once_planes(int dtype) {
  return dtype == FLYX_DT_GGML_Q4_K || dtype == FLYX_DT_GGML_Q5_K ? 2 : 1;
}

template <int SUB, bool MBAR, bool MINS, bool BLOCKS, bool GLU>
void launch_stage2(const int8_t* A, const float* d_a, const int8_t* W, const float* d_w, int N, int K, float* y,
                   int ldy, int rows, bool accumulate, int runs, const DecodeOnceGlu& glu, const Launch& L) {
  // With a minimum, 8 warps of 64 x 32: a thread's minimums and row sums beside its sums take more than the 128
  // registers 16 warps leave each, and of 8 warps' shapes this one reads the fewest scales a tensor-core product.
  constexpr int WM = MINS ? 2 : 4, WN = 4;
  using S_t = DecodeOnceSmem<128, 128, 2, 4, SUB, MINS>;
  constexpr size_t bytes = sizeof(S_t) + (GLU ? sizeof(float) * 128 * WN : 0);  // GLU: each row's largest magnitudes
  auto* kernel = k_gemm_q8_f32_pass<128, 128, WM, WN, 2, 4, SUB, MBAR, MINS, BLOCKS, GLU>;
  static const bool ready = set_dynamic_smem(kernel, bytes, true);
  if (!ready) throw std::runtime_error("gemm_blocks_decode_once: the device refused its shared memory");
  const int sw = choose_swizzle_m(rows, K);
  const int total_tiles = ceil_div(rows, 128) * ceil_div(N, 128);
  launch_dependent_smem(kernel, dim3(total_tiles), dim3(32 * WM * WN), bytes, L, A, d_a, W, d_w, N, K, y, ldy, rows,
                        int(accumulate), runs, sw, glu);
}

using Stage2 = void (*)(const int8_t*, const float*, const int8_t*, const float*, int, int, float*, int, int, bool, int,
                        const DecodeOnceGlu&, const Launch&);

// Stage 2's instance for a type: its sub-block, whether it has a minimum and keeps its codes in its blocks.
template <bool GLU>
Stage2 stage2_of(int dtype, bool mb) {
  const int sub = gemm_blocks_decode_once_sub(dtype);
  if (sub == 16) return mb ? launch_stage2<16, true, false, false, GLU> : launch_stage2<16, false, false, false, GLU>;
  if (codes_in_blocks(dtype))
    return mb ? launch_stage2<32, true, true, true, GLU> : launch_stage2<32, false, true, true, GLU>;
  if (gemm_blocks_decode_once_planes(dtype) == 2)
    return mb ? launch_stage2<32, true, true, false, GLU> : launch_stage2<32, false, true, false, GLU>;
  return mb ? launch_stage2<32, true, false, false, GLU> : launch_stage2<32, false, false, false, GLU>;
}

}  // namespace

bool gemm_blocks_decode_once_supported(int dtype, int K) {
  return gemm_blocks_decode_once_sub(dtype) > 0 && K > 0 && K % 256 == 0;
}

size_t gemm_blocks_decode_once_codes_bytes(int dtype, int N, int K) {
  if (!gemm_blocks_decode_once_supported(dtype, K) || N <= 0 || codes_in_blocks(dtype)) return 0;
  return size_t(N) * size_t(K);
}

size_t gemm_blocks_decode_once_scales_bytes(int dtype, int N, int K) {
  const int sub = gemm_blocks_decode_once_sub(dtype);
  if (sub == 0 || N <= 0 || K <= 0 || K % 256 != 0) return 0;
  return size_t(N) * size_t(K / sub) * size_t(gemm_blocks_decode_once_planes(dtype)) * sizeof(float);
}

int gemm_blocks_decode_once_min_rows(int tuning, int dtype, int N, int K) {
  if (tuning < 0 || !gemm_blocks_decode_once_supported(dtype, K) || N <= 0) return INT_MAX;
  for (int i = 0; i < tables::kBlocksDecodeOnceCount; ++i) {
    const auto& r = tables::kBlocksDecodeOnce[i];
    if (r.sku == tuning && r.dtype == dtype && (r.n == 0 || r.n == N) && (r.k == 0 || r.k == K)) return r.min_rows;
  }
  return INT_MAX;
}

bool gemm_blocks_decode_once_takes(int tuning, const BlockMat& W, int K, int rows, const Scratch* sc) {
  if (!W.q8 || !sc || !sc->w_stage_scale) return false;
  if (rows < gemm_blocks_decode_once_min_rows(tuning, W.dtype, W.rows, K)) return false;
  const size_t codes = gemm_blocks_decode_once_codes_bytes(W.dtype, W.rows, K);
  return (codes == 0 || (sc->w_stage_q8 && sc->w_stage_q8_cap >= codes)) &&
         sc->w_stage_scale_cap >= gemm_blocks_decode_once_scales_bytes(W.dtype, W.rows, K);
}

namespace {
// Stage 1 into the launch's staging: the codes (none where the blocks hold them) and the factors.
void decode_weights(const BlockMat& W, int K, const Launch& L) {
  if (!gemm_blocks_decode_once_supported(W.dtype, K))
    throw std::runtime_error("gemm_blocks_decode_once: unsupported block type or K");
  const Scratch& sc = scratch(L);
  const size_t need_q8 = gemm_blocks_decode_once_codes_bytes(W.dtype, W.rows, K);
  const size_t need_sc = gemm_blocks_decode_once_scales_bytes(W.dtype, W.rows, K);
  if ((need_q8 > 0 && (!sc.w_stage_q8 || sc.w_stage_q8_cap < need_q8)) || !sc.w_stage_scale ||
      sc.w_stage_scale_cap < need_sc)
    throw std::runtime_error("gemm_blocks_decode_once: weight staging buffer missing or too small");

  switch (W.dtype) {
    case FLYX_DT_GGML_IQ3_XXS: launch_decode<FIQ3_XXS>(W, K, sc.w_stage_q8, sc.w_stage_scale, L); break;
    case FLYX_DT_GGML_IQ3_S: launch_decode<FIQ3_S>(W, K, sc.w_stage_q8, sc.w_stage_scale, L); break;
    case FLYX_DT_GGML_IQ4_XS: launch_decode<FIQ4_XS>(W, K, sc.w_stage_q8, sc.w_stage_scale, L); break;
    case FLYX_DT_GGML_IQ2_XXS: launch_decode<FIQ2_XXS>(W, K, sc.w_stage_q8, sc.w_stage_scale, L); break;
    case FLYX_DT_GGML_IQ1_S: launch_decode<FIQ1_S>(W, K, sc.w_stage_q8, sc.w_stage_scale, L); break;
    case FLYX_DT_GGML_IQ2_S: launch_decode<FIQ2_S>(W, K, sc.w_stage_q8, sc.w_stage_scale, L); break;
    case FLYX_DT_GGML_IQ2_XS: launch_decode<FIQ2_XS>(W, K, sc.w_stage_q8, sc.w_stage_scale, L); break;
    case FLYX_DT_GGML_Q3_K: launch_decode<FQ3_K>(W, K, sc.w_stage_q8, sc.w_stage_scale, L); break;
    case FLYX_DT_GGML_Q6_K: launch_decode<FQ6_K>(W, K, sc.w_stage_q8, sc.w_stage_scale, L); break;
    case FLYX_DT_GGML_IQ1_M: launch_decode<FIQ1_M>(W, K, sc.w_stage_q8, sc.w_stage_scale, L); break;
    case FLYX_DT_GGML_Q4_K: launch_decode<FQ4_K>(W, K, sc.w_stage_q8, sc.w_stage_scale, L); break;
    case FLYX_DT_GGML_Q5_K: launch_decode<FQ5_K>(W, K, sc.w_stage_q8, sc.w_stage_scale, L); break;
    default: throw std::runtime_error("gemm_blocks_decode_once: unsupported block type");
  }
}

// The codes stage 2 reads: the blocks themselves, or stage 1's.
const int8_t* stage2_codes(const BlockMat& W, const Scratch& sc) {
  return codes_in_blocks(W.dtype) ? reinterpret_cast<const int8_t*>(W.data) : sc.w_stage_q8;
}
}  // namespace

void gemm_blocks_decode_once(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L,
                             int runs, const float* bias) {
  decode_weights(W, K, L);
  const Scratch& sc = scratch(L);
  const int n_runs = runs > 0 ? std::min(runs, (K + kDecodeOnceWindow - 1) / kDecodeOnceWindow)
                              : gemm_blocks_q8_runs(opts(L).tuning, W.rows, K);
  stage2_of<false>(W.dtype, sm90_or_newer())(sc.q8, sc.q8_scale, stage2_codes(W, sc), sc.w_stage_scale, W.rows, K, y,
                                             ldy, rows, accumulate, n_runs, DecodeOnceGlu{}, L);
  if (bias) add_bias(y, ldy, bias, rows, W.rows, L.st);
}

bool gemm_blocks_decode_once_glu_takes(int tuning, const BlockMat& W, int K, int I) {
  return W.rows == 2 * I && I % 64 == 0 && gemm_blocks_decode_once_supported(W.dtype, K) &&
         gemm_blocks_q8_runs(tuning, W.rows, K) == 1;
}

void gemm_blocks_decode_once_glu(const BlockMat& W, int K, int I, int8_t* q8, float* q8_d, int rows, int act,
                                 const Launch& L) {
  if (W.rows != 2 * I || I % 64 || reinterpret_cast<uintptr_t>(q8) % 16)
    throw std::runtime_error("gemm_blocks_decode_once_glu: gate | up of 2 I rows, I a multiple of 64, the 8-bit rows "
                             "on 16 bytes");
  decode_weights(W, K, L);
  const Scratch& sc = scratch(L);
  stage2_of<true>(W.dtype, sm90_or_newer())(sc.q8, sc.q8_scale, stage2_codes(W, sc), sc.w_stage_scale, W.rows, K,
                                            nullptr, 0, rows, false, 1, DecodeOnceGlu{q8, q8_d, act}, L);
}

}  // namespace flyx::cuda
