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
// Stage 2 is gemm_int8_pass.cuh's kernel on them: the same sums as k_gemm_blocks_q8's, bit for bit, so which of the two
// a pass takes changes no output (Gate 4).  8 warps of 64 x 32 a block for the types with a minimum, 16 of 32 x 32 for
// the others.
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/gemm_int8_pass.cuh"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/launchers/vision.cuh"
#include "flyx/gemm_tables.inc"

namespace flyx::cuda {
namespace {

// A type whose blocks hold its codes as 4-bit values from 0, each 64 weights' 32 bytes the low nibbles then the high
// ones (Q4_K): stage 2 copies a span's bytes from the blocks and takes a unit's nibbles out of them, so stage 1
// writes no codes.  A span of 4 units is half a block: 64 bytes at 16 + 64 (span & 1) of block span / 2.
__host__ __device__ constexpr bool codes_in_blocks(int dtype) { return dtype == FLYX_DT_GGML_Q4_K; }
constexpr int kQ4kBlockBytes = 144, kQ4kCodesAt = 16;
static_assert(FQ4_K::kBytes == kQ4kBlockBytes, "Q4_K's block");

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
  // shares, stream-ordered: this kernel writes what the previous matrix's k_int8_pass reads, and that kernel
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

// ---- Stage 2 ------------------------------------------------------------------------------------------------------
// The weights stage 1 decoded: int8 codes [N][K] (BLOCKS: the blocks themselves, codes_in_blocks) and a float scale
// each SUB values, with a minimum each (MINS) in a plane after the scales'.
template <int SUB, bool MIN, bool BLOCKS>
struct DecodedCodes {
  using Scale = float;
  static_assert(SUB == 32 || SUB == 16, "the sub-block");
  static_assert(!BLOCKS || (SUB == 32 && kPassSpan == 4), "a span of blocks: half of one");
  static constexpr bool MINS = MIN;
  static constexpr int HALVES = 32 / SUB, CHUNKS = (BLOCKS ? 1 : 2) * kPassSpan;

  __device__ __forceinline__ static size_t row_bytes(int K) { return BLOCKS ? size_t(K / 256) * kQ4kBlockBytes : K; }
  __device__ __forceinline__ static size_t span_at(int j) {
    return BLOCKS ? size_t(j / 2) * kQ4kBlockBytes + 64 * (j & 1) : size_t(32 * kPassSpan) * j;
  }
  __device__ __forceinline__ static bool has(int c, int n) {
    return BLOCKS ? 2 * (c / 2) < n : c < 2 * n;  // a block's chunk c: units 2 (c / 2) and the next
  }
  // A block's 64 bytes by (row >> 1) & 3, so that 8 rows' ldmatrix reads take every bank once.
  __device__ __forceinline__ static int place(int r, int c) { return BLOCKS ? c ^ ((r >> 1) & 3) : c ^ (r & 7); }
  template <int NI>
  __device__ __forceinline__ static void fragments(const int8_t (*)[16 * CHUNKS], const uint32_t* b_ld, uint32_t stage,
                                                   int lane, int s, uint32_t (&out)[NI][2]) {
    if constexpr (!BLOCKS) {
      code_fragments(b_ld, stage, lane, s, out);
    } else {  // unit s: the nibbles s & 1 of its pair's 32 bytes, codes 0 to 15 in place
#pragma unroll
      for (int p = 0; p < NI / 2; ++p) {
        uint32_t q[4];
        ldmatrix_x4_s(q, b_ld[p] + stage + 16 * ((2 * (s >> 1) + ((lane >> 3) & 1)) ^ ((lane & 7) >> 1)));
#pragma unroll
        for (int k = 0; k < 4; ++k) out[2 * p + (k >> 1)][k & 1] = (q[k] >> (4 * (s & 1))) & 0x0F0F0F0Fu;
      }
    }
  }
};

// The order of stage 2's blocks: a band of `swizzle_m` consecutive 128-row tiles of the activations is taken against
// every N tile before the next band.  Each activation tile (a_tile: 128 rows of int8 codes plus a float scale per 32
// values) is then read by every N tile of its band, and a CTA wave of resident CTAs shares one weight tile among
// `swizzle_m` CTAs: the band's activations must stay in the L2 while the wave streams the weights,
// so a taller band is better until the L2 cannot hold it.  The wave is one CTA a SM by shared memory, not by the
// launch bound (`__launch_bounds__(.., 1)` is a minimum the compiler plans registers for, no cap on residency): a
// CTA's Int8PassSmem is 73,760 bytes (SUB 32), 77,856 (SUB 16) or 81,952 (with a minimum), 2,048 more with an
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
  const size_t l2 = device_l2_cache_bytes();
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

template <int SUB, bool MINS, bool BLOCKS>
void launch_stage2(const BlockMat& W, int K, int rows, const Int8PassOut& out, const Launch& L) {
  using Codes = DecodedCodes<SUB, MINS, BLOCKS>;
  const Scratch& sc = scratch(L);
  const bool glu = out.glu.q8 != nullptr;
  const size_t N = glu ? W.rows / 2 : W.rows, factors = K / SUB;
  const int8_t* codes = BLOCKS ? reinterpret_cast<const int8_t*>(W.data) + kQ4kCodesAt : sc.w_stage_q8;
  const float* scales = sc.w_stage_scale;
  const size_t row = BLOCKS ? size_t(K / 256) * kQ4kBlockBytes : K;
  const PassWeights<float> w{{codes, codes + N * row}, {scales, scales + N * factors}, W.rows * factors};
  auto go = [&](auto mbar, auto glu_tag) {
    // With a minimum, 8 warps of 64 x 32: a thread's minimums and row sums beside its sums take more than the 128
    // registers 16 warps leave each, and of 8 warps' shapes this one reads the fewest scales a tensor-core product.
    launch_int8_pass<Codes, 128, 128, MINS ? 2 : 4, 4, 2, mbar.value, false, glu_tag.value>(
        w, int(N), K, rows, out, true, [&](int, int) { return choose_swizzle_m(rows, K); }, L);
  };
  auto kind = [&](auto mbar) {
    if (glu) go(mbar, std::true_type{});
    else go(mbar, std::false_type{});
  };
  if (sm90_or_newer()) kind(std::true_type{});
  else kind(std::false_type{});
}
// ... by the weights' type: its sub-block, whether it has a minimum and keeps its codes in its blocks.
void launch_stage2_of(const BlockMat& W, int K, int rows, const Int8PassOut& out, const Launch& L) {
  if (gemm_blocks_decode_once_sub(W.dtype) == 16) launch_stage2<16, false, false>(W, K, rows, out, L);
  else if (codes_in_blocks(W.dtype)) launch_stage2<32, true, true>(W, K, rows, out, L);
  else if (gemm_blocks_decode_once_planes(W.dtype) == 2) launch_stage2<32, true, false>(W, K, rows, out, L);
  else launch_stage2<32, false, false>(W, K, rows, out, L);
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

}  // namespace

void gemm_blocks_decode_once(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L,
                             int runs, const float* bias) {
  decode_weights(W, K, L);
  Int8PassOut out{y, ldy, accumulate, gemm_blocks_q8_runs(opts(L).tuning, W.rows, K)};
  if (runs > 0) out.runs = std::min(runs, ceil_div(K, kPassWindow));
  launch_stage2_of(W, K, rows, out, L);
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
  Int8PassOut out;
  out.glu = PassGlu{q8, q8_d, act};
  launch_stage2_of(W, K, rows, out, L);
}

}  // namespace flyx::cuda
