// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill passes of many rows on Q8_0, Q5_0, Q4_0 and IQ4_NL weights with 8-bit inputs (gemm_int8_pass.cuh's kernel):
// the weights' codes as their blocks of 32 values hold them, and their binary16 scales.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/gemm_int8_pass.cuh"
#include "backends/cuda/kernels/launchers/gemm.cuh"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/variants/prefill_shapes.h"

namespace flyx::cuda {
namespace {

// A row's codes: Q8_0's, or Q5_0's / Q4_0's / IQ4_NL's packed blocks (20 / 16 / 16 bytes each), decoded by the lane
// that multiplies them.  The packed types' spans are copied whole (K % 128 == 0), but in the PART instances, Q4_0's: a
// block of 16 bytes is a chunk, so a last span of fewer than four blocks copies its own alone (K in whole blocks; the
// instance of its own, because the copies' test a span costs the whole spans' passes 3 to 5%: RTX 5080, Gemma 4 12B's
// projections at 128 to 8192 rows).  Q5_0's 80-byte rows are 20 banks apart: 8 columns' words of one block and quarter
// never share a bank; Q4_0's and IQ4_NL's 64-byte rows swizzle chunk c to c ^ (r & 3) ^ ((r >> 2) & 1), spreading all
// 8 columns x 4 word lanes across all 32 banks with zero conflicts.
template <class F, bool PART>
struct StoredCodes {
  using Scale = uint16_t;
  static constexpr bool MINS = false, PACKED = !std::is_same_v<F, FQ8_0>;
  static constexpr int HALVES = 1, CHUNKS = kPassSpan * F::kStride / 16;
  static_assert(PACKED ? kPassSpan * F::kStride % 16 == 0 : F::kStride == 32, "the weights' chunks");
  static_assert(!PART || (PACKED && F::kStride == 16), "a last span's own blocks: a chunk a block");

  __device__ __forceinline__ static size_t row_bytes(int K) { return size_t(K >> 5) * F::kStride; }
  __device__ __forceinline__ static size_t span_at(int j) { return size_t(16 * CHUNKS) * j; }
  __device__ __forceinline__ static bool has(int c, int n) { return c < (!PACKED ? 2 * n : PART ? n : CHUNKS); }
  __device__ __forceinline__ static int place(int r, int c) {
    if constexpr (!PACKED) return c ^ (r & 7);
    else if constexpr (std::is_same_v<F, FQ5_0>) return c;
    else return c ^ (r & 3) ^ ((r >> 2) & 1);
  }
  template <int NI>
  __device__ __forceinline__ static void fragments(const int8_t (*b)[16 * CHUNKS], const uint32_t* b_ld,
                                                   uint32_t stage, int lane, int s, uint32_t (&out)[NI][2]) {
    if constexpr (!PACKED) {
      code_fragments(b_ld, stage, lane, s, out);
    } else {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = ni * 8 + (lane >> 2), t = lane & 3;
        const int at = std::is_same_v<F, FQ5_0> ? s * F::kStride : 16 * place(r, s);
        const uint8_t* block = reinterpret_cast<const uint8_t*>(&b[r][at]);
        if constexpr (std::is_same_v<F, FQ5_0>) fragment_of_fifths(block, t, 0x10101010u, out[ni]);
        else if constexpr (std::is_same_v<F, FQ4_0>) fragment_of_nibbles(block, t, 0x08080808u, out[ni]);
        else fragment_of_iq4_nl(block, t, out[ni]);
      }
    }
  }
};

// The share of the L2, in eighths, the weights and a wave's own may take for the weights to stay in it from one tile
// of rows to the next: a cache's placement keeps less than its size.  RTX 5080 (L2 of 64 MiB), Q4_0 with K 3840 at
// 8192 rows (cuda_bench passbands), the column tiles fastest against the bands: the two equal with 0.84 of the L2
// taken (N 20480: 7431 and 7432 us), the bands 8% faster with 0.97 (N 24576: 9656 and 8889) and 16% with 1.17
// (N 30720: 13193 and 11141).
constexpr int kPassL2Eighths = 7;

// The most tiles of rows a band of the pass (gemm_int8_pass.cuh has the order).  The column tiles fastest (1), the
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

// A pass on W's rows, or (out.glu) on gate's half of them and up's: the tiles of rows in bands of the same height, as
// few as hold `band` tiles each (0: pass_band's).
template <class F, bool PART>
void launch_stored(const BlockMat& W, int K, int rows, const Int8PassOut& out, bool mbar, int band, const Launch& L) {
  const bool glu = out.glu.q8 != nullptr;
  const size_t N = glu ? W.rows / 2 : W.rows, units = K / 32;
  const int8_t* codes = reinterpret_cast<const int8_t*>(W.data);
  const PassWeights<uint16_t> w{{codes, codes + N * units * F::kStride}, {W.scales, W.scales + N * units}};
  auto height = [&](int m_tiles, int slots) {
    const int most = band > 0 ? band : pass_band(F::kDtype, W.rows, K, rows, 128, 128, slots);
    return ceil_div(m_tiles, ceil_div(m_tiles, most));
  };
  auto go = [&](auto mbar_tag, auto bias_tag, auto glu_tag) {
    launch_int8_pass<StoredCodes<F, PART>, 128, 128, 4, 4, 2, mbar_tag.value, bias_tag.value, glu_tag.value>(
        w, int(N), K, rows, out, false, height, L);
  };
  auto kind = [&](auto mbar_tag) {
    if (glu) {
      if constexpr (PART) throw std::logic_error("gemm_q8_0_pass: no activation over a last span of fewer blocks");
      else go(mbar_tag, std::false_type{}, std::true_type{});
    } else if (out.bias) {
      go(mbar_tag, std::true_type{}, std::false_type{});
    } else {
      go(mbar_tag, std::false_type{}, std::false_type{});
    }
  };
  if (mbar) kind(std::true_type{});
  else kind(std::false_type{});
}
// ... by the weights' type; mbar -1: the stages handed over by mbarriers from sm_90 on.
void launch_pass(const BlockMat& W, int K, int rows, const Int8PassOut& out, int mbar, int band, const Launch& L) {
  const bool mb = mbar < 0 ? sm90_or_newer() : mbar != 0;
  if (mb && !sm90_or_newer()) throw std::runtime_error("gemm_q8_0_pass: stages handed over by mbarriers need sm_90");
  const bool whole = K % 128 == 0;
  if (W.dtype == FLYX_DT_GGML_Q8_0) launch_stored<FQ8_0, false>(W, K, rows, out, mb, band, L);
  else if (W.dtype == FLYX_DT_GGML_Q4_0 && !whole) launch_stored<FQ4_0, true>(W, K, rows, out, mb, band, L);
  else if (W.dtype == FLYX_DT_GGML_Q4_0) launch_stored<FQ4_0, false>(W, K, rows, out, mb, band, L);
  else if (W.dtype == FLYX_DT_GGML_Q5_0 && whole) launch_stored<FQ5_0, false>(W, K, rows, out, mb, band, L);
  else if (W.dtype == FLYX_DT_GGML_IQ4_NL && whole) launch_stored<FIQ4_NL, false>(W, K, rows, out, mb, band, L);
  else
    throw std::runtime_error("gemm_q8_0_pass: Q8_0 or Q4_0 weights, or Q5_0/IQ4_NL with K a multiple of 128");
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
  Int8PassOut out{y, ldy, accumulate, gemm_blocks_q8_runs(opts(L).tuning, W.rows, K), bias};
  if (runs > 0) out.runs = std::min(runs, ceil_div(K, kPassWindow));
  launch_pass(W, K, rows, out, mbar, band, L);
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
  if (W.rows != 2 * I || I % 64 || K % 128 || !q8 || reinterpret_cast<uintptr_t>(q8) % 16)
    throw std::runtime_error("gemm_q8_0_pass_glu: gate | up of I rows each, I a multiple of 64 and K of 128, the 8-bit "
                             "rows on 16 bytes");
  Int8PassOut out;
  out.glu = PassGlu{q8, q8_d, act};
  launch_pass(W, K, rows, out, mbar, band, L);
}

}  // namespace flyx::cuda
