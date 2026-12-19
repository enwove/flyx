// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CPU Q4_K 16-row panel repacking and multi-row (M = 1..8) x86 SIMD GEMM/GEMV.
//
// Each 16-row panel groups 16 output rows x 256-weight Q4_K super-blocks into contiguous 64-byte-aligned records
// (2,368 B per panel super-block: +2.78% over raw 16 x 144 B = 2,304 B), placing four 4-bit weights per row for all
// 16 rows in low/high nibbles of one 64-byte vector so every ISA (AVX2, AVX-VNNI, AVX-512 BW, AVX-512 VNNI) reads
// sequentially with zero gather instructions and zero horizontal reductions.
//
// Two accumulation contracts share the exact same repacked panel layout:
//   - q8k_fast:   per-256 Q8_K activation quantization with exact int32 sub-block scale/min accumulation per
//                 super-block (two float32 FMAs per super-block per output row, ascending super-block order).
//   - cuda_exact: per-32 Q8 activation quantization (matching CUDA k_stage_q8_round_fast / ops::round_q8_group)
//                 with exact 32-stream lane accumulation (u % 32) and balanced warp xor-tree reduction, reproducing
//                 CUDA FQ4_K round kernels (k_round_blocks_q8 / mma / cols / split / warps) bit for bit (0 ULP).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/expert_store.h"

namespace flyx::cuda {

constexpr int kQ4KPanelRows = 16;
constexpr int kQ4KPanelMaxM = 8;

// One 16-row panel x one 256-weight Q4_K super-block (8 sub-blocks of 32 weights).
// Exact multiple of 64 bytes (37 cache lines = 2,368 bytes; raw 16 x 144 B = 2,304 B -> +2.78% memory overhead).
struct alignas(64) Q4KPanelSB {
  uint16_t d[16];          // 32 B: binary16 super-block scale for rows 0..15
  uint16_t dmin[16];       // 32 B: binary16 super-block min scale for rows 0..15
  uint8_t scales[8][16];   // 128 B: 6-bit sub-block scale [0..63] for sub-block g, row r
  uint8_t mins[8][16];     // 128 B: 6-bit sub-block min [0..63] for sub-block g, row r
  uint8_t qs[8][4][64];    // 2,048 B: sub-block g, 8-weight chunk c, byte [4*r + k]:
                           //   low nibble  = q[r, 32*g + 8*c + k]       (k = 0..3)
                           //   high nibble = q[r, 32*g + 8*c + 4 + k]   (k = 0..3)
};
static_assert(sizeof(Q4KPanelSB) == 2368, "Q4KPanelSB must stay 37 x 64-byte cache lines");

// Per-256 activation super-block for q8k_fast (symmetric int8 quantization: d = amax / 127, q in [-127, 127]).
struct alignas(64) Q8KBlock {
  int8_t qs[256];       // 256 B: 8 sub-blocks of 32 int8 values
  int16_t bsum32[8];    // 16 B: exact int16 sum of each 32-value sub-block (range [-4064, 4064])
  float d;              // 4 B: super-block float32 scale
  uint8_t pad[44];      // 44 B: pad to 320 B (5 x 64-byte cache lines)
};
static_assert(sizeof(Q8KBlock) == 320, "Q8KBlock must stay 5 x 64-byte cache lines");

// Per-32 activation groups covering one 256-weight super-block, matching CUDA k_stage_q8_round_fast bit for bit:
// d[g] = amax / 127.f, q[g] = clamp(nearbyint(x / d[g]), -127, 127),
// ds_sum[g] = (d[g] * float(sum(q[g][0..15]))) + (d[g] * float(sum(q[g][16..31]))).
struct alignas(64) Q8CudaSB {
  int8_t q[8][32];      // 256 B: 8 groups of 32 int8 values
  float d[8];           // 32 B: float32 scale per 32-value group
  float ds_sum[8];      // 32 B: float32 sum of the two 16-value half-sums per group (CUDA ds.x + ds.y)
};
static_assert(sizeof(Q8CudaSB) == 320, "Q8CudaSB must stay 5 x 64-byte cache lines");

// 64-byte aligned owner of a repacked Q4_K weight matrix [rows, cols] (cols % 256 == 0).
struct Q4KPanelMatrix {
  int rows = 0;
  int cols = 0;
  int n_panels = 0;
  int n_sb = 0;
  std::vector<uint8_t> storage;
  Q4KPanelSB* panels = nullptr;

  const Q4KPanelSB* panel(int p) const { return panels + size_t(p) * size_t(n_sb); }
  size_t packed_bytes() const { return size_t(n_panels) * size_t(n_sb) * sizeof(Q4KPanelSB); }
  size_t raw_bytes() const { return size_t(rows) * size_t(n_sb) * 144; }
};

enum class Q4KPanelIsa { auto_best, scalar, avx2, avx_vnni, avx512, avx512_vnni };

bool q4k_panel_isa_available(Q4KPanelIsa isa);
Q4KPanelIsa q4k_panel_resolve_isa(Q4KPanelIsa isa);
const char* q4k_panel_isa_name(Q4KPanelIsa isa);

// Repack raw GGML block_q4_K matrix [rows, cols] (row-major, cols % 256 == 0) into 16-row panels.
// Tail rows past `rows` in the last panel are zero-filled.  If `pool` is non-null, repacks panels in parallel.
Q4KPanelMatrix repack_q4k_panels(const uint8_t* raw_q4k, int rows, int cols, ColdPool* pool = nullptr);

// Activation quantizers (cols % 256 == 0).  AVX2 matches scalar bit for bit (0 ULP).
void quantize_q8k(const float* x, Q8KBlock* out, int cols, CpuIsa limit = CpuIsa::avx512);
void quantize_q8_cuda(const float* x, Q8CudaSB* out, int cols, CpuIsa limit = CpuIsa::avx512);

// Multi-row GEMM over panel range [panel_begin, panel_end) for arbitrary M >= 1 (tiled in chunks of kQ4KPanelMaxM=8).
// Output layout: Y[m * ld_y + n] for 0 <= m < M and panel_begin * 16 <= n < min(panel_end * 16, W.rows).
void q4k_panel_gemm_q8k(const Q4KPanelMatrix& W, const Q8KBlock* const* A, int M, float* Y, int ld_y,
                        int panel_begin, int panel_end, Q4KPanelIsa isa = Q4KPanelIsa::auto_best);
void q4k_panel_gemm_cuda_exact(const Q4KPanelMatrix& W, const Q8CudaSB* const* A, int M, float* Y, int ld_y,
                               int panel_begin, int panel_end, Q4KPanelIsa isa = Q4KPanelIsa::auto_best);

// Convenience full-matrix drivers (parallelized across panels via `pool` when non-null).
void q4k_panel_gemm_q8k_mt(const Q4KPanelMatrix& W, const Q8KBlock* const* A, int M, float* Y, int ld_y,
                           ColdPool* pool = nullptr, Q4KPanelIsa isa = Q4KPanelIsa::auto_best);
void q4k_panel_gemm_cuda_exact_mt(const Q4KPanelMatrix& W, const Q8CudaSB* const* A, int M, float* Y, int ld_y,
                                  ColdPool* pool = nullptr, Q4KPanelIsa isa = Q4KPanelIsa::auto_best);

// Un-repacked row-by-row Q4_K baselines on raw block_q4_K rows (for accuracy oracle & apples-to-apples benchmarking).
float q4k_unrepacked_q8k_dot_scalar(const uint8_t* raw_row, const Q8KBlock* a, int cols);
float q4k_unrepacked_cuda_exact_dot_scalar(const uint8_t* raw_row, const Q8CudaSB* a, int cols);
void q4k_unrepacked_q8k_gemm(const uint8_t* raw_q4k, int rows, int cols, const Q8KBlock* const* A, int M, float* Y,
                             int ld_y, int row_begin, int row_end, Q4KPanelIsa isa = Q4KPanelIsa::auto_best);

}  // namespace flyx::cuda
