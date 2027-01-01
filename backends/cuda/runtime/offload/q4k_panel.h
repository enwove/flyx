// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CPU Q4_K 16-row panel repacking and multi-row (M = 1..8) x86 SIMD GEMM/GEMV.
//
// Each 16-row panel groups 16 output rows x 256-weight Q4_K super-blocks into contiguous 64-byte-aligned records
// (2,368 B per panel super-block: +2.78% over raw 16 x 144 B = 2,304 B), placing four 4-bit weights per row for all
// 16 rows in low/high nibbles of one 64-byte vector so every ISA (AVX2, AVX-VNNI, AVX-512 BW, AVX-512 VNNI) reads
// sequentially with zero gather instructions and zero horizontal reductions.
//
// The kernels give the GPU's bits (cuda_exact, 0 ULP against FQ4_K's round kernels, k_round_blocks_q8 and its mma,
// cols, split and warps forms): per-32 Q8 activation quantization (k_stage_q8_round, ops::round_q8_group), 32
// stream lanes (group u in lane u % 32) and the warp's balanced xor-tree reduction.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "backends/cuda/runtime/offload/expert_store.h"

namespace flyx::cuda {

class ColdPool;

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

// Per-32 activation groups covering one 256-weight super-block, matching CUDA k_stage_q8_round bit for bit:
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
  std::unique_ptr<uint8_t[]> storage;
  size_t storage_size = 0;
  Q4KPanelSB* panels = nullptr;

  const Q4KPanelSB* panel(int p) const { return panels + size_t(p) * size_t(n_sb); }
  size_t packed_bytes() const { return size_t(n_panels) * size_t(n_sb) * sizeof(Q4KPanelSB); }
  size_t raw_bytes() const { return size_t(rows) * size_t(n_sb) * 144; }
  size_t storage_bytes() const { return storage_size; }
  // Room for n_panels x n_sb panels, left unwritten: whoever fills the panels touches their pages first, so a repack
  // spread over threads takes its page faults on all of them.
  void allocate_panels();
};

enum class Q4KPanelIsa { auto_best, scalar, avx2, avx_vnni, avx512, avx512_vnni };

bool q4k_panel_isa_available(Q4KPanelIsa isa);
Q4KPanelIsa q4k_panel_resolve_isa(Q4KPanelIsa isa);
Q4KPanelIsa q4k_panel_isa_from_cpu_isa(CpuIsa limit);
Q4KPanelIsa q4k_panel_isa_limit(int simd_bits);
const char* q4k_panel_isa_name(Q4KPanelIsa isa);

// Repack raw GGML block_q4_K matrix [rows, cols] (row-major, cols % 256 == 0) into 16-row panels.
// Tail rows past `rows` in the last panel are zero-filled.  If `pool` is non-null, repacks panels in parallel.
Q4KPanelMatrix repack_q4k_panels(const uint8_t* raw_q4k, int rows, int cols, ColdPool* pool = nullptr);

// The same with rows `row_stride` bytes apart.
Q4KPanelMatrix repack_q4k_panels_strided(const uint8_t* raw_q4k, size_t row_stride, int rows, int cols,
                                         ColdPool* pool = nullptr);

// Activation quantizer (cols % 256 == 0).  AVX2 matches scalar bit for bit (0 ULP).
void quantize_q8_cuda(const float* x, Q8CudaSB* out, int cols, CpuIsa limit = CpuIsa::avx512);
// Pack GPU-staged per-32 Q8 activations (q8_a[cols], q8_d[cols / 32]) into Q8CudaSB blocks, computing exact
// non-contracted half-group sums ds_sum[g] = (d * sum(q[0..15])) + (d * sum(q[16..31])) (0 ULP vs GPU k_moe_stage_q8).
void pack_q8_cuda_from_staged(const int8_t* q8_a, const float* q8_d, Q8CudaSB* out, int cols);

// Multi-row GEMM over panel range [panel_begin, panel_end) for arbitrary M >= 1 (tiled in chunks of kQ4KPanelMaxM=8).
// Output layout: Y[m * ld_y + n] for 0 <= m < M and panel_begin * 16 <= n < min(panel_end * 16, W.rows).
void q4k_panel_gemm_cuda_exact(const Q4KPanelMatrix& W, const Q8CudaSB* const* A, int M, float* Y, int ld_y,
                               int panel_begin, int panel_end, Q4KPanelIsa isa = Q4KPanelIsa::auto_best);

// HybridPool column-slice projection [c0, c1) against M rows (A[0..M-1]) into out[out_rows[m] * ld_out + c] * gain,
// 0-ULP bit-identical to GPU FQ4_K across all M >= 1 and all ISAs.  Handles arbitrary [c0, c1) and N % 16 != 0.
void q4k_panel_project_cuda_exact(const Q4KPanelMatrix& W, const Q8CudaSB* const* A, const int* out_rows, int M,
                                  float gain, float* out, size_t ld_out, int c0, int c1,
                                  Q4KPanelIsa isa = Q4KPanelIsa::auto_best);
// On-the-fly 16-row panel fallback for Q4_K slabs without registered panels (0-ULP identical to pre-repacked panels;
// uses a stack panel buffer for cols <= 4096 so hot-path visits allocate zero heap memory).
bool q4k_raw_project_cuda_exact(const uint8_t* raw_q4k, size_t row_stride, int rows, int cols,
                                const Q8CudaSB* const* A, const int* out_rows, int M, float gain, float* out,
                                size_t ld_out, int c0, int c1, Q4KPanelIsa isa = Q4KPanelIsa::auto_best);

// Eight per-32 Q8 rows of one 256-wide block side by side, lane m their row m: group g's bytes 4k..4k+3 of row m in
// q[g][k][m], its scale in d[g][m] and its half sums' sum in ds_sum[g][m] (Q8CudaSB's fields, transposed).
struct alignas(64) Q8CudaT8 {
  int32_t q[8][8][8];   // 2,048 B
  float d[8][8];        // 256 B
  float ds_sum[8][8];   // 256 B
};
static_assert(sizeof(Q8CudaT8) == 2560, "Q8CudaT8 must stay 40 x 64-byte cache lines");

// The blocks q4k_rows_transpose writes for M rows of K: ceil(M / 8) sets of K / 256.
inline size_t q4k_rows_transposed_blocks(int M, int K) { return size_t((M + 7) / 8) * size_t(K / 256); }
// A[0..M) side by side: set s (rows 8 s .. 8 s + 7, zeros past M) block b at T[s * (K / 256) + b].
void q4k_rows_transpose(const Q8CudaSB* const* A, int M, int K, Q8CudaT8* T);
// One row's block a into lane m (0..7) of t, the other lanes as they were: rows transposed one at a time, by whichever
// thread made them.  A lane no row fills may hold anything finite: lanes never mix, and only the rows' lanes are read
// back.
void q4k_rows_transpose_row(const Q8CudaSB& a, int m, Q8CudaT8& t);

// Raw block_q4_K rows as the GPU reads them (row r at W + r * row_bytes, K / 256 blocks, d and dmin in each block's
// head) x M per-32 Q8 rows: Y[m * ldy + r] for r in [r0, r1), 0 ULP
// identical to the GPU round kernels (k_round_blocks_q8 and the configurations giving its bits) for every M >= 1 and
// every ISA.  No repacked copy: the bytes the GPU streams or reads in place.  T (q4k_rows_transpose of A, or null):
// from kQ4KRowsSideBySide rows the eight-lane kernel reads the rows from it, so a weight dword meets eight rows at
// once; with fewer, a row's horizontal sums cost less than eight lanes few of which are used.
constexpr int kQ4KRowsSideBySide = 5;
void q4k_rows_cuda_exact(const uint8_t* W, size_t row_bytes, int K, const Q8CudaSB* const* A, const Q8CudaT8* T,
                         int M, float* Y, size_t ldy, int r0, int r1, Q4KPanelIsa isa = Q4KPanelIsa::auto_best);

// Convenience full-matrix drivers (parallelized across panels via `pool` when non-null).
void q4k_panel_gemm_cuda_exact_mt(const Q4KPanelMatrix& W, const Q8CudaSB* const* A, int M, float* Y, int ld_y,
                                  ColdPool* pool = nullptr, Q4KPanelIsa isa = Q4KPanelIsa::auto_best);

// Pure-CPU startup calibration for Q4_K 16-row panel CUDA-exact cold experts: cold-DRAM M=1 raw Q4_K streaming
// bandwidth (GB/s) and cold-DRAM M=8 multi-row effective throughput (GFLOP/s).
struct Q4KPanelRates {
  double bw_gbs = 0.0;
  double gflops = 0.0;
  // The weights read per second (GB/s) with widths[i] rows, widths ascending from one (0: no width); only
  // measure_dense_cpu_mlp_rates measures them.
  static constexpr int kWidths = 4;
  int widths[kWidths] = {};
  double width_read_gbs[kWidths] = {};
  // GB/s of weights a layer is laid out for the kernel at when the CPU takes it (0: read in place); only
  // measure_dense_cpu_mlp_rates measures it.
  double repack_gbs = 0.0;
};
Q4KPanelRates measure_q4k_panel_rates(int threads, CpuIsa limit = CpuIsa::avx512,
                                      size_t stream_bytes = size_t(256) << 20);
// Rows r0..r1 of a Q4_K matrix to time a kernel on, of n_sb blocks each: written, so that their pages are the matrix's
// own and not zero.
void q4k_rows_to_time(uint8_t* W, int r0, int r1, int n_sb);
// The same two rates for q4k_rows_cuda_exact, the dense MLPs' kernel: raw rows read in place from cold DRAM at M = 1,
// and M = 8 side-by-side rows over the same cold-DRAM matrix.
Q4KPanelRates measure_q4k_rows_rates(int threads, CpuIsa limit = CpuIsa::avx512,
                                     size_t stream_bytes = size_t(256) << 20);

// One raw block_q4_K row x one per-32 Q8 row: the scalar path and the tests' oracle.
float q4k_unrepacked_cuda_exact_dot_scalar(const uint8_t* raw_row, const Q8CudaSB* a, int cols);

}  // namespace flyx::cuda
