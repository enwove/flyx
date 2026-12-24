// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU dense Q4_K SwiGLU MLP execution, reading the raw block_q4_K rows in place (q4k_rows_cuda_exact) or 16-row
// panels repacked from them (q4k_panel_gemm_cuda_exact_mt), with bit-exact binary32 SwiGLU (situ_exact.h), reproducing
// GPU mlp_body with moe_situ=exact at 0 ULP across 1..FLYX_MAX_ROWS rows (Gate 4).
// Zero CUDA headers: compiles into flyx_cuda_cold_cpu (with -ffp-contract=off on GCC/Clang) for direct CPU testing.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cuda/runtime/offload/q4k_panel.h"

namespace flyx::cuda {

class ColdPool;

// Where the CPU reads a dense MLP layer's Q4_K weights: in place where the raw rows' kernels are the faster, on 256-bit
// vectors with vpdpbusd (AVX-VNNI); elsewhere from 16-row panels, at the price of a repacked copy.  A 512-bit vector
// holds a panel's sixteen rows, so there the panels' kernels need no horizontal sums; with AVX2 alone the raw rows'
// kernels trail the panels' at every row count (q4k_panel_bench).
enum class DenseCpuMlpLayout { in_place, panels };
DenseCpuMlpLayout dense_cpu_mlp_layout(Q4KPanelIsa isa);

// One dense MLP layer's raw block_q4_K rows (row r of a [rows, cols] matrix at r * (cols / 256) * 144 bytes), the
// bytes the GPU streams or reads in place, and with DenseCpuMlpLayout::panels their 16-row panels.
struct DenseCpuMlpLayer {
  int hidden = 0;
  int inter = 0;
  const uint8_t* gate_up = nullptr;  // [2 * inter, hidden] stacked gate|up, or gate [inter, hidden] when `up` is set
  const uint8_t* up = nullptr;       // [inter, hidden] when gate and up are separate tensors, else null
  const uint8_t* down = nullptr;     // [hidden, inter]
  Q4KPanelMatrix gate_up_panels;     // the panels of the three (empty when read in place)
  Q4KPanelMatrix up_panels;
  Q4KPanelMatrix down_panels;

  bool separate_gu() const { return up != nullptr; }
  bool repacked() const { return down_panels.panels != nullptr; }
  bool valid() const {
    return hidden > 0 && inter > 0 && (repacked() || (gate_up != nullptr && down != nullptr));
  }
  size_t repacked_bytes() const {
    return gate_up_panels.packed_bytes() + up_panels.packed_bytes() + down_panels.packed_bytes();
  }
};

// Checks the widths and names one dense MLP layer's host Q4_K matrices, repacking them for the panels layout (on
// `pool`'s workers when given).
// Stacked gate|up: raw_up == nullptr, raw_gu has [2 * inter, hidden].
// Separate gate/up: raw_up != nullptr, raw_gu has [inter, hidden] and raw_up has [inter, hidden].
DenseCpuMlpLayer dense_cpu_mlp_layer(int hidden, int inter, const uint8_t* raw_gu, const uint8_t* raw_up,
                                     const uint8_t* raw_down, DenseCpuMlpLayout layout = DenseCpuMlpLayout::in_place,
                                     ColdPool* pool = nullptr);

// Pre-allocated scratch for dense_cpu_mlp_run (zero per-round heap allocations).
struct DenseCpuMlpScratch {
  int max_rows = 0;
  int max_hidden = 0;
  int max_inter = 0;
  std::vector<uint8_t> in_q8_buf;
  std::vector<uint8_t> act_q8_buf;
  Q8CudaSB* in_q8 = nullptr;   // 64-byte aligned [max_rows * (max_hidden / 256)]
  Q8CudaSB* act_q8 = nullptr;  // 64-byte aligned [max_rows * (max_inter / 256)]
  std::vector<uint8_t> in_t_buf;
  std::vector<uint8_t> act_t_buf;
  Q8CudaT8* in_t = nullptr;    // 64-byte aligned q4k_rows_transpose of in_q8 [ceil(max_rows / 8) * (max_hidden / 256)]
  Q8CudaT8* act_t = nullptr;   // 64-byte aligned q4k_rows_transpose of act_q8 [ceil(max_rows / 8) * (max_inter / 256)]
  std::vector<float> gu_out;   // [max_rows * 2 * max_inter]
  std::vector<float> act_out;  // [max_rows * max_inter]

  void ensure(int rows, int hidden, int inter);
  void clear();
  size_t bytes() const;
};

// Runs one dense Q4_K SwiGLU MLP layer on normed float32 input rows x_norm [rows, ld_x] (first `hidden` cols read)
// and writes pre-post-norm float32 down projection output to out [rows, ld_out] (first `hidden` cols written):
//   1) quantize_q8_cuda(x_norm[r], hidden) -> scratch.in_q8[r]
//   2) gate|up projection (q4k_rows_cuda_exact, or the panels') -> scratch.gu_out[r, 0..2*inter)
//   3) exact binary32 SwiGLU: scratch.act_out[r, i] = situ_exact::situ(g, u, 0.f, 0.f)
//   4) quantize_q8_cuda(act_out[r], inter) -> scratch.act_q8[r]
//   5) down projection -> out[r, 0..hidden)
// Read in place, from kQ4KRowsSideBySide rows the projections also read the rows transposed (q4k_rows_transpose).
// Any 1 <= rows: past FLYX_MAX_ROWS the rows go in passes of at most that many, each row's bits the same in every pass.
void dense_cpu_mlp_run(const DenseCpuMlpLayer& layer, const float* x_norm, int ld_x, int rows, float* out, int ld_out,
                       DenseCpuMlpScratch& scratch, ColdPool* pool = nullptr,
                       Q4KPanelIsa isa = Q4KPanelIsa::auto_best);

// End-to-end cold-DRAM calibration of dense_cpu_mlp_run() (Q8 quantization, gate|up, bit-exact SwiGLU, down and pool
// synchronization) at the round widths kDenseCpuMlpWidths: the weights read per second at each, M=1's streaming BW,
// and the widest's effective GFLOP/s; and the rate dense_cpu_mlp_layer lays a layer's weights out at.
inline constexpr int kDenseCpuMlpWidths[Q4KPanelRates::kWidths] = {1, 8, 16, 32};
Q4KPanelRates measure_dense_cpu_mlp_rates(int threads, CpuIsa limit = CpuIsa::avx512,
                                          size_t stream_bytes = size_t(256) << 20);

}  // namespace flyx::cuda
