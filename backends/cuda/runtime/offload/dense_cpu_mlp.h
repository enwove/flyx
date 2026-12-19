// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU dense Q4_K SwiGLU MLP execution using 16-row SIMD panels (q4k_panel.h) and bit-exact binary32 SwiGLU
// (situ_exact.h), reproducing GPU mlp_body with moe_situ=exact at 0 ULP across 1..FLYX_MAX_ROWS rows (Gate 4).
// Zero CUDA headers: compiles into flyx_cuda_cold_cpu (with -ffp-contract=off on GCC/Clang) for direct CPU testing.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cuda/runtime/offload/q4k_panel.h"

namespace flyx::cuda {

class ColdPool;

// Repacked Q4_K 16-row panel weights for one dense MLP layer.
struct DenseCpuMlpLayer {
  int hidden = 0;
  int inter = 0;
  bool separate_gu = false;
  Q4KPanelMatrix gate_up;  // [2 * inter, hidden] when !separate_gu, else gate [inter, hidden]
  Q4KPanelMatrix up;       // [inter, hidden] when separate_gu, else empty
  Q4KPanelMatrix down;     // [hidden, inter]
  // Source pointers from the pinned host slab used to detect lazy rebinds without unnecessary repacking.
  const uint8_t* src_gu = nullptr;
  const uint8_t* src_up = nullptr;
  const uint8_t* src_down = nullptr;

  bool valid() const {
    return hidden > 0 && inter > 0 && gate_up.panels != nullptr && down.panels != nullptr &&
           (!separate_gu || up.panels != nullptr);
  }
  size_t repacked_bytes() const { return gate_up.packed_bytes() + up.packed_bytes() + down.packed_bytes(); }
  void clear() {
    hidden = inter = 0;
    separate_gu = false;
    gate_up = {};
    up = {};
    down = {};
    src_gu = src_up = src_down = nullptr;
  }
};

// Repack raw GGML block_q4_K host matrices of one dense MLP layer into 16-row SIMD panels.
// Stacked gate|up: raw_up == nullptr, raw_gu has [2 * inter, hidden].
// Separate gate/up: raw_up != nullptr, raw_gu has [inter, hidden] and raw_up has [inter, hidden].
DenseCpuMlpLayer repack_dense_cpu_mlp_layer(int hidden, int inter, const uint8_t* raw_gu, const uint8_t* raw_up,
                                            const uint8_t* raw_down, ColdPool* pool = nullptr);

// Pre-allocated scratch for dense_cpu_mlp_run (zero per-round heap allocations).
struct DenseCpuMlpScratch {
  int max_rows = 0;
  int max_hidden = 0;
  int max_inter = 0;
  std::vector<uint8_t> in_q8_buf;
  std::vector<uint8_t> act_q8_buf;
  Q8CudaSB* in_q8 = nullptr;   // 64-byte aligned [max_rows * (max_hidden / 256)]
  Q8CudaSB* act_q8 = nullptr;  // 64-byte aligned [max_rows * (max_inter / 256)]
  std::vector<float> gu_out;   // [max_rows * 2 * max_inter]
  std::vector<float> act_out;  // [max_rows * max_inter]

  void ensure(int rows, int hidden, int inter);
  void clear();
  size_t bytes() const;
};

// Runs one dense Q4_K SwiGLU MLP layer on normed float32 input rows x_norm [rows, ld_x] (first `hidden` cols read)
// and writes pre-post-norm float32 down projection output to out [rows, ld_out] (first `hidden` cols written):
//   1) quantize_q8_cuda(x_norm[r], hidden) -> scratch.in_q8[r]
//   2) q4k_panel_gemm_cuda_exact_mt(gate|up, in_q8, rows) -> scratch.gu_out[r, 0..2*inter)
//   3) exact binary32 SwiGLU: scratch.act_out[r, i] = situ_exact::situ(g, u, 0.f, 0.f)
//   4) quantize_q8_cuda(act_out[r], inter) -> scratch.act_q8[r]
//   5) q4k_panel_gemm_cuda_exact_mt(down, act_q8, rows) -> out[r, 0..hidden)
// Supports arbitrary 1 <= rows (tiling M > kQ4KPanelMaxM=8 inside q4k_panel_gemm_cuda_exact_mt).
void dense_cpu_mlp_run(const DenseCpuMlpLayer& layer, const float* x_norm, int ld_x, int rows, float* out, int ld_out,
                       DenseCpuMlpScratch& scratch, ColdPool* pool = nullptr,
                       Q4KPanelIsa isa = Q4KPanelIsa::auto_best);

}  // namespace flyx::cuda
