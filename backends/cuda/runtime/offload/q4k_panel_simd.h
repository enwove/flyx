// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Internal per-ISA dispatch boundary for Q4_K 16-row panel SIMD kernels (q4k_panel.cpp <-> q4k_panel_*.cpp).
// As in cold_simd.h: each ISA file is compiled with its own target flags and has no dynamic
// initializers; baseline code enters a set only after cold_cpu() confirms the host CPU supports it.
#pragma once

#include <array>
#include <cstdint>

#include "backends/cuda/runtime/offload/cold_simd.h"
#include "backends/cuda/runtime/offload/q4k_panel.h"

namespace flyx::cuda::q4k_simd {

// One panel (16 output rows; `valid_rows` in 1..16) x M input rows (M in 1..kQ4KPanelMaxM).
using PanelCudaFn = void (*)(const Q4KPanelSB* panel, int n_sb, const Q8CudaSB* const* A, float* Y_base, int ld_y,
                             int valid_rows);
using PanelCudaTable = std::array<PanelCudaFn, kQ4KPanelMaxM>;
// Raw block_q4_K rows (row r at W + r * row_bytes, n_sb blocks each) x M per-32 Q8 rows (A[m][sb], any M >= 1), in
// the GPU round kernels' order: Y[m * ldy + r] for r in [0, n_rows) (q4k_rows_cuda_exact).
using RowsCudaFn = void (*)(const uint8_t* W, size_t row_bytes, int n_rows, const Q8CudaSB* const* A, int M, int n_sb,
                            float* Y, size_t ldy);
// The same, the M rows given side by side (q4k_rows_transpose: ceil(M / 8) sets of n_sb blocks).
using Rows8CudaFn = void (*)(const uint8_t* W, size_t row_bytes, int n_rows, const Q8CudaT8* T, int M, int n_sb,
                             float* Y, size_t ldy);

struct IsaSet {
  const PanelCudaTable* panel_cuda = nullptr;
  RowsCudaFn rows_cuda = nullptr;  // null: the 256-bit set's (AVX-512 sets)
  Rows8CudaFn rows8_cuda = nullptr;
};

#ifdef FLYX_COLD_X86
const IsaSet* avx2_set();
const IsaSet* avxvnni_set();      // null if compiler lacks AVX-VNNI
const IsaSet* avx512_set();
const IsaSet* avx512vnni_set();   // null if compiler lacks AVX-512 VNNI

void quantize_q8_cuda_avx2(const float* x, Q8CudaSB* out, int n_sb);
#endif

}  // namespace flyx::cuda::q4k_simd
