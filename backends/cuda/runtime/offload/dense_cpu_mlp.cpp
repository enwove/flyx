// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU dense Q4_K SwiGLU MLP execution (dense_cpu_mlp.h).
// Built for baseline x86-64 (or any other CPU) with -ffp-contract=off on GCC/Clang (FLYX_COLD_Q8_SOURCES) so
// situ_exact::situ matches CUDA __f*_rn 0-ULP; enters per-ISA SIMD kernels only through q4k_panel.h dispatch.
#include "backends/cuda/runtime/offload/dense_cpu_mlp.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "backends/cuda/kernels/common/situ_exact.h"
#include "backends/cuda/runtime/offload/cold_pool.h"

namespace flyx::cuda {
namespace {

CpuIsa q8_isa_for(Q4KPanelIsa resolved) {
  switch (resolved) {
    case Q4KPanelIsa::avx512:
    case Q4KPanelIsa::avx512_vnni: return CpuIsa::avx512;
    case Q4KPanelIsa::avx2:
    case Q4KPanelIsa::avx_vnni: return CpuIsa::avx2;
    default: return CpuIsa::scalar;
  }
}

Q8CudaSB* align64_sb(std::vector<uint8_t>& buf, size_t count) {
  if (count == 0) {
    buf.clear();
    return nullptr;
  }
  buf.resize(count * sizeof(Q8CudaSB) + 64u);
  const uintptr_t p = reinterpret_cast<uintptr_t>(buf.data());
  const uintptr_t aligned = (p + 63u) & ~uintptr_t(63u);
  return reinterpret_cast<Q8CudaSB*>(aligned);
}

}  // namespace

DenseCpuMlpLayer repack_dense_cpu_mlp_layer(int hidden, int inter, const uint8_t* raw_gu, const uint8_t* raw_up,
                                            const uint8_t* raw_down, ColdPool* pool) {
  if (hidden <= 0 || inter <= 0 || (hidden % 256) != 0 || (inter % 256) != 0) {
    throw std::invalid_argument("dense_cpu_mlp: hidden and inter must be positive multiples of 256 (got " +
                                std::to_string(hidden) + ", " + std::to_string(inter) + ")");
  }
  if (!raw_gu || !raw_down) {
    throw std::invalid_argument("dense_cpu_mlp: null raw Q4_K weight pointer");
  }
  DenseCpuMlpLayer out;
  out.hidden = hidden;
  out.inter = inter;
  out.separate_gu = (raw_up != nullptr);
  out.src_gu = raw_gu;
  out.src_up = raw_up;
  out.src_down = raw_down;
  if (out.separate_gu) {
    out.gate_up = repack_q4k_panels(raw_gu, inter, hidden, pool);
    out.up = repack_q4k_panels(raw_up, inter, hidden, pool);
  } else {
    out.gate_up = repack_q4k_panels(raw_gu, 2 * inter, hidden, pool);
  }
  out.down = repack_q4k_panels(raw_down, hidden, inter, pool);
  return out;
}

void DenseCpuMlpScratch::ensure(int rows, int hidden, int inter) {
  if (rows <= 0 || hidden <= 0 || inter <= 0 || (hidden % 256) != 0 || (inter % 256) != 0) {
    throw std::invalid_argument("dense_cpu_mlp: invalid scratch dimensions");
  }
  const int new_rows = std::max(max_rows, rows);
  const int new_hidden = std::max(max_hidden, hidden);
  const int new_inter = std::max(max_inter, inter);
  if (new_rows == max_rows && new_hidden == max_hidden && new_inter == max_inter && in_q8 && act_q8) return;
  max_rows = new_rows;
  max_hidden = new_hidden;
  max_inter = new_inter;
  in_q8 = align64_sb(in_q8_buf, size_t(max_rows) * size_t(max_hidden / 256));
  act_q8 = align64_sb(act_q8_buf, size_t(max_rows) * size_t(max_inter / 256));
  gu_out.resize(size_t(max_rows) * size_t(2 * max_inter));
  act_out.resize(size_t(max_rows) * size_t(max_inter));
}

void DenseCpuMlpScratch::clear() {
  max_rows = max_hidden = max_inter = 0;
  in_q8_buf.clear();
  act_q8_buf.clear();
  in_q8 = nullptr;
  act_q8 = nullptr;
  gu_out.clear();
  act_out.clear();
}

size_t DenseCpuMlpScratch::bytes() const {
  return in_q8_buf.capacity() + act_q8_buf.capacity() + gu_out.capacity() * sizeof(float) +
         act_out.capacity() * sizeof(float);
}

void dense_cpu_mlp_run(const DenseCpuMlpLayer& layer, const float* x_norm, int ld_x, int rows, float* out, int ld_out,
                       DenseCpuMlpScratch& scratch, ColdPool* pool, Q4KPanelIsa isa) {
  if (rows <= 0) return;
  if (!layer.valid() || !x_norm || !out || ld_x < layer.hidden || ld_out < layer.hidden) {
    throw std::invalid_argument("dense_cpu_mlp_run: invalid layer, pointers, or strides");
  }
  const int H = layer.hidden;
  const int I = layer.inter;
  const int n_sb_h = H / 256;
  const int n_sb_i = I / 256;
  const Q4KPanelIsa resolved = q4k_panel_resolve_isa(isa);
  const CpuIsa q8_isa = q8_isa_for(resolved);
  scratch.ensure(rows, H, I);

  // 1. Quantize float32 RMSNorm output [rows, H] -> Q8CudaSB [rows, H/256] matching CUDA k_stage_q8_round_fast.
  // Stack-allocated pointer tables for decode rounds (rows <= 64) avoid any per-round heap allocation.
  constexpr int kStackRows = 64;
  const Q8CudaSB* in_ptrs_stack[kStackRows];
  const Q8CudaSB* act_ptrs_stack[kStackRows];
  std::vector<const Q8CudaSB*> in_ptrs_heap, act_ptrs_heap;
  const Q8CudaSB** in_ptrs = in_ptrs_stack;
  const Q8CudaSB** act_ptrs = act_ptrs_stack;
  if (rows > kStackRows) {
    in_ptrs_heap.resize(size_t(rows));
    act_ptrs_heap.resize(size_t(rows));
    in_ptrs = in_ptrs_heap.data();
    act_ptrs = act_ptrs_heap.data();
  }
  for (int r = 0; r < rows; ++r) {
    in_ptrs[r] = scratch.in_q8 + size_t(r) * size_t(n_sb_h);
    act_ptrs[r] = scratch.act_q8 + size_t(r) * size_t(n_sb_i);
  }
  if (pool && pool->threads() > 1 && rows > 1) {
    pool->run(rows, [&](int r) {
      quantize_q8_cuda(x_norm + size_t(r) * size_t(ld_x), scratch.in_q8 + size_t(r) * size_t(n_sb_h), H, q8_isa);
    });
  } else {
    for (int r = 0; r < rows; ++r) {
      quantize_q8_cuda(x_norm + size_t(r) * size_t(ld_x), scratch.in_q8 + size_t(r) * size_t(n_sb_h), H, q8_isa);
    }
  }

  // 2. gate|up FQ4_K GEMM (32-stream warp xor-tree, 0 ULP vs CUDA k_round_blocks_q8 / mma / cols / split).
  const int ld_gu = 2 * I;
  if (layer.separate_gu) {
    q4k_panel_gemm_cuda_exact_mt(layer.gate_up, in_ptrs, rows, scratch.gu_out.data(), ld_gu, pool, resolved);
    q4k_panel_gemm_cuda_exact_mt(layer.up, in_ptrs, rows, scratch.gu_out.data() + I, ld_gu, pool, resolved);
  } else {
    q4k_panel_gemm_cuda_exact_mt(layer.gate_up, in_ptrs, rows, scratch.gu_out.data(), ld_gu, pool, resolved);
  }

  // 3 & 4. Bit-exact binary32 SwiGLU (situ_exact::situ) + Q8CudaSB quantization per 256-wide super-block.
  auto act_and_quant_sb = [&](int r, int sb0, int sb1) {
    const float* g_row = scratch.gu_out.data() + size_t(r) * size_t(ld_gu);
    const float* u_row = g_row + I;
    float* a_row = scratch.act_out.data() + size_t(r) * size_t(I);
    Q8CudaSB* q_row = scratch.act_q8 + size_t(r) * size_t(n_sb_i);
    for (int sb = sb0; sb < sb1; ++sb) {
      const int base = sb * 256;
      for (int j = 0; j < 256; ++j) {
        a_row[base + j] = situ_exact::situ(g_row[base + j], u_row[base + j], 0.f, 0.f);
      }
      quantize_q8_cuda(a_row + base, q_row + sb, 256, q8_isa);
    }
  };
  if (pool && pool->threads() > 1 && rows * n_sb_i >= 16) {
    const int total_sb = rows * n_sb_i;
    const int chunk = std::max(1, total_sb / (pool->threads() * 4));
    const int tasks = (total_sb + chunk - 1) / chunk;
    pool->run(tasks, [&](int t) {
      const int idx0 = t * chunk;
      const int idx1 = std::min(total_sb, idx0 + chunk);
      for (int idx = idx0; idx < idx1;) {
        const int r = idx / n_sb_i;
        const int sb0 = idx % n_sb_i;
        const int sb1 = std::min(n_sb_i, sb0 + (idx1 - idx));
        act_and_quant_sb(r, sb0, sb1);
        idx += (sb1 - sb0);
      }
    });
  } else {
    for (int r = 0; r < rows; ++r) act_and_quant_sb(r, 0, n_sb_i);
  }

  // 5. down FQ4_K GEMM -> pre-post-norm float32 output [rows, ld_out].
  q4k_panel_gemm_cuda_exact_mt(layer.down, act_ptrs, rows, out, ld_out, pool, resolved);
}

}  // namespace flyx::cuda
