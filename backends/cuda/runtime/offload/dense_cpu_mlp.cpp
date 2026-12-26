// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU dense Q4_K SwiGLU MLP execution (dense_cpu_mlp.h).
// Built for baseline x86-64 (or any other CPU) with -ffp-contract=off on GCC/Clang (FLYX_COLD_Q8_SOURCES) so
// situ_exact::situ matches CUDA __f*_rn 0-ULP; enters per-ISA SIMD kernels only through q4k_panel.h dispatch.
#include "backends/cuda/runtime/offload/dense_cpu_mlp.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

#include "backends/cuda/kernels/common/situ_exact.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "ops/dtype/ggml.h"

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

template <class T>
T* align64(std::vector<uint8_t>& buf, size_t count) {
  if (count == 0) {
    buf.clear();
    return nullptr;
  }
  buf.assign(count * sizeof(T) + 64u, 0);
  const uintptr_t p = reinterpret_cast<uintptr_t>(buf.data());
  const uintptr_t aligned = (p + 63u) & ~uintptr_t(63u);
  return reinterpret_cast<T*>(aligned);
}

// `rows` raw block_q4_K rows at `data`, their outputs in columns n0 .. n0 + rows of the projection's output.
struct WeightRows {
  const uint8_t* data = nullptr;
  int n0 = 0;
  int rows = 0;
};

// y[m * ldy + w.n0 + r] for every row r of the parts, in pieces the pool's workers claim one at a time.
void project(const WeightRows* parts, int n_parts, int K, const Q8CudaSB* const* A, const Q8CudaT8* T, int M,
             float* y, size_t ldy, ColdPool* pool, Q4KPanelIsa isa) {
  const size_t row_bytes = size_t(K / 256) * sizeof(ops::ggml::block_q4_K);
  const int threads = pool ? pool->threads() : 1;
  if (threads <= 1) {
    for (int i = 0; i < n_parts; ++i)
      q4k_rows_cuda_exact(parts[i].data, row_bytes, K, A, T, M, y + parts[i].n0, ldy, 0, parts[i].rows, isa);
    return;
  }
  int total = 0;
  for (int i = 0; i < n_parts; ++i) total += parts[i].rows;
  // Pieces of 16..256 rows, about 32 a thread: a worker a quota or another process slows takes fewer of them.
  const int per = std::clamp((total / (32 * threads) + 15) / 16 * 16, 16, 256);
  int first[3] = {0, 0, 0};  // parts[i]'s first piece
  for (int i = 0; i < n_parts; ++i) first[i + 1] = first[i] + (parts[i].rows + per - 1) / per;
  pool->run(first[n_parts], [&](int piece) {
    const int i = piece >= first[1] ? 1 : 0;
    const WeightRows& w = parts[i];
    const int r0 = (piece - first[i]) * per;
    q4k_rows_cuda_exact(w.data, row_bytes, K, A, T, M, y + w.n0, ldy, r0, std::min(w.rows, r0 + per), isa);
  });
}

}  // namespace

DenseCpuMlpLayout dense_cpu_mlp_layout(Q4KPanelIsa isa) {
  return q4k_panel_resolve_isa(isa) == Q4KPanelIsa::avx_vnni ? DenseCpuMlpLayout::in_place : DenseCpuMlpLayout::panels;
}

DenseCpuMlpLayer dense_cpu_mlp_layer(int hidden, int inter, const uint8_t* raw_gu, const uint8_t* raw_up,
                                     const uint8_t* raw_down, DenseCpuMlpLayout layout, ColdPool* pool) {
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
  out.gate_up = raw_gu;
  out.up = raw_up;
  out.down = raw_down;
  if (layout == DenseCpuMlpLayout::panels) {
    out.gate_up_panels = repack_q4k_panels(raw_gu, raw_up ? inter : 2 * inter, hidden, pool);
    if (raw_up) out.up_panels = repack_q4k_panels(raw_up, inter, hidden, pool);
    out.down_panels = repack_q4k_panels(raw_down, hidden, inter, pool);
  }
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
  in_q8 = align64<Q8CudaSB>(in_q8_buf, size_t(max_rows) * size_t(max_hidden / 256));
  act_q8 = align64<Q8CudaSB>(act_q8_buf, size_t(max_rows) * size_t(max_inter / 256));
  in_t = align64<Q8CudaT8>(in_t_buf, q4k_rows_transposed_blocks(max_rows, max_hidden));
  act_t = align64<Q8CudaT8>(act_t_buf, q4k_rows_transposed_blocks(max_rows, max_inter));
  gu_out.resize(size_t(max_rows) * size_t(2 * max_inter));
  act_out.resize(size_t(max_rows) * size_t(max_inter));
}

void DenseCpuMlpScratch::clear() {
  max_rows = max_hidden = max_inter = 0;
  in_q8_buf.clear();
  act_q8_buf.clear();
  in_t_buf.clear();
  act_t_buf.clear();
  in_q8 = nullptr;
  act_q8 = nullptr;
  in_t = nullptr;
  act_t = nullptr;
  gu_out.clear();
  act_out.clear();
}

size_t DenseCpuMlpScratch::bytes() const {
  return in_q8_buf.capacity() + act_q8_buf.capacity() + in_t_buf.capacity() + act_t_buf.capacity() +
         gu_out.capacity() * sizeof(float) + act_out.capacity() * sizeof(float);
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
  // Read in place, from kQ4KRowsSideBySide rows the projections read the rows eight side by side, each row put in its
  // lane by the thread that quantized it.
  const bool side_by_side = !layer.repacked() && rows >= kQ4KRowsSideBySide;
  const Q8CudaT8* in_t = side_by_side ? scratch.in_t : nullptr;
  const Q8CudaT8* act_t = side_by_side ? scratch.act_t : nullptr;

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
  auto quantize_in = [&](int r) {
    Q8CudaSB* q_row = scratch.in_q8 + size_t(r) * size_t(n_sb_h);
    quantize_q8_cuda(x_norm + size_t(r) * size_t(ld_x), q_row, H, q8_isa);
    if (side_by_side) {
      Q8CudaT8* t = scratch.in_t + size_t(r / 8) * size_t(n_sb_h);
      for (int sb = 0; sb < n_sb_h; ++sb) q4k_rows_transpose_row(q_row[sb], r % 8, t[sb]);
    }
  };
  if (pool && pool->threads() > 1 && rows > 1) {
    pool->run(rows, quantize_in);
  } else {
    for (int r = 0; r < rows; ++r) quantize_in(r);
  }

  // 2. gate|up Q4_K projection (32-stream warp xor-tree, 0 ULP vs CUDA k_round_blocks_q8 / mma / cols / split).
  const int ld_gu = 2 * I;
  const WeightRows gu_stacked[1] = {{layer.gate_up, 0, 2 * I}};
  const WeightRows gu_separate[2] = {{layer.gate_up, 0, I}, {layer.up, I, I}};
  if (layer.repacked()) {
    q4k_panel_gemm_cuda_exact_mt(layer.gate_up_panels, in_ptrs, rows, scratch.gu_out.data(), ld_gu, pool, resolved);
    if (layer.separate_gu())
      q4k_panel_gemm_cuda_exact_mt(layer.up_panels, in_ptrs, rows, scratch.gu_out.data() + I, ld_gu, pool, resolved);
  } else if (layer.separate_gu()) {
    project(gu_separate, 2, H, in_ptrs, in_t, rows, scratch.gu_out.data(), size_t(ld_gu), pool, resolved);
  } else {
    project(gu_stacked, 1, H, in_ptrs, in_t, rows, scratch.gu_out.data(), size_t(ld_gu), pool, resolved);
  }

  // 3 & 4. Bit-exact binary32 SwiGLU (situ_exact::situ) + Q8CudaSB quantization per 256-wide super-block.
  auto act_and_quant_sb = [&](int r, int sb0, int sb1) {
    const float* g_row = scratch.gu_out.data() + size_t(r) * size_t(ld_gu);
    const float* u_row = g_row + I;
    float* a_row = scratch.act_out.data() + size_t(r) * size_t(I);
    Q8CudaSB* q_row = scratch.act_q8 + size_t(r) * size_t(n_sb_i);
    Q8CudaT8* t = side_by_side ? scratch.act_t + size_t(r / 8) * size_t(n_sb_i) : nullptr;
    for (int sb = sb0; sb < sb1; ++sb) {
      const int base = sb * 256;
      for (int j = 0; j < 256; ++j) {
        a_row[base + j] = situ_exact::situ(g_row[base + j], u_row[base + j], 0.f, 0.f);
      }
      quantize_q8_cuda(a_row + base, q_row + sb, 256, q8_isa);
      if (t) q4k_rows_transpose_row(q_row[sb], r % 8, t[sb]);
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

  // 5. down Q4_K projection -> pre-post-norm float32 output [rows, ld_out].
  const WeightRows down[1] = {{layer.down, 0, H}};
  if (layer.repacked()) {
    q4k_panel_gemm_cuda_exact_mt(layer.down_panels, act_ptrs, rows, out, ld_out, pool, resolved);
  } else {
    project(down, 1, I, act_ptrs, act_t, rows, out, size_t(ld_out), pool, resolved);
  }
}

Q4KPanelRates measure_dense_cpu_mlp_rates(int threads, CpuIsa limit, size_t stream_bytes) {
  Q4KPanelRates out{};
  threads = std::max(1, threads);
  const Q4KPanelIsa isa = q4k_panel_isa_from_cpu_isa(limit);
  const DenseCpuMlpLayout layout = dense_cpu_mlp_layout(isa);
  constexpr int kHidden = 4096;
  constexpr int kWidest = kDenseCpuMlpWidths[Q4KPanelRates::kWidths - 1];
  // Raw Q4_K bytes of stacked gate|up [2*I, H] + down [H, I] = 3 * H * I * (144 / 256).
  const size_t bytes_per_i = 3u * size_t(kHidden / 256) * sizeof(ops::ggml::block_q4_K);
  const int raw_i = int((stream_bytes + bytes_per_i - 1) / bytes_per_i);
  const int inter = std::max(1024, ((raw_i + 255) / 256) * 256);
  const size_t gu_row_bytes = size_t(kHidden / 256) * sizeof(ops::ggml::block_q4_K);
  const size_t dn_row_bytes = size_t(inter / 256) * sizeof(ops::ggml::block_q4_K);
  const size_t gu_bytes = size_t(2 * inter) * gu_row_bytes;
  const size_t dn_bytes = size_t(kHidden) * dn_row_bytes;

  std::vector<uint8_t> raw_gu, raw_down;
  try {
    raw_gu.resize(gu_bytes);
    raw_down.resize(dn_bytes);
  } catch (const std::bad_alloc&) {
    return out;
  }
  ColdPool pool(threads, 200);
  auto fill_q4k = [&](uint8_t* dst, int rows, int n_sb) {
    const size_t rb = size_t(n_sb) * sizeof(ops::ggml::block_q4_K);
    const int tasks = std::min(rows, threads * 4);
    auto range = [&](int t) {
      const int r0 = int(size_t(rows) * size_t(t) / size_t(tasks));
      const int r1 = int(size_t(rows) * size_t(t + 1) / size_t(tasks));
      for (int r = r0; r < r1; ++r) {
        for (int sb = 0; sb < n_sb; ++sb) {
          ops::ggml::block_q4_K b{};
          b.data.data.d = uint16_t(0x2800u | ((r + sb) & 0x01FFu));
          b.data.data.dmin = uint16_t(0x2400u | ((r * 3 + sb) & 0x01FFu));
          std::memset(b.scales, 17, sizeof(b.scales));
          std::memset(b.qs, 0x5a, sizeof(b.qs));
          std::memcpy(dst + size_t(r) * rb + size_t(sb) * sizeof(b), &b, sizeof(b));
        }
      }
    };
    if (threads > 1 && tasks > 1) pool.run(tasks, range);
    else range(0);
  };
  fill_q4k(raw_gu.data(), 2 * inter, kHidden / 256);
  fill_q4k(raw_down.data(), kHidden, inter / 256);

  DenseCpuMlpLayer layer;
  const auto t_layer = std::chrono::steady_clock::now();
  try {
    layer = dense_cpu_mlp_layer(kHidden, inter, raw_gu.data(), nullptr, raw_down.data(), layout, &pool);
  } catch (const std::bad_alloc&) {
    return out;
  }
  const double layer_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_layer).count();
  if (layout == DenseCpuMlpLayout::panels) {
    if (layer_s > 0.0) out.repack_gbs = double(gu_bytes + dn_bytes) / layer_s / 1e9;
    // Free raw weights before timing so resident RAM stays bounded to the repacked panels.
    std::vector<uint8_t>().swap(raw_gu);
    std::vector<uint8_t>().swap(raw_down);
    layer.gate_up = nullptr;
    layer.down = nullptr;
  }

  std::vector<float> x, y;
  DenseCpuMlpScratch scratch;
  try {
    x.resize(size_t(kWidest) * size_t(kHidden));
    y.assign(size_t(kWidest) * size_t(kHidden), 0.f);
    scratch.ensure(kWidest, kHidden, inter);
  } catch (const std::bad_alloc&) {
    return Q4KPanelRates{};  // none measured, as where a width's passes time none
  }
  for (int m = 0; m < kWidest; ++m)
    for (int k = 0; k < kHidden; ++k) x[size_t(m) * kHidden + size_t(k)] = 0.0625f * float(((m * 7 + k) & 15) - 8);

  const double raw_bytes = double(gu_bytes + dn_bytes);
  // Each width's best of three timed passes after one that warms the pool's threads.
  double best_s = 0.0;
  for (int k = 0; k < Q4KPanelRates::kWidths; ++k) {
    const int rows = kDenseCpuMlpWidths[k];
    best_s = 0.0;
    for (int pass = 0; pass < 4; ++pass) {
      const auto t0 = std::chrono::steady_clock::now();
      dense_cpu_mlp_run(layer, x.data(), kHidden, rows, y.data(), kHidden, scratch, &pool, isa);
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (pass > 0 && (best_s == 0.0 || s < best_s)) best_s = s;
    }
    if (!(best_s > 0.0)) return Q4KPanelRates{};
    out.widths[k] = rows;
    out.width_read_gbs[k] = raw_bytes / best_s / 1e9;
  }
  out.bw_gbs = out.width_read_gbs[0];
  out.gflops = 6.0 * double(kHidden) * double(inter) * double(kWidest) / best_s / 1e9;
  volatile float keep = y[0];
  (void)keep;
  return out;
}

}  // namespace flyx::cuda
