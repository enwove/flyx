// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/row_pool.h"
#include "ops/activation/ref.h"
#include "ops/dtype/ref.h"
#include <cstring>
#include <cmath>
#include <atomic>
#include <thread>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace flyx::cuda {
ColdMatrix::ColdMatrix(const flyx_weight& w, int hot, const ExpertLayout& layout, bool keep_data)
    : first(hot),
      cold_count(int(w.t->shape[0]) - hot),
      rows(int(w.t->shape[1])),
      cols(int(w.t->shape[2])),
      dtype(w.t->dtype),
      q8(layout.format == ExpertLayout::ggml_blocks && w.activations == FLYX_ACT_Q8),
      a16h(layout.format == ExpertLayout::ggml_blocks && !q8),
      nvfp4(layout.format == ExpertLayout::nvfp4) {
  const size_t count = size_t(cold_count), nrows = size_mul(count, size_t(rows));
  if (w.scale2) {
    if (!w.scale2->data) throw std::runtime_error("missing cold expert scales");
    size_t n = 1;
    for (int i = 0; i < w.scale2->ndim; ++i) n = size_mul(n, size_t(w.scale2->shape[i]));
    if (n != 1 && n != size_t(w.t->shape[0])) throw std::runtime_error("invalid cold expert scale count");
    if (keep_data) {
      scales.reserve(count);
      for (size_t i = 0; i < count; ++i) scales.push_back(float(ops::load(w.scale2, n == 1 ? 0 : hot + i)));
    }
  }
  if (layout.format == ExpertLayout::bf16_rows && dtype != FLYX_DT_BF16) {
    dtype = FLYX_DT_BF16;
    stride = size_mul(size_t(cols), 2);
    if (keep_data) {
      data.resize(size_mul(nrows, stride));
      const size_t start = size_t(hot) * rows * cols;
      for (size_t i = 0; i < data.size() / 2; ++i) {
        uint16_t b = ops::bf16_bits(float(ops::load(w.t, start + i)));
        std::memcpy(data.data() + 2 * i, &b, 2);
      }
    }
  } else {
    stride = dtype == FLYX_DT_BF16 ? size_mul(size_t(cols), 2)
                                   : size_mul(size_t(cols / flyx_block_values(dtype)), size_t(flyx_block_bytes(dtype)));
    if (size_mul(layout.rows, stride) != w.t->nbytes) throw std::runtime_error("invalid cold expert payload size");
    if (keep_data) {
      const auto* src = static_cast<const uint8_t*>(w.t->data) + size_t(hot) * rows * stride;
      data.assign(src, src + size_mul(nrows, stride));
      if (nvfp4) {
        for (size_t offset = 0; offset < data.size(); offset += 36)
          for (int g = 0; g < 4; ++g) {
            auto& scale = data[offset + g];
            if (scale == 255) throw std::runtime_error("invalid NVFP4 cold expert scale");
            scale = scale == 127 ? 0 : uint8_t(scale & 127);
          }
      }
    }
  }
}

void ColdMatrix::prepare(float* x, bool vector_nvfp4) const {
  if (q8) {
    round_cold_q8(x, cols, max_isa);
  } else if (a16h) {
    ops::round_a16h(x, cols);
  } else if (nvfp4 && !vector_nvfp4) {
    for (int i = 0; i < cols; ++i) x[i] = float(ops::round_bf16(x[i]));
  }
}

void ColdMatrix::quantize(const float* x, ColdQ8* out) const {
  if (ggml)
    quantize_ggml_q8_0(x, out, cols, max_isa);
  else
    prepare_cold_q8(x, out, cols, max_isa);
}

namespace {
enum class Inputs { quant, scalar, floats };
template <Inputs In>
void project_rows(const uint8_t* weights, size_t stride, int begin, int end, const ActRows& x, float* out,
                  size_t ld_out) {
  for (int r = 0; r < x.n_rows; ++r) {
    const size_t row = size_t(x.slots[r] / x.divisor);
    const float* values = x.values + row * x.cols;
    const ColdQ8* quant = x.quant + row * (x.cols / 32);
    for (int j = begin; j < end; ++j) {
      const auto* w = weights + size_t(j) * stride;
      float dot;
      if constexpr (In == Inputs::quant)
        dot = x.quant_dot(w, quant, x.cols);
      else if constexpr (In == Inputs::scalar)
        dot = cold_dot_scalar(x.dtype, w, values, x.cols);
      else
        dot = x.float_dot(w, values, x.cols);
      out[size_t(r) * ld_out + j - begin] = x.gain * dot;
    }
  }
}
}  // namespace

void ColdMatrix::resolve(int simd, bool integer, bool fast, bool gpu, bool exact, bool planes) {
  max_isa = cpu_isa_limit(simd);
  shared_kernel = nullptr;
  plane_quant_dot = nullptr;
  plane_shared_kernel = nullptr;
  uses_planes = false;
  exact_situ = exact;
  // The GPU's q8 order directly from the bank planes (expert_cpu_planes=1): drops ColdMatrix::data.
  if (planes && gpu && (nvfp4 || q8) &&
      (plane_quant_dot = cold_gpu_q8_plane_kernel(dtype, cols, max_isa, &plane_shared_kernel))) {
    uses_planes = true;
    gpu_order = true;
    ggml = false;
    quant_dot = nullptr;
    float_dot = nullptr;
    kernel = nullptr;
    return;
  }
  // The GPU's q8 order (expert_cpu_order=gpu): GGUF NVFP4, and Q8_0 on 8-bit inputs, on the GPU's 8-bit groups.
  gpu_order = gpu && (nvfp4 || q8) && (quant_dot = cold_gpu_q8_kernel(dtype, cols, max_isa, &shared_kernel));
  if (gpu_order) {
    ggml = false;
    float_dot = nullptr;
    kernel = project_rows<Inputs::quant>;
    return;
  }
  // llama.cpp's CPU arithmetic for GGUF NVFP4, and for Q8_0 where the GPU too takes 8-bit inputs (not under
  // --activations exact): Basalt's, the CPU path's own contract (placement-dependent output).
  ggml = fast && (nvfp4 || q8) && (quant_dot = cold_ggml_kernel(dtype, cols, max_isa, &shared_kernel));
  if (ggml) {
    float_dot = nullptr;
    kernel = project_rows<Inputs::quant>;
    return;
  }
  quant_dot = q8 && integer ? cold_q8_kernel(dtype, max_isa, &shared_kernel) : nullptr;
  float_dot = cold_float_kernel(dtype, cols, max_isa, quant_dot ? nullptr : &shared_kernel);
  kernel = quant_dot   ? project_rows<Inputs::quant>
           : float_dot ? project_rows<Inputs::floats>
                       : project_rows<Inputs::scalar>;
}
void ColdMatrix::project_columns(const Groups& groups, int group, int j0, int j1, bool gate, float beta,
                                 float linear_beta, const float* values, const ColdQ8* quant, float* output) const {
  const int width = gate ? rows / 2 : rows;
  constexpr int tile = 32;
  float lo[ColdShape::chunk * tile], hi[ColdShape::chunk * tile];
  const int expert = groups.ids[groups.slots[groups.offsets[group]]] - first;
  if (uses_planes) {
    const size_t bank_group = size_t(expert) / bank.count;
    const size_t lane = size_t(expert) % bank.count;
    const size_t n = std::min(bank.count, size_t(cold_count) - bank_group * bank.count);
    const uint8_t* image = archive_data() + bank_group * bank.bytes(bank.count);
    const uint8_t* payload = image + lane * bank.payload;
    const uint8_t* scale = image + bank.scale_offset(n) + lane * bank.scale;
    float gain = 1.f;
    if (bank.gains) std::memcpy(&gain, image + bank.gain_offset(n) + lane * sizeof(float), sizeof(float));
    const size_t p_stride = bank.payload / size_t(rows);
    const size_t s_stride = bank.scale / size_t(rows);
    for (int offset = groups.offsets[group]; offset < groups.offsets[group + 1];) {
      const int count = std::min(ColdShape::chunk, groups.offsets[group + 1] - offset);
      ActRows x{groups.slots + offset, count, gate ? groups.top_k : 1, cols, dtype, values, quant, gain, nullptr,
                nullptr};
      if (!gate && count == 1) {
        plane_shared_kernel(payload, p_stride, scale, s_stride, j0, j1, x, output + size_t(*x.slots) * width + j0,
                            width);
      } else {
        for (int j = j0; j < j1; j += tile) {
          const int stop = std::min(j + tile, j1);
          plane_shared_kernel(payload, p_stride, scale, s_stride, j, stop, x, lo, tile);
          if (gate) plane_shared_kernel(payload, p_stride, scale, s_stride, width + j, width + stop, x, hi, tile);
          for (int r = 0; r < count; ++r) {
            const size_t at = size_t(x.slots[r]) * width + j;
            if (gate && exact_situ) {
              cold_situ_exact(lo + r * tile, hi + r * tile, stop - j, beta, linear_beta, output + at);
            } else if (gate) {
              for (int c = 0; c < stop - j; ++c) {
                const float a = lo[r * tile + c], b = hi[r * tile + c];
                output[at + c] = float(beta > 0 ? ops::situ(a, b, beta, linear_beta) : ops::silu(a) * b);
              }
            } else {
              std::copy_n(lo + r * tile, stop - j, output + at);
            }
          }
        }
      }
      offset += count;
    }
    return;
  }
  const auto* w = data.data() + size_t(expert) * rows * stride;
  for (int offset = groups.offsets[group]; offset < groups.offsets[group + 1];) {
    const int count = std::min(ColdShape::chunk, groups.offsets[group + 1] - offset);
    ActRows x{groups.slots + offset,
              count,
              gate ? groups.top_k : 1,
              cols,
              dtype,
              values,
              quant,
              scales.empty() ? 1.f : scales[expert],
              float_dot,
              quant_dot};
    const auto project_tile = count > 1 && shared_kernel ? shared_kernel : kernel;
    if (!gate && count == 1) {
      kernel(w, stride, j0, j1, x, output + size_t(*x.slots) * width + j0, width);
    } else {
      for (int j = j0; j < j1; j += tile) {
        const int stop = std::min(j + tile, j1);
        project_tile(w, stride, j, stop, x, lo, tile);
        if (gate) project_tile(w, stride, width + j, width + stop, x, hi, tile);
        for (int r = 0; r < count; ++r) {
          const size_t at = size_t(x.slots[r]) * width + j;
          if (gate && exact_situ) {
            cold_situ_exact(lo + r * tile, hi + r * tile, stop - j, beta, linear_beta, output + at);
          } else if (gate) {
            for (int c = 0; c < stop - j; ++c) {
              const float a = lo[r * tile + c], b = hi[r * tile + c];
              output[at + c] = float(beta > 0 ? ops::situ(a, b, beta, linear_beta) : ops::silu(a) * b);
            }
          } else {
            std::copy_n(lo + r * tile, stop - j, output + at);
          }
        }
      }
    }
    offset += count;
  }
}

void ColdMatrix::project(RowPool& pool, const Groups& groups, bool gate, float beta, float linear_beta,
                         const float* values, const ColdQ8* quant, float* output) const {
  const int width = gate ? rows / 2 : rows;
  constexpr size_t rows_per_line = 64 / sizeof(float);
  const size_t lines = (size_t(width) + rows_per_line - 1) / rows_per_line;
  pool.run(size_mul(size_t(groups.count), lines), [&](size_t begin, size_t end) {
    // Each worker owns a contiguous range of projection rows. Bind its activations once per expert.
    while (begin < end) {
      const size_t group = begin / lines;
      const size_t stop_line = std::min(end, (group + 1) * lines);
      const int j0 = int((begin % lines) * rows_per_line);
      const int j1 = int(std::min(size_t(width), (stop_line - group * lines) * rows_per_line));
      project_columns(groups, int(group), j0, j1, gate, beta, linear_beta, values, quant, output);
      begin = stop_line;
    }
  });
}

void cold_visit(ColdPool& pool, const ColdVisit& v) {
  const ColdMatrix &gu = *v.gate_up, &dn = *v.down;
  const int width = gu.rows / 2;
  // Tasks of 32 SiTU columns (64 weight rows) and of 64 down rows: some 80 KiB of NVFP4 weights each at Inkling's
  // shapes, several a worker even for one expert.
  constexpr int kGateCols = 32, kDownRows = 64;
  const int gate_parts = (width + kGateCols - 1) / kGateCols, down_parts = (dn.rows + kDownRows - 1) / kDownRows;
  const int n = v.groups.count;
  std::vector<std::atomic<int>> left(static_cast<size_t>(n)), ready(static_cast<size_t>(n));
  for (int g = 0; g < n; ++g) {
    left[size_t(g)].store(gate_parts, std::memory_order_relaxed);
    ready[size_t(g)].store(0, std::memory_order_relaxed);
  }
  // A part that throws still counts and readies its expert, so no down part waits for it; the pool rethrows.
  std::atomic<bool> failed{false};
  pool.run(n * (gate_parts + down_parts), [&](int task) {
    if (task < n * gate_parts) {
      const int g = task / gate_parts, part = task % gate_parts;
      auto finish = [&] {
        // The expert's last gate|up part prepares its slots' down inputs; its down parts wait for that.
        if (left[size_t(g)].fetch_sub(1, std::memory_order_acq_rel) != 1) return;
        try {
          if (!failed.load(std::memory_order_relaxed))
            for (int i = v.groups.offsets[g]; i < v.groups.offsets[g + 1]; ++i) v.prepare_down(v.groups.slots[i]);
        } catch (...) {
          failed.store(true, std::memory_order_relaxed);
          ready[size_t(g)].store(1, std::memory_order_release);
          throw;
        }
        ready[size_t(g)].store(1, std::memory_order_release);
      };
      try {
        gu.project_columns(v.groups, g, part * kGateCols, std::min(width, (part + 1) * kGateCols), true, v.beta,
                           v.linear_beta, v.values, v.quant, v.act);
      } catch (...) {
        failed.store(true, std::memory_order_relaxed);
        finish();
        throw;
      }
      finish();
      return;
    }
    task -= n * gate_parts;
    const int g = task / down_parts, part = task % down_parts;
    // Every gate|up part is claimed before any down part, so this waits only for parts already running.
    while (!ready[size_t(g)].load(std::memory_order_acquire)) {
#if defined(_M_X64) || defined(__x86_64__)
      _mm_pause();
#else
      std::this_thread::yield();
#endif
    }
    if (failed.load(std::memory_order_relaxed)) return;
    dn.project_columns(v.groups, g, part * kDownRows, std::min(dn.rows, (part + 1) * kDownRows), false, 0.f, 0.f,
                       v.act, v.down_quant, v.output);
  });
}
}  // namespace flyx::cuda
