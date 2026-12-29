// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/row_pool.h"
#include "ops/dtype/ref.h"

#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <string_view>

namespace flyx::bench {
namespace {
int positive(const char* arg, int maximum) {
  const std::string_view text(arg);
  int n = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), n);
  return error == std::errc{} && end == text.data() + text.size() && n > 0 && n <= maximum ? n : 0;
}
} // namespace

int cold_dot_bench(int argc, char** argv) {
  using namespace flyx::cuda;
  if (argc != 4) {
    std::fprintf(stderr, "usage: cuda_bench cold_dot COLUMNS PROJECTION_ROWS THREADS ACTIVATION_ROWS\n");
    return 2;
  }
  const int cols = positive(argv[0], 65536), rows = positive(argv[1], 65536);
  const int threads = positive(argv[2], 256), count = positive(argv[3], 32);
  if (!cols || cols % 32 || !rows || !threads || !count) return 2;
  RowPool pool(threads, true);
  std::mt19937 rng(817);
  std::vector<float> input(size_t(cols) * count), output(size_t(rows) * count);
  for (auto& x : input) x = float(int(rng() % 1024) - 512) / 512.f;
  std::vector<ColdQ8> q(input.size() / 32), g(input.size() / 32);
  prepare_cold_q8(input.data(), q.data(), int(input.size()));
  quantize_ggml_q8_0(input.data(), g.data(), int(input.size()));
  std::array<int, 32> ids;
  std::iota(ids.begin(), ids.end(), 0);
  struct Type {
    int dtype;
    const char* name;
    bool ggml = false;  // expert_cpu_kernels: ggml's Q8_0 inputs and integer dots (cold_ggml_kernel)
    CpuIsa isa = CpuIsa::avx512;
    bool fast = false;  // the hybrid workers' whole-expert dots on split planes (cold_split_q8_project)
    bool vnni = true;   // false: the vpmaddubsw kernels on a CPU with AVX-VNNI or AVX-512 VNNI
  };
  const Type types[] = {{FLYX_DT_GGML_Q2_K, "Q2_K"},   {FLYX_DT_GGML_Q3_K, "Q3_K"},   {FLYX_DT_GGML_IQ3_XXS, "IQ3_XXS"},
                        {FLYX_DT_GGML_Q4_K, "Q4_K"},   {FLYX_DT_GGML_Q6_K, "Q6_K"},   {FLYX_DT_GGML_IQ2_S, "IQ2_S"},
                        {FLYX_DT_GGML_NVFP4, "NVFP4"}, {FLYX_DT_GGML_MXFP4, "MXFP4"}, {FLYX_DT_GGML_Q2_0, "Q2_0"},
                        {FLYX_DT_GGML_NVFP4, "NVFP4_ggml", true}, {FLYX_DT_GGML_Q8_0, "Q8_0"},
                        {FLYX_DT_GGML_Q8_0, "Q8_0_ggml", true},
                        {FLYX_DT_GGML_NVFP4, "NVFP4_ggml_avx2", true, CpuIsa::avx2},
                        {FLYX_DT_GGML_Q8_0, "Q8_0_ggml_avx2", true, CpuIsa::avx2},
                        {FLYX_DT_GGML_NVFP4, "NVFP4_ggml_scalar", true, CpuIsa::scalar},
                        {FLYX_DT_GGML_NVFP4, "NVFP4_fast", false, CpuIsa::avx512, true},
                        {FLYX_DT_GGML_Q8_0, "Q8_0_fast", false, CpuIsa::avx512, true},
                        {FLYX_DT_GGML_NVFP4, "NVFP4_fast_avx2", false, CpuIsa::avx2, true},
                        {FLYX_DT_GGML_Q8_0, "Q8_0_fast_avx2", false, CpuIsa::avx2, true},
                        {FLYX_DT_GGML_NVFP4, "NVFP4_fast_scalar", false, CpuIsa::scalar, true},
                        // Last, so the rows above keep their weights: the vpmaddubsw kernels where VNNI is there.
                        {FLYX_DT_GGML_NVFP4, "NVFP4_ggml_avx2_madd", true, CpuIsa::avx2, false, false},
                        {FLYX_DT_GGML_Q8_0, "Q8_0_ggml_avx2_madd", true, CpuIsa::avx2, false, false},
                        {FLYX_DT_GGML_NVFP4, "NVFP4_fast_avx2_madd", false, CpuIsa::avx2, true, false},
                        {FLYX_DT_GGML_Q8_0, "Q8_0_fast_avx2_madd", false, CpuIsa::avx2, true, false},
                        {FLYX_DT_GGML_NVFP4, "NVFP4_fast_512_madd", false, CpuIsa::avx512, true, false},
                        {FLYX_DT_GGML_Q8_0, "Q8_0_fast_512_madd", false, CpuIsa::avx512, true, false},
                        {FLYX_DT_BF16, "BF16", false, CpuIsa::avx512, true},
                        {FLYX_DT_BF16, "BF16_avx2", false, CpuIsa::avx2, true}};
  std::puts("dtype,threads,activation_rows,columns,projection_rows,compressed_GB_per_s,checksum");
  if (count == 1) {
    // Match the dot pass's expert-sized dispatches and disjoint row shards, but read unencoded words.
    const size_t words = size_t(cols) / 16, expert = size_t(rows) * words;
    const size_t banks = std::max<size_t>(1, (256u << 20) / (expert * sizeof(uint64_t)));
    std::vector<uint64_t> bank(banks * expert), checksums(rows);
    std::iota(bank.begin(), bank.end(), uint64_t{1});
    auto read = [&](size_t i) {
      pool.run(rows, [&](size_t first, size_t last) {
        for (size_t j = first; j < last; ++j) {
          const uint64_t* row = bank.data() + i * expert + j * words;
          checksums[j] = std::accumulate(row, row + words, uint64_t{0});
        }
      });
    };
    read(0);
    const auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < banks; ++i) read(i);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("raw64,%d,1,%d,%d,%.3f,%llu\n", threads, cols, rows, bank.size() * sizeof(uint64_t) / seconds / 1e9,
                static_cast<unsigned long long>(checksums.back()));
  }
  for (const auto& type : types) {
    if (type.dtype == FLYX_DT_BF16) {
      const size_t stride = 2 * size_t(cols), expert = size_t(rows) * stride;
      const size_t banks = std::max<size_t>(1, (256u << 20) / expert), packed = cold_bf16_packed_values(cols);
      std::vector<uint16_t> weights(banks * expert / 2);
      for (auto& w : weights) w = uint16_t(0x3c00 | (rng() & 0x80ff));
      std::vector<float> in(size_t(count) * packed);
      std::vector<const float*> in_rows;
      for (int r = 0; r < count; ++r) {
        cold_bf16_pack(input.data() + size_t(r) * cols, cols, in.data() + size_t(r) * packed, type.isa);
        in_rows.push_back(in.data() + size_t(r) * packed);
      }
      auto pass = [&](size_t bank) {
        const auto* w = reinterpret_cast<const uint8_t*>(weights.data()) + bank * expert;
        pool.run(rows, [&](size_t first, size_t last) {
          cold_bf16_project(w, stride, int(first), int(last), cols, in_rows.data(), ids.data(), count, 1.f,
                            output.data(), size_t(rows), type.isa);
        });
      };
      pass(0);
      const auto start = std::chrono::steady_clock::now();
      for (size_t i = 0; i < banks; ++i) pass(i);
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::printf("%s,%d,%d,%d,%d,%.3f,%.9g\n", type.name, threads, count, cols, rows, 2 * weights.size() / sec / 1e9,
                  double(output.back()));
      continue;
    }
    const size_t block = flyx_block_bytes(type.dtype);
    if (cols % flyx_block_values(type.dtype)) continue;
    const size_t stride = size_t(cols / flyx_block_values(type.dtype)) * block;
    const size_t expert = size_t(rows) * stride;
    const size_t banks = std::max<size_t>(1, (256u << 20) / expert);
    if (type.fast) {
      const int align = cold_split_block_align(type.dtype);
      if (!cold_split_dot_type(type.dtype) || align <= 0 || cols % align != 0) continue;
      const size_t p_stride = cold_row_payload_bytes(type.dtype, cols);
      const size_t s_stride = cold_row_scale_bytes(type.dtype, cols);
      const size_t p_expert = size_t(rows) * p_stride, s_expert = size_t(rows) * s_stride;
      std::vector<uint8_t> payload(banks * p_expert), scales(banks * s_expert);
      for (size_t j = 0; j < p_expert; ++j) payload[j] = uint8_t(rng());
      std::fill_n(scales.data(), s_expert, uint8_t(0x38));
      for (size_t n = 1; n < banks; ++n) {
        std::copy_n(payload.data(), p_expert, payload.data() + n * p_expert);
        std::copy_n(scales.data(), s_expert, scales.data() + n * s_expert);
      }
      std::vector<const ColdQ8*> qptrs(static_cast<size_t>(count));
      std::vector<int> out_rows(static_cast<size_t>(count));
      for (int r = 0; r < count; ++r) {
        qptrs[size_t(r)] = q.data() + size_t(r) * size_t(cols / 32);
        out_rows[size_t(r)] = r;
      }
      auto pass = [&](size_t bank) {
        const auto* p = payload.data() + bank * p_expert;
        const auto* s = scales.data() + bank * s_expert;
        pool.run(rows, [&](size_t first, size_t last) {
          cold_split_q8_project(type.dtype, p, p_stride, s, s_stride, int(first), int(last), cols, qptrs.data(),
                                out_rows.data(), count, 1.f, output.data(), size_t(rows), type.isa, type.vnni);
        });
      };
      pass(0);
      const auto start = std::chrono::steady_clock::now();
      for (size_t i = 0; i < banks; ++i) pass(i);
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::printf("%s,%d,%d,%d,%d,%.3f,%.9g\n", type.name, threads, count, cols, rows,
                  (payload.size() + scales.size()) / sec / 1e9, double(output.back()));
      continue;
    }
    std::vector<uint8_t> weights(banks * expert);
    // Rotate a deterministic bank through a footprint larger than the test machine's last-level cache.
    for (size_t j = 0; j < expert; ++j) weights[j] = uint8_t(rng());
    for (size_t j = 0; j < expert; j += block) {
      // Keep per-block scales finite in each quantization layout.
      weights[j + 1] = weights[j + 3] = weights[j + block - 1] = weights[j + block - 3] = 0x30;
      if (type.dtype == FLYX_DT_GGML_MXFP4) weights[j] = 126;
      if (type.dtype == FLYX_DT_GGML_NVFP4) std::fill_n(weights.data() + j, 4, uint8_t(0x38));
    }
    for (size_t n = 1; n < banks; ++n) std::copy_n(weights.data(), expert, weights.data() + n * expert);
    ExpertKernel shared = nullptr;
    const auto qdot = type.ggml ? cold_ggml_kernel(type.dtype, cols, type.isa, &shared, type.vnni) : cold_q8_kernel(type.dtype, type.isa, &shared);
    if (type.ggml && !qdot) continue;
    const auto fdot = type.ggml ? nullptr : cold_float_kernel(type.dtype, cols, type.isa, qdot ? nullptr : &shared);
    const ColdQ8* quant = type.ggml ? g.data() : q.data();
    ActRows x{ids.data(), count, 1, cols, type.dtype, input.data(), quant, 1.f, fdot, qdot};
    auto pass = [&](size_t bank) {
      auto* w = weights.data() + bank * expert;
      pool.run(rows, [&](size_t first, size_t last) {
        if (shared && count > 1) {
          shared(w, stride, int(first), int(last), x, output.data() + first, rows);
          return;
        }
        for (int r = 0; r < count; ++r)
          for (size_t j = first; j < last; ++j) {
            const auto* row = w + j * stride;
            const auto* values = input.data() + r * cols;
            output[size_t(r) * rows + j] = qdot   ? qdot(row, quant + r * (cols / 32), cols)
                                           : fdot ? fdot(row, values, cols)
                                                  : cold_dot_scalar(type.dtype, row, values, cols);
          }
      });
    };
    pass(0);
    const auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < banks; ++i) pass(i);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("%s,%d,%d,%d,%d,%.3f,%.9g\n", type.name, threads, count, cols, rows, weights.size() / sec / 1e9,
                double(output.back()));
  }
  return 0;
}
} // namespace flyx::bench
