// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/cold_rates.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/row_pool.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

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
  std::vector<int> out_rows(static_cast<size_t>(count));
  std::iota(out_rows.begin(), out_rows.end(), 0);
  auto squared = input;
  for (float& x : squared) x = x > 0 ? x * x : 0;
  // The CPU pool's kernels: cold_split_project's block types on their split planes, and rows held as bfloat16.
  struct Type {
    int dtype;
    const char* name;
    CpuIsa isa = CpuIsa::avx512;
    bool vnni = true;  // false: force vpmaddubsw on a CPU with AVX-VNNI or AVX-512 VNNI
    bool relu2 = false;
  };
  const Type types[] = {{FLYX_DT_GGML_NVFP4, "NVFP4"},
                        {FLYX_DT_GGML_NVFP4, "NVFP4_512_madd", CpuIsa::avx512, false},
                        {FLYX_DT_GGML_NVFP4, "NVFP4_avx2", CpuIsa::avx2},
                        {FLYX_DT_GGML_NVFP4, "NVFP4_avx2_madd", CpuIsa::avx2, false},
                        {FLYX_DT_GGML_NVFP4, "NVFP4_scalar", CpuIsa::scalar},
                        {FLYX_DT_GGML_Q8_0, "Q8_0"},
                        {FLYX_DT_GGML_Q8_0, "Q8_0_512_madd", CpuIsa::avx512, false},
                        {FLYX_DT_GGML_Q8_0, "Q8_0_avx2", CpuIsa::avx2},
                        {FLYX_DT_GGML_Q8_0, "Q8_0_avx2_madd", CpuIsa::avx2, false},
                        {FLYX_DT_GGML_IQ3_XXS, "IQ3_XXS"},
                        {FLYX_DT_GGML_IQ3_XXS, "IQ3_XXS_avx2", CpuIsa::avx2},
                        {FLYX_DT_GGML_IQ2_S, "IQ2_S"},
                        {FLYX_DT_GGML_IQ2_XS, "IQ2_XS"},
                        {FLYX_DT_GGML_IQ2_XXS, "IQ2_XXS"},
                        {FLYX_DT_GGML_IQ1_S, "IQ1_S"},
                        {kColdBf16Rows, "BF16"},
                        {kColdBf16Rows, "BF16_avx2", CpuIsa::avx2},
                        {FLYX_DT_GGML_MXFP4, "MXFP4"},
                        {FLYX_DT_GGML_MXFP4, "MXFP4_relu2", CpuIsa::avx512, true, true}};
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
    if (cols % cold_split_block_align(type.dtype)) continue;
    const bool bf16 = type.dtype == kColdBf16Rows;
    const size_t p_stride = cold_row_payload_bytes(type.dtype, cols), s_stride = cold_row_scale_bytes(type.dtype, cols);
    const size_t p_expert = size_t(rows) * p_stride, s_expert = size_t(rows) * s_stride;
    // Rotate a deterministic bank through a footprint larger than the test machine's last-level cache.
    const size_t banks = std::max<size_t>(1, (256u << 20) / (p_expert + s_expert));
    std::vector<uint8_t> payload(banks * p_expert), scales(banks * s_expert);
    for (size_t j = 0; j < p_expert; ++j) payload[j] = bf16 && j % 2 ? uint8_t(0x3c) : uint8_t(rng());
    std::fill_n(scales.data(), s_expert, cold_probe_scale_byte(type.dtype));
    for (size_t n = 1; n < banks; ++n) {
      std::copy_n(payload.data(), p_expert, payload.data() + n * p_expert);
      std::copy_n(scales.data(), s_expert, scales.data() + n * s_expert);
    }
    const size_t packed = cold_bf16_packed_values(cols), groups = size_t(cols) / 32;
    std::vector<ColdQ8> q(bf16 ? 0 : size_t(count) * groups);
    std::vector<float> f(bf16 ? size_t(count) * packed : 0);
    std::vector<const ColdQ8*> q_rows;
    std::vector<const float*> f_rows;
    for (int r = 0; r < count; ++r) {
      const float* x = (type.relu2 ? squared : input).data() + size_t(r) * cols;
      if (bf16) {
        cold_bf16_pack(x, cols, f.data() + size_t(r) * packed, type.isa);
        f_rows.push_back(f.data() + size_t(r) * packed);
      } else {
        prepare_cold_q8(x, q.data() + size_t(r) * groups, cols);
        q_rows.push_back(q.data() + size_t(r) * groups);
      }
    }
    auto pass = [&](size_t bank) {
      const uint8_t *p = payload.data() + bank * p_expert, *s = scales.data() + bank * s_expert;
      pool.run(rows, [&](size_t first, size_t last) {
        const int c0 = int(first), c1 = int(last);
        if (bf16) {
          cold_bf16_project(p, p_stride, c0, c1, cols, f_rows.data(), out_rows.data(), count, 1.f, output.data(),
                            size_t(rows), type.isa);
        } else if (!type.vnni) {
          cold_split_q8_project(type.dtype, p, p_stride, s, s_stride, c0, c1, cols, q_rows.data(), out_rows.data(),
                                count, 1.f, output.data(), size_t(rows), type.isa, false);
        } else {
          thread_local std::vector<uint8_t> scratch;
          scratch.resize(cold_split_scratch_bytes(cols));
          cold_split_project(type.dtype, p, p_stride, s, s_stride, c0, c1, cols, q_rows.data(), out_rows.data(), count,
                             1.f, output.data(), size_t(rows), scratch.data(), type.isa);
        }
      });
    };
    pass(0);
    const auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < banks; ++i) pass(i);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("%s,%d,%d,%d,%d,%.3f,%.9g\n", type.name, threads, count, cols, rows,
                double(payload.size() + scales.size()) / sec / 1e9, double(output.back()));
  }
  return 0;
}
} // namespace flyx::bench
