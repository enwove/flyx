// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The startup calibration a cold-expert kernel's rates come from (expert_path.h cached_*_rates), whatever its rows'
// format: a matrix past the caches read from DRAM, with one input row and with a batch of them.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/q4k_panel.h"

namespace flyx::cuda {

// A finite scale for the startup and microbenchmark matrices. MXFP4 stores the exponent of a
// 32-weight group directly (113 gives 2^-15 after halving). Other planes use 0x38 or 0x3838.
constexpr uint8_t cold_probe_scale_byte(int dtype) { return dtype == FLYX_DT_GGML_MXFP4 ? 113 : 0x38; }

// The best of three timed runs of fn after one that warms up, in seconds.
template <class Fn>
double best_of_3(Fn&& fn) {
  double best_s = 0.0;
  for (int pass = 0; pass < 4; ++pass) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (pass > 0 && (best_s == 0.0 || s < best_s)) best_s = s;
  }
  return best_s;
}

// run(M, y): the matrix (`rows` rows of `hidden` values, `raw_bytes` in all) against the first M of `batch` input
// rows, to y [M][rows].  bw_gbs: the weights' bytes with one row; gflops: the products and sums with `batch`, the
// matrix streamed again, so the planner prices rows read from DRAM and not an L2-hot ceiling.
template <class Run>
Q4KPanelRates cold_dram_rates(int rows, size_t raw_bytes, int hidden, int batch, Run&& run) {
  Q4KPanelRates out{};
  std::vector<float> y;
  try {
    y.assign(size_t(batch) * size_t(rows), 0.f);
  } catch (const std::bad_alloc&) {
    return out;
  }
  const double one_s = best_of_3([&] { run(1, y.data()); });
  volatile float keep = y[0];
  if (one_s > 0.0) out.bw_gbs = double(raw_bytes) / one_s / 1e9;
  const double batch_s = best_of_3([&] { run(batch, y.data()); });
  keep = y[0];
  (void)keep;
  if (batch_s > 0.0) out.gflops = 2.0 * double(rows) * double(batch) * double(hidden) / batch_s / 1e9;
  return out;
}

// The same for a kernel over `row_bytes` of weights a row on `threads` threads, the matrix `stream_bytes` or more:
// fill(bytes, rows, c0, c1) writes its rows [c0, c1) of `rows`, project(bytes, rows, c0, c1, M, y) multiplies them.
template <class Fill, class Project>
Q4KPanelRates cold_rows_rates(int threads, size_t row_bytes, int hidden, int batch, size_t stream_bytes, Fill&& fill,
                              Project&& project) {
  constexpr int kPiece = 32;  // the rows a thread takes at a time
  const int pieces = std::max(16, int((stream_bytes + kPiece * row_bytes - 1) / (kPiece * row_bytes)));
  const int rows = pieces * kPiece;
  std::vector<uint64_t> words;
  try {
    words.resize((size_t(rows) * row_bytes + 7) / 8);
  } catch (const std::bad_alloc&) {
    return {};
  }
  auto* const bytes = reinterpret_cast<uint8_t*>(words.data());
  ColdPool pool(threads, 200);
  // Written in parallel, in values that are not zero: every page is the matrix's own.
  pool.run(pieces, [&](int p) { fill(bytes, rows, p * kPiece, (p + 1) * kPiece); });
  return cold_dram_rates(rows, size_t(rows) * row_bytes, hidden, batch, [&](int M, float* y) {
    pool.run(pieces, [&](int p) { project(bytes, rows, p * kPiece, (p + 1) * kPiece, M, y); });
  });
}

// The rates of the CPU pool's kernel over rows of `dtype` on `threads` threads, from a matrix of `stream_bytes` or
// more: rows held as bfloat16 (cold_bf16_project), and the block types of cold_split_project.
Q4KPanelRates measure_cold_bf16_rates(int threads, CpuIsa limit = CpuIsa::avx512,
                                      size_t stream_bytes = size_t(256) << 20);
Q4KPanelRates measure_cold_split_rates(int dtype, int threads, CpuIsa limit = CpuIsa::avx512,
                                       size_t stream_bytes = size_t(256) << 20);

}  // namespace flyx::cuda
