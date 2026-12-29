// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The startup calibration a cold-expert kernel's rates come from (expert_path.h cached_*_rates), whatever its rows'
// format: a matrix past the caches read from DRAM, with one input row and with a batch of them.
#pragma once

#include <chrono>
#include <cstddef>
#include <new>
#include <vector>

#include "backends/cuda/runtime/offload/q4k_panel.h"

namespace flyx::cuda {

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

// The rates of the kernel over rows held as bfloat16 (cold_bf16.cpp cold_bf16_project) on `threads` threads.
Q4KPanelRates measure_cold_bf16_rates(int threads, CpuIsa limit = CpuIsa::avx512,
                                      size_t stream_bytes = size_t(256) << 20);

}  // namespace flyx::cuda
