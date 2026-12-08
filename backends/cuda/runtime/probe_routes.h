// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The experts a startup probe of a mapped layer's MoE GEMMs routes its pairs to (startup_measure_stages with
// bypass_cold_cpu 1: "GPU experts only").  The probe's rows are identical, so the router sends every pair to the same
// top_k experts; where those are cold, the GEMMs read their pages over the host link, which measures a transfer, not
// the kernel (the plan prices the transfer by its own stages).  These routes name only experts on the device and spread
// the pairs over them as evenly as a prompt's routing does.  Host only (tests/backends/cuda/probe_routes_test.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace flyx::cuda {

// [rows, top_k] expert ids, pair i (row i / top_k, slot i % top_k) on the (i mod n)th of the n experts with
// on_device[e] != 0: every expert gets pairs / n pairs or one more, and a row's top_k experts differ where n >= top_k.
// Empty where no expert is on the device, or rows or top_k is not positive.
inline std::vector<int> probe_routes(std::span<const uint8_t> on_device, int rows, int top_k,
                                     bool projections_staged = false) {
  std::vector<int> hot;
  for (size_t e = 0; e < on_device.size(); ++e)
    if (projections_staged || on_device[e]) hot.push_back(int(e));
  if (hot.empty() || rows <= 0 || top_k <= 0) return {};
  std::vector<int> routes(size_t(rows) * size_t(top_k));
  for (size_t i = 0; i < routes.size(); ++i) routes[i] = hot[i % hot.size()];
  return routes;
}

}  // namespace flyx::cuda
