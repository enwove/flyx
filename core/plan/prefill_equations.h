// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <span>

namespace flyx::plan::prefill {

// Rates are effective FLOP/ms or bytes/ms. Work and traffic come from the manifest.
// C(r,L) in ms. The row width sets the GEMM rate. L sets attention work and KV traffic.
inline double compute_ms(double gemm_flops, double gemm_rate, double attn_flops, double attn_rate,
                         double hbm_bytes, double hbm_rate, double launch_ms) {
  return std::max(gemm_flops / gemm_rate + attn_flops / attn_rate, hbm_bytes / hbm_rate) + launch_ms;
}

// I in ms. Pinned and pageable payloads share H2D. Only pageable bytes need CPU staging.
// A missing stage rate leaves only the measured link term in this width estimate.
inline double transfer_ms(double bytes, double h2d_rate, double pageable, double stage_rate) {
  return std::max(bytes / h2d_rate, stage_rate > 0 ? pageable / stage_rate : 0.0);
}

// E in ms. Only the streamed fraction of compute can cover the pipeline in this estimate.
// The final quote uses the actual step deadlines, FIFO order and write-backs.
inline double execution_ms(double compute, double transfer, double streamed_fraction) {
  return compute + std::max(0.0, transfer - streamed_fraction * compute);
}

// Bytes displaced by an arena of size A from a layout holding H bytes in budget V (0 = unbounded).
inline double displaced_bytes(double held, double arena, double budget) {
  return budget > 0 ? std::clamp(held + arena - budget, 0.0, held) : 0.0;
}

// Net ms saved by making one object resident. Pay movement once, even over many passes.
// The first pull is a merged job. Every use before the pull depth shares its wait at slot zero.
inline size_t deadline(int use, int depth) { return use < depth ? 0 : size_t(use); }

inline double gain_ms(std::span<const int> uses, int depth, std::span<const double> wait,
                      double copy_ms, int passes, double delta_move_ms) {
  double saved = 0;
  size_t startup = 0;
  for (int use : uses) {
    if (use < depth) ++startup;
    else saved += std::min(copy_ms, wait[size_t(use)]);
  }
  if (startup) saved += std::min(double(startup) * copy_ms, wait[0]);
  return passes * saved - delta_move_ms;
}

// Invert the cumulative compute curve (ms) at a deadline. The result is a number of
// preceding steps, clipped to the start of the pass when the full prefix is insufficient.
inline size_t cover(std::span<const double> prefix, size_t end, double transfer) {
  if (!end || transfer <= 0) return 0;
  const auto it = std::upper_bound(prefix.begin(), prefix.begin() + std::ptrdiff_t(end), prefix[end] - transfer);
  return it == prefix.begin() ? end : end - size_t(it - prefix.begin() - 1);
}

}  // namespace flyx::plan::prefill
