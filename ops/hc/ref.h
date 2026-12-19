// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A wide residual's static read and write (ABI 142 FLYX_HC_READ / FLYX_HC_WRITE, NemoChonk): the streams X
// [streams][hidden] of one row, stream-major as the CUDA rows hold them (column s hidden + i).
#pragma once

#include <algorithm>
#include <cstddef>

#include "ops/norm/ref.h"

namespace flyx::ops {

// READ: m = sum_s weights[s] X_s, s in order from 0; y = rmsnorm(m; w, eps, offset), or y = m where w is null (the
// read before a head whose own norm follows: no norm at all, not a norm without its weight).  y must not overlap X.
inline void hc_read_row(const double* X, const double* weights, int streams, int hidden, const double* w,
                        double offset, double eps, double* y) {
  std::fill_n(y, hidden, 0.0);
  for (int s = 0; s < streams; ++s) {
    const double* Xs = X + static_cast<size_t>(s) * static_cast<size_t>(hidden);
    for (int i = 0; i < hidden; ++i) y[i] += weights[s] * Xs[i];
  }
  if (w) rmsnorm(y, w, hidden, eps, offset, y);
}

// WRITE: X_s = retain_diag[s] X_s + weights[s] u for every s (the retention diagonal: no stream reads another).
inline void hc_write_row(double* X, const double* retain_diag, const double* weights, const double* u, int streams,
                         int hidden) {
  for (int s = 0; s < streams; ++s) {
    double* Xs = X + static_cast<size_t>(s) * static_cast<size_t>(hidden);
    for (int i = 0; i < hidden; ++i) Xs[i] = retain_diag[s] * Xs[i] + weights[s] * u[i];
  }
}

}  // namespace flyx::ops
