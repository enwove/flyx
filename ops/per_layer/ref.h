// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gemma 4's per-layer inputs (E2B, E4B; ABI 91): every layer's input of its own (flyx_per_layer_input_block) and an
// MLP block's gate over it (flyx_mlp_block has_per_layer).
#pragma once

#include <cstddef>
#include <vector>

#include "ops/activation/ref.h"
#include "ops/norm/ref.h"

namespace flyx::ops {

// A row's inputs of every layer, `layers` slices of dim values: out = (rmsnorm(y) (offset + w) + table table_scale)
// mix, each slice of y (the row's projection times proj_scale) normed alone with the norm's weight w [dim], table the
// per-layer table's row of the row's token.  out may be table.
inline void per_layer_input_row(const double* y, const double* table, int layers, int dim, const double* w,
                                double offset, double eps, double table_scale, double mix, double* out) {
  std::vector<double> normed(static_cast<size_t>(dim));
  for (int l = 0; l < layers; ++l) {
    const size_t at = size_t(l) * size_t(dim);
    rmsnorm(y + at, w, dim, eps, offset, normed.data());
    for (int k = 0; k < dim; ++k)
      out[at + size_t(k)] = (normed[size_t(k)] + table[at + size_t(k)] * table_scale) * mix;
  }
}

// An MLP block's per-layer gate on one value: act(gate) times its layer's input p, act the block's (glu_act).
inline double per_layer_gate(int act, double gate, double p) { return glu_act(act, gate) * p; }

}  // namespace flyx::ops
