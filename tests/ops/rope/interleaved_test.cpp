// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// FLYX_ROPE_INTERLEAVED as the CUDA backend runs it: q's and k's rows, their norms' weights and their biases uploaded
// in the halves order (rope_halves_source), then the halves rotation (rope) its kernels apply, against the float64
// reference's interleaved rotation (rope_interleaved) of the head as stored, read in that order.  Norm weights that
// differ dim by dim, biases, and rot_dim below head_dim (the dims past it kept in place), which no model of this build
// reaches (Muse Glimmer's norms are weightless and its rotary turns every dim), so its tiny model cannot check them.

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "ops/norm/ref.h"
#include "ops/rope/ref.h"
#include "tests/common/check.h"

using flyx::test::check;

namespace {

void one_head(int head_dim, int rot_dim, int pos, std::mt19937_64& rng) {
  std::normal_distribution<double> nd(0.0, 1.0);
  const size_t n = static_cast<size_t>(head_dim);
  std::vector<double> x(n), w(n), b(n);
  for (int d = 0; d < head_dim; ++d) x[size_t(d)] = nd(rng), w[size_t(d)] = 1.0 + 0.5 * nd(rng), b[size_t(d)] = nd(rng);
  const double eps = 1e-6, theta = 500000.0;

  // the reference: projection's row plus its bias, normed, rotated as stored (adjacent pairs)
  std::vector<double> want(n), xb(n);
  for (int d = 0; d < head_dim; ++d) xb[size_t(d)] = x[size_t(d)] + b[size_t(d)];
  flyx::ops::rmsnorm(xb.data(), w.data(), head_dim, eps, 0.0, want.data());
  flyx::ops::rope_interleaved(want.data(), pos, theta, rot_dim);

  // the backend: every per-dim value read in the halves order, normed, rotated by halves
  std::vector<double> px(n), pw(n), got(n);
  for (int d = 0; d < head_dim; ++d) {
    const int src = flyx::ops::rope_halves_source(d, rot_dim);
    px[size_t(d)] = x[size_t(src)] + b[size_t(src)];
    pw[size_t(d)] = w[size_t(src)];
  }
  flyx::ops::rmsnorm(px.data(), pw.data(), head_dim, eps, 0.0, got.data());
  flyx::ops::rope(got.data(), pos, theta, rot_dim);

  double err = 0;
  for (int d = 0; d < head_dim; ++d)
    err = std::max(err, std::abs(got[size_t(d)] - want[size_t(flyx::ops::rope_halves_source(d, rot_dim))]));
  check(err <= 1e-12, "head_dim " + std::to_string(head_dim) + ", rot_dim " + std::to_string(rot_dim) + ", position " +
                          std::to_string(pos) + ": the halves order's rotation is the interleaved one (max error " +
                          std::to_string(err) + ")");
}

}  // namespace

int main() {
  std::mt19937_64 rng(20261218);
  for (const auto& [hd, rot] : {std::pair{64, 64}, std::pair{64, 32}, std::pair{128, 64}, std::pair{128, 128},
                                std::pair{128, 0}, std::pair{80, 48}})
    for (int pos : {0, 1, 7, 300, 2047, 131071}) one_head(hd, rot, pos, rng);
  // every dim read once: the order is a permutation
  for (const auto& [hd, rot] : {std::pair{64, 64}, std::pair{128, 64}, std::pair{80, 48}}) {
    std::vector<int> seen(static_cast<size_t>(hd), 0);
    for (int d = 0; d < hd; ++d) ++seen[size_t(flyx::ops::rope_halves_source(d, rot))];
    bool once = true;
    for (int s : seen) once = once && s == 1;
    check(once, "rope_halves_source reads each of " + std::to_string(hd) + " dims once (rot_dim " +
                    std::to_string(rot) + ")");
  }
  return flyx::test::finish("rope_interleaved_test");
}
