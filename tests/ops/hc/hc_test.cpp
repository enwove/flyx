// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A wide residual's static read and write (ops/hc/ref.h, ABI 142 FLYX_HC_READ and FLYX_HC_WRITE): a READ and a WRITE
// of three streams of four computed by hand; a READ without a norm is the weighted sum of the streams in stream order,
// with one the RMS norm of that sum (ops/norm/ref.h), and of the weights of one stream alone that stream (the streams
// stream-major); a WRITE of weights 0 and retention 1 leaves the streams as they were, and one of other values is
// r_s X_s + w_s u, stream by stream, whatever the other streams hold.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ops/hc/ref.h"
#include "ops/norm/ref.h"
#include "tests/common/check.h"

using flyx::test::check;

namespace {

using Vec = std::vector<double>;

// The streams X_0, X_1, X_2 of one row, four values each, stream-major.
const Vec kStreams3x4 = {2, 4, -2, 0, /**/ 1, -1, 1, 0.5, /**/ 1, 2, -1, 3};

double max_error(const Vec& got, const Vec& want) {
  double err = 0;
  for (size_t i = 0; i < got.size(); ++i) err = std::fmax(err, std::fabs(got[i] - want[i]));
  return got.size() == want.size() ? err : INFINITY;
}

// A value in [-1, 1) from a seed and an index: the same on every compiler.
double varied(uint32_t seed, uint32_t i) {
  const uint32_t h = (seed * 2654435761u) ^ (i * 40503u + 12345u);
  return double(h % 2048u) / 1024.0 - 1.0;
}

void by_hand() {
  // m = 0.5 X_0 + 2 X_1 - X_2 = [1 + 2 - 1, 2 - 2 - 2, -1 + 2 + 1, 0 + 1 - 3] = [2, -2, 2, -2]: mean square 4.
  const double weights[3] = {0.5, 2, -1};
  const double gamma[4] = {1, 2, 0.5, -1};
  Vec y(4);
  flyx::ops::hc_read_row(kStreams3x4.data(), weights, 3, 4, nullptr, 0.0, 1e-6, y.data());
  check(y == Vec{2, -2, 2, -2}, "READ without a norm: the weighted sum by hand");
  flyx::ops::hc_read_row(kStreams3x4.data(), weights, 3, 4, gamma, 0.0, 0.0, y.data());
  check(y == Vec{1, -2, 0.5, 1}, "READ normed (offset 0, eps 0): m / 2 * w by hand");
  flyx::ops::hc_read_row(kStreams3x4.data(), weights, 3, 4, gamma, 1.0, 0.0, y.data());
  check(y == Vec{2, -3, 1.5, 0}, "READ with a zero-centred norm (offset 1): m / 2 * (1 + w) by hand");
  flyx::ops::hc_read_row(kStreams3x4.data(), weights, 3, 4, gamma, 0.0, 5.0, y.data());
  check(max_error(y, Vec{2.0 / 3, -4.0 / 3, 1.0 / 3, 2.0 / 3}) <= 1e-15,
        "READ normed with eps 5: m / sqrt(4 + 5) * w by hand");

  // X_0 = 0.5 X_0 + u, X_1 = X_1 - u, X_2 = -2 X_2 + 0.25 u for u = [4, 0, -4, 8].
  const double retain[3] = {0.5, 1, -2}, write[3] = {1, -1, 0.25}, u[4] = {4, 0, -4, 8};
  Vec X = kStreams3x4;
  flyx::ops::hc_write_row(X.data(), retain, write, u, 3, 4);
  check(X == Vec{5, 2, -5, 8, /**/ -3, -1, 5, -7.5, /**/ -1, -4, 1, -4}, "WRITE by hand");
}

void read_rows(int streams, int hidden, uint32_t seed) {
  const std::string at = std::to_string(streams) + " streams of " + std::to_string(hidden);
  const size_t n = static_cast<size_t>(streams) * static_cast<size_t>(hidden);
  Vec X(n), weights(static_cast<size_t>(streams)), gamma(static_cast<size_t>(hidden));
  for (size_t i = 0; i < X.size(); ++i) X[i] = 4 * varied(seed, uint32_t(i));
  for (int s = 0; s < streams; ++s) weights[size_t(s)] = 2 * varied(seed + 1, uint32_t(s));
  for (int i = 0; i < hidden; ++i) gamma[size_t(i)] = 1 + varied(seed + 2, uint32_t(i));

  Vec sum(size_t(hidden), 0.0);
  for (int s = 0; s < streams; ++s)
    for (int i = 0; i < hidden; ++i) sum[size_t(i)] += weights[size_t(s)] * X[size_t(s) * size_t(hidden) + size_t(i)];
  Vec y(static_cast<size_t>(hidden));
  flyx::ops::hc_read_row(X.data(), weights.data(), streams, hidden, nullptr, 0.0, 1e-6, y.data());
  check(y == sum, at + ": READ without a norm is the weighted sum, stream 0 first");
  for (const double offset : {0.0, 1.0}) {
    Vec want(static_cast<size_t>(hidden));
    flyx::ops::rmsnorm(sum.data(), gamma.data(), hidden, 1e-6, offset, want.data());
    flyx::ops::hc_read_row(X.data(), weights.data(), streams, hidden, gamma.data(), offset, 1e-6, y.data());
    check(y == want, at + ": READ's norm (offset " + std::to_string(int(offset)) + ") is rmsnorm of that sum");
  }
  for (int one = 0; one < streams; ++one) {
    Vec alone(size_t(streams), 0.0);
    alone[size_t(one)] = 1;
    const Vec stream(X.begin() + ptrdiff_t(one) * hidden, X.begin() + ptrdiff_t(one + 1) * hidden);
    flyx::ops::hc_read_row(X.data(), alone.data(), streams, hidden, nullptr, 0.0, 1e-6, y.data());
    check(y == stream, at + ": READ of stream " + std::to_string(one) + "'s weight alone is that stream");
  }
}

void write_rows(int streams, int hidden, uint32_t seed) {
  const std::string at = std::to_string(streams) + " streams of " + std::to_string(hidden);
  const size_t n = static_cast<size_t>(streams) * static_cast<size_t>(hidden);
  Vec X(n), u(static_cast<size_t>(hidden)), retain(static_cast<size_t>(streams)), weights(static_cast<size_t>(streams));
  for (size_t i = 0; i < X.size(); ++i) X[i] = 4 * varied(seed, uint32_t(i));
  for (int i = 0; i < hidden; ++i) u[size_t(i)] = 4 * varied(seed + 1, uint32_t(i));
  for (int s = 0; s < streams; ++s) {
    retain[size_t(s)] = 2 * varied(seed + 2, uint32_t(s));
    weights[size_t(s)] = 2 * varied(seed + 3, uint32_t(s));
  }

  Vec same = X;
  const Vec ones(size_t(streams), 1.0), zeros(size_t(streams), 0.0);
  flyx::ops::hc_write_row(same.data(), ones.data(), zeros.data(), u.data(), streams, hidden);
  check(same == X, at + ": WRITE of weights 0 and retention 1 leaves the streams as they were");

  Vec want = X;
  for (int s = 0; s < streams; ++s)
    for (int i = 0; i < hidden; ++i) {
      double& v = want[size_t(s) * size_t(hidden) + size_t(i)];
      v = retain[size_t(s)] * v + weights[size_t(s)] * u[size_t(i)];
    }
  Vec got = X;
  flyx::ops::hc_write_row(got.data(), retain.data(), weights.data(), u.data(), streams, hidden);
  check(got == want, at + ": WRITE is r_s X_s + w_s u, stream by stream");
  // Stream 0's result reads X_0 alone: the other streams changed, it is the same.
  Vec others = X;
  for (size_t i = 0; i < others.size(); ++i) others[i] += 1 + varied(seed + 4, uint32_t(i));
  for (int i = 0; i < hidden; ++i) others[size_t(i)] = X[size_t(i)];
  flyx::ops::hc_write_row(others.data(), retain.data(), weights.data(), u.data(), streams, hidden);
  bool first_same = true;
  for (int i = 0; i < hidden; ++i) first_same = first_same && others[size_t(i)] == want[size_t(i)];
  check(first_same, at + ": WRITE's stream 0 reads no other stream");
}

}  // namespace

int main() {
  by_hand();
  uint32_t seed = 20261219;
  for (const int streams : {1, 2, 3, 4, 7})
    for (const int hidden : {1, 4, 64, 130}) {
      read_rows(streams, hidden, seed);
      write_rows(streams, hidden, seed + 100);
      seed += 7;
    }
  return flyx::test::finish("hc_ops_test");
}
