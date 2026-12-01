// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for ops/fwht/ref.h: exact Sylvester matrix comparison, involution,
// orthogonality, explicit +/-1 signs, GDN tiled-to-grouped permutation, and
// linear weight-folding equivalence.
#include "ops/fwht/ref.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

int g_failed = 0;

void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failed;
  }
}

// Explicit normalized Sylvester matrix entry H_B[i, j] = (-1)^popcount(i & j) / sqrt(B).
double sylvester_entry(int i, int j, double inv_sqrt_b) {
  int x = i & j;
  int parity = 0;
  while (x) {
    parity ^= (x & 1);
    x >>= 1;
  }
  return parity ? -inv_sqrt_b : inv_sqrt_b;
}

void test_valid_block() {
  for (int b : {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096})
    check(flyx::ops::fwht_valid_block(b), "power-of-two block size valid");
  for (int b : {-16, -2, -1, 0, 1, 3, 5, 6, 12, 24, 48, 96, 100, 1000})
    check(!flyx::ops::fwht_valid_block(b), "non-power-of-two or <2 block size rejected");
}

void test_matches_explicit_sylvester(std::mt19937_64& rng) {
  std::uniform_real_distribution<double> dist(-2.0, 2.0);
  for (int B : {2, 4, 8, 16, 32, 64}) {
    std::vector<double> x(static_cast<size_t>(B));
    for (double& v : x) v = dist(rng);
    std::vector<double> y = x;
    flyx::ops::fwht_block(y.data(), B);

    const double inv_sqrt = 1.0 / std::sqrt(double(B));
    double max_err = 0.0;
    for (int i = 0; i < B; ++i) {
      double acc = 0.0;
      for (int j = 0; j < B; ++j) acc += sylvester_entry(i, j, inv_sqrt) * x[size_t(j)];
      max_err = std::max(max_err, std::abs(y[size_t(i)] - acc));
    }
    check(max_err < 1e-12, "fwht_block matches explicit Sylvester matrix");
  }
}

void test_involution_and_orthogonality(std::mt19937_64& rng) {
  std::uniform_real_distribution<double> dist(-3.0, 3.0);
  for (int B = 2; B <= 4096; B <<= 1) {
    std::vector<double> x(static_cast<size_t>(B)), z(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) {
      x[size_t(i)] = dist(rng);
      z[size_t(i)] = dist(rng);
    }
    std::vector<double> hx = x, hz = z;
    flyx::ops::fwht_block(hx.data(), B);
    flyx::ops::fwht_block(hz.data(), B);

    // Inner product and L2 norm preservation.
    double dot_orig = 0.0, dot_rot = 0.0, norm_orig = 0.0, norm_rot = 0.0;
    for (int i = 0; i < B; ++i) {
      dot_orig += x[size_t(i)] * z[size_t(i)];
      dot_rot += hx[size_t(i)] * hz[size_t(i)];
      norm_orig += x[size_t(i)] * x[size_t(i)];
      norm_rot += hx[size_t(i)] * hx[size_t(i)];
    }
    check(std::abs(dot_orig - dot_rot) < 1e-10 * (1.0 + std::abs(dot_orig)), "FWHT preserves inner products");
    check(std::abs(norm_orig - norm_rot) < 1e-10 * (1.0 + norm_orig), "FWHT preserves L2 norm");

    // Involution: H_B(H_B(x)) == x.
    std::vector<double> hhx = hx;
    flyx::ops::fwht_block(hhx.data(), B);
    double max_err = 0.0;
    for (int i = 0; i < B; ++i) max_err = std::max(max_err, std::abs(hhx[size_t(i)] - x[size_t(i)]));
    check(max_err < 1e-12, "FWHT is involutory (H(H(x)) == x)");
  }
}

void test_forward_inverse_and_signs(std::mt19937_64& rng) {
  std::uniform_real_distribution<double> dist(-2.5, 2.5);
  for (int B : {2, 16, 32, 64, 256, 512}) {
    for (int mult : {1, 3}) {
      const int K = B * mult;
      const int rows = 5;
      std::vector<double> x(static_cast<size_t>(rows) * static_cast<size_t>(K));
      for (double& v : x) v = dist(rng);
      std::vector<int8_t> signs(static_cast<size_t>(K));
      for (int c = 0; c < K; ++c) signs[size_t(c)] = (rng() & 1u) ? int8_t(1) : int8_t(-1);

      const int8_t* const sign_ptrs[2] = {nullptr, signs.data()};
      for (const int8_t* s : sign_ptrs) {
        // Out-of-place forward -> inverse.
        std::vector<double> y(static_cast<size_t>(rows) * static_cast<size_t>(K));
        std::vector<double> back(static_cast<size_t>(rows) * static_cast<size_t>(K));
        flyx::ops::fwht_forward(x.data(), rows, K, B, s, y.data());
        flyx::ops::fwht_inverse(y.data(), rows, K, B, s, back.data());
        double max_err = 0.0;
        for (size_t i = 0; i < x.size(); ++i) max_err = std::max(max_err, std::abs(back[i] - x[i]));
        check(max_err < 1e-12, "fwht_inverse(fwht_forward(x)) == x");

        // In-place forward and inverse match out-of-place.
        std::vector<double> ip = x;
        flyx::ops::fwht_forward(ip.data(), rows, K, B, s, ip.data());
        for (size_t i = 0; i < y.size(); ++i) max_err = std::max(max_err, std::abs(ip[i] - y[i]));
        flyx::ops::fwht_inverse(ip.data(), rows, K, B, s, ip.data());
        for (size_t i = 0; i < x.size(); ++i) max_err = std::max(max_err, std::abs(ip[i] - x[i]));
        check(max_err < 1e-12, "in-place forward/inverse match out-of-place");
      }
    }
  }
}

void test_gdn_permute_and_weight_folding(std::mt19937_64& rng) {
  std::uniform_real_distribution<double> dist(-1.5, 1.5);
  const int nk = 2, rep = 2, dv = 16;
  const int K = nk * rep * dv;  // 64
  const int N = 12, rows = 4, B = 32;

  std::vector<double> W(static_cast<size_t>(N) * static_cast<size_t>(K));
  std::vector<double> x(static_cast<size_t>(rows) * static_cast<size_t>(K));
  for (double& v : W) v = dist(rng);
  for (double& v : x) v = dist(rng);
  std::vector<int8_t> signs(static_cast<size_t>(K));
  for (int c = 0; c < K; ++c) signs[size_t(c)] = (rng() & 1u) ? int8_t(1) : int8_t(-1);

  // Reference matmul: y_ref = x @ W^T.
  std::vector<double> y_ref(static_cast<size_t>(rows) * static_cast<size_t>(N), 0.0);
  for (int r = 0; r < rows; ++r)
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k) y_ref[size_t(r * N + n)] += x[size_t(r * K + k)] * W[size_t(n * K + k)];

  // Fold weight rows with forward transform (including GDN tiled->grouped permutation):
  //   W_rot[n] = H_B(D(P W[n]))  ==>  W_rot @ (H_B D P x) = W x.
  std::vector<double> W_rot(static_cast<size_t>(N) * static_cast<size_t>(K));
  std::vector<double> x_rot(static_cast<size_t>(rows) * static_cast<size_t>(K));
  flyx::ops::fwht_forward(W.data(), N, K, B, signs.data(), W_rot.data(), nk, rep, dv);
  flyx::ops::fwht_forward(x.data(), rows, K, B, signs.data(), x_rot.data(), nk, rep, dv);

  double max_err = 0.0;
  for (int r = 0; r < rows; ++r) {
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) acc += x_rot[size_t(r * K + k)] * W_rot[size_t(n * K + k)];
      max_err = std::max(max_err, std::abs(acc - y_ref[size_t(r * N + n)]));
    }
  }
  check(max_err < 1e-11, "rotated matmul with GDN tiled->grouped permutation matches plain matmul");

  // Also check in-place gdn_permute_tiled_to_grouped matches out-of-place.
  std::vector<double> p_out(static_cast<size_t>(rows) * static_cast<size_t>(K)), p_in = x;
  flyx::ops::gdn_permute_tiled_to_grouped(x.data(), rows, nk, rep, dv, p_out.data());
  flyx::ops::gdn_permute_tiled_to_grouped(p_in.data(), rows, nk, rep, dv, p_in.data());
  double perm_err = 0.0;
  for (size_t i = 0; i < p_out.size(); ++i) perm_err = std::max(perm_err, std::abs(p_in[i] - p_out[i]));
  check(perm_err == 0.0, "in-place gdn_permute_tiled_to_grouped matches out-of-place");
}

}  // namespace

int main() {
  std::mt19937_64 rng(0x507269736d465748ULL);
  test_valid_block();
  test_matches_explicit_sylvester(rng);
  test_involution_and_orthogonality(rng);
  test_forward_inverse_and_signs(rng);
  test_gdn_permute_and_weight_folding(rng);
  if (g_failed) return 1;
  std::printf("ok\n");
  return 0;
}
