// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Linear layers: y = x W^T, with W in any stored format.
#pragma once

#include "ops/dtype/ref.h"

namespace flyx::ops {

// y[r, n] = sum_k x[r, k] * W[n, k] for rows r; W is [N, K] row-major.  Each sum starts from zero and runs over k
// in order.  Four outputs are summed side by side, so the CPU overlaps four chains of additions instead of waiting
// on one; each output gets the bits it gets alone.
inline void linear(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y) {
  constexpr int kSideBySide = 4;
  // cpu_ref already decoded these weights to doubles at load time. A partial group still needs padding.
  const double* decoded = W->dtype == FLYX_DT_F64 && reinterpret_cast<uintptr_t>(W->data) % alignof(double) == 0
                              ? static_cast<const double*>(W->data)
                              : nullptr;
  std::vector<double> scratch(decoded && N % kSideBySide == 0 ? 0 : size_t(kSideBySide) * K);
  for (int n0 = 0; n0 < N; n0 += kSideBySide) {
    const int m = std::min(kSideBySide, N - n0);
    const double* w = scratch.data();
    if (decoded && m == kSideBySide) {
      w = decoded + size_t(n0) * K;
    } else {
      for (int j = 0; j < m; ++j) load_run(W, size_t(n0 + j) * K, K, &scratch[size_t(j) * K]);
    }
    for (int r = 0; r < rows; ++r) {
      const double* xr = x + size_t(r) * K;
      double acc[kSideBySide] = {};
      for (int k = 0; k < K; ++k)
        for (int j = 0; j < kSideBySide; ++j) acc[j] += xr[k] * w[size_t(j) * K + k];
      for (int j = 0; j < m; ++j) y[size_t(r) * N + n0 + j] = acc[j];
    }
  }
}

// linear() of inputs each of whose rows `round(row, K)` rounds first.
template <typename Round>
inline void linear_rounded(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y, Round round) {
  std::vector<double> xr(x, x + size_t(rows) * K);
  for (int r = 0; r < rows; ++r) round(&xr[size_t(r) * K], K);
  linear(xr.data(), rows, K, W, N, y);
}

// Of bf16-rounded inputs.
inline void linear_a16(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y) {
  linear_rounded(x, rows, K, W, N, y, [](double* row, int n) {
    for (int k = 0; k < n; ++k) row[k] = round_bf16(row[k]);
  });
}

// Of inputs rounded to bf16 and held as binary16 over each row's scale (round_a16h): GGML block weights.
inline void linear_a16h(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y) {
  linear_rounded(x, rows, K, W, N, y, round_a16h<double>);
}

// Of inputs rounded as NVFP4 (round_nvfp4): NVFP4 weights whose GEMM takes more than FLYX_MAX_ROWS rows at once
// (FLYX_ACT_NVFP4_BF16).  K % 16 == 0.
inline void linear_a4(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y) {
  linear_rounded(x, rows, K, W, N, y, round_nvfp4);
}

// Of inputs rounded to MXFP8 (round_mxfp8): MXFP4 weights asked for it (FLYX_ACT_MXFP8).  K % 32 == 0.
inline void linear_amxfp8(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y) {
  linear_rounded(x, rows, K, W, N, y, [](double* row, int n) { round_mxfp8(row, n); });
}

// Of inputs rounded to 8-bit integers with a scale per `group` values (round_q8).  Rows whose K is not a multiple of it
// (e.g. quantized vision MLPs with padded weights) are zero-padded to one before rounding.
inline void linear_a8_groups(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y, int group) {
  const int K_pad = (K + group - 1) / group * group;
  std::vector<double> padded(static_cast<size_t>(K_pad), 0.0);
  std::vector<int8_t> p(static_cast<size_t>(K_pad));
  std::vector<float> d(static_cast<size_t>(K_pad / group));
  linear_rounded(x, rows, K, W, N, y, [&](double* row, int n) {
    std::copy(row, row + n, padded.data());
    round_q8(padded.data(), K_pad, p.data(), d.data(), group);
    for (int k = 0; k < n; ++k) row[k] = double(d[size_t(k / group)]) * p[size_t(k)];
  });
}

// By 32: GGML block weights in every pass when the weight says so (FLYX_ACT_Q8; since ABI 18 rounds too).
inline void linear_a8(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y) {
  linear_a8_groups(x, rows, K, W, N, y, 32);
}

// GGML k- or i-quant weights [N, K] as a prompt pass's int8 GEMM rounds them (round_i8_block), in float64:
// linear_a8_groups of them with a scale per 256 inputs is that GEMM.  K % 256 == 0.
inline std::vector<double> i8_block_weights(int32_t dtype, const uint8_t* data, int N, int K) {
  std::vector<double> w(size_t(N) * K);
  for (size_t at = 0; at < w.size(); at += 256) {
    int8_t p[256];
    float d;
    round_i8_block(dtype, data, at, p, d);
    for (size_t k = 0; k < 256; ++k) w[at + k] = double(d) * p[k];
  }
  return w;
}

// A low-rank adapter beside a linear (backend_abi.h flyx_lora): y += scale (x a^T) b^T, a [rank, K], b [N, rank];
// u = scale (x a^T) first, then b's sums over u, each with linear()'s order.
inline void linear_lora(const double* x, int rows, int K, const flyx_tensor_view* a, const flyx_tensor_view* b,
                        int rank, double scale, int N, double* y) {
  std::vector<double> u(size_t(rows) * rank), d(size_t(rows) * N);
  linear(x, rows, K, a, rank, u.data());
  for (double& v : u) v *= scale;
  linear(u.data(), rows, rank, b, N, d.data());
  for (size_t i = 0; i < d.size(); ++i) y[i] += d[i];
}

// A packed low-rank adapter (ABI 146, FLYX_DT_LORA_Q4_64 / FLYX_DT_LORA_Q8_64, or decoded F64 B^T):
// y += scale * ((x a^T) b_t + (x a8^T) b8_t), with a [rank, K], b_t [rank, ld_bt] (transposed B^T, ld_bt >= N for
// padded-vocab heads), and optional anchor a8 [rank8, K], b8_t [rank8, ld_bt] (nullptr / 0 when absent).  No bf16
// rounding on weights.
inline void linear_lora_packed(const double* x, int rows, int K, const flyx_tensor_view* a,
                               const flyx_tensor_view* b_t, int rank, const flyx_tensor_view* a8,
                               const flyx_tensor_view* b8_t, int rank8, double scale, int N, double* y) {
  if (rows <= 0 || N <= 0 || (rank <= 0 && rank8 <= 0)) return;
  std::vector<double> d(static_cast<size_t>(rows) * static_cast<size_t>(N), 0.0);
  std::vector<double> bt_row(static_cast<size_t>(N));
  auto accum = [&](const flyx_tensor_view* aw, const flyx_tensor_view* bt, int r) {
    if (r <= 0 || !aw || !bt) return;
    std::vector<double> u(static_cast<size_t>(rows) * static_cast<size_t>(r), 0.0);
    linear(x, rows, K, aw, r, u.data());
    for (double& v : u) v *= scale;
    const size_t ld_bt = bt->ndim == 2 ? static_cast<size_t>(bt->shape[1]) : static_cast<size_t>(N);
    for (int k = 0; k < r; ++k) {
      load_run(bt, static_cast<size_t>(k) * ld_bt, N, bt_row.data());
      for (int row = 0; row < rows; ++row) {
        const double uk = u[static_cast<size_t>(row) * static_cast<size_t>(r) + static_cast<size_t>(k)];
        double* dr = d.data() + static_cast<size_t>(row) * static_cast<size_t>(N);
        for (int n = 0; n < N; ++n) dr[n] += uk * bt_row[static_cast<size_t>(n)];
      }
    }
  };
  accum(a, b_t, rank);
  accum(a8, b8_t, rank8);
  for (size_t i = 0; i < d.size(); ++i) y[i] += d[i];
}

}  // namespace flyx::ops
