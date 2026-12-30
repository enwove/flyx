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

// linear() of bf16-rounded inputs.
inline void linear_a16(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y) {
  std::vector<double> xr(x, x + size_t(rows) * K);
  for (auto& v : xr) v = round_bf16(v);
  linear(xr.data(), rows, K, W, N, y);
}

// linear() of inputs rounded to bf16 and held as binary16 over each row's scale (round_a16h): GGML block weights.
inline void linear_a16h(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y) {
  std::vector<double> xr(x, x + size_t(rows) * K);
  for (int r = 0; r < rows; ++r) round_a16h(&xr[size_t(r) * K], K);
  linear(xr.data(), rows, K, W, N, y);
}

// linear() of inputs rounded as NVFP4 (round_nvfp4): NVFP4 weights whose GEMM takes more than FLYX_MAX_ROWS rows
// at once (FLYX_ACT_NVFP4_BF16).  K % 16 == 0.
inline void linear_a4(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y) {
  std::vector<double> xr(x, x + size_t(rows) * K);
  for (int r = 0; r < rows; ++r) round_nvfp4(&xr[size_t(r) * K], K);
  linear(xr.data(), rows, K, W, N, y);
}

// linear() of inputs rounded to MXFP8 (round_mxfp8): MXFP4 weights asked for it (FLYX_ACT_MXFP8).  K % 32 == 0.
inline void linear_amxfp8(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y) {
  std::vector<double> xr(x, x + size_t(rows) * K);
  for (int r = 0; r < rows; ++r) round_mxfp8(&xr[size_t(r) * K], K);
  linear(xr.data(), rows, K, W, N, y);
}

// linear() of inputs rounded to 8-bit integers with a scale per 32 values (round_q8): GGML block weights in every
// pass when the weight says so (FLYX_ACT_Q8; since ABI 18 rounds too).  Rows whose K is not a multiple of 32
// (e.g. quantized vision MLPs with padded weights) are zero-padded to a multiple of 32 before rounding.
inline void linear_a8(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y) {
  const int K_pad = (K + 31) / 32 * 32;
  std::vector<double> xr(size_t(rows) * K);
  std::vector<double> padded;
  if (K_pad != K) padded.assign(static_cast<size_t>(K_pad), 0.0);
  std::vector<int8_t> p(static_cast<size_t>(K_pad));
  std::vector<float> d(static_cast<size_t>(K_pad / 32));
  for (int r = 0; r < rows; ++r) {
    const double* row = x + size_t(r) * K;
    if (K_pad != K) {
      std::copy(row, row + K, padded.data());
      row = padded.data();
    }
    round_q8(row, K_pad, p.data(), d.data());
    for (int k = 0; k < K; ++k) xr[size_t(r) * K + k] = double(d[size_t(k / 32)]) * p[size_t(k)];
  }
  linear(xr.data(), rows, K, W, N, y);
}

// linear() of GGML k- or i-quant weights in a prompt pass's int8 GEMM: both operands rounded to 8-bit integers with a
// scale per 256 values of K, the inputs as round_q8 rounds 32, the weights as round_i8_block.  K % 256 == 0.
inline void linear_i8_block(const double* x, int rows, int K, const flyx_tensor_view* W, int N, double* y) {
  const size_t blocks = size_t(K / 256);
  std::vector<int8_t> p(size_t(rows) * K), w(static_cast<size_t>(K));
  std::vector<float> d(size_t(rows) * blocks), dw(blocks);
  for (size_t i = 0; i < d.size(); ++i) round_q8_group(x + 256 * i, 256, &p[256 * i], d[i]);
  for (int n = 0; n < N; ++n) {
    for (size_t j = 0; j < blocks; ++j)
      round_i8_block(W->dtype, static_cast<const uint8_t*>(W->data), size_t(n) * K + 256 * j, &w[256 * j], dw[j]);
    for (int r = 0; r < rows; ++r) {
      const int8_t* const pr = &p[size_t(r) * K];
      double total = 0;
      for (size_t j = 0; j < blocks; ++j) {
        int32_t sum = 0;
        for (size_t k = 256 * j; k < 256 * (j + 1); ++k) sum += int32_t(pr[k]) * w[k];
        total += double(sum) * d[size_t(r) * blocks + j] * dw[j];
      }
      y[size_t(r) * N + n] = total;
    }
  }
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
