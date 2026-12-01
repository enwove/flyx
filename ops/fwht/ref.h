// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Normalized block-wise Sylvester Walsh-Hadamard transform (FWHT) with optional
// diagonal +/-1 sign flips and GDN tiled-to-grouped head permutation.
//
// For a power-of-two block size B >= 2, the normalized Sylvester matrix is
//   H_2 = (1 / sqrt(2)) * [[1, 1], [1, -1]],   H_{2m} = H_2 \otimes H_m,
// which is symmetric and involutory (H_B^T = H_B, H_B^2 = I).
//
// Forward transform (online input rotation before a folded weight W_rot = W P^T D H_B):
//   y = H_B (D (P x))
// Inverse transform (online output rotation after a Hadamard-latent embedding lookup E_rot = E D H_B):
//   y = D (H_B x)
// where D = diag(s_0, ..., s_{K-1}) with s_j in {-1, +1} (identity when signs == nullptr)
// and P permutes tiled GDN value heads [rep, nk, dv] to grouped [nk, rep, dv] when gdn_rep > 1.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace flyx::ops {

inline bool fwht_valid_block(int block_size) { return block_size >= 2 && (block_size & (block_size - 1)) == 0; }

// In-place normalized Sylvester Walsh-Hadamard transform on a single block of length B.
inline void fwht_block(double* v, int block_size) {
  for (int stride = 1; stride < block_size; stride <<= 1) {
    for (int base = 0; base < block_size; base += 2 * stride) {
      for (int j = 0; j < stride; ++j) {
        const double a = v[base + j];
        const double b = v[base + j + stride];
        v[base + j] = a + b;
        v[base + j + stride] = a - b;
      }
    }
  }
  const double inv_sqrt = 1.0 / std::sqrt(double(block_size));
  for (int i = 0; i < block_size; ++i) v[i] *= inv_sqrt;
}

// Permute tiled GDN heads [rep, nk, dv] -> grouped [nk, rep, dv] along the last dimension (nv = nk * rep).
inline void gdn_permute_tiled_to_grouped(const double* x, int rows, int nk, int rep, int dv, double* y) {
  const int width = nk * rep * dv;
  std::vector<double> tmp;
  const double* src = x;
  if (x == y) {
    tmp.resize(size_t(width));
  }
  for (int r = 0; r < rows; ++r) {
    const double* xr = src + size_t(r) * width;
    double* yr = y + size_t(r) * width;
    if (x == y) {
      for (int c = 0; c < width; ++c) tmp[size_t(c)] = xr[c];
      xr = tmp.data();
    }
    for (int k = 0; k < nk; ++k) {
      for (int i = 0; i < rep; ++i) {
        const int src_off = (i * nk + k) * dv;
        const int dst_off = (k * rep + i) * dv;
        for (int d = 0; d < dv; ++d) yr[dst_off + d] = xr[src_off + d];
      }
    }
  }
}

// Forward block-wise FWHT: y = H_B(D(P x)). Safe when x == y.
inline void fwht_forward(const double* x, int rows, int K, int block_size, const int8_t* signs, double* y,
                         int gdn_nk = 0, int gdn_rep = 0, int gdn_dv = 0) {
  const bool permute = gdn_rep > 1 && gdn_nk > 0 && gdn_dv > 0;
  std::vector<double> row(static_cast<size_t>(K));
  for (int r = 0; r < rows; ++r) {
    const double* xr = x + size_t(r) * K;
    double* yr = y + size_t(r) * K;
    if (permute) {
      for (int k = 0; k < gdn_nk; ++k) {
        for (int i = 0; i < gdn_rep; ++i) {
          const int src_off = (i * gdn_nk + k) * gdn_dv;
          const int dst_off = (k * gdn_rep + i) * gdn_dv;
          for (int d = 0; d < gdn_dv; ++d) row[size_t(dst_off + d)] = xr[src_off + d];
        }
      }
    } else {
      for (int c = 0; c < K; ++c) row[size_t(c)] = xr[c];
    }
    if (signs) {
      for (int c = 0; c < K; ++c) row[size_t(c)] *= double(signs[c]);
    }
    for (int off = 0; off < K; off += block_size) fwht_block(row.data() + off, block_size);
    for (int c = 0; c < K; ++c) yr[c] = row[size_t(c)];
  }
}

// Inverse block-wise FWHT: y = D(H_B x). Safe when x == y.
inline void fwht_inverse(const double* x, int rows, int K, int block_size, const int8_t* signs, double* y) {
  std::vector<double> row(static_cast<size_t>(K));
  for (int r = 0; r < rows; ++r) {
    const double* xr = x + size_t(r) * K;
    double* yr = y + size_t(r) * K;
    for (int c = 0; c < K; ++c) row[size_t(c)] = xr[c];
    for (int off = 0; off < K; off += block_size) fwht_block(row.data() + off, block_size);
    if (signs) {
      for (int c = 0; c < K; ++c) row[size_t(c)] *= double(signs[c]);
    }
    for (int c = 0; c < K; ++c) yr[c] = row[size_t(c)];
  }
}

}  // namespace flyx::ops
