// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gate 1 tests for online Walsh-Hadamard transform kernels (fwht.cu) against ops/fwht/ref.h.
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

namespace {

std::vector<int8_t> rand_signs(int K) {
  std::uniform_int_distribution<int> bit(0, 1);
  std::vector<int8_t> s(static_cast<size_t>(K));
  for (int i = 0; i < K; ++i) s[size_t(i)] = bit(rng) ? int8_t(1) : int8_t(-1);
  return s;
}

int8_t* up_signs(const std::vector<int8_t>& s) {
  int8_t* p = dev<int8_t>(s.size());
  CK(cudaMemcpy(p, s.data(), s.size(), cudaMemcpyHostToDevice));
  return p;
}

void check_fwht_f32_case(int rows, int K, int B, bool use_signs, bool inverse, bool inplace, int pad_x, int pad_y,
                         int gdn_nk = 0, int gdn_rep = 0, int gdn_dv = 0) {
  seed("fwht_f32", rows, K, B, int(use_signs), int(inverse), int(inplace), pad_x, pad_y, gdn_nk, gdn_rep, gdn_dv);
  const int ldx = K + pad_x;
  const int ldy = inplace ? ldx : (K + pad_y);
  const Vec x_dense = randv(size_t(rows) * K);
  Vec x_strided(size_t(rows) * ldx, 13.75);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < K; ++c) x_strided[size_t(r) * ldx + c] = x_dense[size_t(r) * K + c];

  std::vector<int8_t> signs;
  int8_t* d_signs = nullptr;
  if (use_signs) {
    signs = rand_signs(K);
    d_signs = up_signs(signs);
  }

  Vec want(size_t(rows) * K);
  if (inverse) ops::fwht_inverse(x_dense.data(), rows, K, B, use_signs ? signs.data() : nullptr, want.data());
  else ops::fwht_forward(x_dense.data(), rows, K, B, use_signs ? signs.data() : nullptr, want.data(), gdn_nk, gdn_rep,
                         gdn_dv);

  float* d_x = up(x_strided);
  float* d_y = inplace ? d_x : dev<float>(size_t(rows) * ldy);
  if (!inplace && pad_y > 0) {
    Vec canary(size_t(rows) * ldy, -29.5);
    const auto f = as_f32(canary);
    CK(cudaMemcpy(d_y, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice));
  }

  fwht_f32(d_x, ldx, d_y, ldy, rows, K, B, d_signs, inverse, TL.st, gdn_nk, gdn_rep, gdn_dv);
  const Vec got_strided = down(d_y, size_t(rows) * ldy);

  Vec got(size_t(rows) * K);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < K; ++c) got[size_t(r) * K + c] = got_strided[size_t(r) * ldy + c];

  std::string label = "fwht_f32 r=" + std::to_string(rows) + " K=" + std::to_string(K) + " B=" + std::to_string(B) +
                      (use_signs ? " sgn" : " id") + (inverse ? " inv" : " fwd") + (inplace ? " inp" : "");
  if (gdn_rep > 1) label += " gdn(" + std::to_string(gdn_nk) + "x" + std::to_string(gdn_rep) + ")";
  expect(label, got, want, 1e-5);

  if (!inplace && pad_y > 0) {
    bool canary_ok = true;
    for (int r = 0; r < rows; ++r)
      for (int c = K; c < ldy; ++c)
        if (got_strided[size_t(r) * ldy + c] != -29.5) canary_ok = false;
    if (!canary_ok) {
      std::printf("  FAIL %-48s padding canary overwritten\n", label.c_str());
      ++g_fail;
    }
  }

  CK(cudaFree(d_x));
  if (!inplace) CK(cudaFree(d_y));
  if (d_signs) CK(cudaFree(d_signs));
}

void check_fwht_bf16_case(int rows, int K, int B, bool use_signs, bool inverse) {
  seed("fwht_bf16", rows, K, B, int(use_signs), int(inverse));
  Vec x = randv(size_t(rows) * K);
  round_bf16(x);  // match kernel's bf16 input rounding (Gate 1)

  std::vector<int8_t> signs;
  int8_t* d_signs = nullptr;
  if (use_signs) {
    signs = rand_signs(K);
    d_signs = up_signs(signs);
  }

  Vec want(size_t(rows) * K);
  if (inverse) ops::fwht_inverse(x.data(), rows, K, B, use_signs ? signs.data() : nullptr, want.data());
  else ops::fwht_forward(x.data(), rows, K, B, use_signs ? signs.data() : nullptr, want.data());
  round_bf16(want);

  bf16* d_x = up_bf16(x);
  bf16* d_y = dev<bf16>(size_t(rows) * K);
  fwht_bf16(d_x, K, d_y, K, rows, K, B, d_signs, inverse, TL.st);
  const Vec got = down_bf16(d_y, size_t(rows) * K);

  const std::string label = "fwht_bf16 r=" + std::to_string(rows) + " K=" + std::to_string(K) +
                            " B=" + std::to_string(B) + (use_signs ? " sgn" : " id") + (inverse ? " inv" : " fwd");
  expect(label, got, want, 1e-2);

  CK(cudaFree(d_x));
  CK(cudaFree(d_y));
  if (d_signs) CK(cudaFree(d_signs));
}

void check_fwht_f16_case(int rows, int K, int B, bool use_signs, bool inverse) {
  seed("fwht_f16", rows, K, B, int(use_signs), int(inverse));
  Vec x = randv(size_t(rows) * K);
  round_f16(x);  // match kernel's fp16 input rounding (Gate 1)

  std::vector<int8_t> signs;
  int8_t* d_signs = nullptr;
  if (use_signs) {
    signs = rand_signs(K);
    d_signs = up_signs(signs);
  }

  Vec want(size_t(rows) * K);
  if (inverse) ops::fwht_inverse(x.data(), rows, K, B, use_signs ? signs.data() : nullptr, want.data());
  else ops::fwht_forward(x.data(), rows, K, B, use_signs ? signs.data() : nullptr, want.data());
  round_f16(want);

  kv16* d_x = up_f16(x);
  kv16* d_y = dev<kv16>(size_t(rows) * K);
  fwht_f16(d_x, K, d_y, K, rows, K, B, d_signs, inverse, TL.st);
  const Vec got = down_f16(d_y, size_t(rows) * K);

  const std::string label = "fwht_f16 r=" + std::to_string(rows) + " K=" + std::to_string(K) +
                            " B=" + std::to_string(B) + (use_signs ? " sgn" : " id") + (inverse ? " inv" : " fwd");
  expect(label, got, want, 2e-3);

  CK(cudaFree(d_x));
  CK(cudaFree(d_y));
  if (d_signs) CK(cudaFree(d_signs));
}

}  // namespace

void test_fwht() {
  std::printf("fwht\n");
  // Every supported power-of-two block size: warp path (B <= 32) and CTA block path (B = 64..4096).
  for (int B : {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096}) {
    const int K = std::max(B * 2, 64);
    check_fwht_f32_case(1, K, B, false, false, false, 0, 0);
    check_fwht_f32_case(7, K, B, true, false, false, 5, 7);
    check_fwht_f32_case(5, K, B, true, true, true, 0, 0);
  }

  // Forward -> inverse round-trip orthogonality on GPU (both warp and block paths).
  for (int B : {32, 128, 1024}) {
    seed("fwht_roundtrip", B);
    const int rows = 4, K = B * 2;
    const Vec x = randv(size_t(rows) * K);
    const auto signs = rand_signs(K);
    float* d_x = up(x);
    float* d_mid = dev<float>(size_t(rows) * K);
    float* d_out = dev<float>(size_t(rows) * K);
    int8_t* d_signs = up_signs(signs);
    fwht_f32(d_x, K, d_mid, K, rows, K, B, d_signs, false, TL.st);
    fwht_f32(d_mid, K, d_out, K, rows, K, B, d_signs, true, TL.st);
    expect("fwht_f32 roundtrip B=" + std::to_string(B), down(d_out, size_t(rows) * K), x, 1e-5);
    CK(cudaFree(d_x));
    CK(cudaFree(d_mid));
    CK(cudaFree(d_out));
    CK(cudaFree(d_signs));
  }

  // GDN tiled-to-grouped permutation fused with forward FWHT (including B > dv crossing heads).
  check_fwht_f32_case(3, 128, 16, true, false, false, 0, 0, 2, 2, 32);
  check_fwht_f32_case(5, 128, 64, true, false, false, 4, 8, 2, 2, 32);
  check_fwht_f32_case(4, 1024, 128, false, false, false, 0, 0, 4, 2, 128);
  check_fwht_f32_case(4, 1024, 256, true, false, false, 0, 0, 4, 2, 128);

  // Gate 4: row 0 is bit-identical whether computed alone (rows=1) or in a batch (rows=17).
  for (int B : {32, 128, 1024}) {
    seed("fwht_gate4", B);
    const int K = B * 2;
    const Vec x17 = randv(size_t(17) * K);
    const auto signs = rand_signs(K);
    float* d_x = up(x17);
    float* d_y1 = dev<float>(size_t(K));
    float* d_y17 = dev<float>(size_t(17) * K);
    int8_t* d_signs = up_signs(signs);
    fwht_f32(d_x, K, d_y1, K, 1, K, B, d_signs, false, TL.st);
    fwht_f32(d_x, K, d_y17, K, 17, K, B, d_signs, false, TL.st);
    CK(cudaDeviceSynchronize());
    std::vector<float> h1(static_cast<size_t>(K)), h17(static_cast<size_t>(K));
    CK(cudaMemcpy(h1.data(), d_y1, size_t(K) * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h17.data(), d_y17, size_t(K) * sizeof(float), cudaMemcpyDeviceToHost));
    const bool same = std::memcmp(h1.data(), h17.data(), size_t(K) * sizeof(float)) == 0;
    std::printf("  %-4s fwht_f32 row-count invariance B=%d\n", same ? "ok" : "FAIL", B);
    if (!same) ++g_fail;
    CK(cudaFree(d_x));
    CK(cudaFree(d_y1));
    CK(cudaFree(d_y17));
    CK(cudaFree(d_signs));
  }

  // BF16 and FP16 entry points across warp and block paths.
  for (int B : {16, 32, 64, 128, 256, 1024}) {
    const int K = std::max(B * 2, 64);
    check_fwht_bf16_case(3, K, B, true, false);
    check_fwht_bf16_case(2, K, B, false, true);
    check_fwht_f16_case(3, K, B, true, false);
    check_fwht_f16_case(2, K, B, false, true);
  }
}

}  // namespace flyx::optest
