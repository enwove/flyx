// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Row gather kernel tests (gather_f32_rows): exact 0-ULP float32 bit preservation across arbitrary strides,
// column offsets, and row index mappings.
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

void test_gather_f32_rows() {
  std::printf("gather_f32_rows\n");
  auto check_case = [](const char* label, int src_total_rows, int ld_src, int col_off, int cols,
                       const std::vector<int32_t>& src_rows, const std::vector<int32_t>& dst_rows, int dst_total_rows) {
    seed("gather_f32_rows", src_total_rows, ld_src, col_off, cols, int(src_rows.size()));
    const Vec rv = randv(size_t(src_total_rows) * size_t(ld_src), 3.0);
    std::vector<float> src_h = as_f32(rv);
    // Inject bit-sensitive IEEE-754 patterns: -0.0f, subnormal, large finite value.
    if (src_total_rows > 0 && cols >= 3) {
      src_h[size_t(col_off) + 0] = -0.0f;
      src_h[size_t(col_off) + 1] = 1.40129846e-45f;
      src_h[size_t(col_off) + 2] = -3.40282347e+38f;
    }
    const uint32_t sentinel_bits = 0xDEADBEEFu;
    float sentinel = 0.0f;
    std::memcpy(&sentinel, &sentinel_bits, sizeof(float));
    std::vector<float> dst_init(size_t(dst_total_rows) * size_t(cols), sentinel);
    std::vector<float> want = dst_init;
    for (size_t i = 0; i < src_rows.size(); ++i) {
      const float* sr = src_h.data() + size_t(src_rows[i]) * size_t(ld_src) + size_t(col_off);
      float* dr = want.data() + size_t(dst_rows[i]) * size_t(cols);
      std::memcpy(dr, sr, size_t(cols) * sizeof(float));
    }

    float* d_src = dev<float>(src_h.size());
    float* d_dst = dev<float>(dst_init.size());
    int32_t* d_sr = dev<int32_t>(std::max<size_t>(1, src_rows.size()));
    int32_t* d_dr = dev<int32_t>(std::max<size_t>(1, dst_rows.size()));
    CK(cudaMemcpy(d_src, src_h.data(), src_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, dst_init.data(), dst_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (!src_rows.empty()) {
      CK(cudaMemcpy(d_sr, src_rows.data(), src_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_dr, dst_rows.data(), dst_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    gather_f32_rows(d_src, ld_src, col_off, cols, d_sr, d_dr, int(src_rows.size()), d_dst, TL.st);
    CK(cudaDeviceSynchronize());

    std::vector<float> got(dst_init.size());
    CK(cudaMemcpy(got.data(), d_dst, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const bool ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
    std::printf("  %-4s %-48s exact bits (0 ULP)\n", ok ? "ok" : "FAIL", label);
    if (!ok) ++g_fail;

    CK(cudaFree(d_src));
    CK(cudaFree(d_dst));
    CK(cudaFree(d_sr));
    CK(cudaFree(d_dr));
  };

  check_case("unaligned slice + scrambled rows + IEEE edge", 17, 300, 13, 197, {16, 0, 5, 11, 2, 14, 7},
             {8, 1, 5, 0, 7, 3, 2}, 10);
  check_case("aligned full rows 1:1", 8, 512, 0, 512, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}, 8);
  check_case("wide multi-block slice", 5, 1600, 384, 777, {4, 1}, {2, 0}, 4);
  check_case("empty n_rows=0 no-op", 4, 64, 0, 64, {}, {}, 3);
}

}  // namespace flyx::optest
