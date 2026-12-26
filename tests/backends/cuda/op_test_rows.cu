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

namespace {

std::vector<float> down_f32_raw(const float* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<float> v(n);
  CK(cuda_copy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
  return v;
}

std::vector<uint16_t> down_bf16_raw(const bf16* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<uint16_t> v(n);
  CK(cuda_copy(v.data(), p, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  return v;
}

bool same_f32_raw(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

void expect_exact_flag(const std::string& what, bool ok) {
  std::printf("  %-4s %-56s exact bits (0 ULP)\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

void poison_out_for(const Launch& L, int rows, int K, bool q8) {
  const Out o = split_out(L, rows, K, q8);
  const size_t n = size_t(rows) * size_t(K);
  CK(cudaDeviceSynchronize());
  if (q8) {
    CK(cudaMemset(o.q8, 0x5a, n));
    CK(cudaMemset(o.q8_d, 0x5a, n / 32 * sizeof(float)));
    if (o.q8_sums) CK(cudaMemset(o.q8_sums, 0x5a, n / 16 * sizeof(float)));
  } else {
    for (bf16* p : {o.hi, o.mid, o.lo})
      if (p) CK(cudaMemset(p, 0x5a, n * sizeof(bf16)));
    if (o.f32) CK(cudaMemset(o.f32, 0x5a, n * sizeof(float)));
  }
}

}  // namespace

// k_swiglu_vec4 (float4, 256 threads = 1024 outputs/CTA, store_norm_vec4 / put_q8_quad_norm) + k_swiglu fallback +
// programmatic dependent launch (pdl_wait + pdl_trigger): Gate 1 vs float64, Gate 4 (R in {8, 16} == R = 1), 0-ULP
// bit-identity vs k_swiglu (unaligned pointer/stride fallback) and vs blocks_stage across all activations (SiLU,
// exact SiLU, GELU tanh, RELU2 with limit != 0 and 0) and all Out stages (Plain, Split3, HiOnly, F32, Q8 round &
// prefill, with and without also), plus write_late PDL race checks.
void test_swiglu_vec4() {
  std::printf("swiglu vec4 + pdl\n");
  constexpr int kMaxRows = 20, kMaxI = 19968;
  const size_t sb_hi = scratch_bytes(kMaxRows, kMaxI, false, false, true, true, kPlanesStaged);
  const size_t sb_f32 = scratch_bytes(kMaxRows, kMaxI, false, true, true, true, kPlanesStaged);
  unsigned char* mem_hi = dev<unsigned char>(sb_hi);
  unsigned char* mem_f32 = dev<unsigned char>(sb_f32);
  Scratch sc_hi = scratch_in(mem_hi, sb_hi, kMaxRows, kMaxI, false, false, kPlanesStaged);
  Scratch sc_f32 = scratch_in(mem_f32, sb_f32, kMaxRows, kMaxI, false, true, kPlanesStaged);

  KernelOptions o_plain = opts(TL), o_pdl = opts(TL);
  o_plain.pdl = false;
  o_pdl.pdl = true;
  Launch L_hi = TL, L_f32 = TL, L_hi_pdl = TL, L_f32_pdl = TL;
  L_hi.scratch = &sc_hi;
  L_hi.opt = &o_plain;
  L_f32.scratch = &sc_f32;
  L_f32.opt = &o_plain;
  L_hi_pdl.scratch = &sc_hi;
  L_hi_pdl.opt = &o_pdl;
  L_f32_pdl.scratch = &sc_f32;
  L_f32_pdl.opt = &o_pdl;

  struct ActMode {
    const char* name;
    int act;
    bool exact;
    float limit;
  };
  const ActMode modes[] = {
      {"silu", FLYX_MOE_SWIGLU, false, 0.f},
      {"silu_exact", FLYX_MOE_SWIGLU, true, 0.f},
      {"gelu_tanh", FLYX_MOE_GELU_TANH, false, 0.f},
      {"relu2_lim", FLYX_MOE_RELU2, false, 16.f},
      {"relu2_plain", FLYX_MOE_RELU2, false, 0.f},
  };

  const int widths[] = {19968, 256, 576, 544, 516, 514, 513};
  const size_t max_gu = size_t(kMaxRows) * (2 * size_t(kMaxI) + 16);
  const size_t max_out = size_t(kMaxRows) * (size_t(kMaxI) + 8);
  float* d_gu = dev<float>(max_gu);
  float* d_gu_unaligned_buf = dev<float>(max_gu + 1);
  float* d_out_v4 = dev<float>(max_out);
  float* d_out_fb_buf = dev<float>(max_out + 1);
  float* d_out_r1 = dev<float>(max_out);
  float* d_also_v4 = dev<float>(max_out);
  float* d_also_fb = dev<float>(max_out);

  for (const int I : widths) {
    const int ld = 2 * I;
    const bool odd = (I & 1) != 0;
    const bool q8_32 = (I % 32) == 0;
    const bool q8_64 = (I % 64) == 0;
    const bool heavy = I == 19968;
    for (const ActMode& m : modes) {
      // Cover every activation on all widths; keep I = 19968 fast by running silu, silu_exact, gelu_tanh, relu2_lim.
      if (heavy && m.act == FLYX_MOE_RELU2 && m.limit == 0.f) continue;
      seed("swiglu_vec4", I, m.act, m.exact ? 1 : 0, int(m.limit));
      const Vec gu_v = randv(size_t(kMaxRows) * size_t(ld), m.act == FLYX_MOE_RELU2 ? 12.0 : 2.5);
      const std::vector<float> gu_f = as_f32(gu_v);
      CK(cuda_copy(d_gu, gu_f.data(), gu_f.size() * sizeof(float), cudaMemcpyHostToDevice));
      CK(cuda_copy(d_gu_unaligned_buf + 1, gu_f.data(), gu_f.size() * sizeof(float), cudaMemcpyHostToDevice));
      const float* d_gu_fb = d_gu_unaligned_buf + 1;  // 4-byte offset forces k_swiglu VEC=2/scalar fallback
      float* d_out_fb = d_out_fb_buf + 1;

      for (const int rows : {1, 8, 16, 20}) {
        const size_t n = size_t(rows) * size_t(I);
        const std::string tag =
            std::string(m.name) + " I=" + std::to_string(I) + " R=" + std::to_string(rows);

        // 1) Plain float32: Gate 1 vs float64, VEC=4 == VEC=2/scalar (0 ULP), Launch PDL overload == plain (0 ULP),
        //    and Gate 4 (R in {8, 16} == row-by-row R = 1, 0 ULP).
        CK(cudaMemset(d_out_v4, 0x5a, n * sizeof(float)));
        CK(cudaMemset(d_out_fb, 0x5a, n * sizeof(float)));
        swiglu(d_gu, ld, I, d_out_v4, I, rows, L_hi.st, m.act, m.exact, m.limit);
        swiglu(d_gu_fb, ld, I, d_out_fb, I, rows, L_hi.st, m.act, m.exact, m.limit);
        const std::vector<float> plain_v4 = down_f32_raw(d_out_v4, n);
        const std::vector<float> plain_fb = down_f32_raw(d_out_fb, n);
        expect_exact_flag("plain vec4 == fallback " + tag, same_f32_raw(plain_v4, plain_fb));

        // Check float64 reference on R = 8 (and R = 1) to verify Gate 1 across every width and activation.
        if (rows == 1 || rows == 8) {
          Vec want(n);
          for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < I; ++c) {
              const double g = double(gu_f[size_t(r) * size_t(ld) + size_t(c)]);
              const double u = double(gu_f[size_t(r) * size_t(ld) + size_t(I) + size_t(c)]);
              want[size_t(r) * size_t(I) + size_t(c)] =
                  m.act == FLYX_MOE_RELU2 ? ops::relu2(g, double(m.limit)) : ops::glu_act(m.act, g) * u;
            }
          }
          expect("plain vs f64 " + tag, Vec(plain_v4.begin(), plain_v4.end()), want, 2e-6);
        }

        // Launch overload with pdl = true matches stream overload at 0 ULP.
        CK(cudaMemset(d_out_r1, 0x5a, n * sizeof(float)));
        swiglu(d_gu, ld, I, d_out_r1, I, rows, L_hi_pdl, m.act, m.exact, m.limit);
        expect_exact_flag("plain Launch(pdl) == plain " + tag, same_f32_raw(down_f32_raw(d_out_r1, n), plain_v4));

        // Gate 4: R = 8 and R = 16 match row-by-row R = 1 at 0 ULP.
        if (rows == 8 || rows == 16) {
          CK(cudaMemset(d_out_r1, 0x5a, n * sizeof(float)));
          for (int r = 0; r < rows; ++r) {
            swiglu(d_gu + size_t(r) * size_t(ld), ld, I, d_out_r1 + size_t(r) * size_t(I), I, 1, L_hi.st, m.act,
                   m.exact, m.limit);
          }
          expect_exact_flag("Gate 4 plain R=" + std::to_string(rows) + " == R=1 " + tag,
                            same_f32_raw(down_f32_raw(d_out_r1, n), plain_v4));
        }

        // 2) Staged Out modes (Split3 for R <= 16, HiOnly + F32 for R = 20): skip odd I with rows > 1 because
        //    k_swiglu's pair stores require even row strides (the backend only stages even widths).
        if (!odd || rows == 1) {
          if (rows <= 16) {  // Split3 (hi, mid, lo) + also
            poison_out_for(L_hi, rows, I, false);
            CK(cudaMemset(d_also_v4, 0x5a, n * sizeof(float)));
            swiglu_split(d_gu, ld, I, rows, L_hi_pdl, false, d_also_v4, {}, m.act, m.exact, m.limit);
            const Out o = split_out(L_hi_pdl, rows, I, false);
            const auto hi_v4 = down_bf16_raw(o.hi, n);
            const auto mid_v4 = down_bf16_raw(o.mid, n);
            const auto lo_v4 = down_bf16_raw(o.lo, n);
            const auto also_v4 = down_f32_raw(d_also_v4, n);

            poison_out_for(L_hi, rows, I, false);
            CK(cudaMemset(d_also_fb, 0x5a, n * sizeof(float)));
            swiglu_split(d_gu_fb, ld, I, rows, L_hi, false, d_also_fb, {}, m.act, m.exact, m.limit);
            const auto hi_fb = down_bf16_raw(o.hi, n);
            const auto mid_fb = down_bf16_raw(o.mid, n);
            const auto lo_fb = down_bf16_raw(o.lo, n);
            const auto also_fb = down_f32_raw(d_also_fb, n);

            const bool split3_ok = hi_v4 == hi_fb && mid_v4 == mid_fb && lo_v4 == lo_fb &&
                                   same_f32_raw(also_v4, plain_v4) && same_f32_raw(also_fb, plain_v4);
            expect_exact_flag("Split3+also vec4(pdl) == fallback " + tag, split3_ok);
          } else {  // HiOnly (sc_hi, R = 20 > 16) and F32 (sc_f32, R = 20 > 16) + also
            poison_out_for(L_hi, rows, I, false);
            CK(cudaMemset(d_also_v4, 0x5a, n * sizeof(float)));
            swiglu_split(d_gu, ld, I, rows, L_hi_pdl, false, d_also_v4, {}, m.act, m.exact, m.limit);
            const Out o_hi = split_out(L_hi_pdl, rows, I, false);
            const auto hi_v4 = down_bf16_raw(o_hi.hi, n);
            const auto also_v4 = down_f32_raw(d_also_v4, n);

            poison_out_for(L_hi, rows, I, false);
            CK(cudaMemset(d_also_fb, 0x5a, n * sizeof(float)));
            swiglu_split(d_gu_fb, ld, I, rows, L_hi, false, d_also_fb, {}, m.act, m.exact, m.limit);
            const auto hi_fb = down_bf16_raw(o_hi.hi, n);
            const auto also_fb = down_f32_raw(d_also_fb, n);
            expect_exact_flag("HiOnly+also vec4(pdl) == fallback " + tag,
                              hi_v4 == hi_fb && same_f32_raw(also_v4, plain_v4) && same_f32_raw(also_fb, plain_v4));

            poison_out_for(L_f32, rows, I, false);
            CK(cudaMemset(d_also_v4, 0x5a, n * sizeof(float)));
            swiglu_split(d_gu, ld, I, rows, L_f32_pdl, false, d_also_v4, {}, m.act, m.exact, m.limit);
            const Out o_f32 = split_out(L_f32_pdl, rows, I, false);
            const auto f32_v4 = down_f32_raw(o_f32.f32, n);
            const auto also_f32_v4 = down_f32_raw(d_also_v4, n);

            poison_out_for(L_f32, rows, I, false);
            CK(cudaMemset(d_also_fb, 0x5a, n * sizeof(float)));
            swiglu_split(d_gu_fb, ld, I, rows, L_f32, false, d_also_fb, {}, m.act, m.exact, m.limit);
            const auto f32_fb = down_f32_raw(o_f32.f32, n);
            const auto also_f32_fb = down_f32_raw(d_also_fb, n);
            expect_exact_flag("F32+also vec4(pdl) == fallback " + tag,
                              same_f32_raw(f32_v4, f32_fb) && same_f32_raw(f32_v4, plain_v4) &&
                                  same_f32_raw(also_f32_v4, plain_v4) && same_f32_raw(also_f32_fb, plain_v4));
          }
        }

        // 3) Q8 stage (round layout with q8_sums for R <= 16, prefill layout for R = 20):
        //    - Every I % 32 == 0 (including partial-warp I = 544): k_swiglu_vec4<Q8> == blocks_stage at 0 ULP.
        //    - Every I % 64 == 0 (I = 19968, 256, 576): also == k_swiglu (unaligned put_q8_pairs fallback) at 0 ULP.
        if (q8_32) {
          const bool has_sums = rows <= 16;
          poison_out_for(L_hi, rows, I, true);
          blocks_stage(d_out_v4, I, I, rows, L_hi, true);
          const Q8Rows ref_q8 = q8_rows_of(sc_hi, 0, rows, I, has_sums);

          poison_out_for(L_hi, rows, I, true);
          CK(cudaMemset(d_also_v4, 0x5a, n * sizeof(float)));
          swiglu_split(d_gu, ld, I, rows, L_hi_pdl, true, d_also_v4, {}, m.act, m.exact, m.limit);
          const Q8Rows got_v4 = q8_rows_of(sc_hi, 0, rows, I, has_sums);
          const auto also_q8_v4 = down_f32_raw(d_also_v4, n);
          expect_exact_flag("Q8+also vec4(pdl) == blocks_stage " + tag,
                            got_v4 == ref_q8 && same_f32_raw(also_q8_v4, plain_v4));

          if (q8_64) {
            poison_out_for(L_hi, rows, I, true);
            CK(cudaMemset(d_also_fb, 0x5a, n * sizeof(float)));
            swiglu_split(d_gu_fb, ld, I, rows, L_hi, true, d_also_fb, {}, m.act, m.exact, m.limit);
            const Q8Rows got_fb = q8_rows_of(sc_hi, 0, rows, I, has_sums);
            const auto also_q8_fb = down_f32_raw(d_also_fb, n);
            expect_exact_flag("Q8+also vec4(pdl) == fallback " + tag,
                              got_v4 == got_fb && same_f32_raw(also_q8_fb, plain_v4));
          }
        }
      }
    }
  }

  // 4) Non-tight stride checks (ld = 2*I + 8 aligned vec4, ld = 2*I + 2 unaligned fallback; ld_out = I + 4 vs I + 2).
  {
    constexpr int I = 516, rows = 8;
    seed("swiglu_vec4_strides", I, rows);
    const Vec gu_v = randv(size_t(rows) * (2 * size_t(I)), 2.5);
    const std::vector<float> gu_tight = as_f32(gu_v);
    CK(cuda_copy(d_gu, gu_tight.data(), gu_tight.size() * sizeof(float), cudaMemcpyHostToDevice));
    swiglu(d_gu, 2 * I, I, d_out_v4, I, rows, L_hi.st, FLYX_MOE_SWIGLU, false, 0.f);
    const auto ref = down_f32_raw(d_out_v4, size_t(rows) * size_t(I));

    for (int ld_pad : {8, 2}) {
      for (int out_pad : {4, 2}) {
        const int ld_s = 2 * I + ld_pad, ldo_s = I + out_pad;
        std::vector<float> gu_s(size_t(rows) * size_t(ld_s), 0.f);
        for (int r = 0; r < rows; ++r)
          std::copy_n(&gu_tight[size_t(r) * 2 * size_t(I)], 2 * size_t(I), &gu_s[size_t(r) * size_t(ld_s)]);
        CK(cuda_copy(d_gu_unaligned_buf, gu_s.data(), gu_s.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_out_fb_buf, 0x5a, size_t(rows) * size_t(ldo_s) * sizeof(float)));
        swiglu(d_gu_unaligned_buf, ld_s, I, d_out_fb_buf, ldo_s, rows, L_hi_pdl, FLYX_MOE_SWIGLU, false, 0.f);
        const auto got_s = down_f32_raw(d_out_fb_buf, size_t(rows) * size_t(ldo_s));
        std::vector<float> packed(size_t(rows) * size_t(I));
        for (int r = 0; r < rows; ++r)
          std::copy_n(&got_s[size_t(r) * size_t(ldo_s)], size_t(I), &packed[size_t(r) * size_t(I)]);
        expect_exact_flag("strided ld_pad=" + std::to_string(ld_pad) + " out_pad=" + std::to_string(out_pad),
                          same_f32_raw(packed, ref));
      }
    }
    // Aligned gu with unaligned Out::also (4-byte offset) must reject vec4 and fall back cleanly to k_swiglu (0 ULP).
    {
      const size_t n = size_t(rows) * size_t(I);
      poison_out_for(L_hi, rows, I, false);
      float* d_also_unaligned = d_out_fb_buf + 1;
      CK(cudaMemset(d_also_unaligned, 0x5a, n * sizeof(float)));
      swiglu_split(d_gu, 2 * I, I, rows, L_hi_pdl, false, d_also_unaligned, {}, FLYX_MOE_SWIGLU, false, 0.f);
      expect_exact_flag("aligned gu + unaligned also fallback",
                        same_f32_raw(down_f32_raw(d_also_unaligned, n), ref));
    }
  }

  // 5) Active PDL race verification (write_late -> k_swiglu_vec4 & k_swiglu): fails immediately if pdl_wait() is
  //    omitted or if gu is loaded ahead of pdl_wait().
  expect_dependents_start_early();
  {
    Launch L_late = L_hi_pdl;
    L_late.st = late_stream();
    float* d_live = dev<float>(size_t(8) * 2 * size_t(kMaxI) + 1);

    // (a) k_swiglu_vec4<Q8> at Muse Glimmer 1.5 exact width I = 19968, R = 8
    {
      constexpr int I = 19968, rows = 8, ld = 2 * I;
      seed("swiglu_pdl_q8", I, rows);
      const auto gu_f = as_f32(randv(size_t(rows) * size_t(ld), 2.5));
      CK(cuda_copy(d_gu, gu_f.data(), gu_f.size() * sizeof(float), cudaMemcpyHostToDevice));
      poison_out_for(L_hi, rows, I, true);
      swiglu_split(d_gu, ld, I, rows, L_hi, true, nullptr, {}, FLYX_MOE_SWIGLU, false, 0.f);
      const Q8Rows want_q8 = q8_rows_of(sc_hi, 0, rows, I, true);

      poison_out_for(L_late, rows, I, true);
      const LateSpan span{d_live, d_gu, gu_f.size() * sizeof(float)};
      write_late(&span, 1, L_late.st);
      swiglu_split(d_live, ld, I, rows, L_late, true, nullptr, {}, FLYX_MOE_SWIGLU, false, 0.f);
      const Q8Rows got_q8 = q8_rows_of(sc_hi, 0, rows, I, true);
      expect_exact_flag("write_late -> k_swiglu_vec4<Q8> I=19968 R=8", got_q8 == want_q8);
    }

    // (b) k_swiglu_vec4<Split3> at I = 516, R = 8
    {
      constexpr int I = 516, rows = 8, ld = 2 * I;
      const size_t n = size_t(rows) * size_t(I);
      seed("swiglu_pdl_split3", I, rows);
      const auto gu_f = as_f32(randv(size_t(rows) * size_t(ld), 2.5));
      CK(cuda_copy(d_gu, gu_f.data(), gu_f.size() * sizeof(float), cudaMemcpyHostToDevice));
      poison_out_for(L_hi, rows, I, false);
      swiglu_split(d_gu, ld, I, rows, L_hi, false, nullptr, {}, FLYX_MOE_GELU_TANH, false, 0.f);
      const Out o = split_out(L_hi, rows, I, false);
      const auto wh = down_bf16_raw(o.hi, n), wm = down_bf16_raw(o.mid, n), wl = down_bf16_raw(o.lo, n);

      poison_out_for(L_late, rows, I, false);
      const LateSpan span{d_live, d_gu, gu_f.size() * sizeof(float)};
      write_late(&span, 1, L_late.st);
      swiglu_split(d_live, ld, I, rows, L_late, false, nullptr, {}, FLYX_MOE_GELU_TANH, false, 0.f);
      const bool ok = down_bf16_raw(o.hi, n) == wh && down_bf16_raw(o.mid, n) == wm && down_bf16_raw(o.lo, n) == wl;
      expect_exact_flag("write_late -> k_swiglu_vec4<Split3> I=516 R=8", ok);
    }

    // (c) k_swiglu fallback (I = 514, VEC=2) in swiglu_split
    {
      constexpr int I = 514, rows = 8, ld = 2 * I;
      const size_t n = size_t(rows) * size_t(I);
      seed("swiglu_pdl_fb", I, rows);
      const auto gu_f = as_f32(randv(size_t(rows) * size_t(ld), 2.5));
      CK(cuda_copy(d_gu, gu_f.data(), gu_f.size() * sizeof(float), cudaMemcpyHostToDevice));
      poison_out_for(L_hi, rows, I, false);
      swiglu_split(d_gu, ld, I, rows, L_hi, false, nullptr, {}, FLYX_MOE_SWIGLU, true, 0.f);
      const Out o = split_out(L_hi, rows, I, false);
      const auto wh = down_bf16_raw(o.hi, n), wm = down_bf16_raw(o.mid, n), wl = down_bf16_raw(o.lo, n);

      poison_out_for(L_late, rows, I, false);
      const LateSpan span{d_live, d_gu, gu_f.size() * sizeof(float)};
      write_late(&span, 1, L_late.st);
      swiglu_split(d_live, ld, I, rows, L_late, false, nullptr, {}, FLYX_MOE_SWIGLU, true, 0.f);
      const bool ok = down_bf16_raw(o.hi, n) == wh && down_bf16_raw(o.mid, n) == wm && down_bf16_raw(o.lo, n) == wl;
      expect_exact_flag("write_late -> k_swiglu fallback I=514 R=8", ok);
    }

    // (d) Plain swiglu(..., const Launch& L, ...) on both k_swiglu_vec4 (I = 516) and k_swiglu (I = 513)
    for (int I : {516, 513}) {
      constexpr int rows = 8;
      const int ld = 2 * I;
      const size_t n = size_t(rows) * size_t(I);
      seed("swiglu_pdl_plain", I, rows);
      const auto gu_f = as_f32(randv(size_t(rows) * size_t(ld), 2.5));
      CK(cuda_copy(d_gu, gu_f.data(), gu_f.size() * sizeof(float), cudaMemcpyHostToDevice));
      swiglu(d_gu, ld, I, d_out_v4, I, rows, L_hi.st, FLYX_MOE_SWIGLU, false, 0.f);
      const auto want = down_f32_raw(d_out_v4, n);

      CK(cudaMemset(d_out_r1, 0x5a, n * sizeof(float)));
      const LateSpan span{d_live, d_gu, gu_f.size() * sizeof(float)};
      write_late(&span, 1, L_late.st);
      swiglu(d_live, ld, I, d_out_r1, I, rows, L_late, FLYX_MOE_SWIGLU, false, 0.f);
      expect_exact_flag("write_late -> swiglu(Launch) I=" + std::to_string(I) + " R=8",
                        same_f32_raw(down_f32_raw(d_out_r1, n), want));
    }

    CK(cudaFree(d_live));
  }

  for (void* p : std::initializer_list<void*>{mem_hi, mem_f32, d_gu, d_gu_unaligned_buf, d_out_v4, d_out_fb_buf,
                                              d_out_r1, d_also_v4, d_also_fb})
    CK(cudaFree(p));
}

}  // namespace flyx::optest
