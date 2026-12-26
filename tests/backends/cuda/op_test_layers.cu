// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: the rest of a layer: rmsnorm and the fused producers.
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

namespace {
// Raw bits of the three planes that k_split or the RMS producer left in the skinny GEMM scratch for rows x n.
std::vector<uint16_t> split_bits(int rows, int n) {
  const Scratch& sc = *TL.scratch;
  const size_t count = size_t(rows) * n;
  std::vector<uint16_t> parts(3 * count);
  for (int p = 0; p < 3; ++p)
    CK(cuda_copy(parts.data() + p * count, sc.plane(p, rows, n, "the test"), count * sizeof(uint16_t),
                 cudaMemcpyDeviceToHost));
  return parts;
}

// f(layout) on the test scratch, whose 1..16-row GEMMs' planes lie as a session's round set holds them (first,
// plane_gap(K) apart: a writer and a reader that disagree on K take other addresses), then on a scratch of rows x
// k_max whose planes lie one after the other among its round staging (kPlanesStaged: a prefill pass's, as a pass of
// 16 rows or fewer reads them), layout naming it in the checks.
template <class F>
void both_layouts(int rows, int k_max, F&& f) {
  const Scratch* session = TL.scratch;
  const size_t bytes = scratch_bytes(rows, k_max);
  unsigned char* mem = dev<unsigned char>(bytes);
  const Scratch staged = scratch_in(mem, bytes, rows, k_max);
  f(std::string());
  TL.scratch = &staged;
  f(std::string(", planes staged"));
  TL.scratch = session;
  CK(cudaFree(mem));
}

// What rmsnorm_q8_split wrote of rows x n, and the float32 rows of the generic layer.
struct DualRows {
  Q8Rows q8;
  std::vector<uint16_t> parts;
  Vec generic;
};

// The producer's two layouts against the generic layer's: rmsnorm a row at a time, then the staging each of the two
// GEMMs runs on those float32 rows (blocks_stage; gemm_skinny's split), byte for byte.
DualRows dual_rows_as_staged(const Vec& x, int ldx, const Vec& w, float offset, float eps, int rows, int n,
                             const std::string& tag) {
  const int cols = 8;
  const size_t count = size_t(rows) * n;
  float *dx = up(x), *dw = up(w), *h = dev<float>(count), *y = dev<float>(size_t(rows) * cols);
  bf16* weight = up_bf16(randv(size_t(cols) * n));
  const Scratch& sc = *TL.scratch;
  poison_q8(sc, count);
  for (int p = 0; p < 3; ++p) CK(cudaMemset(sc.plane(p, rows, n, "the test"), 0xff, count * sizeof(bf16)));
  rmsnorm_q8_split(dx, ldx, dw, offset, eps, rows, n, TL);
  DualRows got{q8_rows(rows, n), split_bits(rows, n), {}};

  for (int r = 0; r < rows; ++r)
    rmsnorm(dx + size_t(r) * ldx, ldx, dw, offset, eps, h + size_t(r) * n, n, 1, n, TL.st);
  got.generic = down(h, count);
  blocks_stage(h, n, n, rows, TL, true);
  const bool same_q8 = got.q8 == q8_rows(rows, n);
  gemm_skinny(h, n, weight, cols, n, y, cols, rows, false, TL);
  const bool same_parts = got.parts == split_bits(rows, n);
  std::printf("  %-4s dual-layout RMSNorm: Q8 codes, scales and half sums vs blocks_stage%s\n",
              same_q8 ? "ok" : "FAIL", tag.c_str());
  std::printf("  %-4s dual-layout RMSNorm: all three BF16 planes vs k_split%s\n", same_parts ? "ok" : "FAIL",
              tag.c_str());
  g_fail += !same_q8 + !same_parts;
  for (void* p : std::initializer_list<void*>{dx, dw, h, y, weight}) CK(cudaFree(p));
  return got;
}

void test_rmsnorm_q8_split(const std::string& layout) {
  for (const int rows : {1, 5, 16}) {
    // 2304 ends in a short span of Q8 groups.  The larger width also exercises rms_inv_spread's uncached tail.
    const int n = rows == 5 ? 5408 : 2304, ldx = n + 7;
    const float offset = rows == 5 ? 1.f : 0.f, eps = rows == 1 ? 3.f : 1e-6f;
    const size_t count = size_t(rows) * n;
    const std::string tag = " (" + std::to_string(rows) + " rows of " + std::to_string(n) + layout + ")";
    seed("rmsnorm_q8_split", rows, n);
    Vec x = randv(size_t(rows) * ldx), w = randv(n, 0.3), want(count);
    for (double& v : x) v = float(v);
    for (double& v : w) v = float(v);
    if (rows == 1) {
      // inv = 1/2 exactly.  The second group has d = 1 and both even and odd half-integer ties.
      for (double& v : x) v = std::copysign(1.0, v);
      w[32] = 254.0;
      w[33] = 1.0;
      w[34] = 3.0;
    }
    std::fill_n(w.begin(), 32, -double(offset));  // zero scale with both signs of zero in the normalized row
    for (int r = 0; r < rows; ++r) {
      const double* row = x.data() + size_t(r) * ldx;
      ops::rmsnorm(row, w.data(), n, eps, offset, want.data() + size_t(r) * n);
    }
    const DualRows got = dual_rows_as_staged(x, ldx, w, offset, eps, rows, n, tag);
    Vec norm(count);
    for (size_t i = 0; i < count; ++i)
      norm[i] = from_bf16(got.parts[i]) + from_bf16(got.parts[count + i]) + from_bf16(got.parts[2 * count + i]);
    expect("dual-layout RMSNorm against float64" + tag, norm, want, 1e-5);
    // A different RMS sum order can land on opposite sides of a Q8 tie.  Check Q8 on the represented normalized
    // floats in that case; the exact-inverse row checks the entire producer directly against the float64 reference.
    const bool ref_q8 = got.q8 == reference_round_q8(rows == 1 ? want : norm, n);
    std::printf("  %-4s dual-layout RMSNorm: round_q8 reference%s\n", ref_q8 ? "ok" : "FAIL", tag.c_str());
    g_fail += !ref_q8;
  }

  // Groups the float64 reference says nothing of, held to the staging kernels' bytes alone.  inv = 1/2 exactly, so
  // a gain g gives the value g / 2 with the sign of x.
  {
    const int rows = 3, n = 2304;
    seed("rmsnorm_q8_split odd groups");
    Vec x = randv(size_t(rows) * n), w = randv(n, 0.3);
    for (double& v : x) v = std::copysign(1.0, v);
    for (double& v : w) v = float(v);
    const double least = std::ldexp(1.0, -149), nan = std::numeric_limits<double>::quiet_NaN();
    // 160 times the least subnormal alone in its group: the scale rounds to the least subnormal and v / dg == 160,
    // which q8_of clamps to [-127, 127] in both put_q8 and blocks_stage before summing and storing int8_t.
    std::fill_n(w.begin(), 32, 0.0);
    w[3] = 320 * least;
    for (int i = 32; i < 64; ++i) w[i] = (2 * i + 1) * least;  // every value subnormal
    w[64 + 5] = std::numeric_limits<double>::infinity();       // an infinite scale: no integers
    w[96 + 7] = nan;                                           // one NaN among finite values
    std::fill_n(w.begin() + 128, 32, nan);                     // nothing but NaN
    dual_rows_as_staged(x, n, w, 0.f, 3.f, rows, n, " (subnormal, infinite and NaN groups" + layout + ")");
  }

  // The product x inv (offset + w) is rounded to float32 before its three parts are taken, as the generic layer
  // stores it before it splits it.  Here inv = 1 and the product is 1 + 3 2^-23 + 2^-45: float32 drops the last
  // term, so the parts are 1, 3 2^-23 and +0; a first subtraction fused with the product would keep the term and
  // leave 2^-45 in the low part.
  {
    const int n = 32;
    seed("rmsnorm_q8_split rounded product");
    Vec x(n, 0.0), w = randv(n, 0.3);
    for (double& v : w) v = float(v);
    x[0] = 1.0 + std::ldexp(1.0, -23);
    w[0] = 1.0 + std::ldexp(1.0, -22);
    const DualRows got =
        dual_rows_as_staged(x, n, w, 0.f, 31.f / 32.f, 1, n, " (a product float32 rounds" + layout + ")");
    const double three = 3 * std::ldexp(1.0, -23);
    if (got.generic[0] == 1.0 + three) {
      const bool rounded = from_bf16(got.parts[0]) == 1.0 && from_bf16(got.parts[n]) == three && got.parts[2 * n] == 0;
      std::printf("  %-4s dual-layout RMSNorm: the parts of the rounded product\n", rounded ? "ok" : "FAIL");
      g_fail += !rounded;
    } else {
      std::printf("  ok   dual-layout RMSNorm: this GPU's 1 / sqrt(1) is not 1, the product no witness\n");
    }
  }
}
}  // namespace

void test_rmsnorm() {
  std::printf("rmsnorm\n");
  seed("rmsnorm");
  const int rows = 5, n = 2560;
  Vec x = randv(size_t(rows) * n), w = randv(n, 0.3);
  for (double off : {0.0, 1.0}) {
    Vec want(x.size());
    for (int r = 0; r < rows; ++r) ops::rmsnorm(&x[size_t(r) * n], w.data(), n, 1e-6, off, &want[size_t(r) * n]);
    float *dx = up(x), *dw = up(w), *dy = dev<float>(x.size());
    rmsnorm(dx, n, dw, float(off), 1e-6f, dy, n, rows, n, 0);
    expect("offset " + std::to_string(int(off)), down(dy, x.size()), want, 1e-5);
  }
  {  // bf16 rows (a prefill pass's bf16 residual), 1 and 40 rows: the float32 kernels' bits on the same values
    Vec xb = x;
    round_bf16(xb);
    float *dw = up(w), *dxf = up(xb), *y1 = dev<float>(xb.size()), *y2 = dev<float>(xb.size());
    bf16* dxb = up_bf16(xb);
    for (int r : {1, rows}) {
      rmsnorm(dxf, n, dw, 1.f, 1e-6f, y1, n, r, n, 0);
      rmsnorm(dxb, n, dw, 1.f, 1e-6f, y2, n, r, n, 0);
      expect("bf16 rows (" + std::to_string(r) + "): the float32 rows' bits", down(y2, size_t(r) * n),
             down(y1, size_t(r) * n), 0);
    }
  }
  {  // rmsnorm_rows: rows picked from x in any order (one twice), each rmsnorm's bits of that row
    const int at[6] = {3, 0, 4, 4, 1, 2};
    float *dx = up(x), *dw = up(w), *y_all = dev<float>(x.size()), *y_at = dev<float>(size_t(6) * (n + 3));
    rmsnorm(dx, n, dw, 1.f, 1e-6f, y_all, n, rows, n, 0);
    rmsnorm_rows(dx, n, at, dw, 1.f, 1e-6f, y_at, n + 3, 6, n, 0);
    const Vec all = down(y_all, x.size()), picked = down(y_at, size_t(6) * (n + 3));
    Vec got(size_t(6) * n), want(size_t(6) * n);
    for (int r = 0; r < 6; ++r) {
      std::copy_n(&picked[size_t(r) * (n + 3)], n, &got[size_t(r) * n]);
      std::copy_n(&all[size_t(at[r]) * n], n, &want[size_t(r) * n]);
    }
    expect("rmsnorm_rows (6 picked rows): rmsnorm's bits", got, want, 0);
    // as many rows as a launch takes (a group's: kDraftGroupRows), and one more refused
    int most[kDraftGroupRows + 1];
    for (int r = 0; r <= kDraftGroupRows; ++r) most[r] = (3 * r + 1) % rows;
    float* y_most = dev<float>(size_t(kDraftGroupRows) * n);
    rmsnorm_rows(dx, n, most, dw, 1.f, 1e-6f, y_most, n, kDraftGroupRows, n, 0);
    const Vec full = down(y_most, size_t(kDraftGroupRows) * n);
    Vec want_full(full.size());
    for (int r = 0; r < kDraftGroupRows; ++r) std::copy_n(&all[size_t(most[r]) * n], n, &want_full[size_t(r) * n]);
    expect("rmsnorm_rows (" + std::to_string(kDraftGroupRows) + " picked rows): rmsnorm's bits", full, want_full, 0);
    bool refused = false;
    try {
      rmsnorm_rows(dx, n, most, dw, 1.f, 1e-6f, y_most, n, kDraftGroupRows + 1, n, 0);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    std::printf("  %-4s %-48s\n", refused ? "ok" : "FAIL", "rmsnorm_rows: a row past a launch's refused");
    g_fail += !refused;
    for (float* p : {dx, dw, y_all, y_at, y_most}) CK(cudaFree(p));
  }
  {  // in place (EAGLE-4's taps): 16 rows of 128 tiles, which a spread launch would norm as 2,048 blocks, each
     // reading its whole row while others of the row store; the bits of the rows normed apart
    seed("rmsnorm in place");
    const int in_rows = 16, in_n = 128 * 512;
    const Vec xi = randv(size_t(in_rows) * in_n), wi = randv(in_n, 0.3);
    float *dw = up(wi), *dx = up(xi), *din = up(xi), *dy = dev<float>(xi.size());
    rmsnorm(dx, in_n, dw, 1.f, 1e-6f, dy, in_n, in_rows, in_n, 0);
    rmsnorm(din, in_n, dw, 1.f, 1e-6f, din, in_n, in_rows, in_n, 0);
    expect("in place (16 rows): the rows' bits", down(din, xi.size()), down(dy, xi.size()), 0);
    for (float* p : {dw, dx, din, dy}) CK(cudaFree(p));
  }
  both_layouts(16, 5408, test_rmsnorm_q8_split);

  // Vectorized (128-thread float4) vs scalar (512-thread) and spread (R <= 16) vs block (R > 16) bit-identity across
  // H in {4096, 5120, 6656, 8192, 8704} plus odd/non-multiple-of-4 widths {257, 4098, 6658}, partial Q8 tail stripes
  // {32, 2080, 5408, 8224}, bf16 inputs, and hi_only=true NVFP4 single-plane staging.
  for (const int H : {4096, 5120, 6656, 8192, 8704, 257, 4098, 6658}) {
    seed("rmsnorm_widths", H);
    const int R_wide = 37, R_round = 16;
    Vec vx = randv(size_t(R_wide) * H), vw = randv(H, 0.3);
    for (double& v : vx) v = float(v);
    for (double& v : vw) v = float(v);
    float *dx = up(vx), *dw = up(vw);
    float *y1 = dev<float>(size_t(H)), *y16 = dev<float>(size_t(R_round) * H), *y37 = dev<float>(size_t(R_wide) * H);
    rmsnorm(dx, H, dw, 1.f, 1e-6f, y1, H, 1, H, 0);
    rmsnorm(dx, H, dw, 1.f, 1e-6f, y16, H, R_round, H, 0);
    rmsnorm(dx, H, dw, 1.f, 1e-6f, y37, H, R_wide, H, 0);
    const Vec g1 = down(y1, size_t(H)), g16 = down(y16, size_t(R_round) * H), g37 = down(y37, size_t(R_wide) * H);
    Vec want1(static_cast<size_t>(H));
    ops::rmsnorm(vx.data(), vw.data(), H, 1e-6, 1.0, want1.data());
    const std::string tag = " (H=" + std::to_string(H) + ")";
    expect("rmsnorm vs float64" + tag, g1, want1, 1e-5);
    expect("rmsnorm R=16 row0 == R=1" + tag, Vec(g16.begin(), g16.begin() + H), g1, 0);
    expect("rmsnorm R=37 == R=16 (block == spread)" + tag, Vec(g37.begin(), g37.begin() + size_t(R_round) * H), g16, 0);
    float* din = up(vx);  // every form of k_rmsnorm (float4 with either cache, scalar) on rows normed in place
    rmsnorm(din, H, dw, 1.f, 1e-6f, din, H, R_round, H, 0);
    expect("rmsnorm in place == apart" + tag, down(din, size_t(R_round) * H), g16, 0);
    // bf16 rows match float32 rows on the same values (covers load_norm_vec4<bf16> and scalar fallback).
    Vec vxb(vx.begin(), vx.begin() + size_t(R_wide) * H);
    round_bf16(vxb);
    float *dxf = up(vxb), *yb_ref = dev<float>(vxb.size()), *yb_got = dev<float>(vxb.size());
    bf16* dxb = up_bf16(vxb);
    rmsnorm(dxf, H, dw, 0.f, 1e-6f, yb_ref, H, R_wide, H, 0);
    rmsnorm(dxb, H, dw, 0.f, 1e-6f, yb_got, H, R_wide, H, 0);
    expect("rmsnorm bf16 == f32" + tag, down(yb_got, vxb.size()), down(yb_ref, vxb.size()), 0);
    if (H == 4096 || H == 6656) {
      const size_t sb = scratch_bytes(16, H, false, false);
      auto* sm = dev<uint8_t>(sb);
      const Scratch sc = scratch_in(sm, sb, 16, H, false, false);
      Launch Ls = TL;
      Ls.scratch = &sc;
      for (const int R : {1, 16}) {
        const size_t cnt = size_t(R) * H;
        rmsnorm_split(dx, H, dw, 1.f, 1e-6f, R, H, Ls, false, nullptr, /*hi_only=*/false);
        std::vector<uint16_t> ref_hi(cnt), got_hi(cnt), got_mid(cnt), got_lo(cnt);
        CK(cuda_copy(ref_hi.data(), sc.plane(0, R, H, "ref"), cnt * 2, cudaMemcpyDeviceToHost));
        for (int p = 0; p < 3; ++p) CK(cudaMemset(sc.plane(p, R, H, "clr"), 0xA5, cnt * 2));
        rmsnorm_split(dx, H, dw, 1.f, 1e-6f, R, H, Ls, false, nullptr, /*hi_only=*/true);
        CK(cuda_copy(got_hi.data(), sc.plane(0, R, H, "got"), cnt * 2, cudaMemcpyDeviceToHost));
        CK(cuda_copy(got_mid.data(), sc.plane(1, R, H, "got"), cnt * 2, cudaMemcpyDeviceToHost));
        CK(cuda_copy(got_lo.data(), sc.plane(2, R, H, "got"), cnt * 2, cudaMemcpyDeviceToHost));
        const bool ok = got_hi == ref_hi &&
                        std::all_of(got_mid.begin(), got_mid.end(), [](uint16_t v) { return v == 0xA5A5u; }) &&
                        std::all_of(got_lo.begin(), got_lo.end(), [](uint16_t v) { return v == 0xA5A5u; });
        std::printf("  %-4s rmsnorm_split hi_only (H=%d, R=%d)\n", ok ? "ok" : "FAIL", H, R);
        g_fail += !ok;
      }
      CK(cudaFree(sm));
    }
    for (void* p : {static_cast<void*>(dx), static_cast<void*>(dw), static_cast<void*>(y1), static_cast<void*>(y16),
                    static_cast<void*>(y37), static_cast<void*>(din), static_cast<void*>(dxf),
                    static_cast<void*>(yb_ref), static_cast<void*>(yb_got), static_cast<void*>(dxb)})
      CK(cudaFree(p));
  }

  // Partial Q8 tail stripes (H % 512 != 0 and H > 8192): verifies warp-safe put_q8_quad_norm across R in {1, 16, 37}.
  for (const int H : {32, 2080, 5408, 8224}) {
    for (const int R : {1, 16, 37}) {
      seed("rmsnorm_q8_partial", H, R);
      Vec vx = randv(size_t(R) * H), vw = randv(H, 0.3);
      for (double& v : vx) v = float(v);
      for (double& v : vw) v = float(v);
      float *dx = up(vx), *dw = up(vw), *dh = dev<float>(vx.size());
      const size_t sb = scratch_bytes(std::max(R, 16), H, false, false);
      auto* sm = dev<uint8_t>(sb);
      const Scratch sc = scratch_in(sm, sb, std::max(R, 16), H, false, false);
      Launch Ls = TL;
      Ls.scratch = &sc;
      poison_q8(sc, vx.size());
      rmsnorm_split(dx, H, dw, 1.f, 1e-6f, R, H, Ls, true);
      const Q8Rows got = q8_rows_of(sc, 0, R, H, R <= 16);
      rmsnorm(dx, H, dw, 1.f, 1e-6f, dh, H, R, H, 0);
      poison_q8(sc, vx.size());
      blocks_stage(dh, H, H, R, Ls, true);
      const Q8Rows ref = q8_rows_of(sc, 0, R, H, R <= 16);
      const bool ok = (got == ref);
      std::printf("  %-4s rmsnorm_split q8 partial stripe == blocks_stage (H=%d, R=%d)\n", ok ? "ok" : "FAIL", H, R);
      g_fail += !ok;
      for (void* p : {static_cast<void*>(dx), static_cast<void*>(dw), static_cast<void*>(dh), static_cast<void*>(sm)})
        CK(cudaFree(p));
    }
  }

  // Active PDL Rule 5 verification (write_late -> rmsnorm_split / rmsnorm_q8_split) at Muse Glimmer 1.5 H = 6656:
  // fails immediately if x is read ahead of pdl_wait() across k_rmsnorm_q8<None/Split, 4/1>, k_rmsnorm_spread<4/1>,
  // and k_rmsnorm<float/bf16, Q8, 4>.
  expect_dependents_start_early();
  {
    constexpr int H = 6656, kMaxR = 17;
    seed("rmsnorm_split_pdl", H, kMaxR);
    Vec vx = randv(size_t(kMaxR) * H), vw = randv(static_cast<size_t>(H), 0.3);
    for (double& v : vx) v = float(v);
    for (double& v : vw) v = float(v);
    Vec vxb = vx;
    round_bf16(vxb);

    float *dx_src = up(vx), *dx_live = dev<float>(vx.size()), *dw = up(vw);
    bf16 *dxb_src = up_bf16(vxb), *dxb_live = dev<bf16>(vxb.size());
    const size_t sb = scratch_bytes(kMaxR, H, false, false);
    auto* sm = dev<uint8_t>(sb);
    const Scratch sc = scratch_in(sm, sb, kMaxR, H, false, false);

    KernelOptions ko_plain = opts(TL), ko_pdl = opts(TL);
    ko_plain.pdl = false;
    ko_pdl.pdl = true;
    cudaStream_t lst = late_stream();
    Launch L_plain = TL, L_late = TL;
    L_plain.scratch = &sc;
    L_plain.opt = &ko_plain;
    L_late.st = lst;
    L_late.scratch = &sc;
    L_late.opt = &ko_pdl;

    auto clear_q8 = [&](int R) {
      const size_t cnt = size_t(R) * H;
      CK(cudaMemset(sc.q8, 0x5A, cnt));
      CK(cudaMemset(sc.q8_scale, 0x5A, (cnt / 32) * sizeof(float)));
      if (R <= 16) CK(cudaMemset(sc.q8_sums, 0x5A, (cnt / 16) * sizeof(float)));
    };
    auto copy_planes = [&](int R) {
      CK(cudaDeviceSynchronize());
      const size_t cnt = size_t(R) * H;
      std::vector<uint16_t> out(3 * cnt);
      for (int p = 0; p < 3; ++p)
        CK(cuda_copy(out.data() + p * cnt, sc.plane(p, R, H, "pdl"), cnt * sizeof(uint16_t), cudaMemcpyDeviceToHost));
      return out;
    };
    auto clear_planes = [&](int R) {
      const size_t cnt = size_t(R) * H;
      for (int p = 0; p < 3; ++p) CK(cudaMemset(sc.plane(p, R, H, "clr"), 0x5A, cnt * sizeof(uint16_t)));
    };

    bool ok_pdl = true;
    for (const int R : {1, 8, 17}) {
      const size_t cnt = size_t(R) * H;
      const LateSpan span{dx_live, dx_src, cnt * sizeof(float)};

      // 1) rmsnorm_split(..., q8=true): k_rmsnorm_q8<None, 4> (R=1,8) and k_rmsnorm<float, Q8, 4> (R=17)
      clear_q8(R);
      rmsnorm_split(dx_src, H, dw, 1.f, 1e-6f, R, H, L_plain, true);
      const Q8Rows want_q8 = q8_rows_of(sc, 0, R, H, R <= 16);
      clear_q8(R);
      write_late(&span, 1, lst);
      rmsnorm_split(dx_live, H, dw, 1.f, 1e-6f, R, H, L_late, true);
      if (!(q8_rows_of(sc, 0, R, H, R <= 16) == want_q8)) {
        ok_pdl = false;
        std::printf("  FAIL write_late -> rmsnorm_split(q8=true) (H=%d R=%d)\n", H, R);
      }

      if (R <= 16) {
        // 2) rmsnorm_split(..., q8=false, Split3 & hi_only): k_rmsnorm_spread<4>
        for (const bool hi_only : {false, true}) {
          clear_planes(R);
          rmsnorm_split(dx_src, H, dw, 0.f, 1e-6f, R, H, L_plain, false, nullptr, hi_only);
          const auto want_p = copy_planes(R);
          clear_planes(R);
          write_late(&span, 1, lst);
          rmsnorm_split(dx_live, H, dw, 0.f, 1e-6f, R, H, L_late, false, nullptr, hi_only);
          if (copy_planes(R) != want_p) {
            ok_pdl = false;
            std::printf("  FAIL write_late -> rmsnorm_split(q8=false, hi_only=%d) (H=%d R=%d)\n", int(hi_only), H, R);
          }
        }

        // 3) rmsnorm_q8_split: k_rmsnorm_q8<Split, 4>
        clear_q8(R);
        clear_planes(R);
        rmsnorm_q8_split(dx_src, H, dw, 1.f, 1e-6f, R, H, L_plain);
        const Q8Rows want_dq8 = q8_rows_of(sc, 0, R, H, true);
        const auto want_dp = copy_planes(R);
        clear_q8(R);
        clear_planes(R);
        write_late(&span, 1, lst);
        rmsnorm_q8_split(dx_live, H, dw, 1.f, 1e-6f, R, H, L_late);
        if (!(q8_rows_of(sc, 0, R, H, true) == want_dq8) || copy_planes(R) != want_dp) {
          ok_pdl = false;
          std::printf("  FAIL write_late -> rmsnorm_q8_split (H=%d R=%d)\n", H, R);
        }
      }
    }

    // 4) Unaligned scalar fallbacks at H=6656, R=8 (k_rmsnorm_q8<None, 1> and k_rmsnorm_spread<1>)
    {
      constexpr int R = 8;
      const int ldx_u = H + 3;
      Vec xu(size_t(R) * ldx_u + 1, 0.0), wu(static_cast<size_t>(H) + 1, 0.0);
      for (int r = 0; r < R; ++r) std::copy_n(&vx[size_t(r) * H], H, &xu[1 + size_t(r) * ldx_u]);
      std::copy_n(vw.data(), H, &wu[1]);
      float *dxu_s = up(xu), *dxu_l = dev<float>(xu.size()), *dwu = up(wu);
      const LateSpan spu{dxu_l + 1, dxu_s + 1, size_t(R) * ldx_u * sizeof(float)};

      clear_q8(R);
      rmsnorm_split(dxu_s + 1, ldx_u, dwu + 1, 1.f, 1e-6f, R, H, L_plain, true);
      const Q8Rows want_uq8 = q8_rows_of(sc, 0, R, H, true);
      clear_q8(R);
      write_late(&spu, 1, lst);
      rmsnorm_split(dxu_l + 1, ldx_u, dwu + 1, 1.f, 1e-6f, R, H, L_late, true);
      if (!(q8_rows_of(sc, 0, R, H, true) == want_uq8)) {
        ok_pdl = false;
        std::printf("  FAIL write_late -> rmsnorm_split(q8=true) unaligned VEC=1 (H=%d R=%d)\n", H, R);
      }

      clear_planes(R);
      rmsnorm_split(dxu_s + 1, ldx_u, dwu + 1, 1.f, 1e-6f, R, H, L_plain, false);
      const auto want_up = copy_planes(R);
      clear_planes(R);
      write_late(&spu, 1, lst);
      rmsnorm_split(dxu_l + 1, ldx_u, dwu + 1, 1.f, 1e-6f, R, H, L_late, false);
      if (copy_planes(R) != want_up) {
        ok_pdl = false;
        std::printf("  FAIL write_late -> rmsnorm_split(q8=false) unaligned VEC=1 (H=%d R=%d)\n", H, R);
      }
      for (void* p : {static_cast<void*>(dxu_s), static_cast<void*>(dxu_l), static_cast<void*>(dwu)}) CK(cudaFree(p));
    }

    // 5) bf16 prefill rmsnorm_split(..., q8=true) at H=6656, R=17 (k_rmsnorm<bf16, Q8, 4>)
    {
      clear_q8(kMaxR);
      rmsnorm_split(dxb_src, H, dw, 1.f, 1e-6f, kMaxR, H, L_plain, true);
      const Q8Rows want_bq8 = q8_rows_of(sc, 0, kMaxR, H, false);
      clear_q8(kMaxR);
      const LateSpan spb{dxb_live, dxb_src, vxb.size() * sizeof(bf16)};
      write_late(&spb, 1, lst);
      rmsnorm_split(dxb_live, H, dw, 1.f, 1e-6f, kMaxR, H, L_late, true);
      if (!(q8_rows_of(sc, 0, kMaxR, H, false) == want_bq8)) {
        ok_pdl = false;
        std::printf("  FAIL write_late -> rmsnorm_split(bf16, q8=true) (H=%d R=%d)\n", H, kMaxR);
      }
    }

    std::printf("  %-4s rmsnorm_split / rmsnorm_q8_split PDL write_late 0-ULP (H=%d)\n", ok_pdl ? "ok" : "FAIL", H);
    g_fail += !ok_pdl;
    for (void* p : {static_cast<void*>(dx_src), static_cast<void*>(dx_live), static_cast<void*>(dw),
                    static_cast<void*>(dxb_src), static_cast<void*>(dxb_live), static_cast<void*>(sm)})
      CK(cudaFree(p));
  }
}

// rmsnorm_q8_inputs: every input's rows in 8 bits, one input after the other in the scratch, are the integers,
// scales and half-group sums rmsnorm_split leaves of that input alone, and those blocks_stage makes of rmsnorm's
// float32 rows (which are float64's within tolerance, and whose rounding is ops::round_q8's); for one to three
// inputs of 1, 5 and 16 rows, each input its own rows (their stride past n), norm weights, offset and epsilon; a
// row's bits whatever rows and inputs run with it.  A wide round's 17, 33 and 48 rows: an input's rows staged at
// once (rmsnorm_split) are its rows staged 16 at a time, and the three inputs' rows a part of the rows a launch
// (16 rows a part and the rows a wide launch takes) are each input's own.
void test_rmsnorm_q8_inputs() {
  std::printf("rmsnorm_q8_inputs\n");
  constexpr int kInputs = kRoundGroupInputs, R = 16;
  const int n = 2304;  // ends in a short span of Q8 groups
  const int ldx[kInputs] = {n, n + 7, n + 32};
  const float offset[kInputs] = {0.f, 1.f, 0.5f}, eps[kInputs] = {1e-6f, 1e-5f, 3.f};
  seed("rmsnorm_q8_inputs");
  Vec x[kInputs], w[kInputs];
  float *dx[kInputs], *dw[kInputs];
  for (int g = 0; g < kInputs; ++g) {
    x[g] = randv(size_t(R) * ldx[g]), w[g] = randv(n, 0.3);
    for (double& v : x[g]) v = float(v);
    for (double& v : w[g]) v = float(v);
    std::fill_n(w[g].begin(), 32, -double(offset[g]));  // a group of zeros
    dx[g] = up(x[g]), dw[g] = up(w[g]);
  }
  float* h = dev<float>(size_t(R) * n);
  const Scratch& sc = *TL.scratch;
  Q8Rows of_16[kInputs];  // each input's 16 rows, staged alone
  for (int rows : {16, 1, 5}) {
    Q8Rows alone[kInputs];
    bool as_staged = true, as_reference = true, rows_of_16 = true;
    for (int g = 0; g < kInputs; ++g) {
      poison_q8(sc, size_t(rows) * n);
      rmsnorm_split(dx[g], ldx[g], dw[g], offset[g], eps[g], rows, n, TL, true);
      alone[g] = q8_rows_of(sc, 0, rows, n, true);
      if (rows == 16) of_16[g] = alone[g];
      rows_of_16 = rows_of_16 && std::equal(alone[g].q.begin(), alone[g].q.end(), of_16[g].q.begin()) &&
                   std::memcmp(alone[g].d.data(), of_16[g].d.data(), alone[g].d.size() * 4) == 0 &&
                   std::memcmp(alone[g].sums.data(), of_16[g].sums.data(), alone[g].sums.size() * 4) == 0;
      rmsnorm(dx[g], ldx[g], dw[g], offset[g], eps[g], h, n, rows, n, TL.st);
      const Vec norm = down(h, size_t(rows) * n);
      poison_q8(sc, size_t(rows) * n);
      blocks_stage(h, n, n, rows, TL, true);
      as_staged = as_staged && alone[g] == q8_rows_of(sc, 0, rows, n, true);
      as_reference = as_reference && alone[g] == reference_round_q8(norm, n);
      if (rows == 16) {
        Vec want(size_t(rows) * n);
        for (int r = 0; r < rows; ++r)
          ops::rmsnorm(x[g].data() + size_t(r) * ldx[g], w[g].data(), n, eps[g], offset[g],
                       want.data() + size_t(r) * n);
        expect("input " + std::to_string(g) + "'s float32 rows against float64", norm, want, 1e-5);
      }
    }
    const std::string tag = " (" + std::to_string(rows) + " rows)";
    std::printf("  %-4s an input alone: the 8-bit rows of rmsnorm then blocks_stage%s\n", as_staged ? "ok" : "FAIL",
                tag.c_str());
    std::printf("  %-4s an input alone: ops::round_q8 of rmsnorm's float32 rows%s\n", as_reference ? "ok" : "FAIL",
                tag.c_str());
    std::printf("  %-4s an input alone: the first rows of its 16%s\n", rows_of_16 ? "ok" : "FAIL", tag.c_str());
    g_fail += !as_staged + !as_reference + !rows_of_16;
    for (int inputs = 1; inputs <= kInputs; ++inputs) {
      NormRows in[kInputs];
      for (int g = 0; g < inputs; ++g) in[g] = NormRows{dx[g], ldx[g], dw[g], offset[g], eps[g]};
      poison_q8(sc, size_t(inputs) * rows * n);
      rmsnorm_q8_inputs(in, inputs, rows, n, TL);
      CK(cudaGetLastError());
      bool same = true;
      for (int g = 0; g < inputs; ++g) same = same && q8_rows_of(sc, size_t(g) * rows, rows, n, true) == alone[g];
      std::printf("  %-4s %d inputs of %d rows: each input's rows those of the input alone\n", same ? "ok" : "FAIL",
                  inputs, rows);
      g_fail += !same;
    }
  }
  // A wide round's rows (Launch::round_rows): an input's rows staged at once are its rows staged 16 at a time, and
  // the inputs' rows a part of the rows a launch (round_parts: the option's rows a part, each part's inputs one
  // after the other) are each input's own, with the option at 16 and at the rows a wide launch takes.
  {
    constexpr int kWide = 48;
    Vec xw[kInputs];
    float* dxw[kInputs];
    for (int g = 0; g < kInputs; ++g) {
      xw[g] = randv(size_t(kWide) * ldx[g]);
      dxw[g] = up(xw[g]);
    }
    ScratchRoom room;
    room.round_q8 = size_t(kInputs) * kWide * n;
    const size_t bytes = scratch_bytes(16, n, true, false, true, true, kPlanesStaged, room);
    unsigned char* mem = dev<unsigned char>(bytes);
    const Scratch wide = scratch_carve(mem, bytes, 16, n, true, false, true, true, kPlanesStaged, room);
    for (int rows : {17, 33, kWide}) {
      Q8Rows alone[kInputs];
      bool at_once = true;
      for (int g = 0; g < kInputs; ++g) {
        Launch L16 = TL;  // 16 rows a launch, each on its own rows of the scratch
        poison_q8(wide, room.round_q8);
        for (int r0 = 0; r0 < rows; r0 += 16) {
          const Scratch from = round_rows_from(wide, size_t(r0), n);
          L16.scratch = &from;
          rmsnorm_split(dxw[g] + size_t(r0) * ldx[g], ldx[g], dw[g], offset[g], eps[g], std::min(16, rows - r0), n,
                        L16, true);
        }
        alone[g] = q8_rows_of(wide, 0, rows, n, true);
        Launch LW = TL;
        LW.scratch = &wide;
        LW.round_rows = true;
        poison_q8(wide, room.round_q8);
        rmsnorm_split(dxw[g], ldx[g], dw[g], offset[g], eps[g], rows, n, LW, true);
        at_once = at_once && q8_rows_of(wide, 0, rows, n, true) == alone[g];
      }
      std::printf("  %-4s a wide round's %d rows of an input at once: its rows 16 at a time\n",
                  at_once ? "ok" : "FAIL", rows);
      g_fail += !at_once;
      for (int take : {16, kRoundWideRows}) {
        KernelOptions o = opts(TL);
        o.round_wide = take;
        Launch LW = TL;
        LW.opt = &o;
        LW.scratch = &wide;
        LW.round_rows = true;
        RoundPart parts[kRoundParts16];
        const int n_parts = round_parts(rows, LW, parts);
        NormRows in[kInputs];
        for (int g = 0; g < kInputs; ++g) in[g] = NormRows{dxw[g], ldx[g], dw[g], offset[g], eps[g]};
        poison_q8(wide, room.round_q8);
        rmsnorm_q8_inputs(in, kInputs, rows, n, LW);
        CK(cudaGetLastError());
        bool same = true;
        for (int p = 0; p < n_parts; ++p)
          for (int g = 0; g < kInputs; ++g) {
            const Q8Rows got =
                q8_rows_of(wide, size_t(kInputs * parts[p].row0 + g * parts[p].rows), parts[p].rows, n, true);
            const size_t at = size_t(parts[p].row0) * n, count = size_t(parts[p].rows) * n;
            same = same && std::equal(got.q.begin(), got.q.end(), alone[g].q.begin() + ptrdiff_t(at)) &&
                   std::memcmp(got.d.data(), alone[g].d.data() + at / 32, count / 32 * 4) == 0 &&
                   std::memcmp(got.sums.data(), alone[g].sums.data() + at / 16, count / 16 * 4) == 0;
          }
        std::printf("  %-4s %d inputs of a wide round's %d rows, %d rows a part (parts: %d): each part's rows of an "
                    "input those of the input alone\n", same ? "ok" : "FAIL", kInputs, rows, take, n_parts);
        g_fail += !same;
      }
    }
    for (int g = 0; g < kInputs; ++g) CK(cudaFree(dxw[g]));
    CK(cudaFree(mem));
  }
  // Active PDL Rule 5 verification (write_late -> rmsnorm_q8_inputs) on both VEC=4 (aligned) and VEC=1 (unaligned).
  expect_dependents_start_early();
  {
    seed("rmsnorm_q8_inputs_pdl");
    constexpr int rows = 8;
    KernelOptions ko_plain = opts(TL), ko_pdl = opts(TL);
    ko_plain.pdl = false;
    ko_pdl.pdl = true;
    cudaStream_t lst = late_stream();
    ScratchRoom room;
    room.round_q8 = size_t(kInputs) * rows * n;
    const size_t bytes = scratch_bytes(16, n, false, false, true, true, kPlanesStaged, room);
    unsigned char* mem = dev<unsigned char>(bytes);
    const Scratch sc_pdl = scratch_carve(mem, bytes, 16, n, false, false, true, true, kPlanesStaged, room);
    Launch L_plain = TL, L_late = TL;
    L_plain.scratch = &sc_pdl;
    L_plain.opt = &ko_plain;
    L_late.st = lst;
    L_late.scratch = &sc_pdl;
    L_late.opt = &ko_pdl;

    bool ok_pdl = true;
    for (const bool aligned : {true, false}) {
      const int ld_case[kInputs] = {aligned ? n : ldx[0], aligned ? n : ldx[1], aligned ? n : ldx[2]};
      float* d_live[kInputs];
      LateSpan spans[kInputs];
      NormRows in_ref[kInputs], in_live[kInputs];
      for (int g = 0; g < kInputs; ++g) {
        const size_t cnt = size_t(rows) * ld_case[g];
        d_live[g] = dev<float>(cnt);
        spans[g] = {d_live[g], dx[g], cnt * sizeof(float)};
        in_ref[g] = NormRows{dx[g], ld_case[g], dw[g], offset[g], eps[g]};
        in_live[g] = NormRows{d_live[g], ld_case[g], dw[g], offset[g], eps[g]};
      }
      poison_q8(sc_pdl, room.round_q8);
      rmsnorm_q8_inputs(in_ref, kInputs, rows, n, L_plain);
      Q8Rows want[kInputs];
      for (int g = 0; g < kInputs; ++g) want[g] = q8_rows_of(sc_pdl, size_t(g) * rows, rows, n, true);

      poison_q8(sc_pdl, room.round_q8);
      write_late(spans, kInputs, lst);
      rmsnorm_q8_inputs(in_live, kInputs, rows, n, L_late);
      for (int g = 0; g < kInputs; ++g)
        ok_pdl = ok_pdl && (q8_rows_of(sc_pdl, size_t(g) * rows, rows, n, true) == want[g]);
      for (int g = 0; g < kInputs; ++g) CK(cudaFree(d_live[g]));
    }
    std::printf("  %-4s rmsnorm_q8_inputs PDL write_late 0-ULP (VEC=4 and VEC=1)\n", ok_pdl ? "ok" : "FAIL");
    g_fail += !ok_pdl;
    CK(cudaFree(mem));
  }
  for (int g = 0; g < kInputs; ++g) {
    CK(cudaFree(dx[g]));
    CK(cudaFree(dw[g]));
  }
  CK(cudaFree(h));
}

// round_rows_bf16: each value of the rows, in place, ops::round_bf16's (nearest even, ties and signed zeros
// included); the columns past n untouched.
void test_round_rows_bf16() {
  std::printf("round_rows_bf16\n");
  seed("round_rows_bf16");
  const int rows = 7, n = 2049, ld = n + 3;
  Vec x = randv(size_t(rows) * ld, 50.0);
  for (double& v : x) v = float(v);
  const double ties[] = {1.0 + 1.0 / 256, 1.0 + 3.0 / 256, -(1.0 + 1.0 / 256), 0.0, -0.0, 3e38, 1e-40};
  for (size_t i = 0; i < std::size(ties); ++i) x[i] = float(ties[i]);
  Vec want = x;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < n; ++c) want[size_t(r) * ld + c] = ops::round_bf16(x[size_t(r) * ld + c]);
  float* dx = up(x);
  round_rows_bf16(dx, ld, n, rows, 0);
  const Vec got = down(dx, x.size());
  bool same = true;
  for (size_t i = 0; i < got.size(); ++i) same &= std::memcmp(&got[i], &want[i], sizeof(double)) == 0;
  std::printf("  %-4s every value ops::round_bf16's, signs and the columns past n kept\n", same ? "ok" : "FAIL");
  g_fail += !same;
  // add_rows_bf16: the float32 sum of the bf16 rows and the products, rounded once
  Vec y = randv(size_t(rows) * ld, 5.0);
  for (double& v : y) v = float(v);
  Vec sum = want;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < n; ++c) {
      const size_t i = size_t(r) * ld + c;
      sum[i] = ops::round_bf16(float(want[i]) + float(y[i]));
    }
  float* dy = up(y);
  add_rows_bf16(dx, ld, dy, ld, n, rows, 0);
  const Vec added = down(dx, x.size());
  bool add_same = true;
  for (size_t i = 0; i < added.size(); ++i) add_same &= std::memcmp(&added[i], &sum[i], sizeof(double)) == 0;
  std::printf("  %-4s add_rows_bf16: each float32 sum rounded once, the columns past n kept\n",
              add_same ? "ok" : "FAIL");
  g_fail += !add_same;
  CK(cudaFree(dx));
  CK(cudaFree(dy));
  // More rows than grid.y holds (65,535): a prompt pass's expert pairs, 13,000 tokens times top_k 6, are 78,000.
  {
    const int many = 70001, nm = 40, ldm = 41;
    const Vec rx = randv(size_t(many) * ldm, 50.0), ry = randv(rx.size(), 5.0);
    std::vector<float> hx(rx.begin(), rx.end()), hy(ry.begin(), ry.end());
    float *mx = dev<float>(hx.size()), *my = dev<float>(hy.size());
    CK(cuda_copy(mx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cuda_copy(my, hy.data(), hy.size() * 4, cudaMemcpyHostToDevice));
    round_rows_bf16(mx, ldm, nm, many, 0);
    add_rows_bf16(mx, ldm, my, ldm, nm, many, 0);
    CK(cudaGetLastError());
    std::vector<float> got_m(hx.size());
    CK(cuda_copy(got_m.data(), mx, got_m.size() * 4, cudaMemcpyDeviceToHost));
    bool many_same = true;
    for (int r = 0; r < many; ++r)
      for (int c = 0; c < ldm; ++c) {
        const size_t i = size_t(r) * ldm + c;
        const float want_m = c < nm ? float(ops::round_bf16(float(ops::round_bf16(hx[i])) + hy[i])) : hx[i];
        many_same &= std::memcmp(&got_m[i], &want_m, 4) == 0;
      }
    std::printf("  %-4s round_rows_bf16 then add_rows_bf16 on %d rows (more than grid.y holds)\n",
                many_same ? "ok" : "FAIL", many);
    g_fail += !many_same;
    CK(cudaFree(mx));
    CK(cudaFree(my));
  }
}

// Rule 2 at the kernel level: a fused producer (writing the next GEMM's input
// already rounded) followed by the GEMM that reads it gives the bits of the
// generic producer and GEMM, for decode rows (split input) and prefill rows
// (bf16 input), with bf16 and NVFP4 weights; both layouts of the planes.
namespace {
void fused_producers(const std::string& layout) {
  seed("fused producers");
  const int H = 256, I = 512, N = 192;
  const GdnDims gd{2, 4, 32, 64, 4};
  const int vd = gd.nv * gd.dv;
  Vec wn = randv(H, 0.3), wg = randv(size_t(N) * H, 1.0 / std::sqrt(H)), wi = randv(size_t(N) * I, 1.0 / std::sqrt(I)),
      wv = randv(size_t(N) * vd, 1.0 / std::sqrt(vd)), gw = randv(gd.dv, 0.3);
  round_bf16(wg);
  round_bf16(wi);
  round_bf16(wv);
  float *dwn = up(wn), *dgw = up(gw);
  bf16 *bg = up_bf16(wg), *bi = up_bf16(wi), *bv = up_bf16(wv);
  struct Fp4 {
    uint8_t *q, *s;
    float* rs;
  };
  auto fp4_of = [&](const bf16* w, int K) {
    Fp4 f{dev<uint8_t>(size_t(N) * K / 2), dev<uint8_t>(size_t(N) * K / 16), dev<float>(N)};
    quantize_nvfp4(w, N, K, f.q, f.s, f.rs, 0);
    return f;
  };
  const Fp4 fg = fp4_of(bg, H), fi = fp4_of(bi, I), fv = fp4_of(bv, vd);
  // GGML block weights whose inputs are 8 bits (Q4_K): the producers write the rows in 8 bits themselves.
  const BlockType& q4k = block_type(FLYX_DT_GGML_Q4_K);
  auto q8_of = [&](int K) {
    BlockMat b = up_blocks(q4k.dtype, random_blocks(q4k, size_t(N) * K / flyx_block_values(q4k.dtype)), N);
    b.q8 = true;
    return b;
  };
  const BlockMat qg = q8_of(H), qi = q8_of(I), qv = q8_of(vd);
  for (int rows : {1, 5, 16, 40}) {
    const std::string tag = " (" + std::to_string(rows) + " rows" + layout + ")";
    float *y1 = dev<float>(size_t(rows) * N), *y2 = dev<float>(size_t(rows) * N);
    auto same = [&](const std::string& what) {
      expect(what + tag, down(y2, size_t(rows) * N), down(y1, size_t(rows) * N), 0);
    };
    {  // rmsnorm -> a projection
      float *x = up(randv(size_t(rows) * H)), *h = dev<float>(size_t(rows) * H);
      rmsnorm(x, H, dwn, 1.f, 1e-6f, h, H, rows, H, 0);
      gemm(h, H, bg, N, H, y1, N, rows, false, TL);
      rmsnorm_split(x, H, dwn, 1.f, 1e-6f, rows, H, TL);
      gemm_presplit(bg, N, H, y2, N, rows, false, TL);
      same("rmsnorm, bf16 GEMM");
      gemm_fp4(h, H, fg.q, fg.s, fg.rs, N, H, y1, N, rows, false, TL);
      rmsnorm_split(x, H, dwn, 1.f, 1e-6f, rows, H, TL);
      gemm_fp4_presplit(fg.q, fg.s, fg.rs, N, H, y2, N, rows, false, TL);
      same("rmsnorm, NVFP4 GEMM");
      blocks_stage(h, H, H, rows, TL, true);
      const Q8Rows staged = q8_rows(rows, H);
      gemm_blocks_staged(qg, H, y1, N, rows, false, TL);
      rmsnorm_split(x, H, dwn, 1.f, 1e-6f, rows, H, TL, true);
      const bool same8 = q8_rows(rows, H) == staged;
      std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL", ("rmsnorm in 8 bits: blocks_stage's rows" + tag).c_str());
      g_fail += !same8;
      gemm_blocks_staged(qg, H, y2, N, rows, false, TL);
      same("rmsnorm in 8 bits, Q4_K GEMM");
    }
    {  // SwiGLU -> the down projection
      float *gu = up(randv(size_t(rows) * 2 * I)), *act = dev<float>(size_t(rows) * I);
      swiglu(gu, 2 * I, I, act, I, rows, 0);
      gemm(act, I, bi, N, I, y1, N, rows, false, TL);
      swiglu_split(gu, 2 * I, I, rows, TL);
      gemm_presplit(bi, N, I, y2, N, rows, false, TL);
      same("SwiGLU, bf16 GEMM");
      gemm_fp4(act, I, fi.q, fi.s, fi.rs, N, I, y1, N, rows, false, TL);
      swiglu_split(gu, 2 * I, I, rows, TL);
      gemm_fp4_presplit(fi.q, fi.s, fi.rs, N, I, y2, N, rows, false, TL);
      same("SwiGLU, NVFP4 GEMM");
      blocks_stage(act, I, I, rows, TL, true);
      const Q8Rows staged = q8_rows(rows, I);
      gemm_blocks_staged(qi, I, y1, N, rows, false, TL);
      swiglu_split(gu, 2 * I, I, rows, TL, true);
      const bool same8 = q8_rows(rows, I) == staged;
      std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL", ("SwiGLU in 8 bits: blocks_stage's rows" + tag).c_str());
      g_fail += !same8;
      gemm_blocks_staged(qi, I, y2, N, rows, false, TL);
      same("SwiGLU in 8 bits, Q4_K GEMM");
    }
    {  // the GDN gated norm -> the out projection
      float *o = up(randv(size_t(rows) * vd)), *z = up(randv(size_t(rows) * vd)), *g = dev<float>(size_t(rows) * vd);
      gdn_gated_norm(o, z, vd, dgw, 1e-6f, g, rows, gd, 0);
      CK(cudaMemset(y2, 0, size_t(rows) * N * 4));
      CK(cudaMemset(y1, 0, size_t(rows) * N * 4));
      gemm(g, vd, bv, N, vd, y1, N, rows, true, TL);
      gdn_gated_norm_split(o, z, vd, dgw, 1e-6f, rows, gd, TL);
      gemm_presplit(bv, N, vd, y2, N, rows, true, TL);
      same("gated norm, bf16 GEMM (accumulate)");
      gemm_fp4(g, vd, fv.q, fv.s, fv.rs, N, vd, y1, N, rows, false, TL);
      gdn_gated_norm_split(o, z, vd, dgw, 1e-6f, rows, gd, TL);
      gemm_fp4_presplit(fv.q, fv.s, fv.rs, N, vd, y2, N, rows, false, TL);
      same("gated norm, NVFP4 GEMM");
      blocks_stage(g, vd, vd, rows, TL, true);
      const Q8Rows staged = q8_rows(rows, vd);
      gemm_blocks_staged(qv, vd, y1, N, rows, false, TL);
      gdn_gated_norm_split(o, z, vd, dgw, 1e-6f, rows, gd, TL, true);
      const bool same8 = q8_rows(rows, vd) == staged;
      std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL", ("gated norm in 8 bits: blocks_stage's rows" + tag).c_str());
      g_fail += !same8;
      gemm_blocks_staged(qv, vd, y2, N, rows, false, TL);
      same("gated norm in 8 bits, Q4_K GEMM");
    }
    if (rows <= 16) {  // attention_split in 8 bits -> out projection (gated and ungated)
      const int nh = 4, nkv = 2, hd = H / nh, ctx = 32;
      const int total = ctx + rows;
      const float sc = 1.f / std::sqrt(float(hd));
      float *dq = up(randv(size_t(rows) * H)), *dg = up(randv(size_t(rows) * H));
      float *act = dev<float>(size_t(rows) * H), *act_also = dev<float>(size_t(rows) * H);
      float *part = dev<float>(attention_partial_floats(rows, nh, hd, kRoundSplits));
      kv16 *dK = up_f16(randv(size_t(total) * nkv * hd)), *dV = up_f16(randv(size_t(total) * nkv * hd));
      DevParams* P = params(ctx);
      for (const bool gated : {false, true}) {
        const float* gate = gated ? dg : nullptr;
        const std::string gt = gated ? "attention_split (gated) in 8 bits" : "attention_split in 8 bits";
        attention_split(dq, dK, dV, nh, nkv, hd, rows, true, 0, sc, P, gate, H, act, H, part, kRoundSplits, TL);
        const Vec act_ref = down(act, size_t(rows) * H);
        blocks_stage(act, H, H, rows, TL, true);
        const Q8Rows staged = q8_rows(rows, H);
        gemm_blocks_staged(qg, H, y1, N, rows, false, TL);
        attention_split(dq, dK, dV, nh, nkv, hd, rows, true, 0, sc, P, gate, H, nullptr, H, part, kRoundSplits, TL, 0, 0,
                        true);
        const bool same8 = q8_rows(rows, H) == staged;
        std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL", (gt + ": blocks_stage's rows" + tag).c_str());
        g_fail += !same8;
        gemm_blocks_staged(qg, H, y2, N, rows, false, TL);
        same(gt + ", Q4_K GEMM");
        // With Out::also != nullptr (adapted attention output-side LoRA): both Q8 bytes and float32 rows match 0 ULP.
        CK(cudaMemset(act_also, 0xA5, size_t(rows) * H * sizeof(float)));
        poison_q8(*TL.scratch, size_t(rows) * H);
        attention_split(dq, dK, dV, nh, nkv, hd, rows, true, 0, sc, P, gate, H, nullptr, H, part, kRoundSplits, TL, 0, 0,
                        true, act_also);
        const bool same8_also = q8_rows(rows, H) == staged;
        std::printf("  %-4s %-48s\n", same8_also ? "ok" : "FAIL",
                    (gt + " + also: blocks_stage's rows" + tag).c_str());
        g_fail += !same8_also;
        expect(gt + " + also: float32 rows" + tag, down(act_also, size_t(rows) * H), act_ref, 0);
        gemm_blocks_staged(qg, H, y2, N, rows, false, TL);
        same(gt + " + also, Q4_K GEMM");
        // Non-Q8 staged split3 + also (BF16/NVFP4 adapted attention): both split3 GEMM and float32 rows match 0 ULP.
        gemm(act, H, bg, N, H, y1, N, rows, false, TL);
        CK(cudaMemset(act_also, 0xA5, size_t(rows) * H * sizeof(float)));
        attention_split(dq, dK, dV, nh, nkv, hd, rows, true, 0, sc, P, gate, H, nullptr, H, part, kRoundSplits, TL, 0, 0,
                        false, act_also);
        expect(gt + " split3 + also: float32 rows" + tag, down(act_also, size_t(rows) * H), act_ref, 0);
        gemm_presplit(bg, N, H, y2, N, rows, false, TL);
        same(gt + " split3 + also, bf16 GEMM");
      }
      for (void* p : std::initializer_list<void*>{dq, dg, act, act_also, part, dK, dV, P}) CK(cudaFree(p));
    }
  }
}

}  // namespace

void test_fused_producers() {
  std::printf("fused producers\n");
  both_layouts(40, 512, fused_producers);
}

// A linear with a low-rank adapter (ABI 43, a V-LoRA: lora_down, then gemm on its product, accumulating): against
// ops::linear and ops::linear_lora in float64 (1..16 rows: the inputs as three bf16 parts, float32's; a prefill pass's:
// bf16 inputs on the tensor cores, which the reference rounds first, u included).  Scale 1 and another.
void test_lora() {
  std::printf("adapters (lora_down)\n");
  const int H = 256, N = 192;
  for (const int r : {64, 16})
    for (const double scale : {1.0, 0.375}) {
      seed("lora", r, int(scale * 1000));
      const std::string tag = " (rank " + std::to_string(r) + ", scale " + std::to_string(scale).substr(0, 5) + ")";
      Vec wn = randv(H, 0.3), w = randv(size_t(N) * H, 1.0 / std::sqrt(H));
      const Vec a = randv(size_t(r) * H, 1.0 / std::sqrt(H)), b = randv(size_t(N) * r, 0.5 / std::sqrt(r));
      for (double& v : wn) v += 1.0;
      std::vector<uint16_t> sw, sa, sb;
      const flyx_tensor_view tw = view_of(w, &sw, N, H), ta = view_of(a, &sa, r, H), tb = view_of(b, &sb, N, r);
      float* dwn = up(wn);
      bf16 *dw = up_bf16(w), *da = up_bf16(a), *db = up_bf16(b);
      for (const int rows : {1, 5, 16, 40}) {
        const std::string rt = tag + ", " + std::to_string(rows) + " rows";
        const Vec x = randv(size_t(rows) * H);
        float *dx = up(x), *h = dev<float>(size_t(rows) * H), *y1 = dev<float>(size_t(rows) * N);
        float* u1 = dev<float>(size_t(rows) * r);
        rmsnorm(dx, H, dwn, 0.f, 1e-6f, h, H, rows, H, 0);
        gemm(h, H, dw, N, H, y1, N, rows, false, TL);
        lora_down(h, H, LoraDownMat{da}, r, H, float(scale), u1, r, rows, TL);
        gemm(u1, r, db, N, r, y1, N, rows, true, TL);
        // the float64 reference on the normed rows the GPU made (rounded to bf16 where the tensor cores take them)
        Vec hn = down(h, size_t(rows) * H), want(size_t(rows) * N);
        const bool tc = rows > 16;
        if (tc) round_bf16(hn);
        ops::linear(hn.data(), rows, H, &tw, N, want.data());
        Vec u(size_t(rows) * r), d(want.size());
        ops::linear(hn.data(), rows, H, &ta, r, u.data());
        for (double& v : u) v = double(float(v)) * scale;  // u as the GPU holds it: float32, then the scale
        if (tc) {
          // The tensor cores take u in bf16: the reference rounds the u the GPU made, not its own.  A float32 sum
          // in another order can sit on the other side of a bf16 tie (one product 8e-5 off on sm_80 to sm_89, where
          // sm_90 and sm_100 summed the other way); u itself is held to float64 first.
          const Vec gu = down(u1, u.size());
          expect("the adapter's product u, against float64" + rt, gu, u, 2e-5);
          u = gu;
          round_bf16(u);
        }
        ops::linear(u.data(), rows, r, &tb, N, d.data());
        for (size_t i = 0; i < want.size(); ++i) want[i] += d[i];
        expect("a linear and its adapter, against float64" + rt, down(y1, want.size()), want, 2e-5);
        if (!tc) {  // the reference's own: linear_lora on the same rows
          Vec ref(want.size());
          ops::linear(hn.data(), rows, H, &tw, N, ref.data());
          ops::linear_lora(hn.data(), rows, H, &ta, &tb, r, scale, N, ref.data());
          expect("ops::linear_lora" + rt, down(y1, want.size()), ref, 2e-5);
        }
      }
    }
}

// An adapter's own kernels (linear_lora on float32 rows): lora_down_round and lora_down_rows (u = x a^T, unscaled)
// and lora_up / lora_up_rows (y += (u scale) b^T) against float64; a round's kernels a row's bits alone (R);
// lora_down_rows split over K (part, rows <= part_rows) the bits of its one-pass grid; the SwiGLU taking the second
// products (LoraGlu) lora_up's bits added before swiglu_split.  K a multiple of 256 and one past it by 64.  The rows
// of a round (up to 16), of a wide round (17 to FLYX_MAX_WIDE_ROWS: the round's kernels still) and of a prompt pass.
void test_lora_kernels() {
  std::printf("adapters (lora_down_round, lora_down_rows, lora_up, lora_up_rows, swiglu_split with LoraGlu)\n");
  for (const int K : {512, 320})
    for (const int r : {16, 64}) {
      seed("lora kernels", K, r);
      const int n = 2 * r, N = 192, I = 128;  // two linears' a's stacked (as an MLP's gate and up)
      const float scale = 0.75f;
      const std::string tag = " (K " + std::to_string(K) + ", rank " + std::to_string(r) + ")";
      Vec a = randv(size_t(n) * K, 1.0 / std::sqrt(K)), b = randv(size_t(N) * r, 0.5 / std::sqrt(r));
      round_bf16(a);
      round_bf16(b);
      bf16 *da = up_bf16(a), *db = up_bf16(b);
      const int part_rows = 128;
      float* part = dev<float>(size_t(lora_down_part_floats(n, K, part_rows)));
      for (const int rows : {1, 3, 16, 17, 40, FLYX_MAX_WIDE_ROWS, 128, 200}) {
        const std::string rt = tag + ", " + std::to_string(rows) + " rows";
        const Vec x = randv(size_t(rows) * K);
        float *dx = up(x), *u1 = dev<float>(size_t(rows) * n), *u2 = dev<float>(size_t(rows) * n),
              *u3 = dev<float>(size_t(rows) * n);
        Vec want(size_t(rows) * n, 0.0);
        for (int row = 0; row < rows; ++row)
          for (int j = 0; j < n; ++j) {
            double t = 0;
            for (int k = 0; k < K; ++k) t += x[size_t(row) * K + k] * a[size_t(j) * K + k];
            want[size_t(row) * n + j] = t;
          }
        lora_down_round(dx, K, LoraDownMat{da}, n, K, u1, n, rows, 0);
        expect("lora_down_round, against float64" + rt, down(u1, want.size()), want, 2e-5);
        lora_down_rows(dx, K, LoraDownMat{da}, n, K, u2, n, rows, part, part_rows, 0);
        lora_down_rows(dx, K, LoraDownMat{da}, n, K, u3, n, rows, nullptr, 0, 0);
        expect("lora_down_rows, against float64" + rt, down(u2, want.size()), want, 2e-5);
        expect("lora_down_rows: split over K the bits of one pass" + rt, down(u2, want.size()),
               down(u3, want.size()), 0);
        {  // a round's rows: each the bits it has alone (both lora_down_round and lora_down_rows)
          const Vec all_rnd = down(u1, want.size());
          const Vec all_rows = down(u2, want.size());
          bool same_rnd = true, same_rows = true;
          for (int row = 0; row < rows; ++row) {
            lora_down_round(dx + size_t(row) * K, K, LoraDownMat{da}, n, K, u3, n, 1, 0);
            const Vec one_rnd = down(u3, size_t(n));
            same_rnd &= std::equal(one_rnd.begin(), one_rnd.end(), all_rnd.begin() + size_t(row) * n);
            lora_down_rows(dx + size_t(row) * K, K, LoraDownMat{da}, n, K, u3, n, 1, part, part_rows, 0);
            const Vec one_rows = down(u3, size_t(n));
            same_rows &= std::equal(one_rows.begin(), one_rows.end(), all_rows.begin() + size_t(row) * n);
          }
          std::printf("  %-4s lora_down_round%s: every row the bits it has alone\n", same_rnd ? "ok" : "FAIL",
                      rt.c_str());
          std::printf("  %-4s lora_down_rows%s: every row the bits it has alone\n", same_rows ? "ok" : "FAIL",
                      rt.c_str());
          g_fail += !same_rnd + !same_rows;
        }
        // the second product on the first linear's u (columns 0..r), into y over a base y0
        const Vec u = down(u1, want.size()), y0 = randv(size_t(rows) * N);
        Vec wy = y0;
        for (int row = 0; row < rows; ++row)
          for (int o = 0; o < N; ++o) {
            double t = 0;
            for (int k = 0; k < r; ++k)
              t += double(float(u[size_t(row) * n + k] * scale)) * b[size_t(o) * r + k];
            wy[size_t(row) * N + o] += t;
          }
        LoraUp lu;
        lu.b[0] = db;
        lu.n[0] = N;
        lu.rank[0] = r;
        lu.scale[0] = scale;
        lu.linears = 1;
        float *y1 = up(y0), *y2 = up(y0), *y3 = dev<float>(N);
        lora_up(u1, n, lu, y1, N, rows, TL);
        expect("lora_up, against float64" + rt, down(y1, wy.size()), wy, 2e-5);
        if (rows > 16) {
          lora_up_rows(u1, n, lu, y2, N, rows, TL);
          expect("lora_up_rows, against float64" + rt, down(y2, wy.size()), wy, 2e-5);
        }
        {
          const Vec all = down(y1, wy.size());
          bool same = true;
          for (int row = 0; row < rows; ++row) {
            const Vec base(y0.begin() + size_t(row) * N, y0.begin() + size_t(row + 1) * N);
            CK(cuda_copy(y3, std::vector<float>(base.begin(), base.end()).data(), sizeof(float) * N,
                         cudaMemcpyHostToDevice));
            lora_up(u1 + size_t(row) * n, n, lu, y3, N, 1, TL);
            const Vec one = down(y3, size_t(N));
            same &= std::equal(one.begin(), one.end(), all.begin() + size_t(row) * N);
          }
          std::printf("  %-4s lora_up%s: every row the bits it has alone\n", same ? "ok" : "FAIL", rt.c_str());
          g_fail += !same;
        }
        // an MLP's: gate|up rows [rows][2 I], the adapters' second products taken by the SwiGLU (LoraGlu) against
        // lora_up's added first, then swiglu_split without them
        Vec bg = randv(size_t(I) * r, 0.5 / std::sqrt(r)), bu = randv(size_t(I) * r, 0.5 / std::sqrt(r));
        round_bf16(bg);
        round_bf16(bu);
        bf16 *dbg = up_bf16(bg), *dbu = up_bf16(bu);
        const Vec gu = randv(size_t(rows) * 2 * I);
        float *g1 = up(gu), *g2 = up(gu), *o1 = dev<float>(size_t(rows) * I), *o2 = dev<float>(size_t(rows) * I);
        LoraUp two;
        two.b[0] = dbg;
        two.b[1] = dbu;
        two.n[0] = two.n[1] = I;
        two.u_col[1] = r;
        two.y_col[1] = I;
        two.rank[0] = two.rank[1] = r;
        two.scale[0] = two.scale[1] = scale;
        two.linears = 2;
        lora_up(u1, n, two, g2, 2 * I, rows, TL);
        swiglu_split(g2, 2 * I, I, rows, TL, false, o2);
        LoraGlu lg;
        lg.u = u1;
        lg.ldu = n;
        lg.gate_b = dbg;
        lg.gate_rank = r;
        lg.gate_scale = scale;
        lg.gate_u_col = 0;
        lg.up_b = dbu;
        lg.up_rank = r;
        lg.up_scale = scale;
        lg.up_u_col = r;
        swiglu_split(g1, 2 * I, I, rows, TL, false, o1, lg);
        expect("swiglu_split with LoraGlu: lora_up's bits, then the SwiGLU" + rt, down(o1, size_t(rows) * I),
               down(o2, size_t(rows) * I), 0);
        for (void* p : std::initializer_list<void*>{dx, u1, u2, u3, y1, y2, y3, dbg, dbu, g1, g2, o1, o2})
          CK(cudaFree(p));
      }
      for (void* p : std::initializer_list<void*>{da, db, part}) CK(cudaFree(p));
    }

  // Dedicated Q8-enabled scratch so filtered runs (`cuda_op_test test_lora_kernels`, where TL.scratch has small=true)
  // can exercise both q8=true and q8=false LoraGlu across R=1, 8, 24.
  ScratchRoom q8_room;
  q8_room.round_q8 = size_t(32) * 256;
  const size_t q8_bytes = scratch_bytes(32, 256, true, false, true, true, kPlanesStaged, q8_room);
  unsigned char* q8_mem = dev<unsigned char>(q8_bytes);
  const Scratch sc_q8 = scratch_in(q8_mem, q8_bytes, 32, 256, true, false, kPlanesStaged, q8_room);
  Launch Lq = TL;
  Lq.scratch = &sc_q8;

  // 1. Threshold-based lora_lanes(rank, want) contract.
  {
    const bool ok = lora_lanes(0) == 0 && lora_lanes(8) == 1 && lora_lanes(16) == 2 && lora_lanes(24) == 2 &&
                    lora_lanes(32) == 4 && lora_lanes(40) == 4 && lora_lanes(48) == 4 && lora_lanes(56) == 4 &&
                    lora_lanes(64) == 8 && lora_lanes(96) == 8 && lora_lanes(208) == 8 && lora_lanes(24, 8) == 2 &&
                    lora_lanes(40, 2) == 2 && lora_lanes(208, 4) == 4 && lora_lanes(16, 1) == 1;
    std::printf("  %-4s lora_lanes threshold selection and want clamping\n", ok ? "ok" : "FAIL");
    g_fail += !ok;
  }

  // 2. Non-power-of-two padded ranks (8..208) for k_lora_up<G> & LoraGlu (0-ULP match + float64 + Gate 4).
  for (const int r : {8, 16, 24, 32, 40, 48, 56, 64, 96, 208}) {
    seed("lora nonpow2", r);
    const int I = 128, ldu = 2 * r;
    const float scale = 0.625f;
    Vec bg = randv(size_t(I) * r, 0.5 / std::sqrt(r)), bu = randv(size_t(I) * r, 0.5 / std::sqrt(r));
    round_bf16(bg);
    round_bf16(bu);
    bf16 *dbg = up_bf16(bg), *dbu = up_bf16(bu);
    for (const int rows : {1, 8, 24}) {
      const std::string rt = " (rank " + std::to_string(r) + ", G=" + std::to_string(lora_lanes(r)) + ", " +
                             std::to_string(rows) + " rows)";
      const Vec u = randv(size_t(rows) * ldu), gu = randv(size_t(rows) * 2 * I);
      float *du = up(u), *g_ref = up(gu), *g_fus = up(gu), *g_one = dev<float>(size_t(2) * I);
      float *o_ref = dev<float>(size_t(rows) * I), *o_fus = dev<float>(size_t(rows) * I);
      LoraUp two;
      two.b[0] = dbg;
      two.b[1] = dbu;
      two.n[0] = two.n[1] = I;
      two.u_col[0] = 0;
      two.u_col[1] = r;
      two.y_col[0] = 0;
      two.y_col[1] = I;
      two.rank[0] = two.rank[1] = r;
      two.scale[0] = two.scale[1] = scale;
      two.linears = 2;
      lora_up(du, ldu, two, g_ref, 2 * I, rows, TL);
      // Float64 reference check for k_lora_up<G> on gate + up.
      Vec wy = gu;
      for (int row = 0; row < rows; ++row)
        for (int o = 0; o < I; ++o) {
          double tg = 0.0, tu = 0.0;
          for (int k = 0; k < r; ++k) {
            tg += double(float(u[size_t(row) * ldu + k] * scale)) * bg[size_t(o) * r + k];
            tu += double(float(u[size_t(row) * ldu + r + k] * scale)) * bu[size_t(o) * r + k];
          }
          wy[size_t(row) * 2 * I + o] += tg;
          wy[size_t(row) * 2 * I + I + o] += tu;
        }
      const Vec got_up = down(g_ref, wy.size());
      expect("lora_up predicated tail vs float64" + rt, got_up, wy, 2e-5);
      // Gate 4 row-by-row invariance for k_lora_up<G>.
      bool row_same = true;
      for (int row = 0; row < rows; ++row) {
        const Vec base(gu.begin() + size_t(row) * 2 * I, gu.begin() + size_t(row + 1) * 2 * I);
        CK(cuda_copy(g_one, std::vector<float>(base.begin(), base.end()).data(), sizeof(float) * 2 * I,
                     cudaMemcpyHostToDevice));
        lora_up(du + size_t(row) * ldu, ldu, two, g_one, 2 * I, 1, TL);
        const Vec one = down(g_one, size_t(2) * I);
        row_same &= std::equal(one.begin(), one.end(), got_up.begin() + size_t(row) * 2 * I);
      }
      std::printf("  %-4s lora_up predicated tail row invariance%s\n", row_same ? "ok" : "FAIL", rt.c_str());
      g_fail += !row_same;
      // Gate 2: LoraGlu vs unfused lora_up + swiglu_split (0 ULP on both float32 also and Q8 bytes).
      const bool check_q8 = rows <= 16;
      if (check_q8) poison_q8(sc_q8, size_t(rows) * I);
      swiglu_split(g_ref, 2 * I, I, rows, Lq, check_q8, o_ref);
      const Q8Rows q8_ref = check_q8 ? q8_rows_of(sc_q8, 0, rows, I, true) : Q8Rows{};
      LoraGlu lg;
      lg.u = du;
      lg.ldu = ldu;
      lg.gate_b = dbg;
      lg.gate_rank = r;
      lg.gate_scale = scale;
      lg.gate_u_col = 0;
      lg.up_b = dbu;
      lg.up_rank = r;
      lg.up_scale = scale;
      lg.up_u_col = r;
      if (check_q8) poison_q8(sc_q8, size_t(rows) * I);
      swiglu_split(g_fus, 2 * I, I, rows, Lq, check_q8, o_fus, lg);
      expect("LoraGlu predicated tail == lora_up + swiglu_split" + rt, down(o_fus, size_t(rows) * I),
             down(o_ref, size_t(rows) * I), 0);
      if (check_q8) {
        const bool q8_ok = q8_rows_of(sc_q8, 0, rows, I, true) == q8_ref;
        std::printf("  %-4s LoraGlu predicated tail Q8 bytes%s\n", q8_ok ? "ok" : "FAIL", rt.c_str());
        g_fail += !q8_ok;
      }
      for (void* p : std::initializer_list<void*>{du, g_ref, g_fus, g_one, o_ref, o_fus}) CK(cudaFree(p));
    }
    CK(cudaFree(dbg));
    CK(cudaFree(dbu));
  }

  // 3. Heterogeneous multi-segment LoraUp (different ranks & scales sharing G in one launch) vs per-linear launches.
  {
    struct GroupCase {
      const char* name;
      int segs;
      int rank[3];
      float scale[3];
      int n[3];
    };
    const GroupCase groups[] = {
        {"G=8 (208/64/96)", 3, {208, 64, 96}, {0.25f, 1.5f, 0.75f}, {192, 64, 64}},
        {"G=4 (32/40/56)", 3, {32, 40, 56}, {0.5f, 1.25f, 0.375f}, {128, 64, 96}},
        {"G=2 (16/24)", 2, {16, 24, 0}, {0.625f, 1.125f, 0.f}, {96, 128, 0}},
    };
    for (const GroupCase& gc : groups) {
      seed("lora hetero up", gc.rank[0], gc.rank[1]);
      int ldu = 0, N_tot = 0;
      int u_col[3] = {}, y_col[3] = {};
      Vec b_host[3];
      bf16* b_dev[3] = {};
      for (int s = 0; s < gc.segs; ++s) {
        u_col[s] = ldu;
        y_col[s] = N_tot;
        ldu += gc.rank[s];
        N_tot += gc.n[s];
        b_host[s] = randv(size_t(gc.n[s]) * gc.rank[s], 0.5 / std::sqrt(gc.rank[s]));
        round_bf16(b_host[s]);
        b_dev[s] = up_bf16(b_host[s]);
      }
      LoraUp fused_up;
      fused_up.linears = gc.segs;
      for (int s = 0; s < gc.segs; ++s) {
        fused_up.b[s] = b_dev[s];
        fused_up.n[s] = gc.n[s];
        fused_up.u_col[s] = u_col[s];
        fused_up.y_col[s] = y_col[s];
        fused_up.rank[s] = gc.rank[s];
        fused_up.scale[s] = gc.scale[s];
      }
      for (const int rows : {1, 8, 24}) {
        const std::string rt = std::string(" (") + gc.name + ", " + std::to_string(rows) + " rows)";
        const Vec u = randv(size_t(rows) * ldu), y0 = randv(size_t(rows) * N_tot);
        float *du = up(u), *y_fus = up(y0), *y_ref = up(y0);
        lora_up(du, ldu, fused_up, y_fus, N_tot, rows, TL);
        for (int s = 0; s < gc.segs; ++s) {
          LoraUp one;
          one.linears = 1;
          one.b[0] = b_dev[s];
          one.n[0] = gc.n[s];
          one.u_col[0] = u_col[s];
          one.y_col[0] = y_col[s];
          one.rank[0] = gc.rank[s];
          one.scale[0] = gc.scale[s];
          lora_up(du, ldu, one, y_ref, N_tot, rows, TL);
        }
        Vec wy = y0;
        for (int row = 0; row < rows; ++row)
          for (int s = 0; s < gc.segs; ++s)
            for (int o = 0; o < gc.n[s]; ++o) {
              double t = 0.0;
              for (int k = 0; k < gc.rank[s]; ++k)
                t += double(float(u[size_t(row) * ldu + u_col[s] + k] * gc.scale[s])) *
                     b_host[s][size_t(o) * gc.rank[s] + k];
              wy[size_t(row) * N_tot + y_col[s] + o] += t;
            }
        const Vec got_fus = down(y_fus, wy.size());
        expect("heterogeneous multi-segment lora_up == per-linear" + rt, got_fus, down(y_ref, wy.size()), 0);
        expect("heterogeneous multi-segment lora_up vs float64" + rt, got_fus, wy, 2e-5);
        for (void* p : std::initializer_list<void*>{du, y_fus, y_ref}) CK(cudaFree(p));
      }
      for (int s = 0; s < gc.segs; ++s) CK(cudaFree(b_dev[s]));
    }
  }

  // 4. lora_down_rows (k_lora_down_split) Gate 4 bit-identity across R=1, 8, 24, Split vs single-pass, and Vec4 vs
  // unaligned scalar x loads.
  for (const int K : {256, 320, 1024}) {
    seed("lora down split", K);
    const int n = 112, max_r = 24, ldx_unaligned = K + 1;
    Vec a = randv(size_t(n) * K, 1.0 / std::sqrt(K));
    round_bf16(a);
    bf16* da = up_bf16(a);
    const Vec x_all = randv(size_t(max_r) * K);
    Vec x_pad(size_t(max_r) * ldx_unaligned, 0.0);
    for (int row = 0; row < max_r; ++row)
      std::copy(x_all.begin() + size_t(row) * K, x_all.begin() + size_t(row + 1) * K,
                x_pad.begin() + size_t(row) * ldx_unaligned);
    float *dx = up(x_all), *dx_pad = up(x_pad);
    float* part = dev<float>(size_t(lora_down_part_floats(n, K, 128)));
    float *u_split = dev<float>(size_t(max_r) * n), *u_nosplit = dev<float>(size_t(max_r) * n),
          *u_unaligned = dev<float>(size_t(max_r) * n), *u_one = dev<float>(size_t(n));
    for (const int rows : {1, 8, 24}) {
      const std::string rt = " (K=" + std::to_string(K) + ", n=" + std::to_string(n) + ", R=" + std::to_string(rows) +
                             ")";
      lora_down_rows(dx, K, LoraDownMat{da}, n, K, u_split, n, rows, part, 128, 0);
      lora_down_rows(dx, K, LoraDownMat{da}, n, K, u_nosplit, n, rows, nullptr, 0, 0);
      lora_down_rows(dx_pad, ldx_unaligned, LoraDownMat{da}, n, K, u_unaligned, n, rows, part, 128, 0);
      const Vec v_split = down(u_split, size_t(rows) * n);
      expect("lora_down_rows Split == single-pass" + rt, v_split, down(u_nosplit, size_t(rows) * n), 0);
      expect("lora_down_rows Vec4 == unaligned scalar" + rt, v_split, down(u_unaligned, size_t(rows) * n), 0);
      Vec want(size_t(rows) * n, 0.0);
      for (int row = 0; row < rows; ++row)
        for (int j = 0; j < n; ++j) {
          double t = 0.0;
          for (int k = 0; k < K; ++k) t += x_all[size_t(row) * K + k] * a[size_t(j) * K + k];
          want[size_t(row) * n + j] = t;
        }
      expect("lora_down_rows vs float64" + rt, v_split, want, 2e-5);
      bool row_same = true;
      for (int row = 0; row < rows; ++row) {
        lora_down_rows(dx + size_t(row) * K, K, LoraDownMat{da}, n, K, u_one, n, 1, part, 128, 0);
        const Vec one = down(u_one, size_t(n));
        row_same &= std::equal(one.begin(), one.end(), v_split.begin() + size_t(row) * n);
      }
      std::printf("  %-4s lora_down_rows R=%d == R=1 row-by-row%s\n", row_same ? "ok" : "FAIL", rows, rt.c_str());
      g_fail += !row_same;
    }
    for (void* p : std::initializer_list<void*>{da, dx, dx_pad, part, u_split, u_nosplit, u_unaligned, u_one})
      CK(cudaFree(p));
  }

  // 5. Heterogeneous (rank_gate, scale_gate) != (rank_up, scale_up), one-sided (rank=0), exact_glu, GELU_TANH,
  // and multi-row tiling (RT=8 vs RT=1) LoraGlu vs fusion=0 (lora_up + swiglu_split), asserting 0-ULP bit-identity.
  {
    struct GluCase {
      const char* name;
      int rg;
      float sg;
      int ru;
      float su;
    };
    const GluCase cases[] = {
        {"hetero g16/u32", 16, 0.75f, 32, 1.25f},
        {"hetero g24/u8", 24, 0.5f, 8, 1.5f},
        {"hetero g32/u24", 32, 0.375f, 24, 0.875f},
        {"gate-only g24/u0", 24, 1.0f, 0, 0.f},
        {"up-only g0/u32", 0, 0.f, 32, 0.625f},
    };
    const int I = 192;
    for (const GluCase& c : cases) {
      seed("lora glu hetero", c.rg, c.ru);
      const int ldu = c.rg + c.ru;
      Vec bg, bu;
      bf16 *dbg = nullptr, *dbu = nullptr;
      if (c.rg > 0) {
        bg = randv(size_t(I) * c.rg, 0.5 / std::sqrt(c.rg));
        round_bf16(bg);
        dbg = up_bf16(bg);
      }
      if (c.ru > 0) {
        bu = randv(size_t(I) * c.ru, 0.5 / std::sqrt(c.ru));
        round_bf16(bu);
        dbu = up_bf16(bu);
      }
      for (const int rows : {1, 8, 24}) {
        const Vec u = randv(size_t(rows) * ldu), gu = randv(size_t(rows) * 2 * I);
        float *du = up(u), *g_ref = up(gu), *g_fus = up(gu);
        float *o_ref = dev<float>(size_t(rows) * I), *o_fus = dev<float>(size_t(rows) * I), *o_one = dev<float>(I);
        if (c.rg > 0) {
          LoraUp g_up;
          g_up.linears = 1;
          g_up.b[0] = dbg;
          g_up.n[0] = I;
          g_up.u_col[0] = 0;
          g_up.y_col[0] = 0;
          g_up.rank[0] = c.rg;
          g_up.scale[0] = c.sg;
          lora_up(du, ldu, g_up, g_ref, 2 * I, rows, TL);
        }
        if (c.ru > 0) {
          LoraUp u_up;
          u_up.linears = 1;
          u_up.b[0] = dbu;
          u_up.n[0] = I;
          u_up.u_col[0] = c.rg;
          u_up.y_col[0] = I;
          u_up.rank[0] = c.ru;
          u_up.scale[0] = c.su;
          lora_up(du, ldu, u_up, g_ref, 2 * I, rows, TL);
        }
        LoraGlu lg;
        lg.u = du;
        lg.ldu = ldu;
        lg.gate_b = dbg;
        lg.gate_rank = c.rg;
        lg.gate_scale = c.sg;
        lg.gate_u_col = 0;
        lg.up_b = dbu;
        lg.up_rank = c.ru;
        lg.up_scale = c.su;
        lg.up_u_col = c.rg;
        struct ActMode {
          const char* tag;
          int act;
          bool exact;
        };
        const ActMode modes[] = {
            {"silu", FLYX_MOE_SWIGLU, false},
            {"silu_exact", FLYX_MOE_SWIGLU, true},
            {"gelu", FLYX_MOE_GELU_TANH, false},
        };
        for (const ActMode& m : modes) {
          for (const bool q8 : {false, true}) {
            const std::string rt = std::string(" (") + c.name + ", " + m.tag + (q8 ? ", q8" : ", split") + ", R=" +
                                   std::to_string(rows) + ")";
            if (q8) poison_q8(sc_q8, size_t(rows) * I);
            swiglu_split(g_ref, 2 * I, I, rows, Lq, q8, o_ref, {}, m.act, m.exact);
            const Q8Rows q8_ref = q8 ? q8_rows_of(sc_q8, 0, rows, I, rows <= 16) : Q8Rows{};
            if (q8) poison_q8(sc_q8, size_t(rows) * I);
            swiglu_split(g_fus, 2 * I, I, rows, Lq, q8, o_fus, lg, m.act, m.exact);
            const Vec got_fus = down(o_fus, size_t(rows) * I);
            expect("LoraGlu == fusion=0" + rt, got_fus, down(o_ref, size_t(rows) * I), 0);
            if (q8) {
              const bool q8_ok = q8_rows_of(sc_q8, 0, rows, I, rows <= 16) == q8_ref;
              std::printf("  %-4s LoraGlu Q8 bytes == fusion=0%s\n", q8_ok ? "ok" : "FAIL", rt.c_str());
              g_fail += !q8_ok;
            }
            if (rows > 1 && !q8 && m.act == FLYX_MOE_SWIGLU && !m.exact) {
              bool tile_same = true;
              for (int row = 0; row < rows; ++row) {
                LoraGlu lg1 = lg;
                lg1.u = du + size_t(row) * ldu;
                swiglu_split(g_fus + size_t(row) * 2 * I, 2 * I, I, 1, Lq, false, o_one, lg1, m.act, m.exact);
                const Vec one = down(o_one, size_t(I));
                tile_same &= std::equal(one.begin(), one.end(), got_fus.begin() + size_t(row) * I);
              }
              std::printf("  %-4s LoraGlu RT=8 == RT=1 row invariance%s\n", tile_same ? "ok" : "FAIL", rt.c_str());
              g_fail += !tile_same;
            }
          }
        }
        for (void* p : std::initializer_list<void*>{du, g_ref, g_fus, o_ref, o_fus, o_one}) CK(cudaFree(p));
      }
      if (dbg) CK(cudaFree(dbg));
      if (dbu) CK(cudaFree(dbu));
    }
  }
  CK(cudaFree(q8_mem));
}

// Packed 4-bit + 8-bit anchor LoRA kernels (ABI 146): k_lora_down_split<Q4Q8Row>, k_lora_up_packed,
// k_lora_up_tile_packed, and k_swiglu_lora_packed against float64 ops::linear / ops::linear_lora_packed (Gate 1),
// fusion=1 vs fusion=0 0-ULP (Gate 2), and R=1 == R=8 == R=24 (== R=70) 0-ULP (Gate 4), covering unpadded ranks
// (1, 3, 7, 29, 200), 8-bit-only, out=32, odd out=33, K=72, and negative/subnormal BF16 scales.
void test_lora_packed() {
  std::printf("adapters packed (Q4Q8Row lora_down, k_lora_up_packed, k_lora_up_tile_packed, k_swiglu_lora_packed)\n");

  struct PackedMat {
    int r4 = 0, r8 = 0, cols = 0;
    std::vector<uint8_t> raw4, raw8;  // interleaved patch-packed-1 views for float64 ref
    flyx_tensor_view v4{}, v8{};
    uint8_t* dq4 = nullptr;
    uint16_t* ds4 = nullptr;
    int8_t* dq8 = nullptr;
    uint16_t* ds8 = nullptr;

    void build(int n4, int n8, int c, double scale_mag, bool inject_edge_scales) {
      r4 = n4;
      r8 = n8;
      cols = c;
      const int nb = int(flyx_lora_packed_scale_blocks(c));
      auto pick_scale = [&](int r, int b) -> uint16_t {
        if (inject_edge_scales && r == 0 && b == 0) return 0xBF00u;           // -0.5 (negative BF16 scale)
        if (inject_edge_scales && r == 0 && b == nb - 1 && nb > 1) return 0x0040u;  // 2^-127 (subnormal BF16 scale)
        std::uniform_real_distribution<double> ud(-scale_mag, scale_mag);
        double s = ud(rng);
        if (std::abs(s) < scale_mag * 0.1) s = (s < 0.0 ? -1.0 : 1.0) * scale_mag * 0.25;
        return to_bf16(s);
      };
      if (r4 > 0) {
        const int cb = int(flyx_lora_packed_code_bytes(FLYX_DT_LORA_Q4_64, c));
        const int rb = int(flyx_lora_packed_row_bytes(FLYX_DT_LORA_Q4_64, c));
        raw4.assign(size_t(r4) * size_t(rb), 0);
        std::vector<uint8_t> hq(size_t(r4) * size_t(cb), 0);
        std::vector<uint16_t> hs(size_t(r4) * size_t(nb), 0);
        std::uniform_int_distribution<int> qd(-8, 7);
        for (int r = 0; r < r4; ++r) {
          uint8_t* dst = raw4.data() + size_t(r) * size_t(rb);
          for (int b = 0; b < nb; ++b) {
            const uint16_t sv = pick_scale(r, b);
            hs[size_t(r) * size_t(nb) + size_t(b)] = sv;
            std::memcpy(dst + size_t(b) * 2, &sv, 2);
          }
          uint8_t* rc = dst + size_t(nb) * 2;
          uint8_t* hc = hq.data() + size_t(r) * size_t(cb);
          for (int j = 0; j < c; ++j) {
            const int q = (r == 0 && j == 0) ? -8 : (r == 0 && j == 1) ? 7 : qd(rng);
            const uint8_t nib = uint8_t(q & 0x0F);
            rc[j >> 1] |= uint8_t(nib << ((j & 1) * 4));
            hc[j >> 1] |= uint8_t(nib << ((j & 1) * 4));
          }
        }
        v4 = {};
        v4.name = "p4";
        v4.data = raw4.data();
        v4.nbytes = raw4.size();
        v4.dtype = FLYX_DT_LORA_Q4_64;
        v4.ndim = 2;
        v4.shape[0] = r4;
        v4.shape[1] = c;
        dq4 = dev<uint8_t>(hq.size());
        ds4 = dev<uint16_t>(hs.size());
        CK(cuda_copy(dq4, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CK(cuda_copy(ds4, hs.data(), hs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
      }
      if (r8 > 0) {
        const int rb = int(flyx_lora_packed_row_bytes(FLYX_DT_LORA_Q8_64, c));
        raw8.assign(size_t(r8) * size_t(rb), 0);
        std::vector<int8_t> hq(size_t(r8) * size_t(c), 0);
        std::vector<uint16_t> hs(size_t(r8) * size_t(nb), 0);
        std::uniform_int_distribution<int> qd(-128, 127);
        for (int r = 0; r < r8; ++r) {
          uint8_t* dst = raw8.data() + size_t(r) * size_t(rb);
          for (int b = 0; b < nb; ++b) {
            const uint16_t sv = pick_scale(r, b);
            hs[size_t(r) * size_t(nb) + size_t(b)] = sv;
            std::memcpy(dst + size_t(b) * 2, &sv, 2);
          }
          uint8_t* rc = dst + size_t(nb) * 2;
          int8_t* hc = hq.data() + size_t(r) * size_t(c);
          for (int j = 0; j < c; ++j) {
            const int q = (r == 0 && j == 0) ? -128 : (r == 0 && j == 1) ? 127 : qd(rng);
            rc[j] = uint8_t(int8_t(q));
            hc[j] = int8_t(q);
          }
        }
        v8 = {};
        v8.name = "p8";
        v8.data = raw8.data();
        v8.nbytes = raw8.size();
        v8.dtype = FLYX_DT_LORA_Q8_64;
        v8.ndim = 2;
        v8.shape[0] = r8;
        v8.shape[1] = c;
        dq8 = dev<int8_t>(hq.size());
        ds8 = dev<uint16_t>(hs.size());
        CK(cuda_copy(dq8, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CK(cuda_copy(ds8, hs.data(), hs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
      }
    }
    void release() {
      if (dq4) { CK(cudaFree(dq4)); dq4 = nullptr; }
      if (ds4) { CK(cudaFree(ds4)); ds4 = nullptr; }
      if (dq8) { CK(cudaFree(dq8)); dq8 = nullptr; }
      if (ds8) { CK(cudaFree(ds8)); ds8 = nullptr; }
    }
  };

  // 1. k_lora_down_split<Q4Q8Row>: unpadded ranks (1, 3+1, 7, 0+5, 29+1, 200+1), K=64, 72, 256, 320, 2560;
  //    Gate 1 vs float64 ops::linear, Gate 2 Split == single-pass == Vec4/unaligned == lora_down_round,
  //    Gate 4 R=8 & R=24 == R=1 row-by-row 0 ULP.
  struct DownCase {
    int r4, r8, K;
  };
  for (const DownCase& dc : std::initializer_list<DownCase>{
           {1, 0, 64}, {3, 1, 72}, {7, 0, 256}, {0, 5, 320}, {29, 1, 320}, {200, 1, 2560}}) {
    seed("lora packed down", dc.r4 * 1000 + dc.r8, dc.K);
    const int n = dc.r4 + dc.r8, K = dc.K, max_r = 24, ldu = (n + 3) / 4 * 4, ldx_unaligned = K + 1;
    PackedMat A;
    A.build(dc.r4, dc.r8, K, 0.25 / std::sqrt(double(K)), true);
    const Vec x_all = randv(size_t(max_r) * size_t(K));
    Vec x_pad(size_t(max_r) * size_t(ldx_unaligned), 0.0);
    for (int row = 0; row < max_r; ++row)
      std::copy(x_all.begin() + size_t(row) * size_t(K), x_all.begin() + size_t(row + 1) * size_t(K),
                x_pad.begin() + size_t(row) * size_t(ldx_unaligned));
    float *dx = up(x_all), *dx_pad = up(x_pad);
    float* part = dev<float>(size_t(lora_down_part_floats(n, K, 128)));
    float *u_split = dev<float>(size_t(max_r) * size_t(ldu)), *u_nosplit = dev<float>(size_t(max_r) * size_t(ldu)),
          *u_unaligned = dev<float>(size_t(max_r) * size_t(ldu)), *u_round = dev<float>(size_t(max_r) * size_t(ldu)),
          *u_one = dev<float>(size_t(ldu));
    const LoraDownMat dm{nullptr, A.dq4, A.ds4, A.dq8, A.ds8, dc.r4, dc.r8, true};
    for (const int rows : {1, 8, 24}) {
      const std::string rt = " (r4=" + std::to_string(dc.r4) + ", r8=" + std::to_string(dc.r8) +
                             ", K=" + std::to_string(K) + ", R=" + std::to_string(rows) + ")";
      CK(cudaMemset(u_split, 0, size_t(rows) * size_t(ldu) * sizeof(float)));
      CK(cudaMemset(u_nosplit, 0, size_t(rows) * size_t(ldu) * sizeof(float)));
      CK(cudaMemset(u_unaligned, 0, size_t(rows) * size_t(ldu) * sizeof(float)));
      CK(cudaMemset(u_round, 0, size_t(rows) * size_t(ldu) * sizeof(float)));
      lora_down_rows(dx, K, dm, n, K, u_split, ldu, rows, part, 128, 0);
      lora_down_rows(dx, K, dm, n, K, u_nosplit, ldu, rows, nullptr, 0, 0);
      lora_down_rows(dx_pad, ldx_unaligned, dm, n, K, u_unaligned, ldu, rows, part, 128, 0);
      lora_down_round(dx, K, dm, n, K, u_round, ldu, rows, 0);
      const Vec v_split = down(u_split, size_t(rows) * size_t(ldu));
      expect("packed lora_down_rows Split == single-pass" + rt, v_split, down(u_nosplit, size_t(rows) * size_t(ldu)), 0);
      expect("packed lora_down_rows Vec4 == unaligned" + rt, v_split, down(u_unaligned, size_t(rows) * size_t(ldu)), 0);
      expect("packed lora_down_round == lora_down_rows" + rt, down(u_round, size_t(rows) * size_t(ldu)), v_split, 0);
      Vec want(size_t(rows) * size_t(ldu), 0.0);
      if (dc.r4 > 0) {
        Vec w4(size_t(rows) * size_t(dc.r4), 0.0);
        ops::linear(x_all.data(), rows, K, &A.v4, dc.r4, w4.data());
        for (int r = 0; r < rows; ++r)
          for (int j = 0; j < dc.r4; ++j) want[size_t(r) * size_t(ldu) + size_t(j)] = w4[size_t(r) * size_t(dc.r4) + size_t(j)];
      }
      if (dc.r8 > 0) {
        Vec w8(size_t(rows) * size_t(dc.r8), 0.0);
        ops::linear(x_all.data(), rows, K, &A.v8, dc.r8, w8.data());
        for (int r = 0; r < rows; ++r)
          for (int j = 0; j < dc.r8; ++j)
            want[size_t(r) * size_t(ldu) + size_t(dc.r4 + j)] = w8[size_t(r) * size_t(dc.r8) + size_t(j)];
      }
      expect("packed lora_down_rows vs float64" + rt, v_split, want, 2e-5);
      bool row_same = true;
      for (int row = 0; row < rows; ++row) {
        CK(cudaMemset(u_one, 0, size_t(ldu) * sizeof(float)));
        lora_down_rows(dx + size_t(row) * size_t(K), K, dm, n, K, u_one, ldu, 1, part, 128, 0);
        const Vec one = down(u_one, size_t(ldu));
        row_same &= std::equal(one.begin(), one.end(), v_split.begin() + size_t(row) * size_t(ldu));
      }
      std::printf("  %-4s packed lora_down_rows R=%d == R=1 row-by-row%s\n", row_same ? "ok" : "FAIL", rows, rt.c_str());
      g_fail += !row_same;
    }
    for (void* p : std::initializer_list<void*>{dx, dx_pad, part, u_split, u_nosplit, u_unaligned, u_round, u_one})
      CK(cudaFree(p));
    A.release();
  }

  // 2. k_lora_up_packed & k_lora_up_tile_packed: 4-segment heterogeneous LoraUp (including out=32, odd out=33,
  //    8-bit-only, mixed r4+r8, and r4=200+r8=1), Gate 1 vs float64 ops::linear_lora_packed, Gate 2 fused == per-linear
  //    == k_lora_up_tile_packed (0 ULP), Gate 4 R=1 == R=8 == R=24 == R=70 (0 ULP).
  {
    seed("lora packed up", 4);
    struct Seg {
      int out, r4, r8;
      float scale;
    };
    const Seg segs[4] = {
        {256, 29, 1, 1.0f},   // mixed 4+8
        {32, 7, 0, 0.5f},     // out=32 single block (in_proj_{a,b})
        {33, 0, 5, 1.25f},    // odd out=33, 8-bit-only
        {192, 200, 1, 0.75f}, // large unpadded rank
    };
    constexpr int K_in = 128;
    int N_tot = 0, tot4 = 0, tot8 = 0;
    int y_col[4], u_off4[4], u_off8[4];
    for (int s = 0; s < 4; ++s) {
      y_col[s] = N_tot;
      N_tot += segs[s].out;
      u_off4[s] = tot4;
      tot4 += segs[s].r4;
      u_off8[s] = tot8;
      tot8 += segs[s].r8;
    }
    const int n_tot = tot4 + tot8, ldu = (n_tot + 3) / 4 * 4;
    PackedMat A[4], B[4];
    LoraUp fused_up;
    fused_up.packed = true;
    fused_up.linears = 4;
    for (int s = 0; s < 4; ++s) {
      A[s].build(segs[s].r4, segs[s].r8, K_in, 0.25 / std::sqrt(double(K_in)), true);
      B[s].build(segs[s].r4, segs[s].r8, segs[s].out, 0.25 / std::sqrt(double(segs[s].r4 + segs[s].r8)), true);
      fused_up.n[s] = segs[s].out;
      fused_up.y_col[s] = y_col[s];
      fused_up.rank[s] = segs[s].r4 + segs[s].r8;
      fused_up.scale[s] = segs[s].scale;
      fused_up.q4[s] = B[s].dq4;
      fused_up.s4[s] = B[s].ds4;
      fused_up.rank4[s] = segs[s].r4;
      fused_up.u_col4[s] = u_off4[s];
      fused_up.q8[s] = B[s].dq8;
      fused_up.s8[s] = B[s].ds8;
      fused_up.rank8[s] = segs[s].r8;
      fused_up.u_col8[s] = tot4 + u_off8[s];
    }
    for (const int rows : {1, 8, 24, 70}) {
      const std::string rt = " (4-seg hetero packed, R=" + std::to_string(rows) + ")";
      const Vec x = randv(size_t(rows) * size_t(K_in));
      const Vec y0 = randv(size_t(rows) * size_t(N_tot));
      // Build u on host from float64 ops::linear (same as packed down) for exact up + end-to-end ref comparison.
      Vec u_host(size_t(rows) * size_t(ldu), 0.0);
      Vec y_ref_f64 = y0;
      for (int s = 0; s < 4; ++s) {
        const flyx_tensor_view* pa = segs[s].r4 > 0 ? &A[s].v4 : &A[s].v8;
        const flyx_tensor_view* pb = segs[s].r4 > 0 ? &B[s].v4 : &B[s].v8;
        const int pr = segs[s].r4 > 0 ? segs[s].r4 : segs[s].r8;
        const flyx_tensor_view* a8 = (segs[s].r4 > 0 && segs[s].r8 > 0) ? &A[s].v8 : nullptr;
        const flyx_tensor_view* b8 = (segs[s].r4 > 0 && segs[s].r8 > 0) ? &B[s].v8 : nullptr;
        const int r8 = (segs[s].r4 > 0 && segs[s].r8 > 0) ? segs[s].r8 : 0;
        Vec seg_y(size_t(rows) * size_t(segs[s].out), 0.0);
        for (int r = 0; r < rows; ++r)
          for (int o = 0; o < segs[s].out; ++o)
            seg_y[size_t(r) * size_t(segs[s].out) + size_t(o)] = y0[size_t(r) * size_t(N_tot) + size_t(y_col[s] + o)];
        ops::linear_lora_packed(x.data(), rows, K_in, pa, pb, pr, a8, b8, r8, double(segs[s].scale), segs[s].out,
                                seg_y.data());
        for (int r = 0; r < rows; ++r)
          for (int o = 0; o < segs[s].out; ++o)
            y_ref_f64[size_t(r) * size_t(N_tot) + size_t(y_col[s] + o)] =
                seg_y[size_t(r) * size_t(segs[s].out) + size_t(o)];
        if (segs[s].r4 > 0) {
          Vec u4(size_t(rows) * size_t(segs[s].r4), 0.0);
          ops::linear(x.data(), rows, K_in, &A[s].v4, segs[s].r4, u4.data());
          for (int r = 0; r < rows; ++r)
            for (int k = 0; k < segs[s].r4; ++k)
              u_host[size_t(r) * size_t(ldu) + size_t(u_off4[s] + k)] = u4[size_t(r) * size_t(segs[s].r4) + size_t(k)];
        }
        if (segs[s].r8 > 0) {
          Vec u8(size_t(rows) * size_t(segs[s].r8), 0.0);
          ops::linear(x.data(), rows, K_in, &A[s].v8, segs[s].r8, u8.data());
          for (int r = 0; r < rows; ++r)
            for (int k = 0; k < segs[s].r8; ++k)
              u_host[size_t(r) * size_t(ldu) + size_t(tot4 + u_off8[s] + k)] =
                  u8[size_t(r) * size_t(segs[s].r8) + size_t(k)];
        }
      }
      float *du = up(u_host), *y_fus = up(y0), *y_per = up(y0), *y_tile = up(y0), *y_one = dev<float>(size_t(N_tot));
      lora_up(du, ldu, fused_up, y_fus, N_tot, rows, TL);
      lora_up_rows(du, ldu, fused_up, y_tile, N_tot, rows, TL);
      for (int s = 0; s < 4; ++s) {
        LoraUp one;
        one.packed = true;
        one.linears = 1;
        one.n[0] = fused_up.n[s];
        one.y_col[0] = fused_up.y_col[s];
        one.rank[0] = fused_up.rank[s];
        one.scale[0] = fused_up.scale[s];
        one.q4[0] = fused_up.q4[s];
        one.s4[0] = fused_up.s4[s];
        one.rank4[0] = fused_up.rank4[s];
        one.u_col4[0] = fused_up.u_col4[s];
        one.q8[0] = fused_up.q8[s];
        one.s8[0] = fused_up.s8[s];
        one.rank8[0] = fused_up.rank8[s];
        one.u_col8[0] = fused_up.u_col8[s];
        lora_up(du, ldu, one, y_per, N_tot, rows, TL);
      }
      const Vec got_fus = down(y_fus, y0.size());
      expect("packed lora_up fused == per-linear" + rt, got_fus, down(y_per, y0.size()), 0);
      expect("packed lora_up_rows == lora_up" + rt, down(y_tile, y0.size()), got_fus, 0);
      expect("packed lora_up vs float64 ops::linear_lora_packed" + rt, got_fus, y_ref_f64, 2e-5);
      if (rows > 1) {
        bool row_same = true;
        std::vector<float> y0_f32(static_cast<size_t>(N_tot));
        for (int row = 0; row < rows; ++row) {
          for (int j = 0; j < N_tot; ++j) y0_f32[size_t(j)] = float(y0[size_t(row) * size_t(N_tot) + size_t(j)]);
          CK(cuda_copy(y_one, y0_f32.data(), size_t(N_tot) * sizeof(float), cudaMemcpyHostToDevice));
          lora_up(du + size_t(row) * size_t(ldu), ldu, fused_up, y_one, N_tot, 1, TL);
          const Vec one = down(y_one, size_t(N_tot));
          row_same &= std::equal(one.begin(), one.end(), got_fus.begin() + size_t(row) * size_t(N_tot));
        }
        std::printf("  %-4s packed lora_up R=%d == R=1 row-by-row%s\n", row_same ? "ok" : "FAIL", rows, rt.c_str());
        g_fail += !row_same;
      }
      for (void* p : std::initializer_list<void*>{du, y_fus, y_per, y_tile, y_one}) CK(cudaFree(p));
    }
    for (int s = 0; s < 4; ++s) { A[s].release(); B[s].release(); }
  }

  // 2b. Padded-vocab head (b_cols > n_out, differing nb / code_stride4 / q8 stride, odd n_out):
  //     k_lora_up_packed & k_lora_up_tile_packed vs float64 ops::linear_lora_packed (Gate 1/2/4).
  {
    seed("lora packed padded vocab", 195, 320);
    constexpr int kVocabOut = 195, kVocabPad = 320, kK = 128, kR4 = 7, kR8 = 2;
    constexpr int kLdu = (kR4 + kR8 + 3) / 4 * 4;
    PackedMat A, B;
    A.build(kR4, kR8, kK, 0.25 / std::sqrt(double(kK)), true);
    B.build(kR4, kR8, kVocabPad, 0.25 / std::sqrt(double(kR4 + kR8)), true);
    LoraUp up_pad;
    up_pad.packed = true;
    up_pad.linears = 1;
    up_pad.n[0] = kVocabOut;
    up_pad.b_cols[0] = kVocabPad;
    up_pad.y_col[0] = 0;
    up_pad.rank[0] = kR4 + kR8;
    up_pad.scale[0] = 0.75f;
    up_pad.q4[0] = B.dq4;
    up_pad.s4[0] = B.ds4;
    up_pad.rank4[0] = kR4;
    up_pad.u_col4[0] = 0;
    up_pad.q8[0] = B.dq8;
    up_pad.s8[0] = B.ds8;
    up_pad.rank8[0] = kR8;
    up_pad.u_col8[0] = kR4;
    for (const int rows : {1, 8, 70}) {
      const std::string rt = " (padded vocab 195/320, R=" + std::to_string(rows) + ")";
      const Vec x = randv(size_t(rows) * size_t(kK));
      const Vec y0 = randv(size_t(rows) * size_t(kVocabOut));
      Vec y_ref = y0;
      ops::linear_lora_packed(x.data(), rows, kK, &A.v4, &B.v4, kR4, &A.v8, &B.v8, kR8, 0.75, kVocabOut, y_ref.data());
      Vec u_host(size_t(rows) * size_t(kLdu), 0.0);
      Vec u4(size_t(rows) * size_t(kR4), 0.0), u8(size_t(rows) * size_t(kR8), 0.0);
      ops::linear(x.data(), rows, kK, &A.v4, kR4, u4.data());
      ops::linear(x.data(), rows, kK, &A.v8, kR8, u8.data());
      for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < kR4; ++k) u_host[size_t(r) * kLdu + size_t(k)] = u4[size_t(r) * kR4 + size_t(k)];
        for (int k = 0; k < kR8; ++k) u_host[size_t(r) * kLdu + size_t(kR4 + k)] = u8[size_t(r) * kR8 + size_t(k)];
      }
      float *du = up(u_host), *y_rnd = up(y0), *y_tile = up(y0), *y_one = dev<float>(size_t(kVocabOut));
      lora_up(du, kLdu, up_pad, y_rnd, kVocabOut, rows, TL);
      lora_up_rows(du, kLdu, up_pad, y_tile, kVocabOut, rows, TL);
      const Vec got_rnd = down(y_rnd, y0.size());
      expect("packed padded-vocab lora_up_rows == lora_up" + rt, down(y_tile, y0.size()), got_rnd, 0);
      expect("packed padded-vocab lora_up vs float64" + rt, got_rnd, y_ref, 2e-5);
      if (rows > 1) {
        bool row_same = true;
        std::vector<float> y0_f32(static_cast<size_t>(kVocabOut));
        for (int row = 0; row < rows; ++row) {
          for (int j = 0; j < kVocabOut; ++j) y0_f32[size_t(j)] = float(y0[size_t(row) * size_t(kVocabOut) + size_t(j)]);
          CK(cuda_copy(y_one, y0_f32.data(), size_t(kVocabOut) * sizeof(float), cudaMemcpyHostToDevice));
          lora_up(du + size_t(row) * size_t(kLdu), kLdu, up_pad, y_one, kVocabOut, 1, TL);
          const Vec one = down(y_one, size_t(kVocabOut));
          row_same &= std::equal(one.begin(), one.end(), got_rnd.begin() + size_t(row) * size_t(kVocabOut));
        }
        std::printf("  %-4s packed padded-vocab lora_up R=%d == R=1%s\n", row_same ? "ok" : "FAIL", rows, rt.c_str());
        g_fail += !row_same;
      }
      for (void* p : std::initializer_list<void*>{du, y_rnd, y_tile, y_one}) CK(cudaFree(p));
    }
    A.release();
    B.release();
  }

  // 3. k_swiglu_lora_packed: arbitrary unpadded ranks (including r4=200+r8=1 > old 32 cap!), heterogeneous/one-sided
  //    gate/up, 8-bit-only, SiLU/exact/GeGLU, split3 and Q8; Gate 2 (0 ULP vs lora_up + swiglu_split) & Gate 4 (RT=8 == RT=1).
  {
    const size_t q8_bytes = scratch_bytes(32, 512, true, false, true, false, 0);
    unsigned char* q8_mem = dev<unsigned char>(q8_bytes);
    const Scratch sc_q8 = scratch_in(q8_mem, q8_bytes, 32, 512, true, false, 0);
    Launch Lq = TL;
    Lq.scratch = &sc_q8;

    struct GluPackedCase {
      const char* name;
      int I, g4, g8, u4, u8;
      float sg, su;
    };
    const GluPackedCase cases[] = {
        {"high-rank g200+1/u29+1", 256, 200, 1, 29, 1, 0.75f, 1.25f},
        {"mixed+q8only g3+1/u0+5", 192, 3, 1, 0, 5, 1.0f, 0.5f},
        {"gate-only g7+0/u0+0", 192, 7, 0, 0, 0, 1.0f, 0.0f},
        {"up-only g0+0/u1+1", 192, 0, 0, 1, 1, 0.0f, 0.625f},
    };
    for (const GluPackedCase& c : cases) {
      seed("lora packed glu", c.g4 * 100 + c.g8, c.u4 * 100 + c.u8);
      const int I = c.I;
      const int in4 = c.g4 + c.u4, in8 = c.g8 + c.u8, ldu = (in4 + in8 + 3) / 4 * 4;
      PackedMat Bg, Bu;
      if (c.g4 + c.g8 > 0) Bg.build(c.g4, c.g8, I, 0.25 / std::sqrt(double(c.g4 + c.g8)), true);
      if (c.u4 + c.u8 > 0) Bu.build(c.u4, c.u8, I, 0.25 / std::sqrt(double(c.u4 + c.u8)), true);
      for (const int rows : {1, 8, 24}) {
        const Vec u = randv(size_t(rows) * size_t(ldu)), gu = randv(size_t(rows) * size_t(2 * I));
        float *du = up(u), *g_ref = up(gu), *g_fus = up(gu);
        float *o_ref = dev<float>(size_t(rows) * size_t(I)), *o_fus = dev<float>(size_t(rows) * size_t(I)),
              *o_one = dev<float>(size_t(I));
        LoraUp up_ref;
        up_ref.packed = true;
        if (c.g4 + c.g8 > 0) {
          const int s = up_ref.linears++;
          up_ref.n[s] = I;
          up_ref.y_col[s] = 0;
          up_ref.rank[s] = c.g4 + c.g8;
          up_ref.scale[s] = c.sg;
          up_ref.q4[s] = Bg.dq4;
          up_ref.s4[s] = Bg.ds4;
          up_ref.rank4[s] = c.g4;
          up_ref.u_col4[s] = 0;
          up_ref.q8[s] = Bg.dq8;
          up_ref.s8[s] = Bg.ds8;
          up_ref.rank8[s] = c.g8;
          up_ref.u_col8[s] = in4;
        }
        if (c.u4 + c.u8 > 0) {
          const int s = up_ref.linears++;
          up_ref.n[s] = I;
          up_ref.y_col[s] = I;
          up_ref.rank[s] = c.u4 + c.u8;
          up_ref.scale[s] = c.su;
          up_ref.q4[s] = Bu.dq4;
          up_ref.s4[s] = Bu.ds4;
          up_ref.rank4[s] = c.u4;
          up_ref.u_col4[s] = c.g4;
          up_ref.q8[s] = Bu.dq8;
          up_ref.s8[s] = Bu.ds8;
          up_ref.rank8[s] = c.u8;
          up_ref.u_col8[s] = in4 + c.g8;
        }
        lora_up(du, ldu, up_ref, g_ref, 2 * I, rows, TL);

        LoraGlu lg;
        lg.u = du;
        lg.ldu = ldu;
        lg.packed = true;
        lg.gate_scale = c.sg;
        lg.gate_q4 = Bg.dq4;
        lg.gate_s4 = Bg.ds4;
        lg.gate_rank4 = c.g4;
        lg.gate_u_col4 = 0;
        lg.gate_q8 = Bg.dq8;
        lg.gate_s8 = Bg.ds8;
        lg.gate_rank8 = c.g8;
        lg.gate_u_col8 = in4;
        lg.up_scale = c.su;
        lg.up_q4 = Bu.dq4;
        lg.up_s4 = Bu.ds4;
        lg.up_rank4 = c.u4;
        lg.up_u_col4 = c.g4;
        lg.up_q8 = Bu.dq8;
        lg.up_s8 = Bu.ds8;
        lg.up_rank8 = c.u8;
        lg.up_u_col8 = in4 + c.g8;

        struct ActMode {
          const char* tag;
          int act;
          bool exact;
        };
        const ActMode modes[] = {
            {"silu", FLYX_MOE_SWIGLU, false},
            {"silu_exact", FLYX_MOE_SWIGLU, true},
            {"gelu", FLYX_MOE_GELU_TANH, false},
        };
        for (const ActMode& m : modes) {
          for (const bool q8 : {false, true}) {
            const std::string rt = std::string(" (") + c.name + ", " + m.tag + (q8 ? ", q8" : ", split") + ", R=" +
                                   std::to_string(rows) + ")";
            if (q8) poison_q8(sc_q8, size_t(rows) * size_t(I));
            swiglu_split(g_ref, 2 * I, I, rows, Lq, q8, o_ref, {}, m.act, m.exact);
            const Q8Rows q8_ref = q8 ? q8_rows_of(sc_q8, 0, rows, I, rows <= 16) : Q8Rows{};
            if (q8) poison_q8(sc_q8, size_t(rows) * size_t(I));
            swiglu_split(g_fus, 2 * I, I, rows, Lq, q8, o_fus, lg, m.act, m.exact);
            const Vec got_fus = down(o_fus, size_t(rows) * size_t(I));
            expect("packed LoraGlu == fusion=0" + rt, got_fus, down(o_ref, size_t(rows) * size_t(I)), 0);
            if (q8) {
              const bool q8_ok = q8_rows_of(sc_q8, 0, rows, I, rows <= 16) == q8_ref;
              std::printf("  %-4s packed LoraGlu Q8 bytes == fusion=0%s\n", q8_ok ? "ok" : "FAIL", rt.c_str());
              g_fail += !q8_ok;
            }
            if (rows > 1 && !q8 && m.act == FLYX_MOE_SWIGLU && !m.exact) {
              bool tile_same = true;
              for (int row = 0; row < rows; ++row) {
                LoraGlu lg1 = lg;
                lg1.u = du + size_t(row) * size_t(ldu);
                swiglu_split(g_fus + size_t(row) * size_t(2 * I), 2 * I, I, 1, Lq, false, o_one, lg1, m.act, m.exact);
                const Vec one = down(o_one, size_t(I));
                tile_same &= std::equal(one.begin(), one.end(), got_fus.begin() + size_t(row) * size_t(I));
              }
              std::printf("  %-4s packed LoraGlu RT=8 == RT=1 row invariance%s\n", tile_same ? "ok" : "FAIL",
                          rt.c_str());
              g_fail += !tile_same;
            }
          }
        }
        for (void* p : std::initializer_list<void*>{du, g_ref, g_fus, o_ref, o_fus, o_one}) CK(cudaFree(p));
      }
      Bg.release();
      Bu.release();
    }
    CK(cudaFree(q8_mem));
  }
}

// A sparse MoE's routed experts' adapters (backend_abi.h flyx_moe_block::lora): moe_lora_gate_up (gate's and up's
// second products, an expert's own b on the row's shared first product u) and moe_lora_down (down's first product, an
// expert's own a on its pair's activations, weighted by the routing) against ops/moe/ref.h's float64 moe_lora_gate_up
// and moe_lora_down on random routes; each row the bits it has alone (R).  Up's u and y columns after gate's, as the
// MoE layer keeps them.  Small experts, and Inkling-2-Mini's (8 of 128, intermediate 1152).  The rows of a
// round, and of a wide round (17 and FLYX_MAX_WIDE_ROWS), whose rows the generic MoE layer hands these kernels
// at once.
namespace {
void moe_lora_case(int E, int K, int I, int rg, int ru, int rd, float sg, float su, int rows) {
  seed("moe lora", rg * 100 + ru * 10 + rd, rows * 1000 + I);
  const std::string rt = " (" + std::to_string(K) + " of " + std::to_string(E) + " experts of " + std::to_string(I) +
                         ", ranks g=" + std::to_string(rg) + " u=" + std::to_string(ru) + " d=" + std::to_string(rd) +
                         ", " + std::to_string(rows) + " rows)";
  const int pairs = rows * K, ldu = rg + ru, ldy = 2 * I;
  Vec bg, bu, a;
  if (rg > 0) {
    bg = randv(size_t(E) * I * rg, 0.5 / std::sqrt(rg));
    round_bf16(bg);
  }
  if (ru > 0) {
    bu = randv(size_t(E) * I * ru, 0.5 / std::sqrt(ru));
    round_bf16(bu);
  }
  if (rd > 0) {
    a = randv(size_t(E) * rd * I, 1.0 / std::sqrt(I));
    round_bf16(a);
  }
  std::vector<int> ids(static_cast<size_t>(pairs));
  Vec ew(static_cast<size_t>(pairs));
  for (int row = 0; row < rows; ++row) {  // K distinct experts a row, weights as a router's
    std::vector<int> e(static_cast<size_t>(E));
    for (int i = 0; i < E; ++i) e[size_t(i)] = i;
    std::shuffle(e.begin(), e.end(), rng);
    for (int k = 0; k < K; ++k) {
      ids[size_t(row * K + k)] = e[size_t(k)];
      ew[size_t(row * K + k)] = std::uniform_real_distribution<double>(0.1, 1.0)(rng);
    }
  }
  const Vec u = ldu > 0 ? randv(size_t(rows) * ldu) : Vec{};
  const Vec y0 = randv(size_t(pairs) * ldy), x = randv(size_t(pairs) * I);
  int* d_ids = dev<int>(size_t(pairs));
  CK(cuda_copy(d_ids, ids.data(), sizeof(int) * size_t(pairs), cudaMemcpyHostToDevice));
  bf16* dbg = rg > 0 ? up_bf16(bg) : nullptr;
  bf16* dbu = ru > 0 ? up_bf16(bu) : nullptr;
  bf16* da = rd > 0 ? up_bf16(a) : nullptr;
  float* du = ldu > 0 ? up(u) : nullptr;
  float* dx = up(x);
  float* dew = up(ew);
  float* y1 = up(y0);
  float* y2 = up(y0);
  float* v1 = rd > 0 ? dev<float>(size_t(rows) * rd) : nullptr;
  float* v2 = rd > 0 ? dev<float>(size_t(rows) * rd) : nullptr;
  // gate's: u's columns from 0 (rank rg), y's from 0; up's: u's from rg (rank ru), y's from I; rank 0 skipped
  Vec want = y0;
  for (int p = 0; p < pairs; ++p) {
    if (rg > 0) {
      Vec uf(static_cast<size_t>(rg));
      for (int j = 0; j < rg; ++j) uf[size_t(j)] = double(float(u[size_t(p / K) * ldu + j]));
      ops::moe_lora_gate_up(uf.data(), rg, sg, bg.data(), ids[size_t(p)], I, want.data() + size_t(p) * ldy);
    }
    if (ru > 0) {
      Vec uf(static_cast<size_t>(ru));
      for (int j = 0; j < ru; ++j) uf[size_t(j)] = double(float(u[size_t(p / K) * ldu + rg + j]));
      ops::moe_lora_gate_up(uf.data(), ru, su, bu.data(), ids[size_t(p)], I, want.data() + size_t(p) * ldy + I);
    }
  }
  moe_lora_gate_up(du, ldu, d_ids, rows, K, dbg, rg, sg, dbu, ru, su, I, y1, ldy, 0);
  expect("moe_lora_gate_up, against float64" + rt, down(y1, want.size()), want, 2e-5);
  Vec wv(size_t(rows) * size_t(rd), 0.0);
  if (rd > 0) {
    for (int p = 0; p < pairs; ++p)
      ops::moe_lora_down(x.data() + size_t(p) * I, I, a.data(), ids[size_t(p)], double(float(ew[size_t(p)])), rd,
                         wv.data() + size_t(p / K) * rd);
    moe_lora_down(dx, I, d_ids, dew, rows, K, da, I, rd, v1, rd, 0);
    expect("moe_lora_down, against float64" + rt, down(v1, wv.size()), wv, 2e-5);
  }
  {  // each row alone: its bits
    const Vec all_y = down(y1, want.size());
    const Vec all_v = rd > 0 ? down(v1, wv.size()) : Vec{};
    for (int row = 0; row < rows; ++row) {
      moe_lora_gate_up(du ? du + size_t(row) * ldu : nullptr, ldu, d_ids + row * K, 1, K, dbg, rg, sg, dbu, ru, su, I,
                       y2 + size_t(row) * K * ldy, ldy, 0);
      if (rd > 0)
        moe_lora_down(dx + size_t(row) * K * I, I, d_ids + row * K, dew + row * K, 1, K, da, I, rd,
                      v2 + size_t(row) * rd, rd, 0);
    }
    const Vec one_y = down(y2, want.size());
    const Vec one_v = rd > 0 ? down(v2, wv.size()) : Vec{};
    const bool same = one_y == all_y && one_v == all_v;
    std::printf("  %-4s moe_lora_gate_up, moe_lora_down%s: every row the bits it has alone\n", same ? "ok" : "FAIL",
                rt.c_str());
    g_fail += !same;
  }
  for (void* q : std::initializer_list<void*>{d_ids, dbg, dbu, da, du, dx, dew, y1, y2, v1, v2}) CK(cudaFree(q));
}
}  // namespace

void test_moe_lora() {
  std::printf("routed experts' adapters (moe_lora_gate_up, moe_lora_down)\n");
  for (const int rows : {1, 5, 17, 40, FLYX_MAX_WIDE_ROWS}) {
    for (const int r : {8, 16}) {
      moe_lora_case(8, 3, 80, r, r, r, 1.5f, 1.5f, rows);
      moe_lora_case(128, 8, 1152, r, r, r, 1.5f, 1.5f, rows);  // Inkling-2-Mini's: 8 of 128, intermediate 1152
    }
    moe_lora_case(8, 3, 80, 5, 5, 5, 1.5f, 1.5f, rows);    // a rank no multiple of 8: b's rows a value at a time
    moe_lora_case(8, 3, 80, 5, 16, 8, 1.5f, 0.75f, rows);  // heterogeneous ranks and scales across gate and up
    moe_lora_case(8, 3, 80, 16, 3, 8, 2.0f, 0.5f, rows);   // mult-of-8 gate beside non-mult-of-8 up
    moe_lora_case(8, 3, 80, 8, 0, 8, 1.5f, 0.f, rows);     // gate-only (up skipped, b_up nullptr)
    moe_lora_case(8, 3, 80, 0, 16, 0, 0.f, 1.25f, rows);   // up-only (gate skipped, b_gate nullptr)
  }
}

}  // namespace flyx::optest
