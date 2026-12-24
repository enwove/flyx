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
    CK(cudaMemcpy(parts.data() + p * count, sc.plane(p, rows, n, "the test"), count * sizeof(uint16_t),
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
        CK(cudaMemcpy(ref_hi.data(), sc.plane(0, R, H, "ref"), cnt * 2, cudaMemcpyDeviceToHost));
        for (int p = 0; p < 3; ++p) CK(cudaMemset(sc.plane(p, R, H, "clr"), 0xA5, cnt * 2));
        rmsnorm_split(dx, H, dw, 1.f, 1e-6f, R, H, Ls, false, nullptr, /*hi_only=*/true);
        CK(cudaMemcpy(got_hi.data(), sc.plane(0, R, H, "got"), cnt * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_mid.data(), sc.plane(1, R, H, "got"), cnt * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_lo.data(), sc.plane(2, R, H, "got"), cnt * 2, cudaMemcpyDeviceToHost));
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
    CK(cudaMemcpy(mx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(my, hy.data(), hy.size() * 4, cudaMemcpyHostToDevice));
    round_rows_bf16(mx, ldm, nm, many, 0);
    add_rows_bf16(mx, ldm, my, ldm, nm, many, 0);
    CK(cudaGetLastError());
    std::vector<float> got_m(hx.size());
    CK(cudaMemcpy(got_m.data(), mx, got_m.size() * 4, cudaMemcpyDeviceToHost));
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
      float *act = dev<float>(size_t(rows) * H);
      float *part = dev<float>(attention_partial_floats(rows, nh, hd, kRoundSplits));
      kv16 *dK = up_f16(randv(size_t(total) * nkv * hd)), *dV = up_f16(randv(size_t(total) * nkv * hd));
      DevParams* P = params(ctx);
      for (const bool gated : {false, true}) {
        const float* gate = gated ? dg : nullptr;
        const std::string gt = gated ? "attention_split (gated) in 8 bits" : "attention_split in 8 bits";
        attention_split(dq, dK, dV, nh, nkv, hd, rows, true, 0, sc, P, gate, H, act, H, part, kRoundSplits, TL);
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
      }
      for (void* p : std::initializer_list<void*>{dq, dg, act, part, dK, dV, P}) CK(cudaFree(p));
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
        lora_down(h, H, da, r, H, float(scale), u1, r, rows, TL);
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
        lora_down_round(dx, K, da, n, K, u1, n, rows, 0);
        expect("lora_down_round, against float64" + rt, down(u1, want.size()), want, 2e-5);
        lora_down_rows(dx, K, da, n, K, u2, n, rows, part, part_rows, 0);
        lora_down_rows(dx, K, da, n, K, u3, n, rows, nullptr, 0, 0);
        expect("lora_down_rows, against float64" + rt, down(u2, want.size()), want, 2e-5);
        expect("lora_down_rows: split over K the bits of one pass" + rt, down(u2, want.size()),
               down(u3, want.size()), 0);
        {  // a round's rows: each the bits it has alone
          const Vec all = down(u1, want.size());
          bool same = true;
          for (int row = 0; row < rows; ++row) {
            lora_down_round(dx + size_t(row) * K, K, da, n, K, u3, n, 1, 0);
            const Vec one = down(u3, size_t(n));
            same &= std::equal(one.begin(), one.end(), all.begin() + size_t(row) * n);
          }
          std::printf("  %-4s lora_down_round%s: every row the bits it has alone\n", same ? "ok" : "FAIL", rt.c_str());
          g_fail += !same;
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
        lu.linears = 1;
        float *y1 = up(y0), *y2 = up(y0), *y3 = dev<float>(N);
        lora_up(u1, n, r, scale, lu, y1, N, rows, TL);
        expect("lora_up, against float64" + rt, down(y1, wy.size()), wy, 2e-5);
        if (rows > 16) {
          lora_up_rows(u1, n, r, scale, lu, y2, N, rows, TL);
          expect("lora_up_rows, against float64" + rt, down(y2, wy.size()), wy, 2e-5);
        }
        {
          const Vec all = down(y1, wy.size());
          bool same = true;
          for (int row = 0; row < rows; ++row) {
            const Vec base(y0.begin() + size_t(row) * N, y0.begin() + size_t(row + 1) * N);
            CK(cudaMemcpy(y3, std::vector<float>(base.begin(), base.end()).data(), sizeof(float) * N,
                          cudaMemcpyHostToDevice));
            lora_up(u1 + size_t(row) * n, n, r, scale, lu, y3, N, 1, TL);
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
        two.linears = 2;
        lora_up(u1, n, r, scale, two, g2, 2 * I, rows, TL);
        swiglu_split(g2, 2 * I, I, rows, TL, false, o2);
        LoraGlu lg;
        lg.u = u1;
        lg.ldu = n;
        lg.gate = dbg;
        lg.up = dbu;
        lg.rank = r;
        lg.scale = scale;
        swiglu_split(g1, 2 * I, I, rows, TL, false, o1, lg);
        expect("swiglu_split with LoraGlu: lora_up's bits, then the SwiGLU" + rt, down(o1, size_t(rows) * I),
               down(o2, size_t(rows) * I), 0);
        for (void* p : std::initializer_list<void*>{dx, u1, u2, u3, y1, y2, y3, dbg, dbu, g1, g2, o1, o2})
          CK(cudaFree(p));
      }
      for (void* p : std::initializer_list<void*>{da, db, part}) CK(cudaFree(p));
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
  CK(cudaMemcpy(d_ids, ids.data(), sizeof(int) * size_t(pairs), cudaMemcpyHostToDevice));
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
