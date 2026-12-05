// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: the rest of a layer: rmsnorm and the fused producers.
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

namespace {
// Raw bits of the bf16 rows that the skinny GEMM's staging or the RMS producer left in the skinny GEMM scratch for rows
// x n (its first plane).
std::vector<uint16_t> split_bits(int rows, int n) {
  const size_t count = size_t(rows) * n;
  std::vector<uint16_t> bits(count);
  CK(cudaMemcpy(bits.data(), TL.scratch->plane(0, rows, n, "the test"), count * sizeof(uint16_t),
                cudaMemcpyDeviceToHost));
  return bits;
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
  std::vector<uint16_t> rows16;
  Vec generic;
};

// The producer's two layouts against the generic layer's: rmsnorm a row at a time, then the staging each of the two
// GEMMs runs on those float32 rows (blocks_stage; gemm_skinny's rounding to bf16), byte for byte.
DualRows dual_rows_as_staged(const Vec& x, int ldx, const Vec& w, float offset, float eps, int rows, int n,
                             const std::string& tag) {
  const int cols = 8;
  const size_t count = size_t(rows) * n;
  float *dx = up(x), *dw = up(w), *h = dev<float>(count), *y = dev<float>(size_t(rows) * cols);
  bf16* weight = up_bf16(randv(size_t(cols) * n));
  const Scratch& sc = *TL.scratch;
  CK(cudaMemset(sc.q8, 0x80, count));
  CK(cudaMemset(sc.q8_scale, 0xff, count / 32 * sizeof(float)));
  CK(cudaMemset(sc.q8_sums, 0xff, count / 16 * sizeof(float)));
  CK(cudaMemset(sc.plane(0, rows, n, "the test"), 0xff, count * sizeof(bf16)));
  rmsnorm_q8_split(dx, ldx, dw, offset, eps, rows, n, TL);
  DualRows got{q8_rows(rows, n), split_bits(rows, n), {}};

  for (int r = 0; r < rows; ++r)
    rmsnorm(dx + size_t(r) * ldx, ldx, dw, offset, eps, h + size_t(r) * n, n, 1, n, TL.st);
  got.generic = down(h, count);
  blocks_stage(h, n, n, rows, TL, true);
  const bool same_q8 = got.q8 == q8_rows(rows, n);
  gemm_skinny(h, n, weight, cols, n, y, cols, rows, false, TL);
  const bool same_rows = got.rows16 == split_bits(rows, n);
  std::printf("  %-4s dual-layout RMSNorm: Q8 codes, scales and half sums vs blocks_stage%s\n",
              same_q8 ? "ok" : "FAIL", tag.c_str());
  std::printf("  %-4s dual-layout RMSNorm: the bf16 rows vs the skinny GEMM's own%s\n", same_rows ? "ok" : "FAIL",
              tag.c_str());
  g_fail += !same_q8 + !same_rows;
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
    expect("dual-layout RMSNorm against float64 (the generic layer's float32 rows)" + tag, got.generic, want, 1e-5);
    // A different RMS sum order can land on opposite sides of a Q8 tie.  Check Q8 on the normalized floats in that
    // case; the exact-inverse row checks the entire producer directly against the float64 reference.
    const bool ref_q8 = got.q8 == reference_round_q8(rows == 1 ? want : got.generic, n);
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
  {  // in place (EAGLE-4's taps), 1..16 rows of more than one spread block: the bits of the rows normed elsewhere
    float *dw = up(w), *dx = up(x), *din = up(x), *dy = dev<float>(x.size());
    rmsnorm(dx, n, dw, 1.f, 1e-6f, dy, n, rows, n, 0);
    rmsnorm(din, n, dw, 1.f, 1e-6f, din, n, rows, n, 0);
    expect("in place: the rows' bits", down(din, x.size()), down(dy, x.size()), 0);
  }
  both_layouts(16, 5408, test_rmsnorm_q8_split);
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
}

// Rule 2 at the kernel level: a fused producer (writing the next GEMM's input
// already rounded) followed by the GEMM that reads it gives the bits of the
// generic producer and GEMM, for decode rows (split input) and prefill rows
// (bf16 input), with bf16 and NVFP4 weights; for a round's rows past 16 (Launch::round_rows: gemm()'s, these shapes
// on k_gemm_skinny_mt, and every compiled k_gemm_skinny_fold configuration on the producer's rows) with bf16
// weights; both layouts of the planes.  The generic GEMM stages its own input where the producer writes it and the
// GEMM after it reads it (the skinny GEMMs' plane up to 16 rows, the prefill GEMM's, a round's too, past them), so
// that input is poisoned between the two (NaN in bf16; in 8 bits integers of -128, which no rounding gives, and NaN
// scales and sums), and the producer's own rows are held to the generic producer's: in bf16 rows_to_bf16's of its
// float32 rows, in 8 bits blocks_stage's.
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
  const Scratch& sc = *TL.scratch;
  for (int rows : {1, 5, 16, 40, 64}) {
    const std::string tag = " (" + std::to_string(rows) + " rows" + layout + ")";
    float *y1 = dev<float>(size_t(rows) * N), *y2 = dev<float>(size_t(rows) * N);
    auto same = [&](const std::string& what) {
      expect(what + tag, down(y2, size_t(rows) * N), down(y1, size_t(rows) * N), 0);
    };
    // The bf16 rows of K values a producer leaves for gemm_presplit and gemm_fp4_presplit (split_out), poisoned.
    auto presplit = [&](int K) { return rows <= 16 ? sc.plane(0, rows, K, "the test") : sc.abuf; };
    auto poison = [&](int K) { CK(cudaMemset(presplit(K), 0xff, size_t(rows) * K * sizeof(bf16))); };
    auto poison8 = [&](int K) {  // ... and in 8 bits (a round's with each 16's sum)
      CK(cudaMemset(sc.q8, 0x80, size_t(rows) * K));
      CK(cudaMemset(sc.q8_scale, 0xff, size_t(rows) * K / 32 * sizeof(float)));
      if (rows <= 16) CK(cudaMemset(sc.q8_sums, 0xff, size_t(rows) * K / 16 * sizeof(float)));
    };
    // what the producer wrote there: rows_to_bf16's of the generic producer's float32 rows f [rows][K]
    auto rows_of = [&](const float* f, int K, const std::string& what) {
      expect_same(what + tag, bf16_rows_of(presplit(K), f, K, rows, K));
    };
    {  // rmsnorm -> a projection
      float *x = up(randv(size_t(rows) * H)), *h = dev<float>(size_t(rows) * H);
      rmsnorm(x, H, dwn, 1.f, 1e-6f, h, H, rows, H, 0);
      gemm(h, H, bg, N, H, y1, N, rows, false, TL);
      poison(H);
      rmsnorm_split(x, H, dwn, 1.f, 1e-6f, rows, H, TL);
      rows_of(h, H, "rmsnorm_split's bf16 rows: rmsnorm's");
      gemm_presplit(bg, N, H, y2, N, rows, false, TL);
      same("rmsnorm, bf16 GEMM");
      gemm_fp4(h, H, fg.q, fg.s, fg.rs, N, H, y1, N, rows, false, TL);
      poison(H);
      rmsnorm_split(x, H, dwn, 1.f, 1e-6f, rows, H, TL);
      gemm_fp4_presplit(fg.q, fg.s, fg.rs, N, H, y2, N, rows, false, TL);
      same("rmsnorm, NVFP4 GEMM");
      blocks_stage(h, H, H, rows, TL, true);
      const Q8Rows staged = q8_rows(rows, H);
      gemm_blocks_staged(qg, H, y1, N, rows, false, TL);
      poison8(H);
      rmsnorm_split(x, H, dwn, 1.f, 1e-6f, rows, H, TL, true);
      const bool same8 = q8_rows(rows, H) == staged;
      std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL", ("rmsnorm in 8 bits: blocks_stage's rows" + tag).c_str());
      g_fail += !same8;
      gemm_blocks_staged(qg, H, y2, N, rows, false, TL);
      same("rmsnorm in 8 bits, Q4_K GEMM");
      // ... and rmsnorm's float32 rows beside the 8 bits (also: a bf16 GEMM under Launch::parts2 or parts3 reads them)
      float* also = dev<float>(size_t(rows) * H);
      CK(cudaMemset(also, 0xff, size_t(rows) * H * sizeof(float)));
      poison8(H);
      rmsnorm_split(x, H, dwn, 1.f, 1e-6f, rows, H, TL, true, also);
      const bool also8 = q8_rows(rows, H) == staged;
      std::printf("  %-4s %-48s\n", also8 ? "ok" : "FAIL",
                  ("rmsnorm in 8 bits beside float32 rows: blocks_stage's" + tag).c_str());
      g_fail += !also8;
      expect("rmsnorm_split's float32 rows beside its 8 bits: rmsnorm's" + tag, down(also, size_t(rows) * H),
             down(h, size_t(rows) * H), 0);
    }
    {  // SwiGLU -> the down projection
      float *gu = up(randv(size_t(rows) * 2 * I)), *act = dev<float>(size_t(rows) * I);
      swiglu(gu, 2 * I, I, act, I, rows, 0);
      gemm(act, I, bi, N, I, y1, N, rows, false, TL);
      poison(I);
      swiglu_split(gu, 2 * I, I, rows, TL);
      rows_of(act, I, "swiglu_split's bf16 rows: swiglu's");
      gemm_presplit(bi, N, I, y2, N, rows, false, TL);
      same("SwiGLU, bf16 GEMM");
      gemm_fp4(act, I, fi.q, fi.s, fi.rs, N, I, y1, N, rows, false, TL);
      poison(I);
      swiglu_split(gu, 2 * I, I, rows, TL);
      gemm_fp4_presplit(fi.q, fi.s, fi.rs, N, I, y2, N, rows, false, TL);
      same("SwiGLU, NVFP4 GEMM");
      blocks_stage(act, I, I, rows, TL, true);
      const Q8Rows staged = q8_rows(rows, I);
      gemm_blocks_staged(qi, I, y1, N, rows, false, TL);
      poison8(I);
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
      poison(vd);
      gdn_gated_norm_split(o, z, vd, dgw, 1e-6f, rows, gd, TL);
      rows_of(g, vd, "gdn_gated_norm_split's bf16 rows: gdn_gated_norm's");
      gemm_presplit(bv, N, vd, y2, N, rows, true, TL);
      same("gated norm, bf16 GEMM (accumulate)");
      gemm_fp4(g, vd, fv.q, fv.s, fv.rs, N, vd, y1, N, rows, false, TL);
      poison(vd);
      gdn_gated_norm_split(o, z, vd, dgw, 1e-6f, rows, gd, TL);
      gemm_fp4_presplit(fv.q, fv.s, fv.rs, N, vd, y2, N, rows, false, TL);
      same("gated norm, NVFP4 GEMM");
      blocks_stage(g, vd, vd, rows, TL, true);
      const Q8Rows staged = q8_rows(rows, vd);
      gemm_blocks_staged(qv, vd, y1, N, rows, false, TL);
      poison8(vd);
      gdn_gated_norm_split(o, z, vd, dgw, 1e-6f, rows, gd, TL, true);
      const bool same8 = q8_rows(rows, vd) == staged;
      std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL", ("gated norm in 8 bits: blocks_stage's rows" + tag).c_str());
      g_fail += !same8;
      gemm_blocks_staged(qv, vd, y2, N, rows, false, TL);
      same("gated norm in 8 bits, Q4_K GEMM");
    }
    if (rows > 16) {  // a round's rows: the producers' bf16 rows for the bf16 GEMMs of 17..64 rows
      Launch LR = TL;
      LR.round_rows = true;
      // ... on every compiled k_gemm_skinny_fold configuration too (x null: those rows), y2 from y2's values first
      auto same_folds = [&](const bf16* w, int K, bool acc, const std::vector<float>& before, const std::string& what) {
        bool all = true;
        for (int c = 0; c < kFoldConfigCount; ++c) {
          if (!gemm_fold_cfg_compiled(c)) continue;
          CK(cudaMemcpy(y2, before.data(), before.size() * 4, cudaMemcpyHostToDevice));
          gemm_skinny_fold_cfg(c, nullptr, K, w, N, K, y2, N, rows, acc, LR);
          all &= same_bytes(y2, y1, before.size() * 4);
        }
        expect_same(what + tag, all);
      };
      const std::vector<float> zeros(size_t(rows) * N, 0.f);
      float *x = up(randv(size_t(rows) * H)), *h = dev<float>(size_t(rows) * H);
      rmsnorm(x, H, dwn, 1.f, 1e-6f, h, H, rows, H, 0);
      gemm(h, H, bg, N, H, y1, N, rows, false, LR);
      poison(H);
      rmsnorm_split(x, H, dwn, 1.f, 1e-6f, rows, H, LR);
      rows_of(h, H, "a round's rmsnorm_split bf16 rows: rmsnorm's");
      gemm_presplit(bg, N, H, y2, N, rows, false, LR);
      same("a round's rmsnorm, bf16 GEMM");
      same_folds(bg, H, false, zeros, "a round's rmsnorm, bf16 GEMM, every k_gemm_skinny_fold configuration");
      float *gu = up(randv(size_t(rows) * 2 * I)), *act = dev<float>(size_t(rows) * I);
      swiglu(gu, 2 * I, I, act, I, rows, 0);
      gemm(act, I, bi, N, I, y1, N, rows, false, LR);
      poison(I);
      swiglu_split(gu, 2 * I, I, rows, LR);
      rows_of(act, I, "a round's swiglu_split bf16 rows: swiglu's");
      gemm_presplit(bi, N, I, y2, N, rows, false, LR);
      same("a round's SwiGLU, bf16 GEMM");
      same_folds(bi, I, false, zeros, "a round's SwiGLU, bf16 GEMM, every k_gemm_skinny_fold configuration");
      float *o = up(randv(size_t(rows) * vd)), *z = up(randv(size_t(rows) * vd)), *g = dev<float>(size_t(rows) * vd);
      gdn_gated_norm(o, z, vd, dgw, 1e-6f, g, rows, gd, 0);
      const std::vector<float> resid = as_f32(randv(size_t(rows) * N));  // a residual the projection adds to
      CK(cudaMemcpy(y1, resid.data(), resid.size() * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(y2, resid.data(), resid.size() * 4, cudaMemcpyHostToDevice));
      gemm(g, vd, bv, N, vd, y1, N, rows, true, LR);
      poison(vd);
      gdn_gated_norm_split(o, z, vd, dgw, 1e-6f, rows, gd, LR);
      rows_of(g, vd, "a round's gdn_gated_norm_split bf16 rows: gdn_gated_norm's");
      gemm_presplit(bv, N, vd, y2, N, rows, true, LR);
      same("a round's gated norm, bf16 GEMM (accumulate)");
      same_folds(bv, vd, true, resid, "a round's gated norm, bf16 GEMM (accumulate), every k_gemm_skinny_fold "
                                      "configuration");
      for (float* p : {x, h, gu, act, o, z, g}) CK(cudaFree(p));
    }
  }
}

}  // namespace

void test_fused_producers() {
  std::printf("fused producers\n");
  both_layouts(64, 512, fused_producers);  // the widest rows it runs, 64
}

// A linear with a low-rank adapter (ABI 43, a V-LoRA: lora_down, then gemm on its product, accumulating): against
// ops::linear in float64 on the inputs rounded to bf16 as the GEMMs take them (1..16 rows: the skinny kernels, where
// K % 32 == 0, else gemm_rows on float32 inputs: rank 16's u; a prefill pass's: the tensor cores), u included.  Scale
// 1 (bifill-dv's) and another.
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
        // the float64 reference on the normed rows the GPU made, rounded to bf16 as the GEMMs take them
        Vec hn = down(h, size_t(rows) * H), want(size_t(rows) * N);
        round_bf16(hn);
        ops::linear(hn.data(), rows, H, &tw, N, want.data());
        Vec u(size_t(rows) * r), d(want.size());
        ops::linear(hn.data(), rows, H, &ta, r, u.data());
        for (double& v : u) v = double(float(v)) * scale;  // u as the GPU holds it: float32, then the scale
        // A GEMM that takes u in bf16: the reference rounds the u the GPU made, not its own.  A float32 sum in
        // another order can sit on the other side of a bf16 tie (one product 8e-5 off on sm_80 to sm_89, where sm_90
        // and sm_100 summed the other way); u itself is held to float64 first.
        const Vec gu = down(u1, u.size());
        expect("the adapter's product u, against float64" + rt, gu, u, 2e-5);
        u = gu;
        if (rows > 16 || r % 32 == 0) round_bf16(u);
        ops::linear(u.data(), rows, r, &tb, N, d.data());
        for (size_t i = 0; i < want.size(); ++i) want[i] += d[i];
        expect("a linear and its adapter, against float64" + rt, down(y1, want.size()), want, 2e-5);
      }
    }
}

// An adapter's own kernels (linear_lora on float32 rows): lora_down_round and lora_down_rows (u = x a^T, unscaled)
// and lora_up / lora_up_rows (y += (u scale) b^T) against float64; a round's kernels a row's bits alone (R);
// lora_down_rows split over K (part, rows <= part_rows) the bits of its one-pass grid; the SwiGLU taking the second
// products (LoraGlu) lora_up's bits added before swiglu_split.  K a multiple of 256 and one past it by 64.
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
      for (const int rows : {1, 3, 16, 40, 128, 200}) {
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

}  // namespace flyx::optest
