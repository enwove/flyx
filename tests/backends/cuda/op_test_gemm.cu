// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: bf16 GEMMs: every path against linear, and the SwiGLU epilogue.
#include "tests/backends/cuda/op_test.cuh"

#include <set>
#include <utility>

#include "flyx/gemm_tables.inc"

namespace flyx::optest {

void test_gemm() {
  std::printf("gemm\n");
  seed("gemm");
  struct S { int rows, N, K; };
  for (S s : {S{1, 200, 256}, S{3, 77, 64}, S{4, 48, 16}, S{17, 64, 24}, S{16, 300, 512}, S{17, 130, 96},
              S{64, 64, 2560}, S{200, 333, 136}}) {
    Vec x = randv(size_t(s.rows) * s.K), w = randv(size_t(s.N) * s.K, 1.0 / std::sqrt(s.K)), y0 = randv(size_t(s.rows) * s.N);
    std::vector<uint16_t> store;
    auto t = view_of(w, &store, s.N, s.K);
    Vec want(size_t(s.rows) * s.N), want16(want.size()), want2(want.size());
    ops::linear(x.data(), s.rows, s.K, &t, s.N, want.data());
    ops::linear_a16(x.data(), s.rows, s.K, &t, s.N, want16.data());  // the tensor-core paths take bf16 inputs
    ops::linear_a16x2(x.data(), s.rows, s.K, &t, s.N, want2.data());  // gemm_skinny2: two bf16 parts
    Vec want_acc = want, want16_acc = want16, want2_acc = want2;
    for (size_t i = 0; i < want.size(); ++i) want_acc[i] += y0[i], want16_acc[i] += y0[i], want2_acc[i] += y0[i];
    float* dx = up(x);
    bf16* dw = up_bf16(w);
    float* dy = up(y0);
    std::string tag = std::to_string(s.rows) + "x" + std::to_string(s.N) + "x" + std::to_string(s.K);
    gemm_rows(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, false, 0);
    expect("rows path " + tag, down(dy, want.size()), want, 2e-5);
    CK(cudaMemcpy(dy, std::vector<float>(y0.begin(), y0.end()).data(), y0.size() * 4, cudaMemcpyHostToDevice));
    gemm_rows(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, true, 0);
    expect("rows path accumulate " + tag, down(dy, want.size()), want_acc, 2e-5);
    gemm_mma(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, false, 0);
    expect("tensor-core path (bf16 inputs) " + tag, down(dy, want.size()), want16, 2e-5);
    if (s.K % 32 == 0) {
      gemm_tc(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, false, TL);
      expect("pipelined tensor-core path (bf16 inputs) " + tag, down(dy, want.size()), want16, 2e-5);
      CK(cudaMemcpy(dy, std::vector<float>(y0.begin(), y0.end()).data(), y0.size() * 4, cudaMemcpyHostToDevice));
      gemm_tc(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, true, TL);
      const Vec acc0 = down(dy, want.size());
      expect("pipelined accumulate " + tag, acc0, want16_acc, 2e-5);
      for (int c = 1; c < kTcConfigs; ++c) {
        if (!gemm_tc_cfg_runs(c, false)) continue;
        CK(cudaMemcpy(dy, std::vector<float>(y0.begin(), y0.end()).data(), y0.size() * 4, cudaMemcpyHostToDevice));
        gemm_tc(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, true, TL, c);
        expect("pipelined configuration " + std::to_string(c) + ": same bits " + tag, down(dy, want.size()), acc0, 0);
      }
    }
    if (s.rows <= 16 && s.K % 32 == 0) {
      gemm_skinny(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, false, TL);
      expect("skinny tensor-core path (bf16 inputs) " + tag, down(dy, want.size()), want16, 2e-5);
      CK(cudaMemcpy(dy, std::vector<float>(y0.begin(), y0.end()).data(), y0.size() * 4, cudaMemcpyHostToDevice));
      gemm_skinny(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, true, TL);
      expect("skinny accumulate " + tag, down(dy, want.size()), want16_acc, 2e-5);
      gemm_skinny3(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, false, TL);
      expect("the head's skinny path (three bf16 parts) " + tag, down(dy, want.size()), want, 2e-5);
      gemm_skinny2(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, false, TL);
      expect("the skinny path on two bf16 parts " + tag, down(dy, want.size()), want2, 2e-5);
      CK(cudaMemcpy(dy, std::vector<float>(y0.begin(), y0.end()).data(), y0.size() * 4, cudaMemcpyHostToDevice));
      gemm_skinny2(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, true, TL);
      expect("two bf16 parts, accumulate " + tag, down(dy, want.size()), want2_acc, 2e-5);
      // The float32 rows as gemm_skinny2 reads them: in place, a row stride of their own (a producer's buffer).
      const int ld = s.K + 8;
      Vec xs(size_t(s.rows) * ld, 1e30);
      for (int r = 0; r < s.rows; ++r) std::copy_n(x.begin() + size_t(r) * s.K, s.K, xs.begin() + size_t(r) * ld);
      float* dxs = up(xs);
      gemm_skinny2(dxs, ld, dw, s.N, s.K, dy, s.N, s.rows, false, TL);
      expect("two bf16 parts, rows " + std::to_string(ld) + " apart " + tag, down(dy, want.size()), want2, 2e-5);
      CK(cudaFree(dxs));
    }
  }
  // K not a multiple of 8 must be rejected cleanly before launching any vectorized 16-byte load kernel.
  {
    const int rows = 17, N = 32, K = 12;
    float* dx = dev<float>(size_t(rows) * K);
    bf16* dw = dev<bf16>(size_t(N) * K);
    float* dy = dev<float>(size_t(rows) * N);
    auto rejects = [&](auto fn) {
      try {
        fn();
        return false;
      } catch (const std::logic_error&) {
        return true;
      }
    };
    const bool ok = rejects([&] { gemm_rows(dx, K, dw, N, K, dy, N, rows, false, 0); }) &&
                    rejects([&] { gemm_mma(dx, K, dw, N, K, dy, N, rows, false, 0); }) &&
                    rejects([&] { gemm(dx, K, dw, N, K, dy, N, rows, false, TL); });
    std::printf("  %-4s small K=12 rejected cleanly by gemm_rows, gemm_mma and gemm\n", ok ? "ok" : "FAIL");
    g_fail += !ok;
  }
  // A row's result must not depend on the other rows (plain decoding == verification).
  {
    const int N = 1000, K = 2560;
    Vec x = randv(size_t(16) * K), w = randv(size_t(N) * K, 1.0 / std::sqrt(K));
    float* dx = up(x);
    bf16* dw = up_bf16(w);
    float* d16 = dev<float>(size_t(16) * N);
    float* d1 = dev<float>(N);
    gemm_skinny(dx, K, dw, N, K, d16, N, 16, false, TL);
    bool same = true;
    for (int r : {0, 5, 9, 15}) {
      gemm_skinny(dx + size_t(r) * K, K, dw, N, K, d1, N, 1, false, TL);
      Vec a = down(d16 + size_t(r) * N, N), b = down(d1, N);
      same &= a == b;
    }
    for (int cfg = 0; cfg < kSkinnyConfigs; ++cfg) {  // every compiled tuning configuration gives the same bits
      if (gemm_skinny_cfg_compiled(cfg, 1, false)) {
        gemm_skinny_cfg(cfg, dx, K, dw, N, K, d1, N, 1, false, TL);
        same &= down(d1, N) == down(d16, N);
      }
      if (gemm_skinny_cfg_compiled(cfg, 16, false)) {  // 16 rows (a split configuration's last block adds them)
        float* d16c = dev<float>(size_t(16) * N);
        gemm_skinny_cfg(cfg, dx, K, dw, N, K, d16c, N, 16, false, TL);
        same &= down(d16c, size_t(16) * N) == down(d16, size_t(16) * N);
      }
    }
    std::printf("  %-4s skinny: a row's result does not depend on the row count or the configuration\n",
                same ? "ok" : "FAIL");
    g_fail += !same;
    // The head's kernel (three parts): the same, its configurations those the w12 rules reach (split 1).
    bool head = true;
    gemm_skinny3(dx, K, dw, N, K, d16, N, 16, false, TL);
    for (int r : {0, 5, 9, 15}) {
      gemm_skinny3(dx + size_t(r) * K, K, dw, N, K, d1, N, 1, false, TL);
      head &= down(d16 + size_t(r) * N, N) == down(d1, N);
    }
    for (int cfg = 0; cfg < kSkinnyConfigs; ++cfg) {
      if (kBf16Configs[cfg].split > 1) continue;
      for (int rows : {1, 16}) {
        if (!gemm_skinny_cfg_compiled(cfg, rows, true)) continue;
        float* dc = dev<float>(size_t(rows) * N);
        gemm_skinny3_cfg(cfg, dx, K, dw, N, K, dc, N, rows, false, TL);
        head &= down(dc, size_t(rows) * N) == down(d16, size_t(rows) * N);
        CK(cudaFree(dc));
      }
    }
    std::printf("  %-4s the head's skinny path: a row's result does not depend on the row count or the configuration\n",
                head ? "ok" : "FAIL");
    g_fail += !head;
    // Two parts (gemm_skinny2): the same, in every compiled configuration of split 1 (the bf16x2 rules' among them).
    bool two = true;
    float* d2 = dev<float>(size_t(16) * N);
    gemm_skinny2(dx, K, dw, N, K, d2, N, 16, false, TL);
    for (int r : {0, 5, 9, 15}) {
      gemm_skinny2(dx + size_t(r) * K, K, dw, N, K, d1, N, 1, false, TL);
      two &= down(d2 + size_t(r) * N, N) == down(d1, N);
    }
    for (int cfg = 0; cfg < kSkinnyConfigs; ++cfg) {
      if (kBf16Configs[cfg].split > 1) continue;
      for (int rows : {1, 16}) {
        if (!gemm_skinny_cfg_compiled(cfg, rows, true)) continue;
        float* dc = dev<float>(size_t(rows) * N);
        gemm_skinny2_cfg(cfg, dx, K, dw, N, K, dc, N, rows, false, TL);
        two &= down(dc, size_t(rows) * N) == down(d2, size_t(rows) * N);
        CK(cudaFree(dc));
      }
    }
    std::printf("  %-4s two bf16 parts: a row's result does not depend on the row count or the configuration\n",
                two ? "ok" : "FAIL");
    g_fail += !two;
    CK(cudaFree(d2));
  }
}

// A round's GEMM of more than 16 rows (Launch::round_rows: a wide round's, up to FLYX_MAX_WIDE_ROWS; gemm() takes a
// linear's bf16 weights so, regions/linear.cpp): every row the bits it has alone, plain and accumulating, for bf16
// weights (k_gemm_skinny_mt, every configuration in the 1..16-row kernel's 16 chunks, on the rows staged in bf16 and,
// in a scratch of 16 rows, on the float32 rows; the dispatch; with option row_gemms the row path, which tiles itself),
// NVFP4 weights (gemm_fp4_rows: up to four tiles a weight decode) and gemm_rows called directly; the round's against
// linear_a16.  The same rows without the flag (a prefill pass: the tensor cores, bf16 inputs) differ: what the tiles
// keep a round from.  A drafting pass's (Launch::draft: k_gemm_skinny_mt in K's chunks) against linear_a16, every
// configuration, the same bits run to run.  More than 64 rows (DSpine's walk: one launch, 64 a grid row): every row
// the bits it has alone too.
void test_gemm_round() {
  std::printf("a round's GEMM of more than 16 rows\n");
  struct S { int N, K; };
  // MiniCPM5-1B's q|k|v and down projections, and K not a multiple of 64 (bf16 only: NVFP4's skinny kernel needs it)
  for (S s : {S{2560, 1536}, S{1536, 4608}, S{333, 96}}) {
    seed("gemm round", s.N, s.K);
    const int most = 240;  // FLYX_MAX_WIDE_ROWS, and DSpine's walk past it (15 rows of 16 candidates)
    const Vec x = randv(size_t(most) * s.K), y0 = randv(size_t(most) * s.N);
    float *dx = up(x), *dy = dev<float>(size_t(most) * s.N), *d1 = dev<float>(s.N);
    bf16* dw = up_bf16(randv(size_t(s.N) * s.K, 1.0 / std::sqrt(s.K)));
    std::vector<uint8_t> Qh(size_t(s.N) * s.K / 2), Sh(size_t(s.N) * s.K / 16);
    for (auto& b : Qh) b = uint8_t(rng());
    for (auto& b : Sh) b = uint8_t(0x28 + rng() % 0x18);
    Vec rsv(s.N);
    for (auto& v : rsv) v = 0.01 + 0.01 * double(rng() % 1000) / 1000.0;
    uint8_t *dq = dev<uint8_t>(Qh.size()), *ds = dev<uint8_t>(Sh.size());
    CK(cudaMemcpy(dq, Qh.data(), Qh.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, Sh.data(), Sh.size(), cudaMemcpyHostToDevice));
    float* drs = up(rsv);
    static KernelOptions row_opts;
    row_opts.row_gemms = true;
    Launch LR = TL, LRR = TL, LF = TL, L2 = TL, LR2 = TL;
    LR.round_rows = true;
    LRR.round_rows = true;
    LRR.opt = &row_opts;
    L2.parts2 = LR2.parts2 = LR2.round_rows = true;  // a model with routed experts: two bf16 parts
    // A scratch of 16 rows stages none past them: k_gemm_skinny_mt on the float32 rows, rounded as it loads them.
    const size_t fbytes = scratch_bytes(16, s.K);
    unsigned char* fmem = dev<unsigned char>(fbytes);
    const Scratch fsc = scratch_in(fmem, fbytes, 16, s.K);
    LF.scratch = &fsc;
    auto set_y = [&](int rows) {
      CK(cudaMemcpy(dy, std::vector<float>(y0.begin(), y0.begin() + size_t(rows) * s.N).data(),
                    size_t(rows) * s.N * 4, cudaMemcpyHostToDevice));
    };
    // run(rows, accumulate) of the path into dy; one(r, accumulate) of row r alone into d1 (y0's row r first).
    auto same_as_one = [&](const char* what, int rows, auto run, auto one) {
      bool same = true;
      for (bool acc : {false, true}) {
        set_y(rows);
        run(rows, acc);
        const Vec all = down(dy, size_t(rows) * s.N);
        for (int r = 0; r < rows; ++r) {
          CK(cudaMemcpy(d1, std::vector<float>(y0.begin() + size_t(r) * s.N, y0.begin() + size_t(r + 1) * s.N).data(),
                        size_t(s.N) * 4, cudaMemcpyHostToDevice));
          one(r, acc);
          const Vec a = down(d1, s.N);
          same &= std::equal(a.begin(), a.end(), all.begin() + size_t(r) * s.N);
        }
      }
      std::printf("  %-4s %s %d x %d, %d rows: every row the bits it has alone\n", same ? "ok" : "FAIL", what, s.N,
                  s.K, rows);
      g_fail += !same;
    };
    std::vector<uint16_t> wstore;
    const Vec wv = down_bf16(dw, size_t(s.N) * s.K);
    const flyx_tensor_view wt = view_of(wv, &wstore, s.N, s.K);
    for (int rows : {17, 31, 32, 33, 48, 64}) {
      same_as_one("bf16 (the round's dispatch)", rows,
                  [&](int n, bool acc) { gemm(dx, s.K, dw, s.N, s.K, dy, s.N, n, acc, LR); },
                  [&](int r, bool acc) { gemm(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, acc, TL); });
      {
        Vec want(size_t(rows) * s.N);
        ops::linear_a16(x.data(), rows, s.K, &wt, s.N, want.data());
        gemm(dx, s.K, dw, s.N, s.K, dy, s.N, rows, false, LR);
        expect("  the round's rows (bf16 inputs) " + std::to_string(rows) + " rows " + std::to_string(s.N) + "x" +
                   std::to_string(s.K),
               down(dy, want.size()), want, 2e-5);
      }
      for (int c = 0; c < kMtConfigCount && s.K % 32 == 0; ++c) {
        if (kMtConfigs[c].chunks != 16 || !gemm_mt_cfg_compiled(c)) continue;
        for (const Launch* l : {&TL, &LF}) {
          const std::string what = "bf16 k_gemm_skinny_mt " + std::to_string(c) +
                                   (l == &LF ? " on the float32 rows" : " on rows staged in bf16");
          same_as_one(what.c_str(), rows,
                      [&](int n, bool acc) { gemm_skinny_mt_cfg(c, dx, s.K, dw, s.N, s.K, dy, s.N, n, acc, *l); },
                      [&](int r, bool acc) { gemm(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, acc, TL); });
        }
      }
      if (s.K % 32 == 0) {  // two parts (Launch::parts2), a round's rows 16 at a time
        same_as_one("bf16 on two parts (the round's dispatch)", rows,
                    [&](int n, bool acc) { gemm(dx, s.K, dw, s.N, s.K, dy, s.N, n, acc, LR2); },
                    [&](int r, bool acc) { gemm(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, acc, L2); });
        Vec want(size_t(rows) * s.N);
        ops::linear_a16x2(x.data(), rows, s.K, &wt, s.N, want.data());
        gemm(dx, s.K, dw, s.N, s.K, dy, s.N, rows, false, LR2);
        expect("  the round's rows (two bf16 parts) " + std::to_string(rows) + " rows " + std::to_string(s.N) + "x" +
                   std::to_string(s.K),
               down(dy, want.size()), want, 2e-5);
      }
      same_as_one("bf16, option row_gemms", rows,
                  [&](int n, bool acc) { gemm(dx, s.K, dw, s.N, s.K, dy, s.N, n, acc, LRR); },
                  [&](int r, bool acc) { gemm(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, acc, LRR); });
      same_as_one("gemm_rows", rows,
                  [&](int n, bool acc) { gemm_rows(dx, s.K, dw, s.N, s.K, dy, s.N, n, acc, 0); },
                  [&](int r, bool acc) { gemm_rows(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, acc, 0); });
      if (s.K % 64 == 0)
        same_as_one("nvfp4 (gemm_fp4_rows)", rows,
                    [&](int n, bool acc) { gemm_fp4_rows(dx, s.K, dq, ds, drs, s.N, s.K, dy, s.N, n, acc, LR); },
                    [&](int r, bool acc) {
                      gemm_fp4(dx + size_t(r) * s.K, s.K, dq, ds, drs, s.N, s.K, d1, s.N, 1, acc, TL);
                    });
    }
    for (int rows : {65, 100, 240}) {
      if (s.K % 32) break;  // k_gemm_skinny_mt's spans
      same_as_one("bf16 (the round's dispatch, one launch)", rows,
                  [&](int n, bool acc) { gemm(dx, s.K, dw, s.N, s.K, dy, s.N, n, acc, LR); },
                  [&](int r, bool acc) { gemm(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, acc, TL); });
      for (int c = 0; c < kMtConfigCount; ++c) {
        if (kMtConfigs[c].chunks != 16 || !gemm_mt_cfg_compiled(c)) continue;
        for (const Launch* l : {&TL, &LF}) {
          const std::string what = "bf16 k_gemm_skinny_mt " + std::to_string(c) + ", one launch" +
                                   (l == &LF ? " on the float32 rows" : " on rows staged in bf16");
          same_as_one(what.c_str(), rows,
                      [&](int n, bool acc) { gemm_skinny_mt_cfg(c, dx, s.K, dw, s.N, s.K, dy, s.N, n, acc, *l); },
                      [&](int r, bool acc) { gemm(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, acc, TL); });
        }
      }
    }
    // A prefill pass of the same rows: the tensor cores (bf16 inputs), not the bits of a row alone.
    const int rows = 32;
    gemm(dx, s.K, dw, s.N, s.K, dy, s.N, rows, false, TL);
    const Vec pre = down(dy, size_t(rows) * s.N);
    int differ = 0;
    for (int r = 0; r < rows; ++r) {
      gemm(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, false, TL);
      const Vec a = down(d1, s.N);
      differ += !std::equal(a.begin(), a.end(), pre.begin() + size_t(r) * s.N);
    }
    std::printf("  %-4s bf16 %d x %d, a prefill pass of %d rows: %d rows' bits differ from the row alone\n",
                differ > 0 ? "ok" : "FAIL", s.N, s.K, rows, differ);
    g_fail += differ == 0;
    if (s.K % 32 == 0) {  // a drafting pass: bf16 inputs, against linear_a16; each configuration the same bits again
      std::vector<uint16_t> store;
      const Vec w = down_bf16(dw, size_t(s.N) * s.K);
      auto t = view_of(w, &store, s.N, s.K);
      Launch LD = TL;
      LD.draft = true;
      for (int n : {17, 32, 48, 64}) {
        Vec want(size_t(n) * s.N);
        ops::linear_a16(x.data(), n, s.K, &t, s.N, want.data());
        const std::string tag = std::to_string(n) + " rows " + std::to_string(s.N) + "x" + std::to_string(s.K);
        gemm(dx, s.K, dw, s.N, s.K, dy, s.N, n, false, LD);
        expect("bf16 drafting pass (bf16 inputs) " + tag, down(dy, want.size()), want, 2e-5);
        bool again = true;
        for (int c = 0; c < kMtConfigCount; ++c) {
          if (!gemm_mt_cfg_compiled(c)) continue;
          gemm_skinny_mt_cfg(c, dx, s.K, dw, s.N, s.K, dy, s.N, n, false, TL);
          const Vec a = down(dy, want.size());
          expect("  k_gemm_skinny_mt " + std::to_string(c) + " " + tag, a, want, 2e-5);
          gemm_skinny_mt_cfg(c, dx, s.K, dw, s.N, s.K, dy, s.N, n, false, TL);
          again &= a == down(dy, want.size());
        }
        std::printf("  %-4s every configuration: the same bits run to run, %s\n", again ? "ok" : "FAIL",
                    tag.c_str());
        g_fail += !again;
        // Weights on the same bf16 rows in one launch (gemm_draft, as DV's canvas pass groups them): each its own
        // columns of the input, plain, accumulating and in bf16, the bits of each launched alone.
        Vec x2(size_t(n) * 2 * s.K);
        for (int r = 0; r < n; ++r)
          for (int k = 0; k < 2 * s.K; ++k)
            x2[size_t(r) * 2 * s.K + k] = x[size_t(k < s.K ? r : (r + 1) % n) * s.K + k % s.K];
        float* dx2 = up(x2);
        float *ya = dev<float>(size_t(n) * s.N), *yb = dev<float>(size_t(n) * s.N);
        bf16* yc = dev<bf16>(size_t(n) * s.N);
        auto run = [&](std::initializer_list<int> which) {
          CK(cudaMemcpy(yb, std::vector<float>(y0.begin(), y0.begin() + size_t(n) * s.N).data(), size_t(n) * s.N * 4,
                        cudaMemcpyHostToDevice));
          const MtOut outs[3] = {MtOut{dw, ya, nullptr, s.N, s.N, 0, 0, 0}, MtOut{dw, yb, nullptr, s.N, s.N, s.K, 1, 0},
                                 MtOut{dw, nullptr, yc, s.N, s.N, 0, 0, 0}};
          MtGroups g;
          for (int i : which) g.g[g.n++] = outs[i];
          gemm_draft(stage_bf16(dx2, 2 * s.K, n, 2 * s.K, TL), 2 * s.K, s.K, g, n, TL);
        };
        run({0, 1, 2});
        const Vec ga = down(ya, size_t(n) * s.N), gb = down(yb, size_t(n) * s.N), gc = down_bf16(yc, size_t(n) * s.N);
        run({0});
        bool grouped = ga == down(ya, size_t(n) * s.N);
        run({1});
        grouped &= gb == down(yb, size_t(n) * s.N);
        run({2});
        grouped &= gc == down_bf16(yc, size_t(n) * s.N);
        for (size_t i = 0; i < ga.size(); ++i) {
          const double rounded = __bfloat162float(__float2bfloat16_rn(float(ga[i])));
          grouped &= rounded == gc[i];
        }
        expect("  gemm_draft, the first weight " + tag, ga, want, 2e-5);
        std::printf("  %-4s gemm_draft: three weights in one launch, each the bits it has alone (bf16 out: its "
                    "sums rounded), %s\n", grouped ? "ok" : "FAIL", tag.c_str());
        g_fail += !grouped;
        for (void* p : std::initializer_list<void*>{dx2, ya, yb, yc}) CK(cudaFree(p));
      }
    }
    for (void* p : std::initializer_list<void*>{dx, dy, d1, dw, dq, ds, drs, fmem}) CK(cudaFree(p));
  }
}

// A round's GEMM of 17..64 rows on k_gemm_skinny_fold (bf16_fold): every compiled configuration (either load) gives
// the bits of k_gemm_skinny_mt's 16-chunk configurations (so every row the bits it has alone, test_gemm_round) at every
// row count 1..64, plain and accumulating, on x staged by the launch and on the scratch's bf16 rows (x null: a fused
// producer's, test_fused_producers); on K of whole 1024s (the 27B's 5120), chunks of unequal pairs (1536, 2080), an odd
// span count (96) and columns no configuration's tile divides; a plain launch's output poisoned first (NaN), the
// reference's otherwise (0x7f bytes), so a value either leaves unwritten differs.  And the dispatch of each table with
// bf16_fold rules (gemm(), a round's rows) on its smallest such shape: every row the bits it has alone.
void test_gemm_fold() {
  std::printf("a round's GEMM of more than 16 rows on k_gemm_skinny_fold\n");
  namespace t = tables;
  // A release build compiles the configurations the tables of the loaded code's architecture reach (kReachBf16Fold):
  // none where none of those tables has bf16_fold rules, and the checks of every configuration skip.
#if defined(FLYX_TUNE_CANDIDATES) && !FLYX_TUNE_CANDIDATES
  const bool none_here = t::kReachBf16Fold[t::arch_bucket(compiled_arch())] == 0;
#else
  const bool none_here = false;
#endif
  if (none_here)
    std::printf("  skip every configuration: none compiled for the loaded code (sm_%d), whose tables have no bf16_fold "
                "rules\n", compiled_arch());
  int mt = -1;  // a compiled k_gemm_skinny_mt configuration of 16 chunks
  for (int c = 0; c < kMtConfigCount && mt < 0; ++c)
    if (kMtConfigs[c].chunks == 16 && gemm_mt_cfg_compiled(c)) mt = c;
  struct S { int N, K; };
  for (S s : {S{1000, 5120}, S{2560, 1536}, S{333, 96}, S{77, 2080}}) {
    if (none_here) break;
    seed("gemm fold", s.N, s.K);
    const Vec x = randv(size_t(64) * s.K), y0 = randv(size_t(64) * s.N);
    float *dx = up(x), *dy = dev<float>(size_t(64) * s.N), *dr = dev<float>(size_t(64) * s.N);
    bf16* dw = up_bf16(randv(size_t(s.N) * s.K, 1.0 / std::sqrt(s.K)));
    const std::vector<float> f0 = as_f32(y0);
    int configs = 0, wrong = 0;
    for (int c = 0; c < kFoldConfigCount; ++c) {
      if (!gemm_fold_cfg_compiled(c)) continue;
      ++configs;
      for (int rows = 1; rows <= 64; ++rows)
        for (bool acc : {false, true})
          for (bool staged : {true, false}) {
            const size_t n = size_t(rows) * s.N;
            if (acc) {
              CK(cudaMemcpy(dr, f0.data(), n * 4, cudaMemcpyHostToDevice));
              CK(cudaMemcpy(dy, f0.data(), n * 4, cudaMemcpyHostToDevice));
            } else {
              CK(cudaMemset(dr, 0x7f, n * 4));
              CK(cudaMemset(dy, 0xff, n * 4));
            }
            gemm_skinny_mt_cfg(mt, dx, s.K, dw, s.N, s.K, dr, s.N, rows, acc, TL);  // stages x in the scratch
            gemm_skinny_fold_cfg(c, staged ? dx : nullptr, s.K, dw, s.N, s.K, dy, s.N, rows, acc, TL);
            wrong += !same_bytes(dy, dr, n * 4);
          }
    }
    std::printf("  %-4s %d x %d: %d configurations, rows 1..64, plain and accumulating, staged and the scratch's "
                "rows: k_gemm_skinny_mt's bits (%d wrong)\n", wrong == 0 && configs > 0 ? "ok" : "FAIL", s.N, s.K,
                configs, wrong);
    g_fail += wrong != 0 || configs == 0;
    for (void* p : std::initializer_list<void*>{dx, dy, dr, dw}) CK(cudaFree(p));
  }
  // The dispatch: each table with bf16_fold rules whose kernels this build has for the device, on its smallest such
  // shape, a round's rows through gemm(): every row the bits the 1..16-row kernel gives it alone.
  for (int tuning = 0; tuning < t::kSkuCount; ++tuning) {
    if (!gemm_tuning_compiled_for(tuning, compiled_arch())) continue;
    int N = 0, K = 0;
    for (int i = 0; i < t::kRuleCount; ++i) {
      const auto& r = t::kRules[i];
      if (r.sku == tuning && r.fmt == 5 && (!N || size_t(r.n) * r.k < size_t(N) * K)) N = r.n, K = r.k;
    }
    if (!N) continue;
    seed("gemm fold dispatch", N, K);
    static KernelOptions o;
    o.tuning = tuning;
    Launch LR = TL;
    LR.round_rows = true;
    LR.opt = &o;
    Launch L1 = TL;
    L1.opt = &o;
    const Vec x = randv(size_t(64) * K);
    float *dx = up(x), *dy = dev<float>(size_t(64) * N), *d1 = dev<float>(N);
    bf16* dw = up_bf16(randv(size_t(N) * K, 1.0 / std::sqrt(K)));
    int folds = 0, wrong = 0;
    for (int rows = 17; rows <= 64; ++rows) {
      folds += gemm_config(tuning, 5, N, K, rows) >= 0;
      gemm(dx, K, dw, N, K, dy, N, rows, false, LR);
      for (int r = 0; r < rows; ++r) {
        gemm(dx + size_t(r) * K, K, dw, N, K, d1, N, 1, false, L1);
        wrong += !same_bytes(d1, dy + size_t(r) * N, size_t(N) * 4);
      }
    }
    std::printf("  %-4s table %s, %d x %d, rows 17..64 (%d on bf16_fold rules): every row the bits it has alone (%d "
                "rows wrong)\n", wrong == 0 ? "ok" : "FAIL", t::kSkus[tuning].name, N, K, folds, wrong);
    g_fail += wrong != 0;
    for (void* p : std::initializer_list<void*>{dx, dy, d1, dw}) CK(cudaFree(p));
  }
  // A table's bf16_fold rules serve its own GPU alone: a table that inherits it runs its shapes on k_gemm_skinny_mt.
  int inherited = 0;
  for (int tuning = 0; tuning < t::kSkuCount; ++tuning)
    for (int s = t::kSkus[tuning].parent; s >= 0; s = t::kSkus[s].parent)
      for (int i = 0; i < t::kRuleCount; ++i) {
        const auto& r = t::kRules[i];
        if (r.sku != s || r.fmt != 5) continue;
        bool own = false;
        for (int j = 0; j < t::kRuleCount; ++j)
          own |= t::kRules[j].sku == tuning && t::kRules[j].fmt == 5 && t::kRules[j].n == r.n && t::kRules[j].k == r.k;
        inherited += !own && gemm_config(tuning, 5, r.n, r.k, r.lo) >= 0;
      }
  std::printf("  %-4s a table's bf16_fold rules: none taken by the tables that inherit it (%d taken)\n",
              inherited == 0 ? "ok" : "FAIL", inherited);
  g_fail += inherited != 0;
}

// A drafting pass's GEMMs (DV's canvas) under every tuning table (the defaults and each GPU's): the K partition is
// K's alone (gemm_draft_chunks) at every row count of 17..64, whatever the shape; and the weights gemm_draft takes in
// one launch, of other shapes than the first (MiniCPM5-1B's canvas groups, which run in the first weight's tile and
// unroll), each give the bits gemm() of a drafting pass gives it alone (what option fusion=0 runs): plain,
// accumulating and rounded to bf16.
void test_gemm_draft_tables() {
  std::printf("a drafting pass's GEMMs under every tuning table\n");
  std::vector<int> tunings = {-1};
  const std::string names = gemm_tuning_names();
  for (size_t i = 0; i < names.size();) {
    const size_t e = std::min(names.find(", ", i), names.size());
    if (const int t = gemm_tuning_named(names.substr(i, e - i).c_str()); t >= 0) tunings.push_back(t);
    i = e + 2;
  }
  struct S { int N, K; };
  int wrong = 0, checked = 0;
  for (int t : tunings)
    for (S s : {S{2560, 1536}, S{768, 1536}, S{2048, 256}, S{256, 256}, S{1536, 2048}, S{256, 2048}, S{1536, 256},
                S{9216, 1536}, S{512, 1536}, S{4608, 256}, S{1536, 4608}, S{256, 4608}, S{130560, 1536}, S{333, 96},
                S{4096, 4096}, S{2560, 9728}})
      for (int rows = 17; rows <= 64; ++rows, ++checked) {
        const int c = gemm_config(t, 4, s.N, s.K, rows);
        wrong += c < 0 || c >= kMtConfigCount || kMtConfigs[c].chunks != gemm_draft_chunks(s.K);
      }
  std::printf("  %-4s %zu tables, %d shapes and row counts: a drafting pass's GEMM in its K's chunks (%d, %d from "
              "K = 4096), %d not\n", wrong == 0 ? "ok" : "FAIL", tunings.size(), checked, gemm_draft_chunks(32),
              gemm_draft_chunks(4096), wrong);
  g_fail += wrong != 0;
  // The launches: under the tables whose kernels this build has for the GPU (a release build: those of its
  // architecture, gemm_tuning_compiled_for; every table otherwise).
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  const size_t every = tunings.size();
  tunings.erase(std::remove_if(tunings.begin(), tunings.end(),
                               [&](int t) { return !gemm_tuning_compiled_for(t, prop.major * 10 + prop.minor); }),
                tunings.end());

  // MiniCPM5-1B's canvas launches (layers.cpp, dv_context): a weight's out in float32, plain or accumulating, and an
  // adapter's a rounded to bf16; the adapters' b, each from its own columns of the rows.
  struct W { int N, x_col; bool acc, b16; };
  struct G { const char* what; int K, ldx; std::vector<W> w; };
  const G groups[] = {{"w_in with a_qkv", 1536, 1536, {{2560, 0, false, false}, {768, 0, false, true}}},
                      {"b of q, k and v", 256, 768, {{2048, 0, true, false}, {256, 256, true, false},
                                                     {256, 512, true, false}}},
                      {"w_out with a_o", 2048, 2048, {{1536, 0, true, false}, {256, 0, false, true}}},
                      {"w_gu with a_gu", 1536, 1536, {{9216, 0, false, false}, {512, 0, false, true}}},
                      {"b of gate and up", 256, 512, {{4608, 0, true, false}, {4608, 256, true, false}}},
                      {"w_down with a_down", 4608, 4608, {{1536, 0, true, false}, {256, 0, false, true}}}};
  std::vector<KernelOptions> per_table(tunings.size());
  for (const G& gr : groups) {
    seed("gemm draft tables", gr.K, gr.ldx, int(gr.w.size()));
    const int most = 64;
    const Vec x = randv(size_t(most) * gr.ldx);
    float* dx = up(x);
    std::vector<bf16*> dw;
    std::vector<float*> y, y1;
    std::vector<bf16*> y16;
    std::vector<Vec> y0;
    for (const W& w : gr.w) {
      dw.push_back(up_bf16(randv(size_t(w.N) * gr.K, 1.0 / std::sqrt(gr.K))));
      y0.push_back(randv(size_t(most) * w.N));
      y.push_back(dev<float>(size_t(most) * w.N));
      y1.push_back(dev<float>(size_t(most) * w.N));
      y16.push_back(dev<bf16>(size_t(most) * w.N));
    }
    bool same = true;
    for (size_t ti = 0; ti < tunings.size(); ++ti) {
      per_table[ti].tuning = tunings[ti];
      Launch L = TL, LD = TL;
      L.opt = LD.opt = &per_table[ti];
      LD.draft = true;
      for (int rows : {17, 32, 48, 64}) {
        auto start = [&](size_t i, float* p) {
          CK(cudaMemcpy(p, std::vector<float>(y0[i].begin(), y0[i].begin() + size_t(rows) * gr.w[i].N).data(),
                        size_t(rows) * gr.w[i].N * 4, cudaMemcpyHostToDevice));
        };
        MtGroups g;
        for (size_t i = 0; i < gr.w.size(); ++i) {
          const W& w = gr.w[i];
          start(i, y[i]);
          g.g[g.n++] = MtOut{dw[i], w.b16 ? nullptr : y[i], w.b16 ? y16[i] : nullptr, w.N, w.N, w.x_col, int(w.acc), 0};
        }
        gemm_draft(stage_bf16(dx, gr.ldx, rows, gr.ldx, L), gr.ldx, gr.K, g, rows, L);
        for (size_t i = 0; i < gr.w.size(); ++i) {
          const W& w = gr.w[i];
          start(i, y1[i]);
          gemm(dx + w.x_col, gr.ldx, dw[i], w.N, gr.K, y1[i], w.N, rows, w.acc, LD);
          Vec alone = down(y1[i], size_t(rows) * w.N);
          if (w.b16)
            for (double& v : alone) v = __bfloat162float(__float2bfloat16_rn(float(v)));
          const Vec grouped = w.b16 ? down_bf16(y16[i], alone.size()) : down(y[i], alone.size());
          if (grouped != alone) {
            same = false;
            std::printf("       %s, weight %zu (%d x %d), table %s, %d rows: other bits than alone\n", gr.what, i, w.N,
                        gr.K, tunings[ti] < 0 ? "defaults" : gemm_tuning_name(tunings[ti]), rows);
          }
        }
      }
    }
    std::printf("  %-4s gemm_draft, %s (K %d): each weight the bits of a drafting pass's gemm() alone, %zu of %zu "
                "tables (those compiled for this GPU), 17, 32, 48 and 64 rows\n", same ? "ok" : "FAIL", gr.what, gr.K,
                tunings.size(), every);
    g_fail += !same;
    CK(cudaFree(dx));
    for (size_t i = 0; i < gr.w.size(); ++i)
      for (void* p : std::initializer_list<void*>{dw[i], y[i], y1[i], y16[i]}) CK(cudaFree(p));
  }
}

// The W4A4 prefill GEMM: activations quantized as the host does it (same
// codes, scales and row factors, bit for bit), the product against float64 of
// the quantized operands, and (reported) against the unquantized activations.
// The prefill gate|up GEMM with SwiGLU in its epilogue against the GEMM into
// float32 and swiglu_split: the same bits for bf16 and NVFP4 weights, every
// configuration, and W4A4 when the device has it; then the next GEMM on its
// rows against the same GEMM on swiglu_split's.
void test_gemm_glu(int M, int I, int K) {
  std::printf("SwiGLU in the gate|up GEMM (%d rows, I %d, K %d)\n", M, I, K);
  seed("gemm glu", M, I, K);
  const int N = 2 * I, H = 64;
  const Scratch& sc = *TL.scratch;
  Vec x = randv(size_t(M) * K);
  std::vector<uint16_t> xb(x.size());
  for (size_t i = 0; i < x.size(); ++i) xb[i] = to_bf16(x[i]);
  auto stage = [&] { CK(cudaMemcpy(sc.abuf, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice)); };
  bf16* dw = up_bf16(randv(size_t(N) * K, 0.1));
  bf16* dw2 = up_bf16(randv(size_t(H) * I, 0.1));  // the next GEMM: [H, I]
  std::vector<uint8_t> Qh(size_t(N) * K / 2), Sh(size_t(N) * K / 16);
  for (auto& b : Qh) b = uint8_t(rng());
  for (auto& b : Sh) b = uint8_t(0x28 + rng() % 0x18);
  Vec rsv(N);
  for (auto& v : rsv) v = 0.01 + 0.01 * double(rng() % 1000) / 1000.0;
  uint8_t *dq = dev<uint8_t>(Qh.size()), *ds = dev<uint8_t>(Sh.size());
  CK(cudaMemcpy(dq, Qh.data(), Qh.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(ds, Sh.data(), Sh.size(), cudaMemcpyHostToDevice));
  float* drs = up(rsv);
  float *dy = dev<float>(size_t(M) * N), *dz1 = dev<float>(size_t(M) * H), *dz2 = dev<float>(size_t(M) * H);
  const size_t n = size_t(M) * I;
  auto run = [&](const char* what, bool fp4, int cfg, const Launch& L) {
    stage();
    gemm_glu_staged(fp4 ? nullptr : dw, fp4 ? dq : nullptr, ds, drs, I, K, M, L, cfg);
    const Vec fused = down_bf16(sc.glu, n);
    stage();
    if (fp4) gemm_fp4_presplit(dq, ds, drs, N, K, dy, N, M, false, L);
    else gemm_presplit(dw, N, K, dy, N, M, false, L);
    swiglu_split(dy, N, I, M, L);  // into abuf
    expect(std::string(what) + ": same bits as the GEMM and swiglu_split", fused, down_bf16(sc.abuf, n), 0);
    gemm_on_glu(dw2, nullptr, nullptr, nullptr, H, I, dz1, H, M, false, L);  // glu rows
    gemm_presplit(dw2, H, I, dz2, H, M, false, L);                          // abuf rows, the same values
    expect(std::string(what) + ", next GEMM: same bits", down(dz1, size_t(M) * H), down(dz2, size_t(M) * H), 0);
  };
  for (int c = 0; c < kTcConfigs; ++c) {
    if (gemm_tc_cfg_runs(c, false)) run(("bf16 weights, configuration " + std::to_string(c)).c_str(), false, c, TL);
    if (gemm_tc_cfg_runs(c, true)) run(("nvfp4 weights, configuration " + std::to_string(c)).c_str(), true, c, TL);
  }
  if (gemm_w4a4_supported() && K % 128 == 0) {
    static KernelOptions o;
    o.prefill_fp4 = true;
    Launch L4 = TL;
    L4.opt = &o;
    run("nvfp4 weights, W4A4", true, -1, L4);
    // NVFP4 inputs from float32 rows (a scratch with af32): the gate|up GEMM leaves bf16 SwiGLU rows and their
    // maxima; the same bits as the W4A4 GEMM into float32 and swiglu_split, every configuration; the next GEMM on
    // them as on swiglu_split's rows
    const size_t bytes = scratch_bytes(M, K, true, true);
    const Scratch s4 = scratch_in(dev<unsigned char>(bytes), bytes, M, K, true, true);
    L4.scratch = &s4;
    std::vector<float> xf(x.size());
    for (size_t i = 0; i < x.size(); ++i) xf[i] = float(x[i]);
    CK(cudaMemcpy(s4.af32, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
    quantize_rows_nvfp4(s4.af32, K, M, K, s4.q4, s4.q4_scale, s4.q4_inv, 0);
    gemm_w4a4(s4.q4, s4.q4_scale, s4.q4_inv, dq, ds, drs, N, K, dy, N, M, false, 0);
    swiglu_split(dy, N, I, M, TL);  // into TL's abuf
    const Vec want = down_bf16(sc.abuf, n);
    Vec want_max(M, 0.0);
    for (size_t i = 0; i < n; ++i) want_max[i / I] = std::max(want_max[i / I], std::fabs(want[i]));
    for (int cfg = -1; cfg < 5; ++cfg) {
      const std::string what = "W4A4 from float32 rows, " + (cfg < 0 ? std::string("gemm_glu_staged")
                                                                      : "configuration " + std::to_string(cfg));
      if (cfg < 0) gemm_glu_staged(nullptr, dq, ds, drs, I, K, M, L4);
      else gemm_w4a4(s4.q4, s4.q4_scale, s4.q4_inv, dq, ds, drs, N, K, nullptr, 0, M, false, 0, cfg, s4.glu,
                     s4.glu_amax);
      expect(what + ": SwiGLU rows, same bits as the GEMM and swiglu_split", down_bf16(s4.glu, n), want, 0);
      expect(what + ": each row's largest magnitude", down(s4.glu_amax, M), want_max, 0);
      if (cfg >= 0) continue;
      gemm_on_glu(dw2, nullptr, nullptr, nullptr, H, I, dz1, H, M, false, L4);  // glu rows, bf16 weights
      gemm_presplit(dw2, H, I, dz2, H, M, false, TL);                           // abuf rows, the same values
      expect(what + ", next GEMM: same bits", down(dz1, size_t(M) * H), down(dz2, size_t(M) * H), 0);
    }
    if (I % 128 == 0) {
      // bf16 gate|up weights beside NVFP4 down weights that take NVFP4 inputs: the gate|up GEMM leaves bf16 SwiGLU
      // rows without their maxima, and the down GEMM rounds them as the generic path does from the same rows in
      // float32 (gemm_fp4_tc)
      std::vector<uint8_t> Qd(size_t(H) * I / 2), Sd(size_t(H) * I / 16);
      for (auto& b : Qd) b = uint8_t(rng());
      for (auto& b : Sd) b = uint8_t(0x28 + rng() % 0x18);
      Vec rsd(H);
      for (auto& v : rsd) v = 0.01 + 0.01 * double(rng() % 1000) / 1000.0;
      uint8_t *dqd = dev<uint8_t>(Qd.size()), *dsd = dev<uint8_t>(Sd.size());
      CK(cudaMemcpy(dqd, Qd.data(), Qd.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dsd, Sd.data(), Sd.size(), cudaMemcpyHostToDevice));
      float* drsd = up(rsd);
      gemm_glu_staged(dw, nullptr, nullptr, nullptr, I, K, M, L4);
      gemm_on_glu(nullptr, dqd, dsd, drsd, H, I, dz1, H, M, false, L4);
      const Vec glu = down_bf16(s4.glu, n);
      const std::vector<float> glu32(glu.begin(), glu.end());
      float* dg = dev<float>(glu32.size());
      CK(cudaMemcpy(dg, glu32.data(), glu32.size() * 4, cudaMemcpyHostToDevice));
      gemm_fp4_tc(dg, I, dqd, dsd, drsd, H, I, dz2, H, M, false, L4);
      expect("bf16 gate|up weights, W4A4 down weights: the generic path's bits", down(dz1, size_t(M) * H),
             down(dz2, size_t(M) * H), 0);
    }
  }
}

namespace {
// Values in [-span, span) from a hash of the index and the seed (inputs too large to draw on the host).
__device__ __forceinline__ float hashed(size_t i, uint32_t seed, float span) {
  uint32_t h = uint32_t(i) * 2654435761u ^ (seed + uint32_t(i >> 32) * 0x9e3779b9u);
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  h *= 3266489917u;
  h ^= h >> 16;
  return span * (float(h >> 8) * (2.f / 16777216.f) - 1.f);
}
__global__ void k_fill_hashed(float* p, size_t n, uint32_t seed, float span) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    p[i] = hashed(i, seed, span);
}
__global__ void k_fill_hashed_bf16(bf16* p, size_t n, uint32_t seed, float span) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    p[i] = __float2bfloat16_rn(hashed(i, seed, span));
}
__global__ void k_words_differ(const uint32_t* a, const uint32_t* b, size_t n, unsigned long long* count) {
  unsigned long long d = 0;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    d += a[i] != b[i];
  for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
  if ((threadIdx.x & 31) == 0 && d) atomicAdd(count, d);
}
// The 32-bit words of `bytes` (a multiple of 4) where a and b differ, counted on the device.
size_t words_differ(const void* a, const void* b, size_t bytes, unsigned long long* count) {
  CK(cudaMemset(count, 0, sizeof(*count)));
  k_words_differ<<<1024, 256>>>(static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b), bytes / 4, count);
  unsigned long long d = 0;
  CK(cudaMemcpy(&d, count, sizeof(d), cudaMemcpyDeviceToHost));
  return size_t(d);
}
}  // namespace

// The prefill GEMM's configurations on a pass's shapes (numerics.md gemm_tc: C, K): every configuration that runs
// here (on an sm_120 device of a build with sm_120a, where the W4A4 GEMM runs, all of them: the TMA one too) gives,
// at each pass's rows, the bits of configuration 0's first rows at the most rows (memcmp on the device, the output
// poisoned before each launch): Qwen3.8-27B's five GEMMs at 4096, 3968, 3392 and 1600 rows (a 200,000 token prompt's
// passes; on the TMA configuration a last m-tile of 128 rows or fewer, 64 or 128 of them, paired across column tiles,
// and the last partial wave in halves), plain, accumulating and with SwiGLU; and odd shapes at 17..4096 rows: weight
// boxes past N (300, 130 and 64 columns, 2 I = 2000), an odd count of column tiles (333, 16480), N odd, K = 64, 96
// and 136 (not a multiple of 32), y at an odd float offset.  Configuration 0 against float64 on sampled outputs
// (1e-4; with SwiGLU 1e-2, its bf16 rounding).
void test_gemm_tc_units() {
  std::printf("the prefill GEMM's configurations on a pass's shapes\n");
  struct S {
    const char* name;
    int N, K;
    bool glu, acc;
    std::vector<int> rows;  // the most first
  };
  const std::vector<int> passes = {4096, 3968, 3392, 1600}, odd = {4096, 3968, 1000, 300, 129, 128, 77, 33, 17};
  const S shapes[] = {{"gate|up", 34816, 5120, true, false, passes}, {"down", 5120, 17408, false, true, passes},
                      {"gdn in", 16480, 5120, false, false, passes}, {"q|k|v|gate", 14336, 5120, false, false, passes},
                      {"out", 5120, 6144, false, true, passes},      {"N 333", 333, 256, false, true, odd},
                      {"N 300", 300, 128, false, true, odd},         {"N 130", 130, 96, false, false, odd},
                      {"N 64", 64, 2560, false, true, odd},          {"I 1000", 2000, 512, true, false, odd},
                      {"I 64", 128, 256, true, false, odd},          {"I 192", 384, 160, true, false, odd},
                      {"K 64", 640, 64, false, false, odd},          {"K 136", 200, 136, false, true, odd},
                      {"16480 x 96", 16480, 96, false, true, odd}};
  const int most = 4096, k_max = 17408;
  const size_t bytes = scratch_bytes(most, k_max, false);
  void* mem = dev<unsigned char>(bytes);
  const Scratch sc = scratch_in(mem, bytes, most, k_max, false);
  Launch L = TL;
  L.scratch = &sc;
  auto* count = dev<unsigned long long>(1);
  std::vector<int> runs;
  for (int c = 0; c < kTcConfigs; ++c)
    if (gemm_tc_cfg_runs(c, false)) runs.push_back(c);
  if (gemm_w4a4_supported()) {
    const bool all = int(runs.size()) == kTcConfigs;
    std::printf("  %-4s an sm_120 device of a build with sm_120a: %zu of the %d configurations run\n",
                all ? "ok" : "FAIL", runs.size(), kTcConfigs);
    g_fail += !all;
  }
  for (const S& s : shapes) {
    seed("gemm tc units", s.N, s.K);
    const int M0 = s.rows.front(), I = s.N / 2;
    const size_t out_cols = s.glu ? size_t(I) : size_t(s.N), elem = s.glu ? 2 : 4;
    bf16* w = dev<bf16>(size_t(s.N) * s.K);
    k_fill_hashed_bf16<<<1024, 256>>>(w, size_t(s.N) * s.K, uint32_t(rng()), std::sqrt(3.f / s.K));
    float *x = nullptr, *y0 = nullptr, *y = nullptr;
    const uint32_t xs = uint32_t(rng());
    if (s.glu) {
      k_fill_hashed_bf16<<<1024, 256>>>(sc.abuf, size_t(M0) * s.K, xs, 2.f);  // the staged rows gemm_glu_staged reads
    } else {
      x = dev<float>(size_t(M0) * s.K);
      k_fill_hashed<<<1024, 256>>>(x, size_t(M0) * s.K, xs, 2.f);
      y = dev<float>(size_t(M0) * s.N);
      if (s.acc) {
        y0 = dev<float>(size_t(M0) * s.N);
        k_fill_hashed<<<1024, 256>>>(y0, size_t(M0) * s.N, uint32_t(rng()), 1.f);
      }
    }
    void* out = s.glu ? static_cast<void*>(sc.glu) : static_cast<void*>(y);
    auto run = [&](int cfg, int M) {
      const size_t n = size_t(M) * out_cols * elem;
      if (s.acc) CK(cudaMemcpy(y, y0, n, cudaMemcpyDeviceToDevice));
      else CK(cudaMemset(out, 0xFF, n));  // a launch that wrote nothing differs
      if (s.glu) gemm_glu_staged(w, nullptr, nullptr, nullptr, I, s.K, M, L, cfg);
      else gemm_tc(x, s.K, w, s.N, s.K, y, s.N, M, s.acc, L, cfg);
      CK(cudaGetLastError());
      return n;
    };
    void* ref = dev<unsigned char>(size_t(M0) * out_cols * elem);
    CK(cudaMemcpy(ref, out, run(0, M0), cudaMemcpyDeviceToDevice));
    // configuration 0 at sampled outputs against float64 of its bf16 inputs (and y0, accumulating; SwiGLU of them)
    double err = 0, scale = 1e-30;
    for (int i = 0; i < 16; ++i) {
      const int r = int(rng() % uint32_t(M0)), c = int(rng() % uint32_t(out_cols));
      auto row = [&](const bf16* p, size_t off) {
        std::vector<uint16_t> h(s.K);
        CK(cudaMemcpy(h.data(), p + off, size_t(s.K) * 2, cudaMemcpyDeviceToHost));
        Vec v(s.K);
        for (int k = 0; k < s.K; ++k) v[k] = from_bf16(h[k]);
        return v;
      };
      Vec a(s.K);
      if (s.glu) {
        a = row(sc.abuf, size_t(r) * s.K);
      } else {
        std::vector<float> h(s.K);
        CK(cudaMemcpy(h.data(), x + size_t(r) * s.K, size_t(s.K) * 4, cudaMemcpyDeviceToHost));
        for (int k = 0; k < s.K; ++k) a[k] = from_bf16(to_bf16(h[k]));
      }
      auto dot = [&](int n) {
        const Vec b = row(w, size_t(n) * s.K);
        double d = 0;
        for (int k = 0; k < s.K; ++k) d += a[k] * b[k];
        return d;
      };
      double want = 0, got = 0;
      if (s.glu) {
        const double g = dot(c), u = dot(I + c);
        want = g / (1 + std::exp(-g)) * u;
        uint16_t h = 0;
        CK(cudaMemcpy(&h, static_cast<bf16*>(ref) + size_t(r) * I + c, 2, cudaMemcpyDeviceToHost));
        got = from_bf16(h);
      } else {
        want = dot(c);
        if (s.acc) {
          float h0 = 0;
          CK(cudaMemcpy(&h0, y0 + size_t(r) * s.N + c, 4, cudaMemcpyDeviceToHost));
          want += h0;
        }
        float h = 0;
        CK(cudaMemcpy(&h, static_cast<float*>(ref) + size_t(r) * s.N + c, 4, cudaMemcpyDeviceToHost));
        got = h;
      }
      err = std::max(err, std::fabs(got - want));
      scale = std::max(scale, std::fabs(want));
    }
    // SwiGLU: its bf16 rounding; float32 sums over K up to 17408 (2.3e-5 measured there)
    const double tol = s.glu ? 1e-2 : 1e-4;
    bool same = err / scale <= tol;
    std::string what;
    for (int M : s.rows) {
      for (int c : runs) {
        if (c == 0 && M == M0) continue;
        const size_t d = words_differ(out, ref, run(c, M), count);
        same &= d == 0;
        if (d) what += " configuration " + std::to_string(c) + " at " + std::to_string(M) + " rows: " +
                       std::to_string(d) + " words differ;";
      }
    }
    std::printf("  %-4s %s %d x %d%s, %d configurations at %zu row counts: configuration 0's bits (sampled rel err "
                "%.1e)%s\n", same ? "ok" : "FAIL", s.name, s.N, s.K, s.glu ? " (SwiGLU)" : s.acc ? " (+=)" : "",
                int(runs.size()), s.rows.size(), err / scale, what.c_str());
    g_fail += !same;
    for (void* p : {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(y0), static_cast<void*>(y), ref})
      if (p) CK(cudaFree(p));
  }
  {  // y one float into its buffer (4-byte aligned, not 8): every configuration the same bits there
    seed("gemm tc units, y offset");
    const int M = 300, N = 640, K = 256;
    bf16* w = dev<bf16>(size_t(N) * K);
    float *x = dev<float>(size_t(M) * K), *y0 = dev<float>(size_t(M) * N), *y1 = dev<float>(size_t(M) * N + 1);
    k_fill_hashed_bf16<<<1024, 256>>>(w, size_t(N) * K, uint32_t(rng()), std::sqrt(3.f / K));
    k_fill_hashed<<<1024, 256>>>(x, size_t(M) * K, uint32_t(rng()), 2.f);
    gemm_tc(x, K, w, N, K, y0, N, M, false, L, 0);
    bool same = true;
    for (int c : runs) {
      CK(cudaMemset(y1, 0xFF, (size_t(M) * N + 1) * 4));
      gemm_tc(x, K, w, N, K, y1 + 1, N, M, false, L, c);
      CK(cudaGetLastError());
      same &= words_differ(y1 + 1, y0, size_t(M) * N * 4, count) == 0;
    }
    std::printf("  %-4s y at an odd float offset, %d x %d, %d rows: every configuration gives configuration 0's bits\n",
                same ? "ok" : "FAIL", N, K, M);
    g_fail += !same;
    for (void* p : {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(y0), static_cast<void*>(y1)})
      CK(cudaFree(p));
  }
  CK(cudaFree(count));
  CK(cudaFree(mem));
}

// A release build (FLYX_TUNE_CANDIDATES off) compiles a GEMM configuration only for the architectures whose tables
// reach it, as the generator works them out (tools/codegen/gen_gemm_tables.py, the kReach* masks); anywhere else the
// kernel traps.  So every configuration gemm_config gives (pick_config, what the GPU runs) under each table, for the
// shapes the tables list and shapes they do not, at every row count, must be in the masks of every architecture whose
// cubin runs that table: its own (sm_80's also runs the tables of sm_86 and sm_89); the defaults and a table of no
// architecture, all.  Host data alone, whatever GPU runs the test and whichever build.
void test_gemm_tables_compiled() {
  std::printf("every GEMM configuration a tuning table gives is compiled where the table runs\n");
  namespace t = tables;
  constexpr int kBucketCc[] = {80, 86, 89, 90, 100, 120};  // t::arch_bucket's, then kArchBucketAny
  auto runs = [&](int bucket, int arch) {                  // whether a cubin of `bucket` runs a table of `arch`
    if (bucket == t::kArchBucketAny || arch == 0) return true;
    return arch == kBucketCc[bucket] || (bucket == 0 && (arch == 86 || arch == 89));
  };
  std::set<std::pair<int, int>> shapes = {{12345, 4096}, {12345, 4160}, {333, 96}};  // shapes no table lists
  for (int i = 0; i < t::kRuleCount; ++i)
    if (t::kRules[i].sku >= 0) shapes.insert({t::kRules[i].n, t::kRules[i].k});
  long checked = 0, missing = 0;
  auto has = [&](unsigned mask, int cfg, const char* what, int tuning, int bucket, std::pair<int, int> s, int rows) {
    ++checked;
    if (cfg >= 0 && cfg < 32 && (mask >> cfg & 1u)) return;
    if (++missing <= 8)
      std::printf("       %s, table %s, the cubin of bucket %d, %d x %d, %d rows: configuration %d not compiled\n",
                  what, tuning < 0 ? "defaults" : t::kSkus[tuning].name, bucket, s.first, s.second, rows, cfg);
  };
  for (int tuning = -1; tuning < t::kSkuCount; ++tuning)
    for (int b = 0; b < t::kArchBucketCount; ++b) {
      if (!runs(b, tuning < 0 ? 0 : t::kSkuArch[tuning])) continue;
      for (const auto& s : shapes) {
        const auto [N, K] = s;
        for (int rows = 1; rows <= 16; ++rows) {
          const int hi = rows > 8;
          has(t::kReachBf16Skinny[b][hi], gemm_config(tuning, 0, N, K, rows), "bf16", tuning, b, s, rows);
          has(t::kReachW12Skinny[b][hi], gemm_config(tuning, 2, N, K, rows), "w12", tuning, b, s, rows);
          has(t::kReachW12Skinny[b][hi], gemm_config(tuning, 6, N, K, rows), "bf16x2", tuning, b, s, rows);
          has(t::kReachFp4Skinny[b][hi], gemm_config(tuning, 1, N, K, rows), "nvfp4", tuning, b, s, rows);
        }
        // gemm_fp4_rows: a round's rows past 16 on the 16-row configuration, its last slice of 1..8 rows too
        has(t::kReachFp4Skinny[b][0], gemm_config(tuning, 1, N, K, 16), "nvfp4 slice", tuning, b, s, 16);
        for (int rows = 17; rows <= 64; ++rows) {
          has(t::kReachBf16Mt[b], gemm_config(tuning, 3, N, K, rows), "bf16 round", tuning, b, s, rows);
          has(t::kReachBf16Mt[b], gemm_config(tuning, 4, N, K, rows), "bf16 drafting pass", tuning, b, s, rows);
          if (const int fold = gemm_config(tuning, 5, N, K, rows); fold >= 0)
            has(t::kReachBf16Fold[b], fold, "bf16 round on k_gemm_skinny_fold", tuning, b, s, rows);
        }
      }
    }
  std::printf("  %-4s %d tables and the defaults, %zu shapes, rows 1..64: %ld configurations given, %ld not "
              "compiled\n", missing == 0 ? "ok" : "FAIL", t::kSkuCount, shapes.size(), checked, missing);
  g_fail += missing != 0;
}

namespace {
// The tables gemm_tuning_auto may take in test_gemm_tuning_auto: those the loaded code "has the kernels of".
std::set<int> g_compiled;
bool fake_compiled(int tuning, int) { return g_compiled.count(tuning) > 0; }
}  // namespace

// The table a device runs by default (gemm_tuning_auto, the engine's and cuda_bench's): its own by name, its
// architecture's, the loaded code's architecture's where the loaded code lacks the others' kernels, and the defaults.
void test_gemm_tuning_auto() {
  std::printf("the tuning table a device runs (gemm_tuning_auto)\n");
  namespace t = tables;
  int wrong = 0, checked = 0;
  auto expect_table = [&](const char* what, const char* device, int device_cc, int code_cc, int want, int want_cc,
                          bool (*compiled)(int, int)) {
    int arch_cc = -1;
    const int got = gemm_tuning_auto(device, device_cc, code_cc, &arch_cc, compiled);
    ++checked;
    if (got == want && arch_cc == want_cc && gemm_tuning_auto(device, device_cc, code_cc, nullptr, compiled) == got)
      return;
    if (++wrong <= 8)
      std::printf("       %s: \"%s\" sm_%d, code sm_%d: table %d (sm_%d), not %d (sm_%d)\n", what, device, device_cc,
                  code_cc, got, arch_cc, want, want_cc);
  };
  std::set<int> every;
  for (int s = 0; s < t::kSkuCount; ++s) every.insert(s);
  const char* const unknown = "A GPU no table names";
  // A device's own table by name, whatever its compute capability says, where the code has its kernels.
  g_compiled = every;
  for (int s = 0; s < t::kSkuCount; ++s)
    for (int d = 0; d < t::kSkus[s].n_devices; ++d)
      expect_table("by name", t::kSkus[s].devices[d], 75, 120, s, 0, fake_compiled);
  // A device of no table's name: its architecture's table, else the defaults.
  std::set<int> arch_ccs;
  std::vector<t::ArchTable> archs;  // the first table of each compute capability, the one a lookup finds
  for (int i = 0; i < t::kArchTableCount; ++i)
    if (arch_ccs.insert(t::kArchTables[i].cc).second) archs.push_back(t::kArchTables[i]);
  for (const auto& a : archs) expect_table("by architecture", unknown, a.cc, a.cc, a.sku, a.cc, fake_compiled);
  for (int cc : {0, 75, 101, 999})
    if (!arch_ccs.count(cc)) expect_table("no table", unknown, cc, cc, -1, 0, fake_compiled);
  // Loaded code without the kernels of the device's table: the loaded code's architecture's table where it has those,
  // else the defaults; the label says whose table it is.
  for (const auto& a : archs) {
    g_compiled = {a.sku};
    for (int s = 0; s < t::kSkuCount; ++s)
      for (int d = 0; d < t::kSkus[s].n_devices; ++d)
        expect_table("the loaded code's", t::kSkus[s].devices[d], 120, a.cc, a.sku, s == a.sku ? 0 : a.cc,
                     fake_compiled);
    for (const auto& b : archs)
      expect_table("the loaded code's, by architecture", unknown, b.cc, a.cc, a.sku, b.sku == a.sku ? b.cc : a.cc,
                   fake_compiled);
    g_compiled = {};
    expect_table("no table compiled", unknown, a.cc, a.cc, -1, 0, fake_compiled);
  }
  if (t::kSkuCount > 0 && t::kSkus[0].n_devices > 0) {
    g_compiled = {};
    for (int cc : {0, 75, 999})
      if (!arch_ccs.count(cc))
        expect_table("no table for the loaded code", t::kSkus[0].devices[0], 120, cc, -1, 0, fake_compiled);
  }
  std::printf("  %-4s %d devices, architectures and loaded code: the table each runs, %d not\n",
              wrong == 0 ? "ok" : "FAIL", checked, wrong);
  g_fail += wrong != 0;

  // The labels, and this device under the real build: a table whose kernels the loaded code has.
  const int named = t::kSkuCount > 0 ? 0 : -1;
  const std::string name = named >= 0 ? t::kSkus[0].name : "";
  const bool labels = gemm_tuning_label(-1, 0, 120) == "none (defaults)" &&
                      (named < 0 || (gemm_tuning_label(named, 0, 120) == name &&
                                     gemm_tuning_label(named, 120, 120) == name + " (this architecture's: sm_120)" &&
                                     gemm_tuning_label(named, 80, 86) ==
                                         name + " (the loaded code's architecture's: sm_80)"));
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  const int dev_cc = prop.major * 10 + prop.minor, code_cc = compiled_arch();
  int arch_cc = 0;
  const int here = gemm_tuning_auto(prop.name, dev_cc, code_cc, &arch_cc);
  const bool live = here < 0 || gemm_tuning_compiled_for(here, code_cc);
  std::printf("  %-4s labels; this device (sm_%d, code sm_%d): %s\n", labels && live ? "ok" : "FAIL", dev_cc, code_cc,
              gemm_tuning_label(here, arch_cc, dev_cc).c_str());
  g_fail += !(labels && live);
}

// A scratch whose memory other work wrote over (encode_vision's arena; the prefill slab after a strata session, the
// Strata probe or encode_vision borrowed it) and whose counters alone are zeroed again, as prefill_ex zeroes them
// (Scratch::counter_bytes from row_scale): every split 1..16-row bf16 configuration gives a clean scratch's bits,
// launch after launch.
void test_scratch_counters() {
  std::printf("a scratch written over, its counters zeroed again\n");
  seed("scratch counters");
  const int N = 1000, K = 2560, most = 64;  // a prefill pass's scratch, its split GEMMs' columns N
  const Vec x = randv(size_t(16) * K), w = randv(size_t(N) * K, 1.0 / std::sqrt(K));
  float *dx = up(x), *want = dev<float>(size_t(16) * N), *dy = dev<float>(size_t(16) * N);
  bf16* dw = up_bf16(w);
  const size_t bytes = scratch_bytes(most, K, true, false, true, true, kPlanesStaged, N);
  unsigned char* mem = dev<unsigned char>(bytes);
  const Scratch sc = scratch_carve(mem, bytes, most, K, true, false, true, true, kPlanesStaged, N);
  Launch L = TL;
  L.scratch = &sc;
  bool same = true;
  int runs = 0;
  for (int cfg = 0; cfg < kSkinnyConfigs; ++cfg) {
    if (kBf16Configs[cfg].split < 2) continue;
    for (int rows : {5, 16}) {  // the kernel's forms of up to 8 rows and of 16
      if (!gemm_skinny_cfg_compiled(cfg, rows, false)) continue;
      gemm_skinny_cfg(cfg, dx, K, dw, N, K, want, N, rows, false, TL);  // main()'s scratch
      CK(cudaMemset(mem, 0x5a, bytes));                                  // other work's bytes
      CK(cudaMemset(sc.row_scale, 0, sc.counter_bytes));
      for (int launch = 0; launch < 2; ++launch) {  // the second on the counters the first left
        CK(cudaMemset(dy, 0xff, size_t(16) * N * sizeof(float)));  // NaN where no block wrote
        gemm_skinny_cfg(cfg, dx, K, dw, N, K, dy, N, rows, false, L);
        same &= down(dy, size_t(rows) * N) == down(want, size_t(rows) * N);
      }
      ++runs;
    }
  }
  if (runs) {
    std::printf("  %-4s split configurations on it (%d with row counts): a clean scratch's bits\n",
                same ? "ok" : "FAIL", runs);
    g_fail += !same;
  } else {  // a release build: the configurations its architecture's tables reach
    std::printf("  skip every split configuration: none compiled for the loaded code (sm_%d)\n", compiled_arch());
  }
  CK(cudaFree(dx));
  CK(cudaFree(want));
  CK(cudaFree(dy));
  CK(cudaFree(dw));
  CK(cudaFree(mem));
}

}  // namespace flyx::optest
