// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: bf16 GEMMs: every path against linear, and the SwiGLU epilogue; the prefill GEMM's configurations
// against each other on a pass's shapes; NVFP4 weights' wide-tile TMA decode GEMM and weights-as-A decode GEMM
// against float64 and the plain kernel's bits; the NVFP4 decode gate|up GEMM's GLU epilogue against the GEMM and
// swiglu_split.
#include "tests/backends/cuda/op_test.cuh"

#include <set>
#include <tuple>
#include <utility>

#include "backends/cuda/kernels/gemm_internal.h"
#include "flyx/gemm_tables.inc"

namespace flyx::optest {

void test_gemm_fp4_tma();
void test_gemm_fp4_wa();

void test_gemm() {
  std::printf("gemm\n");
  seed("gemm");
  struct S { int rows, N, K; };
  for (S s : {S{1, 200, 256}, S{3, 77, 64}, S{4, 48, 16}, S{17, 64, 24}, S{16, 300, 512}, S{17, 130, 96},
              S{64, 64, 2560}, S{200, 333, 136}}) {
    Vec x = randv(size_t(s.rows) * s.K), w = randv(size_t(s.N) * s.K, 1.0 / std::sqrt(s.K)), y0 = randv(size_t(s.rows) * s.N);
    std::vector<uint16_t> store;
    auto t = view_of(w, &store, s.N, s.K);
    Vec want(size_t(s.rows) * s.N), want16(want.size());
    ops::linear(x.data(), s.rows, s.K, &t, s.N, want.data());
    ops::linear_a16(x.data(), s.rows, s.K, &t, s.N, want16.data());  // the tensor-core paths take bf16 inputs
    Vec want_acc = want, want16_acc = want16;
    for (size_t i = 0; i < want.size(); ++i) want_acc[i] += y0[i], want16_acc[i] += y0[i];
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
        CK(cudaMemcpy(dy, std::vector<float>(y0.begin(), y0.end()).data(), y0.size() * 4, cudaMemcpyHostToDevice));
        gemm_tc(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, true, TL, c);
        expect("pipelined configuration " + std::to_string(c) + ": same bits " + tag, down(dy, want.size()), acc0, 0);
      }
    }
    if (s.rows <= 16 && s.K % 32 == 0) {
      gemm_skinny(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, false, TL);
      expect("skinny tensor-core path " + tag, down(dy, want.size()), want, 2e-5);
      CK(cudaMemcpy(dy, std::vector<float>(y0.begin(), y0.end()).data(), y0.size() * 4, cudaMemcpyHostToDevice));
      gemm_skinny(dx, s.K, dw, s.N, s.K, dy, s.N, s.rows, true, TL);
      expect("skinny accumulate " + tag, down(dy, want.size()), want_acc, 2e-5);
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
      if (!gemm_skinny_cfg_compiled(cfg, 1)) continue;
      gemm_skinny_cfg(cfg, dx, K, dw, N, K, d1, N, 1, false, TL);
      same &= down(d1, N) == down(d16, N);
    }
    std::printf("  %-4s skinny: a row's result does not depend on the row count or the configuration\n",
                same ? "ok" : "FAIL");
    g_fail += !same;
    // Every compiled configuration at every row count, with the driver's shared memory carveout and with the least
    // that keeps the blocks an SM (option skinny_l1; a GPU's table chooses by rule): the dispatch's bits.  The
    // carveout, a launch's attribute, changes no instruction.
    KernelOptions carveout[2];
    carveout[0].skinny_l1 = 0;
    carveout[1].skinny_l1 = 1;
    Launch by[2] = {TL, TL};
    for (int l1 = 0; l1 < 2; ++l1) by[l1].opt = &carveout[l1];
    float* dy = dev<float>(size_t(16) * N);
    int checked = 0, wrong = 0;
    for (int rows = 1; rows <= 16; ++rows) {
      gemm_skinny(dx, K, dw, N, K, d16, N, rows, false, TL);
      const Vec want = down(d16, size_t(rows) * N);
      for (int cfg = 0; cfg < kSkinnyConfigs; ++cfg) {
        if (!gemm_skinny_cfg_compiled(cfg, rows)) continue;
        for (const Launch& on : by) {
          CK(cudaMemset(dy, 0xFF, size_t(rows) * N * 4));
          gemm_skinny_cfg(cfg, dx, K, dw, N, K, dy, N, rows, false, on);
          ++checked;
          wrong += down(dy, size_t(rows) * N) != want;
        }
      }
    }
    CK(cudaGetLastError());
    std::printf("  %-4s skinny: every configuration and row count, either carveout (skinny_l1), the same bits "
                "(%d of %d differ)\n", wrong == 0 && checked > 0 ? "ok" : "FAIL", wrong, checked);
    g_fail += wrong != 0 || checked == 0;
    // A round's graph keeps a launch's carveout: the kernel node of a captured launch with the least carveout carries
    // it, one with the driver's does not (the rows presplit, as a fused producer leaves them: the GEMM's node alone).
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    int kept = 0, nodes = 0;
    for (int rows : {1, 8, 16}) {
      const int cfg = gemm_config(opts(TL).tuning, 0, N, K, rows);
      const int least = gemm_skinny_least_carveout(cfg, rows);
      for (int l1 = 0; l1 < 2; ++l1) {
        Launch on = by[l1];
        on.st = st;
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        gemm_skinny_cfg(cfg, nullptr, K, dw, N, K, dy, N, rows, false, on);
        CK(cudaStreamEndCapture(st, &g));
        size_t count = 0;
        CK(cudaGraphGetNodes(g, nullptr, &count));
        std::vector<cudaGraphNode_t> all(count);
        CK(cudaGraphGetNodes(g, all.data(), &count));
        for (cudaGraphNode_t n : all) {
          cudaKernelNodeAttrValue v{};
          CK(cudaGraphKernelNodeGetAttribute(n, cudaKernelNodeAttributePreferredSharedMemoryCarveout, &v));
          ++nodes;
          kept += least > 0 && (v.sharedMemCarveout == unsigned(least)) == (l1 == 1);
        }
        CK(cudaGraphDestroy(g));
      }
    }
    CK(cudaStreamDestroy(st));
    std::printf("  %-4s skinny: a captured launch's node keeps its carveout (%d of %d)\n",
                kept == nodes && nodes == 6 ? "ok" : "FAIL", kept, nodes);
    g_fail += kept != nodes || nodes != 6;
  }
  test_gemm_fp4_tma();  // the decode GEMMs of NVFP4 weights on wide TMA tiles (the shard's gemm tests run test_gemm)
  test_gemm_fp4_wa();   // and with the weights as the MMA's A operand
}

namespace {
// A device array's float32 bits.
std::vector<uint32_t> bits_of(const float* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<uint32_t> b(n);
  CK(cudaMemcpy(b.data(), p, n * 4, cudaMemcpyDeviceToHost));
  return b;
}
// The largest |a - b| of two runs' outputs as float32 (0 where every bit agrees).
double max_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  double d = a.size() == b.size() ? 0.0 : std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    if (a[i] == b[i]) continue;
    float x, y;
    std::memcpy(&x, &a[i], 4);
    std::memcpy(&y, &b[i], 4);
    d = std::max(d, std::isfinite(x - y) ? double(std::fabs(x - y)) : std::numeric_limits<double>::infinity());
    if (d == 0) d = std::numeric_limits<double>::min();  // +0 against -0: bits that differ
  }
  return d;
}
}  // namespace

// NVFP4 weights' 1..16-row GEMM on the wide-tile TMA kernel (gemm_fp4_tma, sm_120a: every configuration with a TMA
// tile, through gemm_fp4_skinny_cfg as the engine runs them, and straight on the kernel in both schedules, so every
// instance of 1, 2 and 4 MMA tiles a consumer warp) on Muse Glimmer 1.5 30B's shapes (attention q|k|v and out,
// gate|up, down, the head of 202048 columns, the DFlash2 drafter's fc of K 33280), a partial tile and chunks of no
// span: against float64 (linear_a16 of dequant_nvfp4 on bf16 inputs, its row scale after the sum) on a sample of the
// columns at 1, 2, 4, 7, 8, 9, 12, 15 and 16 rows; bit for bit the plain kernel of the same K partition, adding onto y
// and not, both schedules (split with the partial sums, fp4_parts, every float of them NaN before each launch, so a
// sum read that the launch did not write shows; and without them: whole tiles); the split schedule's sums written
// and its counters back to zero; each row the bits it has alone; and the kernel not taken where it cannot run.
void test_gemm_fp4_tma() {
  std::printf("nvfp4 decode GEMM on wide TMA tiles (gemm_fp4_tma)\n");
  const bool tma = gemm_fp4_tma_supported();
  struct Shape { int N, K; bool every; };  // every: each K partition at each row count (else (128, 4) at 1, 8, 16)
  const Shape shapes[] = {{8704, 6656, true},   {6656, 4096, true},   {39936, 6656, true}, {6656, 19968, true},
                          {6656, 33280, true},  {202048, 6656, false}, {1000, 2560, true},  {200, 256, true}};
  // Scratches for K up to 33280 (the main one's planes hold 16384 values a row) without 8-bit staging, as an NVFP4
  // stack's round set: with the split schedule's partial sums (the most any configuration run here keeps at 16 rows,
  // as gemm_tuning_nvfp4_split_floats sizes a round set's), and without (whole tiles).
  const int kmax = 33280;
  ScratchRoom room;
  for (const Shape& s : shapes)
    for (int c = 0; c < kFp4ConfigCount; ++c) {
      Fp4Config f = kFp4Configs[c];
      if (!s.every && f.chunks != 4) continue;
      f.split = 1;  // a whole-tile candidate is run in the split schedule too
      room.fp4_parts = std::max(room.fp4_parts, gemm_fp4_tma_split_floats(s.N, 16, f));
    }
  const size_t b_split = scratch_bytes(16, kmax, false, false, true, true, 0, room);
  const size_t b_whole = scratch_bytes(16, kmax, false, false, true, true, 0);
  static const Scratch sc_split = scratch_in(dev<unsigned char>(b_split), b_split, 16, kmax, false, false, 0, room);
  static const Scratch sc_whole = scratch_in(dev<unsigned char>(b_whole), b_whole, 16, kmax, false, false, 0);
  Launch on[2] = {TL, TL};
  on[0].scratch = &sc_split;
  on[1].scratch = &sc_whole;
  const bool parts_ok = sc_split.fp4_parts && sc_split.fp4_parts_cap == room.fp4_parts && !sc_whole.fp4_parts;
  std::printf("  %-4s nvfp4 tma: a scratch with the split schedule's %zu floats of partial sums, one without\n",
              parts_ok ? "ok" : "FAIL", room.fp4_parts);
  g_fail += !parts_ok;
  const int row_counts[] = {1, 2, 4, 7, 8, 9, 12, 15, 16};
  for (const Shape s : shapes) {
    seed("gemm fp4 tma", s.N, s.K);
    const size_t QB = size_t(s.N) * s.K / 2, SB = size_t(s.N) * s.K / 16;
    std::vector<uint8_t> q(QB), sv(SB);
    for (size_t i = 0; i < QB; i += 4) {
      const uint32_t r = uint32_t(rng());
      for (size_t b = 0; b < 4 && i + b < QB; ++b) q[i + b] = uint8_t(r >> (8 * b));
    }
    for (auto& b : sv) b = uint8_t(0x28 + rng() % 0x30);  // e4m3 roughly 2^-2 .. 2^4, no NaN
    Vec rsv(s.N);
    for (auto& v : rsv) v = double(float(0.01 + 0.01 * double(rng() % 1000) / 1000.0));
    const Vec x = randv(size_t(16) * s.K), y0 = randv(size_t(16) * s.N);
    uint8_t *dq = dev<uint8_t>(QB), *ds = dev<uint8_t>(SB);
    CK(cudaMemcpy(dq, q.data(), QB, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, sv.data(), SB, cudaMemcpyHostToDevice));
    float *drs = up(rsv), *dx = up(x), *dy0 = up(y0), *dy = dev<float>(size_t(16) * s.N), *d1 = dev<float>(s.N);
    bf16* dxh = up_bf16(x);  // the rows as gemm_fp4_skinny_cfg splits them (bf16 of their float32 values)
    // The columns checked against float64: the first, the last tile's and some between.
    std::vector<int> cols;
    for (int c = 0; c < s.N; ++c)
      if (c < 48 || c >= s.N - 80) cols.push_back(c);
    for (int i = 0; i < 72 && s.N > 128; ++i) cols.push_back(48 + int(rng() % uint32_t(s.N - 128)));
    const int nc = int(cols.size());
    std::vector<uint8_t> qc(size_t(nc) * s.K / 2), scv(size_t(nc) * s.K / 16);
    for (int j = 0; j < nc; ++j) {
      std::memcpy(&qc[size_t(j) * s.K / 2], &q[size_t(cols[j]) * s.K / 2], s.K / 2);
      std::memcpy(&scv[size_t(j) * s.K / 16], &sv[size_t(cols[j]) * s.K / 16], s.K / 16);
    }
    const float one = 1.f;
    flyx_tensor_view tq{"q", FLYX_DT_NVFP4, 2, {nc, s.K}, qc.data(), qc.size()};
    flyx_tensor_view ts{"s", FLYX_DT_F8E4M3, 2, {nc, s.K / 16}, scv.data(), scv.size()};
    flyx_tensor_view t2{"s2", FLYX_DT_F32, 1, {1}, &one, 4};
    Vec w = ops::dequant_nvfp4(&tq, &ts, &t2), dot(size_t(16) * nc);
    flyx_tensor_view dense{"w", FLYX_DT_F64, 2, {nc, s.K}, w.data(), w.size() * sizeof(double)};
    ops::linear_a16(x.data(), 16, s.K, &dense, nc, dot.data());  // bf16 inputs, as every NVFP4 path takes them
    auto reset = [&](int rows) { CK(cudaMemcpy(dy, dy0, size_t(rows) * s.N * 4, cudaMemcpyDeviceToDevice)); };
    const std::string tag = std::to_string(s.N) + "x" + std::to_string(s.K);
    // A TMA configuration: a candidate's (cfg its index), or a candidate's in the other schedule where no candidate
    // has that (cfg -1: straight on the kernel alone).
    struct Tma {
      Fp4Config f;
      int cfg;
    };
    // The partial sums m keeps at `rows` rows in the split scratch: NaN before each launch on it, so a sum a launch
    // reads without having written it (another launch's, a chunk's slot no block filled) shows as a NaN or a moved bit.
    auto parts_of = [&](const Tma& m, int rows) { return gemm_fp4_tma_split_floats(s.N, rows, m.f); };
    // m on rows r0.. into out, as the engine runs it (gemm_fp4_skinny_cfg of float32 rows, where this build has its
    // kernels) or straight on the TMA kernel (bf16 rows): whether it ran.
    auto run = [&](const Tma& m, bool direct, int r0, int rows, bool acc, float* out, const Launch& L) {
      if (&L == &on[0] && parts_of(m, rows))
        CK(cudaMemsetAsync(sc_split.fp4_parts, 0xff, parts_of(m, rows) * sizeof(float), L.st));
      if (direct) return gemm_fp4_tma(dxh + size_t(r0) * s.K, dq, ds, drs, s.N, s.K, out, s.N, rows, acc, m.f, L);
      if (m.cfg < 0 || !gemm_fp4_cfg_compiled(m.cfg, rows)) return false;
      gemm_fp4_skinny_cfg(m.cfg, dx + size_t(r0) * s.K, s.K, dq, ds, drs, s.N, s.K, out, s.N, rows, acc, L);
      return true;
    };
    long checked = 0, wrong = 0, alone = 0, alone_wrong = 0, direct_runs = 0, split_probed = 0, split_wrote = 0;
    std::set<std::tuple<int, int, int>> instances, ran;  // the candidates' (bn, cw, stages); those run on the kernel
    double err = 0, diff = 0;
    for (int chunks : {4, 8, 16}) {
      if (!s.every && chunks != 4) continue;
      std::vector<Tma> tiles;  // the partition's TMA configurations, each instance in both schedules
      for (int c = 0; c < kFp4ConfigCount; ++c) {
        const Fp4Config& f = kFp4Configs[c];
        if (!f.bn || f.span != 128 || f.chunks != chunks) continue;
        tiles.push_back({f, c});
        instances.insert(std::make_tuple(f.bn, f.cw, f.stages));
      }
      for (size_t i = 0, n = tiles.size(); i < n; ++i) {
        Fp4Config other = tiles[i].f;
        other.split = !other.split;
        if (std::none_of(tiles.begin(), tiles.end(), [&](const Tma& m) {
              return m.f.bn == other.bn && m.f.cw == other.cw && m.f.stages == other.stages &&
                     m.f.split == other.split;
            }))
          tiles.push_back({other, -1});
      }
      for (int rows : row_counts) {
        if (!s.every && rows != 1 && rows != 8 && rows != 16) continue;
        int plain = -1;  // the partition's first plain configuration this build has for the rows
        for (int c = 0; c < kFp4ConfigCount && plain < 0; ++c) {
          const Fp4Config& f = kFp4Configs[c];
          if (!f.bn && !f.wa && f.span == 128 && f.chunks == chunks && gemm_fp4_cfg_compiled(c, rows)) plain = c;
        }
        if (plain < 0) continue;
        for (bool acc : {false, true}) {
          reset(rows);
          gemm_fp4_skinny_cfg(plain, dx, s.K, dq, ds, drs, s.N, s.K, dy, s.N, rows, acc, on[0]);
          const std::vector<uint32_t> base = bits_of(dy, size_t(rows) * s.N);
          for (const Tma& m : tiles)
            for (bool direct : {true, false})
              for (const Launch& L : on) {
                if (&L != &on[0] && !m.f.split) continue;  // a whole-tile configuration takes no scratch
                reset(rows);
                if (!run(m, direct, 0, rows, acc, dy, L)) continue;
                const std::vector<uint32_t> got = bits_of(dy, size_t(rows) * s.N);
                ++checked;
                if (direct) {
                  ++direct_runs;
                  ran.insert(std::make_tuple(m.f.bn, m.f.cw, m.f.stages));
                }
                const double d = max_diff(got, base);
                wrong += d != 0;
                diff = std::max(diff, d);
                // against float64 on the sampled columns
                Vec gv(size_t(rows) * nc), want(gv.size());
                for (int r = 0; r < rows; ++r)
                  for (int j = 0; j < nc; ++j) {
                    float f;
                    std::memcpy(&f, &got[size_t(r) * s.N + cols[j]], 4);
                    gv[size_t(r) * nc + j] = f;
                    want[size_t(r) * nc + j] = dot[size_t(r) * nc + j] * rsv[cols[j]] +
                                               (acc ? double(float(y0[size_t(r) * s.N + cols[j]])) : 0.0);
                  }
                err = std::max(err, relative_error(gv, want));
              }
        }
      }
      // A row's bits alone (one row: the 1..8-row instance) as among 16 (the 9..16-row instance).  Where the 16 rows
      // ran split on the TMA kernel: whether its partial sums were written (a tile's chunks shared among blocks).
      for (const Tma& m : tiles)
        for (bool direct : {true, false}) {
          if (!run(m, direct, 0, 16, false, dy, on[0])) continue;
          const std::vector<uint32_t> all = bits_of(dy, size_t(16) * s.N);
          if (tma && direct && parts_of(m, 16)) {
            const std::vector<uint32_t> sums = bits_of(sc_split.fp4_parts, parts_of(m, 16));
            ++split_probed;
            split_wrote += std::any_of(sums.begin(), sums.end(), [](uint32_t v) { return v != 0xffffffffu; });
          }
          for (int r : {0, 3, 8, 15}) {
            if (!run(m, direct, r, 1, false, d1, on[0])) continue;
            const std::vector<uint32_t> row = bits_of(d1, s.N);
            ++alone;
            const double d = max_diff(row, std::vector<uint32_t>(all.begin() + size_t(r) * s.N,
                                                                 all.begin() + size_t(r + 1) * s.N));
            alone_wrong += d != 0;
            diff = std::max(diff, d);
          }
        }
    }
    // On a GPU with the kernel, every instance the candidates name ran on it, and where a configuration keeps partial
    // sums for the shape, the split schedule wrote some; the counters back to zero.
    const std::vector<uint32_t> counts = bits_of(reinterpret_cast<const float*>(sc_split.round_count),
                                                 sc_split.round_count_cap);
    const bool zeroed = std::all_of(counts.begin(), counts.end(), [](uint32_t v) { return v == 0; });
    const bool covered = checked > 0 && zeroed && (!split_probed || split_wrote > 0) &&
                         (!tma || (direct_runs > 0 && alone > 0 && ran == instances));
    const bool ok_err = err <= 2e-5 && covered;
    std::printf("  %-4s nvfp4 tma %s, rows 1..16 against float64 (%d columns)   rel err %.2e (tol 2e-05)\n",
                ok_err ? "ok" : "FAIL", tag.c_str(), nc, err);
    std::printf("  %-4s nvfp4 tma %s: the plain kernel's bits, adding and not, either schedule (%ld of %ld runs "
                "differ, %ld on the TMA kernel, %zu of %zu instances; split sums written in %ld of %ld, counters %s); "
                "a row alone (%ld of %ld differ); max |diff| %.2e\n",
                wrong == 0 && alone_wrong == 0 && covered ? "ok" : "FAIL", tag.c_str(), wrong, checked, direct_runs,
                ran.size(), instances.size(), split_wrote, split_probed, zeroed ? "zero" : "NOT ZERO", alone_wrong,
                alone, diff);
    g_fail += !ok_err || wrong != 0 || alone_wrong != 0;
    for (void* p : std::initializer_list<void*>{dq, ds, drs, dx, dy0, dy, d1, dxh}) CK(cudaFree(p));
  }
  // Where it cannot run, gemm_fp4_tma launches nothing and says so: K % 256, more than 16 rows, a plain configuration;
  // a TMA configuration does run on a GPU that has the kernel.
  {
    const int N = 256, K = 512;
    uint8_t *dq = dev<uint8_t>(size_t(N) * K / 2), *ds = dev<uint8_t>(size_t(N) * K / 16);
    float *drs = dev<float>(N), *dy = dev<float>(size_t(16) * N);
    bf16* xh = dev<bf16>(size_t(17) * K);
    int tma_cfg = -1, plain_cfg = -1;
    for (int c = 0; c < kFp4ConfigCount; ++c) {
      if (kFp4Configs[c].bn && tma_cfg < 0) tma_cfg = c;
      if (!kFp4Configs[c].bn && !kFp4Configs[c].wa && kFp4Configs[c].span == 128 && plain_cfg < 0) plain_cfg = c;
    }
    bool ok = tma_cfg >= 0 && plain_cfg >= 0;
    if (ok) {
      const Fp4Config& t = kFp4Configs[tma_cfg];
      ok = !gemm_fp4_tma(xh, dq, ds, drs, N, K + 64, dy, N, 4, false, t, on[0]) &&
           !gemm_fp4_tma(xh, dq, ds, drs, N, K, dy, N, 17, false, t, on[0]) &&
           !gemm_fp4_tma(xh, dq, ds, drs, N, K, dy, N, 4, false, kFp4Configs[plain_cfg], on[0]) &&
           gemm_fp4_tma(xh, dq, ds, drs, N, K, dy, N, 4, false, t, on[0]) == tma;
      CK(cudaDeviceSynchronize());
    }
    std::printf("  %-4s gemm_fp4_tma: not taken for K %% 256 != 0, 17 rows or a plain configuration; %s on this GPU\n",
                ok ? "ok" : "FAIL", tma ? "taken" : "not supported");
    g_fail += !ok;
    for (void* p : std::initializer_list<void*>{dq, ds, drs, dy, xh}) CK(cudaFree(p));
  }
}

// NVFP4 weights' 1..8-row GEMM with the weights as the MMA's A operand (k_gemm_skinny_fp4_wa: every configuration with
// wa set, through gemm_fp4_skinny_cfg as the engine runs them; where gemm_fp4_wa_takes says no, its plain kernel) on
// shapes of K 2048, 5120, 6656 and 19968 and N 512, 4096, 8704 and 202048 (a head's), a partial block (N 1000) and
// chunks of no span (N 77, K 384: 3 spans): against float64 (linear_a16 of dequant_nvfp4 on bf16 inputs, its row scale
// after the sum) on a sample of the columns at 1, 2, 3, 4, 5 and 8 rows; bit for bit (0 ULP) the plain kernel of the
// same K partition, adding onto y and not; each row the bits it has alone, among 8 rows; and the kernel taken for 1..8
// rows on sm_120 code only, never for 9..16 rows or a configuration without wa.
void test_gemm_fp4_wa() {
  std::printf("nvfp4 decode GEMM with the weights as the MMA's A operand (k_gemm_skinny_fp4_wa)\n");
  const bool sm120 = compiled_arch() == 120;
  // A scratch for K up to 19968 (the main one's planes hold 16384 values a row, 5120 in a filtered run).
  const int kmax = 19968;
  const size_t bytes = scratch_bytes(16, kmax, false, false, true, true, 0);
  static const Scratch sc = scratch_in(dev<unsigned char>(bytes), bytes, 16, kmax, false, false, 0);
  Launch on = TL;
  on.scratch = &sc;
  std::vector<int> wa_cfgs;
  bool built = false;  // a wa configuration compiled in this build (a release build: only those its tables name)
  for (int c = 0; c < kFp4ConfigCount; ++c)
    if (kFp4Configs[c].wa) {
      wa_cfgs.push_back(c);
      built |= gemm_fp4_cfg_compiled(c, 1);
    }
  struct Shape { int N, K; bool every; };  // every: each row count (else 1 and 8)
  const int row_counts[] = {1, 2, 3, 4, 5, 8};
  for (const Shape s : {Shape{512, 2048, true}, Shape{4096, 5120, true}, Shape{8704, 6656, true},
                        Shape{4096, 19968, true}, Shape{202048, 2048, false}, Shape{1000, 2560, true},
                        Shape{77, 384, true}}) {
    seed("gemm fp4 wa", s.N, s.K);
    const size_t QB = size_t(s.N) * s.K / 2, SB = size_t(s.N) * s.K / 16;
    std::vector<uint8_t> q(QB), sv(SB);
    for (size_t i = 0; i < QB; i += 4) {
      const uint32_t r = uint32_t(rng());
      for (size_t b = 0; b < 4 && i + b < QB; ++b) q[i + b] = uint8_t(r >> (8 * b));
    }
    for (auto& b : sv) b = uint8_t(0x28 + rng() % 0x30);  // e4m3 roughly 2^-2 .. 2^4, no NaN
    Vec rsv(s.N);
    for (auto& v : rsv) v = double(float(0.01 + 0.01 * double(rng() % 1000) / 1000.0));
    const Vec x = randv(size_t(8) * s.K), y0 = randv(size_t(8) * s.N);
    uint8_t *dq = dev<uint8_t>(QB), *ds = dev<uint8_t>(SB);
    CK(cudaMemcpy(dq, q.data(), QB, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, sv.data(), SB, cudaMemcpyHostToDevice));
    float *drs = up(rsv), *dx = up(x), *dy0 = up(y0), *dy = dev<float>(size_t(8) * s.N), *d1 = dev<float>(s.N);
    // The columns checked against float64: the first, the last tile's and some between (every one of a narrow N).
    std::vector<int> cols;
    for (int c = 0; c < s.N; ++c)
      if (c < 48 || c >= s.N - 80) cols.push_back(c);
    for (int i = 0; i < 72 && s.N > 128; ++i) cols.push_back(48 + int(rng() % uint32_t(s.N - 128)));
    const int nc = int(cols.size());
    std::vector<uint8_t> qc(size_t(nc) * s.K / 2), scv(size_t(nc) * s.K / 16);
    for (int j = 0; j < nc; ++j) {
      std::memcpy(&qc[size_t(j) * s.K / 2], &q[size_t(cols[j]) * s.K / 2], s.K / 2);
      std::memcpy(&scv[size_t(j) * s.K / 16], &sv[size_t(cols[j]) * s.K / 16], s.K / 16);
    }
    const float one = 1.f;
    flyx_tensor_view tq{"q", FLYX_DT_NVFP4, 2, {nc, s.K}, qc.data(), qc.size()};
    flyx_tensor_view ts{"s", FLYX_DT_F8E4M3, 2, {nc, s.K / 16}, scv.data(), scv.size()};
    flyx_tensor_view t2{"s2", FLYX_DT_F32, 1, {1}, &one, 4};
    Vec w = ops::dequant_nvfp4(&tq, &ts, &t2), dot(size_t(8) * nc);
    flyx_tensor_view dense{"w", FLYX_DT_F64, 2, {nc, s.K}, w.data(), w.size() * sizeof(double)};
    ops::linear_a16(x.data(), 8, s.K, &dense, nc, dot.data());  // bf16 inputs, as every NVFP4 path takes them
    auto reset = [&](int rows) { CK(cudaMemcpy(dy, dy0, size_t(rows) * s.N * 4, cudaMemcpyDeviceToDevice)); };
    const std::string tag = std::to_string(s.N) + "x" + std::to_string(s.K);
    long checked = 0, wrong = 0, taken = 0, alone = 0, alone_wrong = 0;
    double err = 0, diff = 0;
    for (int chunks : {4, 8, 16}) {
      std::vector<int> mine;  // the partition's weights-as-A configurations
      for (int c : wa_cfgs)
        if (kFp4Configs[c].span == 128 && kFp4Configs[c].chunks == chunks) mine.push_back(c);
      for (int rows : row_counts) {
        if (!s.every && rows != 1 && rows != 8) continue;
        int plain = -1;  // the partition's first plain configuration this build has for the rows
        for (int c = 0; c < kFp4ConfigCount && plain < 0; ++c) {
          const Fp4Config& f = kFp4Configs[c];
          if (!f.bn && !f.wa && f.span == 128 && f.chunks == chunks && gemm_fp4_cfg_compiled(c, rows)) plain = c;
        }
        if (plain < 0) continue;
        for (bool acc : {false, true}) {
          reset(rows);
          gemm_fp4_skinny_cfg(plain, dx, s.K, dq, ds, drs, s.N, s.K, dy, s.N, rows, acc, on);
          const std::vector<uint32_t> base = bits_of(dy, size_t(rows) * s.N);
          for (int c : mine) {
            if (!gemm_fp4_cfg_compiled(c, rows)) continue;
            reset(rows);
            gemm_fp4_skinny_cfg(c, dx, s.K, dq, ds, drs, s.N, s.K, dy, s.N, rows, acc, on);
            const std::vector<uint32_t> got = bits_of(dy, size_t(rows) * s.N);
            ++checked;
            taken += gemm_fp4_wa_takes(c, rows);
            const double d = max_diff(got, base);
            wrong += d != 0;
            diff = std::max(diff, d);
            // against float64 on the sampled columns
            Vec gv(size_t(rows) * nc), want(gv.size());
            for (int r = 0; r < rows; ++r)
              for (int j = 0; j < nc; ++j) {
                float f;
                std::memcpy(&f, &got[size_t(r) * s.N + cols[j]], 4);
                gv[size_t(r) * nc + j] = f;
                want[size_t(r) * nc + j] = dot[size_t(r) * nc + j] * rsv[cols[j]] +
                                           (acc ? double(float(y0[size_t(r) * s.N + cols[j]])) : 0.0);
              }
            err = std::max(err, relative_error(gv, want));
          }
        }
      }
      // A row's bits alone (one row) as among 8 (rows 1..8 run the same kernel).
      for (int c : mine) {
        if (!gemm_fp4_cfg_compiled(c, 8) || !gemm_fp4_cfg_compiled(c, 1)) continue;
        gemm_fp4_skinny_cfg(c, dx, s.K, dq, ds, drs, s.N, s.K, dy, s.N, 8, false, on);
        const std::vector<uint32_t> all = bits_of(dy, size_t(8) * s.N);
        for (int r : {0, 3, 7}) {
          gemm_fp4_skinny_cfg(c, dx + size_t(r) * s.K, s.K, dq, ds, drs, s.N, s.K, d1, s.N, 1, false, on);
          const std::vector<uint32_t> row = bits_of(d1, s.N);
          ++alone;
          const double d = max_diff(row, std::vector<uint32_t>(all.begin() + size_t(r) * s.N,
                                                               all.begin() + size_t(r + 1) * s.N));
          alone_wrong += d != 0;
          diff = std::max(diff, d);
        }
      }
    }
    const bool covered = !built || (checked > 0 && alone > 0 && (!sm120 || taken > 0));
    const bool ok_err = err <= 2e-5 && covered;
    std::printf("  %-4s nvfp4 wa %s, rows 1..8 against float64 (%d columns)   rel err %.2e (tol 2e-05)\n",
                ok_err ? "ok" : "FAIL", tag.c_str(), nc, err);
    std::printf("  %-4s nvfp4 wa %s: the plain kernel's bits, adding and not (%ld of %ld runs differ, %ld on the "
                "weights-as-A kernel); a row alone as among 8 (%ld of %ld differ); max |diff| %.2e\n",
                wrong == 0 && alone_wrong == 0 && covered ? "ok" : "FAIL", tag.c_str(), wrong, checked, taken,
                alone_wrong, alone, diff);
    g_fail += !ok_err || wrong != 0 || alone_wrong != 0;
    for (void* p : std::initializer_list<void*>{dq, ds, drs, dx, dy0, dy, d1}) CK(cudaFree(p));
  }
  // Taken exactly where it runs: 1..8 rows of a configuration with wa, on sm_120 code that holds it; never 9..16 rows,
  // a configuration without wa or an index past the list.
  {
    bool ok = !wa_cfgs.empty();
    for (int c = 0; c < kFp4ConfigCount; ++c)
      for (int rows = 1; rows <= 16; ++rows) {
        const bool want = kFp4Configs[c].wa && rows <= 8 && sm120 && gemm_fp4_cfg_compiled(c, rows);
        ok &= gemm_fp4_wa_takes(c, rows) == want;
      }
    ok &= !gemm_fp4_wa_takes(-1, 1) && !gemm_fp4_wa_takes(kFp4ConfigCount, 1);
    std::printf("  %-4s gemm_fp4_wa_takes: 1..8 rows of a wa configuration on sm_120 code only (%zu configurations, "
                "%s)\n", ok ? "ok" : "FAIL", wa_cfgs.size(), sm120 ? "taken on this GPU" : "not sm_120 code");
    g_fail += !ok;
  }
}

// An MLP's NVFP4 gate|up GEMM with its GLU in the epilogue (gemm_fp4_glu_cfg: every configuration, so the plain,
// weights-as-A and wide-tile TMA kernels each where the GPU and the call take them, through the dispatch the engine
// runs) at 1, 4, 8, 9 and 16 rows, SiLU and GELU, exact on and off, the rows as float32 (split by the call) and staged
// in the scratch (presplit): bit for bit (0 ULP, the bf16 rows) the same configuration's gate|up GEMM into float32
// (gemm_fp4_skinny_cfg, 2 I columns) and swiglu_split's high plane, nothing written past the call's rows; row 0 the
// bits it has alone among 4, 8, 9 and 16 rows, and rows 3, 8 and 15 alone as among 16; against float64 (act of
// linear_a16 of dequant_nvfp4 on bf16 inputs, each sum times its row scale) on a sample of the outputs; gemm_fp4_glu
// (the configuration gemm_fp4 picks) as gemm_fp4 and swiglu_split; a down GEMM on its rows (planes_scratch) the bits of
// the one on swiglu_split's; and gemm_fp4_glu_takes refusing what the kernels cannot take.  Shapes: Muse Glimmer 1.5
// 30B's gate|up (I 19968, K 6656), I 4352 (a multiple of 128) at K 4096, I 1000 at K 2560 (partial tiles everywhere),
// I 136 at K 256 (chunks of no span, one TMA stage) and I 520 at K 1088 (K % 128 == 64: the span-64 configurations,
// no TMA).
void test_gemm_fp4_glu() {
  std::printf("nvfp4 decode gate|up GEMM with the GLU in its epilogue (gemm_fp4_glu)\n");
  const bool tma = gemm_fp4_tma_supported();
  const int kmax = 19968;
  const size_t bytes = scratch_bytes(16, kmax, true, false, true, true, 0);
  static const Scratch sc = scratch_in(dev<unsigned char>(bytes), bytes, 16, kmax, true, false, 0);
  Launch on = TL;
  on.scratch = &sc;
  auto bits16 = [](const bf16* p, size_t n) {
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> b(n);
    CK(cudaMemcpy(b.data(), p, n * 2, cudaMemcpyDeviceToHost));
    return b;
  };
  bool built = false;  // a configuration compiled in this build for some row count
  for (int c = 0; c < kFp4ConfigCount; ++c) built |= gemm_fp4_cfg_compiled(c, 1) || gemm_fp4_cfg_compiled(c, 16);
  struct Shape { int I, K; bool every; };  // every: every act and exact flag (else SiLU and GELU, exact off)
  const int row_counts[] = {1, 4, 8, 9, 16};
  long runs_on[3] = {};  // runs the dispatch puts on the TMA, weights-as-A and plain kernels
  for (const Shape s : {Shape{19968, 6656, false}, Shape{4352, 4096, true}, Shape{1000, 2560, true},
                        Shape{136, 256, true}, Shape{520, 1088, true}}) {
    seed("gemm fp4 glu", s.I, s.K);
    const int I = s.I, K = s.K, N = 2 * I;
    const size_t QB = size_t(N) * K / 2, SB = size_t(N) * K / 16;
    std::vector<uint8_t> q(QB), sv(SB);
    for (size_t i = 0; i < QB; i += 4) {
      const uint32_t r = uint32_t(rng());
      for (size_t b = 0; b < 4 && i + b < QB; ++b) q[i + b] = uint8_t(r >> (8 * b));
    }
    for (auto& b : sv) b = uint8_t(0x28 + rng() % 0x30);  // e4m3 roughly 2^-2 .. 2^4, no NaN
    Vec rsv(N);
    for (auto& v : rsv) v = double(float(0.01 + 0.01 * double(rng() % 1000) / 1000.0));
    const Vec x = randv(size_t(16) * K);
    std::vector<uint16_t> xb(x.size());  // the rows' high parts, as split_rows leaves them
    for (size_t i = 0; i < x.size(); ++i) xb[i] = to_bf16(x[i]);
    uint8_t *dq = dev<uint8_t>(QB), *ds = dev<uint8_t>(SB);
    CK(cudaMemcpy(dq, q.data(), QB, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, sv.data(), SB, cudaMemcpyHostToDevice));
    float *drs = up(rsv), *dx = up(x), *dgu = dev<float>(size_t(16) * N);
    bf16 *dout = dev<bf16>(size_t(16) * I), *d1 = dev<bf16>(I);
    auto stage = [&](int rows) {
      CK(cudaMemcpy(sc.plane(0, rows, K, "test_gemm_fp4_glu"), xb.data(), size_t(rows) * K * 2,
                    cudaMemcpyHostToDevice));
    };
    // The outputs checked against float64: the first, the last and some between; their gate and up rows.
    std::vector<int> outs;
    for (int j = 0; j < I; ++j)
      if (j < 24 || j >= I - 40) outs.push_back(j);
    for (int i = 0; i < 48 && I > 64; ++i) outs.push_back(24 + int(rng() % uint32_t(I - 64)));
    const int no = int(outs.size());
    std::vector<uint8_t> qc(size_t(2 * no) * K / 2), scv(size_t(2 * no) * K / 16);
    for (int j = 0; j < 2 * no; ++j) {
      const int row = j < no ? outs[j] : I + outs[j - no];
      std::memcpy(&qc[size_t(j) * K / 2], &q[size_t(row) * K / 2], K / 2);
      std::memcpy(&scv[size_t(j) * K / 16], &sv[size_t(row) * K / 16], K / 16);
    }
    const float one = 1.f;
    flyx_tensor_view tq{"q", FLYX_DT_NVFP4, 2, {2 * no, K}, qc.data(), qc.size()};
    flyx_tensor_view ts{"s", FLYX_DT_F8E4M3, 2, {2 * no, K / 16}, scv.data(), scv.size()};
    flyx_tensor_view t2{"s2", FLYX_DT_F32, 1, {1}, &one, 4};
    Vec w = ops::dequant_nvfp4(&tq, &ts, &t2), dot(size_t(16) * 2 * no);
    flyx_tensor_view dense{"w", FLYX_DT_F64, 2, {2 * no, K}, w.data(), w.size() * sizeof(double)};
    ops::linear_a16(x.data(), 16, K, &dense, 2 * no, dot.data());  // bf16 inputs, as every NVFP4 path takes them
    const std::string tag = std::to_string(I) + "x" + std::to_string(K);
    // swiglu_split's high plane on configuration cfg's gate|up rows (float32 rows, or staged: x null).
    auto unfused = [&](int cfg, bool staged, int rows, int act, bool exact) {
      if (staged) stage(rows);
      gemm_fp4_skinny_cfg(cfg, staged ? nullptr : dx, K, dq, ds, drs, N, K, dgu, N, rows, false, on);
      swiglu_split(dgu, N, I, rows, on, false, nullptr, {}, act, exact);
      return bits16(sc.plane(0, rows, I, "test_gemm_fp4_glu"), size_t(rows) * I);
    };
    // gemm_fp4_glu_cfg into dout (rows 0..15 all ones first): the call's rows, and whether the rest stayed so.
    auto fused = [&](int cfg, bool staged, int r0, int rows, int act, bool exact, bf16* out, bool* clean) {
      if (staged) stage(rows);
      CK(cudaMemset(out, 0xFF, size_t(out == dout ? 16 : 1) * I * 2));
      gemm_fp4_glu_cfg(cfg, staged ? nullptr : dx + size_t(r0) * K, K, dq, ds, drs, I, K, out, rows, act, exact, on);
      std::vector<uint16_t> all = bits16(out, size_t(out == dout ? 16 : 1) * I);
      if (clean)
        *clean = std::all_of(all.begin() + size_t(rows) * I, all.end(), [](uint16_t v) { return v == 0xFFFF; });
      all.resize(size_t(rows) * I);
      return all;
    };
    long checked = 0, wrong = 0, spill = 0, alone = 0, alone_wrong = 0;
    double err = 0;
    for (int cfg = 0; cfg < kFp4ConfigCount; ++cfg) {
      const Fp4Config& f = kFp4Configs[cfg];
      if (K % f.span) continue;  // a span-128 configuration only where K % 128 == 0 (pick_config's k128 / k64)
      std::vector<uint16_t> row0[5];
      for (int ri = 0; ri < 5; ++ri) {
        const int rows = row_counts[ri];
        if (!s.every && rows != 1 && rows != 9 && rows != 16) continue;
        if (!gemm_fp4_cfg_compiled(cfg, rows)) continue;
        const bool on_tma = tma && f.bn && f.span == 128 && K % 256 == 0;
        ++runs_on[on_tma ? 0 : gemm_fp4_wa_takes(cfg, rows) ? 1 : 2];
        for (int act : {FLYX_MOE_SWIGLU, FLYX_MOE_GELU_TANH})
          for (bool exact : {false, true}) {
            if (!s.every && exact) continue;
            for (bool staged : {false, true}) {
              if (staged && (act != FLYX_MOE_SWIGLU || exact)) continue;  // the input's source: one act suffices
              const std::vector<uint16_t> want = unfused(cfg, staged, rows, act, exact);
              bool clean = false;
              const std::vector<uint16_t> got = fused(cfg, staged, 0, rows, act, exact, dout, &clean);
              ++checked;
              wrong += got != want;
              spill += !clean;
              if (staged || exact) continue;
              if (act == FLYX_MOE_SWIGLU) row0[ri].assign(got.begin(), got.begin() + I);
              // against float64 on the sampled outputs
              Vec gv(size_t(rows) * no), ref(gv.size());
              for (int r = 0; r < rows; ++r)
                for (int j = 0; j < no; ++j) {
                  gv[size_t(r) * no + j] = from_bf16(got[size_t(r) * I + outs[j]]);
                  const double g = dot[size_t(r) * 2 * no + j] * rsv[outs[j]];
                  const double u = dot[size_t(r) * 2 * no + no + j] * rsv[I + outs[j]];
                  ref[size_t(r) * no + j] = ops::glu_act(act, g) * u;
                }
              err = std::max(err, relative_error(gv, ref));
            }
          }
      }
      // Row 0 alone as among 4, 8, 9 and 16 rows (one bit pattern), and rows 3, 8 and 15 alone as among 16.
      for (int ri = 1; ri < 5; ++ri)
        if (!row0[0].empty() && !row0[ri].empty()) {
          ++alone;
          alone_wrong += row0[ri] != row0[0];
        }
      if (gemm_fp4_cfg_compiled(cfg, 16) && gemm_fp4_cfg_compiled(cfg, 1)) {
        const std::vector<uint16_t> all = fused(cfg, false, 0, 16, FLYX_MOE_SWIGLU, false, dout, nullptr);
        for (int r : {3, 8, 15}) {
          const std::vector<uint16_t> one_row = fused(cfg, false, r, 1, FLYX_MOE_SWIGLU, false, d1, nullptr);
          ++alone;
          alone_wrong += !std::equal(one_row.begin(), one_row.end(), all.begin() + size_t(r) * I);
        }
      }
    }
    // The shape's own configuration (gemm_fp4_glu: gemm_fp4's pick for 2 I columns) as gemm_fp4 and swiglu_split.
    long picked = 0, picked_wrong = 0;
    for (int rows : {1, 9, 16}) {
      gemm_fp4(dx, K, dq, ds, drs, N, K, dgu, N, rows, false, on);
      swiglu_split(dgu, N, I, rows, on);
      const std::vector<uint16_t> want = bits16(sc.plane(0, rows, I, "test_gemm_fp4_glu"), size_t(rows) * I);
      gemm_fp4_glu(dx, K, dq, ds, drs, I, K, dout, rows, FLYX_MOE_SWIGLU, false, on);
      ++picked;
      picked_wrong += bits16(dout, size_t(rows) * I) != want;
    }
    // A down GEMM (NVFP4, [256, I]) on the fused rows where planes_scratch puts them, as on swiglu_split's.
    long down_runs = 0, down_wrong = 0;
    if (I % 64 == 0) {
      const int H = 256;
      std::vector<uint8_t> qd(size_t(H) * I / 2), sd(size_t(H) * I / 16);
      for (auto& b : qd) b = uint8_t(rng());
      for (auto& b : sd) b = uint8_t(0x28 + rng() % 0x30);
      Vec rsd(H);
      for (auto& v : rsd) v = double(float(0.01 + 0.01 * double(rng() % 1000) / 1000.0));
      uint8_t *dqd = dev<uint8_t>(qd.size()), *dsd = dev<uint8_t>(sd.size());
      CK(cudaMemcpy(dqd, qd.data(), qd.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dsd, sd.data(), sd.size(), cudaMemcpyHostToDevice));
      float *drsd = up(rsd), *dz1 = dev<float>(size_t(16) * H), *dz2 = dev<float>(size_t(16) * H);
      for (int rows : {1, 8, 16}) {
        gemm_fp4(dx, K, dq, ds, drs, N, K, dgu, N, rows, false, on);
        swiglu_split(dgu, N, I, rows, on);
        gemm_fp4_presplit(dqd, dsd, drsd, H, I, dz1, H, rows, false, on);
        gemm_fp4_glu(dx, K, dq, ds, drs, I, K, dout, rows, FLYX_MOE_SWIGLU, false, on);
        const Scratch act_planes = planes_scratch(sc, dout, rows, I);
        Launch down = on;
        down.scratch = &act_planes;
        gemm_fp4_presplit(dqd, dsd, drsd, H, I, dz2, H, rows, false, down);
        ++down_runs;
        down_wrong += bits_of(dz1, size_t(rows) * H) != bits_of(dz2, size_t(rows) * H);
      }
      for (void* p : std::initializer_list<void*>{dqd, dsd, drsd, dz1, dz2}) CK(cudaFree(p));
    }
    const bool covered = !built || (checked > 0 && alone > 0);
    const bool ok_err = err <= 4e-3 && covered;  // the bf16 rows' rounding (2^-9 of the largest)
    std::printf("  %-4s nvfp4 glu %s, rows 1..16 against float64 (%d outputs)   rel err %.2e (tol 4e-03)\n",
                ok_err ? "ok" : "FAIL", tag.c_str(), no, err);
    std::printf("  %-4s nvfp4 glu %s: the bits of the gate|up GEMM and swiglu_split, every configuration, act and "
                "exact flag, split and staged (%ld of %ld runs differ, %ld wrote past their rows); row 0 alone as "
                "among 4, 8, 9 and 16 rows, a row alone as among 16 (%ld of %ld differ)\n",
                wrong == 0 && spill == 0 && alone_wrong == 0 && covered ? "ok" : "FAIL", tag.c_str(), wrong, checked,
                spill, alone_wrong, alone);
    std::printf("  %-4s nvfp4 glu %s: gemm_fp4_glu as gemm_fp4 and swiglu_split (%ld of %ld differ); the down GEMM "
                "on its rows (%ld of %ld differ)\n",
                picked_wrong == 0 && down_wrong == 0 ? "ok" : "FAIL", tag.c_str(), picked_wrong, picked, down_wrong,
                down_runs);
    g_fail += !ok_err || wrong != 0 || spill != 0 || alone_wrong != 0 || picked_wrong != 0 || down_wrong != 0;
    for (void* p : std::initializer_list<void*>{dq, ds, drs, dx, dgu, dout, d1}) CK(cudaFree(p));
  }
  // Every kernel took GLU runs where this GPU has it: the TMA kernel on sm_120a, the weights-as-A one on sm_120 code.
  {
    bool wa_built = false;
    for (int c = 0; c < kFp4ConfigCount; ++c) wa_built |= kFp4Configs[c].wa && gemm_fp4_wa_takes(c, 1);
    const bool ok = !built || (runs_on[2] > 0 && (!tma || runs_on[0] > 0) && (!wa_built || runs_on[1] > 0));
    std::printf("  %-4s nvfp4 glu: runs on the TMA / weights-as-A / plain kernels %ld / %ld / %ld (%s)\n",
                ok ? "ok" : "FAIL", runs_on[0], runs_on[1], runs_on[2], tma ? "TMA on this GPU" : "no TMA");
    g_fail += !ok;
  }
  // gemm_fp4_glu_takes: 1..16 rows, I % 8 == 0, K % 64 == 0, out on 16 bytes, a scratch, option round_glu, and rows of
  // x that gemm_fp4's 1..16-row kernels take (an even stride, on 8 bytes); never a call past them.
  {
    float* x = dev<float>(size_t(16) * 1024 + 4);
    bf16* out = dev<bf16>(size_t(16) * 1024 + 8);
    static KernelOptions off;
    off.round_glu = false;
    Launch no_glu = on, no_scratch = on;
    no_glu.opt = &off;
    no_scratch.scratch = nullptr;
    const bool ok = gemm_fp4_glu_takes(x, 1024, out, 512, 1024, 1, on) &&
                    gemm_fp4_glu_takes(nullptr, 0, out, 512, 1024, 16, on) &&
                    !gemm_fp4_glu_takes(x, 1024, out, 512, 1024, 0, on) &&
                    !gemm_fp4_glu_takes(x, 1024, out, 512, 1024, 17, on) &&
                    !gemm_fp4_glu_takes(x, 1024, out, 500, 1024, 4, on) &&
                    !gemm_fp4_glu_takes(x, 1024, out, 512, 1056, 4, on) &&
                    !gemm_fp4_glu_takes(x, 1024, out + 4, 512, 1024, 4, on) &&
                    !gemm_fp4_glu_takes(x, 1023, out, 512, 1024, 4, on) &&
                    !gemm_fp4_glu_takes(x + 1, 1024, out, 512, 1024, 4, on) &&
                    !gemm_fp4_glu_takes(x, 1024, out, 512, 1024, 4, no_glu) &&
                    !gemm_fp4_glu_takes(x, 1024, out, 512, 1024, 4, no_scratch);
    std::printf("  %-4s gemm_fp4_glu_takes: refuses 0 or 17 rows, I %% 8, K %% 64, out off 16 bytes, an odd stride, "
                "x off 8 bytes, round_glu=0, no scratch\n", ok ? "ok" : "FAIL");
    g_fail += !ok;
    for (void* p : std::initializer_list<void*>{x, out}) CK(cudaFree(p));
  }
}

// A round's GEMM of more than 16 rows (Launch::round_rows: a wide round's, up to FLYX_MAX_WIDE_ROWS; gemm() takes a
// linear's bf16 weights so, regions/linear.cpp, and an adapter's): every row the bits it has alone, plain and
// accumulating, for bf16 weights (k_gemm_skinny_mt, every configuration of three parts, and the dispatch; with option
// row_gemms the row path, which tiles itself), NVFP4 weights (gemm_fp4_rows: up to four tiles a weight decode) and
// gemm_rows called directly.  The same rows without the flag (a prefill pass: the tensor cores, bf16 inputs) differ:
// what the tiles keep a round from.  More than 64 rows in three parts (DSpine's
// walk: one launch, 64 a grid row): every row the bits it has alone too.
void test_gemm_round() {
  std::printf("a round's GEMM of more than 16 rows\n");
  struct S { int N, K; };
  // MiniCPM5-1B's q|k|v and down projections, and K not a multiple of 64 (NVFP4: gemm_fp4's kernel for such rows,
  // which the 1..16-row configurations do not take, 16 rows at a time)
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
    Launch LR = TL, LRR = TL;
    LR.round_rows = true;
    LRR.round_rows = true;
    LRR.opt = &row_opts;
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
    for (int rows : {17, 31, 32, 33, 48, 64}) {
      same_as_one("bf16 (the round's dispatch)", rows,
                  [&](int n, bool acc) { gemm(dx, s.K, dw, s.N, s.K, dy, s.N, n, acc, LR); },
                  [&](int r, bool acc) { gemm(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, acc, TL); });
      for (int c = 0; c < kMtConfigCount && s.K % 32 == 0; ++c) {
        if (kMtConfigs[c].parts != 3 || !gemm_mt_cfg_compiled(c)) continue;
        const std::string what = "bf16 k_gemm_skinny_mt " + std::to_string(c);
        same_as_one(what.c_str(), rows,
                    [&](int n, bool acc) { gemm_skinny_mt_cfg(c, dx, s.K, dw, s.N, s.K, dy, s.N, n, acc, TL); },
                    [&](int r, bool acc) { gemm(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, acc, TL); });
      }
      same_as_one("bf16, option row_gemms", rows,
                  [&](int n, bool acc) { gemm(dx, s.K, dw, s.N, s.K, dy, s.N, n, acc, LRR); },
                  [&](int r, bool acc) { gemm(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, acc, LRR); });
      same_as_one("gemm_rows", rows,
                  [&](int n, bool acc) { gemm_rows(dx, s.K, dw, s.N, s.K, dy, s.N, n, acc, 0); },
                  [&](int r, bool acc) { gemm_rows(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, acc, 0); });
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
        if (kMtConfigs[c].parts != 3 || !gemm_mt_cfg_compiled(c)) continue;
        const std::string what = "bf16 k_gemm_skinny_mt " + std::to_string(c) + ", one launch";
        same_as_one(what.c_str(), rows,
                    [&](int n, bool acc) { gemm_skinny_mt_cfg(c, dx, s.K, dw, s.N, s.K, dy, s.N, n, acc, TL); },
                    [&](int r, bool acc) { gemm(dx + size_t(r) * s.K, s.K, dw, s.N, s.K, d1, s.N, 1, acc, TL); });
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
    for (void* p : std::initializer_list<void*>{dx, dy, d1, dw, dq, ds, drs}) CK(cudaFree(p));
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
  auto run = [&](const char* what0, bool fp4, int cfg, const Launch& L0) {
    for (const int act : {FLYX_MOE_SWIGLU, FLYX_MOE_GELU_TANH}) {
      const std::string what = std::string(what0) + (act == FLYX_MOE_GELU_TANH ? ", GELU" : "");
      Launch L = L0;
      L.glu_act = act;
      stage();
      gemm_glu_staged(fp4 ? nullptr : dw, fp4 ? dq : nullptr, ds, drs, I, K, M, L, cfg);
      const Vec fused = down_bf16(sc.glu, n);
      stage();
      if (fp4) gemm_fp4_presplit(dq, ds, drs, N, K, dy, N, M, false, L);
      else gemm_presplit(dw, N, K, dy, N, M, false, L);
      swiglu_split(dy, N, I, M, L, false, nullptr, {}, act);  // into abuf
      expect(what + ": same bits as the GEMM and swiglu_split", fused, down_bf16(sc.abuf, n), 0);
      gemm_on_glu(dw2, nullptr, nullptr, nullptr, H, I, dz1, H, M, false, L);  // glu rows
      gemm_presplit(dw2, H, I, dz2, H, M, false, L);                          // abuf rows, the same values
      expect(what + ", next GEMM: same bits", down(dz1, size_t(M) * H), down(dz2, size_t(M) * H), 0);
    }
  };
  for (int c = 0; c < kTcConfigs; ++c) {
    run(("bf16 weights, configuration " + std::to_string(c)).c_str(), false, c, TL);
    run(("nvfp4 weights, configuration " + std::to_string(c)).c_str(), true, c, TL);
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
// Values in [-span, span) from a hash of the index and a seed, made on the device (inputs too large to draw on the
// host).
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
// The kernels a call launches on `st`, as the kernel nodes of its graph name them (the call captured: nothing runs).
template <class F>
std::set<void*> launched_kernels(cudaStream_t st, F&& call) {
  cudaGraph_t g;
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  call();
  CK(cudaStreamEndCapture(st, &g));
  size_t count = 0;
  CK(cudaGraphGetNodes(g, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  CK(cudaGraphGetNodes(g, nodes.data(), &count));
  std::set<void*> kernels;
  for (cudaGraphNode_t n : nodes) {
    cudaGraphNodeType type;
    CK(cudaGraphNodeGetType(n, &type));
    if (type != cudaGraphNodeTypeKernel) continue;
    cudaKernelNodeParams p{};
    CK(cudaGraphKernelNodeGetParams(n, &p));
    kernels.insert(p.func);
  }
  CK(cudaGraphDestroy(g));
  return kernels;
}
}  // namespace

// The prefill GEMM's configurations on a pass's shapes (numerics.md gemm_tc: C, K), bit for bit on the device (the
// output poisoned before each launch, compared there): a pass's rows are configuration 0's first rows at the most
// rows.  Qwen3.8-27B's five GEMMs at 4096, 3968, 3392 and 1600 rows (a long prompt's passes), plain, accumulating and
// with the gate's activation in the epilogue, on configuration kTcTma, whose units there are full tiles, a last
// m-tile of 128 rows or fewer paired across column tiles, and a last partial wave in halves.  Odd shapes at 17 to
// 4096 rows on every configuration: weight boxes past N (300, 130 and 64 columns, 2 I = 2000), an odd count of column
// tiles (333, 16480), N odd, K of fewer k-tiles than the TMA pipeline's stages (64, 96), of one more (160) and no
// multiple of 32 (136), either activation; y at an odd float offset and rows an odd count of floats apart.
// gemm_tc_tma itself on each shape and row count: it runs where gemm_tc_tma_supported says, which a device that runs
// the build's W4A4 GEMM must, and launches nothing elsewhere, nor for a call it cannot map.  With the probe's refusal
// injected, configuration kTcTma's GEMMs keep their bits (on k_gemm_tc) and gemm_tc_tma launches nothing.  The
// kernels configuration kTcTma launches through gemm_tc and gemm_glu_staged (the calls captured) are others than
// configuration 1's where gemm_tc_tma's run, and configuration 1's elsewhere and under that refusal.
// Configuration 0 against float64 on sampled outputs (1e-4 to K = 17408; with the activation 1e-2, its bf16
// rounding).
void test_gemm_tc_units() {
  std::printf("the prefill GEMM's configurations on a pass's shapes\n");
  struct S {
    const char* name;
    int N, K;
    bool glu, acc;
    int act;                       // glu: the gate's activation
    const std::vector<int>* rows;  // the most first
    bool every;                    // every configuration at every row count; else kTcTma's alone
  };
  const std::vector<int> passes = {4096, 3968, 3392, 1600}, odd = {4096, 1000, 300, 129, 128, 77, 33, 17},
                         odd_wide = {1000, 300, 129, 128, 77, 33, 17};
  constexpr int kSilu = FLYX_MOE_SWIGLU, kGelu = FLYX_MOE_GELU_TANH;
  const S shapes[] = {{"gate|up", 34816, 5120, true, false, kSilu, &passes, false},
                      {"down", 5120, 17408, false, true, kSilu, &passes, false},
                      {"gdn in", 16480, 5120, false, false, kSilu, &passes, false},
                      {"q|k|v|gate", 14336, 5120, false, false, kSilu, &passes, false},
                      {"out", 5120, 6144, false, true, kSilu, &passes, false},
                      {"N 333", 333, 256, false, true, kSilu, &odd, true},
                      {"N 300", 300, 128, false, true, kSilu, &odd, true},
                      {"N 130", 130, 96, false, false, kSilu, &odd, true},
                      {"N 64", 64, 2560, false, true, kSilu, &odd, true},
                      {"I 1000", 2000, 512, true, false, kSilu, &odd, true},
                      {"I 64", 128, 256, true, false, kGelu, &odd, true},
                      {"I 192", 384, 160, true, false, kGelu, &odd, true},
                      {"K 64", 640, 64, false, false, kSilu, &odd, true},
                      {"K 136", 200, 136, false, true, kSilu, &odd, true},
                      {"16480 x 96", 16480, 96, false, true, kSilu, &odd_wide, true}};
  const int most = 4096, k_most = 17408;
  const size_t bytes = scratch_bytes(most, k_most, false);
  void* mem = dev<unsigned char>(bytes);
  const Scratch sc = scratch_in(mem, bytes, most, k_most, false);
  Launch L = TL;
  L.scratch = &sc;
  auto* count = dev<unsigned long long>(1);
  const bool tma = gemm_tc_tma_supported();
  {
    const bool ok = tma == gemm_w4a4_supported();
    std::printf("  %-4s gemm_tc_tma's kernels run on this device (%s) as the build's W4A4 GEMM's do\n",
                ok ? "ok" : "FAIL", tma ? "yes" : "no");
    g_fail += !ok;
  }
  long direct_calls = 0, direct_runs = 0;
  for (const S& s : shapes) {
    seed("gemm tc units", s.N, s.K);
    const int M0 = s.rows->front(), I = s.N / 2;
    const size_t out_cols = s.glu ? size_t(I) : size_t(s.N), elem = s.glu ? 2 : 4;
    Launch Ls = L;
    Ls.glu_act = s.act;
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
    // The output as a launch finds it: the values it adds onto, or bytes no GEMM leaves (a launch that wrote nothing
    // differs).
    auto reset = [&](int M) {
      const size_t n = size_t(M) * out_cols * elem;
      if (s.acc) CK(cudaMemcpy(y, y0, n, cudaMemcpyDeviceToDevice));
      else CK(cudaMemset(out, 0xFF, n));
      return n;
    };
    auto run = [&](int cfg, int M) {  // as the engine runs a configuration
      const size_t n = reset(M);
      if (s.glu) gemm_glu_staged(w, nullptr, nullptr, nullptr, I, s.K, M, Ls, cfg);
      else gemm_tc(x, s.K, w, s.N, s.K, y, s.N, M, s.acc, Ls, cfg);
      CK(cudaGetLastError());
      return n;
    };
    void* ref = dev<unsigned char>(size_t(M0) * out_cols * elem);
    CK(cudaMemcpy(ref, out, run(0, M0), cudaMemcpyDeviceToDevice));
    // configuration 0 at sampled outputs against float64 of its bf16 inputs (and y0, accumulating; the activation)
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
        want = ops::glu_act(s.act, dot(c)) * dot(I + c);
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
    // the activation: its bf16 rounding; float32 sums over K up to 17408
    const double tol = s.glu ? 1e-2 : 1e-4;
    bool same = err / scale <= tol;
    std::string what;
    int runs = 0;
    auto compare = [&](const char* who, int cfg, int M, size_t n) {
      const size_t d = words_differ(out, ref, n, count);
      same &= d == 0;
      ++runs;
      if (d) what += std::string(" ") + who + " " + std::to_string(cfg) + " at " + std::to_string(M) + " rows: " +
                     std::to_string(d) + " words differ;";
    };
    for (int M : *s.rows) {
      for (int c = s.every ? 0 : kTcTma; c < (s.every ? kTcConfigs : kTcTma + 1); ++c)
        if (c != 0 || M != M0) compare("configuration", c, M, run(c, M));
      // gemm_tc_tma on the rows the launches above staged (the first M of the most)
      const size_t n = reset(M);
      const bool ran = gemm_tc_tma(sc.abuf, w, s.N, s.K, y, s.N, M, s.acc, Ls.st, s.glu ? sc.glu : nullptr, s.act);
      CK(cudaGetLastError());
      ++direct_calls;
      direct_runs += ran;
      if (ran) compare("gemm_tc_tma, configuration", kTcTma, M, n);
      else if (s.acc) same &= words_differ(y, y0, n, count) == 0;  // nothing launched: y as it was
    }
    std::printf("  %-4s %s %d x %d%s, %d launches at %zu row counts: configuration 0's bits (sampled rel err %.1e)%s\n",
                same ? "ok" : "FAIL", s.name, s.N, s.K,
                s.glu ? (s.act == kGelu ? " (GELU)" : " (SwiGLU)") : s.acc ? " (+=)" : "", runs, s.rows->size(),
                err / scale, what.c_str());
    g_fail += !same;
    for (void* p : {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(y0), static_cast<void*>(y), ref})
      if (p) CK(cudaFree(p));
  }
  {
    const bool ok = tma ? direct_runs == direct_calls : direct_runs == 0;
    std::printf("  %-4s gemm_tc_tma ran %ld of its %ld calls: %s\n", ok ? "ok" : "FAIL", direct_runs, direct_calls,
                tma ? "all, as the device runs its kernels" : "none, as the device or the build has no kernel of it");
    g_fail += !ok;
  }
  {
    seed("gemm tc units, y");
    const int M = 300, N = 640, K = 256, pad = 3;
    const size_t room = size_t(M) * (N + pad) + 1;
    bf16* w = dev<bf16>(size_t(N) * K);
    float *x = dev<float>(size_t(M) * K), *y0 = dev<float>(size_t(M) * N), *y1 = dev<float>(room);
    k_fill_hashed_bf16<<<1024, 256>>>(w, size_t(N) * K, uint32_t(rng()), std::sqrt(3.f / K));
    k_fill_hashed<<<1024, 256>>>(x, size_t(M) * K, uint32_t(rng()), 2.f);
    gemm_tc(x, K, w, N, K, y0, N, M, false, L, 0);
    const std::vector<uint32_t> want = bits_of(y0, size_t(M) * N);
    // Whether the rows at y, ld floats apart, are configuration 0's and every other float as poison left it.
    auto rows_same = [&](const float* yv, int ld) {
      const std::vector<uint32_t> got = bits_of(y1, room);
      const size_t at = size_t(yv - y1);
      for (size_t i = 0; i < room; ++i) {
        const size_t r = i < at ? size_t(M) : (i - at) / ld, c = i < at ? 0 : (i - at) % ld;
        if (got[i] != (r < size_t(M) && c < size_t(N) ? want[r * N + c] : 0xFFFFFFFFu)) return false;
      }
      return true;
    };
    auto poison = [&] { CK(cudaMemset(y1, 0xFF, room * 4)); };
    // y one float into its buffer (4-byte aligned, not 8), then rows an odd count of floats apart
    bool same = true, direct = true;
    for (int v = 0; v < 2; ++v) {
      float* yv = y1 + (v == 0 ? 1 : 0);
      const int ld = v == 0 ? N : N + pad;
      for (int c = 0; c < kTcConfigs; ++c) {
        poison();
        gemm_tc(x, K, w, N, K, yv, ld, M, false, L, c);
        CK(cudaGetLastError());
        same &= rows_same(yv, ld);
      }
      poison();
      const bool ran = gemm_tc_tma(sc.abuf, w, N, K, yv, ld, M, false, L.st);
      CK(cudaGetLastError());
      direct &= ran == tma && (!ran || rows_same(yv, ld));
    }
    std::printf("  %-4s y at an odd float offset and rows %d floats apart, %d x %d, %d rows: every configuration "
                "gives configuration 0's bits and writes no other float\n", same ? "ok" : "FAIL", N + pad, N, K, M);
    std::printf("  %-4s ... and gemm_tc_tma, where it runs\n", direct ? "ok" : "FAIL");
    g_fail += !same + !direct;
    // Calls gemm_tc_tma cannot map launch nothing: rows or weights off a 16-byte boundary, K no multiple of 8, a
    // gate|up weight of I % 8 != 0.
    poison();
    const bool mapped = gemm_tc_tma(sc.abuf + 4, w, N, K, y1, N, M - 1, false, L.st) ||
                        gemm_tc_tma(sc.abuf, w + 4, N - 1, K, y1, N, M, false, L.st) ||
                        gemm_tc_tma(sc.abuf, w, N, K - 4, y1, N, M, false, L.st) ||
                        gemm_tc_tma(sc.abuf, w, N - 8, K, nullptr, 0, M, false, L.st, sc.glu);
    CK(cudaGetLastError());
    const std::vector<uint32_t> left = bits_of(y1, room);
    const bool none = !mapped && std::all_of(left.begin(), left.end(), [](uint32_t v) { return v == 0xFFFFFFFFu; });
    std::printf("  %-4s gemm_tc_tma launches nothing for rows or weights off a 16-byte boundary, K %% 8 != 0, "
                "I %% 8 != 0\n", none ? "ok" : "FAIL");
    g_fail += !none;
    // The device's probe refusing the kernels (injected, as a driver that loads no image of them): configuration
    // kTcTma's GEMMs keep their bits and gemm_tc_tma launches nothing; the device's own answer after.
    gemm_tc_tma_probe_fault_for_test(true);
    const bool refused = !gemm_tc_tma_supported();
    poison();
    gemm_tc(x, K, w, N, K, y1, N, M, false, L, kTcTma);
    CK(cudaGetLastError());
    const bool kept = rows_same(y1, N);
    poison();
    const bool ran = gemm_tc_tma(sc.abuf, w, N, K, y1, N, M, false, L.st);
    CK(cudaGetLastError());
    const std::vector<uint32_t> after = bits_of(y1, room);
    const bool idle = !ran && std::all_of(after.begin(), after.end(), [](uint32_t v) { return v == 0xFFFFFFFFu; });
    gemm_tc_tma_probe_fault_for_test(false);
    poison();
    const bool back = gemm_tc_tma_supported() == tma &&
                      gemm_tc_tma(sc.abuf, w, N, K, y1, N, M, false, L.st) == tma && (!tma || rows_same(y1, N));
    CK(cudaGetLastError());
    const bool ok = refused && kept && idle && back;
    std::printf("  %-4s the probe refusing gemm_tc_tma's kernels: configuration %d the same bits, gemm_tc_tma "
                "nothing launched; its own answer after (%d %d %d %d)\n", ok ? "ok" : "FAIL", kTcTma, int(refused),
                int(kept), int(idle), int(back));
    g_fail += !ok;
    // The kernels configuration kTcTma launches as the engine runs it: equal bits do not tell gemm_tc_tma's from
    // k_gemm_tc's, which the configuration falls to.
    cudaStream_t cap;
    CK(cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking));
    Launch on = L;
    on.st = cap;
    auto kernels = [&](int cfg, bool glu) {
      return launched_kernels(cap, [&] {
        if (glu) gemm_glu_staged(w, nullptr, nullptr, nullptr, N / 2, K, M, on, cfg);
        else gemm_tc(x, K, w, N, K, y0, N, M, false, on, cfg);
      });
    };
    bool own = true;
    for (const bool glu : {false, true}) own &= (kernels(kTcTma, glu) != kernels(1, glu)) == tma;
    gemm_tc_tma_probe_fault_for_test(true);
    bool fallen = !gemm_tc_tma_supported();  // the device asked here, not within a capture
    for (const bool glu : {false, true}) fallen &= kernels(kTcTma, glu) == kernels(1, glu);
    gemm_tc_tma_probe_fault_for_test(false);
    CK(cudaStreamDestroy(cap));
    CK(cudaGetLastError());
    std::printf("  %-4s configuration %d through gemm_tc and gemm_glu_staged launches %s, and configuration 1's with "
                "the probe refusing gemm_tc_tma's (%d %d)\n", own && fallen ? "ok" : "FAIL", kTcTma,
                tma ? "other kernels than configuration 1's" : "configuration 1's kernels", int(own), int(fallen));
    g_fail += !(own && fallen);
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
// cubin runs that table (tables::bucket_runs): its own (sm_80's also runs the tables of sm_86, and of sm_89 where the
// build has no sm_89 cubin); the defaults and a table of no architecture, all.  Host data alone, whatever GPU runs the
// test and whichever build.
void test_gemm_tables_compiled() {
  std::printf("every GEMM configuration a tuning table gives is compiled where the table runs\n");
  namespace t = tables;
  auto runs = [&](int bucket, int arch) { return t::bucket_runs(bucket, arch); };  // whether its cubin runs the table
  std::set<std::pair<int, int>> shapes = {{12345, 4096}, {12345, 4160}, {333, 96}};  // shapes no table lists
  for (int i = 0; i < t::kRuleCount; ++i)
    if (t::kRules[i].sku >= 0) shapes.insert({t::kRules[i].n, t::kRules[i].k});
  for (const auto& r : t::kBf16Rows) shapes.insert({r.n_min + 1, r.k_min + 1});  // in a box of the rules for the rest
  long checked = 0, missing = 0;
  // A mask of 32 bits, or the NVFP4 configurations' of 64.
  auto has = [&](unsigned long long mask, int cfg, const char* what, int tuning, int bucket, std::pair<int, int> s,
                 int rows) {
    ++checked;
    if (cfg >= 0 && cfg < 64 && (mask >> cfg & 1ull)) return;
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
          has(t::kReachFp4Skinny[b][hi], gemm_config(tuning, 1, N, K, rows), "nvfp4", tuning, b, s, rows);
        }
        // gemm_fp4_rows: a round's rows past 16 on the 16-row configuration, its last slice of 1..8 rows too
        has(t::kReachFp4Skinny[b][0], gemm_config(tuning, 1, N, K, 16), "nvfp4 slice", tuning, b, s, 16);
        for (int rows = 17; rows <= 64; ++rows)
          has(t::kReachBf16Mt[b], gemm_config(tuning, 3, N, K, rows), "bf16 round", tuning, b, s, rows);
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

}  // namespace flyx::optest
