// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: DSpine (dspine.cu) as regions/layers.cpp's dspine_block runs it, its GEMMs between the kernels, against
// ops/dspine/ref.h in float64 on the same bf16 weights: the bridge's write (the normalized rows, their rms, the codes,
// the gate projections and messages, the rows after it, the rows before it), and the walk (each candidate's scaled head
// row and base score, the senders' codes, the heads through the last write and the codes' pred | prev, every sender's
// pick, the chain; the test's oracle tokens in its place).  Each GEMM, on bf16 inputs as every round's, is held to the
// reference on the rows the kernel before it left, which the reference rounds as the GEMM does (ops::dspine_mv): a
// value float32 and float64 round to neighbouring bf16 values would move a product by a bf16 step, not an order of
// sums.  As a model with hyper-connections runs them (Launch::parts3: three bf16 parts), against the reference on
// those rows exact (ops::DSpineBridge::exact); as a model with routed experts does (Launch::parts2: two bf16 parts),
// against the reference on those rows as two bf16 parts (ops::DSpineBridge::two).
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {
namespace {

struct Bridge {
  int H, C, R, V;
  Vec codebook, gate, pred, prev, bias, read, write;  // bf16 values (the backend's), bias float32
  bf16 *d_codebook, *d_packed, *d_read, *d_write, *d_write_t;
  float* d_bias;
  // parts: the GEMMs' inputs, 1 bf16, 2 and 3 bf16 parts
  ops::DSpineBridge ref(int parts) const {
    return {H, C, R, 1e-6, codebook.data(), gate.data(), pred.data(), prev.data(), bias.data(), parts == 3, parts == 2};
  }
};

Bridge random_bridge(int H, int C, int R, int V) {
  Bridge b{H, C, R, V};
  b.codebook = randv(size_t(V) * C);
  b.gate = randv(size_t(R) * C, 1 / std::sqrt(double(C)));
  b.pred = randv(size_t(R) * C, 1 / std::sqrt(double(C)));
  b.prev = randv(size_t(R) * C, 1 / std::sqrt(double(C)));
  b.read = randv(size_t(C) * H, 1 / std::sqrt(double(H)));
  b.write = randv(size_t(H) * R, 1.5 / std::sqrt(double(R)));
  b.bias = randv(size_t(R), 0.5);
  for (Vec* v : {&b.codebook, &b.gate, &b.pred, &b.prev, &b.read, &b.write}) round_bf16(*v);
  for (auto& x : b.bias) x = double(float(x));
  Vec packed(b.gate);
  packed.insert(packed.end(), b.pred.begin(), b.pred.end());
  packed.insert(packed.end(), b.prev.begin(), b.prev.end());
  Vec write_t(b.write.size());
  for (int h = 0; h < H; ++h)
    for (int r = 0; r < R; ++r) write_t[size_t(r) * H + h] = b.write[size_t(h) * R + r];
  b.d_codebook = up_bf16(b.codebook);
  b.d_packed = up_bf16(packed);
  b.d_read = up_bf16(b.read);
  b.d_write = up_bf16(b.write);
  b.d_write_t = up_bf16(write_t);
  b.d_bias = up(b.bias);
  return b;
}

DevParams* anchored(int anchor, int position = 5, int oracle_len = 0) {
  DevParams p{};
  p.position = position;
  p.anchor = anchor;
  p.oracle_len = oracle_len;
  DevParams* d = dev<DevParams>(1);
  CK(cudaMemcpy(d, &p, sizeof(p), cudaMemcpyHostToDevice));
  return d;
}

// The parts the GEMMs take their inputs as, for a test's label.
std::string parts_label(int parts) {
  return parts == 3 ? " (three bf16 parts)" : parts == 2 ? " (two bf16 parts)" : " (bf16 inputs)";
}

// The write over `rows` rows, as dspine_block runs it (a layer's GEMMs on 1..16 rows), a kernel at a time; parts 3:
// as a model with hyper-connections runs it, its GEMMs on three bf16 parts; 2: as a model with routed experts, two.
void test_dspine_write(int H, int C, int R, int rows, int parts = 1) {
  std::printf("dspine write, hidden %d, code %d, rank %d, %d rows%s\n", H, C, R, rows,
              parts == 1 ? "" : parts_label(parts).c_str());
  seed("dspine write", H, C, R, rows);
  const int V = 300, anchor = 17;
  const Bridge b = random_bridge(H, C, R, V);
  const ops::DSpineBridge br = b.ref(parts);
  Launch L = TL;
  L.parts3 = parts == 3;
  L.parts2 = parts == 2;
  const std::string inputs = parts_label(parts);
  Vec x = randv(size_t(rows) * H, 2.0);
  for (auto& v : x) v = double(float(v));  // the rows as the device holds them
  Vec packed(b.gate);  // gate | pred | prev [3 R, C], as the device holds them
  packed.insert(packed.end(), b.pred.begin(), b.pred.end());
  packed.insert(packed.end(), b.prev.begin(), b.prev.end());
  float *dx = up(x), *dxn = dev<float>(x.size()), *drms = dev<float>(rows), *dcodes = dev<float>(size_t(rows) * C);
  float *dgates = dev<float>(size_t(rows) * 3 * R), *dmsg = dev<float>(size_t(rows) * R);
  float *dg = dev<float>(size_t(rows) * R), *dd = dev<float>(x.size()), *dbefore = dev<float>(x.size());
  DevParams* P = anchored(anchor);
  Vec rms(rows), xn(x.size());
  for (int r = 0; r < rows; ++r) {
    rms[size_t(r)] = ops::dspine_rms(&x[size_t(r) * H], H);
    for (int h = 0; h < H; ++h) xn[size_t(r) * H + h] = x[size_t(r) * H + h] / (rms[size_t(r)] + br.eps);
  }
  dspine_normalize(dx, H, 1e-6f, rows, dxn, drms, 0);
  expect("their rms", down(drms, rms.size()), rms, 1e-6);
  expect("the normalized rows", down(dxn, xn.size()), xn, 1e-6);
  const Vec gxn = down(dxn, xn.size()), grms = down(drms, rms.size());
  gemm(dxn, H, b.d_read, C, H, dcodes, C, rows, false, L);
  Vec u(size_t(rows) * C);
  for (int r = 0; r < rows; ++r) ops::dspine_mv(br, b.read.data(), C, H, &gxn[size_t(r) * H], &u[size_t(r) * C]);
  expect("read on the normalized rows" + inputs, down(dcodes, u.size()), u, 2e-5);
  Vec code = down(dcodes, u.size());
  dspine_codes(dcodes, C, b.d_codebook, P, 1e-6f, rows, 0);
  ops::dspine_token_code(br, anchor, code.data());
  for (int r = 1; r < rows; ++r) ops::dspine_code_of(br, &code[size_t(r) * C]);
  expect("the codes (the anchor's its token's)", down(dcodes, code.size()), code, 1e-6);
  const Vec gcode = down(dcodes, code.size());
  gemm(dcodes, C, b.d_packed, 3 * R, C, dgates, 3 * R, rows, false, L);
  Vec gates(size_t(rows) * 3 * R);
  for (int r = 0; r < rows; ++r)
    ops::dspine_mv(br, packed.data(), 3 * R, C, &gcode[size_t(r) * C], &gates[size_t(r) * 3 * R]);
  expect("gate | pred | prev on the codes" + inputs, down(dgates, gates.size()), gates, 2e-5);
  const Vec ggates = down(dgates, gates.size());
  dspine_message(dgates, R, b.d_bias, rows, dmsg, dg, 0);
  Vec g(size_t(rows) * R), m(size_t(rows) * R, 0.0);
  for (int r = 0; r < rows; ++r) {
    const double* q = &ggates[size_t(r) * 3 * R];
    std::copy(q, q + R, g.begin() + std::ptrdiff_t(size_t(r) * R));
    if (r > 0) ops::dspine_message_of(br, q, q - 2 * R, q - R, &m[size_t(r) * R]);  // the sender's pred and prev
  }
  expect("their gate projections", down(dg, g.size()), g, 0);
  expect("the messages", down(dmsg, m.size()), m, 2e-6);
  const Vec gm = down(dmsg, m.size());
  gemm(dmsg, R, b.d_write, H, R, dd, H, rows, false, L);
  Vec d(x.size());
  for (int r = 0; r < rows; ++r) ops::dspine_mv(br, b.write.data(), H, R, &gm[size_t(r) * R], &d[size_t(r) * H]);
  expect(parts == 1 ? "write on the messages (bf16 inputs where the rank is a multiple of 32)"
                    : "write on the messages" + parts_label(parts) + ", float32 where the rank is no multiple of 32",
         down(dd, d.size()), d, 2e-5);
  const Vec gd = down(dd, d.size());
  dspine_apply(dx, dd, drms, H, rows, dbefore, 0);
  Vec want = x;
  for (int r = 1; r < rows; ++r)
    for (int h = 0; h < H; ++h) want[size_t(r) * H + h] += grms[size_t(r)] * gd[size_t(r) * H + h];
  expect("the rows after the write", down(dx, x.size()), want, 1e-6);
  expect("the rows before it", down(dbefore, x.size()), x, 0);
  for (float* p : {dx, dxn, drms, dcodes, dgates, dmsg, dg, dd, dbefore}) CK(cudaFree(p));
}

// The walk over the n rows after the anchor (k candidates a row), as dspine_block runs it: the candidates' heads as the
// norm scales them and their base scores, the senders' codes, the heads through the last write and the codes' pred |
// prev on the round GEMMs (bf16 inputs; parts 3: three bf16 parts, 16 rows a launch, as a model with hyper-connections
// runs them; 2: two, as a model with routed experts does), every sender's pick, the chain.  The picks are held to the
// float64 scores of the same senders on the rows those GEMMs took: the best, or within float32's sums of it; the chain
// to the float64 walk's drafts (its scores from its own codes and heads) where every pick is that walk's best too.
void test_dspine_walk(int H, int C, int R, int k, int n, int parts = 1) {
  std::printf("dspine walk, hidden %d, code %d, rank %d, %d candidates, %d rows%s\n", H, C, R, k, n,
              parts == 1 ? "" : parts_label(parts).c_str());
  seed("dspine walk", H, C, R, k, n);
  const int V = 2000, anchor = 42;
  const Bridge b = random_bridge(H, C, R, V);
  Vec W = randv(size_t(V) * H, 0.5), nw = randv(size_t(H), 0.2);
  round_bf16(W);
  for (auto& w : nw) w = double(float(1 + w));
  Vec before = randv(size_t(n + 1) * H, 2.0), g = randv(size_t(n + 1) * R), rms(size_t(n + 1));
  for (int r = 0; r <= n; ++r) rms[size_t(r)] = ops::dspine_rms(&before[size_t(r) * H], H);
  for (auto& v : before) v = double(float(v));
  for (auto& v : g) v = double(float(v));
  for (auto& v : rms) v = double(float(v));
  std::vector<int> cand(size_t(n) * k);
  std::uniform_int_distribution<int> tok(0, V - 1);
  for (int t = 0; t < n; ++t)  // distinct tokens a row, as a top-k's
    for (int c = 0; c < k; ++c) {
      int v;
      do v = tok(rng);
      while (std::find(cand.begin() + size_t(t) * k, cand.begin() + size_t(t) * k + c, v) !=
             cand.begin() + size_t(t) * k + c);
      cand[size_t(t) * k + c] = v;
    }
  const ops::DSpineBridge br = b.ref(parts);
  auto head_row = [&](int32_t t) { return &W[size_t(t) * H]; };
  const int senders = 1 + (n - 1) * k;
  auto row_of = [k](int i) { return i == 0 ? 0 : 1 + (i - 1) / k; };  // the row after sender i, less one
  // float64 on its own codes and heads: each sender's scores of the row after it, and the walk's drafts
  std::vector<double> own_scores(size_t(senders) * k);
  Vec e(size_t(senders) * C);
  for (int i = 0; i < senders; ++i) {
    const int t = row_of(i);
    ops::dspine_token_code(br, i == 0 ? anchor : cand[size_t(i) - 1], &e[size_t(i) * C]);
    for (int c = 0; c < k; ++c)
      own_scores[size_t(i) * k + c] = ops::dspine_score(br, b.write.data(), nw.data(), &before[size_t(t + 1) * H],
                                                        rms[size_t(t + 1)], &g[size_t(t + 1) * R], &e[size_t(i) * C],
                                                        head_row(cand[size_t(t) * k + c]));
  }
  std::vector<int32_t> want(static_cast<size_t>(n));
  {
    std::vector<int32_t> c32(cand.begin(), cand.end());
    ops::dspine_walk(br, b.write.data(), nw.data(), before.data(), rms.data(), g.data(), c32.data(), k, n, anchor,
                     head_row, want.data());
  }
  int* dcand = dev<int>(cand.size());
  CK(cudaMemcpy(dcand, cand.data(), cand.size() * 4, cudaMemcpyHostToDevice));
  bf16* dW = up_bf16(W);
  float *dnw = up(nw), *dbefore = up(before), *dg = up(g), *drms = up(rms);
  float *dheads = dev<float>(size_t(n) * k * H), *dbase = dev<float>(size_t(n) * k);
  float* dtg = dev<float>(size_t(n) * k * R);
  float *dcodes = dev<float>(size_t(senders) * C), *dsv = dev<float>(size_t(senders) * 2 * R);
  int *dpick = dev<int>(size_t(senders)), *ddrafts = dev<int>(size_t(n));
  DevParams* P = anchored(anchor);
  Launch walk = TL;  // as dspine_block: a round's kernel, every row in one launch (on parts: 16 rows a launch)
  walk.round_rows = true;
  walk.parts3 = parts == 3;
  walk.parts2 = parts == 2;
  dspine_heads(dcand, dW, dnw, dbefore, H, k, n * k, dheads, dbase, 0);
  {  // a packed head (W null): the rows given as float32 (embed_blocks') in heads, the same bits
    std::vector<float> rows(size_t(n) * k * H);
    for (int i = 0; i < n * k; ++i)
      for (int h = 0; h < H; ++h) rows[size_t(i) * H + h] = float(W[size_t(cand[size_t(i)]) * H + h]);
    float *dheads2 = dev<float>(rows.size()), *dbase2 = dev<float>(size_t(n) * k);
    CK(cudaMemcpy(dheads2, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice));
    dspine_heads(dcand, nullptr, dnw, dbefore, H, k, n * k, dheads2, dbase2, 0);
    const bool same = down(dheads2, rows.size()) == down(dheads, rows.size()) &&
                      down(dbase2, size_t(n) * k) == down(dbase, size_t(n) * k);
    std::printf("  %-4s %-48s\n", same ? "ok" : "FAIL", "a packed head's rows (W null): the same bits");
    g_fail += !same;
    CK(cudaFree(dheads2));
    CK(cudaFree(dbase2));
  }
  gemm(dheads, H, b.d_write_t, R, H, dtg, R, n * k, false, walk);
  dspine_senders(P, dcand, b.d_codebook, C, senders, dcodes, 0);
  gemm(dcodes, C, b.d_packed + size_t(R) * C, 2 * R, C, dsv, 2 * R, senders, false, walk);
  dspine_scores(dg, dsv, b.d_bias, dtg, dbase, drms, R, k, senders, dpick, 0);
  dspine_walk(P, dcand, dpick, k, n, nullptr, ddrafts, 0);
  // the heads as the norm scales them, head * nw, and the base scores <before_{t+1}, head * nw>
  Vec heads(size_t(n) * k * H), base(size_t(n) * k);
  for (int i = 0; i < n * k; ++i) {
    double s = 0;
    for (int h = 0; h < H; ++h) {
      const double v = W[size_t(cand[size_t(i)]) * H + h] * nw[size_t(h)];
      heads[size_t(i) * H + h] = v;
      s += before[size_t(i / k + 1) * H + h] * v;
    }
    base[size_t(i)] = s;
  }
  expect("the candidates' heads, scaled", down(dheads, heads.size()), heads, 1e-6);
  expect("the candidates' base scores", down(dbase, base.size()), base, 2e-5);
  expect("the senders' codes", down(dcodes, e.size()), e, 1e-6);
  // the two GEMMs on the rows the kernels before them left: write^T of each head, pred | prev of each code
  const Vec gheads = down(dheads, heads.size()), gcodes = down(dcodes, e.size());
  Vec tg(size_t(n) * k * R), sv(size_t(senders) * 2 * R);
  for (int i = 0; i < n * k; ++i)
    ops::dspine_through_write(br, b.write.data(), &gheads[size_t(i) * H], &tg[size_t(i) * R]);
  for (int i = 0; i < senders; ++i) {
    ops::dspine_mv(br, b.pred.data(), R, C, &gcodes[size_t(i) * C], &sv[size_t(i) * 2 * R]);
    ops::dspine_mv(br, b.prev.data(), R, C, &gcodes[size_t(i) * C], &sv[size_t(i) * 2 * R + R]);
  }
  const std::string inputs = parts_label(parts);
  expect("the heads through write^T" + inputs, down(dtg, tg.size()), tg, 2e-5);
  expect("the codes' pred | prev" + inputs, down(dsv, sv.size()), sv, 2e-5);
  // the picks: each the best of the float64 scores on those rows, or within float32's sums of it
  std::vector<double> ref_scores(size_t(senders) * k);
  Vec m(static_cast<size_t>(R));
  for (int i = 0; i < senders; ++i) {
    const int t = row_of(i);
    ops::dspine_message_of(br, &g[size_t(t + 1) * R], &sv[size_t(i) * 2 * R], &sv[size_t(i) * 2 * R + R], m.data());
    for (int c = 0; c < k; ++c) {
      const size_t at = size_t(t) * k + c;
      ref_scores[size_t(i) * k + c] = ops::dspine_score_of(br, &before[size_t(t + 1) * H], rms[size_t(t + 1)],
                                                           m.data(), &gheads[at * H], &tg[at * R]);
    }
  }
  const std::vector<int> pick = down_i(dpick, size_t(senders)), drafts = down_i(ddrafts, size_t(n));
  double worst = 0, scale = 1e-30;
  int exact = 0, own = 0;
  for (int i = 0; i < senders; ++i) {
    const double* sc = &ref_scores[size_t(i) * k];
    const double* so = &own_scores[size_t(i) * k];
    const double best = *std::max_element(sc, sc + k);
    for (int c = 0; c < k; ++c) scale = std::max(scale, std::fabs(sc[c]));
    worst = std::max(worst, best - sc[pick[size_t(i)]]);
    exact += sc[pick[size_t(i)]] == best;
    own += so[pick[size_t(i)]] == *std::max_element(so, so + k);
  }
  const bool picks_ok = worst <= 1e-5 * scale;
  std::printf("  %-4s %-48s %d / %d the float64 best, the others %.1e below (scale %.1e)\n", picks_ok ? "ok" : "FAIL",
              "every sender's pick", exact, senders, worst, scale);
  if (!picks_ok) ++g_fail;
  // the chain through the picks; where it is the float64 walk's (every pick its best), its drafts
  bool chain_ok = true;
  int j = pick[0];
  chain_ok = chain_ok && drafts[0] == cand[size_t(j)];
  for (int t = 1; t < n; ++t) {
    j = pick[size_t(1 + (t - 1) * k + j)];
    chain_ok = chain_ok && drafts[size_t(t)] == cand[size_t(t) * k + j];
  }
  const bool same = std::equal(drafts.begin(), drafts.end(), want.begin());
  const bool walk_ok = chain_ok && (same || own < senders);
  std::printf("  %-4s %-48s %s\n", walk_ok ? "ok" : "FAIL", "the chain through the picks",
              same ? "the float64 walk's drafts" : "(a near tie went the other way)");
  if (!walk_ok) ++g_fail;
  // the test's tokens in place of the walk's
  std::vector<int> oracle(64);
  for (size_t i = 0; i < oracle.size(); ++i) oracle[i] = int(i) * 7 % V;
  int* doracle = dev<int>(oracle.size());
  CK(cudaMemcpy(doracle, oracle.data(), oracle.size() * 4, cudaMemcpyHostToDevice));
  DevParams* Po = anchored(anchor, 5, int(oracle.size()));
  dspine_walk(Po, dcand, dpick, k, n, doracle, ddrafts, 0);
  const std::vector<int> od = down_i(ddrafts, size_t(n));
  bool oracle_ok = true;
  for (int i = 0; i < n; ++i) oracle_ok = oracle_ok && od[size_t(i)] == oracle[size_t(5 + 1 + i)];
  std::printf("  %-4s %-48s\n", oracle_ok ? "ok" : "FAIL", "the oracle's tokens in the walk's place");
  if (!oracle_ok) ++g_fail;
}

}  // namespace

void test_dspine() {
  test_dspine_write(64, 32, 16, 16);      // the tiny drafter's
  test_dspine_write(5120, 1024, 512, 16); // the 27B's
  test_dspine_write(4096, 1024, 512, 7);  // the 8B's, a block of fewer rows
  test_dspine_walk(64, 32, 16, 16, 15);
  test_dspine_walk(5120, 1024, 512, 16, 15);
  test_dspine_walk(4096, 1024, 512, 8, 6);
  test_dspine_walk(64, 32, kDSpineMaxRank, FLYX_DSPINE_MAX_TOPK, 2);  // the widest rank open takes: shared memory full
  // as a model with hyper-connections runs them (Qwen4Exp's: Launch::parts3), the reference's inputs exact; as a
  // model with routed experts does (Launch::parts2), the reference's inputs two bf16 parts
  for (int parts : {3, 2}) {
    test_dspine_write(64, 32, 16, 8, parts);  // the tiny Qwen4Exp's drafter: a block of 8
    test_dspine_write(4096, 1024, 512, 16, parts);
    test_dspine_walk(64, 32, 16, 16, 7, parts);
    test_dspine_walk(4096, 1024, 512, 16, 15, parts);
  }
}

}  // namespace flyx::optest
