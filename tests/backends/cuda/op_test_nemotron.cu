// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Nemotron-H's kernels against float64: a Mamba-2 mixer on the gated delta net's launchers (FLYX_GDN_RULE_SSM), experts
// with no gate (FLYX_MOE_RELU2) and the shared expert beside them.
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

namespace {

void flag(bool ok, const std::string& what) {
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
  g_fail += !ok;
}

Vec part(const Vec& v, size_t at, size_t n) {
  return Vec(v.begin() + ptrdiff_t(at), v.begin() + ptrdiff_t(at + n));
}

// A Mamba-2 block's four kernels over `rows` rows: outputs, state and window against the float64 reference; a fold and
// an in-place pass the same state bits; every row alone the same bits as all at once (Gate 4); a draft tree's rows the
// bits of their paths decoded; several layers folded in one launch the bits of each folded alone; the norm's 8-bit rows
// blocks_stage's; and a pass's bf16 in-projection rows the bits of the same values in float32.
void test_ssm(const GdnDims d, const int rows, const double tol) {
  std::printf("Mamba-2 (%d groups, %d heads of %d, state %d, conv %d, %d rows)\n", d.nk, d.nv, d.dv, d.dk, d.ck, rows);
  seed("mamba2", d.nk, d.nv, d.dk, d.dv, rows);
  const int C = d.C(), vd = d.nv * d.dv, kd = d.nk * d.dk, rep = d.nv / d.nk, ld = C + vd + d.nv;
  const float eps = 1e-5f;
  // proj rows: [x (vd) | B (kd) | C (kd) | z (vd) | dt (nv)]
  Vec proj = randv(size_t(rows) * ld), convw = randv(size_t(C) * d.ck, 0.5), convb = randv(size_t(C), 0.3),
      alog = randv(size_t(d.nv), 0.7), dtb = randv(size_t(d.nv), 1.0), D = randv(size_t(d.nv), 1.0),
      w = randv(size_t(vd), 0.3), S0 = randv(size_t(d.nv) * d.dv * d.dk, 0.2), W0 = randv(size_t(d.ck - 1) * C);
  for (double& v : alog) v = float(v + 1.0);
  for (double& v : dtb) v = float(v - 3.0);  // steps near a trained model's
  for (double& v : w) v = float(v + 1.0);
  Vec S = S0, win = W0, y(size_t(rows) * vd), conv(static_cast<size_t>(C)), o(static_cast<size_t>(vd));
  for (int r = 0; r < rows; ++r) {
    const double* in = &proj[size_t(r) * ld];
    ops::conv_row(win.data(), in, convw.data(), C, d.ck, conv.data(), convb.data());
    ops::conv_push(win.data(), in, C, d.ck);
    for (int h = 0; h < d.nv; ++h) {
      const double dt = ops::softplus(in[C + vd + h] + dtb[size_t(h)]);
      ops::ssm_row(&S[size_t(h) * d.dv * d.dk], &conv[size_t(vd + kd + h / rep * d.dk)],
                   &conv[size_t(vd + h / rep * d.dk)], &conv[size_t(h) * d.dv], dt, -std::exp(alog[size_t(h)]) * dt,
                   D[size_t(h)], d.dk, d.dv, &o[size_t(h) * d.dv]);
    }
    ops::ssm_gated_norm(o.data(), in + C, w.data(), vd, d.nk, eps, &y[size_t(r) * vd]);
  }

  const size_t ss = S0.size(), ws = W0.size();
  Vec S4(4 * ss, 0.0), W4(4 * ws, 0.0);
  std::copy(S0.begin(), S0.end(), S4.begin() + ptrdiff_t(ss));  // slot 1: the start
  std::copy(W0.begin(), W0.end(), W4.begin() + ptrdiff_t(ws));
  float *dS = up(S4), *dW = up(W4), *dproj = up(proj), *dcw = up(convw), *dcb = up(convb), *dal = up(alog),
        *ddt = up(dtb), *dD = up(D), *dw = up(w);
  float *dout = dev<float>(size_t(rows) * vd), *dy = dev<float>(size_t(rows) * vd);
  GdnBufs bf = GdnBufs::round(std::max(16, rows), d);
  bf.base = dev<float>(4 * bf.slot_stride);
  bf.qn = dev<float>(size_t(bf.rows_cap) * kd);
  bf.conv_b = dcb;
  bf.D = dD;
  DevParams* P = params(0, 1);
  flag(ssm_takes(d), "the kernels take the block");
  // `n` rows of `pr` from slot `in` (to slot `out`, < 0: none) with replay rows in slot `sel`
  auto run = [&](const float* pr, float* S_, float* W_, int in, int out, int sel, int n, float* o_) {
    gdn_conv(pr, ld, dcw, W_, ws, in, out, kSkipNever, bf, sel, P, n, 0);
    gdn_prep(bf, sel, pr + C + vd, nullptr, ld, dal, ddt, P, n, 0);
    gdn_recur(S_, ss, in, out, bf, sel, P, o_, n, nullptr, false, 0);
  };
  run(dproj, dS, dW, kSlotCur, -1, kSlotCur, rows, dout);
  gdn_gated_norm(dout, dproj + C, ld, dw, eps, dy, rows, d, 0);
  const Vec all_out = down(dout, size_t(rows) * vd), all_y = down(dy, y.size());
  expect("outputs", all_y, y, tol);
  expect("a verification leaves the state alone", part(down(dS, 4 * ss), ss, ss), S0, 1e-7);

  // fold the rows from slot 1 into slot 3, then the same pass in place
  CK(cudaMemset(bf.qn, 0xff, size_t(bf.rows_cap) * kd * sizeof(float)));  // never replayed
  gdn_recur(dS, ss, kSlotExplicit + 1, kSlotExplicit + 3, bf, kSlotExplicit + 1, P, nullptr, rows, nullptr, false, 0);
  gdn_conv_fold(dW, ws, kSlotExplicit + 1, kSlotExplicit + 3, bf, kSlotExplicit + 1, P, rows, nullptr, false, 0);
  const Vec fold_S = part(down(dS, 4 * ss), 3 * ss, ss), fold_W = part(down(dW, 4 * ws), 3 * ws, ws);
  expect("fold: state", fold_S, S, tol);
  expect("fold: conv window", fold_W, win, 1e-6);
  run(dproj, dS, dW, kSlotCur, kSlotCur, kSlotCur, rows, dout);
  expect("in place: the fold's state bits", part(down(dS, 4 * ss), ss, ss), fold_S, 0);
  expect("in place: the fold's window bits", part(down(dW, 4 * ws), ws, ws), fold_W, 0);

  // Gate 4: the rows one at a time
  {
    float *dS1 = up(S4), *dW1 = up(W4), *o1 = dev<float>(size_t(rows) * vd), *y1 = dev<float>(size_t(rows) * vd);
    const int one = kSlotExplicit + 1;
    for (int r = 0; r < rows; ++r) {
      const float* pr = dproj + size_t(r) * ld;
      run(pr, dS1, dW1, one, one, one, 1, o1 + size_t(r) * vd);
      gdn_gated_norm(o1 + size_t(r) * vd, pr + C, ld, dw, eps, y1 + size_t(r) * vd, 1, d, 0);
    }
    expect("row by row: the same recurrence bits", down(o1, size_t(rows) * vd), all_out, 0);
    expect("row by row: the same output bits", down(y1, size_t(rows) * vd), all_y, 0);
    expect("row by row: the same state bits", part(down(dS1, 4 * ss), ss, ss), fold_S, 0);
    expect("row by row: the same window bits", part(down(dW1, 4 * ws), ws, ws), fold_W, 0);
    for (void* q : {dS1, dW1, o1, y1}) CK(cudaFree(q));
  }

  // The norm's rows staged in 8 bits for the next GEMM
  if (vd / d.nk % 32 == 0) {
    blocks_stage(dy, vd, vd, rows, TL, true);
    const Q8Rows staged = q8_rows(rows, vd);
    gdn_gated_norm_split(up(all_out), dproj + C, ld, dw, eps, rows, d, TL, true);
    flag(q8_rows(rows, vd) == staged, "the norm in 8 bits: blocks_stage's rows");
  }

  // A pass on bf16 in-projection rows: the bits of the same values in float32 (a pass's own set, slot_stride 0)
  {
    Vec p16 = proj;
    for (double& v : p16) v = ops::round_bf16(v);
    float* d32 = up(p16);
    bf16* d16 = up_bf16(p16);
    GdnBufs pb = GdnBufs::prefill(rows, d);
    pb.base = dev<float>(pb.floats());
    pb.conv_b = dcb;
    pb.D = dD;
    Vec outs[2], states[2], ys[2];
    for (const int half : {0, 1}) {
      float *dS1 = up(S4), *dW1 = up(W4), *o1 = dev<float>(size_t(rows) * vd), *y1 = dev<float>(size_t(rows) * vd);
      if (half) {
        gdn_conv(d16, ld, dcw, dW1, ws, kSlotCur, kSlotCur, pb, kSlotCur, P, rows, 0);
        gdn_prep(pb, kSlotCur, d16 + C + vd, static_cast<const bf16*>(nullptr), ld, dal, ddt, P, rows, 0);
      } else {
        gdn_conv(d32, ld, dcw, dW1, ws, kSlotCur, kSlotCur, kSkipNever, pb, kSlotCur, P, rows, 0);
        gdn_prep(pb, kSlotCur, d32 + C + vd, nullptr, ld, dal, ddt, P, rows, 0);
      }
      gdn_recur(dS1, ss, kSlotCur, kSlotCur, pb, kSlotCur, P, o1, rows, nullptr, false, 0);
      gdn_gated_norm(o1, d32 + C, ld, dw, eps, y1, rows, d, 0);
      outs[half] = down(o1, size_t(rows) * vd);
      ys[half] = down(y1, size_t(rows) * vd);
      states[half] = down(dS1, 4 * ss);
      for (void* q : {dS1, dW1, o1, y1}) CK(cudaFree(q));
    }
    expect("bf16 rows: float32's recurrence bits", outs[1], outs[0], 0);
    expect("bf16 rows: float32's state bits", states[1], states[0], 0);
    for (void* q : std::initializer_list<void*>{d32, d16, pb.base}) CK(cudaFree(q));
  }

  // A draft tree (0 the anchor; 1 and 2 its children; 3 under 1; 4 and 5 under 2; 6 under 4): each row its path's bits
  if (rows >= 7 && rows <= 16) {
    const int parent[7] = {-1, 0, 0, 1, 2, 2, 4};
    TreeRows tree{};
    tree.n = 7;
    for (int r = 0; r < 7; ++r) {
      tree.depth[r] = r ? tree.depth[parent[r]] + 1 : 0;
      for (int a = r, at = tree.depth[r]; a >= 0; a = parent[a], --at) tree.path[r][at] = static_cast<unsigned char>(a);
    }
    TreeRows* dt = dev<TreeRows>(1);
    CK(cudaMemcpy(dt, &tree, sizeof(tree), cudaMemcpyHostToDevice));
    float *dSt = up(S4), *dWt = up(W4), *ot = dev<float>(size_t(7) * vd);
    gdn_conv(dproj, ld, dcw, dWt, ws, kSlotCur, -1, kSkipNever, bf, kSlotCur, P, 7, 0, -1, -1, dt);
    gdn_prep(bf, kSlotCur, dproj + C + vd, nullptr, ld, dal, ddt, P, 7, 0);
    flag(gdn_recur_tree(dSt, ss, kSlotCur, bf, kSlotCur, P, ot, 7, dt, 0), "the tree kernel takes the block");
    const Vec tree_out = down(ot, size_t(7) * vd);
    Vec want;
    for (int r = 0; r < 7; ++r) {
      float *dSp = up(S4), *dWp = up(W4), *op = dev<float>(size_t(vd));
      for (int at = 0; at <= tree.depth[r]; ++at)
        run(dproj + size_t(tree.path[r][at]) * ld, dSp, dWp, kSlotCur, kSlotCur, kSlotExplicit + 2, 1, op);
      const Vec last = down(op, size_t(vd));
      want.insert(want.end(), last.begin(), last.end());
      for (void* q : {dSp, dWp, op}) CK(cudaFree(q));
    }
    expect("a tree's rows: the bits of their paths", tree_out, want, 0);
    for (void* q : std::initializer_list<void*>{dt, dSt, dWt, ot}) CK(cudaFree(q));
  }

  // A commit of two layers in one launch each: the bits of each folded alone (the second's state another)
  if (rows <= 16) {
    Vec S4b = S4;
    for (double& v : S4b) v = float(v * 0.5);
    float *Sa = up(S4), *Sb = up(S4b), *Wa = up(W4), *Wb = up(W4);
    float *Sa1 = up(S4), *Sb1 = up(S4b), *Wa1 = up(W4);
    run(dproj, Sa, Wa, kSlotCur, -1, kSlotCur, rows, dout);  // the replay rows of slot 1
    const GdnLayer layers[2] = {{Sa, Wa, bf.base}, {Sb, Wb, bf.base}};
    GdnLayer* dl = dev<GdnLayer>(2);
    CK(cudaMemcpy(dl, layers, sizeof(layers), cudaMemcpyHostToDevice));
    const int last = rows - 1;
    int* n_dev = dev<int>(1);
    CK(cudaMemcpy(n_dev, &last, sizeof(last), cudaMemcpyHostToDevice));
    const int from = kSlotExplicit + 1, to = kSlotExplicit + 2;
    flag(gdn_fold_layers(dl, 2, ss, ws, bf, from, to, from, P, n_dev, 0), "the commit's kernels take the block");
    for (float* s : {Sa1, Sb1}) gdn_recur(s, ss, from, to, bf, from, P, nullptr, 0, n_dev, true, 0);
    gdn_conv_fold(Wa1, ws, from, to, bf, from, P, 0, n_dev, true, 0);
    expect("two layers' commit: the first's state bits", down(Sa, 4 * ss), down(Sa1, 4 * ss), 0);
    expect("two layers' commit: the second's state bits", down(Sb, 4 * ss), down(Sb1, 4 * ss), 0);
    expect("two layers' commit: the windows' bits", down(Wb, 4 * ws), down(Wa1, 4 * ws), 0);
    expect("the commit's state: the fold's bits", part(down(Sa, 4 * ss), 2 * ss, ss), fold_S, 0);
    for (void* q : std::initializer_list<void*>{Sa, Sb, Wa, Wb, Sa1, Sb1, Wa1, dl, n_dev}) CK(cudaFree(q));
  }
  for (void* q : std::initializer_list<void*>{dS, dW, dproj, dcw, dcb, dal, ddt, dD, dw, dout, dy, bf.base, bf.qn, P})
    CK(cudaFree(q));
}

// Experts with no gate over R rows: the up GEMM's rows ([I] a pair, on the inputs its kernel takes), relu^2
// (moe_act_rows; swiglu_moe_q8's 8-bit rows are moe_stage_q8's of those), the down GEMM's weighted sum; and each row
// alone, the same bits (a prompt pass's 64-row kernel sums in another order: within the tolerance).
void test_relu2_experts(int dtype, int R, int H, int I) {
  const int E = 8, top_k = 2;
  const BlockType& bt = block_type(dtype);
  seed("relu2_experts", dtype, R, E, top_k, H, I);
  const std::string tag =
      std::string(bt.name) + " " + std::to_string(H) + "x" + std::to_string(I) + " R=" + std::to_string(R);
  auto experts = [&](int N, int K, ExpertMat* m, Vec* f64) {
    const std::vector<uint8_t> raw = random_blocks(bt, size_t(E) * N * K / flyx_block_values(dtype));
    f64->resize(size_t(E) * N * K);
    for (size_t i = 0; i < f64->size(); ++i) (*f64)[i] = ops::ggml::value(dtype, raw.data(), i);
    m->n_experts = E;
    m->N = N;
    m->blk = up_blocks(dtype, raw, E * N);
    m->blk.q8 = true;
  };
  ExpertMat w_up{}, w_dn{};
  Vec ups, dns;
  experts(I, H, &w_up, &ups);
  experts(H, I, &w_dn, &dns);
  Vec x = randv(size_t(R) * H, 0.03), ew = randv(size_t(R) * top_k, 0.2);
  for (double& v : ew) v = float(v + 1.0);
  std::vector<int> eidx(size_t(R) * top_k);
  for (int r = 0; r < R; ++r) {
    eidx[size_t(r) * top_k] = int(rng() % E);
    eidx[size_t(r) * top_k + 1] = (eidx[size_t(r) * top_k] + 1 + int(rng() % (E - 1))) % E;
  }
  const int M = R * top_k;
  float *d_x = up(x), *d_ew = up(ew), *d_raw = dev<float>(size_t(M) * 2 * I), *d_act = dev<float>(size_t(M) * I),
        *d_y = dev<float>(size_t(R) * H);
  int* d_e = dev<int>(eidx.size());
  CK(cudaMemcpy(d_e, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  const MoeAct act{FLYX_MOE_RELU2, 0.f, 0.f, nullptr};
  const MoeScratch msc = moe_scratch(R, top_k, E, H, I);
  auto run = [&](const float* xr, const int* e, const float* ewr, int rows, float* raw, float* a, float* yr) {
    CK(cudaMemset(raw, 0xff, size_t(rows) * top_k * 2 * I * sizeof(float)));  // NaN: up's rows alone are written
    const int grouped = moe_gate_up(xr, H, w_up, e, rows, top_k, I, H, act, false, raw, 2 * I, &msc, TL);
    moe_act_rows(raw, 2 * I, I, act, e, a, I, rows * top_k, 0);
    moe_down(a, I, w_dn, e, ewr, rows, top_k, H, I, yr, H, false, &msc, TL, nullptr, grouped);
  };
  run(d_x, d_e, d_ew, R, d_raw, d_act, d_y);
  const Vec raw = down(d_raw, size_t(M) * 2 * I), got_act = down(d_act, size_t(M) * I),
            got_y = down(d_y, size_t(R) * H);
  Vec got_up(size_t(M) * I), want_up(size_t(M) * I), want_act(size_t(M) * I), want_y(size_t(R) * H, 0.0);
  Vec yr(static_cast<size_t>(H));
  bool apart = true;
  for (int p = 0; p < M; ++p) {
    Vec xr = part(x, size_t(p / top_k) * H, size_t(H));
    round_q8_row(xr.data(), H);
    ops::linear_expert_f64(xr.data(), H, ups.data(), eidx[size_t(p)], I, &want_up[size_t(p) * I]);
    Vec a = part(got_act, size_t(p) * I, size_t(I));
    round_q8_row(a.data(), I);
    ops::linear_expert_f64(a.data(), I, dns.data(), eidx[size_t(p)], H, yr.data());
    for (int c = 0; c < H; ++c) want_y[size_t(p / top_k) * H + c] += ew[size_t(p)] * yr[size_t(c)];
    for (int i = 0; i < I; ++i) {
      got_up[size_t(p) * I + i] = raw[size_t(p) * 2 * I + i];
      want_act[size_t(p) * I + i] = float(ops::relu2(float(raw[size_t(p) * 2 * I + i])));
      apart = apart && std::isnan(raw[size_t(p) * 2 * I + I + i]);
    }
  }
  expect("gateless experts' up " + tag, got_up, want_up, 5e-5);
  flag(apart, "gateless experts' up " + tag + ": nothing past its I columns");
  expect("gateless experts' relu^2 " + tag, got_act, want_act, 0);
  expect("gateless experts' output " + tag, got_y, want_y, 5e-5);

  // relu^2 straight into the down GEMM's 8-bit rows
  const size_t n8 = size_t(M) * I;
  auto stage = [&](bool fused, std::vector<int8_t>* q, std::vector<uint32_t>* s) {
    MoeScratch sc = msc;
    sc.q8_a = dev<int8_t>(n8);
    sc.q8_d = dev<float>(n8 / 32);
    if (fused) swiglu_moe_q8(d_raw, 2 * I, I, M, sc, false, 0, FLYX_MOE_RELU2);
    else moe_stage_q8(d_act, I, I, M, sc, false, 0);
    q->resize(n8);
    s->resize(n8 / 32);
    CK(cudaMemcpy(q->data(), sc.q8_a, n8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s->data(), sc.q8_d, n8 / 32 * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaFree(sc.q8_a));
    CK(cudaFree(sc.q8_d));
  };
  std::vector<int8_t> q0, q1;
  std::vector<uint32_t> s0, s1;
  stage(false, &q0, &s0);
  stage(true, &q1, &s1);
  flag(q0 == q1 && s0 == s1, "gateless experts' relu^2 in 8 bits " + tag + ": moe_stage_q8's rows");

  if (R > 1) {
    Vec act1, y1;
    for (int r = 0; r < R; ++r) {
      run(d_x + size_t(r) * H, d_e + size_t(r) * top_k, d_ew + size_t(r) * top_k, 1, d_raw, d_act, d_y);
      const Vec a = down(d_act, size_t(top_k) * I), o = down(d_y, size_t(H));
      act1.insert(act1.end(), a.begin(), a.end());
      y1.insert(y1.end(), o.begin(), o.end());
    }
    const bool round = R <= FLYX_MAX_ROWS;
    expect("gateless experts' relu^2, each row alone " + tag, got_act, act1, round ? 0 : 5e-5);
    if (round) expect("gateless experts' output, each row alone " + tag, got_y, y1, 0);
  }
  free_scratch(msc);
  for (const void* p : std::initializer_list<const void*>{w_up.blk.data, w_up.blk.scales, w_dn.blk.data,
                                                          w_dn.blk.scales, d_x, d_ew, d_raw, d_act, d_y, d_e})
    if (p) CK(cudaFree(const_cast<void*>(p)));
}

// The shared expert beside them: relu^2 of its up rows in float32 and staged, and its output added as it is.
void test_relu2_shared() {
  const int R = 5, S = 192, H = 2688;
  seed("relu2_shared", R, S, H);
  const Vec u = randv(size_t(R) * S, 1.0), x = randv(size_t(R) * H, 1.0), e = randv(size_t(R) * H, 1.0),
            b = randv(size_t(R) * H, 1.0);
  Vec want(u.size()), sum(x.size()), from(x.size());
  for (size_t i = 0; i < u.size(); ++i) want[i] = ops::relu2(u[i]);
  for (size_t i = 0; i < x.size(); ++i) sum[i] = x[i] + e[i], from[i] = b[i] + e[i];
  float *du = up(u), *dy = dev<float>(u.size());
  swiglu(du, S, S, dy, S, R, 0, FLYX_MOE_RELU2);
  expect("a gateless shared expert's relu^2", down(dy, u.size()), want, 1e-6);
  blocks_stage(dy, S, S, R, TL, true);
  const Q8Rows staged = q8_rows(R, S);
  swiglu_split(du, S, S, R, TL, true, nullptr, {}, FLYX_MOE_RELU2);
  flag(q8_rows(R, S) == staged, "a gateless shared expert's relu^2 in 8 bits: blocks_stage's rows");
  for (const int h : {H, 139}) {  // float4 and scalar kernels
    const size_t n = size_t(R) * h;
    const Vec xh = part(x, 0, n), eh = part(e, 0, n), bh = part(b, 0, n);
    float *dx = up(xh), *de = up(eh), *db = up(bh), *d1 = up(part(xh, 0, size_t(h)));
    shared_expert_add(d1, d1, nullptr, de, 1, h, 0);
    shared_expert_add(dx, dx, nullptr, de, R, h, 0);
    const Vec all = down(dx, n);
    expect("a shared expert added as it is (H=" + std::to_string(h) + ")", all, part(sum, 0, n), 1e-6);
    expect("... the first row alone, the same bits", down(d1, size_t(h)), part(all, 0, size_t(h)), 0);
    shared_expert_add(dx, dx, nullptr, de, R, h, 0, db);
    expect("... onto rows of their own", down(dx, n), part(from, 0, n), 1e-6);
    for (void* q : {dx, de, db, d1}) CK(cudaFree(q));
  }
  CK(cudaFree(du));
  CK(cudaFree(dy));
}

}  // namespace

void test_nemotron_h() {
  const auto ssm = [](int groups, int heads, int state, int head, int conv) {
    return GdnDims{groups, heads, state, head, conv, 0, 0, FLYX_GDN_RULE_SSM};
  };
  test_ssm(ssm(2, 4, 16, 16, 4), 7, 1e-5);      // the tiny model's kind
  test_ssm(ssm(2, 4, 32, 48, 4), 37, 1e-5);     // several staged chunks, a partial block of state rows
  test_ssm(ssm(8, 64, 128, 64, 4), 1, 1e-5);    // Nemotron-3-Nano's dims: plain decoding
  test_ssm(ssm(8, 64, 128, 64, 4), 9, 1e-5);    // ... a round
  test_ssm(ssm(8, 64, 128, 64, 4), 130, 1e-5);  // ... a pass
  test_ssm(ssm(1, 2, 64, 64, 3), 9, 1e-5);      // one group, the generic conv
  for (const int dtype : {FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q5_0, FLYX_DT_GGML_Q4_0})
    for (const int R : {1, 4, 16, 100}) test_relu2_experts(dtype, R, 256, 224);
  // Widths past a 256-value span that end inside one, as Nemotron-3-Nano's 2688 and 1856 do: a round and the prompt
  // pass's 64-row kernel
  for (const int R : {4, 100}) test_relu2_experts(FLYX_DT_GGML_Q5_0, R, 672, 480);
  test_relu2_shared();
}

}  // namespace flyx::optest
