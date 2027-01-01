// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Nemotron-H's kernels against float64: a Mamba-2 mixer on the gated delta net's launchers (FLYX_GDN_RULE_SSM), experts
// with no gate (FLYX_MOE_RELU2) and the shared expert beside them.
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gdn_prefill_fast.cuh"
#include "backends/cuda/kernels/moe_prefill_fast.cuh"
#include "tests/backends/cuda/op_test.cuh"
#include "tests/backends/cuda/moe_calls.h"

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
    CK(cuda_copy(dt, &tree, sizeof(tree), cudaMemcpyHostToDevice));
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
    CK(cuda_copy(dl, layers, sizeof(layers), cudaMemcpyHostToDevice));
    const int last = rows - 1;
    int* n_dev = dev<int>(1);
    CK(cuda_copy(n_dev, &last, sizeof(last), cudaMemcpyHostToDevice));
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
  CK(cuda_copy(d_e, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  const MoeAct act{FLYX_MOE_RELU2, 0.f, 0.f, nullptr};
  const MoeScratch msc = moe_scratch(R, top_k, E, H, I);
  auto run = [&](const float* xr, const int* e, const float* ewr, int rows, float* raw, float* a, float* yr) {
    CK(cudaMemset(raw, 0xff, size_t(rows) * top_k * 2 * I * sizeof(float)));  // NaN: up's rows alone are written
    const int grouped = moe_gate_up(xr, H, w_up, e, rows, top_k, I, H, act, false, raw, 2 * I, &msc, TL);
    moe_act_rows(raw, 2 * I, I, act, e, a, I, rows * top_k, 0);
    moe_down(a, I, w_dn, e, ewr, rows, top_k, H, I, yr, H, false, &msc, TL, [&](MoeDown& p) { p.grouped = grouped; });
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

  // relu^2 straight into the down GEMM's 8-bit rows (swiglu_moe_q8), plus fused gateless Q8 output kernels:
  // dp4a_q8out (rounds R <= 16 across Q8_0/Q5_0/Q4_0/IQ4_NL) and contiguous mmq_q8out + OUT16 down (prefill R > 16
  // across Q8_0/Q5_0/Q4_0).
  const size_t n8 = size_t(M) * I;
  const int iu = I / 32;
  auto stage = [&](bool fused, std::vector<int8_t>* q, std::vector<uint32_t>* s) {
    MoeScratch sc = msc;
    sc.q8_a = dev<int8_t>(n8);
    sc.q8_d = dev<float>(n8 / 32);
    if (fused) swiglu_moe_q8(d_raw, 2 * I, I, M, sc, false, 0, FLYX_MOE_RELU2);
    else moe_stage_q8(d_act, I, I, M, sc, false, 0);
    q->resize(n8);
    s->resize(n8 / 32);
    CK(cuda_copy(q->data(), sc.q8_a, n8, cudaMemcpyDeviceToHost));
    CK(cuda_copy(s->data(), sc.q8_d, n8 / 32 * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaFree(sc.q8_a));
    CK(cudaFree(sc.q8_d));
  };
  std::vector<int8_t> q0, q1;
  std::vector<uint32_t> s0, s1;
  stage(false, &q0, &s0);
  stage(true, &q1, &s1);
  flag(q0 == q1 && s0 == s1, "gateless experts' relu^2 in 8 bits " + tag + ": moe_stage_q8's rows");

  // Expected exact half-group sums dg * float(sum_16 q) for any I % 32 == 0.
  std::vector<uint32_t> want_mins(size_t(M) * iu * 2);
  for (int p = 0; p < M; ++p) {
    for (int grp = 0; grp < iu; ++grp) {
      float dg = 0.f;
      std::memcpy(&dg, &s0[size_t(p) * iu + grp], sizeof(float));
      for (int half = 0; half < 2; ++half) {
        int s16 = 0;
        for (int j = 0; j < 16; ++j) s16 += int(q0[size_t(p) * I + size_t(grp) * 32 + half * 16 + j]);
        const float val = dg * float(s16);
        std::memcpy(&want_mins[(size_t(p) * iu + grp) * 2 + half], &val, sizeof(float));
      }
    }
  }

  // Gate 2 + Gate 4: fused gateless moe_dp4a_q8out for rounds (R <= 16) across all kNoLocalTable types.
  if (R <= FLYX_MAX_ROWS && I % 32 == 0) {
    flag(moe_dp4a_q8out_takes(w_up, R, top_k, I, H, &msc, TL, nullptr, FLYX_MOE_RELU2),
         "gateless dp4a_q8out takes " + tag);
    flag(!moe_dp4a_q8out_takes(w_up, R, top_k, I, H, &msc, TL, nullptr, FLYX_MOE_SWIGLU),
         "gated dp4a_q8out rejects N==I without W_up " + tag);
    float* q8_buf = dev<float>(n8);
    for (const bool mins : {false, true}) {
      CK(cudaMemset(q8_buf, 0, n8 * sizeof(float)));
      const MoeQ8Out qo = moe_q8_out_in(q8_buf, M, I, mins);
      const int grp_q = moe_gate_up(d_x, H, w_up, d_e, R, top_k, I, H, act, true, nullptr, I, &msc, TL,
                                    [&](MoeGateUp& p) { p.out_q8 = qo; });
      std::vector<int8_t> ga(n8);
      std::vector<uint32_t> gd(n8 / 32), gs(mins ? n8 / 16 : 0);
      CK(cuda_copy(ga.data(), qo.q8_a, n8, cudaMemcpyDeviceToHost));
      CK(cuda_copy(gd.data(), qo.q8_d, gd.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      if (mins) CK(cuda_copy(gs.data(), qo.q8_s, gs.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      bool ok = (ga == q0 && gd == s0 && (!mins || gs == want_mins));
      if (R > 1) {
        float* r1_buf = dev<float>(size_t(top_k) * I);
        const MoeQ8Out qo1 = moe_q8_out_in(r1_buf, top_k, I, mins);
        std::vector<int8_t> a1(size_t(top_k) * I);
        std::vector<uint32_t> d1(size_t(top_k) * iu), m1(mins ? size_t(top_k) * iu * 2 : 0);
        for (int r = 0; r < R; ++r) {
          moe_gate_up(d_x + size_t(r) * H, H, w_up, d_e + size_t(r) * top_k, 1, top_k, I, H, act, true, nullptr, I,
                      &msc, TL, [&](MoeGateUp& p) { p.out_q8 = qo1; });
          CK(cuda_copy(a1.data(), qo1.q8_a, a1.size(), cudaMemcpyDeviceToHost));
          CK(cuda_copy(d1.data(), qo1.q8_d, d1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
          if (mins) CK(cuda_copy(m1.data(), qo1.q8_s, m1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
          ok &= std::memcmp(a1.data(), ga.data() + size_t(r) * top_k * I, a1.size()) == 0;
          ok &= std::memcmp(d1.data(), gd.data() + size_t(r) * top_k * iu, d1.size() * sizeof(uint32_t)) == 0;
          if (mins)
            ok &= std::memcmp(m1.data(), gs.data() + size_t(r) * top_k * iu * 2, m1.size() * sizeof(uint32_t)) == 0;
        }
        CK(cudaFree(r1_buf));
      }
      flag(ok, "gateless dp4a_q8out " + tag + " mins=" + std::to_string(int(mins)) + ": bit-exact & row-independent");
      if (!mins) {
        MoeScratch dn_sc = msc;
        dn_sc.q8_a = qo.q8_a;
        dn_sc.q8_d = qo.q8_d;
        dn_sc.q8_s = qo.q8_s;
        dn_sc.stage_elems = n8;
        dn_sc.prompt_q8_elems = 0;
        float* d_y_q = dev<float>(size_t(R) * H);
        moe_down(q8_buf, I, w_dn, d_e, d_ew, R, top_k, H, I, d_y_q, H, false, &dn_sc, TL,
                 [&](MoeDown& p) { p.q8_ready = true; p.grouped = grp_q; });
        expect("gateless dp4a_q8out -> down " + tag, down(d_y_q, size_t(R) * H), got_y, 0);
        CK(cudaFree(d_y_q));
      }
    }
    CK(cudaFree(q8_buf));
  }

  // Gate 2: contiguous prefill k_moe_q8_0_mmq_fast Q8_RELU2 epilogue + OUT16 down for Q8_0/Q5_0/Q4_0/IQ4_NL.
  const bool is_fast = dtype == FLYX_DT_GGML_Q8_0 || dtype == FLYX_DT_GGML_Q5_0 || dtype == FLYX_DT_GGML_Q4_0 ||
                       dtype == FLYX_DT_GGML_IQ4_NL;
  if (R > FLYX_MAX_ROWS && I % 32 == 0 && H % 64 == 0) {
    KernelOptions opt_fast = opts(TL);
    opt_fast.moe_q8_fast = true;
    Launch Lfast = TL;
    Lfast.opt = &opt_fast;
    flag(!moe_mmq_fast_q8out_takes(w_up, R, top_k, I, H, &msc, TL, FLYX_MOE_RELU2),
         "gateless mmq_q8out rejects moe_q8_fast=0 " + tag);
    flag(moe_mmq_fast_q8out_takes(w_up, R, top_k, I, H, &msc, Lfast, FLYX_MOE_RELU2) == is_fast,
         "gateless mmq_q8out takes " + tag);
    if (is_fast) {
      // Unfused reference under moe_q8_fast=1: k_moe_q8_0_mmq_fast(up) + relu^2 + Q8 stage + down.
      float *d_raw_f = dev<float>(size_t(M) * 2 * I), *d_act_f = dev<float>(size_t(M) * I),
            *d_y_f = dev<float>(size_t(R) * H);
      CK(cudaMemset(d_raw_f, 0xff, size_t(M) * 2 * I * sizeof(float)));
      const int grp_f = moe_gate_up(d_x, H, w_up, d_e, R, top_k, I, H, act, false, d_raw_f, 2 * I, &msc, Lfast);
      moe_act_rows(d_raw_f, 2 * I, I, act, d_e, d_act_f, I, M, 0);
      moe_down(d_act_f, I, w_dn, d_e, d_ew, R, top_k, H, I, d_y_f, H, false, &msc, Lfast,
               [&](MoeDown& p) { p.grouped = grp_f; });
      const Vec got_y_f = down(d_y_f, size_t(R) * H);
      expect("gateless mmq_fast unfused output vs float64 " + tag, got_y_f, want_y, 5e-5);
      std::vector<int8_t> qf(n8);
      std::vector<uint32_t> sf(n8 / 32), want_mins_f(size_t(M) * iu * 2);
      {
        MoeScratch sc_f = msc;
        sc_f.q8_a = dev<int8_t>(n8);
        sc_f.q8_d = dev<float>(n8 / 32);
        swiglu_moe_q8(d_raw_f, 2 * I, I, M, sc_f, false, 0, FLYX_MOE_RELU2);
        CK(cuda_copy(qf.data(), sc_f.q8_a, n8, cudaMemcpyDeviceToHost));
        CK(cuda_copy(sf.data(), sc_f.q8_d, sf.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaFree(sc_f.q8_a));
        CK(cudaFree(sc_f.q8_d));
        for (int p = 0; p < M; ++p) {
          for (int grp = 0; grp < iu; ++grp) {
            float dg = 0.f;
            std::memcpy(&dg, &sf[size_t(p) * iu + grp], sizeof(float));
            for (int half = 0; half < 2; ++half) {
              int s16 = 0;
              for (int j = 0; j < 16; ++j) s16 += int(qf[size_t(p) * I + size_t(grp) * 32 + half * 16 + j]);
              const float val = dg * float(s16);
              std::memcpy(&want_mins_f[(size_t(p) * iu + grp) * 2 + half], &val, sizeof(float));
            }
          }
        }
      }
      float* q8_buf = dev<float>(n8);
      for (const bool mins : {false, true}) {
        CK(cudaMemset(q8_buf, 0, n8 * sizeof(float)));
        const MoeQ8Out qo = moe_q8_out_in(q8_buf, M, I, mins);
        const int grp_m = moe_gate_up(d_x, H, w_up, d_e, R, top_k, I, H, MoeAct{FLYX_MOE_RELU2}, true, nullptr, I, &msc,
                                      Lfast, [&](MoeGateUp& p) { p.out_q8 = qo; });
        std::vector<int8_t> ga(n8);
        std::vector<uint32_t> gd(n8 / 32), gs(mins ? n8 / 16 : 0);
        CK(cuda_copy(ga.data(), qo.q8_a, n8, cudaMemcpyDeviceToHost));
        CK(cuda_copy(gd.data(), qo.q8_d, gd.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (mins) CK(cuda_copy(gs.data(), qo.q8_s, gs.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        flag(ga == qf && gd == sf && (!mins || gs == want_mins_f),
             "gateless mmq_q8out " + tag + " mins=" + std::to_string(int(mins)) + ": 0-ULP bit-exact");
        if (!mins) {
          MoeScratch dn_sc = msc;
          dn_sc.q8_a = qo.q8_a;
          dn_sc.q8_d = qo.q8_d;
          dn_sc.q8_s = qo.q8_s;
          dn_sc.stage_elems = n8;
          dn_sc.prompt_q8_elems = 0;
          float* d_y_m = dev<float>(size_t(R) * H);
          moe_down(q8_buf, I, w_dn, d_e, d_ew, R, top_k, H, I, d_y_m, H, false, &dn_sc, Lfast,
                   [&](MoeDown& p) { p.q8_ready = true; p.grouped = grp_m; });
          expect("gateless mmq_q8out -> down " + tag, down(d_y_m, size_t(R) * H), got_y_f, 0);
          CK(cudaFree(d_y_m));
        }
      }
      CK(cudaFree(q8_buf));
      for (void* p : {d_raw_f, d_act_f, d_y_f}) CK(cudaFree(p));
    }
    if (I % 64 == 0) {
      KernelOptions opt16 = opts(TL);
      opt16.moe_pairs_f16 = true;
      opt16.moe_q8_fast = true;
      Launch L16 = TL;
      L16.opt = &opt16;
      flag(moe_down_pairs16(false, dtype, true, R, top_k, H, I, &msc, L16) == is_fast,
           "moe_down_pairs16 " + tag);
      if (is_fast) {
        auto clamp_f16 = [](float x) { return std::isfinite(x) ? std::fmin(std::fmax(x, -65504.f), 65504.f) : x; };
        CK(cudaMemset(msc.down_buf, 0, size_t(M) * H * sizeof(float)));
        moe_down(d_act, I, w_dn, d_e, d_ew, R, top_k, H, I, d_y, H, false, &msc, L16,
                 [&](MoeDown& p) { p.bank = {0, E}; p.defer_reduce = true; });
        const Vec pairs = down(msc.down_buf, size_t(M) * H);
        Vec want16(size_t(R) * H);
        for (int r = 0; r < R; ++r) {
          for (int c = 0; c < H; ++c) {
            float t = 0.f;
            for (int k = 0; k < top_k; ++k) {
              const size_t pr = size_t(r) * top_k + k;
              t = std::fmaf(float(ew[pr]), float(from_f16(to_f16(clamp_f16(float(pairs[pr * H + c]))))), t);
            }
            want16[size_t(r) * H + c] = t;
          }
        }
        MoeScratch s16 = msc;
        s16.down16 = reinterpret_cast<__half*>(msc.down_buf);
        float* d_y16 = dev<float>(size_t(R) * H);
        moe_down(d_act, I, w_dn, d_e, d_ew, R, top_k, H, I, d_y16, H, false, &s16, L16);
        expect("moe_pairs_f16 down " + tag, down(d_y16, size_t(R) * H), want16, 0);
        CK(cudaFree(d_y16));
      }
    }
  }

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

// Experts with no gate on NVFP4 planes, a prompt pass of R rows: up, relu^2 and down's weighted sum against float64
// with each GEMM's inputs rounded as its kernel takes them: NVFP4's two terms (option moe_nvfp4=2 on sm_120a's FP4
// tensor cores, K % 64 == 0: Nemotron-3-Nano's down experts are 1,856 wide, 14.5 stages of the kernel), else bf16.
void test_relu2_nvfp4(int R, int H, int I) {
  const int E = 8, top_k = 2, M = R * top_k;
  seed("relu2_nvfp4", R, E, top_k, H, I);
  Vec ups, dns;
  const ExpertMat w_up = nvfp4_experts(E, I, H, &ups), w_dn = nvfp4_experts(E, H, I, &dns);
  const Vec x = randv(size_t(R) * H, 1.0);
  Vec ew = randv(size_t(M), 0.2);
  for (double& v : ew) v = float(v + 1.0);
  std::vector<int> eidx(static_cast<size_t>(M));
  for (int r = 0; r < R; ++r) {
    eidx[size_t(r) * top_k] = int(rng() % E);
    eidx[size_t(r) * top_k + 1] = (eidx[size_t(r) * top_k] + 1 + int(rng() % (E - 1))) % E;
  }
  float *d_x = up(x), *d_ew = up(ew), *d_raw = dev<float>(size_t(M) * 2 * I), *d_act = dev<float>(size_t(M) * I),
        *d_y = dev<float>(size_t(R) * H);
  int* d_e = dev<int>(eidx.size());
  CK(cuda_copy(d_e, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  const MoeAct act{FLYX_MOE_RELU2, 0.f, 0.f, nullptr};
  MoeScratch msc = moe_scratch(R, top_k, E, H, I);
  msc.a4_bytes = std::max(moe_a4_fast_bytes(R, H, kMoeA4Terms), moe_a4_fast_bytes(M, I, kMoeA4Terms));
  msc.a4 = moe_w4a4_supported() ? dev<uint8_t>(msc.a4_bytes) : nullptr;
  for (const bool fp4 : {false, true}) {
    if (fp4 && !msc.a4) continue;
    KernelOptions ko = opts(TL);
    ko.moe_nvfp4 = fp4 ? 2 : 1;
    Launch L = TL;
    L.opt = &ko;
    auto rounded = [&](const Vec& v, size_t at, int K) {
      Vec row = part(v, at, size_t(K));
      if (fp4) ops::round_nvfp4_terms(row.data(), K, kMoeA4Terms);
      else
        for (double& a : row) a = ops::round_bf16(a);
      return row;
    };
    CK(cudaMemset(d_raw, 0xff, size_t(M) * 2 * I * sizeof(float)));  // NaN: up's rows alone are written
    const int grouped = moe_gate_up(d_x, H, w_up, d_e, R, top_k, I, H, act, false, d_raw, 2 * I, &msc, L);
    moe_act_rows(d_raw, 2 * I, I, act, d_e, d_act, I, M, 0);
    moe_down(d_act, I, w_dn, d_e, d_ew, R, top_k, H, I, d_y, H, false, &msc, L,
             [&](MoeDown& p) { p.grouped = grouped; });
    const Vec raw = down(d_raw, size_t(M) * 2 * I), got_act = down(d_act, size_t(M) * I),
              got_y = down(d_y, size_t(R) * H);
    Vec got_up(size_t(M) * I), want_up(size_t(M) * I), want_act(size_t(M) * I), want_y(size_t(R) * H, 0.0);
    Vec yr(static_cast<size_t>(H));
    bool apart = true;
    for (int p = 0; p < M; ++p) {
      const Vec xr = rounded(x, size_t(p / top_k) * H, H), a = rounded(got_act, size_t(p) * I, I);
      ops::linear_expert_f64(xr.data(), H, ups.data(), eidx[size_t(p)], I, &want_up[size_t(p) * I]);
      ops::linear_expert_f64(a.data(), I, dns.data(), eidx[size_t(p)], H, yr.data());
      for (int c = 0; c < H; ++c) want_y[size_t(p / top_k) * H + c] += ew[size_t(p)] * yr[size_t(c)];
      for (int i = 0; i < I; ++i) {
        got_up[size_t(p) * I + i] = raw[size_t(p) * 2 * I + i];
        want_act[size_t(p) * I + i] = float(ops::relu2(float(raw[size_t(p) * 2 * I + i])));
        apart = apart && std::isnan(raw[size_t(p) * 2 * I + I + i]);
      }
    }
    const std::string tag = std::string(fp4 ? "NVFP4 on NVFP4 inputs " : "NVFP4 ") + std::to_string(H) + "x" +
                            std::to_string(I) + " R=" + std::to_string(R);
    expect("gateless experts' up " + tag, got_up, want_up, 5e-5);
    flag(apart, "gateless experts' up " + tag + ": nothing past its I columns");
    expect("gateless experts' relu^2 " + tag, got_act, want_act, 0);
    expect("gateless experts' output " + tag, got_y, want_y, 5e-5);
  }
  if (msc.a4) CK(cudaFree(msc.a4));
  free_scratch(msc);
  for (const void* p : std::initializer_list<const void*>{w_up.q, w_up.s, w_up.rs, w_dn.q, w_dn.s, w_dn.rs, d_x, d_ew,
                                                          d_raw, d_act, d_y, d_e})
    CK(cudaFree(const_cast<void*>(p)));
}

// Gateless NVFP4 experts under moe_nvfp4_rounds=q8: moe_gate_up with out_q8 matches unfused moe_gate_up +
// moe_act_rows(FLYX_MOE_RELU2) + moe_stage_q8 bit-for-bit across R=1, 4, 16 with and without minima, and
// moe_act_rows' relu2 matches float64's (ops::relu2) of the up rows; at limit 0 (Nemotron-H's) and at an act_limit
// (NemoChonk's 16: MoeAct::b, up's values about 24, under the limit and past it).
void test_relu2_nvfp4_q8out(int R, int H, int I, float limit) {
  const int E = 8, top_k = 2, M = R * top_k, iu = I / 32;
  if (limit > 0.f) seed("relu2_nvfp4_q8out limit", R, H, I, int(limit));
  else seed("relu2_nvfp4_q8out", R, H, I);
  std::string tag = "NVFP4 " + std::to_string(H) + "x" + std::to_string(I) + " R=" + std::to_string(R);
  if (limit > 0.f) tag += " limit " + std::to_string(int(limit));
  const size_t rows_w = size_t(E) * I;
  const Vec w = randv(rows_w * H, 0.4);
  bf16* d_bf = up_bf16(w);
  uint8_t* dq = dev<uint8_t>(rows_w * (H / 2));
  uint8_t* ds = dev<uint8_t>(rows_w * (H / 16));
  float* drs = dev<float>(rows_w);
  quantize_nvfp4(d_bf, int(rows_w), H, dq, ds, drs, 0);
  CK(cudaFree(d_bf));
  CK(cudaFree(drs));
  ExpertMat w_up{};
  w_up.n_experts = E;
  w_up.N = I;
  w_up.q = dq;
  w_up.s = ds;
  // At a limit, x sized for up's values of about 24: the experts are read without their row scales (w_up.rs), a row
  // as w / (max |w| / (6 * 448)), quantize_nvfp4's RS.
  double x_scale = 0.05;
  if (limit > 0.f) {
    double sum = 0.0;
    for (size_t n = 0; n < rows_w; ++n) {
      double amax = 0.0;
      for (int k = 0; k < H; ++k) amax = std::max(amax, std::fabs(w[n * H + k]));
      for (int k = 0; k < H; ++k) sum += std::pow(w[n * H + k] * (6 * 448) / amax, 2);
    }
    x_scale = 24.0 / std::sqrt(sum / double(rows_w));
  }
  Vec x = randv(size_t(R) * H, x_scale);
  std::vector<int> eidx(static_cast<size_t>(M));
  for (int r = 0; r < R; ++r) {
    eidx[size_t(r) * top_k] = int(rng() % E);
    eidx[size_t(r) * top_k + 1] = (eidx[size_t(r) * top_k] + 1 + int(rng() % (E - 1))) % E;
  }
  float *d_x = up(x), *d_raw = dev<float>(size_t(M) * 2 * I), *d_act = dev<float>(size_t(M) * I),
        *q8_buf = dev<float>(size_t(M) * I);
  int* d_e = dev<int>(eidx.size());
  CK(cuda_copy(d_e, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  KernelOptions oq = opts(TL);
  oq.moe_nvfp4_rounds = kNvfp4RoundsQ8;
  Launch Lq = TL;
  Lq.opt = &oq;
  const MoeAct act{FLYX_MOE_RELU2, 0.f, limit, nullptr};
  const MoeScratch msc = moe_scratch(R, top_k, E, H, I);
  flag(moe_dp4a_q8out_takes(w_up, R, top_k, I, H, &msc, Lq, nullptr, FLYX_MOE_RELU2),
       "gateless dp4a_q8out takes " + tag);
  flag(!moe_dp4a_q8out_takes(w_up, R, top_k, I, H, &msc, Lq, nullptr, FLYX_MOE_SWIGLU),
       "gated dp4a_q8out rejects N==I without W_up " + tag);
  moe_gate_up(d_x, H, w_up, d_e, R, top_k, I, H, act, false, d_raw, 2 * I, &msc, Lq);
  moe_act_rows(d_raw, 2 * I, I, act, d_e, d_act, I, M, 0);
  const size_t n8 = size_t(M) * I;
  MoeScratch ref_sc = msc;
  ref_sc.stage_elems = n8;
  ref_sc.q8_a = dev<int8_t>(n8);
  ref_sc.q8_d = dev<float>(n8 / 32);
  ref_sc.q8_s = dev<float>(n8 / 16);
  moe_stage_q8(d_act, I, I, M, ref_sc, false, 0);
  std::vector<int8_t> ra(n8);
  std::vector<uint32_t> rd(n8 / 32), rs(n8 / 16);
  CK(cuda_copy(ra.data(), ref_sc.q8_a, n8, cudaMemcpyDeviceToHost));
  CK(cuda_copy(rd.data(), ref_sc.q8_d, rd.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  for (int p = 0; p < M; ++p) {
    for (int grp = 0; grp < iu; ++grp) {
      float dg = 0.f;
      std::memcpy(&dg, &rd[size_t(p) * iu + grp], sizeof(float));
      for (int half = 0; half < 2; ++half) {
        int s16 = 0;
        for (int j = 0; j < 16; ++j) s16 += int(ra[size_t(p) * I + size_t(grp) * 32 + half * 16 + j]);
        const float val = dg * float(s16);
        std::memcpy(&rs[(size_t(p) * iu + grp) * 2 + half], &val, sizeof(float));
      }
    }
  }
  for (const bool mins : {false, true}) {
    CK(cudaMemset(q8_buf, 0, n8 * sizeof(float)));
    const MoeQ8Out qo = moe_q8_out_in(q8_buf, M, I, mins);
    moe_gate_up(d_x, H, w_up, d_e, R, top_k, I, H, act, true, nullptr, I, &msc, Lq,
                [&](MoeGateUp& p) { p.out_q8 = qo; });
    std::vector<int8_t> ga(n8);
    std::vector<uint32_t> gd(n8 / 32), gs(mins ? n8 / 16 : 0);
    CK(cuda_copy(ga.data(), qo.q8_a, n8, cudaMemcpyDeviceToHost));
    CK(cuda_copy(gd.data(), qo.q8_d, gd.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (mins) CK(cuda_copy(gs.data(), qo.q8_s, gs.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    bool ok = (ga == ra && gd == rd && (!mins || gs == rs));
    if (R > 1) {
      float* r1_buf = dev<float>(size_t(top_k) * I);
      const MoeQ8Out qo1 = moe_q8_out_in(r1_buf, top_k, I, mins);
      std::vector<int8_t> a1(size_t(top_k) * I);
      std::vector<uint32_t> d1(size_t(top_k) * iu), m1(mins ? size_t(top_k) * iu * 2 : 0);
      for (int r = 0; r < R; ++r) {
        moe_gate_up(d_x + size_t(r) * H, H, w_up, d_e + size_t(r) * top_k, 1, top_k, I, H, act, true, nullptr, I, &msc,
                    Lq, [&](MoeGateUp& p) { p.out_q8 = qo1; });
        CK(cuda_copy(a1.data(), qo1.q8_a, a1.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(d1.data(), qo1.q8_d, d1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (mins) CK(cuda_copy(m1.data(), qo1.q8_s, m1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        ok &= std::memcmp(a1.data(), ga.data() + size_t(r) * top_k * I, a1.size()) == 0;
        ok &= std::memcmp(d1.data(), gd.data() + size_t(r) * top_k * iu, d1.size() * sizeof(uint32_t)) == 0;
        if (mins)
          ok &= std::memcmp(m1.data(), gs.data() + size_t(r) * top_k * iu * 2, m1.size() * sizeof(uint32_t)) == 0;
      }
      CK(cudaFree(r1_buf));
    }
    flag(ok, "gateless dp4a_q8out " + tag + " mins=" + std::to_string(int(mins)) + ": bit-exact & row-independent");
  }
  const Vec raw = down(d_raw, size_t(M) * 2 * I), got_act = down(d_act, size_t(M) * I);
  Vec want_act(size_t(M) * I);
  for (int p = 0; p < M; ++p)
    for (int i = 0; i < I; ++i)
      want_act[size_t(p) * I + i] = ops::relu2(raw[size_t(p) * 2 * I + i], double(limit));
  expect("gateless moe_act_rows relu2 = float64's " + tag, got_act, want_act, 1e-6);
  if (limit > 0.f) {
    size_t under = 0, past = 0;
    for (int p = 0; p < M; ++p)
      for (int i = 0; i < I; ++i) {
        const double u = raw[size_t(p) * 2 * I + i];
        under += u > 0.0 && u <= double(limit) / 2;
        past += u > 2.0 * double(limit);
      }
    flag(under > 0 && past > 0, "up's values under half the limit and past twice it " + tag);
  }
  free_scratch(msc);
  for (void* p : std::initializer_list<void*>{dq, ds, d_x, d_raw, d_act, q8_buf, d_e, ref_sc.q8_a, ref_sc.q8_d,
                                              ref_sc.q8_s})
    CK(cudaFree(p));
}

// The shared expert beside them: relu^2 of its up rows in float32 and staged, its output added as it is, and fused
// moe_sum_slots_shared with router == nullptr (both accumulate=false/true and float32/binary16 slots).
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
  for (const int h : {H, 140}) {  // (140: a block not full)
    const size_t n = size_t(R) * h;
    const Vec xh = part(x, 0, n), eh = part(e, 0, n), bh = part(b, 0, n);
    float *dx = up(xh), *de = up(eh), *db = up(bh), *d1 = up(part(xh, 0, size_t(h)));
    shared_expert_add(d1, d1, nullptr, de, 1, h, {});
    shared_expert_add(dx, dx, nullptr, de, R, h, {});
    const Vec all = down(dx, n);
    expect("a shared expert added as it is (H=" + std::to_string(h) + ")", all, part(sum, 0, n), 1e-6);
    expect("... the first row alone, the same bits", down(d1, size_t(h)), part(all, 0, size_t(h)), 0);
    shared_expert_add(dx, dx, nullptr, de, R, h, {}, db);
    expect("... onto rows of their own", down(dx, n), part(from, 0, n), 1e-6);
    for (void* q : {dx, de, db, d1}) CK(cudaFree(q));
  }
  // Fused moe_sum_slots_shared with router == nullptr (Gate 1 float64, Gate 2 bit-exact vs moe_sum_slots +
  // shared_expert_add, Gate 4 R=1 == row 0 of R=5/16, both accumulate=false/true and float32/binary16 slots).
  for (const int h : {H, 256}) {
    for (const int rows : {5, 16}) {
      const int top_k = 6;
      seed("relu2_sum_slots_shared", h, rows, top_k);
      const size_t n = size_t(rows) * h, ns = size_t(rows) * top_k * h;
      const Vec x0 = randv(n, 0.5), exp_v = randv(n, 0.5), sl_f = randv(ns, 0.5), ew = randv(size_t(rows) * top_k, 0.3);
      Vec sl_16 = sl_f;
      round_f16(sl_16);
      float *d_sl = up(sl_f), *d_ew = up(ew), *d_exp = up(exp_v);
      __half* d_sl16 = reinterpret_cast<__half*>(up_f16(sl_16));
      flag(moe_sum_slots_shared_takes(d_sl, d_exp, nullptr, nullptr, d_exp, top_k, h),
           "moe_sum_slots_shared_takes router==null input==null (H=" + std::to_string(h) + ")");
      flag(!moe_sum_slots_shared_takes(d_sl, d_exp, nullptr, nullptr, d_exp, top_k, h + 2),
           "moe_sum_slots_shared_takes rejects unaligned H");
      for (const bool h16 : {false, true}) {
        for (const bool acc : {false, true}) {
          const Vec& sl_ref = h16 ? sl_16 : sl_f;
          Vec ref64(n);
          for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < h; ++c) {
              double tot = 0.0;
              for (int k = 0; k < top_k; ++k)
                tot += ew[size_t(r) * top_k + k] * sl_ref[(size_t(r) * top_k + k) * h + c];
              if (acc) tot += x0[size_t(r) * h + c];
              ref64[size_t(r) * h + c] = tot + exp_v[size_t(r) * h + c];
            }
          }
          float *d_ref = up(x0), *d_routed = dev<float>(n), *d_fused = up(x0), *d_r1 = up(part(x0, 0, size_t(h)));
          if (acc) {
            moe_sum_slots(d_sl, d_ew, rows, top_k, h, d_ref, true, 0, true, h16 ? d_sl16 : nullptr);
            shared_expert_add(d_ref, nullptr, nullptr, d_exp, rows, h, {});
          } else {
            moe_sum_slots(d_sl, d_ew, rows, top_k, h, d_routed, false, 0, true, h16 ? d_sl16 : nullptr);
            shared_expert_add(d_ref, nullptr, nullptr, d_exp, rows, h, {}, d_routed);
          }
          moe_sum_slots_shared(h16 ? nullptr : d_sl, d_ew, rows, top_k, h, d_fused, nullptr, nullptr, d_exp, TL,
                               h16 ? d_sl16 : nullptr, acc);
          moe_sum_slots_shared(h16 ? nullptr : d_sl, d_ew, 1, top_k, h, d_r1, nullptr, nullptr, d_exp, TL,
                               h16 ? d_sl16 : nullptr, acc);
          const Vec got = down(d_fused, n), want_u = down(d_ref, n), got1 = down(d_r1, size_t(h));
          const std::string stag = "moe_sum_slots_shared(router=null H=" + std::to_string(h) +
                                   " R=" + std::to_string(rows) + " h16=" + std::to_string(int(h16)) +
                                   " acc=" + std::to_string(int(acc)) + ")";
          expect(stag + " vs float64", got, ref64, 1e-5);
          expect(stag + " vs unfused", got, want_u, 0);
          expect(stag + " R=1 vs row 0", got1, part(got, 0, size_t(h)), 0);
          for (void* q : {d_ref, d_routed, d_fused, d_r1}) CK(cudaFree(q));
        }
      }
      for (void* q : std::initializer_list<void*>{d_sl, d_ew, d_exp, d_sl16}) CK(cudaFree(q));
    }
  }
  CK(cudaFree(du));
  CK(cudaFree(dy));
}

// Fused Mamba-2 decode rounds: Tier A (ssm_round_recur / k_ssm_round_recur, universal sm_80+) and Tier B
// (gdn_round / k_ssm_round, sm_90+ thread-block clusters) against float64 reference and 0-ULP bit-identity vs
// unfused gdn_conv + gdn_prep + gdn_recur(_tree) + gdn_gated_norm across verify, plain decode, stopped rounds,
// Gate 4 R=1 vs R, Q8/bf16 split + also + batched row_offset slices, and branching TreeRows.
void test_ssm_rounds(const GdnDims d, const int rows, const double tol) {
  std::printf("Mamba-2 fused rounds (nk %d, nv %d, dk %d, dv %d, ck %d, %d rows)\n", d.nk, d.nv, d.dk, d.dv, d.ck, rows);
  seed("mamba2_rounds", d.nk, d.nv, d.dk, d.dv, d.ck, rows);
  const int C = d.C(), vd = d.nv * d.dv, kd = d.nk * d.dk, rep = d.nv / d.nk, ld = C + vd + d.nv;
  const float eps = 1e-5f;
  Vec proj = randv(size_t(rows) * ld), convw = randv(size_t(C) * d.ck, 0.5), convb = randv(size_t(C), 0.3),
      alog = randv(size_t(d.nv), 0.7), dtb = randv(size_t(d.nv), 1.0), D = randv(size_t(d.nv), 1.0),
      w = randv(size_t(vd), 0.3), S0 = randv(size_t(d.nv) * d.dv * d.dk, 0.2), W0 = randv(size_t(d.ck - 1) * C);
  for (double& v : alog) v = float(v + 1.0);
  for (double& v : dtb) v = float(v - 3.0);
  for (double& v : w) v = float(v + 1.0);

  // Float64 reference
  Vec S_ref = S0, win_ref = W0, o_ref(size_t(rows) * vd), y_ref(size_t(rows) * vd);
  Vec conv_tmp(static_cast<size_t>(C));
  for (int r = 0; r < rows; ++r) {
    const double* in = &proj[size_t(r) * ld];
    ops::conv_row(win_ref.data(), in, convw.data(), C, d.ck, conv_tmp.data(), convb.data());
    ops::conv_push(win_ref.data(), in, C, d.ck);
    for (int h = 0; h < d.nv; ++h) {
      const double dt = ops::softplus(in[C + vd + h] + dtb[size_t(h)]);
      ops::ssm_row(&S_ref[size_t(h) * d.dv * d.dk], &conv_tmp[size_t(vd + kd + h / rep * d.dk)],
                   &conv_tmp[size_t(vd + h / rep * d.dk)], &conv_tmp[size_t(h) * d.dv], dt,
                   -std::exp(alog[size_t(h)]) * dt, D[size_t(h)], d.dk, d.dv, &o_ref[size_t(r) * vd + size_t(h) * d.dv]);
    }
    ops::ssm_gated_norm(&o_ref[size_t(r) * vd], in + C, w.data(), vd, d.nk, eps, &y_ref[size_t(r) * vd]);
  }

  const size_t ss = S0.size(), ws = W0.size();
  Vec S4(4 * ss, 0.0), W4(4 * ws, 0.0);
  std::copy(S0.begin(), S0.end(), S4.begin() + ptrdiff_t(ss));
  std::copy(W0.begin(), W0.end(), W4.begin() + ptrdiff_t(ws));
  float *dS = up(S4), *dW = up(W4), *dproj = up(proj), *dcw = up(convw), *dcb = up(convb), *dal = up(alog),
        *ddt = up(dtb), *dD = up(D), *dw = up(w);
  float *dout_ref = dev<float>(size_t(rows) * vd), *dy_ref = dev<float>(size_t(rows) * vd);
  GdnBufs bf = GdnBufs::round(std::max(16, rows), d);
  bf.base = dev<float>(4 * bf.slot_stride);
  bf.qn = dev<float>(size_t(bf.rows_cap) * kd);
  bf.conv_b = dcb;
  bf.D = dD;
  DevParams* P = params(0, 1);

  // Unfused 4-kernel baseline (verify mode, next_sel = -1)
  CK(cudaMemset(bf.base + bf.slot_stride, 0, bf.floats() * sizeof(float)));
  gdn_conv(dproj, ld, dcw, dW, ws, kSlotCur, -1, kSkipNever, bf, kSlotCur, P, rows, 0);
  gdn_prep(bf, kSlotCur, dproj + C + vd, nullptr, ld, dal, ddt, P, rows, 0);
  gdn_recur(dS, ss, kSlotCur, -1, bf, kSlotCur, P, dout_ref, rows, nullptr, false, 0);
  gdn_gated_norm(dout_ref, dproj + C, ld, dw, eps, dy_ref, rows, d, 0);
  const Vec o4 = down(dout_ref, size_t(rows) * vd), y4 = down(dy_ref, size_t(rows) * vd);
  const Vec bufs4 = down(bf.base + bf.slot_stride, bf.floats()), S4dev = down(dS, 4 * ss), W4dev = down(dW, 4 * ws);

  // Plain decode unfused baseline (next_sel = kSlotNext)
  float *dSb = up(S4), *dWb = up(W4), *dob = dev<float>(size_t(rows) * vd), *dyb = dev<float>(size_t(rows) * vd);
  gdn_conv(dproj, ld, dcw, dWb, ws, kSlotCur, kSlotNext, kSkipIfStopped, bf, kSlotCur, P, rows, 0);
  gdn_prep(bf, kSlotCur, dproj + C + vd, nullptr, ld, dal, ddt, P, rows, 0);
  gdn_recur(dSb, ss, kSlotCur, kSlotNext, bf, kSlotCur, P, dob, rows, nullptr, kSkipIfStopped, 0);
  gdn_gated_norm(dob, dproj + C, ld, dw, eps, dyb, rows, d, 0);
  const Vec S_next_ref = down(dSb, 4 * ss), W_next_ref = down(dWb, 4 * ws);

  // Tier A: ssm_round_recur (universal sm_80+)
  const bool compiled = gdn_round_shape_compiled(d);
  if (kernels_fit(compiled, "Tier A, dk " + std::to_string(d.dk) + " and ck " + std::to_string(d.ck))) {
    flag(ssm_round_recur_fits(d, rows, dS, ss, TL, false, -1), "Tier A ssm_round_recur_fits");
    flag(!ssm_round_recur_fits(d, rows, dS, ss, TL, true, kSlotNext), "Tier A rejects tree with next_sel >= 0");
    float *dSa = up(S4), *dWa = up(W4), *doa = dev<float>(size_t(rows) * vd);
    CK(cudaMemset(bf.base + bf.slot_stride, 0, bf.floats() * sizeof(float)));
    flag(ssm_round_recur(dproj, ld, dcw, dWa, ws, dSa, ss, -1, dal, ddt, bf, P, doa, rows, TL),
         "Tier A ssm_round_recur verify ran");
    expect("Tier A vs float64", down(doa, size_t(rows) * vd), o_ref, tol);
    expect("Tier A verify: 0-ULP output vs unfused", down(doa, size_t(rows) * vd), o4, 0);
    expect("Tier A verify: 0-ULP replay vs unfused", down(bf.base + bf.slot_stride, bf.floats()), bufs4, 0);
    expect("Tier A verify: state untouched", down(dSa, 4 * ss), S4dev, 0);
    expect("Tier A verify: window untouched", down(dWa, 4 * ws), W4dev, 0);

    // Plain decode advance (next_sel = kSlotNext)
    flag(ssm_round_recur(dproj, ld, dcw, dWa, ws, dSa, ss, kSlotNext, dal, ddt, bf, P, doa, rows, TL),
         "Tier A ssm_round_recur advance ran");
    expect("Tier A advance: 0-ULP output", down(doa, size_t(rows) * vd), o4, 0);
    expect("Tier A advance: 0-ULP next state", down(dSa, 4 * ss), S_next_ref, 0);
    expect("Tier A advance: 0-ULP next window", down(dWa, 4 * ws), W_next_ref, 0);

    // Stopped round (P->stopped = 1): outputs written, state/window/replay untouched
    {
      DevParams hp{};
      hp.round = 1;
      hp.stopped = 1;
      DevParams* Ps = dev<DevParams>(1);
      CK(cuda_copy(Ps, &hp, sizeof(hp), cudaMemcpyHostToDevice));
      float *dSs = up(S4), *dWs = up(W4), *dos = dev<float>(size_t(rows) * vd);
      CK(cudaMemset(bf.base + bf.slot_stride, 0x7f, bf.floats() * sizeof(float)));
      const Vec before = down(bf.base + bf.slot_stride, bf.floats());
      ssm_round_recur(dproj, ld, dcw, dWs, ws, dSs, ss, kSlotNext, dal, ddt, bf, Ps, dos, rows, TL);
      expect("Tier A stopped: 0-ULP output", down(dos, size_t(rows) * vd), o4, 0);
      expect("Tier A stopped: no state written", down(dSs, 4 * ss), S4dev, 0);
      expect("Tier A stopped: no window written", down(dWs, 4 * ws), W4dev, 0);
      expect("Tier A stopped: no replay written", down(bf.base + bf.slot_stride, bf.floats()), before, 0);
      for (void* q : std::initializer_list<void*>{Ps, dSs, dWs, dos}) CK(cudaFree(q));
    }

    // Gate 4: row-by-row R=1 vs R (advancing round slot with kSlotNext so peer CTAs never alias w_cur/w_next)
    if (rows > 1) {
      std::vector<DevParams> hpr(static_cast<size_t>(rows));
      for (int r = 0; r < rows; ++r) hpr[size_t(r)].round = 1 + r;
      DevParams* dpr = dev<DevParams>(static_cast<size_t>(rows));
      CK(cuda_copy(dpr, hpr.data(), hpr.size() * sizeof(DevParams), cudaMemcpyHostToDevice));
      float *dS1 = up(S4), *dW1 = up(W4), *do1 = dev<float>(size_t(rows) * vd);
      for (int r = 0; r < rows; ++r) {
        ssm_round_recur(dproj + size_t(r) * ld, ld, dcw, dW1, ws, dS1, ss, kSlotNext, dal, ddt, bf, dpr + r,
                        do1 + size_t(r) * vd, 1, TL);
        CK(cudaDeviceSynchronize());  // the kernel reads the state before pdl_wait: the row before must be written
      }
      const size_t fslot = size_t(flyx_round_slot(1 + rows));
      expect("Tier A Gate 4: R=1 vs R outputs", down(do1, size_t(rows) * vd), o4, 0);
      expect("Tier A Gate 4: R=1 vs R state", part(down(dS1, 4 * ss), fslot * ss, ss), part(S_next_ref, 2 * ss, ss), 0);
      expect("Tier A Gate 4: R=1 vs R window", part(down(dW1, 4 * ws), fslot * ws, ws), part(W_next_ref, 2 * ws, ws), 0);
      for (void* q : std::initializer_list<void*>{dpr, dS1, dW1, do1}) CK(cudaFree(q));
    }
    for (void* q : {dSa, dWa, doa}) CK(cudaFree(q));
  }

  // Tier B: gdn_round / k_ssm_round (portable sm_90+ cluster)
  const int cs = d.nv / d.nk;
  const bool shape_eligible = compiled && ssm_round_parts_compiled(d.dv) && cs >= 1 && cs <= 8 && d.dv >= 32 &&
                              d.dv <= 128 && d.dv % 32 == 0 && cs * d.dv <= 512;
  {
    KernelOptions ko_no = opts(TL);
    ko_no.gdn_round_cluster = false;
    Launch L_no = TL;
    L_no.opt = &ko_no;
    flag(!gdn_round_fits(d, rows, dS, ss, L_no, false, false), "Tier B rejects gdn_round_cluster=0");
    const bool expect_fit = shape_eligible && sm90_or_newer();
    flag(gdn_round_fits(d, rows, dS, ss, TL, false, false) == expect_fit, "Tier B gdn_round_fits matches SM+shape");
    if (expect_fit) {
      float *dSa = up(S4), *dWa = up(W4), *dya = dev<float>(size_t(rows) * vd);
      CK(cudaMemset(bf.base + bf.slot_stride, 0, bf.floats() * sizeof(float)));
      flag(gdn_round(dproj, ld, dcw, dWa, ws, dSa, ss, -1, dal, ddt, dw, eps, bf, P, rows, dya, TL),
           "Tier B k_ssm_round verify ran");
      expect("Tier B vs float64", down(dya, size_t(rows) * vd), y_ref, tol);
      expect("Tier B verify: 0-ULP output vs unfused", down(dya, size_t(rows) * vd), y4, 0);
      expect("Tier B verify: 0-ULP replay vs unfused", down(bf.base + bf.slot_stride, bf.floats()), bufs4, 0);
      expect("Tier B verify: state untouched", down(dSa, 4 * ss), S4dev, 0);
      expect("Tier B verify: window untouched", down(dWa, 4 * ws), W4dev, 0);

      // Q8 staged output vs blocks_stage
      blocks_stage(dy_ref, vd, vd, rows, TL, true);
      const Q8Rows staged = q8_rows(rows, vd);
      flag(gdn_round(dproj, ld, dcw, dWa, ws, dSa, ss, -1, dal, ddt, dw, eps, bf, P, rows, nullptr, TL, true),
           "Tier B Q8 staged ran");
      flag(q8_rows(rows, vd) == staged, "Tier B Q8 staged: 0-ULP blocks_stage match");

      // Split + also + batched row_offset slice (both bf16 parts and Q8)
      const int off = 3, total = rows + off;
      float* dalso = dev<float>(size_t(total) * vd);
      for (const bool q8 : {false, true}) {
        for (const int at : {0, off}) {
          CK(cudaMemset(dalso, 0xff, size_t(total) * vd * sizeof(float)));
          gdn_round(dproj, ld, dcw, dWa, ws, dSa, ss, -1, dal, ddt, dw, eps, bf, P, rows, nullptr, TL, q8, rows + at,
                    at, dalso + size_t(at) * vd);
          const std::string how = std::string(q8 ? "q8" : "bf16") + (at ? " slice" : "");
          expect("Tier B also (" + how + "): 0-ULP output", down(dalso + size_t(at) * vd, size_t(rows) * vd), y4, 0);
          if (q8 && rows + at <= 16)
            flag(q8_rows_of(*TL.scratch, size_t(at), rows, vd, true) == staged,
                 "Tier B also (" + how + "): 0-ULP Q8 slice");
          const Vec before = down(dalso, size_t(at) * vd);
          const bool untouched = std::all_of(before.begin(), before.end(), [](double v) { return std::isnan(v); });
          flag(untouched, "Tier B also (" + how + "): rows before slice untouched");
        }
      }
      CK(cudaFree(dalso));

      // Plain decode advance (next_sel = kSlotNext)
      flag(gdn_round(dproj, ld, dcw, dWa, ws, dSa, ss, kSlotNext, dal, ddt, dw, eps, bf, P, rows, dya, TL),
           "Tier B k_ssm_round advance ran");
      expect("Tier B advance: 0-ULP output", down(dya, size_t(rows) * vd), y4, 0);
      expect("Tier B advance: 0-ULP next state", down(dSa, 4 * ss), S_next_ref, 0);
      expect("Tier B advance: 0-ULP next window", down(dWa, 4 * ws), W_next_ref, 0);

      // Stopped round
      {
        DevParams hp{};
        hp.round = 1;
        hp.stopped = 1;
        DevParams* Ps = dev<DevParams>(1);
        CK(cuda_copy(Ps, &hp, sizeof(hp), cudaMemcpyHostToDevice));
        float *dSs = up(S4), *dWs = up(W4), *dys = dev<float>(size_t(rows) * vd);
        CK(cudaMemset(bf.base + bf.slot_stride, 0x7f, bf.floats() * sizeof(float)));
        const Vec before = down(bf.base + bf.slot_stride, bf.floats());
        gdn_round(dproj, ld, dcw, dWs, ws, dSs, ss, kSlotNext, dal, ddt, dw, eps, bf, Ps, rows, dys, TL);
        expect("Tier B stopped: 0-ULP output", down(dys, size_t(rows) * vd), y4, 0);
        expect("Tier B stopped: no state written", down(dSs, 4 * ss), S4dev, 0);
        expect("Tier B stopped: no window written", down(dWs, 4 * ws), W4dev, 0);
        expect("Tier B stopped: no replay written", down(bf.base + bf.slot_stride, bf.floats()), before, 0);
        for (void* q : std::initializer_list<void*>{Ps, dSs, dWs, dys}) CK(cudaFree(q));
      }

      // Gate 4: R=1 row-by-row vs R (advancing round slot with kSlotNext so peer CTAs never alias w_cur/w_next)
      if (rows > 1) {
        std::vector<DevParams> hpr(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) hpr[size_t(r)].round = 1 + r;
        DevParams* dpr = dev<DevParams>(static_cast<size_t>(rows));
        CK(cuda_copy(dpr, hpr.data(), hpr.size() * sizeof(DevParams), cudaMemcpyHostToDevice));
        float *dS1 = up(S4), *dW1 = up(W4), *dy1 = dev<float>(size_t(rows) * vd);
        for (int r = 0; r < rows; ++r) {
          gdn_round(dproj + size_t(r) * ld, ld, dcw, dW1, ws, dS1, ss, kSlotNext, dal, ddt, dw, eps, bf, dpr + r, 1,
                    dy1 + size_t(r) * vd, TL);
          CK(cudaDeviceSynchronize());  // the kernel reads the state before pdl_wait: the row before must be written
        }
        const size_t fslot = size_t(flyx_round_slot(1 + rows));
        expect("Tier B Gate 4: R=1 vs R outputs", down(dy1, size_t(rows) * vd), y4, 0);
        expect("Tier B Gate 4: R=1 vs R state", part(down(dS1, 4 * ss), fslot * ss, ss), part(S_next_ref, 2 * ss, ss),
               0);
        expect("Tier B Gate 4: R=1 vs R window", part(down(dW1, 4 * ws), fslot * ws, ws), part(W_next_ref, 2 * ws, ws),
               0);
        for (void* q : std::initializer_list<void*>{dpr, dS1, dW1, dy1}) CK(cudaFree(q));
      }
      for (void* q : {dSa, dWa, dya}) CK(cudaFree(q));
    }
  }

  // TreeRows: 7-node branching tree (Tier A always, Tier B when sm_90+ & shape_eligible)
  if (rows >= 7 && rows <= 16) {
    const int parent[7] = {-1, 0, 0, 1, 2, 2, 4};
    TreeRows tree{};
    tree.n = 7;
    for (int r = 0; r < 7; ++r) {
      tree.depth[r] = r ? tree.depth[parent[r]] + 1 : 0;
      for (int a = r, at = tree.depth[r]; a >= 0; a = parent[a], --at)
        tree.path[r][at] = static_cast<unsigned char>(a);
    }
    TreeRows* dt = dev<TreeRows>(1);
    CK(cuda_copy(dt, &tree, sizeof(tree), cudaMemcpyHostToDevice));
    float *dSt = up(S4), *dWt = up(W4), *ot_ref = dev<float>(size_t(7) * vd), *yt_ref = dev<float>(size_t(7) * vd);
    CK(cudaMemset(bf.base + bf.slot_stride, 0, bf.floats() * sizeof(float)));
    gdn_conv(dproj, ld, dcw, dWt, ws, kSlotCur, -1, kSkipNever, bf, kSlotCur, P, 7, 0, -1, -1, dt);
    gdn_prep(bf, kSlotCur, dproj + C + vd, nullptr, ld, dal, ddt, P, 7, 0);
    gdn_recur_tree(dSt, ss, kSlotCur, bf, kSlotCur, P, ot_ref, 7, dt, 0);
    gdn_gated_norm(ot_ref, dproj + C, ld, dw, eps, yt_ref, 7, d, 0);
    const Vec ot4 = down(ot_ref, size_t(7) * vd), yt4 = down(yt_ref, size_t(7) * vd);
    const Vec bufs_t4 = down(bf.base + bf.slot_stride, bf.floats());

    // Tier A tree
    if (compiled) {
      float* ot_a = dev<float>(size_t(7) * vd);
      CK(cudaMemset(bf.base + bf.slot_stride, 0, bf.floats() * sizeof(float)));
      flag(ssm_round_recur(dproj, ld, dcw, dWt, ws, dSt, ss, -1, dal, ddt, bf, P, ot_a, 7, TL, dt),
           "Tier A tree ran");
      expect("Tier A tree: 0-ULP outputs vs unfused", down(ot_a, size_t(7) * vd), ot4, 0);
      expect("Tier A tree: 0-ULP replay vs unfused", down(bf.base + bf.slot_stride, bf.floats()), bufs_t4, 0);
      CK(cudaFree(ot_a));
    }

    // Tier B tree (sm_90+ & shape_eligible)
    if (shape_eligible && sm90_or_newer()) {
      float* yt_b = dev<float>(size_t(7) * vd);
      CK(cudaMemset(bf.base + bf.slot_stride, 0, bf.floats() * sizeof(float)));
      flag(gdn_round(dproj, ld, dcw, dWt, ws, dSt, ss, -1, dal, ddt, dw, eps, bf, P, 7, yt_b, TL, false, 0, 0, nullptr,
                     dt),
           "Tier B tree ran");
      expect("Tier B tree: 0-ULP outputs vs unfused", down(yt_b, size_t(7) * vd), yt4, 0);
      expect("Tier B tree: 0-ULP replay vs unfused", down(bf.base + bf.slot_stride, bf.floats()), bufs_t4, 0);
      blocks_stage(yt_ref, vd, vd, 7, TL, true);
      const Q8Rows staged_t = q8_rows(7, vd);
      gdn_round(dproj, ld, dcw, dWt, ws, dSt, ss, -1, dal, ddt, dw, eps, bf, P, 7, nullptr, TL, true, 0, 0, nullptr, dt);
      flag(q8_rows(7, vd) == staged_t, "Tier B tree Q8 staged: 0-ULP blocks_stage match");
      CK(cudaFree(yt_b));
    }
    for (void* q : std::initializer_list<void*>{dt, dSt, dWt, ot_ref, yt_ref}) CK(cudaFree(q));
  }

  for (void* q : std::initializer_list<void*>{dS, dW, dproj, dcw, dcb, dal, ddt, dD, dw, dout_ref, dy_ref, dSb, dWb,
                                              dob, dyb, bf.base, bf.qn, P})
    CK(cudaFree(q));
}

// Fused Mamba-2 prefill conv + gates (k_ssm_conv_gates via gdn_conv_prep): 0-ULP bit-identical to unfused
// gdn_conv + gdn_prep across float32 and bf16 input rows, with and without conv_b, snapshots, and r_step choices.
void test_ssm_conv_gates(const GdnDims d, const bool bf16_rows, const bool with_bias) {
  std::printf("Mamba-2 fused conv + gates (nk %d, nv %d, dk %d, dv %d, ck %d, %s, bias=%d)\n", d.nk, d.nv, d.dk, d.dv,
              d.ck, bf16_rows ? "bf16" : "float32", int(with_bias));
  seed("mamba2_conv_gates", d.nk, d.nv, d.dk, d.dv, d.ck, int(bf16_rows), int(with_bias));
  const int C = d.C(), vd = d.nv * d.dv, kd = d.nk * d.dk, ld = C + vd + d.nv, cap = 260;
  Vec proj = randv(size_t(cap) * ld), convw = randv(size_t(C) * d.ck, 0.5), convb = randv(size_t(C), 0.3),
      alog = randv(size_t(d.nv), 0.7), dtb = randv(size_t(d.nv), 1.0), W0 = randv(size_t(d.ck - 1) * C);
  for (double& v : alog) v = float(v + 1.0);
  for (double& v : dtb) v = float(v - 3.0);
  if (bf16_rows) round_bf16(proj);
  float* dproj = bf16_rows ? nullptr : up(proj);
  bf16* dproj16 = bf16_rows ? up_bf16(proj) : nullptr;
  float *dcw = up(convw), *dcb = with_bias ? up(convb) : nullptr, *dal = up(alog), *ddt = up(dtb);
  const size_t w_stride = W0.size();
  Vec W4(4 * w_stride, 0.0);
  std::copy(W0.begin(), W0.end(), W4.begin() + ptrdiff_t(w_stride));
  const std::vector<float> W4f = as_f32(W4);
  DevParams* P = params(0, 1);
  GdnBufs bf = GdnBufs::prefill(cap, d);
  bf.base = dev<float>(bf.floats());
  bf.conv_b = dcb;
  float* dW = dev<float>(W4.size());

  // Negative check: out16/all16 remain non-SSM GDN only.
  flag(!(bf16_rows ? gdn_conv_prep_out16(dproj16, ld, dproj16 + C + vd, static_cast<const bf16*>(nullptr), ld, dcw, dW,
                                         w_stride, kSlotCur, kSlotCur, bf, kSlotCur, dal, ddt, P, 32, 0)
                   : gdn_conv_prep_out16(dproj, ld, dproj + C + vd, nullptr, ld, dcw, dW, w_stride, kSlotCur, kSlotCur,
                                         bf, kSlotCur, dal, ddt, P, 32, 0)),
       "gdn_conv_prep_out16 rejects Mamba-2 SSM");

  struct Run {
    std::vector<float> bufs, win;
  };
  auto run = [&](int rows, int snap_row, bool fused, int r_step = 0) {
    CK(cudaMemset(bf.base, 0xff, bf.floats() * sizeof(float)));
    CK(cuda_copy(dW, W4f.data(), W4f.size() * sizeof(float), cudaMemcpyHostToDevice));
    const int snap_sel = snap_row >= 0 ? kSlotExplicit + 2 : -1;
    if (fused) {
      const bool took =
          bf16_rows ? gdn_conv_prep(dproj16, ld, dproj16 + C + vd, static_cast<const bf16*>(nullptr), ld, dcw, dW,
                                    w_stride, kSlotCur, kSlotCur, bf, kSlotCur, dal, ddt, P, rows, 0, snap_sel,
                                    snap_row, r_step)
                    : gdn_conv_prep(dproj, ld, dproj + C + vd, nullptr, ld, dcw, dW, w_stride, kSlotCur, kSlotCur, bf,
                                    kSlotCur, dal, ddt, P, rows, 0, snap_sel, snap_row, r_step);
      flag(took, "k_ssm_conv_gates took rows=" + std::to_string(rows));
    } else if (bf16_rows) {
      gdn_conv(dproj16, ld, dcw, dW, w_stride, kSlotCur, kSlotCur, bf, kSlotCur, P, rows, 0, snap_sel, snap_row);
      gdn_prep(bf, kSlotCur, dproj16 + C + vd, static_cast<const bf16*>(nullptr), ld, dal, ddt, P, rows, 0);
    } else {
      gdn_conv(dproj, ld, dcw, dW, w_stride, kSlotCur, kSlotCur, kSkipNever, bf, kSlotCur, P, rows, 0, snap_sel,
               snap_row);
      gdn_prep(bf, kSlotCur, dproj + C + vd, nullptr, ld, dal, ddt, P, rows, 0);
    }
    CK(cudaDeviceSynchronize());
    Run r{std::vector<float>(bf.floats()), std::vector<float>(W4.size())};
    CK(cuda_copy(r.bufs.data(), bf.base, r.bufs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cuda_copy(r.win.data(), dW, r.win.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return r;
  };
  auto same = [](const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; };
  const std::pair<size_t, int> regions[] = {
      {bf.o_v(), vd}, {bf.o_qn(), kd}, {bf.o_kn(), kd}, {bf.o_beta(), d.nv}, {bf.o_g(), d.nv}};

  for (const int rows : {17, 64, 65, 257}) {
    const Run u = run(rows, -1, false), f = run(rows, -1, true);
    flag(same(f.bufs.data(), u.bufs.data(), f.bufs.size()) && same(f.win.data(), u.win.data(), f.win.size()),
         std::to_string(rows) + " rows: 0-ULP match vs unfused conv+gates");
    for (const int snap : {0, rows / 2 + 1, 64, rows}) {
      if (snap > rows) continue;
      const Run us = run(rows, snap, false), fs = run(rows, snap, true);
      flag(same(fs.bufs.data(), us.bufs.data(), fs.bufs.size()) && same(fs.win.data(), us.win.data(), fs.win.size()),
           std::to_string(rows) + " rows snap=" + std::to_string(snap) + ": 0-ULP match");
    }
  }
  const Run base = run(257, 65, true);
  for (const int r_step : {8, 16, 64, 256}) {
    const Run rs = run(257, 65, true, r_step);
    flag(same(rs.bufs.data(), base.bufs.data(), rs.bufs.size()) && same(rs.win.data(), base.win.data(), rs.win.size()),
         "257 rows r_step=" + std::to_string(r_step) + ": 0-ULP invariant");
  }
  const Run shorter = run(65, -1, true);
  bool prefix = true;
  for (const auto& [off, width] : regions)
    prefix = prefix && same(shorter.bufs.data() + off, base.bufs.data() + off, size_t(65) * width);
  flag(prefix && same(shorter.win.data() + w_stride, base.win.data() + 2 * w_stride, w_stride),
       "prefix invariance: first 65 of 257 == 65 alone (rows + snapshot window)");

  // Against float64 reference on 257 rows
  Vec win = W0, got_v, want_v, got_qk, want_qk, got_bg, want_bg;
  Vec conv_tmp(static_cast<size_t>(C));
  for (int r = 0; r < 257; ++r) {
    const double* in = &proj[size_t(r) * ld];
    ops::conv_row(win.data(), in, convw.data(), C, d.ck, conv_tmp.data(), with_bias ? convb.data() : nullptr);
    ops::conv_push(win.data(), in, C, d.ck);
    for (int i = 0; i < vd; ++i) {
      want_v.push_back(conv_tmp[size_t(i)]);
      got_v.push_back(base.bufs[bf.o_v() + size_t(r) * vd + i]);
    }
    for (int i = 0; i < kd; ++i) {
      want_qk.push_back(conv_tmp[size_t(vd + i)]);
      got_qk.push_back(base.bufs[bf.o_kn() + size_t(r) * kd + i]);
      want_qk.push_back(conv_tmp[size_t(vd + kd + i)]);
      got_qk.push_back(base.bufs[bf.o_qn() + size_t(r) * kd + i]);
    }
    for (int h = 0; h < d.nv; ++h) {
      const double dt = ops::softplus(in[C + vd + h] + dtb[size_t(h)]);
      want_bg.push_back(dt);
      got_bg.push_back(base.bufs[bf.o_beta() + size_t(r) * d.nv + h]);
      want_bg.push_back(-std::exp(alog[size_t(h)]) * dt);
      got_bg.push_back(base.bufs[bf.o_g() + size_t(r) * d.nv + h]);
    }
  }
  expect("k_ssm_conv_gates v vs float64", got_v, want_v, 1e-5);
  expect("k_ssm_conv_gates B/C vs float64", got_qk, want_qk, 1e-5);
  expect("k_ssm_conv_gates dt/g vs float64", got_bg, want_bg, 1e-5);
  expect("k_ssm_conv_gates window vs float64", Vec(base.win.begin() + ptrdiff_t(w_stride),
                                                   base.win.begin() + ptrdiff_t(2 * w_stride)),
         win, 1e-6);

  for (void* q : std::initializer_list<void*>{dproj, dproj16, dcw, dcb, dal, ddt, bf.base, dW, P})
    if (q) CK(cudaFree(q));
}

// Mamba-2 chunked TF32 SSD prefill (gdn_chunk with d.ssm = true): against float64 ops::ssm_row and sequential FP32
// gdn_recur (including wide dynamic range on unnormalized B/C), Class K split/tail invariance (0-ULP), and mid-pass
// checkpoint snapshot parity (0-ULP).
void test_ssm_chunk(const GdnDims d, const int rows, const int pos0, const double tol, const bool wide_range) {
  std::printf("Mamba-2 chunked TF32 SSD (nk %d, nv %d, dk %d, dv %d, %d rows from pos %d, wide=%d)\n", d.nk, d.nv, d.dk,
              d.dv, rows, pos0, int(wide_range));
  seed("mamba2_chunk_ssd", d.nk, d.nv, d.dk, d.dv, rows, pos0, int(wide_range));
  flag(gdn_chunk_takes(d), "gdn_chunk_takes accepts Mamba-2 SSD shape");
  const int kd = d.nk * d.dk, rep = d.nv / d.nk, vd = d.nv * d.dv;
  Vec q = randv(size_t(rows) * kd, 0.5), k = randv(size_t(rows) * kd, 0.5), v = randv(size_t(rows) * vd, 0.5),
      dt(size_t(rows) * d.nv), g(size_t(rows) * d.nv), D = randv(size_t(d.nv), 1.0);
  if (wide_range) {
    // Heterogeneous unnormalized B/C channel magnitudes (160x span) to stress TF32 exponent + mantissa range.
    for (int r = 0; r < rows; ++r) {
      for (int i = 0; i < kd; ++i) {
        const double sc_k = (i % 4 == 0) ? 8.0 : (i % 4 == 1) ? 0.05 : 1.0;
        const double sc_q = (i % 4 == 0) ? 0.05 : (i % 4 == 1) ? 8.0 : 1.0;
        k[size_t(r) * kd + i] *= sc_k;
        q[size_t(r) * kd + i] *= sc_q;
      }
    }
  }
  std::uniform_real_distribution<double> udt(0.01, 0.35), ug(-0.4, -0.005);
  for (size_t i = 0; i < dt.size(); ++i) dt[i] = udt(rng), g[i] = ug(rng);
  const Vec S0 = randv(size_t(d.nv) * d.dv * d.dk, 0.2);

  // Float64 reference
  Vec S_ref = S0, o_ref(size_t(rows) * vd);
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < d.nv; ++h) {
      const int kh = h / rep;
      ops::ssm_row(&S_ref[size_t(h) * d.dv * d.dk], &q[(size_t(r) * d.nk + kh) * d.dk],
                   &k[(size_t(r) * d.nk + kh) * d.dk], &v[size_t(r) * vd + h * d.dv], dt[size_t(r) * d.nv + h],
                   g[size_t(r) * d.nv + h], D[size_t(h)], d.dk, d.dv, &o_ref[size_t(r) * vd + h * d.dv]);
    }
  }

  const size_t s_stride = S0.size();
  float* dD = up(D);
  Vec S4(4 * s_stride, 0.0);
  std::copy(S0.begin(), S0.end(), S4.begin() + ptrdiff_t(s_stride));

  auto upload_buf = [&](int r0, int r1) {
    const int n = r1 - r0;
    GdnBufs bf = GdnBufs::prefill(std::max(n, gdn_chunk_rows()), d);
    std::vector<float> host(bf.floats(), 0.f);
    for (int r = 0; r < n; ++r) {
      for (int i = 0; i < kd; ++i) {
        host[bf.o_qn() + size_t(r) * kd + i] = float(q[size_t(r0 + r) * kd + i]);
        host[bf.o_kn() + size_t(r) * kd + i] = float(k[size_t(r0 + r) * kd + i]);
      }
      for (int i = 0; i < vd; ++i) host[bf.o_v() + size_t(r) * vd + i] = float(v[size_t(r0 + r) * vd + i]);
      for (int h = 0; h < d.nv; ++h) {
        host[bf.o_beta() + size_t(r) * d.nv + h] = float(dt[size_t(r0 + r) * d.nv + h]);
        host[bf.o_g() + size_t(r) * d.nv + h] = float(g[size_t(r0 + r) * d.nv + h]);
      }
    }
    bf.base = dev<float>(host.size());
    bf.D = dD;
    CK(cuda_copy(bf.base, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    return bf;
  };

  struct PassRes {
    float *S, *out;
    GdnBufs bf;
  };
  auto run_chunk = [&](int r0, int r1, float* dS, int snap_sel = -1, int snap_row = -1) {
    const int n = r1 - r0;
    GdnBufs bf = upload_buf(r0, r1);
    float* dout = dev<float>(size_t(n) * vd);
    DevParams* P = params(pos0 + r0, 1);
    flag(gdn_chunk_fits(dS, s_stride, bf, dout, n), "gdn_chunk_fits accepts pass");
    flag(gdn_chunk(dS, s_stride, kSlotCur, bf, P, pos0 + r0, dout, n, 0, snap_sel, snap_row), "gdn_chunk SSM ran");
    CK(cudaDeviceSynchronize());
    CK(cudaFree(P));
    return PassRes{dS, dout, bf};
  };

  // Single full pass + negative bf16-GDN-only checks
  const PassRes one = run_chunk(0, rows, up(S4));
  const Vec out1 = down(one.out, size_t(rows) * vd), state1 = down(one.S, 4 * s_stride);
  expect("outputs vs float64", out1, o_ref, tol);
  expect("state vs float64", part(state1, s_stride, s_stride), S_ref, tol);
  {
    DevParams* P = params(pos0, 1);
    flag(!gdn_chunk_in16(one.S, s_stride, kSlotCur, one.bf, P, pos0, one.out, rows, 0),
         "gdn_chunk_in16 rejects Mamba-2 SSM");
    flag(!gdn_chunk_all16(one.S, s_stride, kSlotCur, one.bf, P, pos0, reinterpret_cast<bf16*>(one.out), rows, 0),
         "gdn_chunk_all16 rejects Mamba-2 SSM");
    CK(cudaFree(P));
  }

  // Against sequential scalar FP32 gdn_recur
  {
    float *dS_seq = up(S4), *do_seq = dev<float>(size_t(rows) * vd);
    GdnBufs bf_seq = upload_buf(0, rows);
    DevParams* P = params(pos0, 1);
    gdn_recur(dS_seq, s_stride, kSlotCur, kSlotCur, bf_seq, kSlotCur, P, do_seq, rows, nullptr, false, 0);
    expect("outputs vs sequential gdn_recur", out1, down(do_seq, size_t(rows) * vd), tol);
    expect("state vs sequential gdn_recur", part(state1, s_stride, s_stride),
           part(down(dS_seq, 4 * s_stride), s_stride, s_stride), tol);
    for (void* p : std::initializer_list<void*>{dS_seq, do_seq, bf_seq.base, P}) CK(cudaFree(p));
  }

  // Class K: split at aligned chunk boundary + mid-pass checkpoint snapshot parity (0-ULP)
  const int A = gdn_chunk_align();
  const int cut = (pos0 / A + 1) * A - pos0 + (rows > 2 * A ? A : 0);
  if (cut > 0 && cut < rows) {
    float* dS_split = up(S4);
    const PassRes a = run_chunk(0, cut, dS_split);
    const Vec S_at_cut = part(down(dS_split, 4 * s_stride), s_stride, s_stride);
    const PassRes b = run_chunk(cut, rows, dS_split);
    Vec out2 = down(a.out, size_t(cut) * vd);
    const Vec tail = down(b.out, size_t(rows - cut) * vd);
    out2.insert(out2.end(), tail.begin(), tail.end());
    expect("split at aligned boundary: 0-ULP outputs", out2, out1, 0);
    expect("split at aligned boundary: 0-ULP state", down(dS_split, 4 * s_stride), state1, 0);

    // Mid-pass snapshot at snap_row = cut into slot 2
    float* dS_snap = up(S4);
    const PassRes sp = run_chunk(0, rows, dS_snap, kSlotExplicit + 2, cut);
    expect("mid-pass snap_row=cut: 0-ULP snapshot state", part(down(dS_snap, 4 * s_stride), 2 * s_stride, s_stride),
           S_at_cut, 0);
    expect("mid-pass snap_row=cut: 0-ULP final state", part(down(dS_snap, 4 * s_stride), s_stride, s_stride),
           part(state1, s_stride, s_stride), 0);

    // Mid-pass snapshot at snap_row = 0 when pos0 is aligned
    if (pos0 % A == 0) {
      float* dS_snap0 = up(S4);
      const Vec S0_f32 = part(down(dS_snap0, 4 * s_stride), s_stride, s_stride);
      const PassRes sp0 = run_chunk(0, rows, dS_snap0, kSlotExplicit + 3, 0);
      expect("mid-pass snap_row=0: 0-ULP initial state", part(down(dS_snap0, 4 * s_stride), 3 * s_stride, s_stride),
             S0_f32, 0);
      for (void* p : std::initializer_list<void*>{dS_snap0, sp0.out, sp0.bf.base}) CK(cudaFree(p));
    }
    for (void* p : std::initializer_list<void*>{dS_split, a.out, a.bf.base, b.out, b.bf.base, dS_snap, sp.out,
                                                sp.bf.base})
      CK(cudaFree(p));
  }

  // Class K: shorter non-multiple tail pass reproduces exact prefix bits
  const int n1 = std::max(1, rows / 2 + 7);
  if (n1 < rows) {
    float* dS_short = up(S4);
    const PassRes sh = run_chunk(0, n1, dS_short);
    expect("short tail prefix: 0-ULP outputs", down(sh.out, size_t(n1) * vd), part(out1, 0, size_t(n1) * vd), 0);
    for (void* p : std::initializer_list<void*>{dS_short, sh.out, sh.bf.base}) CK(cudaFree(p));
  }

  for (void* p : std::initializer_list<void*>{one.S, one.out, one.bf.base, dD}) CK(cudaFree(p));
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

  // Phase B P1: fused Mamba-2 decode rounds (Tier A k_ssm_round_recur + Tier B k_ssm_round cluster)
  test_ssm_rounds(ssm(2, 4, 16, 16, 4), 7, 1e-5);      // tiny (Tier A only, dv=16)
  test_ssm_rounds(ssm(2, 4, 32, 48, 4), 9, 1e-5);      // partial dv=48 (Tier A only)
  test_ssm_rounds(ssm(2, 8, 64, 32, 4), 7, 1e-5);      // MAX_PARTS=1 (dv=32, CS=4)
  test_ssm_rounds(ssm(8, 64, 128, 64, 4), 1, 1e-5);    // Nemotron-3-Nano: R=1 plain decode (CS=8, MAX_PARTS=2)
  test_ssm_rounds(ssm(8, 64, 128, 64, 4), 4, 1e-5);    // Nemotron-3-Nano: R=4 few-row template
  test_ssm_rounds(ssm(8, 64, 128, 64, 4), 9, 1e-5);    // Nemotron-3-Nano: R=9 + 7-node TreeRows
  test_ssm_rounds(ssm(8, 64, 128, 64, 4), 16, 1e-5);   // Nemotron-3-Nano: R=16 max round width
  test_ssm_rounds(ssm(1, 2, 64, 64, 3), 7, 1e-5);      // generic conv ck=3, CS=2
  test_ssm_rounds(ssm(2, 4, 64, 96, 4), 7, 1e-5);      // MAX_PARTS=4 W=3 (dv=96, CS=2, glen=192)
  test_ssm_rounds(ssm(2, 8, 128, 128, 4), 7, 1e-5);    // MAX_PARTS=4 W=4 (dv=128, CS=4, glen=512)
  test_ssm_rounds(ssm(4, 4, 64, 64, 4), 7, 1e-5);      // CS=1 (single head per group)

  // Phase B P2: fused Mamba-2 prefill conv + gates (k_ssm_conv_gates)
  test_ssm_conv_gates(ssm(8, 64, 128, 64, 4), false, true);
  test_ssm_conv_gates(ssm(8, 64, 128, 64, 4), true, true);
  test_ssm_conv_gates(ssm(1, 2, 64, 64, 3), false, false);

  // Phase B P2: Mamba-2 chunked TF32 SSD prefill (gdn_chunk)
  flag(!gdn_chunk_takes(ssm(2, 4, 16, 16, 4)), "gdn_chunk_takes rejects SSM dk=16 dv=16");
  flag(!gdn_chunk_takes(ssm(2, 4, 32, 48, 4)), "gdn_chunk_takes rejects SSM dk=32 dv=48");
  flag(!gdn_chunk_takes(ssm(2, 4, 128, 48, 4)), "gdn_chunk_takes rejects SSM dv=48");
  test_ssm_chunk(ssm(8, 64, 128, 64, 4), 64, 0, 5e-3, false);     // Nemotron-3-Nano: exact chunk multiple
  test_ssm_chunk(ssm(8, 64, 128, 64, 4), 275, 0, 5e-3, false);    // Nemotron-3-Nano: long pass + tail + snap
  test_ssm_chunk(ssm(8, 64, 128, 64, 4), 256, 0, 5e-3, true);     // Nemotron-3-Nano: wide dynamic-range B/C
  test_ssm_chunk(ssm(8, 64, 128, 64, 4), 73, 13, 5e-3, false);    // Nemotron-3-Nano: unaligned pos0 + tail
  test_ssm_chunk(ssm(8, 64, 128, 64, 4), 1, 0, 5e-3, false);      // single-row tail
  test_ssm_chunk(ssm(2, 4, 64, 64, 4), 137, 64, 5e-3, true);      // dk=64, aligned pos0=64, wide-range B/C
  test_ssm_chunk(ssm(2, 4, 128, 32, 4), 95, 0, 5e-3, false);      // dv=32 (1 scan block per head)

  for (const int dtype : {FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q5_0, FLYX_DT_GGML_Q4_0, FLYX_DT_GGML_IQ4_NL})
    for (const int R : {1, 4, 16, 100}) test_relu2_experts(dtype, R, 256, 224);
  // Widths past a 256-value span that end inside one (and I % 64 == 0 for OUT16 down), as Nemotron-3-Nano's 2688
  // and 1856 do: a round and the prompt pass's 64-row kernel across Q5_0, Q4_0, and IQ4_NL.
  for (const int dtype : {FLYX_DT_GGML_Q5_0, FLYX_DT_GGML_Q4_0, FLYX_DT_GGML_IQ4_NL})
    for (const int R : {4, 100}) test_relu2_experts(dtype, R, 672, 448);
  for (const float limit : {0.f, 16.f})
    for (const int R : {1, 4, 16}) {
      test_relu2_nvfp4_q8out(R, 256, 224, limit);
      test_relu2_nvfp4_q8out(R, 256, 256, limit);
    }
  // NVFP4: 64- and 128-row tasks (25 and 100 rows an expert), K ending inside a stage in down, in up and in neither
  for (const int R : {100, 400}) {
    test_relu2_nvfp4(R, 384, 320);
    test_relu2_nvfp4(R, 320, 256);
  }
  test_relu2_nvfp4(100, 384, 1856);
  test_relu2_shared();
}

}  // namespace flyx::optest
