// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CUDA vision encoder and MRoPE kernel tests against float64 reference ops (ops/ops.h).
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

void test_layernorm() {
  std::printf("layernorm\n");
  for (int n : {1152, 6000}) {  // 1152: Qwen3.8 ViT (in register cache); 6000: past cache spill path
    for (int wb = 0; wb < 2; ++wb) {
      seed("layernorm", n, wb);
      const int rows = 19;
      const Vec x = randv(size_t(rows) * n);
      const Vec w = wb ? randv(size_t(n)) : Vec(size_t(n), 1.0);
      const Vec b = wb ? randv(size_t(n)) : Vec(size_t(n), 0.0);
      const double eps = 1e-6;
      Vec want(x.size());
      for (int r = 0; r < rows; ++r)
        ops::layernorm(x.data() + size_t(r) * n, w.data(), b.data(), n, eps, want.data() + size_t(r) * n);
      float *dx = up(x), *dw = wb ? up(w) : nullptr, *db = wb ? up(b) : nullptr, *dy = dev<float>(x.size());
      layernorm(dx, n, dw, db, float(eps), dy, n, rows, n, 0);
      expect("layernorm n=" + std::to_string(n) + (wb ? " affine" : " plain"), down(dy, x.size()), want, 1e-5);
      cudaFree(dx);
      if (dw) cudaFree(dw);
      if (db) cudaFree(db);
      cudaFree(dy);
    }
  }
}

void test_add_bias() {
  std::printf("add_bias + vision_residual_add\n");
  seed("add_bias", 37, 1152);
  const int rows = 37, cols = 1152;
  const Vec x = randv(size_t(rows) * cols);
  const Vec b = randv(size_t(cols));
  Vec want = x;
  ops::add_bias(want.data(), cols, b.data(), rows, cols);
  float *dy = up(x), *db = up(b);
  add_bias(dy, cols, db, rows, cols, 0);
  expect("add_bias 37x1152", down(dy, x.size()), want, 1e-6);

  const Vec y = randv(size_t(rows) * cols);
  const Vec sc = randv(size_t(cols));
  Vec want_plain = x, want_ls = x;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) {
      want_plain[size_t(r) * cols + c] += y[size_t(r) * cols + c];
      want_ls[size_t(r) * cols + c] += y[size_t(r) * cols + c] * sc[size_t(c)];
    }
  float *dx1 = up(x), *dx2 = up(x), *dy2 = up(y), *dsc = up(sc);
  vision_residual_add(dx1, dy2, nullptr, rows, cols, 0);
  vision_residual_add(dx2, dy2, dsc, rows, cols, 0);
  expect("vision_residual_add plain", down(dx1, x.size()), want_plain, 1e-6);
  expect("vision_residual_add layer_scale", down(dx2, x.size()), want_ls, 1e-6);
  cudaFree(dy);
  cudaFree(db);
  cudaFree(dx1);
  cudaFree(dx2);
  cudaFree(dy2);
  cudaFree(dsc);
}

void test_vact() {
  std::printf("vact_apply + vact_gated\n");
  const size_t n = 4304 * 5;
  for (int act : {FLYX_VACT_GELU_TANH, FLYX_VACT_GELU, FLYX_VACT_SILU, FLYX_VACT_QUICK_GELU}) {
    seed("vact", act);
    const Vec g = randv(n, 2.0), u = randv(n, 1.5);
    Vec want1(n), want2(n);
    for (size_t i = 0; i < n; ++i) {
      want1[i] = ops::vact(g[i], act);
      want2[i] = want1[i] * u[i];
    }
    float *dg = up(g), *du = up(u), *dout = dev<float>(n);
    vact_gated(dg, du, dout, n, act, 0);
    vact_apply(dg, n, act, 0);
    expect("vact_apply kind=" + std::to_string(act), down(dg, n), want1, 1e-5);
    expect("vact_gated kind=" + std::to_string(act), down(dout, n), want2, 1e-5);
    cudaFree(dg);
    cudaFree(du);
    cudaFree(dout);
  }
  // vision_zero_tail: zero trailing columns [valid_cols, ld) per row, preserving [0, valid_cols).
  {
    const int rows = 13, valid = 144, ld = 192;
    Vec mat(size_t(rows) * ld);
    for (size_t i = 0; i < mat.size(); ++i) mat[i] = double(float(double(i % 97) * 0.25 - 12.0));
    Vec want = mat;
    for (int r = 0; r < rows; ++r)
      for (int c = valid; c < ld; ++c) want[size_t(r) * ld + c] = 0.0;
    float* dm = up(mat);
    vision_zero_tail(dm, rows, valid, ld, 0);
    expect("vision_zero_tail 13x144->192", down(dm, mat.size()), want, 0.0);
    cudaFree(dm);
  }
}

void test_gemm_f32() {
  std::printf("gemm_f32\n");
  struct Shape {
    int M, N, K;
  };
  for (Shape sh : {Shape{73, 1152, 1536}, Shape{19, 115, 588}}) {  // Qwen3.8 patch stem & SigLIP non-mult-8 stem
    seed("gemm_f32", sh.M, sh.N, sh.K);
    const Vec x = randv(size_t(sh.M) * sh.K, 0.5);
    const Vec W = randv(size_t(sh.N) * sh.K, 0.5);
    const Vec y0 = randv(size_t(sh.M) * sh.N, 0.5);
    std::vector<float> wf(W.begin(), W.end());
    flyx_tensor_view wv{};
    wv.dtype = FLYX_DT_F32;
    wv.ndim = 2;
    wv.shape[0] = sh.N;
    wv.shape[1] = sh.K;
    wv.data = wf.data();
    Vec want(size_t(sh.M) * sh.N, 0.0);
    ops::linear(x.data(), sh.M, sh.K, &wv, sh.N, want.data());
    Vec want_acc = want;
    for (size_t i = 0; i < want_acc.size(); ++i) want_acc[i] += y0[i];

    float *dx = up(x), *dW = up(W), *dy = dev<float>(want.size()), *dya = up(y0);
    gemm_f32(dx, sh.K, dW, sh.N, sh.K, dy, sh.N, sh.M, false, 0);
    gemm_f32(dx, sh.K, dW, sh.N, sh.K, dya, sh.N, sh.M, true, 0);
    expect("gemm_f32 " + std::to_string(sh.M) + "x" + std::to_string(sh.N) + "x" + std::to_string(sh.K),
           down(dy, want.size()), want, 2e-5);
    expect("gemm_f32 acc " + std::to_string(sh.M) + "x" + std::to_string(sh.N) + "x" + std::to_string(sh.K),
           down(dya, want.size()), want_acc, 2e-5);
    cudaFree(dx);
    cudaFree(dW);
    cudaFree(dy);
    cudaFree(dya);
  }
}

void test_bilinear_positions(const std::vector<int32_t>& grids, int side, bool half_pixel, bool zero_pad = false) {
  const int hidden = 128, merge = 2, n_grids = int(grids.size()) / 3;
  std::vector<int32_t> ch, cw, rgh, rgw;
  ops::vision_spatial_coords(grids.data(), n_grids, merge, &ch, &cw);
  for (int g = 0; g < n_grids; ++g) {
    const int h = grids[3 * g + 1], w = grids[3 * g + 2];
    rgh.insert(rgh.end(), h * w, h);
    rgw.insert(rgw.end(), h * w, w);
  }
  const int rows = int(ch.size());
  const Vec x = randv(size_t(rows) * hidden), table = randv(size_t(side) * side * hidden);
  Vec expected = x;
  ops::vision_pos_embed_bilinear_add(expected.data(), table.data(), side, side, hidden, grids.data(), n_grids,
                                     merge, half_pixel, zero_pad);
  auto upload = [&](const std::vector<int32_t>& coords) {
    auto* p = dev<int32_t>(rows);
    CK(cudaMemcpy(p, coords.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice));
    return p;
  };
  auto *dch = upload(ch), *dcw = upload(cw), *dgh = upload(rgh), *dgw = upload(rgw);
  float *dx = up(x), *dpos = up(table);
  vision_pos_embed_bilinear_add(dx, dpos, side, side, hidden, dch, dcw, dgh, dgw, rows, 0, half_pixel, zero_pad);
  expect(zero_pad     ? "half-pixel vision positions, zero past the table"
         : half_pixel ? "half-pixel vision positions"
                      : "align-corners vision positions",
         down(dx, x.size()), expected, 1e-5);
  cudaFree(dx);
  cudaFree(dpos);
  cudaFree(dch);
  cudaFree(dcw);
  cudaFree(dgh);
  cudaFree(dgw);
}

void test_vision_pos_embed() {
  std::printf("vision_pos_embed\n");
  seed("vision_pos_embed", 48, 1152);
  const std::vector<int32_t> grids = {1, 12, 16, 1, 8, 10};
  test_bilinear_positions(grids, 48, false);
  test_bilinear_positions(grids, 48, true);
  test_bilinear_positions({1, 64, 2, 1, 70, 70, 1, 2, 128}, 32, true);
  // Muse Glimmer's: a tap past the table's edge weighs 0 (grid_sample's "zeros"), on grids larger and smaller than it
  test_bilinear_positions(grids, 48, true, true);
  test_bilinear_positions({1, 64, 2, 1, 70, 70, 1, 2, 128}, 32, true, true);
  test_bilinear_positions({1, 16, 16, 1, 8, 24, 1, 12, 20, 1, 2, 4}, 4, true, true);

  // Fixed positions wrap at the end of the table.
  const int rows = 272, pos_rows = 64, hidden = 128;
  const Vec x = randv(size_t(rows) * hidden), pos = randv(size_t(pos_rows) * hidden);
  Vec expected = x;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < hidden; ++c) expected[size_t(r) * hidden + c] += pos[size_t(r % pos_rows) * hidden + c];
  float *dx = up(x), *dpos = up(pos);
  vision_pos_embed_add(dx, dpos, pos_rows, hidden, rows, 0);
  expect("vision_pos_embed_add fixed", down(dx, x.size()), expected, 1e-6);
  cudaFree(dx);
  cudaFree(dpos);
}

void test_vision_rope_2d() {
  std::printf("vision_rope_2d\n");
  struct Case {
    int mode;
    int32_t grid[3];
    bool class_row;  // the first row a class token's (coordinate -1: zero angle on both axes)
  };
  // 110 rows: the most patches a side of a Pixtral image has (1540 / 14), its angles the widest.
  const Case cases[] = {{FLYX_VROPE_AXIAL_2D, {1, 8, 12}, false},
                        {FLYX_VROPE_PAIRWISE_WH, {1, 8, 12}, true},
                        {FLYX_VROPE_PAIRWISE_HW_INTERLEAVED, {1, 8, 12}, false},
                        {FLYX_VROPE_PAIRWISE_HW_INTERLEAVED, {1, 110, 6}, false}};
  for (int hd : {72, 64, 128}) {  // 72: Qwen3.8-27B ViT; 64: standard; 128: Pixtral
    for (const Case& c : cases) {
      seed("vision_rope_2d", hd, c.mode, c.grid[1]);
      const int nh = 16, pw = nh * hd, ld = 3 * pw;
      const int N = c.grid[1] * c.grid[2];
      const double theta = 10000.0;
      std::vector<int32_t> ch, cw;
      ops::vision_spatial_coords(c.grid, 1, 2, &ch, &cw);
      if (c.class_row) ch[0] = cw[0] = -1;
      const Vec qkv = randv(size_t(N) * ld);
      Vec want = qkv;
      for (int r = 0; r < N; ++r) {
        for (int h = 0; h < nh; ++h) {
          ops::rope_2d_axial(&want[size_t(r) * ld + size_t(h) * hd], ch[size_t(r)], cw[size_t(r)], theta, hd, c.mode);
          ops::rope_2d_axial(&want[size_t(r) * ld + pw + size_t(h) * hd], ch[size_t(r)], cw[size_t(r)], theta, hd,
                             c.mode);
        }
      }
      float* dqkv = up(qkv);
      int32_t *dch = dev<int32_t>(N), *dcw = dev<int32_t>(N);
      CK(cudaMemcpy(dch, ch.data(), size_t(N) * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dcw, cw.data(), size_t(N) * 4, cudaMemcpyHostToDevice));
      vision_rope_2d(dqkv, ld, 0, pw, nh, hd, theta, dch, dcw, N, 0, c.mode);
      expect("vision_rope_2d mode=" + std::to_string(c.mode) + " hd=" + std::to_string(hd) + " grid " +
                 std::to_string(c.grid[1]) + "x" + std::to_string(c.grid[2]),
             down(dqkv, qkv.size()), want, 1e-5);
      cudaFree(dqkv);
      cudaFree(dch);
      cudaFree(dcw);
    }
  }
}

void test_vision_attention() {
  std::printf("vision_attention\n");
  for (int hd : {72, 192}) {  // 72: Qwen3.8 ViT (BK=32); 192: large hd branch (BK=16)
    seed("vision_attention", hd);
    const int nh = 8, pw = nh * hd, ld = 3 * pw;
    const int32_t cu[3] = {0, 41, 96};  // two unequal segments spanning across 8-row block boundaries
    const int N = cu[2];
    const double scale = 1.0 / std::sqrt(double(hd));
    const Vec qkv = randv(size_t(N) * ld, 0.5);
    Vec K(size_t(N) * pw), V(size_t(N) * pw);
    for (int r = 0; r < N; ++r) {
      std::copy_n(&qkv[size_t(r) * ld + pw], pw, &K[size_t(r) * pw]);
      std::copy_n(&qkv[size_t(r) * ld + 2 * pw], pw, &V[size_t(r) * pw]);
    }
    Vec want(size_t(N) * pw, 0.0);
    for (int seg = 0; seg < 2; ++seg) {
      for (int r = cu[seg]; r < cu[seg + 1]; ++r)
        for (int h = 0; h < nh; ++h)
          ops::attend_range(&qkv[size_t(r) * ld + size_t(h) * hd], K.data(), V.data(), cu[seg], cu[seg + 1], nh, hd, h,
                            scale, &want[size_t(r) * pw + size_t(h) * hd]);
    }
    float *dqkv = up(qkv), *dout = dev<float>(want.size());
    int32_t* dcu = dev<int32_t>(3);
    CK(cudaMemcpy(dcu, cu, sizeof(cu), cudaMemcpyHostToDevice));
    vision_attention(dqkv, ld, 0, pw, 2 * pw, nh, hd, dcu, 2, N, float(scale), dout, pw, 0);
    expect("vision_attention 2-seg hd=" + std::to_string(hd), down(dout, want.size()), want, 1e-5);
    cudaFree(dqkv);
    cudaFree(dout);
    cudaFree(dcu);
  }
}

// A windowed ViT attention's rows (flyx_vit_attn_block::window) grouped by window and back again, whole rows copied:
// ops::vision_window_order's windows of 4 x 4 patches over grids that cut them at the right and the bottom.
void test_vision_windows() {
  std::printf("vision_permute_rows\n");
  seed("vision_permute_rows", 4, 96);
  const std::vector<int32_t> grids = {1, 16, 16, 1, 12, 20, 1, 2, 4};
  std::vector<int32_t> order, bounds;
  ops::vision_window_order(grids.data(), int(grids.size()) / 3, 2, 4, &order, &bounds);
  const int rows = int(order.size()), cols = 96, ld = 104;  // the source's rows wider than what moves
  const Vec x = randv(size_t(rows) * ld);
  Vec grouped(size_t(rows) * cols), back(size_t(rows) * ld, 0.0);
  for (int i = 0; i < rows; ++i)
    for (int c = 0; c < cols; ++c) {
      const double v = double(float(x[size_t(order[size_t(i)]) * ld + c]));  // the float32 the kernel moves
      grouped[size_t(i) * cols + c] = v;
      back[size_t(order[size_t(i)]) * ld + c] = v;
    }
  float *dx = up(x), *dgrouped = dev<float>(grouped.size()), *dback = dev<float>(back.size());
  int32_t* dorder = dev<int32_t>(rows);
  CK(cudaMemcpy(dorder, order.data(), size_t(rows) * sizeof(int32_t), cudaMemcpyHostToDevice));
  CK(cudaMemset(dback, 0, back.size() * sizeof(float)));
  vision_permute_rows(dx, ld, dorder, rows, cols, dgrouped, cols, false, 0);
  vision_permute_rows(dgrouped, cols, dorder, rows, cols, dback, ld, true, 0);
  expect("vision_permute_rows: the rows grouped by window", down(dgrouped, grouped.size()), grouped, 0.0);
  expect("vision_permute_rows: scattered back", down(dback, back.size()), back, 0.0);
  cudaFree(dx);
  cudaFree(dgrouped);
  cudaFree(dback);
  cudaFree(dorder);
}

// Each merge block's patches (2 x 2, 3 x 3) as one row of their channels interleaved (FLYX_VMERGE_SPATIAL_INTERLEAVE).
void test_vision_interleave() {
  std::printf("vision_interleave_blocks\n");
  seed("vision_interleave_blocks", 24, 4, 1152);
  struct Case {
    int nb, grp, H;
  };
  // 24 x 4 x 2048: Pixtral's patch merger input (Mistral 3's merge of 2);
  // 7 x 9 x 72: a merge of 3 (nine rows a block), a width that is no power of two
  for (const Case& c : {Case{24, 4, 1152}, Case{24, 4, 37}, Case{24, 4, 2048}, Case{7, 9, 72}}) {
    const int nb = c.nb, grp = c.grp, H = c.H;
    Vec x = randv(size_t(nb) * grp * H);
    for (double& v : x) v = double(float(v));  // the float32 the kernel moves
    Vec want(x.size());
    ops::vision_interleave_blocks(x.data(), nb, grp, H, want.data());
    float *dx = up(x), *dout = dev<float>(want.size());
    vision_interleave_blocks(dx, nb, grp, H, dout, 0);
    expect("vision_interleave_blocks " + std::to_string(nb) + "x" + std::to_string(grp) + "x" + std::to_string(H),
           down(dout, want.size()), want, 0.0);
    cudaFree(dx);
    cudaFree(dout);
  }
}

void test_vision_avg_pool() {
  std::printf("vision_avg_pool_blocks\n");
  seed("vision_avg_pool", 24, 4, 1152);
  const int nb = 24, grp = 4, H = 1152;
  const Vec x = randv(size_t(nb) * grp * H);
  Vec want(size_t(nb) * H);
  ops::vision_avg_pool_blocks(x.data(), nb, grp, H, want.data());
  float *dx = up(x), *dout = dev<float>(want.size());
  vision_avg_pool_blocks(dx, nb, grp, H, dout, 0);
  expect("vision_avg_pool_blocks 24x4x1152", down(dout, want.size()), want, 1e-6);
  cudaFree(dx);
  cudaFree(dout);
}

void test_embed_scatter() {
  std::printf("embed_scatter\n");
  seed("embed_scatter", 32, 256);
  const int rows = 32, H = 256, ne = 7;
  const int32_t erows[ne] = {2, 3, 4, 15, 16, 20, 31};
  const Vec base = randv(size_t(rows) * H);
  const Vec emb = randv(size_t(ne) * H);
  Vec want = base;
  for (int i = 0; i < ne; ++i)
    for (int c = 0; c < H; ++c) want[size_t(erows[i]) * H + c] = emb[size_t(i) * H + c];

  Vec want32 = want;
  for (double& v : want32) v = double(float(v));
  float *dx = up(base), *de = up(emb);
  int32_t* dr = dev<int32_t>(ne);
  CK(cudaMemcpy(dr, erows, sizeof(erows), cudaMemcpyHostToDevice));
  embed_scatter(dx, nullptr, H, de, dr, ne, 0);
  expect("embed_scatter f32", down(dx, base.size()), want32, 0.0);

  Vec want16 = want;
  round_bf16(want16);
  bf16* dx16 = up_bf16(base);
  embed_scatter(nullptr, dx16, H, de, dr, ne, 0);
  expect("embed_scatter bf16", down_bf16(dx16, base.size()), want16, 0.0);

  cudaFree(dx);
  cudaFree(dx16);
  cudaFree(de);
  cudaFree(dr);
}

void test_mrope() {
  std::printf("mrope (attn_prep)\n");
  const int hd = 256, rot = 64, nh = 8, nkv = 2, rows = 12, ctx = 20;
  const double theta = 1e7, eps = 1e-6;
  const int sec[3] = {11, 11, 10};
  rope_register(theta, rot);
  for (int interleaved : {1, 0}) {
    seed("mrope", interleaved);
    const int ld = (nh + 2 * nkv) * hd;
    const Vec qkv = randv(size_t(rows) * ld);
    const Vec qn = randv(size_t(hd), 0.2), kn = randv(size_t(hd), 0.2);
    std::vector<int32_t> p3(size_t(rows) * 3);
    for (int r = 0; r < rows; ++r) {
      p3[size_t(r) * 3 + 0] = ctx + (r < 4 ? r : 4);
      p3[size_t(r) * 3 + 1] = ctx + (r < 4 ? r : 4 + (r - 4) / 2);
      p3[size_t(r) * 3 + 2] = ctx + (r < 4 ? r : 4 + (r - 4) % 2);
    }
    Vec want_q(size_t(rows) * nh * hd), want_k(size_t(rows) * nkv * hd);
    for (int r = 0; r < rows; ++r) {
      const int pt = p3[size_t(r) * 3 + 0], ph = p3[size_t(r) * 3 + 1], pw = p3[size_t(r) * 3 + 2];
      for (int h = 0; h < nh; ++h)
        ops::prep_head_3d(&qkv[size_t(r) * ld + size_t(h) * hd], qn.data(), hd, eps, 1.0, pt, ph, pw, theta, rot, sec,
                          interleaved != 0, &want_q[(size_t(r) * nh + h) * hd]);
      for (int j = 0; j < nkv; ++j)
        ops::prep_head_3d(&qkv[size_t(r) * ld + (nh + j) * hd], kn.data(), hd, eps, 1.0, pt, ph, pw, theta, rot, sec,
                          interleaved != 0, &want_k[(size_t(r) * nkv + j) * hd]);
    }
    float *dqkv = up(qkv), *dqn = up(qn), *dkn = up(kn), *dq = dev<float>(want_q.size());
    kv16 *Kc = dev<kv16>(size_t(ctx + rows) * nkv * hd), *Vc = dev<kv16>(size_t(ctx + rows) * nkv * hd);
    int32_t* dp3 = dev<int32_t>(p3.size());
    CK(cudaMemcpy(dp3, p3.data(), p3.size() * 4, cudaMemcpyHostToDevice));
    DevParams* dP = params(ctx);
    MRoPE mr{{sec[0], sec[1], sec[2]}, interleaved, dp3};
    attn_prep(dqkv, ld, 0, nh * hd, (nh + nkv) * hd, dqn, dkn, 1.f, float(eps), theta, rot, nh, nkv, hd, rows, dP,
              kPosPosition, false, dq, KvRef{Kc, Vc, nullptr, nullptr}, 0, 0, nullptr, 0, mr);
    expect(std::string("mrope 3D Q ") + (interleaved ? "interleaved" : "contiguous"), down(dq, want_q.size()), want_q,
           1e-5);
    expect(std::string("mrope 3D K ") + (interleaved ? "interleaved" : "contiguous"),
           down_f16(Kc + size_t(ctx) * nkv * hd, want_k.size()), want_k, 2e-3);

    // FP8 KV (Compact=true) 3D MRoPE path
    {
      uint8_t *K8 = dev<uint8_t>(size_t(ctx + rows) * nkv * hd), *V8 = dev<uint8_t>(size_t(ctx + rows) * nkv * hd);
      float *Ks = dev<float>(size_t(ctx + rows) * nkv), *Vs = dev<float>(size_t(ctx + rows) * nkv);
      float* dq8 = dev<float>(want_q.size());
      attn_prep(dqkv, ld, 0, nh * hd, (nh + nkv) * hd, dqn, dkn, 1.f, float(eps), theta, rot, nh, nkv, hd, rows, dP,
                kPosPosition, false, dq8, KvRef{K8, V8, Ks, Vs}, 0, 0, nullptr, 0, mr);
      expect(std::string("mrope 3D fp8 Q ") + (interleaved ? "interleaved" : "contiguous"),
             down(dq8, want_q.size()), want_q, 1e-5);
      std::vector<uint8_t> hK8(size_t(rows) * nkv * hd);
      std::vector<float> hKs(size_t(rows) * nkv);
      CK(cudaMemcpy(hK8.data(), K8 + size_t(ctx) * nkv * hd, hK8.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(hKs.data(), Ks + size_t(ctx) * nkv, hKs.size() * 4, cudaMemcpyDeviceToHost));
      double worst = 0.0;
      for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < nkv; ++j) {
          const double* krow = &want_k[(size_t(r) * nkv + j) * hd];
          double ka = 0.0;
          for (int d = 0; d < hd; ++d) ka = std::max(ka, std::fabs(krow[d]));
          const double sc = double(hKs[size_t(r) * nkv + j]);
          for (int d = 0; d < hd; ++d) {
            const double got = ops::e4m3_to_double(hK8[(size_t(r) * nkv + j) * hd + d]) * sc;
            worst = std::max(worst, std::fabs(got - krow[d]) / (std::fabs(krow[d]) / 16.0 + ka / 448.0 / 8.0 + 1e-30));
          }
        }
      }
      const bool ok_fp8 = worst <= 1.0;
      std::printf("  %-4s mrope 3D fp8 K %-11s (error / half step %.3f, limit 1)\n", ok_fp8 ? "ok" : "FAIL",
                  interleaved ? "interleaved" : "contiguous", worst);
      if (!ok_fp8) ++g_fail;
      cudaFree(K8);
      cudaFree(V8);
      cudaFree(Ks);
      cudaFree(Vs);
      cudaFree(dq8);
    }

    // Scalar rope_delta path (decode after multimodal prefill: pos_3d == nullptr, P->rope_delta = -7)
    DevParams phost{};
    phost.position = ctx;
    phost.rope_delta = -7;
    CK(cudaMemcpy(dP, &phost, sizeof(phost), cudaMemcpyHostToDevice));
    Vec want_qd(size_t(rows) * nh * hd);
    for (int r = 0; r < rows; ++r) {
      const int sp = ctx + r - 7;
      for (int h = 0; h < nh; ++h)
        ops::prep_head(&qkv[size_t(r) * ld + size_t(h) * hd], qn.data(), hd, eps, 1.0, sp, theta, rot,
                       &want_qd[(size_t(r) * nh + h) * hd]);
    }
    MRoPE mr_scalar{{sec[0], sec[1], sec[2]}, interleaved, nullptr};
    attn_prep(dqkv, ld, 0, nh * hd, (nh + nkv) * hd, dqn, dkn, 1.f, float(eps), theta, rot, nh, nkv, hd, rows, dP,
              kPosPosition, false, dq, KvRef{Kc, Vc, nullptr, nullptr}, 0, 0, nullptr, 0, mr_scalar);
    expect(std::string("mrope rope_delta Q ") + (interleaved ? "interleaved" : "contiguous"), down(dq, want_qd.size()),
           want_qd, 1e-5);

    // YaRN scaling: 3D MRoPE (binary16 + FP8 KV) and scalar rope_delta, comparing unregistered fallback vs rope_register.
    {
      flyx_rope_yarn yarn_abi{};
      yarn_abi.factor = 4.0f;
      yarn_abi.orig_ctx = 256;
      yarn_abi.truncate = 1;
      yarn_abi.beta_fast = 32.0f;
      yarn_abi.beta_slow = 1.0f;
      yarn_abi.ext_factor = 1.0f;
      const double ytheta = 10000.0;
      const RopeYaRN ry = RopeYaRN::from(yarn_abi);
      Vec want_yq(size_t(rows) * nh * hd), want_yk(size_t(rows) * nkv * hd), want_yqd(size_t(rows) * nh * hd);
      for (int r = 0; r < rows; ++r) {
        const int pt = p3[size_t(r) * 3 + 0], ph = p3[size_t(r) * 3 + 1], pw = p3[size_t(r) * 3 + 2];
        const int sp = ctx + r - 7;
        for (int h = 0; h < nh; ++h) {
          ops::prep_head_3d(&qkv[size_t(r) * ld + size_t(h) * hd], qn.data(), hd, eps, 1.0, pt, ph, pw, ytheta, rot,
                            sec, interleaved != 0, &want_yq[(size_t(r) * nh + h) * hd], yarn_abi);
          ops::prep_head(&qkv[size_t(r) * ld + size_t(h) * hd], qn.data(), hd, eps, 1.0, sp, ytheta, rot,
                         &want_yqd[(size_t(r) * nh + h) * hd], yarn_abi);
        }
        for (int j = 0; j < nkv; ++j)
          ops::prep_head_3d(&qkv[size_t(r) * ld + (nh + j) * hd], kn.data(), hd, eps, 1.0, pt, ph, pw, ytheta, rot,
                            sec, interleaved != 0, &want_yk[(size_t(r) * nkv + j) * hd], yarn_abi);
      }
      MRoPE mr_yarn{{sec[0], sec[1], sec[2]}, interleaved, dp3, ry};
      DevParams pzero{};
      pzero.position = ctx;
      CK(cudaMemcpy(dP, &pzero, sizeof(pzero), cudaMemcpyHostToDevice));
      // First without rope_register (direct pow/ramp path), then with rope_register (device table path): must match.
      attn_prep(dqkv, ld, 0, nh * hd, (nh + nkv) * hd, dqn, dkn, 1.f, float(eps), ytheta, rot, nh, nkv, hd, rows, dP,
                kPosPosition, false, dq, KvRef{Kc, Vc, nullptr, nullptr}, 0, 0, nullptr, 0, mr_yarn);
      const Vec q_unreg = down(dq, want_yq.size());
      const Vec k_unreg = down_f16(Kc + size_t(ctx) * nkv * hd, want_yk.size());
      expect(std::string("mrope YaRN 3D Q unreg ") + (interleaved ? "interleaved" : "contiguous"), q_unreg, want_yq,
             1e-5);
      expect(std::string("mrope YaRN 3D K unreg ") + (interleaved ? "interleaved" : "contiguous"), k_unreg, want_yk,
             2e-3);

      rope_register(ytheta, rot, ry);
      attn_prep(dqkv, ld, 0, nh * hd, (nh + nkv) * hd, dqn, dkn, 1.f, float(eps), ytheta, rot, nh, nkv, hd, rows, dP,
                kPosPosition, false, dq, KvRef{Kc, Vc, nullptr, nullptr}, 0, 0, nullptr, 0, mr_yarn);
      expect(std::string("mrope YaRN 3D Q table ") + (interleaved ? "interleaved" : "contiguous"),
             down(dq, want_yq.size()), want_yq, 1e-5);
      expect(std::string("mrope YaRN 3D K table ") + (interleaved ? "interleaved" : "contiguous"),
             down_f16(Kc + size_t(ctx) * nkv * hd, want_yk.size()), want_yk, 2e-3);

      // FP8 KV with YaRN 3D MRoPE
      uint8_t *K8 = dev<uint8_t>(size_t(ctx + rows) * nkv * hd), *V8 = dev<uint8_t>(size_t(ctx + rows) * nkv * hd);
      float *Ks = dev<float>(size_t(ctx + rows) * nkv), *Vs = dev<float>(size_t(ctx + rows) * nkv);
      float* dq8 = dev<float>(want_yq.size());
      attn_prep(dqkv, ld, 0, nh * hd, (nh + nkv) * hd, dqn, dkn, 1.f, float(eps), ytheta, rot, nh, nkv, hd, rows, dP,
                kPosPosition, false, dq8, KvRef{K8, V8, Ks, Vs}, 0, 0, nullptr, 0, mr_yarn);
      expect(std::string("mrope YaRN 3D fp8 Q ") + (interleaved ? "interleaved" : "contiguous"),
             down(dq8, want_yq.size()), want_yq, 1e-5);
      std::vector<uint8_t> hK8(size_t(rows) * nkv * hd);
      std::vector<float> hKs(size_t(rows) * nkv);
      CK(cudaMemcpy(hK8.data(), K8 + size_t(ctx) * nkv * hd, hK8.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(hKs.data(), Ks + size_t(ctx) * nkv, hKs.size() * 4, cudaMemcpyDeviceToHost));
      double worst = 0.0;
      for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < nkv; ++j) {
          const double* krow = &want_yk[(size_t(r) * nkv + j) * hd];
          double ka = 0.0;
          for (int d = 0; d < hd; ++d) ka = std::max(ka, std::fabs(krow[d]));
          const double sc = double(hKs[size_t(r) * nkv + j]);
          for (int d = 0; d < hd; ++d) {
            const double got = ops::e4m3_to_double(hK8[(size_t(r) * nkv + j) * hd + d]) * sc;
            worst = std::max(worst, std::fabs(got - krow[d]) / (std::fabs(krow[d]) / 16.0 + ka / 448.0 / 8.0 + 1e-30));
          }
        }
      }
      const bool ok_fp8 = worst <= 1.0;
      std::printf("  %-4s mrope YaRN 3D fp8 K %-6s (error / half step %.3f, limit 1)\n", ok_fp8 ? "ok" : "FAIL",
                  interleaved ? "interleaved" : "contiguous", worst);
      if (!ok_fp8) ++g_fail;
      cudaFree(K8);
      cudaFree(V8);
      cudaFree(Ks);
      cudaFree(Vs);
      cudaFree(dq8);

      // Scalar 1D YaRN with rope_delta
      CK(cudaMemcpy(dP, &phost, sizeof(phost), cudaMemcpyHostToDevice));
      MRoPE mr_yscalar{{sec[0], sec[1], sec[2]}, interleaved, nullptr, ry};
      attn_prep(dqkv, ld, 0, nh * hd, (nh + nkv) * hd, dqn, dkn, 1.f, float(eps), ytheta, rot, nh, nkv, hd, rows, dP,
                kPosPosition, false, dq, KvRef{Kc, Vc, nullptr, nullptr}, 0, 0, nullptr, 0, mr_yscalar);
      expect(std::string("mrope YaRN scalar Q ") + (interleaved ? "interleaved" : "contiguous"),
             down(dq, want_yqd.size()), want_yqd, 1e-5);
    }

    cudaFree(dqkv);
    cudaFree(dqn);
    cudaFree(dkn);
    cudaFree(dq);
    cudaFree(Kc);
    cudaFree(Vc);
    cudaFree(dp3);
    cudaFree(dP);
  }
}

}  // namespace flyx::optest
