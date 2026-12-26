// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: the output head and the drafts' pick.
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

// The drafts' two-stage head (draft_pick): the 1-bit copy as the host makes
// it, rough scores against float64 of its weights, candidates scored exactly
// against float64 (draft_score_bf16's fast form, a lane's loads 4096 values a
// pass, giving its generic form's sums at every width), and the picked top k
// equal to the exact top k over the whole vocabulary when the best tokens stand
// out (planted rows) or when every token is a candidate (V <= kDraftCands).  pick false: no pick.
void test_draft_pick(int V, int K, bool plant, bool pick) {
  std::printf("draft_pick (%d x %d%s%s)\n", V, K, plant ? ", planted best rows" : "", pick ? "" : ", rough scores");
  seed("draft_pick", V, K, plant ? 1 : 0);
  Vec w = randv(size_t(V) * K, 0.05);
  const int rows = 5, k = 16;
  Vec x = randv(size_t(rows) * K);
  if (plant)  // for each row, 16 tokens whose weights follow the row's x (including 4 consecutive IDs in one float4)
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < k; ++j) {
        const int n = j < 4 ? (r * 976 + 8 + j) % V : (r * 977 + j * 131 + 7) % V;
        for (int q = 0; q < K; ++q) w[size_t(n) * K + q] = (0.2 + 0.01 * j) * x[size_t(r) * K + q] / 3.0;
      }
  std::vector<uint16_t> wb(w.size());
  for (size_t i = 0; i < w.size(); ++i) wb[i] = to_bf16(w[i]), w[i] = from_bf16(wb[i]);
  bf16* dw = dev<bf16>(wb.size());
  CK(cuda_copy(dw, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
  SignHead h;
  const size_t tiled = size_t(V + 255) / 256 * 256;
  h.bits = dev<uint32_t>(tiled * K / 32);
  h.scales = dev<bf16>(tiled * K / 64);
  make_sign_head(dw, V, K, &h, 0);
  std::vector<uint32_t> bits(tiled * K / 32);
  std::vector<uint16_t> sc(tiled * K / 64);
  CK(cudaDeviceSynchronize());
  CK(cuda_copy(bits.data(), h.bits, bits.size() * 4, cudaMemcpyDeviceToHost));
  CK(cuda_copy(sc.data(), h.scales, sc.size() * 2, cudaMemcpyDeviceToHost));
  bool same = true;
  std::vector<double> wq(w.size());
  for (int n = 0; n < V; ++n)
    for (int g = 0; g < K / 64; ++g) {
      float s = 0.f;
      for (int j = 0; j < 64; ++j) s += std::fabs(float(w[size_t(n) * K + 64 * g + j]));
      const uint16_t sb = to_bf16(s / 64);
      same = same && sb == sc[sign_scale_at(n, g, K)];
      for (int j = 0; j < 64; ++j) {
        const size_t i = size_t(n) * K + 64 * g + j;
        const bool pos = (wb[i] >> 15) == 0;
        const int k = 64 * g + j;
        same = same && pos == bool((bits[sign_word_at(n, k / 32, K)] >> (k % 32)) & 1);
        wq[i] = (pos ? 1.0 : -1.0) * from_bf16(sb);
      }
    }
  std::printf("  %-4s %-48s\n", same ? "ok" : "FAIL", "signs and scales as the host makes them");
  if (!same) ++g_fail;
  float *dx = up(x), *rough = dev<float>(size_t(rows) * std::max(V, kDraftPickFloats));
  gemm_sign_rough(dx, K, h, V, K, rough, V, rows, TL);
  Vec want(size_t(rows) * V);
  for (int r = 0; r < rows; ++r)
    for (int n = 0; n < V; ++n) {
      double a = 0;
      for (int q = 0; q < K; ++q) a += from_bf16(to_bf16(x[size_t(r) * K + q])) * wq[size_t(n) * K + q];
      want[size_t(r) * V + n] = a;
    }
  expect("rough scores, 5 rows (bf16 activations, tensor cores)", down(rough, want.size()), want, 1e-4);
  {  // 2 to 8 rows (the head's columns as the tensor cores' 16 rows): each row the bits the 9-16-row kernel gives it
    const int big = 12;
    const Vec xb = randv(size_t(big) * K);
    float *dxb = up(xb), *yb = dev<float>(size_t(big) * V), *ys = dev<float>(size_t(big) * V);
    gemm_sign_rough(dxb, K, h, V, K, yb, V, big, TL);
    bool bits_same = true;
    for (int r : {2, 7, 8}) {
      gemm_sign_rough(dxb, K, h, V, K, ys, V, r, TL);
      std::vector<uint32_t> a(size_t(r) * V), b(size_t(r) * V);
      CK(cuda_copy(a.data(), ys, a.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(b.data(), yb, b.size() * 4, cudaMemcpyDeviceToHost));
      bits_same = bits_same && a == b;
    }
    std::printf("  %-4s %-48s\n", bits_same ? "ok" : "FAIL", "rough scores of 2, 7, 8 rows: the 12-row kernel's bits");
    g_fail += !bits_same;
    for (float* p : {dxb, yb, ys}) CK(cudaFree(p));
  }
  {  // one row: float32 activations on CUDA cores (sums from 4-value tables), and multi-row exact_1row bit identity
    Vec want1(V);
    for (int n = 0; n < V; ++n) {
      double a = 0;
      for (int q = 0; q < K; ++q) a += x[q] * wq[size_t(n) * K + q];
      want1[n] = a;
    }
    gemm_sign_rough(dx, K, h, V, K, rough, V, 1, TL);
    expect("rough scores, 1 row (float32 activations)", down(rough, V), want1, 1e-4);

    // Multi-row exact_1row (2, 3, 4, 5 rows) must produce the exact bits of running rows == 1 on each row.
    std::vector<uint32_t> ref_bits(size_t(rows) * V), got_bits(size_t(rows) * V);
    for (int r = 0; r < rows; ++r) {
      gemm_sign_rough(dx + size_t(r) * K, K, h, V, K, rough, V, 1, TL);
      CK(cuda_copy(ref_bits.data() + size_t(r) * V, rough, size_t(V) * 4, cudaMemcpyDeviceToHost));
    }
    bool exact_same = true;
    for (int mr : {2, 3, 4, rows}) {
      gemm_sign_rough(dx, K, h, V, K, rough, V, mr, TL, true);
      CK(cuda_copy(got_bits.data(), rough, size_t(mr) * V * 4, cudaMemcpyDeviceToHost));
      exact_same = exact_same && std::equal(got_bits.begin(), got_bits.begin() + size_t(mr) * V, ref_bits.begin());
    }
    std::printf("  %-4s %-48s\n", exact_same ? "ok" : "FAIL", "rough scores, exact_1row (2..5 rows): 1-row bits");
    g_fail += !exact_same;

    // gemm_sign_rough_rows: a launch of one row gives it the bits it has among the five (bf16 activations, tensor
    // cores), which are not those of gemm_sign_rough's launch of one row.
    std::vector<uint32_t> many(size_t(rows) * V), alone(V);
    gemm_sign_rough(dx, K, h, V, K, rough, V, rows, TL);
    CK(cuda_copy(many.data(), rough, many.size() * 4, cudaMemcpyDeviceToHost));
    bool one_same = true;
    for (int r = 0; r < rows; ++r) {
      gemm_sign_rough_rows(dx + size_t(r) * K, K, h, V, K, rough, V, 1, TL);
      CK(cuda_copy(alone.data(), rough, alone.size() * 4, cudaMemcpyDeviceToHost));
      one_same = one_same && std::equal(alone.begin(), alone.end(), many.begin() + size_t(r) * V);
    }
    one_same = one_same && !std::equal(alone.begin(), alone.end(), ref_bits.begin() + size_t(rows - 1) * V);
    std::printf("  %-4s %-48s\n", one_same ? "ok" : "FAIL", "gemm_sign_rough_rows, one row: its bits among 5 rows");
    g_fail += !one_same;
  }
  {  // candidates scored exactly (draft_score_bf16), rows of up to kDraftCandCap of them laid out as a pick leaves
     // them: the fast form (overwriting, k_draft_score) against float64, and its sums as the generic form
     // (k_draft_score_gen, accumulating onto zeros) gives them, at every width
    const int ld = std::max(V, kDraftPickFloats), cands = std::min(V, kDraftCandCap);
    std::vector<float> laid(size_t(rows) * ld, 0.f);
    for (int r = 0; r < rows; ++r) {
      int* ci = reinterpret_cast<int*>(laid.data() + size_t(r) * ld);
      for (int c = 0; c < cands; ++c) ci[c] = int((size_t(c) * 7919 + size_t(r) * 131) % size_t(V));
      ci[2 * kDraftCandCap] = cands - r;  // each row a candidate fewer than the row before
    }
    float* dl = dev<float>(laid.size());
    std::vector<float> fast_v(laid.size()), gen_v(laid.size());
    for (bool accumulate : {false, true}) {
      CK(cuda_copy(dl, laid.data(), laid.size() * 4, cudaMemcpyHostToDevice));
      draft_score_bf16(dx, K, dw, nullptr, K, rows, dl, ld, accumulate, 0.f, 0, kDraftCandCap, &TL);
      CK(cudaDeviceSynchronize());
      CK(cuda_copy((accumulate ? gen_v : fast_v).data(), dl, laid.size() * 4, cudaMemcpyDeviceToHost));
    }
    bool sums_same = true;
    Vec got_v, want_v;
    for (int r = 0; r < rows; ++r) {
      const size_t at = size_t(r) * ld;
      const int* ci = reinterpret_cast<const int*>(laid.data() + at);
      for (int c = 0; c < cands - r; ++c) {
        const float f = fast_v[at + kDraftCandCap + c], g = gen_v[at + kDraftCandCap + c];
        sums_same = sums_same && f == g;
        double a = 0;
        for (int q = 0; q < K; ++q) a += double(float(x[size_t(r) * K + q])) * w[size_t(ci[c]) * K + q];
        got_v.push_back(f);
        want_v.push_back(a);
      }
    }
    expect("candidates scored exactly (draft_score_bf16)", got_v, want_v, 1e-5);
    std::printf("  %-4s %-48s\n", sums_same ? "ok" : "FAIL", "draft_score_bf16: the generic form's sums");
    g_fail += !sums_same;
    CK(cudaFree(dl));
  }
  if (!pick) return;
  int* di = dev<int>(size_t(rows) * k);
  float* dv = dev<float>(size_t(rows) * k);
  float* dp = dev<float>(size_t(rows));
  float* dm = dev<float>(size_t(rows));
  draft_pick(dx, K, h, dw, V, K, rows, k, di, dv, rough, TL, false, dp, dm);
  std::vector<int> gi(size_t(rows) * k);
  CK(cuda_copy(gi.data(), di, gi.size() * 4, cudaMemcpyDeviceToHost));
  const Vec gv = down(dv, size_t(rows) * k);
  const Vec gp = down(dp, size_t(rows));
  const Vec gm = down(dm, size_t(rows));
  {  // Partitioned select (with Scratch::q8) must match single-block k_draft_select (no q8) bit-for-bit: a scanner a
     // thread of 2 loads in flight (TL's, the pick above), and 4 threads a scanner, each up to 16 (select_loads16),
     // whose pool (the scratch's keys and indices between the two kernels) is the one-thread scanners' byte for byte.
    const bool partitioned = V >= 16384 && TL.scratch->q8 && TL.scratch->q8_round_cap >= rows * kSelectPoolRowBytes;
    const size_t pool_bytes = partitioned ? rows * kSelectPoolRowBytes : 0;
    std::vector<uint8_t> pool(pool_bytes), pool16(pool_bytes);
    if (partitioned) CK(cuda_copy(pool.data(), TL.scratch->q8, pool_bytes, cudaMemcpyDeviceToHost));
    Scratch no_q8 = *TL.scratch;
    no_q8.q8 = nullptr;
    no_q8.q8_round_cap = 0;
    Launch no_sc = TL;
    no_sc.scratch = &no_q8;
    KernelOptions loads16 = *TL.opt;
    loads16.select_loads16 = true;
    Launch L16 = TL;
    L16.opt = &loads16;
    int* di2 = dev<int>(size_t(rows) * k);
    float* dv2 = dev<float>(size_t(rows) * k);
    draft_pick(dx, K, h, dw, V, K, rows, k, di2, dv2, rough, no_sc, false);
    std::vector<int> gi2(size_t(rows) * k);
    CK(cuda_copy(gi2.data(), di2, gi2.size() * 4, cudaMemcpyDeviceToHost));
    const Vec gv2 = down(dv2, size_t(rows) * k);
    const bool sel_same = gi == gi2 && gv2 == gv;
    std::printf("  %-4s %-48s\n", sel_same ? "ok" : "FAIL", "partitioned draft_select matches single-block bit-for-bit");
    g_fail += !sel_same;
    draft_pick(dx, K, h, dw, V, K, rows, k, di2, dv2, rough, L16, false);
    std::vector<int> gi16(size_t(rows) * k);
    CK(cuda_copy(gi16.data(), di2, gi16.size() * 4, cudaMemcpyDeviceToHost));
    if (partitioned) CK(cuda_copy(pool16.data(), TL.scratch->q8, pool_bytes, cudaMemcpyDeviceToHost));
    const bool sel16_same = gi16 == gi2 && down(dv2, size_t(rows) * k) == gv2 && pool16 == pool;
    std::printf("  %-4s %-48s\n", sel16_same ? "ok" : "FAIL",
                partitioned ? "4 threads a scanner (select_loads16): the same pool" : "select_loads16: the same picks");
    g_fail += !sel16_same;
    CK(cudaFree(di2));
    CK(cudaFree(dv2));
  }
  bool order = true, prob_ok = true;
  Vec wantv(size_t(rows) * k);
  Vec wantm(static_cast<size_t>(rows)), wantp(static_cast<size_t>(rows));
  for (int r = 0; r < rows; ++r) {
    std::vector<std::pair<double, int>> ex(V);
    for (int n = 0; n < V; ++n) {
      double a = 0;
      for (int q = 0; q < K; ++q) a += x[size_t(r) * K + q] * w[size_t(n) * K + q];
      ex[n] = {-a, n};
    }
    std::partial_sort(ex.begin(), ex.begin() + k, ex.end());
    for (int j = 0; j < k; ++j) {
      order = order && gi[size_t(r) * k + j] == ex[j].second;
      wantv[size_t(r) * k + j] = -ex[j].first;
    }
    wantm[size_t(r)] = (-ex[0].first) - (-ex[1].first);
    double z = 0;
    for (int n = 0; n < V; ++n) z += std::exp((-ex[n].first) - (-ex[0].first));
    wantp[size_t(r)] = 1.0 / z;
    prob_ok = prob_ok && gp[size_t(r)] > 0.0 && gp[size_t(r)] <= 1.0 + 1e-6 &&
              gp[size_t(r)] >= wantp[size_t(r)] - 1e-4;
  }
  std::printf("  %-4s %-48s\n", order ? "ok" : "FAIL", "the exact top 16 over the whole vocabulary, in order");
  if (!order) ++g_fail;
  expect("their exact logits", gv, wantv, 1e-5);
  expect("top-1 / top-2 margin", gm, wantm, 1e-4);
  if (V <= kDraftCandCap) expect("truncated softmax p_max (all rows scored)", gp, wantp, 1e-5);
  else {
    std::printf("  %-4s %-48s\n", prob_ok ? "ok" : "FAIL", "truncated softmax p_max bounds");
    g_fail += !prob_ok;
  }

  if (V >= 2 * 2048 + 1) {  // a wide pick (a DSpark walk's): 1024 candidates scored exactly, in order
    const int kw = 1024;
    int* wi = dev<int>(size_t(rows) * kw);
    float* wv = dev<float>(size_t(rows) * kw);
    draft_pick(dx, K, h, dw, V, K, rows, kw, wi, wv, rough, TL, false);
    std::vector<int> gwi(size_t(rows) * kw);
    CK(cuda_copy(gwi.data(), wi, gwi.size() * 4, cudaMemcpyDeviceToHost));
    // The pick of kDraftCands from the same rough scores: its 256 best, every one among the wide pick's (the wide
    // pick's pool is the same; it keeps more of it).
    int* si = dev<int>(size_t(rows) * 256);
    draft_pick(dx, K, h, dw, V, K, rows, 256, si, nullptr, rough, TL);
    std::vector<int> small(size_t(rows) * 256);
    CK(cuda_copy(small.data(), si, small.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaFree(si));
    const Vec gwv = down(wv, size_t(rows) * kw);
    Vec exact(size_t(rows) * kw);
    bool sorted = true, top = true;
    int hit = 0;
    for (int r = 0; r < rows; ++r) {
      std::vector<std::pair<double, int>> ex(V);
      for (int n = 0; n < V; ++n) {
        double a = 0;
        for (int q = 0; q < K; ++q) a += x[size_t(r) * K + q] * w[size_t(n) * K + q];
        ex[n] = {-a, n};
      }
      std::vector<double> by_id(V);
      for (const auto& [na, n] : ex) by_id[size_t(n)] = -na;
      std::partial_sort(ex.begin(), ex.begin() + k, ex.end());
      const int* g = gwi.data() + size_t(r) * kw;
      for (int j = 0; j < kw; ++j) {
        exact[size_t(r) * kw + j] = by_id[size_t(g[j])];
        if (j > 0) {
          const double a = gwv[size_t(r) * kw + j - 1], b = gwv[size_t(r) * kw + j];
          sorted = sorted && (a > b || (a == b && g[j - 1] < g[j]));
        }
      }
      for (int j = 0; j < k; ++j) top = top && g[j] == ex[size_t(j)].second;
      std::vector<int> mine(g, g + kw);
      std::sort(mine.begin(), mine.end());
      for (int j = 0; j < 256; ++j) hit += std::binary_search(mine.begin(), mine.end(), small[size_t(r) * 256 + j]);
    }
    std::printf("  %-4s %-48s\n", sorted && top ? "ok" : "FAIL", "wide pick: 1024 in order, the exact top 16 first");
    g_fail += !(sorted && top);
    expect("wide pick: their exact logits", gwv, exact, 1e-5);
    const bool superset = hit == 256 * rows;
    std::printf("  %-4s wide pick: the 256 a kDraftCands pick keeps among them (%d of %d)\n", superset ? "ok" : "FAIL",
                hit, 256 * rows);
    g_fail += !superset;
    CK(cudaFree(wi));
    CK(cudaFree(wv));
  }

  // Shared additive/softcap two-stage candidate-head primitives: gemm_sign_rough_add, draft_score_bf16 (accum),
  // draft_combine_cands, and draft_pick_topk (run once on the small test case).
  if (V <= kDraftCandCap) {
    auto up_raw = [](const std::vector<float>& v) {
      float* p = dev<float>(v.size());
      CK(cuda_copy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
      return p;
    };
    auto down_raw = [](const float* p, size_t n) {
      CK(cudaDeviceSynchronize());
      std::vector<float> v(n);
      CK(cuda_copy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
      return v;
    };
    auto softcap_ref = [](double z, double cap) { return cap > 0.0 ? cap * std::tanh(z / cap) : z; };
    auto test_score = [&](int Rk_c, bool accum, bool with_bias, float cap_c, const char* tag) {
      constexpr int Vc = 1024, C = 173;
      std::vector<int> c_ids(C);
      for (int c = 0; c < C; ++c) c_ids[c] = (c * 5 + 3) % Vc;
      Vec c_base = randv(C, 2.0), mk_c = randv(Rk_c, 0.8);
      Vec w2_c = randv(size_t(Vc) * Rk_c, 0.2), w2b_c = randv(Vc, 0.3);
      Vec w2_q(size_t(Vc) * Rk_c);
      for (size_t i = 0; i < w2_c.size(); ++i) w2_q[i] = from_bf16(to_bf16(w2_c[i]));
      std::vector<float> h_row(kDraftPickFloats, 0.f);
      int* h_ci = reinterpret_cast<int*>(h_row.data());
      for (int c = 0; c < C; ++c) {
        h_ci[c] = c_ids[c];
        h_row[kDraftCandCap + c] = float(c_base[c]);
      }
      h_ci[2 * kDraftCandCap] = C;
      float* d_row = up_raw(h_row);
      float* d_mk = up(mk_c);
      bf16* d_w2 = up_bf16(w2_c);
      float* d_w2b = with_bias ? up(w2b_c) : nullptr;
      draft_score_bf16(d_mk, Rk_c, d_w2, d_w2b, Rk_c, 1, d_row, kDraftPickFloats, accum, cap_c, 0);
      auto got_row = down_raw(d_row, kDraftPickFloats);
      Vec got_v(C), want_v(C);
      for (int c = 0; c < C; ++c) {
        const int vid = c_ids[c];
        double dot = 0.0;
        for (int q = 0; q < Rk_c; ++q) dot += w2_q[size_t(vid) * Rk_c + q] * double(float(mk_c[q]));
        const double z = (accum ? double(float(c_base[c])) : 0.0) + dot + (with_bias ? double(float(w2b_c[vid])) : 0.0);
        got_v[c] = got_row[kDraftCandCap + c];
        want_v[c] = softcap_ref(z, cap_c);
      }
      expect(tag, got_v, want_v, 3e-5);
      CK(cudaFree(d_row));
      CK(cudaFree(d_mk));
      CK(cudaFree(d_w2));
      if (d_w2b) CK(cudaFree(d_w2b));
    };
    test_score(256, true, true, 30.f, "draft_score_bf16 (K=256 accum + bias + cap)");
    test_score(36, true, false, 0.f, "draft_score_bf16 (K=36 scalar accum)");
    test_score(36, false, false, 0.f, "draft_score_bf16 (K=36 scalar overwrite)");

    {  // Multi-row draft_combine_cands (rows=3, with add+bias+cap and add=nullptr softcap-only).
      constexpr int Vc = 512, C = 64, R_c = 3;
      std::vector<float> h_rows(size_t(R_c) * kDraftPickFloats, 0.f);
      Vec c_base = randv(size_t(R_c) * C, 1.5), c_add = randv(size_t(R_c) * C, 1.0), w2b_c = randv(Vc, 0.25);
      for (int r = 0; r < R_c; ++r) {
        float* hr = h_rows.data() + size_t(r) * kDraftPickFloats;
        int* h_ci = reinterpret_cast<int*>(hr);
        for (int c = 0; c < C; ++c) {
          h_ci[c] = (r * 37 + c * 5 + 3) % Vc;
          hr[kDraftCandCap + c] = float(c_base[size_t(r) * C + c]);
        }
        h_ci[2 * kDraftCandCap] = C;
      }
      float* d_rows = up_raw(h_rows);
      float* d_add = up(c_add);
      float* d_w2b = up(w2b_c);
      draft_combine_cands(d_add, C, d_w2b, 20.f, R_c, d_rows, kDraftPickFloats, 0);
      auto got_m = down_raw(d_rows, h_rows.size());
      Vec got_v(size_t(R_c) * C), want_v(size_t(R_c) * C);
      for (int r = 0; r < R_c; ++r) {
        const float* gr = got_m.data() + size_t(r) * kDraftPickFloats;
        const int* g_ci = reinterpret_cast<const int*>(gr);
        for (int c = 0; c < C; ++c) {
          got_v[size_t(r) * C + c] = gr[kDraftCandCap + c];
          want_v[size_t(r) * C + c] = softcap_ref(
              double(float(c_base[size_t(r) * C + c])) + double(float(c_add[size_t(r) * C + c])) +
                  double(float(w2b_c[g_ci[c]])),
              20.0);
        }
      }
      expect("draft_combine_cands (rows=3 + bias + cap)", got_v, want_v, 2e-6);

      // Softcap-only mode (add == nullptr, bias == nullptr).
      CK(cuda_copy(d_rows, h_rows.data(), h_rows.size() * sizeof(float), cudaMemcpyHostToDevice));
      draft_combine_cands(nullptr, 0, nullptr, 15.f, R_c, d_rows, kDraftPickFloats, 0);
      auto got_sc = down_raw(d_rows, h_rows.size());
      for (int r = 0; r < R_c; ++r) {
        const float* gr = got_sc.data() + size_t(r) * kDraftPickFloats;
        for (int c = 0; c < C; ++c) {
          got_v[size_t(r) * C + c] = gr[kDraftCandCap + c];
          want_v[size_t(r) * C + c] = softcap_ref(double(float(c_base[size_t(r) * C + c])), 15.0);
        }
      }
      expect("draft_combine_cands (rows=3 softcap-only)", got_v, want_v, 2e-6);
      CK(cudaFree(d_rows));
      CK(cudaFree(d_add));
      CK(cudaFree(d_w2b));
    }

    {  // draft_combine_cands + draft_pick_topk (argmax, tie-break, prob, margin).
      constexpr int Vc = 512, C = 97;
      std::vector<int> c_ids(C);
      for (int c = 0; c < C; ++c) c_ids[c] = (c * 3 + 7) % Vc;
      Vec c_base = randv(C, 1.5), c_add = randv(C, 1.0), w2b_c = randv(Vc, 0.25);
      std::vector<float> h_row(kDraftPickFloats, 0.f);
      int* h_ci = reinterpret_cast<int*>(h_row.data());
      for (int c = 0; c < C; ++c) {
        h_ci[c] = c_ids[c];
        h_row[kDraftCandCap + c] = float(c_base[c]);
      }
      h_ci[2 * kDraftCandCap] = C;
      float* d_row = up_raw(h_row);
      float* d_add = up(c_add);
      float* d_w2b = up(w2b_c);
      draft_combine_cands(d_add, 0, d_w2b, 25.f, 1, d_row, kDraftPickFloats, 0);
      auto got_row = down_raw(d_row, kDraftPickFloats);
      Vec got_v(C), want_v(C);
      for (int c = 0; c < C; ++c) {
        const int vid = c_ids[c];
        got_v[c] = got_row[kDraftCandCap + c];
        want_v[c] = softcap_ref(double(float(c_base[c])) + double(float(c_add[c])) + double(float(w2b_c[vid])), 25.0);
      }
      expect("draft_combine_cands (bias + softcap)", got_v, want_v, 2e-6);

      int best_c = -1, best_id = INT_MAX;
      double m1 = -1e30, m2 = -1e30;
      for (int c = 0; c < C; ++c) {
        if (got_v[c] > m1 || (got_v[c] == m1 && c_ids[c] < best_id)) m1 = got_v[c], best_id = c_ids[c], best_c = c;
      }
      double zsum = 0.0;
      for (int c = 0; c < C; ++c) {
        zsum += std::exp(got_v[c] - m1);
        if (c != best_c && got_v[c] > m2) m2 = got_v[c];
      }
      int* d_idx = dev<int>(1);
      float* d_p = dev<float>(1);
      float* d_m = dev<float>(1);
      draft_pick_topk(d_row, kDraftPickFloats, 1, 1, d_idx, nullptr, 0, d_p, d_m);
      int got_id = -1;
      CK(cudaDeviceSynchronize());
      CK(cuda_copy(&got_id, d_idx, 4, cudaMemcpyDeviceToHost));
      const Vec gp1 = down(d_p, 1), gm1 = down(d_m, 1);

      // Tie-break: lower vocab id wins and margin == 0.
      std::vector<float> t_row = got_row;
      int* t_ci = reinterpret_cast<int*>(t_row.data());
      t_ci[5] = 400;
      t_ci[12] = 120;
      t_row[kDraftCandCap + 5] = 50.f;
      t_row[kDraftCandCap + 12] = 50.f;
      CK(cuda_copy(d_row, t_row.data(), t_row.size() * sizeof(float), cudaMemcpyHostToDevice));
      draft_pick_topk(d_row, kDraftPickFloats, 1, 1, d_idx, nullptr, 0, d_p, d_m);
      int tb_id = -1;
      CK(cudaDeviceSynchronize());
      CK(cuda_copy(&tb_id, d_idx, 4, cudaMemcpyDeviceToHost));
      const Vec tb_m = down(d_m, 1);
      const bool ok_pk = got_id == best_id && std::abs(gp1[0] - 1.0 / zsum) < 1e-5 &&
                         std::abs(gm1[0] - (m1 - m2)) < 1e-5 && tb_id == 120 && tb_m[0] == 0.0;
      std::printf("  %-4s %-48s\n", ok_pk ? "ok" : "FAIL", "draft_pick_topk (argmax/prob/margin/tie)");
      g_fail += !ok_pk;

      // Coupled Gumbel-Max sampling (G->temperature > 0): draft_pick_topk matches sample_rows bit-for-bit on the
      // same candidate set (with T == 0 leaving greedy unchanged), across top_k, top_p, seeds, and pos_add.
      constexpr int Vs = 97;
      std::vector<float> s_row(kDraftPickFloats, 0.f);
      std::vector<float> s_dense(Vs, -1e30f);
      int* s_ci = reinterpret_cast<int*>(s_row.data());
      for (int c = 0; c < Vs; ++c) {
        s_ci[c] = c;
        s_row[kDraftCandCap + c] = float(got_v[c]);
        s_dense[c] = float(got_v[c]);
      }
      s_ci[2 * kDraftCandCap] = Vs;
      float* d_srow = up_raw(s_row);
      float* d_sdense = up_raw(s_dense);
      float* d_cz = dev<float>(Vs);
      int* d_ci = dev<int>(Vs);
      int* d_ref_tok = dev<int>(1);
      DevParams hPs{};
      hPs.position = 137;
      DevParams* d_Ps = dev<DevParams>(1);
      CK(cuda_copy(d_Ps, &hPs, sizeof(hPs), cudaMemcpyHostToDevice));
      DevGen* d_Gs = dev<DevGen>(1);
      bool ok_sample = true;
      for (int tc = 0; tc < 4; ++tc) {
        DevGen hGs{};
        hGs.temperature = tc == 0 ? 0.f : (tc == 1 ? 0.7f : (tc == 2 ? 1.0f : 1.3f));
        hGs.top_k = tc == 2 ? 20 : 0;
        hGs.top_p = tc == 3 ? 0.85f : (tc == 1 ? 0.95f : 1.0f);
        hGs.seed = 42ULL + uint64_t(tc) * 997ULL;
        const int pos_add = 1 + tc;
        CK(cuda_copy(d_Gs, &hGs, sizeof(hGs), cudaMemcpyHostToDevice));
        CK(cuda_copy(d_srow, s_row.data(), s_row.size() * sizeof(float), cudaMemcpyHostToDevice));
        draft_pick_topk(d_srow, kDraftPickFloats, 1, 1, d_idx, nullptr, 0, d_p, d_m, d_Ps, pos_add, d_Gs);
        int got_tok = -1, ref_tok = -2;
        if (hGs.temperature > 0.f) {
          sample_rows(d_sdense, Vs, Vs, 1, d_Ps, pos_add, d_Gs, nullptr, d_cz, d_ci, d_ref_tok, 0);
          CK(cudaDeviceSynchronize());
          CK(cuda_copy(&ref_tok, d_ref_tok, 4, cudaMemcpyDeviceToHost));
        } else {
          ref_tok = best_c;  // cand_i[c] == c, so dense argmax equals best_c
        }
        CK(cudaDeviceSynchronize());
        CK(cuda_copy(&got_tok, d_idx, 4, cudaMemcpyDeviceToHost));
        const Vec sp = down(d_p, 1), sm = down(d_m, 1);
        ok_sample = ok_sample && got_tok == ref_tok && sp[0] > 0.0 && sp[0] <= 1.0 + 1e-6 && sm[0] >= 0.0;
      }
      std::printf("  %-4s %-48s\n", ok_sample ? "ok" : "FAIL",
                  "draft_pick_topk coupled Gumbel-Max == sample_rows");
      g_fail += !ok_sample;
      CK(cudaFree(d_srow));
      CK(cudaFree(d_sdense));
      CK(cudaFree(d_cz));
      CK(cudaFree(d_ci));
      CK(cudaFree(d_ref_tok));
      CK(cudaFree(d_Ps));
      CK(cudaFree(d_Gs));
      CK(cudaFree(d_row));
      CK(cudaFree(d_add));
      CK(cudaFree(d_w2b));
      CK(cudaFree(d_idx));
      CK(cudaFree(d_p));
      CK(cudaFree(d_m));
    }

    auto test_sign_add = [&](int K_s, bool with_bias, const char* tag) {
      constexpr int Ns = 777;
      Vec W_s = randv(size_t(Ns) * K_s, 0.4), x_s = randv(K_s, 0.9);
      Vec init_y = randv(Ns, 2.0), b_s = randv(Ns, 0.5);
      bf16* d_W = up_bf16(W_s);
      float* d_x = up(x_s);
      float* d_y = up(init_y);
      float* d_b = with_bias ? up(b_s) : nullptr;
      const size_t tiled = size_t(Ns + 255) / 256 * 256;
      SignHead sh{dev<uint32_t>(tiled * size_t(K_s) / 32), dev<bf16>(tiled * size_t(K_s) / 64)};
      make_sign_head(d_W, Ns, K_s, &sh, 0);
      gemm_sign_rough_add(d_x, K_s, sh, d_b, Ns, K_s, d_y, Ns, 1, TL);
      Vec got = down(d_y, Ns);
      float* d_ref = dev<float>(Ns);
      gemm_sign_rough(d_x, K_s, sh, Ns, K_s, d_ref, Ns, 1, TL);
      Vec ref_rough = down(d_ref, Ns), want(Ns);
      for (int n = 0; n < Ns; ++n)
        want[n] = double(float(init_y[n])) + ref_rough[n] + (with_bias ? double(float(b_s[n])) : 0.0);
      expect(tag, got, want, 2e-6);
      {  // 2 to 7 rows in a launch (the rows of x and of the scores apart by more than their widths): each row the
         // bits of a launch of its own, the scores past the launch's rows and between them untouched
        constexpr int R = 7;
        const int ldx = K_s + 32, ldy = Ns + 5;
        const Vec xr = randv(size_t(R) * ldx, 0.9);
        const std::vector<float> init = as_f32(randv(size_t(R) * ldy, 2.0));
        float *d_xr = up(xr), *d_one = up_raw(init), *d_all = dev<float>(init.size());
        for (int r = 0; r < R; ++r)
          gemm_sign_rough_add(d_xr + size_t(r) * ldx, ldx, sh, d_b, Ns, K_s, d_one + size_t(r) * ldy, ldy, 1, TL);
        CK(cudaDeviceSynchronize());
        std::vector<uint32_t> one(init.size()), all(init.size()), was(init.size());
        CK(cuda_copy(one.data(), d_one, one.size() * 4, cudaMemcpyDeviceToHost));
        std::memcpy(was.data(), init.data(), was.size() * 4);
        bool rows_same = true;
        for (int mr : {2, 3, 4, 5, R}) {
          CK(cuda_copy(d_all, init.data(), init.size() * 4, cudaMemcpyHostToDevice));
          gemm_sign_rough_add(d_xr, ldx, sh, d_b, Ns, K_s, d_all, ldy, mr, TL);
          CK(cudaDeviceSynchronize());
          CK(cuda_copy(all.data(), d_all, all.size() * 4, cudaMemcpyDeviceToHost));
          for (size_t i = 0; i < all.size(); ++i) {
            const bool written = int(i / size_t(ldy)) < mr && int(i % size_t(ldy)) < Ns;
            rows_same = rows_same && all[i] == (written ? one[i] : was[i]);
          }
        }
        std::printf("  %-4s %-48s\n", rows_same ? "ok" : "FAIL",
                    (std::string(tag) + ", 2..7 rows: 1-row bits").c_str());
        g_fail += !rows_same;
        for (float* f : {d_xr, d_one, d_all}) CK(cudaFree(f));
      }
      CK(cudaFree(d_W));
      CK(cudaFree(d_x));
      CK(cudaFree(d_y));
      if (d_b) CK(cudaFree(d_b));
      CK(cudaFree(d_ref));
      CK(cudaFree(sh.bits));
      CK(cudaFree(sh.scales));
    };
    test_sign_add(256, true, "gemm_sign_rough_add (K=256 + bias)");
    test_sign_add(512, false, "gemm_sign_rough_add (K=512 no bias)");
    test_sign_add(1280, true, "gemm_sign_rough_add (K=1280 + bias)");  // several rows cut K into other tables

    {  // draft_pick_topk_seqs: five sequences' rows in a launch, the table's first five (three greedy, two sampled;
       // each its own position, parameters, confidence and margin): every row what draft_pick_topk gives it as a
       // launch's one row, written at the sequence's step and nowhere else; a row past the table's entries refused
      constexpr int S = 5, C = 97, at = 2, pos_add = 3;
      seed("draft_pick_topk_seqs");
      const int ld = kDraftPickFloats + 3;
      std::vector<float> h_rows(size_t(S) * ld, 0.f);
      for (int r = 0; r < S; ++r) {
        float* row = h_rows.data() + size_t(r) * ld;
        int* ci = reinterpret_cast<int*>(row);
        const Vec v = randv(C, 1.5);
        for (int c = 0; c < C; ++c) ci[c] = (c * 5 + 11 * r + 3) % 509, row[kDraftCandCap + c] = float(v[c]);
        ci[2 * kDraftCandCap] = C;
      }
      float* d_all = up_raw(h_rows);
      DSparkSeqs seqs{};
      DevParams* dP[S];
      DevGen* dG[S];
      float *d_prob[S], *d_margin[S];
      for (int r = 0; r < S; ++r) {
        DevParams hp{};
        hp.position = 40 + 13 * r;
        DevGen hg{};
        hg.temperature = r == 1 ? 0.8f : (r == 3 ? 1.2f : 0.f);
        hg.top_p = r == 3 ? 0.9f : 1.f;
        hg.top_k = r == 1 ? 20 : 0;
        hg.seed = 7ULL + 31ULL * uint64_t(r);
        dP[r] = dev<DevParams>(1);
        dG[r] = dev<DevGen>(1);
        CK(cuda_copy(dP[r], &hp, sizeof(hp), cudaMemcpyHostToDevice));
        CK(cuda_copy(dG[r], &hg, sizeof(hg), cudaMemcpyHostToDevice));
        d_prob[r] = dev<float>(4);
        d_margin[r] = dev<float>(4);
        seqs.e[r] = DSparkSeq{dP[r], dG[r], nullptr, nullptr, nullptr, d_prob[r], d_margin[r]};
      }
      int *d_idx = dev<int>(S), *d_idx1 = dev<int>(1);
      float *d_p1 = dev<float>(1), *d_m1 = dev<float>(1);
      draft_pick_topk_seqs(d_all, ld, S, seqs, pos_add, at, d_idx, 0);
      const auto got_idx = down_i(d_idx, S);
      auto bits_of = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return u;
      };
      bool seqs_same = true;
      for (int r = 0; r < S; ++r) {
        float* d_one = up_raw(std::vector<float>(h_rows.begin() + size_t(r) * ld, h_rows.begin() + size_t(r + 1) * ld));
        draft_pick_topk(d_one, ld, 1, 1, d_idx1, nullptr, 0, d_p1, d_m1, dP[r], pos_add, dG[r]);
        const auto i1 = down_i(d_idx1, 1);
        const auto pr = down_raw(d_prob[r], 4), mg = down_raw(d_margin[r], 4);
        const auto p1 = down_raw(d_p1, 1), m1 = down_raw(d_m1, 1);
        seqs_same = seqs_same && got_idx[size_t(r)] == i1[0] && bits_of(pr[at]) == bits_of(p1[0]) &&
                    bits_of(mg[at]) == bits_of(m1[0]) && p1[0] > 0.f && pr[0] == 0.f && pr[1] == 0.f && pr[3] == 0.f &&
                    mg[0] == 0.f && mg[1] == 0.f && mg[3] == 0.f;
        CK(cudaFree(d_one));
      }
      std::printf("  %-4s %-48s\n", seqs_same ? "ok" : "FAIL", "draft_pick_topk_seqs (5 sequences): its own launch");
      g_fail += !seqs_same;
      bool past = false;
      try {
        draft_pick_topk_seqs(d_all, ld, kDraftGroupSeqs + 1, seqs, pos_add, at, d_idx, 0);
      } catch (const std::invalid_argument&) {
        past = true;
      }
      std::printf("  %-4s %-48s\n", past ? "ok" : "FAIL", "draft_pick_topk_seqs: a row past the table refused");
      g_fail += !past;
      for (int r = 0; r < S; ++r) {
        CK(cudaFree(dP[r]));
        CK(cudaFree(dG[r]));
        CK(cudaFree(d_prob[r]));
        CK(cudaFree(d_margin[r]));
      }
      CK(cudaFree(d_all));
      CK(cudaFree(d_idx));
      CK(cudaFree(d_idx1));
      CK(cudaFree(d_p1));
      CK(cudaFree(d_m1));
    }

    {  // draft_select_rows: the rows a launch of draft_select_cands takes at once, by the launch's scratch (a row's
       // pool: 4,096 keys and as many indices), and five rows selected two at a time: each row's candidates and their
       // count those of the five in one launch
      Scratch sc{};
      Launch L = TL;
      L.scratch = &sc;
      bool ok = draft_select_rows(L, 20000, 5) == 5;  // no room in the scratch: one launch
      int8_t q8 = 0;
      sc.q8 = &q8;
      sc.q8_round_cap = 3 * 32768 + 100;
      ok = ok && draft_select_rows(L, 20000, 5) == 3 && draft_select_rows(L, 20000, 2) == 2 &&
           draft_select_rows(L, 20000, 3) == 3 && draft_select_rows(L, 1024, 5) == 5;
      sc.q8_round_cap = 32767;
      ok = ok && draft_select_rows(L, 20000, 5) == 5;
      constexpr int Vs = 20000, Rs = 5;
      seed("draft_select_rows");
      const std::vector<float> scores = as_f32(randv(size_t(Rs) * Vs, 3.0));
      float *d_a = up_raw(scores), *d_b2 = up_raw(scores);
      draft_select_cands(d_a, Vs, Vs, Rs, TL);
      for (int r0 = 0; r0 < Rs; r0 += 2) draft_select_cands(d_b2 + size_t(r0) * Vs, Vs, Vs, std::min(2, Rs - r0), TL);
      const auto ra = down_raw(d_a, scores.size()), rb = down_raw(d_b2, scores.size());
      for (int r = 0; r < Rs; ++r) {
        const int* ia = reinterpret_cast<const int*>(ra.data() + size_t(r) * Vs);
        const int* ib = reinterpret_cast<const int*>(rb.data() + size_t(r) * Vs);
        const int na = ia[2 * kDraftCandCap], nb = ib[2 * kDraftCandCap];
        std::vector<int> ca(ia, ia + std::max(0, std::min(na, kDraftCandCap)));
        std::vector<int> cb(ib, ib + std::max(0, std::min(nb, kDraftCandCap)));
        std::sort(ca.begin(), ca.end());
        std::sort(cb.begin(), cb.end());
        ok = ok && na == nb && na >= kDraftCands && ca == cb;
      }
      std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", "draft_select_rows (the rows a launch; any split's picks)");
      g_fail += !ok;
      CK(cudaFree(d_a));
      CK(cudaFree(d_b2));
    }
    {  // a block drafter's round scratch (RowNeeds::select_q8: FLYX_MAX_ROWS pools): a round's rows at once on the
       // partitioned selector, each row's candidates and count those of the one-block selector (a scratch without
       // the room)
      constexpr int Vs = 151936, Rs = FLYX_MAX_ROWS;
      seed("draft_select_cands round rows");
      Scratch room{}, none{};
      room.q8 = dev<int8_t>(size_t(Rs) * kSelectPoolRowBytes);
      room.q8_round_cap = size_t(Rs) * kSelectPoolRowBytes;
      Launch Lr = TL, Ln = TL;
      Lr.scratch = &room;
      Ln.scratch = &none;
      const std::vector<float> scores = as_f32(randv(size_t(Rs) * Vs, 3.0));
      float *d_r = up_raw(scores), *d_n = up_raw(scores);
      bool ok = draft_select_rows(Lr, Vs, Rs) == Rs;
      draft_select_cands(d_r, Vs, Vs, Rs, Lr);
      draft_select_cands(d_n, Vs, Vs, Rs, Ln);
      const auto ra = down_raw(d_r, scores.size()), rn = down_raw(d_n, scores.size());
      for (int r = 0; r < Rs; ++r) {
        const int* ia = reinterpret_cast<const int*>(ra.data() + size_t(r) * Vs);
        const int* ib = reinterpret_cast<const int*>(rn.data() + size_t(r) * Vs);
        const int na = ia[2 * kDraftCandCap], nb = ib[2 * kDraftCandCap];
        std::vector<int> ca(ia, ia + std::max(0, std::min(na, kDraftCandCap)));
        std::vector<int> cb(ib, ib + std::max(0, std::min(nb, kDraftCandCap)));
        std::sort(ca.begin(), ca.end());
        std::sort(cb.begin(), cb.end());
        ok = ok && na == nb && na >= kDraftCands && ca == cb;
      }
      std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", "draft_select_cands: 16 rows partitioned == one block");
      g_fail += !ok;
      for (void* p : std::initializer_list<void*>{room.q8, d_r, d_n}) CK(cudaFree(p));
    }
    {  // the partitioned selector with a scanner's row over 4 threads, each with up to 16 loads in flight
       // (KernelOptions::select_loads16), and on one of 2, at 1 to FLYX_MAX_ROWS rows: each row's pool (its keys and
       // indices in the scratch) the same bytes, its candidates and count those of the one-block selector; rows of
       // 248,320 scores (Qwen4-35B-A3B's head), and rows whose scan ends in single scores (151,935 of rows 151,936
       // apart) or reads them one at a time (151,935 apart).  Then the same rows with equal scores that a scanner's
       // threads hold at the top of its share (scores a thread's next read apart): six equal, the lowest four its
       // best; a better one after four equal, then the lowest two; +0 and -0 in a share of -inf; two equal in a share
       // of NaN, then none.  Each of those scanners' best are those of a reference: of equal scores the lower index,
       // no NaN and no -inf.
      seed("draft_select_cands loads in flight");
      KernelOptions o2 = *TL.opt, o16 = *TL.opt;
      o2.select_loads16 = false;
      o16.select_loads16 = true;
      const size_t pools = size_t(FLYX_MAX_ROWS) * kSelectPoolRowBytes;
      Scratch room2{}, room16{}, none{};
      room2.q8 = dev<int8_t>(pools);
      room16.q8 = dev<int8_t>(pools);
      room2.q8_round_cap = room16.q8_round_cap = pools;
      Launch L2 = TL, L16 = TL, Ln = TL;
      L2.opt = &o2;
      L2.scratch = &room2;
      L16.opt = &o16;
      L16.scratch = &room16;
      Ln.scratch = &none;
      auto pool_bytes = [](const int8_t* p, int rows) {
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> v(size_t(rows) * kSelectPoolRowBytes);
        CK(cuda_copy(v.data(), p, v.size(), cudaMemcpyDeviceToHost));
        return v;
      };
      auto cands = [](const std::vector<float>& rows, int ld, int r) {  // a row's candidates in order, then the count
        const int* c = reinterpret_cast<const int*>(rows.data() + size_t(r) * ld);
        const int n = c[2 * kDraftCandCap];
        std::vector<int> v(c, c + std::max(0, std::min(n, kDraftCandCap)));
        std::sort(v.begin(), v.end());
        v.push_back(n);
        return v;
      };
      static constexpr int kScanners = 1024, kBest = 4;  // draft_head.cu's scanners, the scores each keeps
      static_assert(kSelectPoolRowBytes == size_t(kScanners) * kBest * (sizeof(uint32_t) + sizeof(int)));
      // A row's scanner of token t: of float4 t / 4 while the row is read in float4s, else of t itself (a scanner's
      // threads take its reads in turn).  The planted scanners of row r are g .. g + 3.
      auto scanner_of = [](int t, int V, int ld) {
        const int V4 = ld % 4 == 0 ? V / 4 : 0;
        return t < 4 * V4 ? (t / 4) % kScanners : (t - 4 * V4) % kScanners;
      };
      auto first_planted = [](int r) { return (37 + 101 * r) % (kScanners - 4); };
      auto plant = [&](float* row, int V, int ld, int r) {
        const int g = first_planted(r);
        const bool in4 = ld % 4 == 0;
        auto at = [&](int s, int k) {  // the scanner's k-th read of the planted ones, each on its next thread
          return in4 ? 4 * (s + k * kScanners) + r % 4 : s + k * kScanners;
        };
        for (int t = 0; t < V; ++t) {
          const int s = scanner_of(t, V, ld);
          if (s == g + 2) row[t] = -INFINITY;
          if (s == g + 3) row[t] = NAN;
        }
        const float equal6[6] = {64.f, 64.f, 64.f, 64.f, 64.f, 64.f}, later[6] = {70.f, 60.f, 60.f, 60.f, 60.f, 65.f};
        const float zeros[5] = {-0.f, 0.f, -0.f, 0.f, 0.f};
        for (int k = 0; k < 6; ++k) row[at(g, k)] = equal6[k], row[at(g + 1, k)] = later[k];
        for (int k = 0; k < 5; ++k) row[at(g + 2, k)] = zeros[k];
        row[at(g + 3, 1)] = row[at(g + 3, 3)] = 5.f;
      };
      auto reference_best = [&](const float* row, int V, int ld, int s) {  // indices, best first (none: INT_MAX)
        std::vector<std::pair<float, int>> held;
        for (int t = 0; t < V; ++t)
          if (scanner_of(t, V, ld) == s && row[t] > -INFINITY) held.push_back({row[t], t});  // NaN: not > -inf
        std::sort(held.begin(), held.end(), [](const auto& a, const auto& b) {
          return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        std::vector<int> best(kBest, INT_MAX);
        for (int i = 0; i < kBest && i < int(held.size()); ++i) best[i] = held[i].second;
        return best;
      };
      bool same_pools = true, same_cands = true, tied_best = true;
      for (const auto& [V, ld] : {std::pair{248320, 248320}, std::pair{151935, 151936}, std::pair{151935, 151935}}) {
        std::vector<float> scores = as_f32(randv(size_t(FLYX_MAX_ROWS) * ld, 3.0));
        for (const bool tied : {false, true}) {
          if (tied)
            for (int r = 0; r < FLYX_MAX_ROWS; ++r) plant(scores.data() + size_t(r) * ld, V, ld, r);
          for (int R = 1; R <= FLYX_MAX_ROWS; ++R) {
            if (tied && R != 1 && R != FLYX_MAX_ROWS) continue;
            const std::vector<float> rows(scores.begin(), scores.begin() + std::ptrdiff_t(R) * ld);
            float *d2 = up_raw(rows), *d16 = up_raw(rows), *dn = up_raw(rows);
            draft_select_cands(d2, ld, V, R, L2);
            const auto pool2 = pool_bytes(room2.q8, R);
            draft_select_cands(d16, ld, V, R, L16);
            const auto pool16 = pool_bytes(room16.q8, R);
            same_pools = same_pools && pool16 == pool2;
            draft_select_cands(dn, ld, V, R, Ln);
            const auto r2 = down_raw(d2, rows.size()), r16 = down_raw(d16, rows.size()), rn = down_raw(dn, rows.size());
            for (int r = 0; r < R; ++r) {
              const auto c2 = cands(r2, ld, r);
              same_cands = same_cands && c2.back() >= kDraftCands && c2 == cands(r16, ld, r) && c2 == cands(rn, ld, r);
              if (!tied) continue;
              // the pools' indices: [R rows of keys][R rows of indices], a row's best i of scanner s at i 1024 + s
              const int* idx = reinterpret_cast<const int*>(pool16.data()) + size_t(R + r) * kScanners * kBest;
              for (int s = first_planted(r); s < first_planted(r) + 4; ++s) {
                const std::vector<int> want = reference_best(rows.data() + size_t(r) * ld, V, ld, s);
                for (int i = 0; i < kBest; ++i) tied_best = tied_best && idx[i * kScanners + s] == want[i];
              }
            }
            for (void* p : std::initializer_list<void*>{d2, d16, dn}) CK(cudaFree(p));
          }
        }
      }
      std::printf("  %-4s %-48s\n", same_pools ? "ok" : "FAIL", "draft_select_cands: pools of 4 threads == of one");
      std::printf("  %-4s %-48s\n", same_cands ? "ok" : "FAIL", "draft_select_cands: their candidates == one block");
      std::printf("  %-4s %-48s\n", tied_best ? "ok" : "FAIL",
                  "draft_select_cands: equal scores over a scanner's threads: the lower index first");
      g_fail += !same_pools;
      g_fail += !same_cands;
      g_fail += !tied_best;
      CK(cudaFree(room2.q8));
      CK(cudaFree(room16.q8));
    }
  }
}

// draft_pick_rough (EAGLE-4's candidate head): rough scores a caller wrote (here the exact logits and noise, as a
// low-rank head's are), their `want` best scored exactly against the bf16 head, their top k in order with the
// truncated softmax's p_max over those candidates; against float64 of the same picks.
void test_draft_pick_rough(int V, int K) {
  std::printf("draft_pick_rough (%d x %d)\n", V, K);
  seed("draft_pick_rough", V, K);
  const int rows = 4, want = 128, k = 4, ld = std::max(V, kDraftPickFloats);
  Vec w = randv(size_t(V) * K, 0.05), x = randv(size_t(rows) * K), noise = randv(size_t(rows) * V, 0.3);
  for (double& v : w) v = from_bf16(to_bf16(v));
  Vec exact(size_t(rows) * V), rough(size_t(rows) * ld, 0.0);
  for (int r = 0; r < rows; ++r)
    for (int n = 0; n < V; ++n) {
      double a = 0;
      for (int q = 0; q < K; ++q) a += x[size_t(r) * K + q] * w[size_t(n) * K + q];
      exact[size_t(r) * V + n] = a;
      rough[size_t(r) * ld + n] = double(float(a + noise[size_t(r) * V + n]));
    }
  bf16* dw = up_bf16(w);
  float *dx = up(x), *drough = up(rough), *dv = dev<float>(size_t(rows) * k), *dp = dev<float>(size_t(rows));
  int* di = dev<int>(size_t(rows) * k);
  draft_pick_rough(dx, K, dw, V, K, rows, want, k, di, dv, drough, TL, dp);
  std::vector<int> gi(size_t(rows) * k);
  CK(cudaDeviceSynchronize());
  CK(cuda_copy(gi.data(), di, gi.size() * 4, cudaMemcpyDeviceToHost));
  bool order = true;
  Vec wantv(size_t(rows) * k), wantp(static_cast<size_t>(rows));
  for (int r = 0; r < rows; ++r) {
    std::vector<std::pair<double, int>> by_rough(V);  // the `want` best rough scores (the lower id on ties)
    for (int n = 0; n < V; ++n) by_rough[size_t(n)] = {-rough[size_t(r) * ld + n], n};
    std::partial_sort(by_rough.begin(), by_rough.begin() + want, by_rough.end());
    std::vector<std::pair<double, int>> cand(want);
    for (int j = 0; j < want; ++j) cand[size_t(j)] = {-exact[size_t(r) * V + by_rough[size_t(j)].second],
                                                      by_rough[size_t(j)].second};
    std::sort(cand.begin(), cand.end());
    double z = 0;
    for (const auto& [na, n] : cand) z += std::exp(-na - (-cand[0].first));
    wantp[size_t(r)] = 1.0 / z;
    for (int j = 0; j < k; ++j) {
      order = order && gi[size_t(r) * k + j] == cand[size_t(j)].second;
      wantv[size_t(r) * k + j] = -cand[size_t(j)].first;
    }
  }
  std::printf("  %-4s %-48s\n", order ? "ok" : "FAIL", "the exact top 4 of the 128 best rough, in order");
  g_fail += !order;
  expect("their exact logits", down(dv, size_t(rows) * k), wantv, 1e-5);
  expect("truncated softmax p_max over the candidates", down(dp, size_t(rows)), wantp, 1e-5);
  for (float* p : {dx, drough, dv, dp}) CK(cudaFree(p));
  CK(cudaFree(di));
  CK(cudaFree(dw));
}

// A head kept as the file's NVFP4 planes (HeadBlock::wn).  The drafts' two-stage head (draft_pick_fp4): embed_fp4's
// rows bit for bit the host's (e2m1 x e4m3 x the row's scale in float64, exact, rounded once to float32), the 1-bit
// copy made from them in two runs of rows against the host's from those values, dots_fp4 bit for bit the host's lane
// order (x read 4 floats at a time and, rows unaligned, one), and with every token a candidate (V <= kDraftCands) the
// exact top 16 over the vocabulary, in order, and their logits against float64.  The target's logits (head_gemm:
// gemm_fp4, a round's rows past 16 gemm_fp4_rows) against float64 of the planes and bf16 inputs, each row the bits it
// has alone for 1..16 rows and a round's 17..40.
void test_draft_pick_fp4() {
  std::printf("draft_pick and the head GEMM on an NVFP4 head\n");
  seed("draft_pick_fp4");
  const int V = 200, K = 512, k = 16;
  const size_t QB = size_t(V) * K / 2, SB = size_t(V) * K / 16;
  std::vector<uint8_t> q(QB), sc(SB);
  for (auto& b : q) b = uint8_t(rng());
  for (auto& b : sc) b = uint8_t(0x28 + rng() % 0x30);  // e4m3 roughly 2^-2 .. 2^4, no NaN
  std::vector<float> rs(V);
  for (auto& r : rs) r = float(0.004 + 0.02 * double(rng() % 1000) / 1000.0);  // a scale a row (GGML's: one gain)
  Vec w64(size_t(V) * K);  // the weights, exact
  std::vector<float> w(size_t(V) * K);
  for (int n = 0; n < V; ++n)
    for (int c = 0; c < K; ++c) {
      const uint8_t byte = q[size_t(n) * (K / 2) + c / 2];
      const size_t i = size_t(n) * K + c;
      w64[i] = ops::e2m1_to_double((c & 1) ? byte >> 4 : byte & 0xF) *
               ops::e4m3_to_double(sc[size_t(n) * (K / 16) + c / 16]) * double(rs[size_t(n)]);
      w[i] = float(w64[i]);
    }
  uint8_t *dq = dev<uint8_t>(QB), *ds = dev<uint8_t>(SB);
  CK(cuda_copy(dq, q.data(), QB, cudaMemcpyHostToDevice));
  CK(cuda_copy(ds, sc.data(), SB, cudaMemcpyHostToDevice));
  float* drs = up(Vec(rs.begin(), rs.end()));

  std::vector<int> ids(V);
  for (int i = 0; i < V; ++i) ids[size_t(i)] = i;
  int* dids = dev<int>(V);
  CK(cuda_copy(dids, ids.data(), sizeof(int) * V, cudaMemcpyHostToDevice));
  float* drows = dev<float>(size_t(V) * K);
  embed_fp4(dids, dq, ds, drs, K, drows, V, 0);
  std::vector<float> wf(size_t(V) * K);
  CK(cudaDeviceSynchronize());
  CK(cuda_copy(wf.data(), drows, sizeof(float) * wf.size(), cudaMemcpyDeviceToHost));
  const bool rows_exact = std::memcmp(wf.data(), w.data(), sizeof(float) * w.size()) == 0;
  std::printf("  %-4s %-48s\n", rows_exact ? "ok" : "FAIL", "embed_fp4: the rows as float32, bit for bit");
  g_fail += !rows_exact;

  SignHead h;
  const size_t tiled = size_t(V + 255) / 256 * 256;
  h.bits = dev<uint32_t>(tiled * K / 32);
  h.scales = dev<bf16>(tiled * K / 64);
  make_sign_head_rows(drows, 0, V / 2, K, &h, 0);
  make_sign_head_rows(drows + size_t(V / 2) * K, V / 2, V - V / 2, K, &h, 0);
  std::vector<uint32_t> bits(tiled * K / 32);
  std::vector<uint16_t> scs(tiled * K / 64);
  CK(cudaDeviceSynchronize());
  CK(cuda_copy(bits.data(), h.bits, bits.size() * 4, cudaMemcpyDeviceToHost));
  CK(cuda_copy(scs.data(), h.scales, scs.size() * 2, cudaMemcpyDeviceToHost));
  bool same = true;
  for (int n = 0; n < V; ++n)
    for (int g = 0; g < K / 64; ++g) {
      float s = 0.f;
      for (int j = 0; j < 64; ++j) s += std::fabs(w[size_t(n) * K + 64 * g + j]);
      same = same && to_bf16(s / 64) == scs[sign_scale_at(n, g, K)];
      for (int j = 0; j < 64; ++j) {
        const int c = 64 * g + j;
        const bool pos = !std::signbit(w[size_t(n) * K + c]);
        same = same && pos == bool((bits[sign_word_at(n, c / 32, K)] >> (c % 32)) & 1);
      }
    }
  std::printf("  %-4s %-48s\n", same ? "ok" : "FAIL", "the 1-bit copy as the host makes it");
  g_fail += !same;

  // Three rows (a DFlash2 block's drafts; an MTP step has one).
  const int rows = 3;
  const Vec x = randv(size_t(rows) * K);
  float* dx = up(x);
  {  // dots_fp4: bit for bit the dots of the rows embed_fp4 gives, lane l the groups of 16 l, l + 32, .. in order,
     // then the warp's tree; rows of fewer dots than the cap (nothing past them written), indices in any order
    const int cap = 24, counts[rows] = {cap, 17, 1};
    const size_t ld = 3 * cap;  // a row: indices [0, cap), dots [cap, 2 cap), its count at 2 cap
    std::vector<int> buf(size_t(rows) * ld, 0);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cap; ++c) buf[size_t(r) * ld + c] = (r * 37 + c * 53 + 11) % V;
      buf[size_t(r) * ld + 2 * cap] = counts[r];
    }
    const int ldu = K + 1;  // rows one float apart from 16 bytes: x read a float at a time
    Vec xu(size_t(rows) * ldu, 0.0);
    for (int r = 0; r < rows; ++r) std::copy_n(x.begin() + size_t(r) * K, K, xu.begin() + size_t(r) * ldu);
    float* dxu = up(xu);
    const std::vector<float> xf(x.begin(), x.end());
    for (const bool aligned : {true, false}) {
      int* dbuf = dev<int>(buf.size());
      CK(cuda_copy(dbuf, buf.data(), sizeof(int) * buf.size(), cudaMemcpyHostToDevice));
      dots_fp4(dq, ds, drs, K, dbuf, dbuf + 2 * cap, reinterpret_cast<float*>(dbuf + cap), ld, cap,
               aligned ? dx : dxu, aligned ? K : ldu, rows, 0);
      std::vector<uint32_t> got(buf.size());
      CK(cuda_copy(got.data(), dbuf, sizeof(int) * got.size(), cudaMemcpyDeviceToHost));
      bool exact = true;
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cap; ++c) {
          float want_bits = 0.f;  // past the count: as it was
          if (c < counts[r]) {
            const float* wr = w.data() + size_t(buf[size_t(r) * ld + c]) * K;
            const float* xr = xf.data() + size_t(r) * K;
            float s[32];
            for (int l = 0; l < 32; ++l) {
              s[l] = 0.f;
              for (int g = l; g < K / 16; g += 32)
                for (int e = 0; e < 16; ++e) s[l] = std::fmaf(wr[16 * g + e], xr[16 * g + e], s[l]);
            }
            for (int o = 16; o > 0; o >>= 1) {
              float t[32];
              for (int l = 0; l < 32; ++l) t[l] = s[l] + s[l ^ o];
              std::copy(t, t + 32, s);
            }
            want_bits = s[0];
          }
          uint32_t want;
          std::memcpy(&want, &want_bits, 4);
          exact = exact && got[size_t(r) * ld + cap + c] == want;
        }
      std::printf("  %-4s %-48s\n", exact ? "ok" : "FAIL",
                  aligned ? "dots_fp4: the rows' dots, bit for bit" : "dots_fp4 on unaligned rows: the same bits");
      g_fail += !exact;
      CK(cudaFree(dbuf));
    }
    CK(cudaFree(dxu));
  }
  float* rough = dev<float>(size_t(rows) * std::max(V, kDraftPickFloats));
  int* di = dev<int>(size_t(rows) * k);
  float* dv = dev<float>(size_t(rows) * k);
  draft_pick_fp4(dx, K, h, dq, ds, drs, V, K, rows, k, di, dv, rough, TL);
  std::vector<int> gi(size_t(rows) * k);
  CK(cuda_copy(gi.data(), di, sizeof(int) * gi.size(), cudaMemcpyDeviceToHost));
  bool order = true;
  Vec want(size_t(rows) * k);
  for (int r = 0; r < rows; ++r) {
    std::vector<std::pair<double, int>> ex(V);
    for (int n = 0; n < V; ++n) {
      double a = 0;
      for (int c = 0; c < K; ++c) a += x[size_t(r) * K + c] * double(w[size_t(n) * K + c]);
      ex[size_t(n)] = {-a, n};
    }
    std::partial_sort(ex.begin(), ex.begin() + k, ex.end());
    for (int j = 0; j < k; ++j) {
      order = order && gi[size_t(r) * k + j] == ex[size_t(j)].second;
      want[size_t(r) * k + j] = -ex[size_t(j)].first;
    }
  }
  std::printf("  %-4s %-48s\n", order ? "ok" : "FAIL", "the exact top 16 over the vocabulary, in order, 3 rows");
  g_fail += !order;
  expect("their exact logits", down(dv, size_t(rows) * k), want, 1e-5);

  // The target's logits from the planes: head_gemm's GEMM for n rows of a round (16 at a time past 16, each the
  // bits of the 1..16-row kernels).
  const int most = 40;
  const Vec xl = randv(size_t(most) * K);
  float* dxl = up(xl);
  float* dy = dev<float>(size_t(most) * V);
  flyx_tensor_view dense{"w", FLYX_DT_F64, 2, {V, K}, w64.data(), w64.size() * sizeof(double)};
  Vec ref(size_t(most) * V);
  ops::linear_a16(xl.data(), most, K, &dense, V, ref.data());  // every NVFP4 GEMM rounds its inputs to bf16
  std::vector<Vec> alone(most);
  for (int r = 0; r < most; ++r) {
    gemm_fp4(dxl + size_t(r) * K, K, dq, ds, drs, V, K, dy, V, 1, false, TL);
    alone[size_t(r)] = down(dy, V);
  }
  for (const int n : {1, 2, 7, 16, 17, 33, 40}) {
    if (n <= 16) gemm_fp4(dxl, K, dq, ds, drs, V, K, dy, V, n, false, TL);
    else gemm_fp4_rows(dxl, K, dq, ds, drs, V, K, dy, V, n, false, TL);
    const Vec got = down(dy, size_t(n) * V);
    expect("head GEMM, " + std::to_string(n) + " rows, against float64", got,
           Vec(ref.begin(), ref.begin() + size_t(n) * V), 2e-5);
    bool invariant = true;
    for (int r = 0; r < n; ++r) {
      const Vec& one = alone[size_t(r)];
      invariant = invariant && std::equal(one.begin(), one.end(), got.begin() + size_t(r) * V);
    }
    std::printf("  %-4s head GEMM, %d rows: each row the bits it has alone\n", invariant ? "ok" : "FAIL", n);
    g_fail += !invariant;
  }
  for (float* p : {drs, drows, dx, rough, dv, dxl, dy}) CK(cudaFree(p));
  for (void* p : std::initializer_list<void*>{dq, ds, dids, di, h.bits, h.scales}) CK(cudaFree(p));
}

// ---- a Q8_0 head held as planes (head_planes.cuh) -----------------------------------------------------------------
namespace {

// A Q8_0 head's file blocks on the device held as planes (BlockMat::planes), as the loader packs them.
BlockMat up_planes(const std::vector<uint8_t>& file, int N, int K) {
  const size_t n = size_t(N) * size_t(K / 32);
  std::vector<uint8_t> payload(n * 32);
  std::vector<uint16_t> scales(n);
  blocks_pack(FLYX_DT_GGML_Q8_0, file.data(), n, payload.data(), scales.data());
  head_planes_pack(payload.data(), size_t(N), K / 32);
  BlockMat b{up_plane(payload), up_plane(scales), FLYX_DT_GGML_Q8_0, N};
  b.q8 = b.planes = true;
  return b;
}

// The rows the test scratch holds in 8 bits (blocks_stage: as a round's, round_q8_at, where round; else in K's order)
// as float64 inputs, code times scale.
Vec staged_inputs(int rows, int K, bool round) {
  const int units = K / 32;
  std::vector<int8_t> q(size_t(rows) * K);
  std::vector<float> d(size_t(rows) * units);
  CK(cudaDeviceSynchronize());
  CK(cuda_copy(q.data(), TL.scratch->q8, q.size(), cudaMemcpyDeviceToHost));
  CK(cuda_copy(d.data(), TL.scratch->q8_scale, d.size() * 4, cudaMemcpyDeviceToHost));
  Vec x(size_t(rows) * K);
  for (int r = 0; r < rows; ++r)
    for (int u = 0; u < units; ++u) {
      const int span = u >> 5, in_span = std::min(32, units - 32 * span);
      for (int e = 0; e < 32; ++e) {
        const size_t at = round ? size_t(span) * 1024 + size_t(e >> 4) * 16 * in_span + 16 * (u & 31) + (e & 15)
                                : size_t(32 * u + e);
        x[size_t(r) * K + 32 * u + e] = double(q[size_t(r) * K + at]) * d[size_t(r) * units + u];
      }
    }
  return x;
}

// y = W x in float64 for the head's file blocks (34 bytes a group: binary16 d, then 32 codes).
Vec head_ref(const std::vector<uint8_t>& file, int N, int K, const Vec& x, int rows) {
  const int units = K / 32;
  Vec y(size_t(rows) * N);
  std::vector<double> w(K);
  for (int n = 0; n < N; ++n) {
    for (int u = 0; u < units; ++u) {
      const uint8_t* b = file.data() + (size_t(n) * units + u) * 34;
      uint16_t d16;
      std::memcpy(&d16, b, 2);
      for (int e = 0; e < 32; ++e) w[size_t(32 * u + e)] = from_f16(d16) * double(int8_t(b[2 + e]));
    }
    for (int r = 0; r < rows; ++r) {
      double a = 0;
      for (int k = 0; k < K; ++k) a += w[size_t(k)] * x[size_t(r) * K + k];
      y[size_t(r) * N + n] = a;
    }
  }
  return y;
}

bool same_bits(const float* a, const float* b, size_t n) {
  std::vector<float> ha(n), hb(n);
  CK(cudaDeviceSynchronize());
  CK(cuda_copy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost));
  CK(cuda_copy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost));
  return std::memcmp(ha.data(), hb.data(), n * 4) == 0;
}

// Token t's group u of a head's file blocks: binary16 d, the codes.
void put_group(std::vector<uint8_t>& file, int K, int t, int u, uint16_t d16, const int8_t* codes) {
  uint8_t* b = file.data() + (size_t(t) * (K / 32) + u) * 34;
  std::memcpy(b, &d16, 2);
  std::memcpy(b + 2, codes, 32);
}

// The launches of body (on stream st) as a captured graph's nodes.
template <class Body>
int graph_nodes(cudaStream_t st, Body&& body) {
  cudaGraph_t g;
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  body();
  CK(cudaStreamEndCapture(st, &g));
  size_t n = 0;
  CK(cudaGraphGetNodes(g, nullptr, &n));
  CK(cudaGraphDestroy(g));
  return int(n);
}

// A request's parameters on the device (DevGen): a temperature (0: greedy) and whether row 0 has a mask.
DevGen* request(float temperature, bool mask) {
  DevGen g{};
  g.temperature = temperature;
  g.top_p = temperature > 0.f ? 0.9f : 1.f;
  g.seed = 4242;
  g.mask = mask;
  DevGen* d = dev<DevGen>(1);
  CK(cuda_copy(d, &g, sizeof(g), cudaMemcpyHostToDevice));
  return d;
}

// Check that the first 3 * rows words of Scratch::round_count are back to zero after head_screen_pick.
bool screen_counts_zero(int rows) {
  const std::vector<int> c = down_i(TL.scratch->round_count, size_t(3 * rows));
  for (int v : c)
    if (v != 0) return false;
  return true;
}

// Verify the compact candidate scratch left in y1 [rows][N] (poisoned with 0xFF before head_screen_pick):
//   - every written cand_v[k] != -1 is a valid token ID in [0, N) with cand_hi[k] >= exact logit lg[r * N + v];
//   - every tail word [2 * cap, N) is untouched (0xFFFFFFFFu), proving no full-V write occurred;
//   - for any row that did not fill cap (written < cap), want[r] appeared in cand_v[0..cap).
bool compact_bounds_ok(const float* y1_dev, const Vec& lg, const std::vector<int>& want, int rows, int N) {
  std::vector<uint32_t> raw(size_t(rows) * N);
  CK(cudaDeviceSynchronize());
  CK(cuda_copy(raw.data(), y1_dev, raw.size() * 4, cudaMemcpyDeviceToHost));
  const int cap = std::min(kHeadCandCap, N / 2);
  for (int r = 0; r < rows; ++r) {
    const uint32_t* row = raw.data() + size_t(r) * N;
    int written = 0;
    bool saw_want = false;
    for (int k = 0; k < cap; ++k) {
      const int v = static_cast<int>(row[k]);
      if (v == -1) continue;
      ++written;
      if (v < 0 || v >= N) return false;
      float h = 0.f;
      std::memcpy(&h, &row[cap + k], 4);
      if (!(h >= float(lg[size_t(r) * N + v]))) return false;
      if (v == want[size_t(r)]) saw_want = true;
    }
    for (int j = 2 * cap; j < N; ++j)
      if (row[j] != 0xFFFFFFFFu) return false;
    if (written < cap && !saw_want) return false;
  }
  return true;
}

// Float64 reference dot product of a single token t against staged float64 row x[r].
double head_ref_token(const std::vector<uint8_t>& file, int K, int t, const Vec& x, int r) {
  const int units = K / 32;
  double a = 0.0;
  for (int u = 0; u < units; ++u) {
    const uint8_t* b = file.data() + (size_t(t) * units + u) * 34;
    uint16_t d16;
    std::memcpy(&d16, b, 2);
    const double d = from_f16(d16);
    for (int e = 0; e < 32; ++e) a += d * double(int8_t(b[2 + e])) * x[size_t(r) * K + 32 * u + e];
  }
  return a;
}

}  // namespace

// A Q8_0 head held as planes: the planes as documented (head_planes_pack and back); its GEMM bit for bit the file
// layout's for rounds of 1..16 rows (dp4a and the tensor cores), passes (k_gemm_blocks_q8's runs) and wide rounds of
// 17..64 rows 16 rows a launch and kRoundWideRows (k_planes_split: a launch a part, as the file layout's split kernel
// where it is compiled), written and onto y, and against float64; its embedding and candidates' dots bit for bit; and
// head_screen_pick's tokens those of argmax_rows over the file layout's logits for every round of 1..kHeadScreenRows
// rows (1..8 on dp4a, 9..16 on k_head_screen_mma when K / 32 is even or two dp4a slices when odd; each row's token
// the same in every round), its compact candidate buffer's upper bounds above each emitted candidate's exact logit
// with the tail of hi untouched and Scratch::round_count reset to zero; with a request (HeadPick::G) and choose_rows
// told the round was screened, the tokens of the request's choice over the file layout's logits: greedy the screen's
// (the GEMM's kernel does nothing), sampled and greedy with a mask choose_rows' on the logits (the screen's kernels
// do nothing), the logits the file layout's bits.  Also tests small and large vocabularies (V = 1, 64, 513, 4096,
// 65536 at K = 2048), adversarial all-identical / near-tied overflow fallback, all-negative logits and -0.0f/+0.0f
// tie-breaking, and !in_range / extreme magnitude / inf / NaN inputs on both lower (r < 8) and upper (r >= 8) rows.
void test_head_screen() {
  std::printf("head screen on a Q8_0 head held as planes\n");
  expect_dependents_start_early();
  seed("head_screen");
  constexpr int kWideRows = FLYX_MAX_WIDE_ROWS;
  // A scratch of its own whose rounds stage a wide round's rows, and a stream to capture launches on.
  const int k_most = 5120;
  ScratchRoom room;
  room.round_q8 = size_t(kWideRows) * k_most;
  room.wide_rows = kRoundWideRows;
  const size_t wide_bytes = scratch_bytes(16, k_most, true, false, true, true, kPlanesStaged, room);
  unsigned char* wide_mem = dev<unsigned char>(wide_bytes);
  CK(cudaMemset(wide_mem, 0, wide_bytes));  // the tiles' counters start at zero
  const Scratch wide_sc = scratch_carve(wide_mem, wide_bytes, 16, k_most, true, false, true, true, kPlanesStaged, room);
  KernelOptions strips = *TL.opt, at_once = *TL.opt;
  strips.round_wide = 16;
  at_once.round_wide = kRoundWideRows;
  Launch L16 = TL, LW = TL;  // a wide round's launches: 16 rows a launch, and the rows a launch takes
  L16.scratch = LW.scratch = &wide_sc;
  L16.round_rows = LW.round_rows = true;
  L16.opt = &strips;
  LW.opt = &at_once;
  cudaStream_t cst;
  CK(cudaStreamCreateWithFlags(&cst, cudaStreamNonBlocking));
  {  // the planes: head_planes_pack's words as the layout says, and back
    const int units = 5, rows = 3;
    std::vector<uint8_t> codes(size_t(rows) * units * 32);
    for (auto& c : codes) c = uint8_t(rng());
    std::vector<uint8_t> planes = codes;
    head_planes_pack(planes.data(), rows, units);
    bool ok = true;
    for (int n = 0; n < rows; ++n)
      for (int u = 0; u < units; ++u)
        for (int e = 0; e < 32; ++e) {
          const uint8_t* row = planes.data() + size_t(n) * units * 32;
          const int c = int8_t(codes[(size_t(n) * units + u) * 32 + e]);
          const int q = e / 16, i = (e / 4) % 4, byte = e % 4;
          auto high = [&](int a) {
            return a < 4 ? row[16 * u + 4 * a + byte] : row[16 * units + 8 * u + 4 * (a - 4) + byte];
          };
          const int low = (row[24 * units + 8 * u + 4 * q + byte] >> (2 * i)) & 3;
          const int top = i < 3 ? high(3 * q + i) >> 2
                                : ((high(3 * q) & 3) | (high(3 * q + 1) & 3) << 2 | (high(3 * q + 2) & 3) << 4);
          ok = ok && (int8_t(uint8_t(top << 2)) >> 2) == (c >> 2) && low == (c & 3);
        }
    head_planes_unpack(planes.data(), rows, units);
    ok = ok && planes == codes;
    std::printf("  %-4s %-60s\n", ok ? "ok" : "FAIL", "planes: every code's top six and low two bits, and back");
    g_fail += !ok;
    const bool fit = head_planes_fit(FLYX_DT_GGML_Q8_0, 32) && head_planes_fit(FLYX_DT_GGML_Q8_0, kHeadPlanesMostK) &&
                     !head_planes_fit(FLYX_DT_GGML_Q8_0, kHeadPlanesMostK + 32) &&
                     !head_planes_fit(FLYX_DT_GGML_Q8_0, 48) && !head_planes_fit(FLYX_DT_GGML_Q4_0, 2048);
    std::printf("  %-4s %-60s\n", fit ? "ok" : "FAIL", "head_planes_fit: Q8_0, K a multiple of 32 up to the most");
    g_fail += !fit;
  }
  const BlockType& bt = block_type(FLYX_DT_GGML_Q8_0);
  struct Case {
    int N, K;
    bool low_only;  // every code's top six bits zero, one scale: the screen keeps every token
  };
  for (const Case cs : {Case{9000, 2048, false}, Case{1500, 96, false}, Case{700, 5120, false},
                        Case{9000, 256, true}}) {
    const int N = cs.N, K = cs.K, units = K / 32, most = FLYX_MAX_ROWS;
    const std::string tag = std::to_string(N) + " x " + std::to_string(K) + (cs.low_only ? ", low bits alone" : "");
    std::vector<uint8_t> file = random_blocks(bt, size_t(N) * units);
    const Vec x = randv(size_t(kWideRows) * K);
    if (cs.low_only) {
      const uint16_t d16 = to_f16(1.0 / 16);
      for (int n = 0; n < N; ++n)
        for (int u = 0; u < units; ++u) {
          int8_t c[32];
          for (auto& v : c) v = int8_t(rng() & 3);
          put_group(file, K, n, u, d16, c);
        }
    } else {  // row r's best token t: its codes x's own; t - 3 and t + 2 copies of it, t + 1 one code one step up
      for (int r = 0; r < most; ++r) {
        const int t = 11 + r * ((N - 40) / most);
        const uint16_t d16 = to_f16(1.0 / 16);
        for (int u = 0; u < units; ++u) {
          double amax = 0;
          for (int e = 0; e < 32; ++e) amax = std::max(amax, std::fabs(x[size_t(r) * K + 32 * u + e]));
          int8_t c[32];
          for (int e = 0; e < 32; ++e) {
            const double v = std::nearbyint(126.0 * x[size_t(r) * K + 32 * u + e] / amax);
            c[e] = int8_t(std::max(-126.0, std::min(126.0, v)));
          }
          put_group(file, K, t, u, d16, c);
          if (r % 2 == 0) {
            put_group(file, K, t - 3, u, d16, c);
            put_group(file, K, t + 2, u, d16, c);
          } else {
            if (u == units / 2) {  // the group's largest input: its 8-bit code is +-127, the step adds to the logit
              int e = 0;
              for (int i = 1; i < 32; ++i)
                if (std::fabs(x[size_t(r) * K + 32 * u + i]) > std::fabs(x[size_t(r) * K + 32 * u + e])) e = i;
              c[e] = int8_t(c[e] + (c[e] > 0 ? 1 : -1));
            }
            put_group(file, K, t + 1, u, d16, c);
          }
        }
      }
    }
    const BlockMat W = [&] {
      BlockMat b = up_blocks(bt.dtype, file, N);
      b.q8 = true;
      return b;
    }();
    const BlockMat P = up_planes(file, N, K);
    float* dx = up(x);
    float *y0 = dev<float>(size_t(kWideRows) * N), *y1 = dev<float>(size_t(kWideRows) * N);
    float* ystart = dev<float>(size_t(kWideRows) * N);
    {
      const Vec v = randv(size_t(kWideRows) * N);
      const auto f = as_f32(v);
      CK(cuda_copy(ystart, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    }
    // The GEMM: rounds of 1..16 rows, wide rounds, passes.
    bool bits = true;
    auto both = [&](int rows, const Launch& L, bool acc) {
      blocks_stage(dx, K, K, rows, L, true);
      for (float* y : {y0, y1}) CK(cuda_copy(y, ystart, size_t(rows) * N * 4, cudaMemcpyDeviceToDevice));
      gemm_blocks_staged(W, K, y0, N, rows, acc, L);
      gemm_blocks_staged(P, K, y1, N, rows, acc, L);
      return same_bits(y0, y1, size_t(rows) * N);
    };
    for (int rows = 1; rows <= most; ++rows)
      for (bool acc : {false, true}) bits = bits && both(rows, TL, acc);
    std::printf("  %-4s %s: rounds of 1..16 rows, written and onto y: the file layout's bits\n", bits ? "ok" : "FAIL",
                tag.c_str());
    g_fail += !bits;
    {  // wide rounds: their parts 16 rows a launch, and kRoundWideRows (k_planes_split where K / 32 is even)
      bool wide_bits = true;
      for (const Launch* L : {&L16, &LW})
        for (int rows : {17, 24, 31, 32, 33, 40, 48, 63, 64})
          for (bool acc : {false, true}) wide_bits = wide_bits && both(rows, *L, acc);
      std::printf("  %-4s %s: wide rounds of 17..%d rows, 16 and %d rows a launch, written and onto y: the file "
                  "layout's bits\n", wide_bits ? "ok" : "FAIL", tag.c_str(), kWideRows, kRoundWideRows);
      g_fail += !wide_bits;
      if (units % 2 == 0) {  // the head read once for a part of more than 16 rows, as the file layout's split kernel
        // (which reads it once where it is compiled for this GPU's architecture: blocks_round_wide)
        const bool file_once = gemm_blocks_round_kernel_compiled(FLYX_DT_GGML_Q8_0, 3, kRoundWideRows);
        std::string counts;
        bool same = true;
        for (int rows : {24, 32, 48, 64}) {
          Launch on = LW;
          on.st = cst;
          const int file = graph_nodes(cst, [&] { gemm_blocks_staged(W, K, y0, N, rows, false, on); });
          const int planes = graph_nodes(cst, [&] { gemm_blocks_staged(P, K, y1, N, rows, false, on); });
          same = same && planes == (rows + kRoundWideRows - 1) / kRoundWideRows && (!file_once || planes == file);
          counts += (counts.empty() ? "" : ", ") + std::to_string(planes) + "/" + std::to_string(file);
        }
        std::printf("  %-4s %s: wide rounds of 24, 32, 48, 64 rows: a launch a part of %d rows%s (launches on the "
                    "planes / the file layout: %s)\n", same ? "ok" : "FAIL", tag.c_str(), kRoundWideRows,
                    file_once ? ", as the file layout's" : "", counts.c_str());
        g_fail += !same;
      }
    }
    bool pass_bits = true;
    for (int rows : {20, 32})
      for (bool acc : {false, true}) pass_bits = pass_bits && both(rows, TL, acc);
    const int runs = gemm_blocks_q8_runs(TL.opt ? TL.opt->tuning : -1, N, K);
    std::printf("  %-4s %s: passes of 20 and 32 rows (%d run%s of K), written and onto y: the file layout's bits\n",
                pass_bits ? "ok" : "FAIL", tag.c_str(), runs, runs == 1 ? "" : "s");
    g_fail += !pass_bits;
    if (!cs.low_only) {
      for (const bool round : {true, false}) {
        const int rows = round ? most : 20;
        blocks_stage(dx, K, K, rows, TL, true);
        const Vec want = head_ref(file, N, K, staged_inputs(rows, K, round), rows);
        gemm_blocks_staged(P, K, y1, N, rows, false, TL);
        expect(tag + (round ? ": a round of 16 rows" : ": a pass of 20 rows") + " against float64",
               down(y1, size_t(rows) * N), want, 1e-5);
      }
    }
    // The choice.
    const int chunks = (N + kHeadPickChunk - 1) / kHeadPickChunk;
    HeadPick pick;
    pick.bounds = dev<float>(size_t(most) * head_screen_parts(N));
    pick.part_v = dev<float>(size_t(most) * chunks);
    pick.part_i = dev<int>(size_t(most) * chunks);
    pick.choice = dev<int>(most);
    float* av = dev<float>(size_t(most) * chunks);
    int *ai = dev<int>(size_t(most) * chunks), *want_choice = dev<int>(most);
    bool tokens = true, bounded = true, alone = true, counters = true;
    std::vector<int> all;
    for (int rows = kHeadScreenRows; rows >= 1; --rows) {
      blocks_stage(dx, K, K, rows, TL, true);
      gemm_blocks_staged(W, K, y0, N, rows, false, TL);
      argmax_rows(y0, N, N, want_choice, rows, av, ai, 0);
      CK(cudaMemset(y1, 0xFF, size_t(rows) * N * sizeof(float)));
      head_screen_pick(P, K, N, rows, y1, N, pick, TL);
      const std::vector<int> got = down_i(pick.choice, rows), want = down_i(want_choice, rows);
      tokens = tokens && got == want;
      counters = counters && screen_counts_zero(rows);
      if (rows == kHeadScreenRows) all = got;
      alone = alone && std::equal(got.begin(), got.end(), all.begin());
      const Vec lg = down(y0, size_t(rows) * N);
      bounded = bounded && compact_bounds_ok(y1, lg, want, rows, N);
      if (rows == kHeadScreenRows && !cs.low_only)
        for (int r = 0; r < rows; ++r) {  // the planted best: the lowest of the equal copies, the step up
          const int t = 11 + r * ((N - 40) / most);
          tokens = tokens && got[size_t(r)] == (r % 2 == 0 ? t - 3 : t + 1);
        }
    }
    std::printf("  %-4s %s: screen, rounds of 1..%d rows: argmax_rows' tokens, each row's in every round\n",
                tokens && alone && counters ? "ok" : "FAIL", tag.c_str(), kHeadScreenRows);
    g_fail += !(tokens && alone && counters);
    std::printf("  %-4s %s: screen, compact candidate bounds above exact logits & tail untouched\n",
                bounded ? "ok" : "FAIL", tag.c_str());
    g_fail += !bounded;
    {  // a captured round's request: greedy, sampled, greedy with a mask on row 0 (every third token)
      DevParams* dP = params(37);
      DevGen *greedy = request(0.f, false), *sampled = request(0.8f, false), *masked = request(0.f, true);
      std::vector<uint32_t> words(size_t(N + 31) / 32);
      for (int v = 0; v < N; ++v)
        if (v % 3 == 1) words[size_t(v) / 32] |= 1u << (v % 32);
      uint32_t* mask = up_plane(words);
      float *cz = dev<float>(size_t(kHeadScreenRows) * N), *cz2 = dev<float>(size_t(kHeadScreenRows) * N);
      int *ci = dev<int>(size_t(kHeadScreenRows) * N), *ci2 = dev<int>(size_t(kHeadScreenRows) * N);
      int *chosen = dev<int>(kHeadScreenRows), *want_rows = dev<int>(kHeadScreenRows);
      // what the kernel before a dependent choose_rows writes late (write_late): the logits, the request, its mask and
      // the round's parameters
      float* y1_late = dev<float>(size_t(kHeadScreenRows) * N);
      DevGen* G_late = dev<DevGen>(1);
      uint32_t* mask_late = up_plane(words);
      DevParams* P_late = params(37);
      bool screened = true, sampled_same = true, masked_same = true;
      for (int rows = 1; rows <= kHeadScreenRows; ++rows) {
        blocks_stage(dx, K, K, rows, TL, true);
        gemm_blocks_staged(W, K, y0, N, rows, false, TL);  // the file layout's logits
        for (DevGen* G : {greedy, sampled, masked}) {
          const std::vector<int> untouched(size_t(rows), -7);
          CK(cuda_copy(chosen, untouched.data(), untouched.size() * 4, cudaMemcpyHostToDevice));
          CK(cudaMemset(y1, 0xFF, size_t(rows) * N * sizeof(float)));
          const HeadPick on{cz, av, ai, chosen, G};
          head_screen_pick(P, K, N, rows, y1, N, on, TL);
          const bool left = down_i(chosen, rows) == untouched;  // the screen's kernels did nothing
          const bool clean_cnt = screen_counts_zero(rows);
          // rounds of even rows: choose_rows' kernels programmatic dependents of the one before, as a round's are, the
          // first of a kernel that writes what they read late, poisoned until then
          const bool dependent = rows % 2 == 0;
          if (dependent) {
            const size_t ny = size_t(rows) * N * sizeof(float);
            CK(cuda_copy(y1_late, y1, ny, cudaMemcpyDeviceToDevice));
            CK(cuda_copy(G_late, G, sizeof(DevGen), cudaMemcpyDeviceToDevice));
            const LateSpan spans[] = {{y1, y1_late, ny},
                                      {G, G_late, sizeof(DevGen)},
                                      {mask, mask_late, words.size() * sizeof(uint32_t)},
                                      {dP, P_late, sizeof(DevParams)}};
            write_late(spans, 4, late_stream());
          }
          choose_rows(y1, N, N, rows, dP, 1, G, mask, cz, ci, av, ai, chosen, dependent ? late_stream() : nullptr,
                      nullptr, 0, ChooseBy::either, true, dependent);
          const std::vector<int> got = down_i(chosen, rows);
          if (G == greedy) {
            argmax_rows(y0, N, N, want_rows, rows, av, ai, 0);
            const std::vector<int> want_v = down_i(want_rows, rows);
            const Vec lg = down(y0, size_t(rows) * N);
            const bool above = compact_bounds_ok(y1, lg, want_v, rows, N);
            // (the compact candidates, not the logits: the GEMM's kernel did nothing)
            screened = screened && !left && clean_cnt && above && !same_bits(y0, y1, size_t(rows) * N) &&
                       got == want_v;
          } else {
            choose_rows(y0, N, N, rows, dP, 1, G, mask, cz2, ci2, av, ai, want_rows, 0);
            const bool ok = left && clean_cnt && same_bits(y0, y1, size_t(rows) * N) &&
                            got == down_i(want_rows, rows);
            (G == sampled ? sampled_same : masked_same) &= ok;
          }
        }
      }
      std::printf("  %-4s %s: a request's choice, rounds of 1..%d rows: greedy the screen's (no logits), sampled and "
                  "greedy with a mask choose_rows' on the file layout's logits%s%s%s\n",
                  screened && sampled_same && masked_same ? "ok" : "FAIL", tag.c_str(), kHeadScreenRows,
                  screened ? "" : " (greedy differs)", sampled_same ? "" : " (sampled differs)",
                  masked_same ? "" : " (masked differs)");
      g_fail += !(screened && sampled_same && masked_same);
      for (void* p : std::initializer_list<void*>{dP, greedy, sampled, masked, mask, cz, cz2, ci, ci2, chosen,
                                                  want_rows, y1_late, G_late, mask_late, P_late})
        CK(cudaFree(p));
    }
    if (!cs.low_only && K == 2048) {  // rows of an input scale past the screen's range and of an infinite one
      Vec xs(x.begin(), x.begin() + size_t(3) * K);
      xs[size_t(1) * K + 70] = 1e20;
      xs[size_t(2) * K + 7] = std::numeric_limits<double>::infinity();
      float* dxs = up(xs);
      blocks_stage(dxs, K, K, 3, TL, true);
      gemm_blocks_staged(W, K, y0, N, 3, false, TL);
      argmax_rows(y0, N, N, want_choice, 3, av, ai, 0);
      head_screen_pick(P, K, N, 3, y1, N, pick, TL);
      const std::vector<int> got = down_i(pick.choice, 3), want = down_i(want_choice, 3);
      const bool ok = got == want && want[2] == 0;
      std::printf("  %-4s %s: screen, a row's input scale past 2^56 and an infinite one: argmax_rows' tokens "
                  "(%d %d %d; %d %d %d)\n", ok ? "ok" : "FAIL", tag.c_str(), got[0], got[1], got[2], want[0], want[1],
                  want[2]);
      g_fail += !ok;
      CK(cudaFree(dxs));
    }
    {  // the embedding and the candidates' dots: the file layout's bits
      const int rows = 3, cap = 24;
      std::vector<int> ids(size_t(rows) * 8);
      for (size_t i = 0; i < ids.size(); ++i) ids[i] = int(rng() % uint32_t(N));
      int* dids = up_plane(ids);
      float *e0 = dev<float>(ids.size() * K), *e1 = dev<float>(ids.size() * K);
      embed_blocks(dids, W, K, e0, int(ids.size()), 0);
      embed_blocks(dids, P, K, e1, int(ids.size()), 0);
      bool same = same_bits(e0, e1, ids.size() * K);
      const size_t ld = 3 * cap;
      std::vector<int> buf(size_t(rows) * ld, 0);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cap; ++c) buf[size_t(r) * ld + c] = int(rng() % uint32_t(N));
        buf[size_t(r) * ld + 2 * cap] = r == 1 ? 9 : cap;
      }
      int *b0 = up_plane(buf), *b1 = up_plane(buf);
      dots_blocks(W, K, b0, b0 + 2 * cap, reinterpret_cast<float*>(b0 + cap), ld, cap, dx, K, rows, 0);
      dots_blocks(P, K, b1, b1 + 2 * cap, reinterpret_cast<float*>(b1 + cap), ld, cap, dx, K, rows, 0);
      same = same && down_i(b0, buf.size()) == down_i(b1, buf.size());
      std::printf("  %-4s %s: embed_blocks and dots_blocks: the file layout's bits\n", same ? "ok" : "FAIL",
                  tag.c_str());
      g_fail += !same;
      for (void* p : std::initializer_list<void*>{dids, e0, e1, b0, b1}) CK(cudaFree(p));
    }
    for (void* p : std::initializer_list<void*>{dx, y0, y1, ystart, pick.bounds, pick.part_v, pick.part_i,
                                                pick.choice, av, ai, want_choice})
      CK(cudaFree(p));
    for (const BlockMat& b : {W, P}) {
      CK(cudaFree(const_cast<uint8_t*>(b.data)));
      CK(cudaFree(const_cast<uint16_t*>(b.scales)));
    }
  }

  // ---- Multi-vocabulary sizes (tiny cap == 0 / clamped cap / large cap == kHeadCandCap) across R = 1..16 ----------
  {
    struct VocabCase {
      int V, K;
      bool full_f64;
    };
    static constexpr int kRowSet[] = {1, 2, 4, 8, 9, 12, 16};
    for (const VocabCase vc :
         {VocabCase{1, 64, true}, VocabCase{64, 2048, true}, VocabCase{513, 2048, true},
          VocabCase{4096, 2048, false}, VocabCase{65536, 2048, false}}) {
      const int V = vc.V, K = vc.K, units = K / 32, most = kHeadScreenRows;
      const int chunks = (V + kHeadPickChunk - 1) / kHeadPickChunk;
      // Fast deterministic Q8_0 file blocks (uint32 word-wise LCG for large V).
      std::vector<uint8_t> file(size_t(V) * units * 34);
      uint32_t st = 0x12345678u ^ uint32_t(V * 2654435761u) ^ uint32_t(K);
      const uint16_t d_base = to_f16(1.0 / 32.0);
      for (int n = 0; n < V; ++n) {
        for (int u = 0; u < units; ++u) {
          uint8_t* b = file.data() + (size_t(n) * units + u) * 34;
          const uint16_t d16 = (u & 1) ? d_base : to_f16(1.0 / 16.0);
          std::memcpy(b, &d16, 2);
          for (int w = 0; w < 8; ++w) {
            st = st * 1664525u + 1013904223u;
            std::memcpy(b + 2 + 4 * w, &st, 4);
          }
        }
      }
      const Vec x = randv(size_t(most) * K);
      // Plant late-vocabulary winners (V - 1 - r) and exact ties on even rows (3 + r) with disjoint IDs for V >= 64.
      if (V >= 64) {
        const uint16_t d16 = to_f16(1.0 / 16.0);
        for (int r = 0; r < most; ++r) {
          const int t_hi = V - 1 - r;
          const int t_lo = (r % 2 == 0) ? (3 + r) : t_hi;
          for (int u = 0; u < units; ++u) {
            double amax = 0.0;
            for (int e = 0; e < 32; ++e) amax = std::max(amax, std::fabs(x[size_t(r) * K + 32 * u + e]));
            int8_t c[32];
            for (int e = 0; e < 32; ++e) {
              const double v = std::nearbyint(126.0 * x[size_t(r) * K + 32 * u + e] / amax);
              c[e] = int8_t(std::max(-126.0, std::min(126.0, v)));
            }
            put_group(file, K, t_hi, u, d16, c);
            if (t_lo != t_hi) put_group(file, K, t_lo, u, d16, c);
          }
        }
      }
      float* dx = up(x);
      float *y0 = dev<float>(size_t(most) * V), *y1 = dev<float>(size_t(most) * V);
      float* av = dev<float>(size_t(most) * chunks);
      int *ai = dev<int>(size_t(most) * chunks), *want_choice = dev<int>(most);
      HeadPick pick;
      pick.bounds = dev<float>(size_t(most) * head_screen_parts(V));
      pick.part_v = dev<float>(size_t(most) * chunks);
      pick.part_i = dev<int>(size_t(most) * chunks);
      pick.choice = dev<int>(most);

      // Compute exact reference logits y0 and argmax want_choice on file layout W, then free W before large-V screen.
      BlockMat W = up_blocks(bt.dtype, file, V);
      W.q8 = true;
      blocks_stage(dx, K, K, most, TL, true);
      const Vec x_staged = staged_inputs(most, K, true);
      gemm_blocks_staged(W, K, y0, V, most, false, TL);
      argmax_rows(y0, V, V, want_choice, most, av, ai, 0);
      const std::vector<int> want_all = down_i(want_choice, most);
      const Vec lg_all = down(y0, size_t(most) * V);
      CK(cudaFree(const_cast<uint8_t*>(W.data)));
      CK(cudaFree(const_cast<uint16_t*>(W.scales)));

      BlockMat P = up_planes(file, V, K);
      // Verify head_planes_gemm matches W bit-for-bit at R = 16 and matches float64 reference.
      gemm_blocks_staged(P, K, y1, V, most, false, TL);
      const bool gemm_bits = same_bits(y0, y1, size_t(most) * V);
      if (vc.full_f64) {
        const Vec f64 = head_ref(file, V, K, x_staged, most);
        expect("head_planes (" + std::to_string(V) + " x " + std::to_string(K) + ") 16 rows vs float64",
               down(y1, size_t(most) * V), f64, 1e-5);
      } else {
        Vec got_top(most), want_top(most);
        for (int r = 0; r < most; ++r) {
          got_top[size_t(r)] = lg_all[size_t(r) * V + want_all[size_t(r)]];
          want_top[size_t(r)] = head_ref_token(file, K, want_all[size_t(r)], x_staged, r);
        }
        expect("head_planes (" + std::to_string(V) + " x " + std::to_string(K) + ") chosen logits vs float64",
               got_top, want_top, 1e-5);
      }

      bool ok_tok = true, ok_bounds = true, ok_cnt = true;
      for (const int rows : kRowSet) {
        blocks_stage(dx, K, K, rows, TL, true);
        CK(cudaMemset(y1, 0xFF, size_t(rows) * V * sizeof(float)));
        head_screen_pick(P, K, V, rows, y1, V, pick, TL);
        const std::vector<int> got = down_i(pick.choice, rows);
        const std::vector<int> want_sub(want_all.begin(), want_all.begin() + rows);
        ok_tok = ok_tok && got == want_sub;
        ok_cnt = ok_cnt && screen_counts_zero(rows);
        ok_bounds = ok_bounds && compact_bounds_ok(y1, lg_all, want_sub, rows, V);
      }
      const bool ok = gemm_bits && ok_tok && ok_bounds && ok_cnt;
      std::printf("  %-4s %d x %d: screen across R={1,2,4,8,9,12,16} (cap=%d): exact tokens & compact bounds%s\n",
                  ok ? "ok" : "FAIL", V, K, std::min(kHeadCandCap, V / 2), ok ? "" : " (MISMATCH)");
      g_fail += !ok;
      for (void* p : std::initializer_list<void*>{dx, y0, y1, av, ai, want_choice, pick.bounds, pick.part_v,
                                                  pick.part_i, pick.choice, const_cast<uint8_t*>(P.data),
                                                  const_cast<uint16_t*>(P.scales)})
        CK(cudaFree(p));
    }
  }

  // ---- Adversarial overflow tests: all-identical weights & near-tied low-bit winners forcing cand_n >= cap --------
  {
    struct OvCase {
      int V, K;
    };
    static constexpr int kRowSet[] = {1, 2, 4, 8, 9, 12, 16};
    for (const OvCase oc : {OvCase{2048, 2048}, OvCase{40000, 256}}) {
      const int V = oc.V, K = oc.K, units = K / 32, most = kHeadScreenRows;
      const int chunks = (V + kHeadPickChunk - 1) / kHeadPickChunk;
      // Base group shared by all V tokens: top 6 bits identical everywhere -> identical [lo, hi] -> guaranteed overflow!
      std::vector<uint8_t> file(size_t(V) * units * 34);
      const uint16_t d16 = to_f16(1.0 / 16.0);
      std::vector<int8_t> base_c(size_t(units) * 32);
      for (int i = 0; i < units * 32; ++i) base_c[size_t(i)] = int8_t(((int(rng() % 31) - 15) * 4));  // low 2 bits = 0
      for (int n = 0; n < V; ++n)
        for (int u = 0; u < units; ++u) put_group(file, K, n, u, d16, base_c.data() + size_t(u) * 32);

      // Positive inputs so adding +1..+3 to a code's low 2 bits strictly increases the exact logit without changing hi!
      Vec x(size_t(most) * K);
      for (size_t i = 0; i < x.size(); ++i) x[i] = 0.25 + 0.75 * double(rng() % 1000) / 1000.0;
      float* dx = up(x);
      float *y0 = dev<float>(size_t(most) * V), *y1 = dev<float>(size_t(most) * V);
      float* av = dev<float>(size_t(most) * chunks);
      int *ai = dev<int>(size_t(most) * chunks), *want_choice = dev<int>(most);
      HeadPick pick;
      pick.bounds = dev<float>(size_t(most) * head_screen_parts(V));
      pick.part_v = dev<float>(size_t(most) * chunks);
      pick.part_i = dev<int>(size_t(most) * chunks);
      pick.choice = dev<int>(most);

      // Subcase 1: all V tokens 100% identical -> overflow fallback must return lowest index 0 on every row.
      BlockMat P_eq = up_planes(file, V, K);
      bool ok_eq = true;
      for (const int rows : kRowSet) {
        blocks_stage(dx, K, K, rows, TL, true);
        head_screen_pick(P_eq, K, V, rows, y1, V, pick, TL);
        const std::vector<int> got = down_i(pick.choice, rows);
        ok_eq = ok_eq && got == std::vector<int>(size_t(rows), 0) && screen_counts_zero(rows);
      }
      CK(cudaFree(const_cast<uint8_t*>(P_eq.data)));
      CK(cudaFree(const_cast<uint16_t*>(P_eq.scales)));

      // Subcase 2: all V tokens share identical high plane (guaranteed overflow!), with planted low-2-bit winners:
      // token t_tie = V / 3 and token V - 1 share the same +3 bump -> exact tie, lowest index t_tie MUST win!
      const int t_tie = V / 3, t_last = V - 1;
      for (int u = 0; u < units; ++u) {
        int8_t c[32];
        std::memcpy(c, base_c.data() + size_t(u) * 32, 32);
        for (int e = 0; e < 32; ++e) c[e] = int8_t(c[e] + 3);  // low 2 bits become 3; top 6 bits unchanged!
        put_group(file, K, t_tie, u, d16, c);
        put_group(file, K, t_last, u, d16, c);
      }
      BlockMat W_ov = up_blocks(bt.dtype, file, V);
      W_ov.q8 = true;
      BlockMat P_ov = up_planes(file, V, K);
      blocks_stage(dx, K, K, most, TL, true);
      gemm_blocks_staged(W_ov, K, y0, V, most, false, TL);
      argmax_rows(y0, V, V, want_choice, most, av, ai, 0);
      const std::vector<int> want_ov = down_i(want_choice, most);
      bool ok_ov = want_ov == std::vector<int>(size_t(most), t_tie);
      for (const int rows : kRowSet) {
        blocks_stage(dx, K, K, rows, TL, true);
        head_screen_pick(P_ov, K, V, rows, y1, V, pick, TL);
        const std::vector<int> got = down_i(pick.choice, rows);
        ok_ov = ok_ov && got == std::vector<int>(size_t(rows), t_tie) && screen_counts_zero(rows);
      }
      std::printf("  %-4s %d x %d: adversarial overflow (all-equal -> 0, low-bit tie -> %d) across R=1..16\n",
                  ok_eq && ok_ov ? "ok" : "FAIL", V, K, t_tie);
      g_fail += !(ok_eq && ok_ov);
      for (void* p : std::initializer_list<void*>{dx, y0, y1, av, ai, want_choice, pick.bounds, pick.part_v,
                                                  pick.part_i, pick.choice, const_cast<uint8_t*>(W_ov.data),
                                                  const_cast<uint16_t*>(W_ov.scales), const_cast<uint8_t*>(P_ov.data),
                                                  const_cast<uint16_t*>(P_ov.scales)})
        CK(cudaFree(p));
    }
  }

  // ---- Adversarial negative-only logits, -0.0f/+0.0f tie-breaking, and !in_range on lower & upper MMA rows --------
  {
    static constexpr int V = 4096, K = 2048, units = K / 32, most = kHeadScreenRows;
    static constexpr int kRowSet[] = {1, 2, 4, 8, 9, 12, 16};
    const int chunks = (V + kHeadPickChunk - 1) / kHeadPickChunk;
    // Strictly positive inputs so negative codes produce strictly negative bounds lo <= logit <= hi < 0 everywhere.
    Vec x(size_t(most) * K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.25 + 0.75 * double(rng() % 1000) / 1000.0;
    std::vector<uint8_t> file(size_t(V) * units * 34);
    const uint16_t d_pos = to_f16(1.0 / 16.0);
    for (int n = 0; n < V; ++n) {
      for (int u = 0; u < units; ++u) {
        int8_t c[32];
        for (int e = 0; e < 32; ++e) c[e] = int8_t(-120 + int(rng() % 80));  // in [-120, -41], strictly negative
        put_group(file, K, n, u, d_pos, c);
      }
    }
    // Plant strictly negative best tokens (codes = -8, logit ~ -5 < 0) with exact ties: lowest index wins!
    const int neg_lo = 137, neg_hi = 3711;
    {
      int8_t best_neg[32];
      std::fill(best_neg, best_neg + 32, int8_t(-8));
      for (int u = 0; u < units; ++u) {
        put_group(file, K, neg_lo, u, d_pos, best_neg);
        put_group(file, K, neg_hi, u, d_pos, best_neg);
      }
    }
    float* dx = up(x);
    float *y0 = dev<float>(size_t(most) * V), *y1 = dev<float>(size_t(most) * V);
    float* av = dev<float>(size_t(most) * chunks);
    int *ai = dev<int>(size_t(most) * chunks), *want_choice = dev<int>(most);
    HeadPick pick;
    pick.bounds = dev<float>(size_t(most) * head_screen_parts(V));
    pick.part_v = dev<float>(size_t(most) * chunks);
    pick.part_i = dev<int>(size_t(most) * chunks);
    pick.choice = dev<int>(most);

    // Part 1: strictly negative logits everywhere (exercises float_to_ord / ord_to_float on negative floats).
    BlockMat W_neg = up_blocks(bt.dtype, file, V);
    W_neg.q8 = true;
    BlockMat P_neg = up_planes(file, V, K);
    blocks_stage(dx, K, K, most, TL, true);
    gemm_blocks_staged(W_neg, K, y0, V, most, false, TL);
    argmax_rows(y0, V, V, want_choice, most, av, ai, 0);
    const std::vector<int> want_neg = down_i(want_choice, most);
    const Vec lg_neg = down(y0, size_t(most) * V);
    bool all_negative = true;
    for (double v : lg_neg) all_negative = all_negative && (v < 0.0);
    bool ok_neg = all_negative && want_neg == std::vector<int>(size_t(most), neg_lo);
    for (const int rows : kRowSet) {
      blocks_stage(dx, K, K, rows, TL, true);
      CK(cudaMemset(y1, 0xFF, size_t(rows) * V * sizeof(float)));
      head_screen_pick(P_neg, K, V, rows, y1, V, pick, TL);
      const std::vector<int> got = down_i(pick.choice, rows);
      const std::vector<int> want_sub(want_neg.begin(), want_neg.begin() + rows);
      ok_neg = ok_neg && got == want_sub && compact_bounds_ok(y1, lg_neg, want_sub, rows, V) &&
               screen_counts_zero(rows);
    }
    std::printf("  %-4s %d x %d: all-negative logits (float_to_ord negative ordering + tie -> %d) across R=1..16\n",
                ok_neg ? "ok" : "FAIL", V, K, neg_lo);
    g_fail += !ok_neg;
    CK(cudaFree(const_cast<uint8_t*>(W_neg.data)));
    CK(cudaFree(const_cast<uint16_t*>(W_neg.scales)));
    CK(cudaFree(const_cast<uint8_t*>(P_neg.data)));
    CK(cudaFree(const_cast<uint16_t*>(P_neg.scales)));

    // Part 2: exact zero-boundary & signed-zero tie-breaking above strictly negative background:
    //   neg_lo  (137) : codes = 0, d = -1/16 -> exact logit 0.0f, lo < 0, hi == 0.0f (exact boundary hi == T == 0.0f!)
    //   neg_mid (900) : codes = 0, d = -0.0f -> exact logit 0.0f, lo == 0.0f, hi == 0.0f (signed -0.0f scale!)
    //   neg_hi  (3711): codes = 0, d = +1/16 -> exact logit 0.0f, lo == 0.0f (raises T to 0.0f), hi > 0
    // All three tie at exact logit 0.0f above the strictly negative background -> lowest index neg_lo (137) must win!
    {
      int8_t zeros[32] = {};
      const int neg_mid = 900;
      const uint16_t d_neg = to_f16(-1.0 / 16.0), neg_zero = 0x8000u;
      for (int u = 0; u < units; ++u) {
        put_group(file, K, neg_lo, u, d_neg, zeros);
        put_group(file, K, neg_mid, u, neg_zero, zeros);
        put_group(file, K, neg_hi, u, d_pos, zeros);
      }
    }
    BlockMat W_z = up_blocks(bt.dtype, file, V);
    W_z.q8 = true;
    BlockMat P_z = up_planes(file, V, K);
    blocks_stage(dx, K, K, most, TL, true);
    gemm_blocks_staged(W_z, K, y0, V, most, false, TL);
    argmax_rows(y0, V, V, want_choice, most, av, ai, 0);
    const std::vector<int> want_z = down_i(want_choice, most);
    const Vec lg_z = down(y0, size_t(most) * V);
    bool ok_z = want_z == std::vector<int>(size_t(most), neg_lo);
    for (const int rows : kRowSet) {
      blocks_stage(dx, K, K, rows, TL, true);
      CK(cudaMemset(y1, 0xFF, size_t(rows) * V * sizeof(float)));
      head_screen_pick(P_z, K, V, rows, y1, V, pick, TL);
      const std::vector<int> got = down_i(pick.choice, rows);
      const std::vector<int> want_sub(want_z.begin(), want_z.begin() + rows);
      ok_z = ok_z && got == want_sub && compact_bounds_ok(y1, lg_z, want_sub, rows, V) && screen_counts_zero(rows);
    }
    std::printf("  %-4s %d x %d: -0.0f/+0.0f & hi==T==0.0f boundary tie-breaking (-> %d) across R=1..16\n",
                ok_z ? "ok" : "FAIL", V, K, neg_lo);
    g_fail += !ok_z;

    // Part 3: !in_range (|dx| > 2^56, +inf, all-NaN group so dA[r][0] is NaN) mixed with normal rows on BOTH lower
    // (r < 8, k_head_screen) and upper (r >= 8, k_head_screen_mma) rows.
    Vec x_bad = x;
    x_bad[size_t(1) * K + 70] = 1e20;
    x_bad[size_t(2) * K + 7] = std::numeric_limits<double>::infinity();
    x_bad[size_t(9) * K + 70] = 1e20;
    x_bad[size_t(10) * K + 7] = std::numeric_limits<double>::infinity();
    for (int e = 0; e < 32; ++e) {
      x_bad[size_t(4) * K + e] = std::numeric_limits<double>::quiet_NaN();
      x_bad[size_t(12) * K + e] = std::numeric_limits<double>::quiet_NaN();
    }
    float* dx_bad = up(x_bad);
    bool ok_bad = true;
    for (const int rows : {3, 8, 12, 16}) {
      blocks_stage(dx_bad, K, K, rows, TL, true);
      gemm_blocks_staged(W_z, K, y0, V, rows, false, TL);
      argmax_rows(y0, V, V, want_choice, rows, av, ai, 0);
      head_screen_pick(P_z, K, V, rows, y1, V, pick, TL);
      const std::vector<int> got = down_i(pick.choice, rows), want_b = down_i(want_choice, rows);
      ok_bad = ok_bad && got == want_b && want_b[2] == 0 && screen_counts_zero(rows);
      if (rows >= 12) ok_bad = ok_bad && want_b[4] == 0 && want_b[10] == 0;
      if (rows >= 16) ok_bad = ok_bad && want_b[12] == 0;
    }
    std::printf("  %-4s %d x %d: !in_range (1e20, +inf, NaN) on lower & upper MMA rows (R=3,8,12,16)\n",
                ok_bad ? "ok" : "FAIL", V, K);
    g_fail += !ok_bad;

    for (void* p : std::initializer_list<void*>{dx, dx_bad, y0, y1, av, ai, want_choice, pick.bounds, pick.part_v,
                                                pick.part_i, pick.choice, const_cast<uint8_t*>(W_z.data),
                                                const_cast<uint16_t*>(W_z.scales), const_cast<uint8_t*>(P_z.data),
                                                const_cast<uint16_t*>(P_z.scales)})
      CK(cudaFree(p));
  }

  CK(cudaStreamDestroy(cst));
  CK(cudaFree(wide_mem));
}

}  // namespace flyx::optest
