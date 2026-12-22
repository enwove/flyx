// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: the output head and the drafts' pick.
#include <numeric>
#include <stdexcept>
#include <utility>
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
  CK(cudaMemcpy(dw, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
  SignHead h;
  const size_t tiled = size_t(V + 255) / 256 * 256;
  h.bits = dev<uint32_t>(tiled * K / 32);
  h.scales = dev<bf16>(tiled * K / 64);
  make_sign_head(dw, V, K, &h, 0);
  std::vector<uint32_t> bits(tiled * K / 32);
  std::vector<uint16_t> sc(tiled * K / 64);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(bits.data(), h.bits, bits.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(sc.data(), h.scales, sc.size() * 2, cudaMemcpyDeviceToHost));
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
      CK(cudaMemcpy(a.data(), ys, a.size() * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(b.data(), yb, b.size() * 4, cudaMemcpyDeviceToHost));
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
      CK(cudaMemcpy(ref_bits.data() + size_t(r) * V, rough, size_t(V) * 4, cudaMemcpyDeviceToHost));
    }
    bool exact_same = true;
    for (int mr : {2, 3, 4, rows}) {
      gemm_sign_rough(dx, K, h, V, K, rough, V, mr, TL, true);
      CK(cudaMemcpy(got_bits.data(), rough, size_t(mr) * V * 4, cudaMemcpyDeviceToHost));
      exact_same = exact_same && std::equal(got_bits.begin(), got_bits.begin() + size_t(mr) * V, ref_bits.begin());
    }
    std::printf("  %-4s %-48s\n", exact_same ? "ok" : "FAIL", "rough scores, exact_1row (2..5 rows): 1-row bits");
    g_fail += !exact_same;

    // gemm_sign_rough_rows: a launch of one row gives it the bits it has among the five (bf16 activations, tensor
    // cores), which are not those of gemm_sign_rough's launch of one row.
    std::vector<uint32_t> many(size_t(rows) * V), alone(V);
    gemm_sign_rough(dx, K, h, V, K, rough, V, rows, TL);
    CK(cudaMemcpy(many.data(), rough, many.size() * 4, cudaMemcpyDeviceToHost));
    bool one_same = true;
    for (int r = 0; r < rows; ++r) {
      gemm_sign_rough_rows(dx + size_t(r) * K, K, h, V, K, rough, V, 1, TL);
      CK(cudaMemcpy(alone.data(), rough, alone.size() * 4, cudaMemcpyDeviceToHost));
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
      CK(cudaMemcpy(dl, laid.data(), laid.size() * 4, cudaMemcpyHostToDevice));
      draft_score_bf16(dx, K, dw, nullptr, K, rows, dl, ld, accumulate, 0.f, 0, kDraftCandCap, &TL);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy((accumulate ? gen_v : fast_v).data(), dl, laid.size() * 4, cudaMemcpyDeviceToHost));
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
  CK(cudaMemcpy(gi.data(), di, gi.size() * 4, cudaMemcpyDeviceToHost));
  const Vec gv = down(dv, size_t(rows) * k);
  const Vec gp = down(dp, size_t(rows));
  const Vec gm = down(dm, size_t(rows));
  {  // Partitioned select (with Scratch::q8) must match single-block k_draft_select (no q8) bit-for-bit.
    Scratch no_q8 = *TL.scratch;
    no_q8.q8 = nullptr;
    no_q8.q8_round_cap = 0;
    Launch no_sc = TL;
    no_sc.scratch = &no_q8;
    int* di2 = dev<int>(size_t(rows) * k);
    float* dv2 = dev<float>(size_t(rows) * k);
    draft_pick(dx, K, h, dw, V, K, rows, k, di2, dv2, rough, no_sc, false);
    std::vector<int> gi2(size_t(rows) * k);
    CK(cudaMemcpy(gi2.data(), di2, gi2.size() * 4, cudaMemcpyDeviceToHost));
    const bool sel_same = gi == gi2 && down(dv2, size_t(rows) * k) == gv;
    std::printf("  %-4s %-48s\n", sel_same ? "ok" : "FAIL", "partitioned draft_select matches single-block bit-for-bit");
    g_fail += !sel_same;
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
    CK(cudaMemcpy(gwi.data(), wi, gwi.size() * 4, cudaMemcpyDeviceToHost));
    // The pick of kDraftCands from the same rough scores: its 256 best, every one among the wide pick's (the wide
    // pick's pool is the same; it keeps more of it).
    int* si = dev<int>(size_t(rows) * 256);
    draft_pick(dx, K, h, dw, V, K, rows, 256, si, nullptr, rough, TL);
    std::vector<int> small(size_t(rows) * 256);
    CK(cudaMemcpy(small.data(), si, small.size() * 4, cudaMemcpyDeviceToHost));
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
      CK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
      return p;
    };
    auto down_raw = [](const float* p, size_t n) {
      CK(cudaDeviceSynchronize());
      std::vector<float> v(n);
      CK(cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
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
      CK(cudaMemcpy(d_rows, h_rows.data(), h_rows.size() * sizeof(float), cudaMemcpyHostToDevice));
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
      CK(cudaMemcpy(&got_id, d_idx, 4, cudaMemcpyDeviceToHost));
      const Vec gp1 = down(d_p, 1), gm1 = down(d_m, 1);

      // Tie-break: lower vocab id wins and margin == 0.
      std::vector<float> t_row = got_row;
      int* t_ci = reinterpret_cast<int*>(t_row.data());
      t_ci[5] = 400;
      t_ci[12] = 120;
      t_row[kDraftCandCap + 5] = 50.f;
      t_row[kDraftCandCap + 12] = 50.f;
      CK(cudaMemcpy(d_row, t_row.data(), t_row.size() * sizeof(float), cudaMemcpyHostToDevice));
      draft_pick_topk(d_row, kDraftPickFloats, 1, 1, d_idx, nullptr, 0, d_p, d_m);
      int tb_id = -1;
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(&tb_id, d_idx, 4, cudaMemcpyDeviceToHost));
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
      CK(cudaMemcpy(d_Ps, &hPs, sizeof(hPs), cudaMemcpyHostToDevice));
      DevGen* d_Gs = dev<DevGen>(1);
      bool ok_sample = true;
      for (int tc = 0; tc < 4; ++tc) {
        DevGen hGs{};
        hGs.temperature = tc == 0 ? 0.f : (tc == 1 ? 0.7f : (tc == 2 ? 1.0f : 1.3f));
        hGs.top_k = tc == 2 ? 20 : 0;
        hGs.top_p = tc == 3 ? 0.85f : (tc == 1 ? 0.95f : 1.0f);
        hGs.seed = 42ULL + uint64_t(tc) * 997ULL;
        const int pos_add = 1 + tc;
        CK(cudaMemcpy(d_Gs, &hGs, sizeof(hGs), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_srow, s_row.data(), s_row.size() * sizeof(float), cudaMemcpyHostToDevice));
        draft_pick_topk(d_srow, kDraftPickFloats, 1, 1, d_idx, nullptr, 0, d_p, d_m, d_Ps, pos_add, d_Gs);
        int got_tok = -1, ref_tok = -2;
        if (hGs.temperature > 0.f) {
          sample_rows(d_sdense, Vs, Vs, 1, d_Ps, pos_add, d_Gs, nullptr, d_cz, d_ci, d_ref_tok, 0);
          CK(cudaDeviceSynchronize());
          CK(cudaMemcpy(&ref_tok, d_ref_tok, 4, cudaMemcpyDeviceToHost));
        } else {
          ref_tok = best_c;  // cand_i[c] == c, so dense argmax equals best_c
        }
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&got_tok, d_idx, 4, cudaMemcpyDeviceToHost));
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
        CK(cudaMemcpy(one.data(), d_one, one.size() * 4, cudaMemcpyDeviceToHost));
        std::memcpy(was.data(), init.data(), was.size() * 4);
        bool rows_same = true;
        for (int mr : {2, 3, 4, 5, R}) {
          CK(cudaMemcpy(d_all, init.data(), init.size() * 4, cudaMemcpyHostToDevice));
          gemm_sign_rough_add(d_xr, ldx, sh, d_b, Ns, K_s, d_all, ldy, mr, TL);
          CK(cudaDeviceSynchronize());
          CK(cudaMemcpy(all.data(), d_all, all.size() * 4, cudaMemcpyDeviceToHost));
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
        CK(cudaMemcpy(dP[r], &hp, sizeof(hp), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dG[r], &hg, sizeof(hg), cudaMemcpyHostToDevice));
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
  CK(cudaMemcpy(gi.data(), di, gi.size() * 4, cudaMemcpyDeviceToHost));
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
// has alone for 1..16 rows and a round's 17..64 (two, three and four 16-row tiles a weight decode).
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
  CK(cudaMemcpy(dq, q.data(), QB, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(ds, sc.data(), SB, cudaMemcpyHostToDevice));
  float* drs = up(Vec(rs.begin(), rs.end()));

  std::vector<int> ids(V);
  for (int i = 0; i < V; ++i) ids[size_t(i)] = i;
  int* dids = dev<int>(V);
  CK(cudaMemcpy(dids, ids.data(), sizeof(int) * V, cudaMemcpyHostToDevice));
  float* drows = dev<float>(size_t(V) * K);
  embed_fp4(dids, dq, ds, drs, K, drows, V, 0);
  std::vector<float> wf(size_t(V) * K);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(wf.data(), drows, sizeof(float) * wf.size(), cudaMemcpyDeviceToHost));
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
  CK(cudaMemcpy(bits.data(), h.bits, bits.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(scs.data(), h.scales, scs.size() * 2, cudaMemcpyDeviceToHost));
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
      CK(cudaMemcpy(dbuf, buf.data(), sizeof(int) * buf.size(), cudaMemcpyHostToDevice));
      dots_fp4(dq, ds, drs, K, dbuf, dbuf + 2 * cap, reinterpret_cast<float*>(dbuf + cap), ld, cap,
               aligned ? dx : dxu, aligned ? K : ldu, rows, 0);
      std::vector<uint32_t> got(buf.size());
      CK(cudaMemcpy(got.data(), dbuf, sizeof(int) * got.size(), cudaMemcpyDeviceToHost));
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
  CK(cudaMemcpy(gi.data(), di, sizeof(int) * gi.size(), cudaMemcpyDeviceToHost));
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

  // The target's logits from the planes: head_gemm's GEMM for n rows of a round (a wide round's rows in one call past
  // 16, each the bits of the 1..16-row kernels).
  const int most = FLYX_MAX_WIDE_ROWS;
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
  for (const int n : {1, 2, 7, 16, 17, 33, 40, 49, most}) {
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

namespace {

uint32_t f32_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

// A launch of draft_pick_rough_seqs: its sequences (the rows of the launch), the candidates it selects and the best
// it keeps of them, and the launch's scratch.
struct PickSeqsCase {
  int n, want, k;
  int pools;          // the selector's pools the launch's scratch holds (0: none; -1: the tests' own scratch)
  int x_pad = 0;      // floats between the rows of x past K
  bool ties = false;  // V even: a row's best and least rough scores alone, the others twice, an even want-th best tied
};

// What a pick left of a row of the rough scores' buffer: the cells its candidates lie in as the launch listed them
// (indices, exact scores, the count), and each candidate with its exact score's bits, by candidate (those a pick
// marks taken in the row: from its outputs).
struct PickedRow {
  std::vector<float> cells;
  std::vector<std::pair<int, uint32_t>> scored;
  int count = 0;
  bool whole = true;  // no candidate marked taken: the row as the selector and the scores left it
};

PickedRow picked_row(const float* d_row, const std::vector<int>& idx, const std::vector<float>& val, int k) {
  PickedRow p;
  p.cells.resize(2 * kDraftCandCap + 1);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(p.cells.data(), d_row, p.cells.size() * 4, cudaMemcpyDeviceToHost));
  const int* ci = reinterpret_cast<const int*>(p.cells.data());
  p.count = ci[2 * kDraftCandCap];
  for (int c = 0; c < std::min(p.count, kDraftCandCap); ++c) {
    if (ci[c] >= 0) p.scored.push_back({ci[c], f32_bits(p.cells[size_t(kDraftCandCap) + c])});
    else p.whole = false;
  }
  for (int o = 0; o < k; ++o) p.scored.push_back({idx[size_t(o)], f32_bits(val[size_t(o)])});
  std::sort(p.scored.begin(), p.scored.end());
  p.scored.erase(std::unique(p.scored.begin(), p.scored.end()), p.scored.end());
  return p;
}

// draft_pick_rough_seqs on a bf16 head [V][K] against draft_pick_rough of each row alone (each from the same rough
// scores, with the same scratch).  Of every row: as many candidates, the same ones, each with the bits of its exact
// score; the k best and their scores, bit for bit, in the sequence's own outputs and nowhere past them; the margin's
// bits; the probability within 2^-18 of its own launch's (the bound the rounds of several sequences hold a draft's
// probability to: the sum's order is the selector's, another in every launch), and the bits of draft_pick_topk on the
// row the launch left (the same candidates in the same order) wherever the pick left every candidate in place: the
// rows of kDraftCands candidates at most (a pick of more marks the ones it takes in the row).  A row has the
// candidates asked for; with ties more, the want-th best's tie with them, whatever the row's order: its best scores
// are then at its first tokens, where no scanner of the selector reads more of them than it keeps.  The launches: one
// of each kernel whatever the rows where the scratch holds their pools or the selector scans a row in one block,
// else the selector's two for every draft_select_rows rows.
void pick_seqs_head(int V, int K, const std::vector<PickSeqsCase>& cases) {
  std::printf("draft_pick_rough_seqs (%d x %d)\n", V, K);
  seed("draft_pick_rough_seqs", V, K);
  const int ld = std::max(V, kDraftPickFloats);
  constexpr size_t kPoolBytes = 32768;  // a row's pool of the selector that scans it spread over the GPU
  constexpr int kScanners = 1024;       // the selector's scanners of a row: each keeps the best four it reads
  std::vector<uint16_t> wb(size_t(V) * K);  // bf16 weights of 2^-6 to 2^-4, as bits
  for (uint16_t& w : wb) {
    const uint32_t u = rng();
    w = uint16_t((u & 0x8000u) | ((121u + ((u >> 16) % 3u)) << 7) | (u & 0x7Fu));
  }
  bf16* dw = reinterpret_cast<bf16*>(up_plane(wb));
  std::vector<int> order(static_cast<size_t>(V));
  cudaStream_t cap;
  CK(cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking));
  for (const PickSeqsCase& c : cases) {
    const int n = c.n, k = c.k, ldx = K + c.x_pad;
    // A row's rough scores: 0 .. V - 1 in an order of its own, no two the same; with ties the halves of 1 .. V (V
    // even): the best and the least alone, the others twice, so an even want-th best and the next one are the same,
    // and the kScanners best at the row's first tokens (a scanner reads four of those at most: it keeps them).
    std::vector<float> rough(size_t(n) * ld, 0.f);
    for (int r = 0; r < n; ++r) {
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), rng);
      if (c.ties) std::partition(order.begin(), order.end(), [V](int score) { return score >= V - kScanners; });
      for (int v = 0; v < V; ++v)
        rough[size_t(r) * ld + v] = float(c.ties ? (order[size_t(v)] + 1) / 2 : order[size_t(v)]);
    }
    float *dx = up(randv(size_t(n) * ldx)), *d_all = up_plane(rough), *d_one = dev<float>(size_t(ld));
    // Each sequence's outputs with a cell after them that stays as it was; its probability and margin between two.
    const std::vector<int> idx0(size_t(n) * (k + 1), -7);
    const std::vector<float> val0(size_t(n) * (k + 1), -7.f), pm0(size_t(n) * 4, -7.f);
    int *d_idx = up_plane(idx0), *d_i1 = dev<int>(size_t(k));
    float *d_val = up_plane(val0), *d_pm = up_plane(pm0), *d_v1 = dev<float>(size_t(k)), *d_pm1 = dev<float>(2);
    std::vector<PickSeq> seqs;
    for (int r = 0; r < n; ++r)
      seqs.push_back(PickSeq{d_idx + size_t(r) * (k + 1), d_val + size_t(r) * (k + 1), d_pm + 4 * r + 1,
                             d_pm + 4 * r + 2});
    Scratch sc{};
    Launch L = TL;
    if (c.pools >= 0) {
      sc.q8_round_cap = size_t(c.pools) * kPoolBytes;
      if (c.pools) sc.q8 = dev<int8_t>(sc.q8_round_cap);
      L.scratch = &sc;
    }
    const auto pick = [&](const Launch& on) {
      draft_pick_rough_seqs(seqs.data(), n, dx, ldx, dw, V, K, c.want, k, d_all, on);
    };
    const int take = draft_select_rows(L, V, n);
    const bool spread =
        V >= 16384 && L.scratch->q8 && L.scratch->q8_round_cap >= size_t(std::min(take, n)) * kPoolBytes;
    Launch captured = L;
    captured.st = cap;
    const int counted = kernel_launches(cap, [&] { pick(captured); });
    const int expected = (spread ? 2 : 1) * ((n + take - 1) / take) + 2;
    pick(L);
    const std::vector<int> idx = down_i(d_idx, idx0.size());
    const std::vector<uint8_t> val = down_bytes(d_val, val0.size() * 4), pm = down_bytes(d_pm, pm0.size() * 4);
    const auto f32_at = [](const std::vector<uint8_t>& b, size_t i) {
      float f;
      std::memcpy(&f, b.data() + 4 * i, 4);
      return f;
    };
    int cands = 0, scores = 0, best = 0, margins = 0, probs = 0, kept = 0, ordered = 0, same_order = 0;
    int tied = 0, marked = 0;  // rows of more candidates than asked for; of more than kDraftCands
    for (int r = 0; r < n; ++r) {
      const size_t at = size_t(r) * (k + 1);
      std::vector<int> ri(idx.begin() + at, idx.begin() + at + k);
      std::vector<float> rv(static_cast<size_t>(k));
      for (int o = 0; o < k; ++o) rv[size_t(o)] = f32_at(val, at + o);
      const PickedRow got = picked_row(d_all + size_t(r) * ld, ri, rv, k);
      const float prob = f32_at(pm, size_t(4) * r + 1), margin = f32_at(pm, size_t(4) * r + 2);
      kept += idx[at + k] == -7 && f32_at(val, at + k) == -7.f && f32_at(pm, size_t(4) * r) == -7.f &&
              f32_at(pm, size_t(4) * r + 3) == -7.f;
      // the row alone, from the same rough scores
      CK(cudaMemcpy(d_one, rough.data() + size_t(r) * ld, size_t(ld) * 4, cudaMemcpyHostToDevice));
      draft_pick_rough(dx + size_t(r) * ldx, ldx, dw, V, K, 1, c.want, k, d_i1, d_v1, d_one, L, d_pm1, d_pm1 + 1);
      const std::vector<int> i1 = down_i(d_i1, size_t(k));
      const std::vector<uint8_t> v1 = down_bytes(d_v1, size_t(k) * 4), pm1 = down_bytes(d_pm1, 8);
      std::vector<float> rv1(static_cast<size_t>(k));
      for (int o = 0; o < k; ++o) rv1[size_t(o)] = f32_at(v1, size_t(o));
      const PickedRow own = picked_row(d_one, i1, rv1, k);
      bool ids = got.count == own.count && got.count >= c.want && got.scored.size() == own.scored.size();
      for (size_t i = 0; ids && i < own.scored.size(); ++i) ids = got.scored[i].first == own.scored[i].first;
      cands += ids;
      scores += ids && got.scored == own.scored;
      best += ri == i1 && std::memcmp(val.data() + 4 * at, v1.data(), size_t(k) * 4) == 0;
      margins += f32_bits(margin) == f32_bits(f32_at(pm1, 1));
      const float p1 = f32_at(pm1, 0);
      probs += p1 > 0.f && std::fabs(prob - p1) <= std::ldexp(std::max(prob, p1), -18);
      tied += got.count > c.want;
      marked += got.count > kDraftCands;
      // the row as the launch left it, where every candidate lies in place: its best again by a launch of its own
      if (got.whole) {
        ++ordered;
        CK(cudaMemcpy(d_one, got.cells.data(), got.cells.size() * 4, cudaMemcpyHostToDevice));
        draft_pick_topk(d_one, ld, 1, k, d_i1, d_v1, 0, d_pm1, d_pm1 + 1, nullptr, 0, nullptr, kDraftCandCap, &L);
        const std::vector<uint8_t> v2 = down_bytes(d_v1, size_t(k) * 4), pm2 = down_bytes(d_pm1, 8);
        same_order += down_i(d_i1, size_t(k)) == ri &&
                      std::memcmp(val.data() + 4 * at, v2.data(), size_t(k) * 4) == 0 &&
                      f32_bits(f32_at(pm2, 0)) == f32_bits(prob) && f32_bits(f32_at(pm2, 1)) == f32_bits(margin);
      }
    }
    const bool ok = cands == n && scores == n && best == n && margins == n && probs == n && kept == n &&
                    tied == (c.ties ? n : 0) && ordered == n - marked && same_order == ordered && counted == expected;
    std::printf("  %-4s %d sequences, the %d best of %d%s, x rows %d apart, %s: of %d rows the candidates %d, their "
                "exact scores %d, the best and their scores %d, the margin %d (bit for bit), the probability %d "
                "(2^-18), nothing past a sequence's outputs %d; %d rows of more candidates than asked for, %d of "
                "more than %d; the launch's own order: %d of %d rows its bits; %d launches (%d rows a selection, "
                "%s)\n",
                ok ? "ok" : "FAIL", n, k, c.want, c.ties ? " with ties" : "", ldx,
                c.pools < 0 ? "the tests' scratch" : (std::to_string(c.pools) + " pools").c_str(), n, cands, scores,
                best, margins, probs, kept, tied, marked, kDraftCands, same_order, ordered, counted, take,
                spread ? "spread over the GPU" : "a block a row");
    g_fail += !ok;
    for (float* p : {dx, d_all, d_one, d_val, d_pm, d_v1, d_pm1}) CK(cudaFree(p));
    for (int* p : {d_idx, d_i1}) CK(cudaFree(p));
    if (sc.q8) CK(cudaFree(sc.q8));
  }
  CK(cudaStreamDestroy(cap));
  CK(cudaFree(dw));
}

// What draft_pick_rough_seqs refuses, and its kernels' parameters within a round graph's node.
void pick_seqs_bounds() {
  constexpr int V = 300, K = 64, n = 3, k = 4;
  const int ld = std::max(V, kDraftPickFloats);
  seed("draft_pick_rough_seqs bounds");
  bf16* dw = up_bf16(randv(size_t(V) * K, 0.05));
  float *dx = up(randv(size_t(kRoundSeqs + 1) * K)), *d_rough = up(randv(size_t(kRoundSeqs + 1) * ld, 3.0));
  int* d_idx = dev<int>(size_t(kRoundSeqs + 1) * kDraftCands);
  float *d_val = dev<float>(size_t(kRoundSeqs + 1) * kDraftCands), *d_pm = dev<float>(2 * size_t(kRoundSeqs + 1));
  std::vector<PickSeq> seqs;
  for (int r = 0; r <= kRoundSeqs; ++r)
    seqs.push_back(PickSeq{d_idx + size_t(r) * kDraftCands, d_val + size_t(r) * kDraftCands, d_pm + 2 * r,
                           d_pm + 2 * r + 1});
  const auto refuses = [&](int rows, int want, int best) {
    try {
      draft_pick_rough_seqs(seqs.data(), rows, dx, K, dw, V, K, want, best, d_rough, TL);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  const bool ok = refuses(kRoundSeqs + 1, 64, k) && refuses(n, kDraftCands + 1, k) && refuses(n, 8, 9) &&
                  refuses(n, kDraftCands, kDraftSeqsTopk + 1) && !refuses(0, 64, k);
  CK(cudaDeviceSynchronize());
  std::printf("  %-4s draft_pick_rough_seqs: %d sequences, more than %d candidates, more best than candidates and "
              "more than a warp's %d refused; no sequence: nothing launched\n",
              ok ? "ok" : "FAIL", kRoundSeqs + 1, kDraftCands, kDraftSeqsTopk);
  g_fail += !ok;
  cudaStream_t cap;
  CK(cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking));
  Launch captured = TL;
  captured.st = cap;
  expect_graph_params("draft_pick_rough_seqs", launched_kernels(cap, [&] {
                        draft_pick_rough_seqs(seqs.data(), n, dx, K, dw, V, K, 64, k, d_rough, captured);
                      }));
  CK(cudaStreamDestroy(cap));
  for (float* p : {dx, d_rough, d_val, d_pm}) CK(cudaFree(p));
  CK(cudaFree(d_idx));
  CK(cudaFree(dw));
}

}  // namespace

// draft_pick_rough_seqs (a draft step's pick for the sequences at it): one case, three sequences on a head of more
// tokens than the selector scans in one block.  The shapes: test_draft_pick_seqs_shapes.
void test_draft_pick_seqs() {
  pick_seqs_head(20000, 128, {{3, 128, 16, -1}});
  pick_seqs_bounds();
}

// The shapes of draft_pick_rough_seqs: 1 to kRoundSeqs sequences; a head the selector scans in one block a row (the
// tiny models') and heads it scans spread over the GPU, the launch's scratch holding the pools of every row, of some
// (three, one) and of none; the model tests' 16 best of 64 and a real head's of 256; on a head of each kind ties at
// the last candidate, which comes with its tie (101 candidates of the 100 asked for, and 257 of 256: a pick of more
// than kDraftCands); head widths of one pass of the exact scores' loads and of two (5120), a width that is no
// multiple of 8 and rows of x that are no multiple of 4 floats apart (the scores a value at a time); a real
// vocabulary.
void test_draft_pick_seqs_shapes() {
  std::vector<PickSeqsCase> rows;
  for (int n = 1; n <= kRoundSeqs; ++n) rows.push_back({n, 64, 16, -1});
  rows.push_back({5, 256, 16, -1, 0, true});
  rows.push_back({7, 100, 1, -1, 0, true});
  pick_seqs_head(512, 64, rows);  // a tiny model's head: a block a row
  rows.clear();
  const int pools[4] = {16, 3, 1, 0};  // the scratch's pools: every row's, some rows', none
  for (int n = 1; n <= kRoundSeqs; ++n) rows.push_back({n, 256, 16, pools[n % 4]});
  rows.push_back({kRoundSeqs, 256, 16, -1});
  rows.push_back({5, 256, 16, 3, 0, true});
  rows.push_back({7, 100, 1, 16, 0, true});
  rows.push_back({kRoundSeqs, 256, kDraftSeqsTopk, 16});
  pick_seqs_head(20000, 512, rows);
  pick_seqs_head(4096, 5120, {{2, 256, 16, -1}, {kRoundSeqs, 256, 16, 0}});       // two passes of the scores' loads
  pick_seqs_head(18000, 100, {{3, 128, 16, 16}, {kRoundSeqs, 128, 16, 3}});       // K % 8 != 0
  pick_seqs_head(18000, 256, {{3, 128, 16, 16, 3}, {kRoundSeqs, 128, 16, 1, 1}});  // x rows 259 and 257 floats apart
  pick_seqs_head(151936, 64, {{2, 256, 16, 16}, {kRoundSeqs, 256, 16, 16}, {kRoundSeqs, 256, 16, 8}});
}

}  // namespace flyx::optest
