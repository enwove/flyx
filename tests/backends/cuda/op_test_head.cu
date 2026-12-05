// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: the output head: certified, FP8, W12, the drafts' pick.
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {
namespace {
// The same float32 bits in a and b (n of them; -0 and +0 differ).
bool same_bits(const float* a, const float* b, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<float> x(n), y(n);
  CK(cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost));
  return std::memcmp(x.data(), y.data(), n * 4) == 0;
}
void check_bits(const std::string& what, bool ok) {
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
// gemm_skinny3 over 1..64 rows, 16 at a time: every row the head's 1..16-row bits.
void skinny_16s(const float* x, int K, const bf16* W, int N, float* y, int rows) {
  for (int r0 = 0; r0 < rows; r0 += 16)
    gemm_skinny3(x + size_t(r0) * K, K, W, N, K, y + size_t(r0) * N, N, std::min(16, rows - r0), false, TL);
}
// head_certify's scratch for up to `rows` rows of a vocabulary of V.
CertScratch cert_scratch(int V, int rows) {
  CertScratch cs;
  cs.norms = dev<float>(2 * size_t(rows));
  cs.key = dev<int>(size_t(rows));
  cs.cols = dev<int>(size_t(V));
  cs.count = dev<int>(1);
  cs.wmax = dev<float>(size_t(rows) * size_t((V + 31) / 32));
  cs.widx = dev<int>(size_t(rows) * size_t((V + 31) / 32));
  cs.cand = dev<int>(size_t(rows) * kCertCands);
  cs.clist = dev<int>(size_t(rows) * kCertCands);
  cs.cnum = dev<int>(1);
  cs.mark = dev<int>(size_t(V));  // zeroed
  cs.full = dev<int>(1);
  return cs;
}
void free_cert_scratch(const CertScratch& cs) {
  for (void* p : {(void*)cs.norms, (void*)cs.key, (void*)cs.cols, (void*)cs.count, (void*)cs.wmax, (void*)cs.widx,
                  (void*)cs.cand, (void*)cs.clist, (void*)cs.cnum, (void*)cs.mark, (void*)cs.full})
    CK(cudaFree(p));
}
}  // namespace

// The FP8 output head (option head_fp8): codes as the host rounds them, the
// product against float64 of the rounded weights, the same bits for a row
// whatever rows run with it (1..64, every configuration).
// The certified head: after gemm_fp8_skinny and head_certify,
// every finite entry holds gemm_skinny3's bits and each row's largest entry
// (lowest index on ties) is gemm_skinny3's over the whole vocabulary, for 1 to
// 64 rows (a batch's: the survivors of all of them).  The
// weights hold exact duplicate rows (ties) and rows one bf16 step apart
// (near ties), and some activation rows point at them. On these inputs the
// score differences fit within ||x|| coef even before the input rounding term.
void test_head_cert(int V, int K) {
  std::printf("certified head (%d x %d)\n", V, K);
  seed("certified head", V, K);
  Vec w = randv(size_t(V) * K, 0.05);
  std::vector<uint16_t> wb(w.size());
  for (size_t i = 0; i < w.size(); ++i) wb[i] = to_bf16(w[i]);
  for (int d = 0; d < 32; ++d) {  // rows 64 d + 1 = 64 d (a tie); rows 64 d + 3 = 64 d + 2 but one step in one weight
    const size_t a = size_t(64 * d) * K;
    std::copy(wb.begin() + a, wb.begin() + a + K, wb.begin() + a + K);
    std::copy(wb.begin() + a + 2 * K, wb.begin() + a + 3 * K, wb.begin() + a + 3 * K);
    wb[a + 3 * K + d % K] += 1;
  }
  bf16* dw = dev<bf16>(wb.size());
  CK(cudaMemcpy(dw, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
  uint8_t* dq = dev<uint8_t>(size_t(V) * K);
  float *drs = dev<float>(V), *coef = dev<float>(2 * V);
  quantize_fp8_rows(dw, V, K, dq, drs, 0);
  head_cert_coef(dw, dq, drs, V, K, coef, 0);
  const std::vector<float> cf = [&] {
    Vec c = down(coef, V);
    return std::vector<float>(c.begin(), c.end());
  }();
  const CertScratch cs = cert_scratch(V, 64);
  for (int rows : {1, 5, 16, 40, 64}) {
    Vec x = randv(size_t(rows) * K);
    for (int r = 0; r < rows; r += 2)  // point at a tied or nearly tied pair: their scores lead
      for (int k = 0; k < K; ++k) x[size_t(r) * K + k] += 40.0 * from_bf16(wb[size_t(64 * (r / 2) + (r & 2)) * K + k]);
    float *dx = up(x), *full = dev<float>(size_t(rows) * V), *got = dev<float>(size_t(rows) * V);
    skinny_16s(dx, K, dw, V, full, rows);
    gemm_fp8_skinny(dx, K, dq, drs, V, K, got, V, rows, false, TL);
    const Vec approx = down(got, size_t(rows) * V);
    head_certify(dx, K, dw, coef, V, K, got, V, rows, cs, nullptr, 0, TL);
    const Vec f = down(full, size_t(rows) * V), c = down(got, size_t(rows) * V);
    const int survivors = down_i(cs.count, 1)[0];
    bool bound = true, bits = true, choice = true;
    for (int r = 0; r < rows; ++r) {
      double n2 = 0;
      for (int k = 0; k < K; ++k) n2 += x[size_t(r) * K + k] * x[size_t(r) * K + k];
      int bf = 0, bc = 0;
      for (int n = 0; n < V; ++n) {
        const size_t i = size_t(r) * V + n;
        bound &= std::fabs(f[i] - approx[i]) <= std::sqrt(n2) * cf[n];
        const float fv = float(f[i]), cv = float(c[i]);
        bits &= std::isinf(cv) ? cv < 0 : std::memcmp(&fv, &cv, 4) == 0;
        if (f[i] > f[size_t(r) * V + bf]) bf = n;
        if (c[i] > c[size_t(r) * V + bc]) bc = n;
      }
      choice &= bf == bc;
    }
    bool configs = true;  // both of gemm_skinny_cols' configurations on the survivors: the same bits
    for (int cfg : {0, 1}) {
      CK(cudaMemcpy(full, got, size_t(rows) * V * 4, cudaMemcpyDeviceToDevice));
      gemm_skinny_cols_cfg(cfg, dx, K, dw, K, cs.cols, cs.count, full, V, rows, TL);
      configs &= same_bits(full, got, size_t(rows) * V);
    }
    const std::string tag = std::to_string(rows) + " rows, " + std::to_string(survivors) + " survivors";
    std::printf("  %-4s %-48s\n", bound ? "ok" : "FAIL", ("the bound holds at every entry, " + tag).c_str());
    std::printf("  %-4s %-48s\n", bits ? "ok" : "FAIL", "survivors: gemm_skinny3's bits, the others -inf");
    std::printf("  %-4s %-48s\n", choice ? "ok" : "FAIL", "every row's choice is gemm_skinny3's");
    std::printf("  %-4s %-48s\n", configs ? "ok" : "FAIL", "both configurations of the survivors: the same bits");
    g_fail += !bound + !bits + !choice + !configs;
  }
}

void test_head_cert_input_rounding() {
  std::printf("certified head with aligned bf16 rounding errors\n");
  constexpr int V = 2, K = 256;
  Vec w(V * K);
  std::fill_n(w.begin(), 128, 1.);
  std::fill_n(w.begin() + 128, 128, -1.);
  bf16* dw = up_bf16(w);
  uint8_t* dq = dev<uint8_t>(V * K);
  float *drs = dev<float>(V), *coef = dev<float>(2 * V);
  quantize_fp8_rows(dw, V, K, dq, drs, 0);
  head_cert_coef(dw, dq, drs, V, K, coef, 0);

  // A's three runs round to 1, 129/128 and 1. Its screening score for token 0 is -0.625.
  // B equals token 0's weight row, so it keeps token 0 for both rows in a two-row launch.
  Vec x(4 * K);  // [A, B, A, -A] supplies both orders and the opposite rounding error.
  std::fill_n(x.begin(), 128, 1028. / 1024.);
  std::fill_n(x.begin() + 128, 80, 1029. / 1024.);
  std::fill_n(x.begin() + 208, 48, 1022. / 1024.);
  std::copy_n(w.begin(), K, x.begin() + K);
  std::copy_n(x.begin(), K, x.begin() + 2 * K);
  for (int k = 0; k < K; ++k) x[3 * K + k] = -x[k];
  float *dx = up(x), *full = dev<float>(V), *logits = dev<float>(2 * V);
  const CertScratch cs = cert_scratch(V, 2);
  auto certified_scores = [&](const float* rows_begin, int rows, int row) {
    gemm_fp8_skinny(rows_begin, K, dq, drs, V, K, logits, V, rows, false, TL);
    head_certify(rows_begin, K, dw, coef, V, K, logits, V, rows, cs, nullptr, 0, TL);
    return down(logits + row * V, V);
  };
  auto check_alone = [&](const float* row, const char* name, double token0_score) {
    gemm_skinny3(row, K, dw, V, K, full, V, 1, false, TL);
    const Vec f = down(full, V), c = certified_scores(row, 1, 0);
    expect(std::string(name) + " full-head scores", f, {token0_score, 0.}, 0);
    const int full_choice = ops::argmax(f.data(), V), choice = ops::argmax(c.data(), V);
    const bool exact = choice == full_choice && c[choice] == f[full_choice];
    std::printf("  %-4s %s alone matches the full head's choice and score (certified %d, full %d)\n",
                exact ? "ok" : "FAIL", name, choice, full_choice);
    g_fail += !exact;
    return c;
  };
  const Vec alone = check_alone(dx, "A", 0.203125);
  const int alone_choice = ops::argmax(alone.data(), V);
  for (int a_row : {0, 1}) {
    const Vec batched = certified_scores(dx + a_row * K, 2, a_row);
    const int choice = ops::argmax(batched.data(), V);
    const bool same = choice == alone_choice && batched[choice] == alone[alone_choice];
    std::printf("  %-4s %-48s (batched %d, alone %d)\n", same ? "ok" : "FAIL",
                a_row == 0 ? "A in [A, B] matches A alone" : "A in [B, A] matches A alone", choice, alone_choice);
    g_fail += !same;
  }
  // For -A, token 0's screening score is too high. Its lower bound must leave token 1 eligible.
  check_alone(dx + 3 * K, "-A", -0.203125);
  for (float* p : {dx, full, logits, drs, coef}) CK(cudaFree(p));
  free_cert_scratch(cs);
  CK(cudaFree(dw));
  CK(cudaFree(dq));
}

// The certified head's sampled rows.  Sequences of 1 to 16 rows, each sampling with its own G (top_k 1, 20 or 64;
// T 1e-3, 0.7, 1, 2 or 1e-40, a subnormal one; its own seed and position), a greedy one beside them, in one launch
// (34 rows: gemm_skinny_cols past 16 rows) in either batch order, and each sequence in a launch of its own (1 to 16
// rows, as a session's round alone): after gemm_fp8_skinny and head_certify every row's token (choose_rows) is the
// full head's (gemm_skinny3's logits), every finite entry gemm_skinny3's bits, each launch pruning some.  Each row
// leans on 80 weight rows at falling strengths, so its largest 64 logits sit among them, close together.
void test_head_cert_sampled(int V, int K) {
  std::printf("certified head, sampled rows (%d x %d)\n", V, K);
  seed("certified head sampled", V, K);
  Vec w = randv(size_t(V) * K, 0.05);
  std::vector<uint16_t> wb(w.size());
  for (size_t i = 0; i < w.size(); ++i) wb[i] = to_bf16(w[i]);
  bf16* dw = dev<bf16>(wb.size());
  CK(cudaMemcpy(dw, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
  uint8_t* dq = dev<uint8_t>(size_t(V) * K);
  float *drs = dev<float>(V), *coef = dev<float>(2 * V);
  quantize_fp8_rows(dw, V, K, dq, drs, 0);
  head_cert_coef(dw, dq, drs, V, K, coef, 0);
  struct Seq {
    int rows, position;
    bool sampled;
  };
  const std::vector<Seq> seqs = {{5, 100, true}, {16, 2000, true}, {1, 7, true}, {3, 50, false}, {9, 333, true}};
  int total = 0;
  std::vector<Vec> xs;
  for (size_t i = 0; i < seqs.size(); ++i) {
    total += seqs[i].rows;
    Vec x = randv(size_t(seqs[i].rows) * K, 0.3);
    for (int r = 0; r < seqs[i].rows; ++r)
      for (int j = 0; j < 80; ++j) {
        const size_t t = (7919u * (i * 997 + size_t(r) * 80 + size_t(j)) + 13) % size_t(V);
        const double a = 30.0 * std::exp(-0.03 * j);
        for (int k = 0; k < K; ++k) x[size_t(r) * K + k] += a * from_bf16(wb[t * K + k]);
      }
    xs.push_back(x);
  }
  float *dx = dev<float>(size_t(total) * K), *full = dev<float>(size_t(total) * V);
  float *got = dev<float>(size_t(total) * V), *cz = dev<float>(size_t(total) * V);
  float* argv = dev<float>(size_t(total) * size_t((V + 4095) / 4096));
  int *ci = dev<int>(size_t(total) * V), *argi = dev<int>(size_t(total) * size_t((V + 4095) / 4096));
  int *want = dev<int>(total), *have = dev<int>(total);
  const CertScratch cs = cert_scratch(V, 64);
  std::vector<DevParams*> P;
  for (const Seq& q : seqs) P.push_back(params(q.position));
  struct Gen {
    float T;
    int top_k;
  };
  std::vector<Gen> gens;
  for (float T : {1e-3f, 0.7f, 1.f, 2.f, 1e-40f})
    for (int k : {1, 20, 64}) gens.push_back({T, k});
  long differ = 0, tokens = 0, raised = 0, sampled_rows = 0;
  long pruned[2] = {};  // in one launch, each sequence alone
  bool bits = true, marks_clear = true, keys_below = true;
  for (const bool reversed : {false, true}) {
    std::vector<size_t> order(seqs.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = reversed ? order.size() - 1 - i : i;
    std::vector<int> first(seqs.size());
    for (size_t i = 0, at = 0; i < order.size(); ++i) {
      first[order[i]] = int(at);
      CK(cudaMemcpy(dx + at * K, as_f32(xs[order[i]]).data(), xs[order[i]].size() * 4, cudaMemcpyHostToDevice));
      at += size_t(seqs[order[i]].rows);
    }
    skinny_16s(dx, K, dw, V, full, total);
    const Vec f = down(full, size_t(total) * V);
    for (size_t c = 0; c < gens.size(); ++c) {
      std::vector<DevGen*> G;
      for (size_t i = 0; i < seqs.size(); ++i)
        G.push_back(seqs[i].sampled ? gen_params(gens[c].T, 1.f, gens[c].top_k, 31 + c + 7 * i)
                                    : gen_params(0.f, 1.f, 0, 0));
      // The screen and the certified head of `rows` rows from row r0 (sampled: its sampled sequences, their rows
      // counted from r0), the marks cleared after it.
      auto certify = [&](size_t r0, int rows, const std::vector<CertSeq>& sampled) {
        gemm_fp8_skinny(dx + r0 * K, K, dq, drs, V, K, got + r0 * V, V, rows, false, TL);
        head_certify(dx + r0 * K, K, dw, coef, V, K, got + r0 * V, V, rows, cs, sampled.data(), int(sampled.size()),
                     TL);
        const auto marks = down_i(cs.mark, V);
        marks_clear &= std::all_of(marks.begin(), marks.end(), [](int m) { return m == 0; });
      };
      // Sequence i's sampled rows' keys (from key[key_row0]: its first row in the launch) at most their top_k-th
      // largest scores.
      auto keys_of = [&](size_t i, int key_row0) {
        if (!seqs[i].sampled) return;
        const auto keys = down_i(cs.key + key_row0, seqs[i].rows);
        for (int j = 0; j < seqs[i].rows; ++j) {
          const int r = first[i] + j;
          std::vector<double> row(f.begin() + std::ptrdiff_t(size_t(r) * V),
                                  f.begin() + std::ptrdiff_t(size_t(r + 1) * V));
          std::nth_element(row.begin(), row.begin() + (gens[c].top_k - 1), row.end(),
                           [](double x, double y) { return x > y; });
          const int kb = keys[size_t(j)];
          const int bits_of_key = kb >= 0 ? kb : kb ^ 0x7FFFFFFF;
          float key;
          std::memcpy(&key, &bits_of_key, 4);
          keys_below &= double(key) <= row[size_t(gens[c].top_k - 1)];
          raised += double(key) > row[size_t(gens[c].top_k - 1)] - 0.5;  // the second key: near L_k
          ++sampled_rows;
        }
      };
      for (const bool alone : {false, true}) {
        if (!alone) {
          std::vector<CertSeq> sampled;
          for (size_t i = 0; i < seqs.size(); ++i)
            if (seqs[i].sampled) sampled.push_back({G[i], first[i], seqs[i].rows});
          certify(0, total, sampled);
          for (size_t i = 0; i < seqs.size(); ++i) keys_of(i, first[i]);
        } else {
          for (size_t i = 0; i < seqs.size(); ++i) {
            std::vector<CertSeq> own;
            if (seqs[i].sampled) own.push_back({G[i], 0, seqs[i].rows});
            certify(size_t(first[i]), seqs[i].rows, own);
            keys_of(i, 0);
          }
        }
        for (size_t i = 0; i < seqs.size(); ++i) {
          const size_t at = size_t(first[i]);
          choose_rows(full + at * V, V, V, seqs[i].rows, P[i], 1, G[i], nullptr, cz + at * V, ci + at * V, argv,
                      argi, want + at, 0);
          choose_rows(got + at * V, V, V, seqs[i].rows, P[i], 1, G[i], nullptr, cz + at * V, ci + at * V, argv,
                      argi, have + at, 0);
        }
        const auto a = down_i(want, total), b = down_i(have, total);
        for (int r = 0; r < total; ++r) differ += a[size_t(r)] != b[size_t(r)];
        tokens += total;
        const Vec g = down(got, size_t(total) * V);
        for (size_t e = 0; e < g.size(); ++e) {
          const float fv = float(f[e]), gv = float(g[e]);
          bits &= std::isinf(gv) ? gv < 0 : std::memcmp(&fv, &gv, 4) == 0;
          pruned[alone ? 1 : 0] += std::isinf(gv) && !std::isinf(fv);
        }
      }
      for (DevGen* p : G) CK(cudaFree(p));
    }
  }
  check_bits("every row's token the full head's: " + std::to_string(differ) + " of " + std::to_string(tokens) +
                 " differ (" + std::to_string(gens.size()) +
                 " samplings, both batch orders, in one launch and each sequence alone)",
             differ == 0);
  check_bits("finite entries gemm_skinny3's bits, " + std::to_string(pruned[0]) + " entries pruned in one launch, " +
                 std::to_string(pruned[1]) + " each sequence alone",
             bits && pruned[0] > 0 && pruned[1] > 0);
  check_bits("each sampled row's key at most its top_k-th largest score, " + std::to_string(raised) + " of " +
                 std::to_string(sampled_rows) + " within 0.5 of it",
             keys_below && raised > 0);
  check_bits("the candidates' marks cleared after every launch", marks_clear);
  for (DevParams* p : P) CK(cudaFree(p));
  for (float* p : {dx, full, got, cz, argv, drs, coef}) CK(cudaFree(p));
  for (int* p : {ci, argi, want, have}) CK(cudaFree(p));
  free_cert_scratch(cs);
  CK(cudaFree(dw));
  CK(cudaFree(dq));
}

// The certificate where z ties across different logits.  Every row is e_0 (a one in its first input), so a token's
// score is its weight in column 0 exactly, and the screen is the exact scores with no radius (coef 0: the bound holds
// exactly), so a sampled row's key is L_k itself (each of the 41 leading tokens in a warp of its own).  Token 0 scores
// 2^20, tokens 1..40 1 + j / 128 (j = 0..39), the rest -2^20: fl(L - 2^20) rounds to sixteenths, so the 40 tie in z
// in runs, and at T = 2^20 they are candidates near the top one (z about -1).  At a cut with run members below it
// k_sample keeps those, which do not survive: the certificate refuses the row and every column is scored (the
// fallback: every entry the full head's bits); at a cut no float below ties with, it certifies the row.  A subnormal
// T (its division) on scores of subnormal steps below 0: certified.  Rows of several sequences, more than 16 and
// fewer; every token the full head's.
void test_head_cert_ties() {
  std::printf("certified head, sampled rows with z tied across the cut\n");
  constexpr int V = 4096, K = 256;
  const float big = 1048576.f, T_big = 1048576.f;
  std::vector<float> col0(V, -big);  // column 0 of the weights: the scores of e_0
  col0[0] = big;
  for (int j = 0; j < 40; ++j) col0[size_t(32 * (j + 1))] = 1.f + float(j) / 128.f;
  std::vector<float> sub(V, -1.f);  // the subnormal T's rows: 0 and 40 scores of subnormal steps below it
  sub[0] = 0.f;
  for (int j = 0; j < 40; ++j) sub[size_t(32 * (j + 1))] = -float(40 - j) * std::ldexp(1.f, -133);
  // The cuts: z of the k-th largest score (float32, as the kernels scale it) against the scores below it
  auto zk = [&](const std::vector<float>& c, int k, float T, int* tied_below, bool* bottom) {
    std::vector<float> top(c);
    std::sort(top.begin(), top.end(), [](float a, float b) { return a > b; });
    const float m = top[0], L = top[size_t(k - 1)], invT = 1.f / T;
    auto z = [&](float l) { return std::isinf(invT) ? (l - m) / T : (l - m) * invT; };
    *tied_below = 0;
    for (float l : c) *tied_below += l < L && z(l) == z(L);
    *bottom = z(std::nextafter(L, -INFINITY)) != z(L);
  };
  int cut_tied = 0, cut_bottom = 0;  // a cut of 20 with run members below it, a cut at the bottom of its run
  for (int k = 2; k <= 41; ++k) {
    int tied;
    bool bottom;
    zk(col0, k, T_big, &tied, &bottom);
    if (tied > 0 && !cut_tied) cut_tied = k;
    if (bottom && tied == 0 && !cut_bottom) cut_bottom = k;
  }
  int sub_tied;
  bool sub_bottom;
  zk(sub, 20, 1e-40f, &sub_tied, &sub_bottom);
  const bool cuts = cut_tied > 0 && cut_bottom > 0 && sub_tied == 0 && sub_bottom;
  std::printf("  %-4s cuts: top_k %d with run members below the cut, %d at its run's bottom\n", cuts ? "ok" : "FAIL",
              cut_tied, cut_bottom);
  g_fail += !cuts;
  if (!cuts) return;
  // The weights: column 0 the scores (bf16: these are bf16 values), the rest small; row 0 of a second copy the
  // subnormal T's scores.
  std::vector<uint16_t> wb(size_t(2) * V * K, 0);
  bool exact = true;  // every score a bf16 value
  for (int n = 0; n < V; ++n) {
    wb[size_t(n) * K] = to_bf16(col0[size_t(n)]);
    wb[size_t(V + n) * K] = to_bf16(sub[size_t(n)]);
    exact &= from_bf16(wb[size_t(n) * K]) == col0[size_t(n)] && from_bf16(wb[size_t(V + n) * K]) == sub[size_t(n)];
    for (int k = 1; k < K; ++k) wb[size_t(n) * K + k] = wb[size_t(V + n) * K + k] = to_bf16(1e-3 * (k % 7));
  }
  check_bits("the scores bf16 values", exact);
  if (!exact) return;
  bf16* dw = dev<bf16>(wb.size());
  CK(cudaMemcpy(dw, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
  float* zero = dev<float>(2 * V);
  CK(cudaMemset(zero, 0, 2 * V * 4));
  struct Seq {
    int rows, top_k;
    float T;
    bool sub, refused;  // the subnormal T's weights; the certificate refuses it
  };
  const std::vector<Seq> seqs = {{8, cut_tied, T_big, false, true},
                                 {6, cut_bottom, T_big, false, false},
                                 {3, 0, 0.f, false, false},
                                 {5, 20, 1e-40f, true, false}};
  const int most = 22;
  Vec e0(size_t(most) * K, 0.0);
  for (int r = 0; r < most; ++r) e0[size_t(r) * K] = 1.0;
  float* dx = up(e0);
  float *full = dev<float>(size_t(most) * V), *got = dev<float>(size_t(most) * V), *cz = dev<float>(size_t(most) * V);
  float* argv = dev<float>(size_t(most));
  int *ci = dev<int>(size_t(most) * V), *argi = dev<int>(size_t(most)), *want = dev<int>(most), *have = dev<int>(most);
  const CertScratch cs = cert_scratch(V, 64);
  long differ = 0, tokens = 0, wrong_verdicts = 0;
  bool bits = true;
  // a launch of the sequences listed (their rows in that order), sampled ones of seeds `seed` on
  auto launch = [&](const std::vector<size_t>& which, uint64_t seed) {
    int total = 0;
    std::vector<int> first;
    for (size_t i : which) first.push_back(total), total += seqs[i].rows;
    // the sequences' scores: their weights' column 0 (each sequence's rows their own copy's)
    for (size_t q = 0; q < which.size(); ++q) {
      const bf16* wq = dw + (seqs[which[q]].sub ? size_t(V) * K : 0);
      gemm_skinny3(dx, K, wq, V, K, full + size_t(first[q]) * V, V, seqs[which[q]].rows, false, TL);
    }
    CK(cudaMemcpy(got, full, size_t(total) * V * 4, cudaMemcpyDeviceToDevice));  // the screen: the exact scores
    std::vector<DevGen*> G;
    std::vector<DevParams*> P;
    std::vector<CertSeq> sampled;
    bool refused = false;
    for (size_t q = 0; q < which.size(); ++q) {
      const Seq& s = seqs[which[q]];
      G.push_back(gen_params(s.T, 1.f, s.top_k, seed + q));
      P.push_back(params(int(100 * q + seed % 97)));
      if (s.T > 0.f) sampled.push_back({G.back(), first[q], s.rows});
      refused |= s.refused;
    }
    // one weight copy a launch: the subnormal T's sequence alone launches on its own copy
    const bool sub = seqs[which[0]].sub;
    head_certify(dx, K, dw + (sub ? size_t(V) * K : 0), zero, V, K, got, V, total, cs, sampled.data(),
                 int(sampled.size()), TL);
    const int fallback = down_i(cs.full, 1)[0];
    wrong_verdicts += (fallback == V) != refused;
    for (size_t q = 0; q < which.size(); ++q) {
      const size_t at = size_t(first[q]);
      choose_rows(full + at * V, V, V, seqs[which[q]].rows, P[q], 1, G[q], nullptr, cz + at * V, ci + at * V,
                  argv, argi, want + at, 0);
      choose_rows(got + at * V, V, V, seqs[which[q]].rows, P[q], 1, G[q], nullptr, cz + at * V, ci + at * V, argv,
                  argi, have + at, 0);
    }
    const auto a = down_i(want, total), b = down_i(have, total);
    for (int r = 0; r < total; ++r) differ += a[size_t(r)] != b[size_t(r)];
    tokens += total;
    if (fallback == V) bits &= same_bits(got, full, size_t(total) * V);
    for (DevGen* p : G) CK(cudaFree(p));
    for (DevParams* p : P) CK(cudaFree(p));
  };
  for (uint64_t seed = 1; seed <= 24; ++seed) {
    launch({0}, seed);           // the refused row alone: 8 rows
    launch({1}, seed);           // the certified one alone
    launch({3}, seed);           // the subnormal T
    launch({0, 1, 2}, seed);     // 17 rows: refused, certified and greedy rows in one launch
    launch({2, 1, 0}, seed);     // the other order
  }
  check_bits("every row's token the full head's: " + std::to_string(differ) + " of " + std::to_string(tokens) +
                 " differ",
             differ == 0);
  check_bits("refused exactly where a cut has ties below it: " + std::to_string(wrong_verdicts) + " wrong",
             wrong_verdicts == 0);
  check_bits("the fallback: every entry the full head's bits", bits);
  for (float* p : {dx, full, got, cz, argv, zero}) CK(cudaFree(p));
  for (int* p : {ci, argi, want, have}) CK(cudaFree(p));
  free_cert_scratch(cs);
  CK(cudaFree(dw));
}

void test_gemm_fp8(int N, int K) {
  std::printf("FP8 head GEMM (%d x %d)\n", N, K);
  seed("fp8 head", N, K);
  Vec w = randv(size_t(N) * K, 0.05);
  std::vector<uint16_t> wb(w.size());
  for (size_t i = 0; i < w.size(); ++i) wb[i] = to_bf16(w[i]), w[i] = from_bf16(wb[i]);
  bf16* dw = dev<bf16>(wb.size());
  CK(cudaMemcpy(dw, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
  uint8_t* dq = dev<uint8_t>(size_t(N) * K);
  float* drs = dev<float>(N);
  quantize_fp8_rows(dw, N, K, dq, drs, 0);
  std::vector<uint8_t> q(size_t(N) * K);
  std::vector<float> rs(N);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(q.data(), dq, q.size(), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(rs.data(), drs, N * 4, cudaMemcpyDeviceToHost));
  bool same = true;
  std::vector<double> wq(size_t(N) * K);
  for (int n = 0; n < N; ++n) {
    float amax = 0.f;
    for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(float(w[size_t(n) * K + k])));
    const float r = amax > 0.f ? amax / 448.f : 1.f;
    same = same && std::memcmp(&r, &rs[n], 4) == 0;
    for (int k = 0; k < K; ++k) {
      const uint8_t c = uint8_t(__nv_cvt_float_to_fp8(float(w[size_t(n) * K + k]) / r, __NV_SATFINITE, __NV_E4M3));
      same = same && c == q[size_t(n) * K + k];
      const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(c), __NV_E4M3);
      wq[size_t(n) * K + k] = double(__half2float(__half(hr))) * r;
    }
  }
  std::printf("  %-4s %-48s\n", same ? "ok" : "FAIL", "codes and row scales as the host rounds them");
  if (!same) ++g_fail;
  // where K % 256 == 0 the rows enter as bf16 (k_gemm_fp8_sliced), else as three bf16 parts (exact)
  const bool bf_rows = K % 256 == 0;
  for (int rows : {1, 5, 16, 24, 40, 64}) {
    Vec x = randv(size_t(rows) * K), want(size_t(rows) * N);
    for (int r = 0; r < rows; ++r)
      for (int n = 0; n < N; ++n) {
        double a = 0;
        for (int k = 0; k < K; ++k) {
          const double xv = bf_rows ? from_bf16(to_bf16(x[size_t(r) * K + k])) : x[size_t(r) * K + k];
          a += xv * wq[size_t(n) * K + k];
        }
        want[size_t(r) * N + n] = a;
      }
    float *dx = up(x), *dy = dev<float>(want.size()), *d16 = dev<float>(want.size());
    gemm_fp8_skinny(dx, K, dq, drs, N, K, dy, N, rows, false, TL);
    const Vec got = down(dy, want.size());
    const std::string tag = "rows " + std::to_string(rows);
    expect(tag + ": product of the rounded weights", got, want, 2e-5);
    // 16 rows at a time, the 1..16-row kernels: every row's bits, whatever the rows beside it and the configuration
    for (int r0 = 0; r0 < rows; r0 += 16)
      gemm_fp8_skinny(dx + size_t(r0) * K, K, dq, drs, N, K, d16 + size_t(r0) * N, N, std::min(16, rows - r0), false,
                      TL);
    check_bits(tag + ": the bits of 16 rows at a time", same_bits(dy, d16, want.size()));
    if (bf_rows)
      for (int cfg = 0; cfg < kFp8Configs; ++cfg) {
        CK(cudaMemset(dy, 0xff, want.size() * 4));
        gemm_fp8_skinny_cfg(cfg, dx, K, dq, drs, N, K, dy, N, rows, false, TL);
        check_bits(tag + ", configuration " + std::to_string(cfg) + ": the same bits", same_bits(dy, d16, want.size()));
      }
    const int r = rows / 2;  // a row alone gives the bits it got with the others
    gemm_fp8_skinny(dx + size_t(r) * K, K, dq, drs, N, K, dy, N, 1, false, TL);
    check_bits(tag + ": row " + std::to_string(r) + " alone, the bits it gets among them",
               same_bits(dy, d16 + size_t(r) * N, N));
    for (float* p : {dx, dy, d16}) CK(cudaFree(p));
  }
}

// W12 (the head's lossless 12-bit copy): every weight decodes to its bf16
// bits, escapes included (zeros, denormals, exponents outside the row's
// window, in-window weights whose code is the marker), and the GEMM gives the
// bits of the head's bf16 GEMM (gemm_skinny3) for every row count and configuration.
void test_gemm_w12(int N, int K) {
  std::printf("W12 head GEMM (%d x %d)\n", N, K);
  seed("w12 head", N, K);
  Vec w = randv(size_t(N) * K, 0.05);
  std::vector<uint16_t> wb(w.size());
  for (size_t i = 0; i < w.size(); ++i) wb[i] = to_bf16(w[i]);
  // the window the encoder picks (the most weights in 16 binades, the lowest first)
  auto window = [&](int n) {
    int hist[256] = {};
    for (int k = 0; k < K; ++k) ++hist[(wb[size_t(n) * K + k] >> 7) & 0xFF];
    int best = -1, e0 = 1;
    for (int e = 1; e <= 239; ++e) {
      int c = 0;
      for (int j = e; j < e + 16; ++j) c += hist[j];
      if (c > best) best = c, e0 = e;
    }
    return e0;
  };
  int specials = 0;
  for (int n = 0; n < N; n += 7) {  // every 7th row: a zero, a denormal, a huge, a tiny and a marker-coded weight
    const size_t r = size_t(n) * K;
    const int e0 = window(n);
    wb[r + (n * 13) % K] = 0x0000;
    wb[r + (n * 17 + 1) % K] = 0x8003;                            // -denormal
    wb[r + (n * 19 + 2) % K] = uint16_t(((e0 + 20) & 0xFF) << 7 | 0x15);   // above the window
    wb[r + (n * 23 + 3) % K] = uint16_t(0x8000 | std::max(1, e0 - 9) << 7);  // below it
    wb[r + (n * 29 + 4) % K] = uint16_t((e0 + 15) << 7 | 0x7F);  // in the window, the marker's code
    specials += 5;
  }
  bf16* dw = dev<bf16>(wb.size());
  CK(cudaMemcpy(dw, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
  W12 c;
  c.hi = dev<uint8_t>(size_t(N) * K);
  c.lo = dev<uint8_t>(size_t(N) * K / 2);
  c.e0 = dev<uint8_t>(N);
  c.esc_start = dev<int>(size_t(N) + 1);
  std::vector<int> starts(size_t(N) + 1);
  const int esc = w12_encode(dw, N, K, &c, starts.data(), 0);
  c.esc_k = dev<uint16_t>(std::max(esc, 1));
  c.esc_v = dev<uint16_t>(std::max(esc, 1));
  const int bad = w12_finish(dw, N, K, &c, 0);
  int want_esc = 0;  // the host's count: outside the row's window, or the marker's code
  for (int n = 0; n < N; ++n) {
    const int e0 = window(n);
    for (int k = 0; k < K; ++k) {
      const int b = wb[size_t(n) * K + k], e = (b >> 7) & 0xFF, off = e - e0;
      want_esc += !(off >= 0 && off < 16 && !(off == 15 && (b & 0x7F) == 0x7F));
    }
  }
  const bool ok = bad == 0 && esc == want_esc;
  std::printf("  %-4s %-48s (%d escapes, %d expected, %d special weights placed)\n", ok ? "ok" : "FAIL",
              "every weight decodes to its bf16 bits", esc, want_esc, specials);
  if (!ok) ++g_fail;
  for (int cfg = 0; cfg < kSkinnyConfigs; ++cfg)
    for (int rows : {1, 3, 9, 16}) {
      // a split configuration serves bf16 weights alone (W12's rules never name one)
      if (kBf16Configs[cfg].split > 1 || !gemm_skinny_cfg_compiled(cfg, rows, true)) continue;
      const Vec x = randv(size_t(rows) * K);
      float *dx = up(x), *dy = dev<float>(size_t(rows) * N), *dz = dev<float>(size_t(rows) * N);
      gemm_skinny3_cfg(cfg, dx, K, dw, N, K, dy, N, rows, false, TL);
      gemm_w12_skinny_cfg(cfg, dx, K, c, N, K, dz, N, rows, false, TL);
      expect("configuration " + std::to_string(cfg) + ", rows " + std::to_string(rows) +
                 ": the bits of the head's bf16 GEMM",
             down(dz, size_t(rows) * N), down(dy, size_t(rows) * N), 0);
    }
  // 17..64 rows (a batch's head): the weights read once, every row the bits of the head's bf16 GEMM 16 rows at a
  // time, on W12 and on the bf16 weights, in every compiled configuration of 16 chunks (the 1..16-row kernels' K
  // partition) and in the table's (gemm_w12_rows, gemm_skinny3_rows)
  for (int rows : {17, 33, 48, 64}) {
    const Vec x = randv(size_t(rows) * K);
    const std::string tag = "rows " + std::to_string(rows);
    float *dx = up(x), *dy = dev<float>(size_t(rows) * N), *dz = dev<float>(size_t(rows) * N);
    skinny_16s(dx, K, dw, N, dy, rows);
    gemm_w12_rows(dx, K, c, N, K, dz, N, rows, false, TL);
    check_bits(tag + ": gemm_w12_rows, the bits of gemm_skinny3 16 rows at a time",
               same_bits(dz, dy, size_t(rows) * N));
    CK(cudaMemset(dz, 0xff, size_t(rows) * N * 4));
    gemm_skinny3_rows(dx, K, dw, N, K, dz, N, rows, false, TL);
    check_bits(tag + ": gemm_skinny3_rows, the same bits", same_bits(dz, dy, size_t(rows) * N));
    for (int cfg = 0; cfg < kMtConfigCount; ++cfg) {
      if (kMtConfigs[cfg].chunks != 16 || !gemm_mt_cfg_compiled(cfg)) continue;
      const std::string what = tag + ", bf16_mt configuration " + std::to_string(cfg);
      CK(cudaMemset(dz, 0xff, size_t(rows) * N * 4));
      gemm_w12_mt_cfg(cfg, dx, K, c, N, K, dz, N, rows, false, TL);
      check_bits(what + ", W12: the same bits", same_bits(dz, dy, size_t(rows) * N));
      CK(cudaMemset(dz, 0xff, size_t(rows) * N * 4));
      gemm_skinny3_mt_cfg(cfg, dx, K, dw, N, K, dz, N, rows, false, TL);
      check_bits(what + ", bf16: the same bits", same_bits(dz, dy, size_t(rows) * N));
    }
    for (float* p : {dx, dy, dz}) CK(cudaFree(p));
  }
}

// The drafts' two-stage head (draft_pick): the 1-bit copy as the host makes
// it, rough scores against float64 of its weights, and the picked top k equal
// to the exact top k over the whole vocabulary when the best tokens stand out
// (planted rows) or when every token is a candidate (V <= kDraftCands).  pick false: the rough scores only.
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
      gemm_sign_rough_add(d_x, K_s, sh, d_b, Ns, K_s, d_y, Ns, TL);
      Vec got = down(d_y, Ns);
      float* d_ref = dev<float>(Ns);
      gemm_sign_rough(d_x, K_s, sh, Ns, K_s, d_ref, Ns, 1, TL);
      Vec ref_rough = down(d_ref, Ns), want(Ns);
      for (int n = 0; n < Ns; ++n)
        want[n] = double(float(init_y[n])) + ref_rough[n] + (with_bias ? double(float(b_s[n])) : 0.0);
      expect(tag, got, want, 2e-6);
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

}  // namespace flyx::optest
