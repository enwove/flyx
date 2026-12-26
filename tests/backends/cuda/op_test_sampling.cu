// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: token choice: penalties, sampling, argmax and top-k.
#include "ops/speculation/ref.h"
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

// A request's sampling as the device holds it (DevGen).
DevGen* gen_params(float T, float top_p, int top_k, uint64_t seed, bool mask = false) {
  DevGen g{};
  g.temperature = T;
  g.top_p = top_p;
  g.top_k = top_k;
  g.seed = seed;
  g.mask = mask;
  DevGen* d = dev<DevGen>(1);
  CK(cuda_copy(d, &g, sizeof(g), cudaMemcpyHostToDevice));
  return d;
}

// Penalties (ops/sampling/sampling.h): the logits penalize_rows leaves and the
// token chosen from them, against the float64 definition.  A reply with
// tokens chosen once and many times; a round's drafts, some of them tokens the
// reply has, one given three times (row r counts drafts[0..r)); the pass that
// chooses a reply's second token (no drafts); and a request without penalty,
// whose logits must come back bit for bit.
void test_penalize() {
  std::printf("penalties\n");
  seed("penalties");
  const int rows = 16, V = 50000;
  Vec lg = randv(size_t(rows) * V, 3.0);
  std::vector<int> reply;
  for (int i = 0; i < 400; ++i) reply.push_back(i % 9 == 0 ? 7 : int(ops::mix64(uint64_t(i) + 99) % 3000));
  std::vector<int> count(size_t(V), 0);
  std::vector<int> seen;
  for (int t : reply)
    if (count[size_t(t)]++ == 0) seen.push_back(t);
  // Every row's largest logit is a token the reply has, half a unit above the rest: the penalties have choices to
  // change whatever the random logits (else a row's best is one of the reply's few tokens 5% of the time).
  for (int r = 0; r < rows; ++r) {
    double* row = &lg[size_t(r) * V];
    row[seen[size_t(r) * 37 % seen.size()]] = *std::max_element(row, row + V) + 0.5;
  }
  const std::vector<int> drafts = {reply[1], 40001, 40001, 7, 40002, reply[5], 40003, 40001,
                                   40004, 7,     40005, 40006, reply[9], 40007, 40008};
  Reply rep{dev<int>(size_t(V)), dev<int>(seen.size()), dev<int>(1)};
  const int n_seen = static_cast<int>(seen.size());
  CK(cuda_copy(rep.count, count.data(), sizeof(int) * size_t(V), cudaMemcpyHostToDevice));
  CK(cuda_copy(rep.seen, seen.data(), sizeof(int) * seen.size(), cudaMemcpyHostToDevice));
  CK(cuda_copy(rep.n_seen, &n_seen, sizeof(int), cudaMemcpyHostToDevice));
  int* ddrafts = dev<int>(drafts.size());
  CK(cuda_copy(ddrafts, drafts.data(), sizeof(int) * drafts.size(), cudaMemcpyHostToDevice));
  DevParams* P = params(100);
  float* cz = dev<float>(size_t(rows) * V);
  int* ci = dev<int>(size_t(rows) * V);
  float* sv = dev<float>(rows * 16);
  int* si = dev<int>(rows * 16);
  int* out = dev<int>(rows);
  struct Cfg {
    float presence, frequency, T;
    bool round;
  } cfgs[] = {{1.5f, 0.f, 0.f, true},   {0.f, 0.3f, 0.f, true},    {1.5f, 0.25f, 0.7f, true},
              {-0.5f, 0.1f, 1.f, true}, {1.5f, 0.25f, 0.f, false}, {2.f, 2.f, 0.9f, false}};
  double worst = 0;
  int mism = 0, total = 0, untouched_wrong = 0, changed = 0;
  for (const auto& c : cfgs) {
    DevGen dg{};
    dg.temperature = c.T;
    dg.top_p = 0.9f;
    dg.top_k = 40;
    dg.seed = 31337;
    dg.presence = c.presence;
    dg.frequency = c.frequency;
    DevGen* G = dev<DevGen>(1);
    CK(cuda_copy(G, &dg, sizeof(dg), cudaMemcpyHostToDevice));
    float* dl = up(lg);
    penalize_rows(dl, V, V, rows, G, rep, c.round ? ddrafts : nullptr, 0);
    choose_rows(dl, V, V, rows, P, 1, G, nullptr, cz, ci, sv, si, out, 0);
    const Vec got = down(dl, size_t(rows) * V);
    const auto chosen = down_i(out, rows);
    flyx_gen_params g{};
    g.temperature = c.T;
    g.top_p = 0.9f;
    g.top_k = 40;
    g.seed = 31337;
    g.presence_penalty = c.presence;
    g.frequency_penalty = c.frequency;
    std::vector<int> counts(count.begin(), count.end());
    for (int r = 0; r < rows; ++r) {
      if (c.round && r > 0) ++counts[size_t(drafts[size_t(r) - 1])];
      const double* row = &lg[size_t(r) * V];
      for (int v = 0; v < V; ++v) {
        const double raw = double(float(row[v]));
        if (counts[size_t(v)] == 0) {
          untouched_wrong += got[size_t(r) * V + v] != raw;
          continue;
        }
        const double want = raw - ops::penalty(double(c.presence), double(c.frequency), counts[size_t(v)]);
        worst = std::max(worst, std::fabs(got[size_t(r) * V + v] - want) / std::max(1.0, std::fabs(want)));
      }
      std::vector<double> frow(row, row + V);
      for (auto& x : frow) x = double(float(x));
      const int want_token = ops::sample_token(frow.data(), V, g, 101 + r, nullptr, counts.data());
      flyx_gen_params plain = g;
      plain.presence_penalty = plain.frequency_penalty = 0;
      changed += want_token != ops::sample_token(frow.data(), V, plain, 101 + r);
      mism += chosen[size_t(r)] != want_token;
      ++total;
    }
    CK(cudaFree(dl));
    CK(cudaFree(G));
  }
  bool ok = worst <= 1e-6 && untouched_wrong == 0;  // float32: the penalty's product and one subtraction
  std::printf("  %-4s penalized logits == float64 definition (rel err %.1e; %d logits of tokens not in the reply changed)\n",
              ok ? "ok" : "FAIL", worst, untouched_wrong);
  g_fail += !ok;
  ok = mism * 50 <= total && changed > 0;  // float32 vs float64 near-ties only
  std::printf("  %-4s choice from them == float64 reference (%d of %d differ; the penalty changed %d choices)\n",
              ok ? "ok" : "FAIL", mism, total, changed);
  g_fail += !ok;
  {  // no penalty: nothing is written
    DevGen dg{};
    DevGen* G = dev<DevGen>(1);
    CK(cuda_copy(G, &dg, sizeof(dg), cudaMemcpyHostToDevice));
    float* dl = up(lg);
    penalize_rows(dl, V, V, rows, G, rep, ddrafts, 0);
    const Vec got = down(dl, size_t(rows) * V);
    bool same = true;
    for (size_t i = 0; i < got.size(); ++i) same = same && got[i] == double(float(lg[i]));
    std::printf("  %-4s a request without penalty: the logits bit for bit\n", same ? "ok" : "FAIL");
    g_fail += !same;
  }
  {  // The same 65,536th occurrence, as a draft before row 1 and then as a committed token before row 0.
    constexpr int token = 7;
    count[token] = 65535;
    CK(cuda_copy(rep.count + token, &count[token], sizeof(count[token]), cudaMemcpyHostToDevice));
    CK(cuda_copy(out, &token, sizeof(token), cudaMemcpyHostToDevice));
    DevGen dg{};
    dg.frequency = 0.25f;
    DevGen* G = dev<DevGen>(1);
    CK(cuda_copy(G, &dg, sizeof(dg), cudaMemcpyHostToDevice));
    float* logits = dev<float>(3 * V);
    penalize_rows(logits, V, V, 2, G, rep, out, 0);
    prefill_done(P, 1, out, 1, dev<flyx_round_result>(kRing), G, rep, 0);
    penalize_rows(logits + 2 * V, V, V, 1, G, rep, nullptr, 0);
    const double want = -ops::penalty(0., double(dg.frequency), 65536);
    expect("draft and committed penalties after 65,535 repeats",
           {down(logits + V + token, 1)[0], down(logits + 2 * V + token, 1)[0]}, {want, want}, 0);
  }
}

// A wide round's head chooses 16 rows at a time (regions/layers.cpp, head): the penalties, the choice, the relaxed
// rules' statistics on rows a .. a + 15 of the round (tree_from), and each draft's logit in its parent's row gathered
// (child_logits).  Against one call over all 64 rows, bit for bit: a tree's rows at their depths, its penalties its
// ancestors' drafts, the grammar mask on the round's first row, greedy and sampled; and a chain's.
void test_wide_rows_choice() {
  std::printf("a wide round's choice 16 rows at a time\n");
  seed("wide rows choice");
  const int rows = FLYX_MAX_WIDE_ROWS, width = rows - 1, V = 6000;
  const Vec lg = randv(size_t(rows) * V, 3.0);
  std::vector<int> drafts(static_cast<size_t>(width)), count(static_cast<size_t>(V), 0), seen;
  for (int i = 0; i < width; ++i) drafts[size_t(i)] = int(ops::mix64(uint64_t(i) + 7) % 40);  // repeats among them
  for (int i = 0; i < 300; ++i) {
    const int tok = int(ops::mix64(uint64_t(i) + 1234) % 60);
    if (count[size_t(tok)]++ == 0) seen.push_back(tok);
  }
  Reply rep{dev<int>(size_t(V)), dev<int>(seen.size()), dev<int>(1)};
  const int n_seen = static_cast<int>(seen.size());
  CK(cuda_copy(rep.count, count.data(), sizeof(int) * size_t(V), cudaMemcpyHostToDevice));
  CK(cuda_copy(rep.seen, seen.data(), sizeof(int) * seen.size(), cudaMemcpyHostToDevice));
  CK(cuda_copy(rep.n_seen, &n_seen, sizeof(int), cudaMemcpyHostToDevice));
  int* ddrafts = dev<int>(drafts.size());
  CK(cuda_copy(ddrafts, drafts.data(), sizeof(int) * drafts.size(), cudaMemcpyHostToDevice));
  TreeRows ht{};  // a random tree: each draft continues one of the rows before it
  ht.n = rows;
  std::vector<int> parent(size_t(rows), -1);
  for (int r = 1; r < rows; ++r) {
    const int pr = int(ops::mix64(uint64_t(r) * 31 + 5) % uint64_t(r));
    parent[size_t(r)] = pr;
    ht.depth[r] = ht.depth[pr] + 1;
    for (int d = 0; d <= ht.depth[pr]; ++d) ht.path[r][d] = ht.path[pr][d];
    ht.path[r][ht.depth[r]] = static_cast<unsigned char>(r);
  }
  TreeRows* dtree = dev<TreeRows>(1);
  CK(cuda_copy(dtree, &ht, sizeof(ht), cudaMemcpyHostToDevice));
  std::vector<uint32_t> mask(size_t((V + 31) / 32), 0);
  for (int v = 0; v < V; v += 3) mask[size_t(v / 32)] |= 1u << (v % 32);
  uint32_t* dmask = dev<uint32_t>(mask.size());
  CK(cuda_copy(dmask, mask.data(), mask.size() * 4, cudaMemcpyHostToDevice));
  DevParams* P = params(100);
  float* cz = dev<float>(size_t(rows) * V);
  int* ci = dev<int>(size_t(rows) * V);
  float *sv = dev<float>(size_t(rows) * 16), *stats = dev<float>(3 * size_t(rows)), *stats16 = dev<float>(3 * size_t(rows));
  int *si = dev<int>(size_t(rows) * 16), *out = dev<int>(rows), *out16 = dev<int>(rows);
  float* z = dev<float>(size_t(width));
  struct Cfg {
    const char* what;
    float T, presence, frequency;
    bool tree, masked;
  } cfgs[] = {{"greedy, penalties, a tree", 0.f, 1.5f, 0.25f, true, false},
              {"sampled, penalties, a tree", 0.9f, 0.5f, 0.3f, true, false},
              {"sampled, the grammar's mask, a tree", 1.f, 0.f, 0.f, true, true},
              {"sampled, penalties, a chain", 0.8f, 1.5f, 0.25f, false, false}};
  for (const auto& c : cfgs) {
    DevGen dg{};
    dg.temperature = c.T;
    dg.top_p = 0.95f;
    dg.top_k = 50;
    dg.seed = 777;
    dg.presence = c.presence;
    dg.frequency = c.frequency;
    dg.accept_min_p = 0.2f;
    dg.mask = c.masked;
    DevGen* G = dev<DevGen>(1);
    CK(cuda_copy(G, &dg, sizeof(dg), cudaMemcpyHostToDevice));
    const TreeRows* tr = c.tree ? dtree : nullptr;
    float *all = up(lg), *part = up(lg);
    penalize_rows(all, V, V, rows, G, rep, ddrafts, 0, tr);
    choose_rows(all, V, V, rows, P, 1, G, c.masked ? dmask : nullptr, cz, ci, sv, si, out, 0, tr);
    row_stats(all, V, V, rows, G, stats, 0);
    for (int a = 0; a < rows; a += FLYX_MAX_ROWS) {
      const int k = std::min(FLYX_MAX_ROWS, rows - a);
      float* lp = part + size_t(a) * V;
      penalize_rows(lp, V, V, k, G, rep, ddrafts, 0, tr, a);
      choose_rows(lp, V, V, k, P, a + 1, G, c.masked && a == 0 ? dmask : nullptr, cz, ci, sv, si, out16 + a, 0, tr,
                  a);
      row_stats(lp, V, V, k, G, stats16 + 3 * a, 0);
      child_logits(lp, V, a, k, ddrafts, width, tr, z, 0);
    }
    const Vec la = down(all, size_t(rows) * V), lb = down(part, size_t(rows) * V);
    const Vec sa = down(stats, 3 * size_t(rows)), sb = down(stats16, 3 * size_t(rows)), zg = down(z, size_t(width));
    bool gathered = true;
    for (int cc = 1; cc <= width; ++cc) {
      const int at = c.tree ? parent[size_t(cc)] : cc - 1;
      gathered = gathered && zg[size_t(cc - 1)] == la[size_t(at) * V + size_t(drafts[size_t(cc - 1)])];
    }
    const bool same = la == lb && down_i(out, rows) == down_i(out16, rows) && sa == sb && gathered;
    std::printf("  %-4s %s: penalties, choices, statistics and gathered logits those of all %d rows at once\n",
                same ? "ok" : "FAIL", c.what, rows);
    g_fail += !same;
    CK(cudaFree(all));
    CK(cudaFree(part));
    CK(cudaFree(G));
  }
}

// Token choice (ops/sampling/sampling.h): the kernel against the float64 reference, and
// the empirical distribution against the filtered softmax.
void test_sample() {
  std::printf("sampling\n");
  expect_dependents_start_early();
  seed("sampling");
  struct Cfg {
    float T, top_p;
    int top_k;
  } cfgs[] = {{0.f, 1.f, 0}, {1.f, 1.f, 0}, {0.7f, 0.9f, 0}, {0.6f, 1.f, 20}, {1.2f, 0.8f, 40}, {0.3f, 0.95f, 5}};
  const int rows = 16, V = 50000;
  Vec lg = randv(size_t(rows) * V, 3.0);
  float* dl = up(lg);
  DevParams* P = params(100);
  float* cz = dev<float>(size_t(rows) * V);
  int* ci = dev<int>(size_t(rows) * V);
  float* sv = dev<float>(rows * 16);
  int* si = dev<int>(rows * 16);
  int* out = dev<int>(rows);
  int mism = 0, total = 0;
  {
    const Vec logits = {-0., 0., -1., -0., 0., -1.};
    float* tied = up(logits);
    for (const Cfg filter : {Cfg{1.f, 1.f, 1}, Cfg{1.f, 0.3f, 0}}) {
      flyx_gen_params g{};
      g.temperature = filter.T;
      g.top_p = filter.top_p;
      g.top_k = filter.top_k;
      g.seed = 1;
      DevGen* G = gen_params(g.temperature, g.top_p, g.top_k, g.seed);
      const int ref = ops::sample_token(logits.data(), 3, g, 101);
      choose_rows(tied, 3, 3, 1, P, 1, G, nullptr, cz, ci, sv, si, out, 0);
      const int plain = down_i(out, 1)[0];
      choose_rows(tied, 3, 3, 2, P, 0, G, nullptr, cz, ci, sv, si, out, 0);
      const int verify = down_i(out, 2)[1];
      const bool ok = ref == 0 && plain == ref && verify == ref;
      std::printf("  %-4s %s retains signed-zero ties: reference %d, plain %d, round %d\n", ok ? "ok" : "FAIL",
                  g.top_k ? "top-k" : "top-p", ref, plain, verify);
      g_fail += !ok;
    }
  }
  for (float T : {1e-40f, 1e-38f}) {
    flyx_gen_params g{};
    g.temperature = T;
    g.top_p = 1.f;
    g.seed = 7;
    DevGen dg{};
    dg.temperature = g.temperature;
    dg.top_p = g.top_p;
    dg.seed = g.seed;
    dg.mask = 1;
    dg.accept_min_p = 1.f;
    dg.max_ctx = 4096;
    DevGen* G = dev<DevGen>(1);
    CK(cuda_copy(G, &dg, sizeof(dg), cudaMemcpyHostToDevice));
    const Vec logits = {-2., 0., 4., -2. * T, -double(T), 0.};
    float* tiny = up(logits);
    const uint32_t mask = 3;  // row 0: neither allowed token is in the filtered set
    uint32_t* dmask = dev<uint32_t>(1);
    CK(cuda_copy(dmask, &mask, sizeof(mask), cudaMemcpyHostToDevice));
    for (const uint32_t* mk : {static_cast<const uint32_t*>(nullptr), &mask}) {
      choose_rows(tiny, 3, 3, 2, P, 1, G, mk ? dmask : nullptr, cz, ci, sv, si, out, 0);
      const auto got = down_i(out, 2);
      const bool ok = got[0] == ops::sample_token(logits.data(), 3, g, 101, mk) &&
                      got[1] == ops::sample_token(logits.data() + 3, 3, g, 102);
      std::printf("  %-4s T %.2e, %s: tokens %d, %d\n", ok ? "ok" : "FAIL", T, mk ? "mask" : "unmasked",
                  got[0], got[1]);
      g_fail += !ok;
    }
    const Vec tied = {0., 0., 4.};
    choose_rows(up(tied), 3, 3, 1, P, 1, G, dmask, cz, ci, sv, si, out, 0);
    const int tie = ops::sample_token(tied.data(), 2, g, 101);
    const bool same_tie = tie == 1 && ops::sample_token(tied.data(), 3, g, 101, &mask) == tie && down_i(out, 1)[0] == tie;
    std::printf("  %-4s T %.2e: fallback preserves sampling among tied allowed tokens\n", same_tie ? "ok" : "FAIL", T);
    g_fail += !same_tie;
    float* stats = dev<float>(6);
    row_stats(tiny, 3, 3, 2, G, stats, 0);
    const double a = std::exp(-1.), b = std::exp(-2.), z = 1. + a + b;
    expect("cold distributions: maximum, normalizer and entropy", down(stats, 6),
           {4., 1., 0., 0., z, std::log(z) + (a + 2. * b) / z}, 1e-6);
    // A maximum-probability draft qualifies for min-p 1 even if not the target's sampled token.
    const int ids[] = {2, 1, 0};
    CK(cuda_copy(out, ids, sizeof(ids), cudaMemcpyHostToDevice));
    auto* ring = dev<flyx_round_result>(kRing);
    accept_tree(params(100), G, out, out + 1, 1, ring, {}, nullptr, tiny + 3, 3, stats + 3, 0);
    flyx_round_result result{};
    CK(cuda_copy(&result, ring + 1, sizeof(result), cudaMemcpyDeviceToHost));
    const bool accepted = result.n_accepted == 1 && result.tokens[0] == 2;
    std::printf("  %-4s T %.2e: min-p 1 accepts the highest-logit draft\n", accepted ? "ok" : "FAIL", T);
    g_fail += !accepted;
  }
  {  // This seed gives token 0 the highest 24-bit sample at position 101. Its noise must still be finite.
    flyx_gen_params g{};
    g.temperature = g.top_p = 1.f;
    g.seed = 0x058e908a45e19308ULL;
    const Vec logits = {-25., 0., -25., 0.};
    float* tiny = up(logits);
    DevGen* G = gen_params(g.temperature, g.top_p, 0, g.seed);
    choose_rows(tiny, 2, 2, 1, P, 1, G, nullptr, cz, ci, sv, si, out, 0);
    const int plain = down_i(out, 1)[0];
    choose_rows(tiny, 2, 2, 2, P, 0, G, nullptr, cz, ci, sv, si, out, 0);
    const int round = down_i(out, 2)[1], ref = ops::sample_token(logits.data(), 2, g, 101);
    const bool finite = ops::sample_uniform(g.seed, 101, 0) == std::nextafter(1.f, 0.f);
    const bool ok = finite && ref == 1 && plain == ref && round == ref;
    std::printf("  %-4s largest sampling draw: reference %d, plain %d, round %d\n", ok ? "ok" : "FAIL", ref, plain, round);
    g_fail += !ok;
  }
  for (const auto& c : cfgs)
    for (uint64_t seed : {1ull, 77ull, 123456789ull}) {
      choose_rows(dl, V, V, rows, P, 1, gen_params(c.T, c.top_p, c.top_k, seed), nullptr, cz, ci, sv, si, out, 0);
      auto got = down_i(out, rows);
      flyx_gen_params g{};
      g.temperature = c.T;
      g.top_p = c.top_p;
      g.top_k = c.top_k;
      g.seed = seed;
      for (int r = 0; r < rows; ++r, ++total) mism += got[r] != ops::sample_token(&lg[size_t(r) * V], V, g, 101 + r);
    }
  bool ok = mism * 50 <= total;  // float32 vs float64 near-ties only
  std::printf("  %-4s kernel == float64 reference (%d of %d differ)\n", ok ? "ok" : "FAIL", mism, total);
  g_fail += !ok;

  // A mask on row 0 (grammar-constrained decoding): the kernel against the
  // reference, for a mask that keeps a quarter of the tokens and one that
  // allows only tokens outside every filter's kept set (the fallback).  The
  // other rows are not masked.  And the property core/grammar relies on: when
  // the unmasked choice is allowed, the masked choice is that token.
  {
    const int words = (V + 31) / 32;
    std::vector<uint32_t> quarter(size_t(words), 0), tail(size_t(words), 0);
    for (int v = 0; v < V; ++v)
      if (ops::mix64(uint64_t(v) * 7919u) % 4 == 0) quarter[size_t(v >> 5)] |= 1u << (v & 31);
    {  // the 8 lowest logits of row 0: no filter keeps them
      std::vector<int> order(V);
      for (int v = 0; v < V; ++v) order[size_t(v)] = v;
      std::partial_sort(order.begin(), order.begin() + 8, order.end(), [&](int a, int b) { return lg[size_t(a)] < lg[size_t(b)]; });
      for (int i = 0; i < 8; ++i) tail[size_t(order[size_t(i)] >> 5)] |= 1u << (order[size_t(i)] & 31);
    }
    int mm = 0, n = 0, same_when_allowed = 0, allowed_cases = 0;
    for (const auto* mask : {&quarter, &tail}) {
      uint32_t* dmask = dev<uint32_t>(size_t(words));
      CK(cuda_copy(dmask, mask->data(), sizeof(uint32_t) * size_t(words), cudaMemcpyHostToDevice));
      for (const auto& c : cfgs)
        for (uint64_t seed : {1ull, 77ull, 123456789ull}) {
          choose_rows(dl, V, V, rows, P, 1, gen_params(c.T, c.top_p, c.top_k, seed, true), dmask, cz, ci, sv, si, out, 0);
          auto got = down_i(out, rows);
          flyx_gen_params g{};
          g.temperature = c.T;
          g.top_p = c.top_p;
          g.top_k = c.top_k;
          g.seed = seed;
          for (int r = 0; r < rows; ++r, ++n)
            mm += got[size_t(r)] != ops::sample_token(&lg[size_t(r) * V], V, g, 101 + r, r == 0 ? mask->data() : nullptr);
          for (int r = 0; r < rows; ++r) {  // reference only: every row as if it were masked
            const int free = ops::sample_token(&lg[size_t(r) * V], V, g, 101 + r);
            if (!ops::allowed(mask->data(), free)) continue;
            ++allowed_cases;
            same_when_allowed += ops::sample_token(&lg[size_t(r) * V], V, g, 101 + r, mask->data()) == free;
          }
          if (!ops::allowed(mask->data(), got[0])) mm += 1000;  // never a disallowed token
        }
    }
    ok = mm * 50 <= n && same_when_allowed == allowed_cases;
    std::printf("  %-4s masked row 0 == float64 reference (%d of %d differ); unmasked choice kept when allowed (%d of %d)\n",
                ok ? "ok" : "FAIL", mm, n, same_when_allowed, allowed_cases);
    g_fail += !ok;
  }

  // Distribution over many positions of one small row.
  const int N = 20000, W = 12;
  Vec row = randv(W, 1.5);
  Vec many(size_t(N) * W);
  for (int r = 0; r < N; ++r) std::copy(row.begin(), row.end(), many.begin() + size_t(r) * W);
  float* dm = up(many);
  float* cz2 = dev<float>(size_t(N) * W);
  int* ci2 = dev<int>(size_t(N) * W);
  int* out2 = dev<int>(N);
  for (const auto& c : cfgs) {
    if (c.T <= 0) continue;
    choose_rows(dm, W, W, N, P, 1, gen_params(c.T, c.top_p, c.top_k, 2024), nullptr, cz2, ci2, sv, si, out2, 0);
    auto got = down_i(out2, N);
    // expected: softmax(row / T), top-k, then top-p, renormalised
    std::vector<std::pair<double, int>> z;
    double m = *std::max_element(row.begin(), row.end());
    for (int v = 0; v < W; ++v) z.push_back({(row[v] - m) / c.T, v});
    std::sort(z.begin(), z.end(), [](auto& a, auto& b) { return a.first > b.first; });
    size_t keep = c.top_k > 0 ? std::min<size_t>(c.top_k, W) : W;
    double tot = 0, cum = 0;
    for (size_t i = 0; i < keep; ++i) tot += std::exp(z[i].first);
    for (size_t i = 0; i < keep; ++i) {
      cum += std::exp(z[i].first);
      if (cum >= c.top_p * tot) {
        keep = i + 1;
        break;
      }
    }
    double kept = 0;
    for (size_t i = 0; i < keep; ++i) kept += std::exp(z[i].first);
    std::vector<double> want(W, 0.0), freq(W, 0.0);
    for (size_t i = 0; i < keep; ++i) want[z[i].second] = std::exp(z[i].first) / kept;
    for (int t : got) freq[t] += 1.0 / N;
    double worst = 0;
    for (int v = 0; v < W; ++v) worst = std::max(worst, std::fabs(freq[v] - want[v]));
    bool okd = worst < 0.015;
    std::printf("  %-4s distribution T=%.1f top_p=%.2f top_k=%d (max |freq - p| = %.4f)\n", okd ? "ok" : "FAIL", c.T,
                c.top_p, c.top_k, worst);
    g_fail += !okd;
  }

  // Multi-CTA sampling across all partition tiers (V=16384/20001/32768/248320), including odd V (4-byte-aligned
  // cz/ci), wide pure-top_p tails (kSampleSplitTopP), massive rank-k ties (>256 survivors), pathological overflow
  // (b_cut == 0 signed zeros and b_cut > 0), mask fallback, Gate 4 row-count invariance (1 vs 4 vs 16 rows),
  // sample_rows parity, and a single CUDA graph serving both greedy and every sampled mode.
  {
    const int VL = 248320, RL = 16;
    const int chunksL = (VL + 4095) / 4096;
    Vec big(size_t(RL) * VL);
    for (int r = 0; r < RL; ++r) {
      double* row = &big[size_t(r) * VL];
      for (int v = 0; v < VL; ++v) {
        const uint64_t h = ops::mix64(uint64_t(r) * 1000003ULL + uint64_t(v) * 2654435761ULL + 17ULL);
        const float u = float(h >> 40) * (1.f / 16777216.f);
        row[v] = double(float(-8.f + 16.f * u));
      }
      // Row 0..13: peaked LLM logits (chat + peaked top_p + wide-tail top_p at T=1).
      // Row 14: 500 tokens tied exactly at rank 20 (exercises n_surv > 256 + block_radix_kth + block_radix_top_p).
      // Row 15: all 248320 tokens tied at alternating -0.0 / +0.0 (exercises kSampleOverflow b_cut == 0).
      if (r < 14) {
        for (int j = 0; j < 64; ++j) {
          const int idx = int((uint64_t(r) * 131 + uint64_t(j) * 3877 + 17) % uint64_t(VL));
          row[idx] = double(float(18.f - 0.12f * float(j)));
        }
      } else if (r == 14) {
        for (int j = 0; j < 19; ++j) row[size_t(j * 997 + 3)] = double(float(20.f - 0.1f * float(j)));
        for (int j = 0; j < 500; ++j) row[size_t(j * 401 + 5)] = 15.0;
      } else {
        for (int v = 0; v < VL; ++v) row[v] = (v & 1) ? -0.0 : 0.0;
      }
    }
    float* d_big = up(big);
    float* d_czL = dev<float>(size_t(RL) * VL);
    int* d_ciL = dev<int>(size_t(RL) * VL);
    float* d_svL = dev<float>(size_t(RL) * chunksL);
    int* d_siL = dev<int>(size_t(RL) * chunksL);
    int* d_outL = dev<int>(RL);
    int* d_out1 = dev<int>(RL);
    int* d_outS = dev<int>(RL);
    const Cfg large_cfgs[] = {
        {0.f, 1.f, 0},     // greedy
        {1.f, 0.95f, 20},  // chat (kSampleCompact + SMEM sort / massive-tie radix / overflow b_cut=0)
        {1.f, 0.95f, 0},   // pure top_p wide tail (kSampleSplitTopP)
        {0.5f, 0.9f, 0},   // pure top_p peaked (kSampleCompact with need_mass)
        {1.f, 1.f, 0},     // pure temp (kSampleDirect)
        {0.7f, 1.f, 40},   // pure top_k
    };
    int mismL = 0, totalL = 0, row_inv_bad = 0, sample_rows_bad = 0, one_way_bad = 0;
    for (const auto& c : large_cfgs) {
      DevGen* G = gen_params(c.T, c.top_p, c.top_k, 424242ULL);
      choose_rows(d_big, VL, VL, RL, P, 1, G, nullptr, d_czL, d_ciL, d_svL, d_siL, d_outL, 0);
      const auto got_all = down_i(d_outL, RL);
      if (c.T > 0.f) {
        sample_rows(d_big, VL, VL, RL, P, 1, G, nullptr, d_czL, d_ciL, d_outS, 0);
        const auto got_sr = down_i(d_outS, RL);
        for (int r = 0; r < RL; ++r) sample_rows_bad += got_sr[size_t(r)] != got_all[size_t(r)];
      }
      // Gate 4 row independence: 1-row calls and 4-row chunks must match 16-row call bit for bit.
      for (int r = 0; r < RL; ++r) {
        choose_rows(d_big + size_t(r) * VL, VL, VL, 1, P, 1 + r, G, nullptr, d_czL, d_ciL, d_svL, d_siL, d_out1 + r, 0);
      }
      const auto got_1 = down_i(d_out1, RL);
      for (int r = 0; r < RL; ++r) row_inv_bad += got_1[size_t(r)] != got_all[size_t(r)];
      for (int a = 0; a < RL; a += 4) {
        choose_rows(d_big + size_t(a) * VL, VL, VL, 4, P, 1 + a, G, nullptr, d_czL, d_ciL, d_svL, d_siL, d_out1 + a, 0);
      }
      const auto got_4 = down_i(d_out1, RL);
      for (int r = 0; r < RL; ++r) row_inv_bad += got_4[size_t(r)] != got_all[size_t(r)];
      // A round's graph of one way (Pass::choose: its request's) chooses the bytes both ways give, 1 to 16 rows.
      const ChooseBy by = c.T > 0.f ? ChooseBy::sampled : ChooseBy::greedy;
      for (int n = 1; n <= RL; ++n) {
        CK(cudaMemset(d_out1, 0xff, sizeof(int) * RL));
        choose_rows(d_big, VL, VL, n, P, 1, G, nullptr, d_czL, d_ciL, d_svL, d_siL, d_out1, 0, nullptr, 0, by);
        const auto got_w = down_i(d_out1, RL);
        for (int r = 0; r < RL; ++r) one_way_bad += got_w[size_t(r)] != (r < n ? got_all[size_t(r)] : -1);
      }

      flyx_gen_params g{};
      g.temperature = c.T;
      g.top_p = c.top_p;
      g.top_k = c.top_k;
      g.seed = 424242ULL;
      for (int r = 0; r < RL; ++r, ++totalL)
        mismL += got_all[size_t(r)] != ops::sample_token(&big[size_t(r) * VL], VL, g, 101 + r);
      CK(cudaFree(G));
    }
    // Single captured CUDA graph serving greedy + every sampled config on V=248320: its kernels launched the ordinary
    // way, and each as a programmatic dependent of the one before (dependent: a round's graph's), the first of a kernel
    // that writes the logits late, poisoned until then (write_late).
    int graph_bad = 0;
    float* d_big_late = dev<float>(size_t(4) * VL);
    CK(cuda_copy(d_big_late, d_big, size_t(4) * VL * sizeof(float), cudaMemcpyDeviceToDevice));
    for (const bool dependent : {false, true}) {
      cudaStream_t st = nullptr;
      CK(cudaStreamCreate(&st));
      DevGen* d_G = dev<DevGen>(1);
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      const LateSpan logits{d_big, d_big_late, size_t(4) * VL * sizeof(float)};
      if (dependent) write_late(&logits, 1, st);
      choose_rows(d_big, VL, VL, 4, P, 1, d_G, nullptr, d_czL, d_ciL, d_svL, d_siL, d_outL, st, nullptr, 0,
                  ChooseBy::either, false, dependent);
      CK(cudaStreamEndCapture(st, &graph));
      CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      CK(cudaGraphDestroy(graph));
      for (const auto& c : large_cfgs) {
        DevGen hg{};
        hg.temperature = c.T;
        hg.top_p = c.top_p;
        hg.top_k = c.top_k;
        hg.seed = 998877ULL;
        CK(cuda_copy_async(d_G, &hg, sizeof(hg), cudaMemcpyHostToDevice, st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        const auto got_g = down_i(d_outL, 4);
        choose_rows(d_big, VL, VL, 4, P, 1, d_G, nullptr, d_czL, d_ciL, d_svL, d_siL, d_out1, 0);
        const auto got_e = down_i(d_out1, 4);
        for (int r = 0; r < 4; ++r) graph_bad += got_g[size_t(r)] != got_e[size_t(r)];
      }
      CK(cudaGraphExecDestroy(exec));
      CK(cudaStreamDestroy(st));
      CK(cudaFree(d_G));
    }
    CK(cudaFree(d_big_late));
    // Odd V (20001, 4-byte-aligned row offsets), tier boundary V=16384 and V=32768, non-zero-bin overflow
    // (10 tokens at 0, rest tied at -1), and kSampleEmpty (-inf row) + mask fallback.
    int edge_bad = 0;
    for (int Ve : {16384, 20001, 32768}) {
      const int nr = 3;
      const int ch = (Ve + 4095) / 4096;
      Vec le(size_t(nr) * Ve, -1.0);
      // Row 0: 10 tokens at 0.0, all others tied at -1.0 -> exercises kSampleOverflow with b_cut > 0.
      for (int j = 0; j < 10; ++j) le[size_t(j * 97 + 1)] = 0.0;
      // Row 1: peaked random logits on odd/tier V -> exercises 4-byte-aligned uint64 mass histograms.
      for (int v = 0; v < Ve; ++v) {
        const uint64_t h = ops::mix64(uint64_t(v) * 11400714819323198485ULL + uint64_t(Ve));
        le[size_t(Ve) + v] = double(float(-8.f + 16.f * float(h >> 40) * (1.f / 16777216.f)));
      }
      for (int j = 0; j < 32; ++j) le[size_t(Ve) + (j * 521 + 11) % Ve] = double(float(16.f - 0.2f * float(j)));
      // Row 2: all -inf -> exercises kSampleEmpty (returns 0).
      for (int v = 0; v < Ve; ++v) le[size_t(2 * Ve) + v] = -INFINITY;

      float* d_le = up(le);
      float* d_cze = dev<float>(size_t(nr) * Ve);
      int* d_cie = dev<int>(size_t(nr) * Ve);
      float* d_sve = dev<float>(size_t(nr) * ch);
      int* d_sie = dev<int>(size_t(nr) * ch);
      int* d_oe = dev<int>(nr);
      for (const Cfg& c : {Cfg{1.f, 0.95f, 20}, Cfg{1.f, 0.95f, 0}, Cfg{1.f, 1.f, 0}}) {
        DevGen* G = gen_params(c.T, c.top_p, c.top_k, 777111ULL);
        choose_rows(d_le, Ve, Ve, nr, P, 1, G, nullptr, d_cze, d_cie, d_sve, d_sie, d_oe, 0);
        const auto got_e = down_i(d_oe, nr);
        flyx_gen_params g{};
        g.temperature = c.T;
        g.top_p = c.top_p;
        g.top_k = c.top_k;
        g.seed = 777111ULL;
        for (int r = 0; r < 2; ++r) edge_bad += got_e[size_t(r)] != ops::sample_token(&le[size_t(r) * Ve], Ve, g, 101 + r);
        edge_bad += got_e[2] != 0;
        CK(cudaFree(G));
      }
      CK(cudaFree(d_le));
      CK(cudaFree(d_cze));
      CK(cudaFree(d_cie));
      CK(cudaFree(d_sve));
      CK(cudaFree(d_sie));
      CK(cudaFree(d_oe));
    }
    const bool okL = mismL * 50 <= totalL && row_inv_bad == 0 && sample_rows_bad == 0 && one_way_bad == 0 &&
                     graph_bad == 0 && edge_bad == 0;
    std::printf("  %-4s multi-CTA V=%d (%d/%d ref diff, %d row-inv, %d sample_rows, %d one way, %d graph, "
                "%d tier/overflow/empty)\n",
                okL ? "ok" : "FAIL", VL, mismL, totalL, row_inv_bad, sample_rows_bad, one_way_bad, graph_bad,
                edge_bad);
    g_fail += !okL;
    CK(cudaFree(d_big));
    CK(cudaFree(d_czL));
    CK(cudaFree(d_ciL));
    CK(cudaFree(d_svL));
    CK(cudaFree(d_siL));
    CK(cudaFree(d_outL));
    CK(cudaFree(d_out1));
    CK(cudaFree(d_outS));
  }
}

// A tree's rows start with the walk's chain as far as the tree reaches down it (ops/draft/ref.h best_first_tree: chain
// first): the leading rows that continue the row before them, at least one, are the walk's first drafts.
template <class Walk>
bool chain_first_rows(const std::vector<int32_t>& drafts, const std::vector<int32_t>& parents, const Walk& walk) {
  size_t lead = 0;
  while (lead < parents.size() && parents[lead] == int32_t(lead) - 1) ++lead;
  bool same = lead >= 1;
  for (size_t i = 0; same && i < lead && i < walk.size(); ++i) same = drafts[i] == int32_t(walk[i]);
  return same;
}

// A drafter's calibrated tree (DFlash2's blocks of 8 rows, DSpark's of 7: 7 positions; of 16 rows: 15): selector_tree
// against ops::best_first_tree, greedy and sampled, with no calibration (the identity) and a per-depth one (slopes and
// biases unlike every depth's, one slope past the clamp): the same drafts and tree (TreeRows' paths name each row's
// parent), each draft's edge probability as the reference's (inverted from its edge on the device: a few float ulps),
// margins 0, the rows chain first (the leading rows that continue the row before them are selector_walk's chain, and no
// later row continues the chain's last); confident scores draft the walk's chain as far as the tree reaches, uncertain
// ones branch; no draft continues a node at the last position.
void test_selector_tree_calibrated() {
  seed("selector tree calibrated");
  const int k = 16, rank = 32, Vt = 8192, positions = FLYX_MAX_ROWS - 1;
  Vec pred = randv(size_t(Vt) * rank, 0.1), succ = randv(size_t(Vt) * rank, 0.1);
  round_bf16(pred);
  round_bf16(succ);
  bf16 *dpred = up_bf16(pred), *dsucc = up_bf16(succ);
  DevParams* P = params(10);
  DevParams hp{};
  hp.position = 10;
  hp.anchor = 1234;
  CK(cuda_copy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
  const float temp = 0.8f;
  const uint64_t sample_seed = 4242;
  DevGen* G = gen_params(temp, 1.f, 0, sample_seed);
  int *dr = dev<int>(16), *dw = dev<int>(16);
  float *dprob = dev<float>(16), *dmargin = dev<float>(16);
  TreeRows* dt = dev<TreeRows>(1);
  flyx_tree_calibration cal{};
  for (int d = 0; d < FLYX_MAX_ROWS; ++d) {
    cal.a[d] = d == 3 ? 40.f : 0.5f + 0.25f * float(d % 5);  // depth 3's slope past FLYX_TREE_SLOPE_MAX
    cal.b[d] = -1.5f + 0.5f * float(d % 7);
  }
  flyx_tree_calibration* dcal = dev<flyx_tree_calibration>(1);
  CK(cuda_copy(dcal, &cal, sizeof(cal), cudaMemcpyHostToDevice));
  for (bool confident : {false, true}) {
    std::vector<int> cand(size_t(positions) * k);
    Vec unary = randv(size_t(positions) * k, 1.0), hid = randv(size_t(positions) * rank, 1.0);
    for (int d = 0; d < positions; ++d)
      for (int c = 0; c < k; ++c) {  // distinct candidates a position; confident: candidate 0 far above the others
        cand[size_t(d) * k + c] = (d * 997 + c * 131 + 17) % Vt;
        double& u = unary[size_t(d) * k + c];
        u = double(float(u + (confident && c == 0 ? 30.0 : 0.0)));
      }
    for (auto& x : hid) x = double(float(x));
    int* dcand = dev<int>(cand.size());
    CK(cuda_copy(dcand, cand.data(), cand.size() * sizeof(int), cudaMemcpyHostToDevice));
    float *dunary = up(unary), *dhid = up(hid);
    auto score = [&](int32_t prev, int d, int c) {
      double e = 0;
      for (int i = 0; i < rank; ++i)
        e += pred[size_t(prev) * rank + i] * hid[size_t(d) * rank + i] *
             succ[size_t(cand[size_t(d) * k + c]) * rank + i];
      return unary[size_t(d) * k + c] + e;
    };
    for (int depths : {7, positions})
      for (int tw : {9, 11, FLYX_MAX_ROWS - 1})
        for (int sampled : {0, 1})
          for (bool calibrated : {false, true}) {
            const DevGen* g = sampled ? G : nullptr;
            CK(cudaMemset(dprob, 0xff, 16 * sizeof(float)));
            CK(cudaMemset(dmargin, 0xff, 16 * sizeof(float)));
            selector_tree(P, dcand, dunary, k, dhid, rank, dpred, dsucc, tw, depths, nullptr, dr, dt, 0, 0.f,
                          FLYX_DFLASH2_SOFTCAP_BEFORE, g, calibrated ? dcal : nullptr, dprob, dmargin);
            selector_walk(P, dcand, dunary, k, dhid, rank, dpred, dsucc, std::min(tw, depths), nullptr, dw, 0, 0.f,
                          FLYX_DFLASH2_SOFTCAP_BEFORE, g);
            TreeRows t{};
            CK(cuda_copy(&t, dt, sizeof(t), cudaMemcpyDeviceToHost));
            const auto got = down_i(dr, size_t(tw)), chain = down_i(dw, size_t(std::min(tw, depths)));
            const Vec prob = down(dprob, size_t(tw)), margin = down(dmargin, size_t(tw));
            std::vector<int32_t> wd(static_cast<size_t>(tw)), wp(static_cast<size_t>(tw));
            std::vector<double> wprob(static_cast<size_t>(tw));
            ops::best_first_tree(tw, depths, k, 1234, cand.data(), score, wd.data(), wp.data(),
                                 calibrated ? &cal : nullptr,
                                 ops::TreeSampling{sampled ? temp : 0.f, sample_seed, 10}, wprob.data());
            bool same = t.n == tw + 1 && std::vector<int32_t>(got.begin(), got.end()) == wd;
            double prob_err = 0;
            bool margins = true;
            for (int i = 0; i < tw; ++i) {
              prob_err = std::max(prob_err, std::fabs(prob[size_t(i)] - wprob[size_t(i)]) /
                                                std::max(wprob[size_t(i)], 1e-6));
              margins = margins && margin[size_t(i)] == 0.0;
            }
            int deepest = 0, branches = 0, lead = 0;
            while (lead < tw && wp[size_t(lead)] == lead - 1) ++lead;
            for (int i = 0; i < tw && same; ++i) {  // row i + 1's depth and path follow its parent's, never a leaf
              const int r = i + 1, p = wp[size_t(i)] + 1;
              same = p < r && t.depth[p] < depths && t.depth[r] == t.depth[p] + 1 && t.path[r][t.depth[r]] == r &&
                     t.path[r][t.depth[r] - 1] == p;
              for (int d = 0; same && d <= t.depth[p]; ++d) same = t.path[r][d] == t.path[p][d];
              for (int j = 0; same && j < i; ++j)  // siblings distinct
                same = !(wp[size_t(j)] == wp[size_t(i)] && wd[size_t(j)] == wd[size_t(i)]);
              same = same && (i < lead || wp[size_t(i)] != lead - 1);  // the chain's last has no child
              deepest = std::max(deepest, t.depth[r]);
              branches += p != r - 1;
            }
            for (int i = 0; same && i < lead; ++i) same = wd[size_t(i)] == chain[size_t(i)];  // the walk's chain
            const int reach = std::min(tw, depths);
            const bool form = confident ? lead == reach && deepest == reach : calibrated || branches > 0;
            same = same && lead >= 1 && form && margins && prob_err < 1e-3;
            std::printf("  %-4s candidate tree of %d drafts over %d positions, %s, %s, %s: chain %d, depth %d, %d off "
                        "the chain, edge probability error %.1e\n",
                        same ? "ok" : "FAIL", tw, depths, sampled ? "sampled" : "greedy",
                        calibrated ? "calibrated" : "identity", confident ? "confident" : "uncertain", lead, deepest,
                        branches, prob_err);
            g_fail += !same;
          }
    for (void* q : std::initializer_list<void*>{dcand, dunary, dhid}) CK(cudaFree(q));
  }
  for (void* q : std::initializer_list<void*>{dpred, dsucc, P, G, dr, dw, dt, dprob, dmargin, dcal}) CK(cudaFree(q));
}

void test_select() {
  std::printf("argmax, top-k, candidate walk\n");
  seed("argmax");
  const int rows = 3, V = 20000, k = 16, rank = 32, width = 2;
  Vec lg = randv(size_t(rows) * V);
  lg[5] = lg[17] = 9.0;  // a tie: lower index wins
  float* dl = up(lg);
  int *di = dev<int>(rows), *ai = dev<int>(rows * 8), *ti = dev<int>(rows * k);
  float *av = dev<float>(rows * 8), *tv = dev<float>(rows * k);
  argmax_rows(dl, V, V, di, rows, av, ai, 0);
  topk_rows(dl, V, V, k, ti, tv, rows, 0);
  auto got = down_i(di, rows), tgot = down_i(ti, rows * k);
  Vec tval = down(tv, rows * k);
  bool ok = true;
  std::vector<int> want_idx(rows * k);
  Vec want_val(rows * k);
  for (int r = 0; r < rows; ++r) {
    ok &= got[r] == ops::argmax(&lg[size_t(r) * V], V);
    ops::topk(&lg[size_t(r) * V], V, k, &want_idx[r * k], &want_val[r * k]);
  }
  std::printf("  %-4s argmax (ties to the lower index)\n", ok ? "ok" : "FAIL");
  g_fail += !ok;
  std::printf("  %-4s top-%d indices\n", tgot == want_idx ? "ok" : "FAIL", k);
  g_fail += tgot != want_idx;
  {  // the parallel slices and their merge: one block a row's top-k, ties included (a tie across three slices too)
    const int V2 = 248320, k2 = 16;
    Vec l2 = randv(size_t(rows) * V2);
    l2[3] = l2[V2 / 2] = l2[V2 - 1] = 11.0;
    float* d2 = up(l2);
    int *i1 = dev<int>(rows * k2), *i2 = dev<int>(rows * k2), *pi = dev<int>(rows * kTopkParts * 16);
    float *v1 = dev<float>(rows * k2), *v2 = dev<float>(rows * k2), *pv = dev<float>(rows * kTopkParts * 16);
    topk_rows(d2, V2, V2, k2, i1, v1, rows, 0);
    topk_rows(d2, V2, V2, k2, i2, v2, rows, 0, pv, pi, rows);
    const bool same = down_i(i1, rows * k2) == down_i(i2, rows * k2) && down(v1, rows * k2) == down(v2, rows * k2);
    std::printf("  %-4s top-k over slices: one block a row's result\n", same ? "ok" : "FAIL");
    g_fail += !same;
    // Rows with NaN scores (a drafter's NaN rows), all or some: the scored ids best first, then the smallest ids not
    // taken, so a row's ids stay distinct (a row of NaN: 0..k-1, as argmax_rows gives 0); both kernels.
    Vec nan_rows(size_t(rows) * V2, std::nan(""));
    const int scored[] = {5, 2, V2 - 1};  // the ids rows 1.. score, best first
    for (int r = 1; r < rows; ++r)
      for (int j = 0; j < 3; ++j) nan_rows[size_t(r) * V2 + scored[j]] = 3.0 - j;
    std::vector<int> want_n;
    for (int r = 0; r < rows; ++r) {
      std::vector<int> ids(scored, scored + (r == 0 ? 0 : 3));
      for (int id = 0; int(ids.size()) < k2; ++id)
        if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
      want_n.insert(want_n.end(), ids.begin(), ids.end());
    }
    float* dn = up(nan_rows);
    int *n1 = dev<int>(rows * k2), *n2 = dev<int>(rows * k2), *npi = dev<int>(rows * kTopkParts * 16);
    float *nv1 = dev<float>(rows * k2), *nv2 = dev<float>(rows * k2), *npv = dev<float>(rows * kTopkParts * 16);
    topk_rows(dn, V2, V2, k2, n1, nv1, rows, 0);
    topk_rows(dn, V2, V2, k2, n2, nv2, rows, 0, npv, npi, rows);
    const bool valid = down_i(n1, rows * k2) == want_n && down_i(n2, rows * k2) == want_n;
    std::printf("  %-4s top-k of rows with NaN scores: the scored ids, then the smallest not taken, both kernels\n",
                valid ? "ok" : "FAIL");
    g_fail += !valid;
    for (void* p : std::initializer_list<void*>{dn, n1, n2, npi, nv1, nv2, npv}) CK(cudaFree(p));
    // topk_rows confidence outputs (prob & margin) for full-head drafters (both k=1/val=null merge and small-V exact).
    int* i_one = dev<int>(rows);
    float *dp = dev<float>(rows), *dm = dev<float>(rows);
    topk_rows(d2, V2, V2, 1, i_one, nullptr, rows, 0, pv, pi, rows, dp, dm);
    const auto got_i1 = down_i(i_one, rows);
    const Vec got_p = down(dp, rows), got_m = down(dm, rows), got_v2 = down(v2, rows * k2);
    const auto got_i2 = down_i(i2, rows * k2);
    Vec want_m(static_cast<size_t>(rows));
    bool k1_ok = true;
    for (int r = 0; r < rows; ++r) {
      k1_ok &= got_i1[size_t(r)] == got_i2[size_t(r) * k2] && got_p[size_t(r)] > 0.0 && got_p[size_t(r)] <= 1.0 + 1e-6;
      want_m[size_t(r)] = got_v2[size_t(r) * k2] - got_v2[size_t(r) * k2 + 1];
    }
    std::printf("  %-4s topk_rows k=1 (val=null) argmax & prob bounds\n", k1_ok ? "ok" : "FAIL");
    g_fail += !k1_ok;
    expect("topk_rows merge top-1/top-2 margin", got_m, want_m, 1e-5);
    // Small-V exact fallback (k_topk): verify exact full-vocab softmax p_max and margin against float64.
    const int Vs = 128;
    Vec ls = randv(size_t(rows) * Vs, 2.0);
    float* ds = up(ls);
    topk_rows(ds, Vs, Vs, 1, i_one, nullptr, rows, 0, nullptr, nullptr, 0, dp, dm);
    const Vec gp_s = down(dp, rows), gm_s = down(dm, rows);
    Vec wp_s(static_cast<size_t>(rows)), wm_s(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      int ti2[2];
      double tv2[2];
      ops::topk(&ls[size_t(r) * Vs], Vs, 2, ti2, tv2);
      wm_s[size_t(r)] = tv2[0] - tv2[1];
      double z = 0.0;
      for (int v = 0; v < Vs; ++v) z += std::exp(ls[size_t(r) * Vs + v] - tv2[0]);
      wp_s[size_t(r)] = 1.0 / z;
    }
    expect("topk_rows exact softmax p_max (small V)", gp_s, wp_s, 1e-5);
    expect("topk_rows exact margin (small V)", gm_s, wm_s, 1e-5);
  }
  // walk over rows 0..width-1 of the top-k
  Vec pred = randv(size_t(V) * rank), succ = randv(size_t(V) * rank), hid = randv(size_t(rows) * rank);
  round_bf16(pred);
  round_bf16(succ);
  DevParams* P = params(10);
  DevParams hp{};
  hp.position = 10;
  hp.anchor = 1234;
  CK(cuda_copy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
  int* dr = dev<int>(16);
  float *dp_walk = dev<float>(16), *dm_walk = dev<float>(16);
  selector_walk(P, ti, tv, k, up(hid), rank, up_bf16(pred), up_bf16(succ), width, nullptr, dr, 0, 0.f,
                FLYX_DFLASH2_SOFTCAP_BEFORE, nullptr, dp_walk, dm_walk);
  auto drafts = down_i(dr, width);
  auto got_wp = down(dp_walk, width), got_wm = down(dm_walk, width);
  int prev = 1234;
  std::vector<int> want;
  Vec want_wp(width), want_wm(width);
  for (int s = 0; s < width; ++s) {
    int best = 0;
    double bs = -1e300;
    std::vector<double> scs(k);
    for (int c = 0; c < k; ++c) {
      double e = 0;
      for (int i = 0; i < rank; ++i)
        e += pred[size_t(prev) * rank + i] * hid[size_t(s) * rank + i] * succ[size_t(want_idx[s * k + c]) * rank + i];
      double sc = want_val[s * k + c] + e;
      scs[size_t(c)] = sc;
      if (sc > bs) {
        bs = sc;
        best = c;
      }
    }
    double z = 0.0, s2 = -1e300;
    for (int c = 0; c < k; ++c) {
      z += std::exp(scs[size_t(c)] - bs);
      if (c != best && scs[size_t(c)] > s2) s2 = scs[size_t(c)];
    }
    want_wp[size_t(s)] = 1.0 / z;
    want_wm[size_t(s)] = k > 1 ? std::max(0.0, bs - s2) : 12.0;
    prev = want_idx[s * k + best];
    want.push_back(prev);
  }
  std::printf("  %-4s candidate walk\n", drafts == want ? "ok" : "FAIL");
  g_fail += drafts != want;
  expect("candidate walk post-selector prob", got_wp, want_wp, 1e-4);
  expect("candidate walk post-selector margin", got_wm, want_wm, 1e-4);
  {  // no selector (rank 0, DFlash's): no selector weights read, each row's draft its best candidate
    selector_walk(P, ti, tv, k, nullptr, 0, nullptr, nullptr, width, nullptr, dr, 0, 0.f, 0, nullptr);
    const auto bare = down_i(dr, width);
    std::vector<int> best;
    for (int s = 0; s < width; ++s) best.push_back(want_idx[s * k]);
    std::printf("  %-4s candidate walk without a selector: each row's best\n", bare == best ? "ok" : "FAIL");
    g_fail += bare != best;
  }
  // Softcapped selector walk and tree (before_correction = 0 and after_correction = 1; ops/draft/ref.h).
  {
    const float sc = 3.0f;
    float* dhid = up(hid);
    bf16 *dpred = up_bf16(pred), *dsucc = up_bf16(succ);
    TreeRows* dt_sc = dev<TreeRows>(1);
    for (int mode : {0, 1}) {
      selector_walk(P, ti, tv, k, dhid, rank, dpred, dsucc, width, nullptr, dr, 0, sc, mode, nullptr);
      const auto got_w = down_i(dr, width);
      int prev_sc = 1234;
      std::vector<int> want_w;
      for (int s = 0; s < width; ++s) {
        int best = 0;
        double bs = -1e300;
        for (int c = 0; c < k; ++c) {
          double e = 0;
          for (int i = 0; i < rank; ++i)
            e += pred[size_t(prev_sc) * rank + i] * hid[size_t(s) * rank + i] *
                 succ[size_t(want_idx[s * k + c]) * rank + i];
          const double score = ops::dflash2_selector_score(want_val[s * k + c], e, double(sc), mode);
          if (score > bs) {
            bs = score;
            best = c;
          }
        }
        prev_sc = want_idx[s * k + best];
        want_w.push_back(prev_sc);
      }
      const bool wok = got_w == want_w;
      std::printf("  %-4s candidate walk (softcap=%.1f mode=%d)\n", wok ? "ok" : "FAIL", sc, mode);
      g_fail += !wok;

      const int tw = 9;
      selector_tree(P, ti, tv, k, dhid, rank, dpred, dsucc, tw, rows, nullptr, dr, dt_sc, 0, sc, mode, nullptr);
      TreeRows t{};
      CK(cuda_copy(&t, dt_sc, sizeof(t), cudaMemcpyDeviceToHost));
      const auto got_t = down_i(dr, size_t(tw));
      std::vector<int32_t> wd(static_cast<size_t>(tw)), wp(static_cast<size_t>(tw));
      auto score_sc = [&](int32_t p, int d, int c) {
        double e = 0;
        for (int i = 0; i < rank; ++i)
          e += pred[size_t(p) * rank + i] * hid[size_t(d) * rank + i] * succ[size_t(want_idx[d * k + c]) * rank + i];
        return ops::dflash2_selector_score(want_val[d * k + c], e, double(sc), mode);
      };
      ops::best_first_tree(tw, rows, k, 1234, want_idx.data(), score_sc, wd.data(), wp.data());
      bool tok = t.n == tw + 1 && std::vector<int32_t>(got_t.begin(), got_t.end()) == wd;
      tok = tok && chain_first_rows(wd, wp, want_w);
      std::printf("  %-4s candidate tree (softcap=%.1f mode=%d)\n", tok ? "ok" : "FAIL", sc, mode);
      g_fail += !tok;
    }
  }
  {  // past 16 candidates (DSpark's walk): the radix top-k, ties and a value shared past the k-th included, and the
     // walk over them
    for (const auto& shape : {std::pair{248320, 64}, std::pair{248320, 256}, std::pair{248320, 1024},
                              std::pair{300, 256}, std::pair{40, 17}}) {
      const int Vw = shape.first, kw = shape.second;
      Vec l = randv(size_t(rows) * Vw);
      for (auto& x : l) x = double(float(x));
      if (Vw > 1000) {
        l[7] = l[Vw / 3] = l[Vw - 2] = 10.0;                                             // ties at the top
        for (int i = 0; i < 400; ++i) l[size_t(Vw) + 11 + 517 * size_t(i)] = 5.0;  // row 1: 400 ties span the k-th
      }
      int* wi = dev<int>(rows * kw);
      float *wv = dev<float>(rows * kw), *wp = dev<float>(rows), *wm = dev<float>(rows);
      topk_rows(up(l), Vw, Vw, kw, wi, wv, rows, 0, nullptr, nullptr, 0, wp, wm);
      std::vector<int> want_i(size_t(rows) * kw);
      Vec want_v(size_t(rows) * kw), want_p(rows), want_m(rows);
      for (int r = 0; r < rows; ++r) {
        const double* row = &l[size_t(r) * Vw];
        ops::topk(row, Vw, kw, &want_i[size_t(r) * kw], &want_v[size_t(r) * kw]);
        double z = 0.0;
        for (int v = 0; v < Vw; ++v) z += std::exp(row[v] - want_v[size_t(r) * kw]);
        want_p[r] = 1.0 / z;
        want_m[r] = want_v[size_t(r) * kw] - want_v[size_t(r) * kw + 1];
      }
      const bool same = down_i(wi, size_t(rows) * kw) == want_i && down(wv, size_t(rows) * kw) == want_v;
      std::printf("  %-4s top-%d of %d (radix select)\n", same ? "ok" : "FAIL", kw, Vw);
      g_fail += !same;
      expect("radix top-k softmax p_max", down(wp, rows), want_p, 1e-5);
      expect("radix top-k margin", down(wm, rows), want_m, 1e-6);
      if (Vw > 1000 && kw >= 256) {  // the walk over 256 and 1024 candidates (DSpark's), rank 256
        const int rk = 256, wd = 3;
        Vec pr = randv(size_t(Vw) * rk, 0.1), sc = randv(size_t(Vw) * rk, 0.1), ones(size_t(rows) * rk, 1.0);
        round_bf16(pr);
        round_bf16(sc);
        selector_walk(P, wi, wv, kw, up(ones), rk, up_bf16(pr), up_bf16(sc), wd, nullptr, dr, 0, 0.f, FLYX_DFLASH2_SOFTCAP_BEFORE, nullptr);
        const auto got_w = down_i(dr, wd);
        std::vector<int> want_w;
        int pv = 1234;
        for (int st = 0; st < wd; ++st) {
          int best = 0;
          double bs = -1e300;
          for (int c = 0; c < kw; ++c) {
            const int cid = want_i[size_t(st) * kw + c];
            double e = 0;
            for (int i = 0; i < rk; ++i) e += pr[size_t(pv) * rk + i] * sc[size_t(cid) * rk + i];
            if (want_v[size_t(st) * kw + c] + e > bs) bs = want_v[size_t(st) * kw + c] + e, best = c;
          }
          pv = want_i[size_t(st) * kw + best];
          want_w.push_back(pv);
        }
        std::printf("  %-4s candidate walk over %d candidates\n", got_w == want_w ? "ok" : "FAIL", kw);
        g_fail += got_w != want_w;
        // Sampling: each step the best score over T plus the target's Gumbel noise at the draft's position
        // (P->position + 1 + step, ops::coupled_draft_score), so the drafts follow the target's own choice.
        const float temp = 0.7f;
        const uint64_t seed = 12345;
        selector_walk(P, wi, wv, kw, up(ones), rk, up_bf16(pr), up_bf16(sc), wd, nullptr, dr, 0, 0.f,
                      FLYX_DFLASH2_SOFTCAP_BEFORE, gen_params(temp, 1.f, 0, seed));
        const auto got_c = down_i(dr, wd);
        std::vector<int> want_c;
        pv = 1234;
        for (int st = 0; st < wd; ++st) {
          int best = 0;
          double bs = -1e300;
          for (int c = 0; c < kw; ++c) {
            const int cid = want_i[size_t(st) * kw + c];
            double e = 0;
            for (int i = 0; i < rk; ++i) e += pr[size_t(pv) * rk + i] * sc[size_t(cid) * rk + i];
            const double v =
                ops::coupled_draft_score(float(want_v[size_t(st) * kw + c] + e), temp, seed, 10 + 1 + st, cid);
            if (v > bs) bs = v, best = c;
          }
          pv = want_i[size_t(st) * kw + best];
          want_c.push_back(pv);
        }
        std::printf("  %-4s candidate walk coupled to the sampler's noise (T %.1f)\n", got_c == want_c ? "ok" : "FAIL",
                    temp);
        g_fail += got_c != want_c;
        // The tree over 256 and 1024 candidates a position (DSpark's; 1024: past 48 KB of shared memory), against
        // ops::best_first_tree.
        auto wscore = [&](int32_t prev, int d, int c) {
          const int cid = want_i[size_t(d) * kw + c];
          double e = 0;
          for (int i = 0; i < rk; ++i) e += pr[size_t(prev) * rk + i] * sc[size_t(cid) * rk + i];
          return want_v[size_t(d) * kw + c] + e;
        };
        TreeRows* wt = dev<TreeRows>(1);
        const int tw = 11;
        selector_tree(P, wi, wv, kw, up(ones), rk, up_bf16(pr), up_bf16(sc), tw, rows, nullptr, dr, wt, 0, 0.f, FLYX_DFLASH2_SOFTCAP_BEFORE, nullptr);
        const auto got_t = down_i(dr, size_t(tw));
        std::vector<int32_t> wtd(static_cast<size_t>(tw)), wtp(static_cast<size_t>(tw));
        ops::best_first_tree(tw, rows, kw, 1234, want_i.data(), wscore, wtd.data(), wtp.data());
        const bool same_t = std::vector<int32_t>(got_t.begin(), got_t.end()) == wtd &&
                            chain_first_rows(wtd, wtp, want_w);  // its chain first: the walk's
        std::printf("  %-4s candidate tree of %d drafts over %d candidates a position\n", same_t ? "ok" : "FAIL", tw,
                    kw);
        g_fail += !same_t;
      }
    }
  }
  {  // MTP's draft at step 2 from row 0's 16 candidates (ops::draft_choice): greedy, with penalties on the reply's
     // counts and the round's drafts before it, and sampled through the target's filters and noise at its position
    int* mtok = dev<int>(8);
    std::vector<int> counts(size_t(V), 0), host_mtok = {1234, want_idx[3], want_idx[0], 0};
    counts[size_t(want_idx[0])] = 2;  // the best candidate already twice in the reply
    counts[size_t(want_idx[1])] = 1;
    int* dcount = dev<int>(size_t(V));
    CK(cuda_copy(dcount, counts.data(), counts.size() * sizeof(int), cudaMemcpyHostToDevice));
    struct Case {
      float temp, top_p;
      int top_k;
      float presence, frequency;
    };
    bool same = true;
    for (const Case& c : {Case{0.f, 1.f, 0, 0.f, 0.f}, Case{0.f, 1.f, 0, 1.5f, 0.25f}, Case{0.7f, 0.8f, 20, 1.5f, 0.f},
                          Case{1.3f, 1.f, 0, 0.f, 0.f}, Case{0.7f, 0.5f, 3, 0.f, 0.f}}) {
      const uint64_t seed = 99;
      DevGen g{};
      g.temperature = c.temp, g.top_p = c.top_p, g.top_k = c.top_k, g.seed = seed;
      g.presence = c.presence, g.frequency = c.frequency;
      DevGen* dg = dev<DevGen>(1);
      CK(cuda_copy(dg, &g, sizeof(g), cudaMemcpyHostToDevice));
      CK(cuda_copy(mtok, host_mtok.data(), 4 * sizeof(int), cudaMemcpyHostToDevice));
      mtp_choose(P, dg, dcount, ti, tv, k, V, 2, mtok, 0);
      std::vector<int32_t> cand(want_idx.begin(), want_idx.begin() + k);
      std::vector<float> val(k);
      std::vector<int> cnt(k);
      for (int x = 0; x < k; ++x) {
        val[size_t(x)] = float(want_val[size_t(x)]);
        const int t = cand[size_t(x)];  // the reply's count, and the drafts of steps 0 and 1 before it
        cnt[size_t(x)] = counts[size_t(t)] + (host_mtok[1] == t) + (host_mtok[2] == t);
      }
      const bool pen = c.presence != 0.f || c.frequency != 0.f;
      const int want_t = ops::draft_choice(cand.data(), val.data(), pen ? cnt.data() : nullptr, k, V, c.temp,
                                           c.top_p, c.top_k, c.presence, c.frequency, seed, 10 + 1 + 2);
      same = same && down_i(mtok, 4)[3] == want_t;
    }
    std::printf("  %-4s MTP draft from its candidates: greedy, penalties, the target's filters and noise\n",
                same ? "ok" : "FAIL");
    g_fail += !same;
  }
  {  // MTP's draft against a float64 oracle of the target's rule over the candidates, written apart from
     // ops::draft_choice: small vocabularies, slots outside the vocabulary (unfilled: INT32_MAX) or of NaN logit, ties
     // at top_k's and top_p's cut and at the best logit, penalties; the kernel and the host function, 40 seeds each.
    struct Case {
      const char* what;
      int vocab;
      std::vector<int32_t> cand;
      std::vector<float> logit;
      std::vector<int> count;  // empty: no penalties
      float temp, top_p;
      int top_k;
      float presence, frequency;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<Case> cases = {
        {"a vocabulary of 5", 5, {3, 1, 4, 0, 2}, {2.f, 1.5f, 1.f, 0.5f, 0.f}, {}, 1.f, 1.f, 0, 0.f, 0.f},
        {"unfilled and out-of-vocabulary slots", 6, {2, 5, INT32_MAX, -1, 7, 0}, {1.f, 0.9f, 3.f, 3.f, 3.f, 0.2f}, {},
         0.8f, 1.f, 0, 0.f, 0.f},
        {"a NaN logit", 6, {1, 2, 3}, {nan, 0.5f, 0.4f}, {}, 1.f, 1.f, 0, 0.f, 0.f},
        {"no usable candidate", 4, {INT32_MAX, -1, 9}, {1.f, 1.f, 1.f}, {}, 1.f, 1.f, 0, 0.f, 0.f},
        {"ties at top_k's cut", 50, {10, 11, 12, 13, 14}, {3.f, 2.f, 2.f, 2.f, 1.f}, {}, 1.f, 1.f, 2, 0.f, 0.f},
        {"ties at top_p's cut", 50, {20, 21, 22, 23}, {1.f, 1.f, 1.f, 0.f}, {}, 1.f, 0.3f, 0, 0.f, 0.f},
        {"greedy, a tie at the best", 50, {31, 30, 32}, {2.f, 2.f, 1.f}, {}, 0.f, 1.f, 0, 0.f, 0.f},
        {"penalties", 50, {40, 41, 42, 43}, {2.f, 1.8f, 1.f, 0.9f}, {3, 0, 1, 0}, 0.7f, 0.9f, 0, 0.4f, 0.3f},
        {"greedy with penalties", 50, {40, 41, 42}, {2.f, 1.8f, 1.f}, {2, 0, 0}, 0.f, 1.f, 0, 0.5f, 0.f},
    };
    // the oracle: float64, every candidate kept or not by value (no running order)
    auto oracle = [](const Case& c, uint64_t seed, int64_t pos) -> int32_t {
      std::vector<std::pair<int32_t, double>> u;  // usable: (token, penalized logit)
      for (size_t i = 0; i < c.cand.size(); ++i) {
        if (c.cand[i] < 0 || c.cand[i] >= c.vocab || std::isnan(c.logit[i])) continue;
        const int n = c.count.empty() ? 0 : c.count[i];
        u.push_back({c.cand[i], double(c.logit[i]) - (c.presence * (n > 0) + c.frequency * n)});
      }
      if (u.empty()) return 0;
      auto better = [](const std::pair<int32_t, double>& a, const std::pair<int32_t, double>& b) {
        return a.second > b.second || (a.second == b.second && a.first < b.first);
      };
      if (!(c.temp > 0.f)) return std::min_element(u.begin(), u.end(), better)->first;
      double top = -INFINITY;
      for (auto& [t, l] : u) top = std::max(top, l);
      std::vector<std::pair<int32_t, double>> z;  // (token, z) with z above the cut
      for (auto& [t, l] : u)
        if ((l - top) / c.temp > ops::kSampleZMin) z.push_back({t, (l - top) / c.temp});
      if (c.top_k > 0 && c.top_k < int(z.size())) {
        std::vector<double> v;
        for (auto& [t, x] : z) v.push_back(x);
        std::sort(v.rbegin(), v.rend());
        const double cut = v[size_t(c.top_k - 1)];
        z.erase(std::remove_if(z.begin(), z.end(), [&](auto& e) { return e.second < cut; }), z.end());
      }
      if (c.top_p < 1.f) {
        double mass = 0;
        for (auto& [t, x] : z) mass += std::exp(x);
        double cut = -INFINITY;  // the largest value whose candidates at or above it hold top_p of the mass
        for (auto& [t, x] : z) {
          double m = 0;
          for (auto& [t2, x2] : z) m += x2 >= x ? std::exp(x2) : 0;
          if (m >= c.top_p * mass) cut = std::max(cut, x);
        }
        z.erase(std::remove_if(z.begin(), z.end(), [&](auto& e) { return e.second < cut; }), z.end());
      }
      int32_t best = INT32_MAX;
      double bs = -INFINITY;
      for (auto& [t, x] : z) {
        const double g = x - std::log(-std::log(double(ops::sample_uniform(seed, pos, t))));
        if (g > bs || (g == bs && t < best)) bs = g, best = t;
      }
      return best;
    };
    int* mtok = dev<int>(2);
    int* dcount = dev<int>(64);
    int* dcand = dev<int>(ops::kMtpCands);
    float* dval = dev<float>(ops::kMtpCands);
    DevGen* dg = dev<DevGen>(1);
    for (const Case& c : cases) {
      const int k = int(c.cand.size());
      std::vector<int> counts(64, 0);
      for (int i = 0; i < k; ++i)
        if (!c.count.empty() && c.cand[size_t(i)] >= 0 && c.cand[size_t(i)] < c.vocab)
          counts[size_t(c.cand[size_t(i)])] = c.count[size_t(i)];
      CK(cuda_copy(dcount, counts.data(), counts.size() * sizeof(int), cudaMemcpyHostToDevice));
      CK(cuda_copy(dcand, c.cand.data(), size_t(k) * sizeof(int), cudaMemcpyHostToDevice));
      CK(cuda_copy(dval, c.logit.data(), size_t(k) * sizeof(float), cudaMemcpyHostToDevice));
      bool same = true;
      for (uint64_t seed = 1; seed <= 40; ++seed) {
        DevGen g{};
        g.temperature = c.temp, g.top_p = c.top_p, g.top_k = c.top_k, g.seed = seed;
        g.presence = c.presence, g.frequency = c.frequency;
        CK(cuda_copy(dg, &g, sizeof(g), cudaMemcpyHostToDevice));
        mtp_choose(P, dg, dcount, dcand, dval, k, c.vocab, 0, mtok, 0);
        const int64_t pos = 10 + 1;  // P->position + 1 + step 0
        const int32_t want = oracle(c, seed, pos);
        const int32_t host = ops::draft_choice(c.cand.data(), c.logit.data(), c.count.empty() ? nullptr : c.count.data(),
                                               k, c.vocab, c.temp, c.top_p, c.top_k, c.presence, c.frequency, seed, pos);
        same = same && down_i(mtok, 2)[1] == want && host == want;
      }
      std::printf("  %-4s MTP draft against the float64 oracle: %s\n", same ? "ok" : "FAIL", c.what);
      g_fail += !same;
    }
  }
  // The candidates as a tree (ops/draft/ref.h): drafts, parents, and the TreeRows the round reads; its rows start
  // with the walk's chain.  A tree wider than the positions (it must branch), one that fills a whole round, and one of
  // 5 over 2 positions.
  auto score = [&](int32_t prev, int d, int c) {
    double e = 0;
    for (int i = 0; i < rank; ++i)
      e += pred[size_t(prev) * rank + i] * hid[size_t(d) * rank + i] * succ[size_t(want_idx[d * k + c]) * rank + i];
    return want_val[d * k + c] + e;
  };
  TreeRows* dt = dev<TreeRows>(1);
  for (const auto& [tw, depths] : {std::pair{11, rows}, std::pair{FLYX_MAX_ROWS - 1, rows}, std::pair{5, 2}}) {
    selector_tree(P, ti, tv, k, up(hid), rank, up_bf16(pred), up_bf16(succ), tw, depths, nullptr, dr, dt, 0, 0.f, FLYX_DFLASH2_SOFTCAP_BEFORE, nullptr);
    TreeRows t{};
    CK(cuda_copy(&t, dt, sizeof(t), cudaMemcpyDeviceToHost));
    const auto got_drafts = down_i(dr, size_t(tw));
    std::vector<int32_t> wd(static_cast<size_t>(tw)), wp(static_cast<size_t>(tw));
    ops::best_first_tree(tw, depths, k, 1234, want_idx.data(), score, wd.data(), wp.data());
    bool same = t.n == tw + 1 && std::vector<int32_t>(got_drafts.begin(), got_drafts.end()) == wd;
    same = same && chain_first_rows(wd, wp, want);  // the walk's chain first
    int deepest = 0, branches = 0;
    for (int i = 0; i < tw && same; ++i) {  // row i + 1's depth and path follow its parent's
      const int r = i + 1, p = wp[size_t(i)] + 1;
      same = t.depth[r] == t.depth[p] + 1 && t.path[r][t.depth[r]] == r;
      for (int d = 0; same && d <= t.depth[p]; ++d) same = t.path[r][d] == t.path[p][d];
      deepest = std::max(deepest, t.depth[r]);
      branches += p != r - 1;
    }
    same = same && deepest <= depths;
    std::printf("  %-4s candidate tree of %d drafts over %d positions (depth %d, %d off the chain)\n",
                same ? "ok" : "FAIL", tw, depths, deepest, branches);
    g_fail += !same;
  }

  // Gate 4: zero-copy pinned host_read selector codebooks (cudaHostAllocMapped + cudaHostGetDevicePointer) with
  // shared-memory pred[prev] caching match GPU-resident codebooks 0-ULP bit-for-bit across odd, typical (256), and
  // large (2048) ranks, greedy and coupled sampling, softcap modes, and selector_walk / selector_tree.
  {
    const int Vh = 4096;
    const int hw_rows = 8, hw_width = 7, hw_tw = 11;
    DevParams* Ph = params(42);
    DevParams hph{};
    hph.position = 42;
    hph.anchor = 777;
    CK(cuda_copy(Ph, &hph, sizeof(hph), cudaMemcpyHostToDevice));
    DevGen* Gh = gen_params(0.75f, 1.f, 0, 987654321ull);
    int* dr_gpu = dev<int>(16);
    int* dr_host = dev<int>(16);
    float *pg_gpu = dev<float>(16), *mg_gpu = dev<float>(16);
    float *pg_host = dev<float>(16), *mg_host = dev<float>(16);
    TreeRows *tg_gpu = dev<TreeRows>(1), *tg_host = dev<TreeRows>(1);

    for (const auto& [kh, rh] : {std::pair{16, 256}, std::pair{16, 37}, std::pair{256, 256}, std::pair{16, 2048}}) {
      std::vector<int> cand_h(size_t(hw_rows) * kh);
      Vec unary_h = randv(size_t(hw_rows) * kh, 2.0);
      for (int r = 0; r < hw_rows; ++r) {
        for (int c = 0; c < kh; ++c) {
          cand_h[size_t(r) * kh + c] = int((uint64_t(r) * 997u + uint64_t(c) * 13u + 17u) % uint64_t(Vh));
          unary_h[size_t(r) * kh + c] = double(float(unary_h[size_t(r) * kh + c]));
        }
      }
      int* d_cand = dev<int>(cand_h.size());
      CK(cuda_copy(d_cand, cand_h.data(), cand_h.size() * sizeof(int), cudaMemcpyHostToDevice));
      float* d_unary = up(unary_h);
      Vec hid_h = randv(size_t(hw_rows) * rh, 0.25);
      float* d_hid = up(hid_h);

      Vec pr_h = randv(size_t(Vh) * rh, 0.2), sc_h = randv(size_t(Vh) * rh, 0.2);
      round_bf16(pr_h);
      round_bf16(sc_h);
      bf16* d_pr_gpu = up_bf16(pr_h);
      bf16* d_sc_gpu = up_bf16(sc_h);

      std::vector<uint16_t> pr_u16(pr_h.size()), sc_u16(sc_h.size());
      for (size_t i = 0; i < pr_h.size(); ++i) pr_u16[i] = to_bf16(pr_h[i]);
      for (size_t i = 0; i < sc_h.size(); ++i) sc_u16[i] = to_bf16(sc_h[i]);
      bf16 *h_pr = nullptr, *h_sc = nullptr;
      bf16 *d_pr_host = nullptr, *d_sc_host = nullptr;
      CK(cudaHostAlloc(&h_pr, pr_u16.size() * sizeof(uint16_t), cudaHostAllocMapped));
      CK(cudaHostAlloc(&h_sc, sc_u16.size() * sizeof(uint16_t), cudaHostAllocMapped));
      std::memcpy(h_pr, pr_u16.data(), pr_u16.size() * sizeof(uint16_t));
      std::memcpy(h_sc, sc_u16.data(), sc_u16.size() * sizeof(uint16_t));
      CK(cudaHostGetDevicePointer(&d_pr_host, h_pr, 0));
      CK(cudaHostGetDevicePointer(&d_sc_host, h_sc, 0));

      bool all_exact = true;
      for (int sampled : {0, 1}) {
        const DevGen* G = sampled ? Gh : nullptr;
        for (const auto& [cap, mode] :
             {std::pair{0.f, FLYX_DFLASH2_SOFTCAP_BEFORE}, std::pair{3.f, FLYX_DFLASH2_SOFTCAP_BEFORE},
              std::pair{3.f, FLYX_DFLASH2_SOFTCAP_AFTER}}) {
          selector_walk(Ph, d_cand, d_unary, kh, d_hid, rh, d_pr_gpu, d_sc_gpu, hw_width, nullptr, dr_gpu, 0, cap,
                        mode, G, pg_gpu, mg_gpu);
          selector_walk(Ph, d_cand, d_unary, kh, d_hid, rh, d_pr_host, d_sc_host, hw_width, nullptr, dr_host, 0, cap,
                        mode, G, pg_host, mg_host);
          const auto wg = down_i(dr_gpu, hw_width);
          const auto wh = down_i(dr_host, hw_width);
          std::vector<float> pgg(hw_width), pgh(hw_width), mgg(hw_width), mgh(hw_width);
          CK(cuda_copy(pgg.data(), pg_gpu, hw_width * sizeof(float), cudaMemcpyDeviceToHost));
          CK(cuda_copy(pgh.data(), pg_host, hw_width * sizeof(float), cudaMemcpyDeviceToHost));
          CK(cuda_copy(mgg.data(), mg_gpu, hw_width * sizeof(float), cudaMemcpyDeviceToHost));
          CK(cuda_copy(mgh.data(), mg_host, hw_width * sizeof(float), cudaMemcpyDeviceToHost));
          all_exact = all_exact && wg == wh &&
                      std::memcmp(pgg.data(), pgh.data(), hw_width * sizeof(float)) == 0 &&
                      std::memcmp(mgg.data(), mgh.data(), hw_width * sizeof(float)) == 0;

          // Verify greedy un-softcapped walk against float64 reference as well (guards s_pr load correctness).
          if (!sampled && cap == 0.f) {
            int pv = hph.anchor;
            std::vector<int> ref_w;
            for (int s = 0; s < hw_width; ++s) {
              int best = 0;
              double bs = -1e300;
              for (int c = 0; c < kh; ++c) {
                const int cid = cand_h[size_t(s) * kh + c];
                double e = 0.0;
                for (int i = 0; i < rh; ++i)
                  e += pr_h[size_t(pv) * rh + i] * double(float(hid_h[size_t(s) * rh + i])) *
                       sc_h[size_t(cid) * rh + i];
                const double sc = unary_h[size_t(s) * kh + c] + e;
                if (sc > bs) bs = sc, best = c;
              }
              pv = cand_h[size_t(s) * kh + best];
              ref_w.push_back(pv);
            }
            all_exact = all_exact && wg == ref_w;
          }

          selector_tree(Ph, d_cand, d_unary, kh, d_hid, rh, d_pr_gpu, d_sc_gpu, hw_tw, hw_rows, nullptr, dr_gpu,
                        tg_gpu, 0, cap, mode, G);
          selector_tree(Ph, d_cand, d_unary, kh, d_hid, rh, d_pr_host, d_sc_host, hw_tw, hw_rows, nullptr, dr_host,
                        tg_host, 0, cap, mode, G);
          const auto tg = down_i(dr_gpu, hw_tw);
          const auto th = down_i(dr_host, hw_tw);
          TreeRows rg{}, rh_tr{};
          CK(cuda_copy(&rg, tg_gpu, sizeof(rg), cudaMemcpyDeviceToHost));
          CK(cuda_copy(&rh_tr, tg_host, sizeof(rh_tr), cudaMemcpyDeviceToHost));
          all_exact = all_exact && tg == th && std::memcmp(&rg, &rh_tr, sizeof(TreeRows)) == 0;
        }
      }
      CK(cudaFreeHost(h_pr));
      CK(cudaFreeHost(h_sc));
      CK(cudaFree(d_pr_gpu));
      CK(cudaFree(d_sc_gpu));
      CK(cudaFree(d_hid));
      CK(cudaFree(d_unary));
      CK(cudaFree(d_cand));
      std::printf("  %-4s selector_walk/tree host_read vs GPU 0-ULP parity (k=%d, rank=%d)\n",
                  all_exact ? "ok" : "FAIL", kh, rh);
      g_fail += !all_exact;
    }
  }
  test_selector_tree_calibrated();
}

// selector_walk over its table (pairs: every step's scores at once, then the walk over them) against the walk a step at
// a time (no table), byte for byte: the drafts, probabilities and margins at every width a round has, candidate counts
// 1 to kWalkPairMax, ranks 1 to 2048 (rows read in place, not staged), greedy and sampled, both softcaps, no
// probabilities asked (the batched rounds'), ties (a hidden row of zeros and one unary value: the first candidate),
// the oracle's tokens, and codebooks in host memory.  Rank 0 (no selector: no score depends on the step before)
// takes the step kernel with a table given, the table untouched.
void test_selector_walk_pairs() {
  std::printf("selector walk over its table of scores (selector_walk's pairs)\n");
  seed("selector walk pairs");
  const int V = 3000, rows = FLYX_MAX_ROWS;
  DevParams hp{};
  hp.position = 41;
  hp.anchor = 2711;
  DevParams* P = dev<DevParams>(1);
  CK(cuda_copy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
  DevParams ho = hp;  // the oracle's: its tokens from position 42
  ho.oracle_len = 50;
  DevParams* Po = dev<DevParams>(1);
  CK(cuda_copy(Po, &ho, sizeof(ho), cudaMemcpyHostToDevice));
  std::vector<int> oracle(64);
  for (int i = 0; i < 64; ++i) oracle[size_t(i)] = 7 * i + 3;
  int* d_oracle = dev<int>(64);
  CK(cuda_copy(d_oracle, oracle.data(), 64 * sizeof(int), cudaMemcpyHostToDevice));
  DevGen* G = gen_params(0.8f, 1.f, 0, 4242ull);
  float* pairs = dev<float>(walk_pair_floats(kWalkPairMax));
  int *d_one = dev<int>(rows), *d_two = dev<int>(rows);
  float *p_one = dev<float>(rows), *p_two = dev<float>(rows), *m_one = dev<float>(rows), *m_two = dev<float>(rows);
  auto bytes = [](const void* d, size_t n) {
    std::vector<unsigned char> h(n);
    CK(cuda_copy(h.data(), d, n, cudaMemcpyDeviceToHost));
    return h;
  };
  bool same = true, untouched = true;
  int runs = 0;
  struct Shape {
    int k, rank;
    bool tie, host;
  };
  for (const Shape& sh : {Shape{16, 256, false, false}, Shape{16, 256, false, true}, Shape{1, 256, false, false},
                          Shape{2, 37, false, false}, Shape{5, 0, false, false}, Shape{16, 64, true, false},
                          Shape{16, 2048, false, false}, Shape{17, 64, false, false}, Shape{32, 256, false, false},
                          Shape{32, 1, false, false}}) {
    const int k = sh.k, rank = sh.rank, rk = std::max(rank, 1);
    std::vector<int> cand(size_t(rows) * k);
    for (int& c : cand) c = int(rng() % uint32_t(V));
    Vec unary = randv(size_t(rows) * k, 2.0), hid = randv(size_t(rows) * rk, 0.5);
    if (sh.tie) {
      std::fill(unary.begin(), unary.end(), 1.25);
      std::fill(hid.begin(), hid.end(), 0.0);
    }
    Vec pred = randv(size_t(V) * rk, 0.3), succ = randv(size_t(V) * rk, 0.3);
    round_bf16(pred);
    round_bf16(succ);
    int* d_cand = dev<int>(cand.size());
    CK(cuda_copy(d_cand, cand.data(), cand.size() * sizeof(int), cudaMemcpyHostToDevice));
    float *d_unary = up(unary), *d_hid = rank ? up(hid) : nullptr;
    bf16 *d_pred = rank ? up_bf16(pred) : nullptr, *d_succ = rank ? up_bf16(succ) : nullptr;
    bf16 *h_pred = nullptr, *h_succ = nullptr;
    if (sh.host) {
      h_pred = host_mapped(d_pred, size_t(V) * rank);
      h_succ = host_mapped(d_succ, size_t(V) * rank);
    }
    if (rank == 0) CK(cudaMemset(pairs, 0xff, walk_pair_floats(kWalkPairMax) * sizeof(float)));
    for (int width = 1; width <= rows; ++width)
      for (int sampled : {0, 1})
        for (const auto& [cap, mode] : {std::pair{0.f, int(FLYX_DFLASH2_SOFTCAP_BEFORE)},
                                        std::pair{3.f, int(FLYX_DFLASH2_SOFTCAP_BEFORE)},
                                        std::pair{3.f, int(FLYX_DFLASH2_SOFTCAP_AFTER)}})
          for (int probs : {1, 0})
            for (int with_oracle : {0, 1}) {
              if (with_oracle && (sampled || cap > 0.f || !probs)) continue;
              const DevParams* p = with_oracle ? Po : P;
              const DevGen* g = sampled ? G : nullptr;
              CK(cudaMemset(d_one, 0xff, rows * sizeof(int)));
              CK(cudaMemset(d_two, 0xff, rows * sizeof(int)));
              CK(cudaMemset(p_one, 0xff, rows * sizeof(float)));
              CK(cudaMemset(p_two, 0xff, rows * sizeof(float)));
              CK(cudaMemset(m_one, 0xff, rows * sizeof(float)));
              CK(cudaMemset(m_two, 0xff, rows * sizeof(float)));
              selector_walk(p, d_cand, d_unary, k, d_hid, rank, d_pred, d_succ, width, d_oracle, d_one, 0, cap, mode,
                            g, probs ? p_one : nullptr, probs ? m_one : nullptr);
              selector_walk(p, d_cand, d_unary, k, d_hid, rank, sh.host ? h_pred : d_pred,
                            sh.host ? h_succ : d_succ, width, d_oracle, d_two, 0, cap, mode, g,
                            probs ? p_two : nullptr, probs ? m_two : nullptr, pairs);
              const bool ok = bytes(d_one, rows * sizeof(int)) == bytes(d_two, rows * sizeof(int)) &&
                              bytes(p_one, rows * sizeof(float)) == bytes(p_two, rows * sizeof(float)) &&
                              bytes(m_one, rows * sizeof(float)) == bytes(m_two, rows * sizeof(float));
              if (!ok && same)
                std::printf("  first difference: k %d rank %d width %d sampled %d softcap %.0f mode %d probs %d "
                            "oracle %d%s\n",
                            k, rank, width, sampled, double(cap), mode, probs, with_oracle, sh.host ? " host" : "");
              same = same && ok;
              ++runs;
            }
    if (rank == 0) {
      const auto tab = bytes(pairs, walk_pair_floats(kWalkPairMax) * sizeof(float));
      untouched = untouched && std::all_of(tab.begin(), tab.end(), [](unsigned char b) { return b == 0xff; });
    }
    if (sh.host) {
      CK(cudaFreeHost(h_pred));
      CK(cudaFreeHost(h_succ));
    }
    for (void* x : std::initializer_list<void*>{d_cand, d_unary, d_hid, d_pred, d_succ})
      if (x) CK(cudaFree(x));
  }
  std::printf("  %-4s the walk over its table == the walk a step at a time, byte for byte (%d walks)\n",
              same ? "ok" : "FAIL", runs);
  g_fail += !same;
  std::printf("  %-4s rank 0 (no selector): the step kernel with a table given, the table untouched\n",
              untouched ? "ok" : "FAIL");
  g_fail += !untouched;
  for (void* x : std::initializer_list<void*>{P, Po, d_oracle, G, pairs, d_one, d_two, p_one, p_two, m_one, m_two})
    CK(cudaFree(x));
}

// selector_tree over its precomputed calibrated edge table (pairs: k_selector_tree_pairs + k_selector_tree_take)
// against single-block k_selector_tree (pairs = nullptr), byte for byte on drafts, TreeRows, prob_out and margin_out:
// k in {1, 4, 8, 16, 17, 32}, depths in {1, 2, 4, 7, 15}, width in {1, 3, 7, 15}, ranks in {0, 37, 64, 256, 512, 2048}
// (staged and un-staged, host-mapped codebooks), greedy and coupled sampling, both softcaps, calibrated and
// uncalibrated, duplicate candidate tokens, exact ties, -INFINITY / NaN / q=1 degenerate probabilities, k=1 fallback
// non-expansion, oracle chains, depths=0 fallback, rank 0 leaving pairs untouched, and CUDA graph capture/replay at
// k=32 (take_smem > 48 KiB).
void test_selector_tree_pairs() {
  std::printf("selector tree over its table of calibrated edges (selector_tree's pairs)\n");
  seed("selector tree pairs");
  const int V = 3000, max_rows = FLYX_MAX_ROWS, max_d = FLYX_MAX_ROWS - 1;
  DevParams hp{};
  hp.position = 41;
  hp.anchor = 2711;
  DevParams* P = dev<DevParams>(1);
  CK(cuda_copy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
  DevParams ho = hp;  // the oracle's: its tokens from position 42
  ho.oracle_len = 50;
  DevParams* Po = dev<DevParams>(1);
  CK(cuda_copy(Po, &ho, sizeof(ho), cudaMemcpyHostToDevice));
  std::vector<int> oracle(64);
  for (int i = 0; i < 64; ++i) oracle[size_t(i)] = 7 * i + 3;
  int* d_oracle = dev<int>(64);
  CK(cuda_copy(d_oracle, oracle.data(), 64 * sizeof(int), cudaMemcpyHostToDevice));
  DevGen* G = gen_params(0.8f, 1.f, 0, 4242ull);

  flyx_tree_calibration cal{};
  for (int d = 0; d < FLYX_MAX_ROWS; ++d) {
    cal.a[d] = d == 3 ? 40.f : (d == 6 ? -2.f : 0.5f + 0.25f * float(d % 5));
    cal.b[d] = d == 5 ? 30.f : -1.5f + 0.5f * float(d % 7);
  }
  flyx_tree_calibration* d_cal = dev<flyx_tree_calibration>(1);
  CK(cuda_copy(d_cal, &cal, sizeof(cal), cudaMemcpyHostToDevice));

  flyx_tree_calibration cal_deg = cal;
  cal_deg.a[0] = std::numeric_limits<float>::quiet_NaN();
  cal_deg.b[0] = std::numeric_limits<float>::quiet_NaN();
  cal_deg.a[1] = 100.f;
  cal_deg.b[1] = -100.f;
  flyx_tree_calibration* d_cal_deg = dev<flyx_tree_calibration>(1);
  CK(cuda_copy(d_cal_deg, &cal_deg, sizeof(cal_deg), cudaMemcpyHostToDevice));

  const size_t pair_bytes = walk_pair_floats(kWalkPairMax) * sizeof(float);
  float* pairs = dev<float>(walk_pair_floats(kWalkPairMax));
  int *d_one = dev<int>(size_t(max_rows)), *d_two = dev<int>(size_t(max_rows));
  float *p_one = dev<float>(size_t(max_rows)), *p_two = dev<float>(size_t(max_rows));
  float *m_one = dev<float>(size_t(max_rows)), *m_two = dev<float>(size_t(max_rows));
  TreeRows *t_one = dev<TreeRows>(1), *t_two = dev<TreeRows>(1);

  auto bytes = [](const void* d, size_t n) {
    std::vector<unsigned char> h(n);
    CK(cuda_copy(h.data(), d, n, cudaMemcpyDeviceToHost));
    return h;
  };
  auto pairs_untouched = [&]() {
    const auto tab = bytes(pairs, pair_bytes);
    return std::all_of(tab.begin(), tab.end(), [](unsigned char b) { return b == 0xff; });
  };

  int diffs = 0;
  auto check_case = [&](const char* tag, const DevParams* p, const int* d_cand, const float* d_unary, int k,
                        const float* d_hid, int rank, const bf16* d_pred_ref, const bf16* d_succ_ref,
                        const bf16* d_pred_pair, const bf16* d_succ_pair, int width, int depths, float cap, int mode,
                        const DevGen* g, const flyx_tree_calibration* c_dev, bool probs) -> bool {
    CK(cudaMemset(d_one, 0xff, size_t(max_rows) * sizeof(int)));
    CK(cudaMemset(d_two, 0xff, size_t(max_rows) * sizeof(int)));
    CK(cudaMemset(p_one, 0xff, size_t(max_rows) * sizeof(float)));
    CK(cudaMemset(p_two, 0xff, size_t(max_rows) * sizeof(float)));
    CK(cudaMemset(m_one, 0xff, size_t(max_rows) * sizeof(float)));
    CK(cudaMemset(m_two, 0xff, size_t(max_rows) * sizeof(float)));
    CK(cudaMemset(t_one, 0xff, sizeof(TreeRows)));
    CK(cudaMemset(t_two, 0xff, sizeof(TreeRows)));
    if (rank > 0 && p != Po && depths > 0) CK(cudaMemset(pairs, 0xff, pair_bytes));
    selector_tree(p, d_cand, d_unary, k, d_hid, rank, d_pred_ref, d_succ_ref, width, depths, d_oracle, d_one, t_one, 0,
                  cap, mode, g, c_dev, probs ? p_one : nullptr, probs ? m_one : nullptr);
    selector_tree(p, d_cand, d_unary, k, d_hid, rank, d_pred_pair, d_succ_pair, width, depths, d_oracle, d_two, t_two,
                  0, cap, mode, g, c_dev, probs ? p_two : nullptr, probs ? m_two : nullptr, pairs);
    const bool ok = bytes(d_one, size_t(max_rows) * sizeof(int)) == bytes(d_two, size_t(max_rows) * sizeof(int)) &&
                    bytes(t_one, sizeof(TreeRows)) == bytes(t_two, sizeof(TreeRows)) &&
                    bytes(p_one, size_t(max_rows) * sizeof(float)) == bytes(p_two, size_t(max_rows) * sizeof(float)) &&
                    bytes(m_one, size_t(max_rows) * sizeof(float)) == bytes(m_two, size_t(max_rows) * sizeof(float));
    if (!ok && diffs < 5) {
      ++diffs;
      std::printf("  diff [%s]: k %d rank %d width %d depths %d sampled %d cap %.0f mode %d cal %d probs %d oracle %d\n",
                  tag, k, rank, width, depths, int(g != nullptr), double(cap), mode, int(c_dev != nullptr), int(probs),
                  int(p == Po));
    }
    return ok;
  };

  // 1. Main shape sweep across k, rank (staged, un-staged, host-mapped, rank=0), depths, width, sampling, softcaps,
  //    calibration, and prob/margin outputs.
  bool sweep_ok = true, rank0_untouched = true;
  int sweep_runs = 0;
  struct Shape {
    int k, rank;
    bool host, full;
  };
  const Shape shapes[] = {
      {1, 64, false, false},    {4, 64, false, false},    {8, 256, false, false},
      {16, 256, false, true},   {16, 256, true, false},   {16, 512, false, false},
      {17, 37, false, false},   {32, 256, false, false},  {32, 512, false, false},
      {16, 2048, false, false}, {8, 0, false, false},
  };
  for (const Shape& sh : shapes) {
    const int k = sh.k, rank = sh.rank, rk = std::max(rank, 1);
    const size_t n_cand = size_t(max_d) * size_t(k);
    std::vector<int> cand(n_cand);
    for (int& c : cand) c = int(rng() % uint32_t(V));
    Vec unary = randv(n_cand, 2.0), hid = randv(size_t(max_d) * size_t(rk), 0.5);
    Vec pred = randv(size_t(V) * size_t(rk), 0.3), succ = randv(size_t(V) * size_t(rk), 0.3);
    round_bf16(pred);
    round_bf16(succ);
    int* d_cand = up_plane(cand);
    float *d_unary = up(unary), *d_hid = rank ? up(hid) : nullptr;
    bf16 *d_pred = rank ? up_bf16(pred) : nullptr, *d_succ = rank ? up_bf16(succ) : nullptr;
    bf16 *h_pred = nullptr, *h_succ = nullptr;
    if (sh.host) {
      h_pred = host_mapped(d_pred, size_t(V) * size_t(rank));
      h_succ = host_mapped(d_succ, size_t(V) * size_t(rank));
    }
    const bf16* pred_pair = sh.host ? h_pred : d_pred;
    const bf16* succ_pair = sh.host ? h_succ : d_succ;
    if (rank == 0) CK(cudaMemset(pairs, 0xff, pair_bytes));
    for (int depths : {1, 2, 4, 7, 15})
      for (int width : {1, 3, 7, 15}) {
        if (sh.full) {
          for (int sampled : {0, 1})
            for (const auto& [cap, mode] : {std::pair{0.f, int(FLYX_DFLASH2_SOFTCAP_BEFORE)},
                                            std::pair{3.f, int(FLYX_DFLASH2_SOFTCAP_BEFORE)},
                                            std::pair{3.f, int(FLYX_DFLASH2_SOFTCAP_AFTER)}})
              for (int cal_on : {0, 1})
                for (int probs : {1, 0}) {
                  const bool ok = check_case("sweep", P, d_cand, d_unary, k, d_hid, rank, d_pred, d_succ, pred_pair,
                                             succ_pair, width, depths, cap, mode, sampled ? G : nullptr,
                                             cal_on ? d_cal : nullptr, probs != 0);
                  sweep_ok = sweep_ok && ok;
                  ++sweep_runs;
                }
        } else {
          struct Mode {
            bool sampled;
            float cap;
            int mode;
            bool cal, probs;
          };
          const Mode modes[] = {
              {false, 0.f, FLYX_DFLASH2_SOFTCAP_BEFORE, false, true},
              {true, 3.f, FLYX_DFLASH2_SOFTCAP_BEFORE, true, true},
              {false, 3.f, FLYX_DFLASH2_SOFTCAP_AFTER, true, false},
          };
          for (const Mode& m : modes) {
            const bool ok = check_case(sh.host ? "host" : "sweep", P, d_cand, d_unary, k, d_hid, rank, d_pred, d_succ,
                                       pred_pair, succ_pair, width, depths, m.cap, m.mode, m.sampled ? G : nullptr,
                                       m.cal ? d_cal : nullptr, m.probs);
            sweep_ok = sweep_ok && ok;
            ++sweep_runs;
          }
        }
      }
    if (rank == 0) rank0_untouched = rank0_untouched && pairs_untouched();
    if (sh.host) {
      CK(cudaFreeHost(h_pred));
      CK(cudaFreeHost(h_succ));
    }
    for (void* x : std::initializer_list<void*>{d_cand, d_unary, d_hid, d_pred, d_succ})
      if (x) CK(cudaFree(x));
  }

  // 2. Edge cases: duplicate candidate tokens, exact ties, -INFINITY / NaN / q=1 degenerate probabilities,
  //    k=1 fallback non-expansion, NaN calibration, oracle chains, and depths=0 fallback.
  bool edge_ok = true, oracle_untouched = true, depth0_untouched = true;
  int edge_runs = 0;
  {
    const int rank = 64;
    Vec pred = randv(size_t(V) * size_t(rank), 0.3), succ = randv(size_t(V) * size_t(rank), 0.3);
    round_bf16(pred);
    round_bf16(succ);
    bf16 *d_pred = up_bf16(pred), *d_succ = up_bf16(succ);
    Vec hid = randv(size_t(max_d) * size_t(rank), 0.5);
    Vec hid_zero(size_t(max_d) * size_t(rank), 0.0);
    float *d_hid = up(hid), *d_hid_zero = up(hid_zero);

    // 2a. Duplicate candidate tokens within every depth and across depths (plus all-identical siblings).
    for (int k : {4, 16, 32}) {
      const size_t n_cand = size_t(max_d) * size_t(k);
      std::vector<int> cand_dup(n_cand);
      const int pool[3] = {hp.anchor, 17, 42};
      for (size_t i = 0; i < n_cand; ++i) cand_dup[i] = pool[i % 3];
      Vec unary_dup = randv(n_cand, 1.5);
      int* d_cand = up_plane(cand_dup);
      float* d_unary = up(unary_dup);
      for (int depths : {2, 7, 15})
        for (int width : {3, 7, 15})
          for (int sampled : {0, 1})
            for (int cal_on : {0, 1}) {
              const bool ok = check_case("dup", P, d_cand, d_unary, k, d_hid, rank, d_pred, d_succ, d_pred, d_succ,
                                         width, depths, 0.f, FLYX_DFLASH2_SOFTCAP_BEFORE, sampled ? G : nullptr,
                                         cal_on ? d_cal : nullptr, true);
              edge_ok = edge_ok && ok;
              ++edge_runs;
            }
      CK(cudaFree(d_cand));
      CK(cudaFree(d_unary));
    }
    {  // Every candidate slot identical token id (forces duplicate-token siblings at every depth)
      const int k = 8;
      const size_t n_cand = size_t(max_d) * size_t(k);
      std::vector<int> cand_all(n_cand, 77);
      Vec unary_all = randv(n_cand, 0.5);
      int* d_cand = up_plane(cand_all);
      float* d_unary = up(unary_all);
      const bool ok = check_case("all_same_tok", P, d_cand, d_unary, k, d_hid, rank, d_pred, d_succ, d_pred, d_succ, 15,
                                 4, 0.f, FLYX_DFLASH2_SOFTCAP_BEFORE, nullptr, d_cal, true);
      edge_ok = edge_ok && ok;
      ++edge_runs;
      CK(cudaFree(d_cand));
      CK(cudaFree(d_unary));
    }

    // 2b. Exact ties (identical unary, zero hid).
    for (int k : {1, 4, 16, 32}) {
      const size_t n_cand = size_t(max_d) * size_t(k);
      std::vector<int> cand_tie(n_cand);
      for (size_t i = 0; i < n_cand; ++i) cand_tie[i] = int((i * 13u + 5u) % uint32_t(V));
      std::vector<float> unary_tie(n_cand, 1.25f);
      int* d_cand = up_plane(cand_tie);
      float* d_unary = up_plane(unary_tie);
      for (int depths : {1, 4, 15})
        for (int width : {1, 7, 15})
          for (int cal_on : {0, 1}) {
            const bool ok = check_case("tie", P, d_cand, d_unary, k, d_hid_zero, rank, d_pred, d_succ, d_pred, d_succ,
                                       width, depths, 0.f, FLYX_DFLASH2_SOFTCAP_BEFORE, nullptr,
                                       cal_on ? d_cal : nullptr, true);
            edge_ok = edge_ok && ok;
            ++edge_runs;
          }
      CK(cudaFree(d_cand));
      CK(cudaFree(d_unary));
    }

    // 2c. Degenerate probabilities: partial -inf, all -inf at depth 0, all -inf at depth 1, q=1 dominant candidate,
    //     NaN unary, k=1 fallback non-expansion, NaN/extreme calibration, oracle chain, and depths=0 fallback.
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (int k : {1, 4, 16, 32}) {
      const size_t n_cand = size_t(max_d) * size_t(k);
      std::vector<int> cand_deg(n_cand);
      for (size_t i = 0; i < n_cand; ++i) cand_deg[i] = int((i * 31u + 11u) % uint32_t(V));
      int* d_cand = up_plane(cand_deg);

      // Partial -inf, all -inf depth 0, all -inf depth 1, dominant q=1, NaN at depth 1.
      std::vector<float> u_part(n_cand, 0.f), u_all0(n_cand, 0.f), u_all1(n_cand, 0.f), u_dom(n_cand, -60.f),
          u_nan(n_cand, 0.f);
      for (int d = 0; d < max_d; ++d)
        for (int c = 0; c < k; ++c) {
          const size_t idx = size_t(d) * size_t(k) + size_t(c);
          const float base = float((c % 5) - 2) * 0.4f;
          u_part[idx] = (c > 0 && (c % 2 == 1)) ? ninf : base;
          u_all0[idx] = d == 0 ? ninf : base;
          u_all1[idx] = d == 1 ? ninf : base;
          u_dom[idx] = c == (d % k) ? 60.f : -60.f;
          u_nan[idx] = (d == 1 && c == 0) ? qnan : base;
        }
      struct Deg {
        const char* name;
        const std::vector<float>* u;
        int depths, width;
        const flyx_tree_calibration* c_dev;
      };
      const Deg degs[] = {
          {"part_ninf", &u_part, 7, 15, nullptr},
          {"part_ninf_cal", &u_part, 7, 15, d_cal},
          {"all_ninf_d0", &u_all0, 4, 7, d_cal},
          {"all_ninf_d1", &u_all1, 4, 15, d_cal},
          {"dominant_q1", &u_dom, 7, 15, nullptr},
          {"dominant_q1_cal", &u_dom, 7, 15, d_cal},
          {"nan_d1", &u_nan, 4, 15, d_cal},
          {"nan_cal", &u_part, 7, 15, d_cal_deg},
          {"k1_fallback", &u_dom, 2, 7, d_cal},
      };
      for (const Deg& dg : degs) {
        float* d_unary = up_plane(*dg.u);
        for (int sampled : {0, 1}) {
          const bool ok = check_case(dg.name, P, d_cand, d_unary, k, d_hid, rank, d_pred, d_succ, d_pred, d_succ,
                                     dg.width, dg.depths, 0.f, FLYX_DFLASH2_SOFTCAP_BEFORE, sampled ? G : nullptr,
                                     dg.c_dev, true);
          edge_ok = edge_ok && ok;
          ++edge_runs;
        }
        CK(cudaFree(d_unary));
      }

      // Oracle mode (pairs must stay untouched) and depths=0 fallback (pairs must stay untouched).
      if (k == 16) {
        float* d_unary = up_plane(u_dom);
        CK(cudaMemset(pairs, 0xff, pair_bytes));
        for (int depths : {1, 7, 15})
          for (int width : {1, 7, 15}) {
            const bool ok = check_case("oracle", Po, d_cand, d_unary, k, d_hid, rank, d_pred, d_succ, d_pred, d_succ,
                                       width, depths, 0.f, FLYX_DFLASH2_SOFTCAP_BEFORE, nullptr, d_cal, true);
            edge_ok = edge_ok && ok;
            ++edge_runs;
          }
        oracle_untouched = oracle_untouched && pairs_untouched();

        CK(cudaMemset(pairs, 0xff, pair_bytes));
        const bool ok_d0 = check_case("depth0", P, d_cand, d_unary, k, d_hid, rank, d_pred, d_succ, d_pred, d_succ, 7,
                                      0, 0.f, FLYX_DFLASH2_SOFTCAP_BEFORE, nullptr, d_cal, true);
        edge_ok = edge_ok && ok_d0;
        ++edge_runs;
        depth0_untouched = depth0_untouched && pairs_untouched();
        CK(cudaFree(d_unary));
      }
      CK(cudaFree(d_cand));
    }

    for (void* x : std::initializer_list<void*>{d_pred, d_succ, d_hid, d_hid_zero}) CK(cudaFree(x));
  }

  // 3. CUDA graph capture & replay at k = 32, depths = 15, width = 15 (take_smem = 61312 B > 48 KiB):
  //    verify 0-ULP bit-identical output against single-block k_selector_tree across greedy, coupled-sampled,
  //    and oracle replays using the same captured graph.
  bool graph_ok = true;
  int graph_replays = 0;
  {
    constexpr int k = 32;
    constexpr int depths = 15;
    constexpr int width = 15;
    constexpr int rank = 256;
    const size_t n_cand = static_cast<size_t>(depths) * static_cast<size_t>(k);
    const size_t n_hid = static_cast<size_t>(depths) * static_cast<size_t>(rank);
    const size_t n_codebook = static_cast<size_t>(V) * static_cast<size_t>(rank);
    const size_t out_int_bytes = static_cast<size_t>(max_rows) * sizeof(int);
    const size_t out_flt_bytes = static_cast<size_t>(max_rows) * sizeof(float);

    std::vector<int> cand(n_cand);
    for (int& c : cand) c = int(rng() % uint32_t(V));
    Vec unary = randv(n_cand, 2.0);
    Vec hid = randv(n_hid, 0.5);
    Vec pred = randv(n_codebook, 0.3);
    Vec succ = randv(n_codebook, 0.3);
    round_bf16(pred);
    round_bf16(succ);

    int* d_cand = up_plane(cand);
    float* d_unary = up(unary);
    float* d_hid = up(hid);
    bf16* d_pred = up_bf16(pred);
    bf16* d_succ = up_bf16(succ);
    DevParams* d_Pg = dev<DevParams>(1);
    DevGen* d_Gg = dev<DevGen>(1);

    cudaStream_t st = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CK(cudaStreamCreate(&st));
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    selector_tree(d_Pg, d_cand, d_unary, k, d_hid, rank, d_pred, d_succ, width, depths, d_oracle, d_two, t_two, st,
                  3.f, FLYX_DFLASH2_SOFTCAP_BEFORE, d_Gg, d_cal, p_two, m_two, pairs);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&graph_exec, graph, 0));

    struct ReplayCfg {
      int position;
      int anchor;
      int oracle_len;
      float temperature;
      uint64_t seed;
    };
    const ReplayCfg replays[] = {
        {41, 2711, 0, 0.f, 0ull},
        {41, 2711, 0, 0.8f, 4242ull},
        {57, 1337, 0, 0.7f, 99991ull},
        {41, 2711, 50, 0.f, 0ull},
    };
    for (const ReplayCfg& rc : replays) {
      DevParams cur_p{};
      cur_p.position = rc.position;
      cur_p.anchor = rc.anchor;
      cur_p.oracle_len = rc.oracle_len;
      DevGen cur_g{};
      cur_g.temperature = rc.temperature;
      cur_g.top_p = 1.f;
      cur_g.top_k = 0;
      cur_g.seed = rc.seed;

      CK(cuda_copy(d_Pg, &cur_p, sizeof(cur_p), cudaMemcpyHostToDevice));
      CK(cuda_copy(d_Gg, &cur_g, sizeof(cur_g), cudaMemcpyHostToDevice));
      CK(cudaMemset(d_one, 0xff, out_int_bytes));
      CK(cudaMemset(d_two, 0xff, out_int_bytes));
      CK(cudaMemset(p_one, 0xff, out_flt_bytes));
      CK(cudaMemset(p_two, 0xff, out_flt_bytes));
      CK(cudaMemset(m_one, 0xff, out_flt_bytes));
      CK(cudaMemset(m_two, 0xff, out_flt_bytes));
      CK(cudaMemset(t_one, 0xff, sizeof(TreeRows)));
      CK(cudaMemset(t_two, 0xff, sizeof(TreeRows)));
      CK(cudaMemset(pairs, 0xff, pair_bytes));

      selector_tree(d_Pg, d_cand, d_unary, k, d_hid, rank, d_pred, d_succ, width, depths, d_oracle, d_one, t_one, 0,
                    3.f, FLYX_DFLASH2_SOFTCAP_BEFORE, d_Gg, d_cal, p_one, m_one);
      CK(cudaDeviceSynchronize());

      CK(cudaGraphLaunch(graph_exec, st));
      CK(cudaStreamSynchronize(st));

      const bool ok = bytes(d_one, out_int_bytes) == bytes(d_two, out_int_bytes) &&
                      bytes(t_one, sizeof(TreeRows)) == bytes(t_two, sizeof(TreeRows)) &&
                      bytes(p_one, out_flt_bytes) == bytes(p_two, out_flt_bytes) &&
                      bytes(m_one, out_flt_bytes) == bytes(m_two, out_flt_bytes);
      if (!ok && diffs < 5) {
        ++diffs;
        std::printf("  diff [graph]: pos %d anchor %d oracle_len %d T %.2f\n", rc.position, rc.anchor, rc.oracle_len,
                    double(rc.temperature));
      }
      graph_ok = graph_ok && ok;
      ++graph_replays;
    }

    CK(cudaGraphExecDestroy(graph_exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));
    for (void* x : std::initializer_list<void*>{d_cand, d_unary, d_hid, d_pred, d_succ, d_Pg, d_Gg}) CK(cudaFree(x));
  }

  std::printf("  %-4s selector_tree over pairs == single-block k_selector_tree, byte for byte (%d trees)\n",
              sweep_ok ? "ok" : "FAIL", sweep_runs);
  g_fail += !sweep_ok;
  std::printf("  %-4s selector_tree edge cases (duplicates, ties, -inf/NaN/q=1, oracle, depth 0) (%d trees)\n",
              edge_ok ? "ok" : "FAIL", edge_runs);
  g_fail += !edge_ok;
  std::printf("  %-4s selector_tree CUDA graph capture/replay at k=32 (take_smem > 48 KiB, %d replays)\n",
              graph_ok ? "ok" : "FAIL", graph_replays);
  g_fail += !graph_ok;
  std::printf("  %-4s rank 0 / oracle / depth 0: pairs table untouched\n",
              (rank0_untouched && oracle_untouched && depth0_untouched) ? "ok" : "FAIL");
  g_fail += !(rank0_untouched && oracle_untouched && depth0_untouched);
  for (void* x : std::initializer_list<void*>{P, Po, d_oracle, G, d_cal, d_cal_deg, pairs, d_one, d_two, p_one, p_two,
                                            m_one, m_two, t_one, t_two})
    CK(cudaFree(x));
}

namespace {
// stop_decide_block's choice taken by one thread, a draft and a bucket after another (no conditional handles): the
// order of every product and sum the block kernel keeps, whose bits it must give.
__device__ float serial_draft_prob(float prob, float margin, int pos, const flyx_stop_policy& pol) {
  if (prob <= 0.f) return pol.p_pos[pos < FLYX_MAX_ROWS ? pos : FLYX_MAX_ROWS - 1];
  const float p = fminf(fmaxf(prob, 1e-5f), 1.f - 1e-5f);
  const float lp = fminf(fmaxf(logf(p / (1.f - p)), -6.f), 10.f);
  const float mg = fminf(fmaxf(margin, 0.f), 12.f);
  const float z = fminf(fmaxf(pol.w_bias + pol.w_margin * mg + pol.w_logit_p * lp, -20.f), 20.f);
  return 1.f / (1.f + expf(-z));
}
__global__ void k_stop_block_serial(const float* prob, const float* margin, const flyx_stop_policy* pol,
                                    DevStopState* state) {
  const flyx_stop_policy P = *pol;
  const int n = P.n_buckets < 1 ? 1 : (P.n_buckets > FLYX_MAX_STOP_BUCKETS ? FLYX_MAX_STOP_BUCKETS : P.n_buckets);
  int best = n - 1;
  float last_s = 1.f;
  if (n > 1 && P.enabled) {
    int w_max = P.widths[n - 1];
    if (w_max < 0) w_max = 0;
    if (w_max > FLYX_MAX_ROWS) w_max = FLYX_MAX_ROWS;
    float S[FLYX_MAX_ROWS];
    float prod = 1.f;
    for (int k = 0; k < w_max; ++k) {
      prod *= serial_draft_prob(prob[k], margin[k], k, P);
      S[k] = prod;
    }
    last_s = prod;
    best = 0;
    float best_val = -1e30f;
    const float c0 = P.costs[0];
    for (int b = 0; b < n; ++b) {
      int wb = P.widths[b];
      if (wb < 0) wb = 0;
      if (wb > w_max) wb = w_max;
      float etok = 1.f;
      for (int k = 0; k < wb; ++k) etok += S[k];
      const float val = etok - P.lambda * (P.costs[b] - c0);
      if (val > best_val) {
        best_val = val;
        best = b;
      }
    }
  }
  state->survival = last_s;
  state->decision = best;
  state->verify_bucket = best;
}
}  // namespace

void test_stop_decide() {
  std::printf("stop_decide (sequential & block confidence stopping)\n");
  flyx_stop_policy pol{};
  pol.enabled = 1;
  pol.n_buckets = 5;
  const int ws[5] = {1, 3, 5, 7, 12};
  const float cs[5] = {17.5f, 20.7f, 23.8f, 26.8f, 34.5f};
  for (int i = 0; i < 5; ++i) {
    pol.widths[i] = ws[i];
    pol.costs[i] = cs[i];
  }
  for (int k = 0; k < FLYX_MAX_ROWS; ++k) pol.p_pos[k] = std::max(0.20f, 0.90f - 0.045f * float(k));
  pol.w_bias = -0.60f;
  pol.w_margin = 0.27f;
  pol.w_logit_p = 0.20f;
  pol.lambda = 0.165f;

  flyx_stop_policy* dpol = dev<flyx_stop_policy>(1);
  DevStopState* dst = dev<DevStopState>(1);
  float* dprob = dev<float>(FLYX_MAX_ROWS);
  float* dmargin = dev<float>(FLYX_MAX_ROWS);

  seed("stop_decide");
  std::uniform_real_distribution<double> u_prob(0.15, 0.9995), u_margin(0.05, 16.0);

  bool step_ok = true, block_ok = true;
  Vec got_s, want_s;
  for (int trial = 0; trial < 32; ++trial) {
    flyx_stop_policy cur = pol;
    if (trial == 0) cur.enabled = 0;
    CK(cuda_copy(dpol, &cur, sizeof(cur), cudaMemcpyHostToDevice));
    std::vector<float> hp(FLYX_MAX_ROWS), hm(FLYX_MAX_ROWS);
    std::vector<double> dp(FLYX_MAX_ROWS), dm(FLYX_MAX_ROWS);
    for (int k = 0; k < FLYX_MAX_ROWS; ++k) {
      if (trial == 1) {
        hp[size_t(k)] = 0.f;
        hm[size_t(k)] = 0.f;
      } else {
        hp[size_t(k)] = float(u_prob(rng));
        hm[size_t(k)] = float(u_margin(rng));
      }
      dp[size_t(k)] = hp[size_t(k)];
      dm[size_t(k)] = hm[size_t(k)];
    }
    CK(cuda_copy(dprob, hp.data(), sizeof(float) * FLYX_MAX_ROWS, cudaMemcpyHostToDevice));
    CK(cuda_copy(dmargin, hm.data(), sizeof(float) * FLYX_MAX_ROWS, cudaMemcpyHostToDevice));

    StopCondHandles zero_h{};
    for (const bool earlier : {false, true}) {  // a stop verifies its own checkpoint, or the prefix that pays
      double ref_s = 1.0;
      for (int b = 0; b < cur.n_buckets; ++b) {
        const int w1 = cur.widths[b];
        int want_v = -1;
        const int want_c = ops::stop_decide_step_ref(dp.data(), dm.data(), cur, b, w1, earlier, &ref_s, &want_v);
        stop_decide_step(dprob, dmargin, dpol, dst, b, w1, 0, zero_h, earlier, 0);
        DevStopState got{};
        CK(cuda_copy(&got, dst, sizeof(got), cudaMemcpyDeviceToHost));
        got_s.push_back(double(got.survival));
        want_s.push_back(ref_s);
        step_ok = step_ok && (got.decision == want_c) && (got.verify_bucket == want_v) && (earlier || want_v == b);
      }
    }

    const int want_b = ops::stop_decide_block_ref(dp.data(), dm.data(), cur);
    stop_decide_block(dprob, dmargin, dpol, dst, zero_h, 0);
    DevStopState got_b{};
    CK(cuda_copy(&got_b, dst, sizeof(got_b), cudaMemcpyDeviceToHost));
    block_ok = block_ok && (got_b.decision == want_b);
  }
  expect("survival probability against float64", got_s, want_s, 1e-5);
  std::printf("  %-4s sequential stop_decide_step matches float64 reference\n", step_ok ? "ok" : "FAIL");
  std::printf("  %-4s parallel stop_decide_block matches float64 reference\n", block_ok ? "ok" : "FAIL");
  g_fail += !step_ok + !block_ok;

  {  // stop_decide_block against one thread's walk over the drafts and buckets, byte for byte: random policies of 1 to
     // FLYX_MAX_STOP_BUCKETS buckets, widths 0 to past FLYX_MAX_ROWS, drafts with no confidence (the prior), off
    DevStopState* d_serial = dev<DevStopState>(1);
    std::uniform_int_distribution<int> u_n(1, FLYX_MAX_STOP_BUCKETS), u_w(0, FLYX_MAX_ROWS + 2);
    std::uniform_real_distribution<double> u_cost(10.0, 40.0), u_unit(0.0, 1.0);
    bool same = true;
    for (int trial = 0; trial < 256; ++trial) {
      flyx_stop_policy cur = pol;
      cur.enabled = trial % 17 != 0;
      cur.n_buckets = u_n(rng);
      std::vector<int> w(FLYX_MAX_STOP_BUCKETS);
      for (int& x : w) x = u_w(rng);
      std::sort(w.begin(), w.end());
      for (int b = 0; b < FLYX_MAX_STOP_BUCKETS; ++b) {
        cur.widths[b] = w[size_t(b)];
        cur.costs[b] = float(u_cost(rng));
      }
      for (int k = 0; k < FLYX_MAX_ROWS; ++k) cur.p_pos[k] = float(u_unit(rng));
      cur.lambda = float(0.4 * u_unit(rng));
      std::vector<float> hp(FLYX_MAX_ROWS), hm(FLYX_MAX_ROWS);
      for (int k = 0; k < FLYX_MAX_ROWS; ++k) {
        hp[size_t(k)] = trial % 5 == 0 && k % 3 == 0 ? 0.f : float(u_prob(rng));
        hm[size_t(k)] = float(u_margin(rng));
      }
      CK(cuda_copy(dpol, &cur, sizeof(cur), cudaMemcpyHostToDevice));
      CK(cuda_copy(dprob, hp.data(), sizeof(float) * FLYX_MAX_ROWS, cudaMemcpyHostToDevice));
      CK(cuda_copy(dmargin, hm.data(), sizeof(float) * FLYX_MAX_ROWS, cudaMemcpyHostToDevice));
      stop_decide_block(dprob, dmargin, dpol, dst, StopCondHandles{}, 0);
      k_stop_block_serial<<<1, 1>>>(dprob, dmargin, dpol, d_serial);
      DevStopState a{}, b{};
      CK(cuda_copy(&a, dst, sizeof(a), cudaMemcpyDeviceToHost));
      CK(cuda_copy(&b, d_serial, sizeof(b), cudaMemcpyDeviceToHost));
      same = same && std::memcmp(&a, &b, sizeof(a)) == 0;
    }
    std::printf("  %-4s stop_decide_block == one thread's choice, byte for byte (256 policies)\n", same ? "ok" : "FAIL");
    g_fail += !same;
    CK(cuda_copy(dpol, &pol, sizeof(pol), cudaMemcpyHostToDevice));
    CK(cudaFree(d_serial));
  }

  // Out-of-bounds n_buckets / widths must clamp cleanly inside FLYX_MAX_STOP_BUCKETS and FLYX_MAX_ROWS.
  flyx_stop_policy oob = pol;
  oob.enabled = 1;
  oob.n_buckets = FLYX_MAX_STOP_BUCKETS + 7;
  for (int i = 0; i < FLYX_MAX_STOP_BUCKETS; ++i) oob.widths[i] = FLYX_MAX_ROWS + 32;
  CK(cuda_copy(dpol, &oob, sizeof(oob), cudaMemcpyHostToDevice));
  StopCondHandles zero_h{};
  stop_decide_step(dprob, dmargin, dpol, dst, 0, FLYX_MAX_ROWS + 5, 0, zero_h, true, 0);
  DevStopState got_oob_s{};
  CK(cuda_copy(&got_oob_s, dst, sizeof(got_oob_s), cudaMemcpyDeviceToHost));
  stop_decide_block(dprob, dmargin, dpol, dst, zero_h, 0);
  DevStopState got_oob_b{};
  CK(cuda_copy(&got_oob_b, dst, sizeof(got_oob_b), cudaMemcpyDeviceToHost));
  const bool oob_ok = std::isfinite(got_oob_s.survival) && std::isfinite(got_oob_b.survival) &&
                      got_oob_s.verify_bucket >= 0 && got_oob_s.verify_bucket < FLYX_MAX_STOP_BUCKETS &&
                      got_oob_b.decision >= 0 && got_oob_b.decision < FLYX_MAX_STOP_BUCKETS;
  std::printf("  %-4s stop_decide clamps out-of-bounds n_buckets and widths\n", oob_ok ? "ok" : "FAIL");
  g_fail += !oob_ok;

#if CUDART_VERSION >= 12040
  // The step decisions inside a conditional graph, as an adaptive round captures them (runtime/runner.cpp): each
  // step's kernel sets the next draft body's handle or one verify body's, and here the bodies leave marks.  Against
  // the same kernel's decisions a step at a time (checked against float64 above): the draft bodies up to the stop ran
  // and no other, and of the verify bodies only one: the stop's own checkpoint's, or with earlier_prefix the one of
  // the prefix the stop chose.
  for (const bool earlier : {false, true}) {
    constexpr int M = 5;  // pol.n_buckets
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    int* marks = dev<int>(2 * M);  // [1, M): the draft bodies; [M, 2 M): the verify bodies
    cudaGraph_t graph;
    CK(cudaGraphCreate(&graph, 0));
    cudaGraphConditionalHandle h_ver[M] = {}, h_draft[M] = {};
    StopCondHandles ver{};
    for (int j = 0; j < M; ++j) {
      CK(cudaGraphConditionalHandleCreate(&h_ver[j], graph, 0, cudaGraphCondAssignDefault));
      ver.h[j] = static_cast<unsigned long long>(h_ver[j]);
      if (j > 0) CK(cudaGraphConditionalHandleCreate(&h_draft[j], graph, 0, cudaGraphCondAssignDefault));
    }
    auto capture = [&](cudaGraph_t into, const std::vector<cudaGraphNode_t>& deps, auto&& fn,
                       std::vector<cudaGraphNode_t>* leaves) {
      CK(cudaStreamBeginCaptureToGraph(st, into, deps.empty() ? nullptr : deps.data(), nullptr, deps.size(),
                                       cudaStreamCaptureModeThreadLocal));
      fn();
      if (leaves) {
        cudaStreamCaptureStatus status{};
        const cudaGraphNode_t* last = nullptr;
        size_t n_last = 0;
        CK(cudaStreamGetCaptureInfo(st, &status, nullptr, nullptr, &last, nullptr, &n_last));
        leaves->assign(last, last + n_last);
      }
      cudaGraph_t ended = nullptr;
      CK(cudaStreamEndCapture(st, &ended));
    };
    auto body_of = [&](cudaGraphConditionalHandle h, const std::vector<cudaGraphNode_t>& deps, cudaGraphNode_t* node) {
      cudaGraphNodeParams np{};
      np.type = cudaGraphNodeTypeConditional;
      np.conditional.handle = h;
      np.conditional.type = cudaGraphCondTypeIf;
      np.conditional.size = 1;
      CK(cudaGraphAddNode(node, graph, deps.empty() ? nullptr : deps.data(), nullptr, deps.size(), &np));
      return np.conditional.phGraph_out[0];
    };
    std::vector<cudaGraphNode_t> prev;
    capture(graph, {}, [&] {
      stop_decide_step(dprob, dmargin, dpol, dst, 0, ws[0], static_cast<unsigned long long>(h_draft[1]), ver, earlier,
                       st);
    }, &prev);
    for (int j = 1; j < M; ++j) {
      cudaGraphNode_t node = nullptr;
      const cudaGraph_t body = body_of(h_draft[j], prev, &node);
      const unsigned long long next = j + 1 < M ? static_cast<unsigned long long>(h_draft[j + 1]) : 0ull;
      capture(body, {}, [&] {
        CK(cudaMemsetAsync(marks + j, 1, sizeof(int), st));
        stop_decide_step(dprob, dmargin, dpol, dst, j, ws[j], next, ver, earlier, st);
      }, nullptr);
      prev = {node};
    }
    for (int j = 0; j < M; ++j) {
      cudaGraphNode_t node = nullptr;
      const cudaGraph_t body = body_of(h_ver[j], prev, &node);
      capture(body, {}, [&] { CK(cudaMemsetAsync(marks + M + j, 1, sizeof(int), st)); }, nullptr);
    }
    cudaGraphExec_t exec;
    CK(cudaGraphInstantiate(&exec, graph, 0));

    bool graph_ok = true;
    int before = 0, widest = 0;  // stops that verify an earlier prefix; walks through the last checkpoint
    for (int trial = 0; trial < 24; ++trial) {
      flyx_stop_policy cur = pol;
      if (trial == 0) cur.enabled = 0;  // every draft body, the last verify body
      CK(cuda_copy(dpol, &cur, sizeof(cur), cudaMemcpyHostToDevice));
      std::vector<float> hp(FLYX_MAX_ROWS), hm(FLYX_MAX_ROWS);
      for (int k = 0; k < FLYX_MAX_ROWS; ++k) {
        hp[size_t(k)] = float(u_prob(rng));
        hm[size_t(k)] = float(u_margin(rng));
        // A sure first draft and unsure ones after it: steps are taken on the positions' rates, and with the drafts'
        // confidences in hand a prefix shorter than what was drafted is the one that pays.
        if (trial == 1) {
          hp[size_t(k)] = k == 0 ? 0.995f : 0.16f;
          hm[size_t(k)] = k == 0 ? 10.f : 0.05f;
        }
      }
      CK(cuda_copy(dprob, hp.data(), sizeof(float) * FLYX_MAX_ROWS, cudaMemcpyHostToDevice));
      CK(cuda_copy(dmargin, hm.data(), sizeof(float) * FLYX_MAX_ROWS, cudaMemcpyHostToDevice));
      int stop = 0, verify = 0;  // the bucket whose step stops, the bucket it verifies
      for (;; ++stop) {
        stop_decide_step(dprob, dmargin, dpol, dst, stop, ws[stop], 0, StopCondHandles{}, earlier, 0);
        DevStopState got{};
        CK(cuda_copy(&got, dst, sizeof(got), cudaMemcpyDeviceToHost));
        verify = got.verify_bucket;
        if (!got.decision || stop + 1 == M) break;
      }
      before += verify < stop;
      widest += stop == M - 1;
      if (trial == 1) graph_ok = graph_ok && stop > 0 && (earlier ? verify < stop : verify == stop);
      CK(cudaMemset(marks, 0, 2 * M * sizeof(int)));
      CK(cudaGraphLaunch(exec, st));
      CK(cudaStreamSynchronize(st));
      const auto ran = down_i(marks, 2 * M);
      for (int j = 1; j < M; ++j) graph_ok = graph_ok && (ran[size_t(j)] != 0) == (j <= stop);
      for (int j = 0; j < M; ++j) graph_ok = graph_ok && (ran[size_t(M + j)] != 0) == (j == verify);
    }
    graph_ok = graph_ok && widest > 0 && (earlier ? before > 0 : before == 0);
    std::printf("  %-4s stop_decide_step in a conditional graph (%s): the draft bodies up to the stop, one verify "
                "body (%d of 24 an earlier prefix, %d through the last checkpoint)\n",
                graph_ok ? "ok" : "FAIL", earlier ? "earlier prefixes" : "its own checkpoint", before, widest);
    g_fail += !graph_ok;
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));
  }
#endif
}

// Per-row log_softmax + deterministic top-K extraction (logprobs_rows) and accepted-path gather
// (gather_accepted_logprobs) against ops::logprobs_ref: vocab sizes 64/1024/32000, rows 1/4/16, top_k 0/1/5/20,
// equal-logit ties (lower ID wins), -inf/NaN edge rows, large +/-1e6 shifts (zero float32 cancellation), skipped
// target_id=-1 rows, generation mode (want_logprobs=0 no-op and want_logprobs=1), 0-ULP immutability of logits,
// and chain/tree/single_row gather into both device and mapped pinned host ring buffers.
void test_logprobs_rows() {
  std::printf("logprobs_rows + gather_accepted_logprobs\n");
  seed("logprobs_rows");
  constexpr double kTol = 1e-5;
  auto lp_match = [](float got, float ref, double tol, double* worst) -> bool {
    if (std::isnan(ref)) return std::isnan(got);
    if (std::isinf(ref)) return std::isinf(got) && ((got < 0.f) == (ref < 0.f));
    if (!std::isfinite(got)) return false;
    const double d = std::fabs(double(got) - double(ref));
    if (worst && d > *worst) *worst = d;
    return d <= tol;
  };
  int bad = 0;
  double worst_lp = 0.0;
  double worst_top = 0.0;
  int immut_bad = 0;

  const int vocabs[] = {64, 1024, 32000};
  const int row_counts[] = {1, 4, 16};
  const int top_ks[] = {0, 1, 5, FLYX_MAX_TOP_LOGPROBS};

  for (int V : vocabs) {
    for (int rows : row_counts) {
      Vec lg = randv(size_t(rows) * size_t(V), 3.0);
      // Plant edge cases across rows:
      // Row 0: equal-logit tie across distant indices (lower ID must win).
      lg[7] = lg[V / 2] = lg[V - 1] = 12.5;
      // Row 1 (if present): large positive shift +1e6 (guards against z - (m + log_ws) float32 cancellation).
      if (rows > 1) {
        for (int v = 0; v < V; ++v) lg[size_t(V) + size_t(v)] += 1e6;
      }
      // Row 2 (if present): large negative shift -1e6 and -inf entries.
      if (rows > 2) {
        for (int v = 0; v < V; ++v) lg[size_t(2) * size_t(V) + size_t(v)] -= 1e6;
        lg[size_t(2) * size_t(V) + 0] = -INFINITY;
        lg[size_t(2) * size_t(V) + size_t(V - 1)] = -INFINITY;
      }
      // Round inputs to float32 before comparing against ops::logprobs_ref (exact float32 input match).
      std::vector<float> h_logits(lg.size());
      for (size_t i = 0; i < lg.size(); ++i) h_logits[i] = float(lg[i]);
      float* d_logits = dev<float>(h_logits.size());
      CK(cuda_copy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

      std::vector<int32_t> h_targets(static_cast<size_t>(rows));
      for (int r = 0; r < rows; ++r) {
        h_targets[size_t(r)] = (r == rows - 1 && rows > 1) ? -1 : int32_t((r * 97 + 7) % V);
      }
      int32_t* d_targets = dev<int32_t>(size_t(rows));
      CK(cuda_copy(d_targets, h_targets.data(), size_t(rows) * sizeof(int32_t), cudaMemcpyHostToDevice));
      flyx_token_logprob* d_out = dev<flyx_token_logprob>(size_t(rows));

      for (int top_k : top_ks) {
        // Teacher-forcing scoring mode (G == nullptr; target_ids[r] == -1 skips row).
        CK(cudaMemset(d_out, 0x5A, size_t(rows) * sizeof(flyx_token_logprob)));
        logprobs_rows(d_logits, V, V, rows, d_targets, top_k, d_out, 0, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<flyx_token_logprob> got(static_cast<size_t>(rows));
        CK(cuda_copy(got.data(), d_out, size_t(rows) * sizeof(flyx_token_logprob), cudaMemcpyDeviceToHost));

        // Verify logits are 0-ULP unmodified.
        std::vector<float> after(h_logits.size());
        CK(cuda_copy(after.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(after.data(), h_logits.data(), h_logits.size() * sizeof(float)) != 0) ++immut_bad;

        for (int r = 0; r < rows; ++r) {
          if (h_targets[size_t(r)] < 0) {
            // Skipped row must remain untouched (0x5A sentinel).
            unsigned char sentinel = 0;
            std::memcpy(&sentinel, &got[size_t(r)].n_top, 1);
            if (sentinel != 0x5A) ++bad;
            continue;
          }
          flyx_token_logprob ref{};
          ops::logprobs_ref(h_logits.data() + size_t(r) * size_t(V), V, h_targets[size_t(r)], top_k, &ref);
          if (!lp_match(got[size_t(r)].logprob, ref.logprob, kTol, &worst_lp)) ++bad;
          if (got[size_t(r)].n_top != ref.n_top) ++bad;
          for (int k = 0; k < ref.n_top; ++k) {
            if (got[size_t(r)].top_ids[k] != ref.top_ids[k]) ++bad;
            if (!lp_match(got[size_t(r)].top_logprobs[k], ref.top_logprobs[k], kTol, &worst_top)) ++bad;
          }
        }
      }

      // Generation mode: DevGen* G != nullptr with want_logprobs=0 (no-op) vs want_logprobs=1.
      {
        std::vector<int32_t> gen_targets(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) gen_targets[size_t(r)] = int32_t((r * 31 + 3) % V);
        CK(cuda_copy(d_targets, gen_targets.data(), size_t(rows) * sizeof(int32_t), cudaMemcpyHostToDevice));

        DevGen hg{};
        hg.want_logprobs = 0;
        hg.top_logprobs = 5;
        DevGen* dG = dev<DevGen>(1);
        CK(cuda_copy(dG, &hg, sizeof(hg), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_out, 0x33, size_t(rows) * sizeof(flyx_token_logprob)));
        logprobs_rows(d_logits, V, V, rows, d_targets, 0, d_out, 0, dG);
        CK(cudaDeviceSynchronize());
        std::vector<flyx_token_logprob> untouched(static_cast<size_t>(rows));
        CK(cuda_copy(untouched.data(), d_out, size_t(rows) * sizeof(flyx_token_logprob), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
          unsigned char b = 0;
          std::memcpy(&b, &untouched[size_t(r)].n_top, 1);
          if (b != 0x33) ++bad;
        }

        hg.want_logprobs = 1;
        hg.top_logprobs = 5;
        CK(cuda_copy(dG, &hg, sizeof(hg), cudaMemcpyHostToDevice));
        logprobs_rows(d_logits, V, V, rows, d_targets, 0, d_out, 0, dG);
        CK(cudaDeviceSynchronize());
        std::vector<flyx_token_logprob> got(static_cast<size_t>(rows));
        CK(cuda_copy(got.data(), d_out, size_t(rows) * sizeof(flyx_token_logprob), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
          flyx_token_logprob ref{};
          ops::logprobs_ref(h_logits.data() + size_t(r) * size_t(V), V, gen_targets[size_t(r)], 5, &ref);
          if (!lp_match(got[size_t(r)].logprob, ref.logprob, kTol, &worst_lp) || got[size_t(r)].n_top != ref.n_top)
            ++bad;
          for (int k = 0; k < ref.n_top; ++k) {
            if (got[size_t(r)].top_ids[k] != ref.top_ids[k]) ++bad;
            if (!lp_match(got[size_t(r)].top_logprobs[k], ref.top_logprobs[k], kTol, &worst_top)) ++bad;
          }
        }
        CK(cudaFree(dG));
      }

      CK(cudaFree(d_logits));
      CK(cudaFree(d_targets));
      CK(cudaFree(d_out));
    }
  }

  // Dedicated degenerate / extreme-shift edge-case rows:
  //   Row 0: all -INFINITY
  //   Row 1: partial NaN with finite target
  //   Row 2: partial NaN with NaN target and fewer than top_k non-NaN entries
  //   Row 3: all NaN
  //   Row 4: +/-1e6 shift with equal-logit ties and -INFINITY + NaN entries mixed in
  {
    const int V = 256;
    const int rows = 5;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h_logits(static_cast<size_t>(rows) * static_cast<size_t>(V), 0.f);
    // Row 0: all -INFINITY
    for (int v = 0; v < V; ++v) h_logits[size_t(v)] = -INFINITY;
    // Row 1: mostly finite, scattered NaNs; finite target
    for (int v = 0; v < V; ++v) h_logits[size_t(V) + size_t(v)] = -1.5f + 0.01f * float(v);
    h_logits[size_t(V) + 0] = qnan;
    h_logits[size_t(V) + 77] = qnan;
    h_logits[size_t(V) + 255] = qnan;
    // Row 2: mostly NaN, only 3 finite values (tests mixed finite + NaN top-K ordering & NaN target)
    for (int v = 0; v < V; ++v) h_logits[size_t(2) * size_t(V) + size_t(v)] = qnan;
    h_logits[size_t(2) * size_t(V) + 19] = 2.0f;
    h_logits[size_t(2) * size_t(V) + 42] = 2.0f;
    h_logits[size_t(2) * size_t(V) + 200] = -1.0f;
    // Row 3: all NaN
    for (int v = 0; v < V; ++v) h_logits[size_t(3) * size_t(V) + size_t(v)] = qnan;
    // Row 4: +1e6 shifted logits with equal-logit tie, -INFINITY, and NaN
    for (int v = 0; v < V; ++v) h_logits[size_t(4) * size_t(V) + size_t(v)] = 1e6f - 0.125f * float(v % 16);
    h_logits[size_t(4) * size_t(V) + 11] = 1e6f + 2.0f;
    h_logits[size_t(4) * size_t(V) + 131] = 1e6f + 2.0f;
    h_logits[size_t(4) * size_t(V) + 5] = -INFINITY;
    h_logits[size_t(4) * size_t(V) + 99] = qnan;

    const std::vector<int32_t> h_targets = {7, 5, 10, 3, 42};
    float* d_logits = dev<float>(h_logits.size());
    int32_t* d_targets = dev<int32_t>(size_t(rows));
    flyx_token_logprob* d_out = dev<flyx_token_logprob>(size_t(rows));
    CK(cuda_copy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cuda_copy(d_targets, h_targets.data(), h_targets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int top_k : top_ks) {
      logprobs_rows(d_logits, V, V, rows, d_targets, top_k, d_out, 0, nullptr);
      CK(cudaDeviceSynchronize());
      std::vector<flyx_token_logprob> got(static_cast<size_t>(rows));
      CK(cuda_copy(got.data(), d_out, size_t(rows) * sizeof(flyx_token_logprob), cudaMemcpyDeviceToHost));
      for (int r = 0; r < rows; ++r) {
        flyx_token_logprob ref{};
        ops::logprobs_ref(h_logits.data() + size_t(r) * size_t(V), V, h_targets[size_t(r)], top_k, &ref);
        if (!lp_match(got[size_t(r)].logprob, ref.logprob, kTol, &worst_lp)) ++bad;
        if (got[size_t(r)].n_top != ref.n_top) ++bad;
        for (int k = 0; k < ref.n_top; ++k) {
          if (got[size_t(r)].top_ids[k] != ref.top_ids[k]) ++bad;
          if (!lp_match(got[size_t(r)].top_logprobs[k], ref.top_logprobs[k], kTol, &worst_top)) ++bad;
        }
      }
    }

    CK(cudaFree(d_logits));
    CK(cudaFree(d_targets));
    CK(cudaFree(d_out));
  }

  // gather_accepted_logprobs: chain, tree, and single_row into device ring & mapped pinned host ring.
  int gather_bad = 0;
  {
    const int stride = FLYX_MAX_WIDE_ROWS;
    const size_t ring_elems = size_t(kRing) * size_t(stride);
    std::vector<flyx_token_logprob> h_rows(static_cast<size_t>(stride));
    for (int r = 0; r < stride; ++r) {
      h_rows[size_t(r)] = {};
      h_rows[size_t(r)].logprob = -0.05f * float(r + 1);
      h_rows[size_t(r)].n_top = 3;
      for (int k = 0; k < 3; ++k) {
        h_rows[size_t(r)].top_ids[k] = r * 10 + k;
        h_rows[size_t(r)].top_logprobs[k] = -0.05f * float(r + 1) - 0.1f * float(k);
      }
    }
    flyx_token_logprob* d_rows = dev<flyx_token_logprob>(size_t(stride));
    CK(cuda_copy(d_rows, h_rows.data(), size_t(stride) * sizeof(flyx_token_logprob), cudaMemcpyHostToDevice));
    flyx_token_logprob* d_ring_lp = dev<flyx_token_logprob>(ring_elems);
    flyx_token_logprob* h_ring_lp = nullptr;
    CK(cudaHostAlloc(&h_ring_lp, ring_elems * sizeof(flyx_token_logprob), cudaHostAllocMapped));
    flyx_token_logprob* d_ring_lp_host = nullptr;
    CK(cudaHostGetDevicePointer(&d_ring_lp_host, h_ring_lp, 0));

    DevParams* dP = dev<DevParams>(1);
    DevGen* dG = dev<DevGen>(1);
    flyx_round_result* d_ring = dev<flyx_round_result>(kRing);
    TreeRows* d_tree = dev<TreeRows>(1);

    DevGen hg{};
    hg.want_logprobs = 1;
    hg.top_logprobs = 3;
    CK(cuda_copy(dG, &hg, sizeof(hg), cudaMemcpyHostToDevice));

    // Mode 0: chain (rows 0, 1, 2, 3), Mode 1: tree (rows 0, 2, 5, 9), Mode 2: single_row (row 0)
    for (int mode = 0; mode < 3; ++mode) {
      const uint64_t seq_no = uint64_t(mode + 1);
      const int slot = int(seq_no % kRing);
      DevParams hp{};
      hp.seq_no = seq_no;
      CK(cuda_copy(dP, &hp, sizeof(hp), cudaMemcpyHostToDevice));

      flyx_round_result hr{};
      hr.seq_no = seq_no;
      hr.n_tokens = (mode == 2) ? 1 : 4;
      CK(cuda_copy(d_ring + slot, &hr, sizeof(hr), cudaMemcpyHostToDevice));

      TreeRows ht{};
      ht.n = stride;
      ht.taken[0] = 0;
      ht.taken[1] = 2;
      ht.taken[2] = 5;
      ht.taken[3] = 9;
      CK(cuda_copy(d_tree, &ht, sizeof(ht), cudaMemcpyHostToDevice));

      gather_accepted_logprobs(dP, dG, d_ring, mode == 1 ? d_tree : nullptr, d_rows, d_ring_lp, d_ring_lp_host,
                               stride, mode == 2, 0);
      CK(cudaDeviceSynchronize());

      std::vector<flyx_token_logprob> got_dev(static_cast<size_t>(hr.n_tokens));
      CK(cuda_copy(got_dev.data(), d_ring_lp + size_t(slot) * size_t(stride),
                   size_t(hr.n_tokens) * sizeof(flyx_token_logprob), cudaMemcpyDeviceToHost));
      for (int i = 0; i < hr.n_tokens; ++i) {
        const int src_row = (mode == 2) ? 0 : (mode == 1 ? int(ht.taken[i]) : i);
        const flyx_token_logprob& want = h_rows[size_t(src_row)];
        const flyx_token_logprob& got_h = h_ring_lp[size_t(slot) * size_t(stride) + size_t(i)];
        if (std::memcmp(&got_dev[size_t(i)], &want, sizeof(flyx_token_logprob)) != 0 ||
            std::memcmp(&got_h, &want, sizeof(flyx_token_logprob)) != 0)
          ++gather_bad;
      }
    }

    CK(cudaFree(d_rows));
    CK(cudaFree(d_ring_lp));
    CK(cudaFreeHost(h_ring_lp));
    CK(cudaFree(dP));
    CK(cudaFree(dG));
    CK(cudaFree(d_ring));
    CK(cudaFree(d_tree));
  }

  const bool ok = bad == 0 && immut_bad == 0 && gather_bad == 0;
  std::printf("  %-4s logprobs_rows (worst_lp=%.2e worst_top=%.2e, immut_bad=%d, gather_bad=%d, bad=%d)\n",
              ok ? "ok" : "FAIL", worst_lp, worst_top, immut_bad, gather_bad, bad);
  g_fail += !ok;
}

namespace {
// accept's rule one thread at a time, draft by draft (the reference for the bytes the warp's accept gives): the entry
// zeroed, ops::accepted_drafts, the tokens and the reply's counts in order, the drafts, their confidence, then the
// parameters.
__device__ void count_one(const DevGen* G, Reply reply, int t) {
  if (G->presence == 0.f && G->frequency == 0.f) return;
  if (reply.count[t]++ == 0) reply.seen[(*reply.n_seen)++] = t;
}

std::vector<uint8_t> bytes_of(const void* p, size_t n) {
  std::vector<uint8_t> b(n);
  if (n) CK(cuda_copy(b.data(), p, n, cudaMemcpyDeviceToHost));
  return b;
}

__global__ void k_accept_one_thread(DevParams* P, const DevGen* G, const int* drafts, const int* choice, int width,
                                    flyx_round_result* ring, Reply reply, const float* draft_prob,
                                    const float* draft_margin, int fold_due) {
  const unsigned long long seq = ++P->seq_no;
  flyx_round_result* e = ring + (seq % kRing);
  memset(e, 0, sizeof(*e));
  e->seq_no = seq;
  if (P->stopped) {
    P->noop = 1;
    e->stopped = 1;
    e->position = P->position;
    return;
  }
  P->noop = 0;
  const int n = ops::accepted_drafts(drafts, choice, width, G->stop, G->n_stop);
  e->n_tokens = n + 1;
  e->n_accepted = n;
  for (int i = 0; i <= n; ++i) {
    e->tokens[i] = choice[i];
    count_one(G, reply, choice[i]);
  }
  e->n_drafts = width;
  for (int i = 0; i < width; ++i) e->drafts[i] = drafts[i], e->parents[i] = i - 1;
  const int nc = width < FLYX_MAX_ROWS ? width : FLYX_MAX_ROWS;
  if (draft_prob)
    for (int i = 0; i < nc; ++i) e->draft_prob[i] = draft_prob[i];
  if (draft_margin)
    for (int i = 0; i < nc; ++i) e->draft_margin[i] = draft_margin[i];
  P->last_n = n;
  P->last_slot = flyx_round_slot(P->round);
  P->last_round = P->round;
  P->start = P->position;
  P->position += n + 1;
  P->anchor = choice[n];
  P->round += 1;
  P->stopped = ops::reply_ends(choice[n], P->position, G->limit, G->max_ctx, G->stop, G->n_stop);
  P->fold_due = fold_due;
  e->stopped = P->stopped;
  e->position = P->position;
}
}  // namespace

// accept (a warp a round) against one thread taking the drafts in order, byte for byte: the parameters, every entry
// of the ring, the reply's counts, its tokens seen and their number, round after round on the same state (the ring's
// entries wrap).  Chain rounds of 0 to 63 drafts (1 to 64 rows: both halves of a lane's drafts), all, some and none
// of them accepted, a stop token among the choices and as a row's past the drafts accepted, a reply that reaches its
// limit, one that reaches the context's end, a sequence that had stopped, with and without penalties and the drafts'
// confidence, leaving its fold to the next round (P->fold_due) and not.  Odd rounds launch it as a programmatic
// dependent of a kernel that writes its operands late (write_late: P, the choices, the drafts and their confidences,
// poisoned until then), as a round's accept is of choose_rows' last kernel: where it starts early
// (expect_dependents_start_early), a read of them before it has waited takes the poison.  And each round against
// ops::accepted_drafts and ops::reply_ends on the host.
void test_accept() {
  std::printf("accept (a warp a round)\n");
  expect_dependents_start_early();
  constexpr int kVocab = 97, kStopA = 90, kStopB = 91, kRounds = 12;
  const int widths[] = {0, 1, 2, 3, 5, 7, 8, 15, 16, 31, 32, 33, 47, 63};
  bool same = true, model = true;
  int cases = 0;
  // The dependent rounds' operands as the kernel before the accept writes them.
  DevParams* P_late = dev<DevParams>(1);
  int* choice_late = dev<int>(FLYX_MAX_WIDE_ROWS);
  int* drafts_late = dev<int>(FLYX_MAX_WIDE_ROWS);
  float* conf_late = dev<float>(FLYX_MAX_ROWS);
  for (int w0 : widths)
    for (int variant = 0; variant < 6; ++variant) {
      seed("accept", w0, variant);
      DevGen g{};
      g.n_stop = 2;
      g.stop[0] = kStopA;
      g.stop[1] = kStopB;
      g.presence = variant & 1 ? 0.5f : 0.f;
      g.frequency = variant == 2 ? 0.25f : 0.f;
      g.max_ctx = variant == 5 ? 260 + w0 : 1 << 20;  // the context's end within the rounds
      g.limit = variant == 4 ? 140 + 3 * w0 : 0;      // the reply's limit within the rounds
      DevParams p{};
      p.position = 100;
      p.anchor = 3;
      p.round = 2 + variant;
      p.last_slot = flyx_round_slot(p.round - 1);
      p.last_round = p.round - 1;
      p.seq_no = 5ull + unsigned(variant);
      p.stopped = variant == 3;  // stopped before the first round: every round does nothing
      std::vector<uint8_t> ring0(sizeof(flyx_round_result) * kRing);
      for (size_t b = 0; b < ring0.size(); ++b) ring0[b] = static_cast<uint8_t>(b * 37 + 11);
      std::vector<int> count(kVocab, 0), seen(kVocab, -1), n_seen{1};
      count[88] = 1;
      seen[0] = 88;
      const std::vector<float> conf = as_f32(randv(FLYX_MAX_ROWS, 1.0));
      CK(cuda_copy(conf_late, conf.data(), conf.size() * sizeof(float), cudaMemcpyHostToDevice));
      struct State {
        DevParams* P;
        DevGen* G;
        int *drafts, *choice, *count, *seen, *n_seen;
        flyx_round_result* ring;
        float *prob, *margin;
      } st[2];
      for (State& d : st) {
        d.P = up_plane(std::vector<DevParams>{p});
        d.G = up_plane(std::vector<DevGen>{g});
        d.drafts = dev<int>(FLYX_MAX_WIDE_ROWS);
        d.choice = dev<int>(FLYX_MAX_WIDE_ROWS);
        d.count = up_plane(count);
        d.seen = up_plane(seen);
        d.n_seen = up_plane(n_seen);
        d.ring = dev<flyx_round_result>(kRing);
        CK(cuda_copy(d.ring, ring0.data(), ring0.size(), cudaMemcpyHostToDevice));
        d.prob = up_plane(conf);
        d.margin = up_plane(conf);
      }
      for (int round = 0; round < kRounds; ++round) {
        const int w = round == 0 ? w0 : (w0 + round * 7) % FLYX_MAX_WIDE_ROWS;
        const int taken = round % 4 == 0 ? w : round % 4 == 1 ? 0 : int(rng() % unsigned(w + 1));
        std::vector<int> choice(size_t(w) + 1), drafts(size_t(std::max(w, 1)));
        for (int r = 0; r <= w; ++r) choice[size_t(r)] = int(rng() % 89);
        if (round % 3 == 1 && w >= 3) choice[size_t(taken / 2)] = kStopA;  // a stop among the accepted drafts' rows
        if (round % 3 == 2) choice[size_t(w)] = kStopB;                     // the last row's choice
        for (int r = 0; r < w; ++r)
          drafts[size_t(r)] = r < taken ? choice[size_t(r)] : (choice[size_t(r)] + 1 + int(rng() % 80)) % 89;
        const bool with_conf = (round + variant) % 2 == 0, fold = (round + variant) % 3 != 0;
        DevParams before{};
        CK(cuda_copy(&before, st[0].P, sizeof before, cudaMemcpyDeviceToHost));
        for (int c : {0, 1}) {
          const State& d = st[c];
          const bool dependent = c == 0 && round % 2 == 1;
          const size_t nc = choice.size() * sizeof(int), nd = drafts.size() * sizeof(int),
                       nf = FLYX_MAX_ROWS * sizeof(float);
          if (dependent) {
            CK(cuda_copy(P_late, d.P, sizeof(DevParams), cudaMemcpyDeviceToDevice));
            CK(cuda_copy(choice_late, choice.data(), nc, cudaMemcpyHostToDevice));
            CK(cuda_copy(drafts_late, drafts.data(), nd, cudaMemcpyHostToDevice));
            const LateSpan spans[] = {{d.P, P_late, sizeof(DevParams)},
                                      {d.choice, choice_late, nc},
                                      {d.drafts, drafts_late, nd},
                                      {d.prob, conf_late, nf},
                                      {d.margin, conf_late, nf}};
            write_late(spans, 5, late_stream());
          } else {
            CK(cuda_copy(d.drafts, drafts.data(), nd, cudaMemcpyHostToDevice));
            CK(cuda_copy(d.choice, choice.data(), nc, cudaMemcpyHostToDevice));
          }
          const Reply rep{d.count, d.seen, d.n_seen};
          if (c == 0)
            accept(d.P, d.G, d.drafts, d.choice, w, d.ring, rep, dependent ? late_stream() : nullptr,
                   with_conf ? d.prob : nullptr, with_conf ? d.margin : nullptr, fold, dependent);
          else
            k_accept_one_thread<<<1, 1>>>(d.P, d.G, d.drafts, d.choice, w, d.ring, rep, with_conf ? d.prob : nullptr,
                                          with_conf ? d.margin : nullptr, fold ? 1 : 0);
        }
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> got[2];
        for (int c : {0, 1}) {
          const State& d = st[c];
          for (const auto& part : {bytes_of(d.P, sizeof(DevParams)), bytes_of(d.ring, ring0.size()),
                                   bytes_of(d.count, kVocab * sizeof(int)), bytes_of(d.seen, kVocab * sizeof(int)),
                                   bytes_of(d.n_seen, sizeof(int))})
            got[c].insert(got[c].end(), part.begin(), part.end());
        }
        same = same && got[0] == got[1];
        DevParams after{};
        CK(cuda_copy(&after, st[0].P, sizeof after, cudaMemcpyDeviceToHost));
        if (before.stopped) {
          model = model && after.noop == 1 && after.position == before.position && after.fold_due == before.fold_due;
        } else {
          const int a = ops::accepted_drafts(drafts.data(), choice.data(), w, g.stop, g.n_stop);
          const int at = before.position + a + 1;
          model = model && after.noop == 0 && after.last_n == a && after.position == at &&
                  after.anchor == choice[size_t(a)] && after.round == before.round + 1 &&
                  after.stopped == ops::reply_ends(choice[size_t(a)], at, g.limit, g.max_ctx, g.stop, g.n_stop) &&
                  after.fold_due == int(fold);
        }
        ++cases;
      }
      for (const State& d : st)
        for (void* q : std::initializer_list<void*>{d.P, d.G, d.drafts, d.choice, d.count, d.seen, d.n_seen, d.ring,
                                                    d.prob, d.margin})
          CK(cudaFree(q));
    }
  for (void* q : std::initializer_list<void*>{P_late, choice_late, drafts_late, conf_late}) CK(cudaFree(q));
  std::printf("  %-4s accept == one thread draft by draft, byte for byte (%d rounds of 1 to 64 rows)\n",
              same ? "ok" : "FAIL", cases);
  std::printf("  %-4s accept's parameters as ops::accepted_drafts and ops::reply_ends give them\n",
              model ? "ok" : "FAIL");
  g_fail += !same + !model;
}

}  // namespace flyx::optest
