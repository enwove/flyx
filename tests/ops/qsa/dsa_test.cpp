// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// DeepSeek's lightning indexer (DSA, an attention block's index_mode, NemoChonk's) in float64 (ops/qsa/ref.h): a
// token's key is the LayerNorm of its projection, rounded to binary16 at 16 bits and kept at 32; a position's score
// sums the head weights, signed, times the ReLU of each head's dot with the key; the selection keeps the budget best
// positions (ties: the earlier position, -0 equal to +0; a NaN score below every number), in ascending order, and
// every position while no more than the budget are visible.  Then a row at a time, as the backends run it: each row's
// key written before it scores the keys up to its own, which competes.

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "ops/dtype/ref.h"
#include "ops/norm/ref.h"
#include "ops/qsa/ref.h"
#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::ops;

namespace {

using Ints = std::vector<int>;

std::string str(const Ints& v) {
  std::string s = "{";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  return s + "}";
}

// The DSA selection of `scores` (one a position, all visible) with `budget`, against `want`.
void selects(const std::vector<double>& scores, int budget, const Ints& want, const std::string& what) {
  const Ints got = qsa_positions(scores, int(scores.size()), 1, budget);
  check(got == want, what + ": " + str(got) + ", want " + str(want));
}

void scores() {
  // Two heads of three: dots 4.5 and 1.5, weights 0.25 and -2 (already over sqrt(dim heads)).
  const double q[] = {1, 2, 3, -1, 0, 1}, key[] = {0.5, -1, 2}, w[] = {0.25, -2};
  check(dsa_score(q, w, key, 2, 3) == 0.25 * 4.5 - 2 * 1.5, "two heads' weighted ReLU dots, signed: -1.875");
  const double w_neg[] = {-0.5, -1};
  check(dsa_score(q, w_neg, key, 2, 3) == -0.5 * 4.5 - 1.5, "negative weights give a negative score");
  // A head whose dot is negative adds nothing, whatever its weight.
  const double key_neg[] = {-1, -1, -1}, w_big[] = {1e6, 3};  // dots -6 and 0
  check(dsa_score(q, w_big, key_neg, 2, 3) == 0.0, "a head's negative dot adds nothing");
  const double q_one[] = {1, 0, 0}, w_one[] = {-4};
  const double key_dot0[] = {-0.0, 7, 7};
  const double zero = dsa_score(q_one, w_one, key_dot0, 1, 3);
  check(zero == 0.0, "a negative weight times a zero ReLU scores zero (" + std::to_string(zero) + ")");
  // A NaN dot counts as 0 (fmaxf's max), so the head adds nothing; a NaN weight makes the score NaN.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double key_nan[] = {nan, 1, 1}, w_two[] = {2, 3};
  check(dsa_score(q, w_two, key_nan, 2, 3) == 0.0, "a NaN dot counts as 0");
  const double w_nan[] = {nan, 1};
  check(std::isnan(dsa_score(q, w_nan, key, 2, 3)), "a NaN head weight gives a NaN score");
}

void selection() {
  selects({3, 1, 2}, 2, {0, 2}, "the two best of three, in ascending order");
  selects({2, 1, 3}, 2, {0, 2}, "the two best of three, the best last, in ascending order");
  selects({1, 2, 2, 1, 2}, 2, {1, 2}, "equal scores at the cut keep the earlier positions");
  selects({5, 5, 5, 5}, 3, {0, 1, 2}, "all equal: the earliest");
  selects({1, -0.0, 0.0, -0.0}, 2, {0, 1}, "-0 equals +0: the earlier zero (-0 first)");
  selects({1, 0.0, -0.0, 0.0}, 2, {0, 1}, "-0 equals +0: the earlier zero (+0 first)");
  selects({-0.0, 0.0, -1}, 1, {0}, "-0 and +0 tie, the earlier kept");
  selects({-3, -1, -2, -5}, 2, {1, 2}, "every score negative: still the budget's count, the least negative");
  selects({-3, -1, -2, -5}, 4, {0, 1, 2, 3}, "as many visible as the budget: every position");
  selects({-3, -1, -2}, 8, {0, 1, 2}, "fewer visible than the budget: every position");
  const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  selects({nan, -inf, 1, nan, -1}, 3, {1, 2, 4}, "a NaN score below every number, -inf included");
  selects({nan, -inf, 1, nan, -1}, 4, {0, 1, 2, 4}, "NaN scores taken last, the earlier first");
  selects({nan, nan, nan}, 2, {0, 1}, "all NaN: the earliest");
  selects({inf, 1, inf}, 1, {0}, "equal infinities: the earlier");
  // Selection is ratio 1 of QSA's: no trailing positions past the scored ones.
  check(qsa_positions({4, 3, 2, 1}, 4, 1, 2) == Ints({0, 1}), "ratio 1 adds no trailing position");
}

void keys() {
  std::mt19937_64 rng(135);
  std::normal_distribution<double> nd(0.0, 1.0);
  constexpr int D = 128;
  constexpr double eps = 1e-6;
  std::vector<double> k(D), w(D), b(D), ln(D), k16(D), k32(D);
  for (int i = 0; i < D; ++i) {
    k[size_t(i)] = 3 * nd(rng) + 0.5;
    w[size_t(i)] = 1 + 0.3 * nd(rng);
    b[size_t(i)] = 0.1 * nd(rng);
  }
  layernorm(k.data(), w.data(), b.data(), D, eps, ln.data());
  dsa_key(k.data(), w.data(), b.data(), eps, D, 16, k16.data());
  dsa_key(k.data(), w.data(), b.data(), eps, D, 32, k32.data());
  bool rounded = true, on_grid = true, moved = false, kept = true;
  for (int i = 0; i < D; ++i) {
    rounded = rounded && k16[size_t(i)] == round_kv16(ln[size_t(i)]);
    on_grid = on_grid && round_f16(k16[size_t(i)]) == k16[size_t(i)];
    moved = moved || k16[size_t(i)] != ln[size_t(i)];
    kept = kept && k32[size_t(i)] == ln[size_t(i)];
  }
  check(rounded && on_grid && moved, "at 16 bits the key is the LayerNorm rounded to binary16, value by value");
  check(kept, "at 32 bits the key is the LayerNorm as computed");
  // LayerNorm itself: the mean taken out, the biased variance, then weight and bias.
  double mean = 0, var = 0;
  for (double v : k) mean += v;
  mean /= D;
  for (double v : k) var += (v - mean) * (v - mean);
  var /= D;
  double err = 0;
  for (int i = 0; i < D; ++i)
    err = std::max(err, std::abs(k32[size_t(i)] - ((k[size_t(i)] - mean) / std::sqrt(var + eps) * w[size_t(i)] +
                                                   b[size_t(i)])));
  check(err < 1e-12, "the key's LayerNorm: (k - mean) / sqrt(var + eps) w + b (max error " + std::to_string(err) + ")");
  // In place, as a backend writes a key over its projection.
  std::vector<double> in_place = k;
  dsa_key(in_place.data(), w.data(), b.data(), eps, D, 16, in_place.data());
  check(in_place == k16, "the key written over its projection is the same key");
  // Past binary16's range the key keeps the largest finite value, as a binary16 K/V cache's.
  const double big[] = {-1, 1}, wbig[] = {1e6, 1e6}, b0[] = {0, 0};
  double kbig[2];
  dsa_key(big, wbig, b0, 0.0, 2, 16, kbig);
  check(kbig[0] == -65504.0 && kbig[1] == 65504.0, "a key past binary16's range saturates at 65504");
}

// Rows in order, as the backends run a pass: row p writes its key, then scores keys 0..p (its own among them) and
// selects; dense (every position) while p + 1 <= budget.
void rows() {
  std::mt19937_64 rng(4);
  std::normal_distribution<double> nd(0.0, 1.0);
  constexpr int D = 16, Q = 3, T = 12, budget = 5;
  std::vector<double> keys(size_t(T) * D), q(size_t(Q) * D), w(Q), ones(D, 1.0), zeros(D, 0.0);
  bool dense_ok = true, own_ok = true, count_ok = true;
  for (int p = 0; p < T; ++p) {
    std::vector<double> proj(D);
    for (double& v : proj) v = nd(rng);
    dsa_key(proj.data(), ones.data(), zeros.data(), 1e-6, D, 16, &keys[size_t(p) * D]);
    if (p + 1 <= budget) continue;  // dense: every position, no score needed
    // A query close to the row's own key and positive weights: its own key scores highest.
    for (int h = 0; h < Q; ++h)
      for (int i = 0; i < D; ++i) q[size_t(h) * D + i] = keys[size_t(p) * D + i] + 0.01 * nd(rng);
    for (double& v : w) v = (1 + std::abs(nd(rng))) / std::sqrt(double(D) * Q);
    std::vector<double> s(size_t(p) + 1);
    for (int t = 0; t <= p; ++t) s[size_t(t)] = dsa_score(q.data(), w.data(), &keys[size_t(t) * D], Q, D);
    const Ints sel = qsa_positions(s, p + 1, 1, budget);
    count_ok = count_ok && int(sel.size()) == budget;
    bool own = false;
    for (int t : sel) own = own || t == p;
    own_ok = own_ok && own;
  }
  for (int p = 0; p < budget; ++p) {
    std::vector<double> s(size_t(p) + 1, 0.0);
    Ints all(size_t(p) + 1);
    for (int t = 0; t <= p; ++t) all[size_t(t)] = t;
    dense_ok = dense_ok && qsa_positions(s, p + 1, 1, budget) == all;
  }
  check(dense_ok, "a row that sees no more positions than the budget attends to every one");
  check(count_ok, "a row that sees more selects exactly the budget's count");
  check(own_ok, "a row's own key, written before it scores, competes and is kept when it scores best");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  scores();
  selection();
  keys();
  rows();
  return flyx::test::finish("dsa_ops_test");
}
