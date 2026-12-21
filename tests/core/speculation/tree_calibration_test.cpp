// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// TreeCalibration (core/speculation/tree_calibration.h): a drafter's trees' per-depth Platt calibration.  It starts at
// the identity (an uncalibrated best-first tree), learns a depth's bias from chains whose drafts are accepted more
// (or less) often than their q says and a depth's slope from trees whose branches tell the probable from the
// improbable, recovers a known per-depth law from its samples, counts as a sample only a draft whose parent the round
// accepted, keeps greedy and sampled replies and drafters apart, and reads nothing from drafts with no q or from what
// is not a tree; the slope never falls below FLYX_TREE_SLOPE_MIN (each depth keeps its candidates in their order).
// tree_chain_rows reads a calibrated tree's trunk from its result's parents.  No model.
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "core/speculation/tree_calibration.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

double sigmoid(double z) { return 1.0 / (1.0 + std::exp(-z)); }

flyx_tree_calibration get(const TreeCalibration& t, int drafter, bool sampled) {
  flyx_tree_calibration c{};
  t.get(drafter, sampled, &c);
  return c;
}

bool identity(const flyx_tree_calibration& c, int from = 0) {
  bool ok = true;
  for (int d = from; d < FLYX_MAX_ROWS; ++d) ok = ok && c.a[d] == 1.f && c.b[d] == 0.f;
  return ok;
}

void chain_rows() {
  const int32_t chain[] = {-1, 0, 1, 2, 3}, tree[] = {-1, 0, -1, 1, 2}, wide[] = {-1, -1, -1, 0};
  check(tree_chain_rows(chain, 5, 7) == 5, "a chain's every row is its trunk");
  check(tree_chain_rows(chain, 5, 3) == 3, "... at most the round's longest trunk");
  check(tree_chain_rows(tree, 5, 7) == 2, "a tree's trunk: the rows from 0 on that continue the row before them");
  check(tree_chain_rows(wide, 4, 7) == 1, "a tree whose second row is the anchor's: a trunk of one draft");
  check(tree_chain_rows(chain, 0, 7) == 0, "no drafts, no trunk");
}

void logits() {
  check(tree_edge_logit(0.5f) == 0.f, "logit(1/2) = 0");
  check(std::fabs(tree_edge_logit(0.9f) - std::log(9.f)) < 1e-5f, "logit(0.9) = log 9");
  check(tree_edge_logit(0.f) == -TreeCalibration::kLogitClamp && tree_edge_logit(1.f) == TreeCalibration::kLogitClamp,
        "q of 0 and 1: the clamp's ends");
  check(tree_edge_logit(1e-9f) == -TreeCalibration::kLogitClamp && tree_edge_logit(std::nanf("")) ==
                                                                          -TreeCalibration::kLogitClamp,
        "a q past the clamp, or NaN: the low end");
}

void cold_start() {
  TreeCalibration t;
  t.resize(2);
  check(identity(get(t, 0, false)) && identity(get(t, 1, true)), "every depth starts at the identity (a = 1, b = 0)");
  check(identity(get(t, 7, false)) && identity(get(t, -1, true)), "a drafter it was not sized for: the identity");
  check(t.samples(0, false) == 0, "no samples yet");
}

// A chain round of n drafts with edge probability q each, the first `accepted` of them accepted.
void chain_round(TreeCalibration* t, int drafter, bool sampled, int n, float q, int accepted) {
  const size_t rows = static_cast<size_t>(n);
  std::vector<int32_t> drafts(rows), parents(rows), tokens(rows + 1);
  std::vector<float> prob(rows, q);
  for (int i = 0; i < n; ++i) drafts[size_t(i)] = 100 + i, parents[size_t(i)] = i - 1;
  for (int i = 0; i <= n; ++i) tokens[size_t(i)] = i < accepted ? 100 + i : 9;  // then the target's own token
  t->observe(drafter, sampled, drafts.data(), parents.data(), prob.data(), n, tokens.data(), accepted);
}

// Chains whose drafts are accepted 90% of the time at q = 0.3 (a drafter whose softmax is too flat): each depth the
// chains reach learns a positive bias; the depths they never reach stay at the identity.
void chain_bias() {
  TreeCalibration t;
  t.resize(1);
  std::mt19937_64 rng(5);
  std::bernoulli_distribution accept(0.9);
  for (int r = 0; r < 3000; ++r) {
    int accepted = 0;
    while (accepted < 7 && accept(rng)) ++accepted;
    chain_round(&t, 0, false, 7, 0.3f, accepted);
  }
  const flyx_tree_calibration c = get(t, 0, false);
  bool biased = true;
  for (int d = 0; d < 7; ++d) {
    const double p = sigmoid(c.a[d] * std::log(0.3 / 0.7) + c.b[d]);
    biased = biased && c.b[d] > 0.3f && p > 0.75 && p < 0.98;
  }
  check(biased, "chains accepted 90% at q = 0.3: each depth they reach rates them near 0.9 (a positive bias)");
  check(identity(c, 7), "depths no chain reached stay at the identity");
  check(identity(get(t, 0, true)), "a greedy reply's rounds leave the sampled replies' calibration alone");
  check(t.samples(0, false) > 3000, "each tested draft a sample");
}

// Samples drawn from a known law at depth 0, p = sigmoid(2.5 x - 1.5) on x = logit(q) over [-4, 4]: the fit, averaged
// over its last 10000 samples (a moving fit: its curvature forgets, so it follows a drafter that changes), recovers a
// slope above 1 and a negative bias, its probabilities within about a tenth of the law's.
void known_law() {
  TreeCalibration t;
  t.resize(1);
  std::mt19937_64 rng(11);
  std::uniform_real_distribution<double> x(-4.0, 4.0);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  double a = 0, b = 0;
  int snapshots = 0;
  for (int r = 0; r < 20000; ++r) {
    if (r >= 10000 && r % 50 == 0) {
      const flyx_tree_calibration now = get(t, 0, false);
      a += now.a[0], b += now.b[0], ++snapshots;
    }
    const double xi = x(rng);
    const float q = float(sigmoid(xi));
    const bool hit = u(rng) < sigmoid(2.5 * xi - 1.5);
    const int32_t drafts[] = {100}, parents[] = {-1}, tokens[] = {hit ? 100 : 9, 0};
    const float prob[] = {q};
    t.observe(0, false, drafts, parents, prob, 1, tokens, hit ? 1 : 0);
  }
  a /= snapshots, b /= snapshots;
  double worst = 0;
  for (double xi = -3.0; xi <= 3.0; xi += 0.5)
    worst = std::max(worst, std::fabs(sigmoid(a * xi + b) - sigmoid(2.5 * xi - 1.5)));
  check(a > 1.5 && b < -0.5 && worst < 0.12,
        "a known law (2.5, -1.5): mean slope " + std::to_string(a) + ", bias " + std::to_string(b) + ", worst gap " +
            std::to_string(worst));
}

// A tree: the anchor's children A (row 0) and B (row 1), C (row 2) under B, D (row 3) under A.  The round accepts A
// and then not D: A (accepted) and B (rejected) at depth 0 and D (rejected) at depth 1 teach; C, whose parent was
// rejected, does not.  A draft with no q (0: a duplicate, an oracle's) teaches nothing either.
void tested_only() {
  TreeCalibration t;
  t.resize(1);
  const int32_t drafts[] = {11, 12, 13, 14}, parents[] = {-1, -1, 1, 0}, tokens[] = {11, 99};
  const float prob[] = {0.6f, 0.3f, 0.9f, 0.5f};
  t.observe(0, true, drafts, parents, prob, 4, tokens, 1);
  check(t.samples(0, true) == 3, "the anchor's children and the accepted draft's: 3 samples, not the rejected's child");
  const flyx_tree_calibration c = get(t, 0, true);
  check(!identity(c) && identity(c, 2), "depths 0 and 1 learned, deeper ones not");
  const float none[] = {0.f, 0.f, 0.f, 0.f};
  t.observe(0, true, drafts, parents, none, 4, tokens, 1);
  check(t.samples(0, true) == 3, "drafts with no edge probability teach nothing");
  const int32_t bad[] = {-1, 2, 0, 1};  // row 1's parent after it
  t.observe(0, true, drafts, bad, prob, 4, tokens, 1);
  check(t.samples(0, true) == 3, "parents that make no tree: nothing read");
  t.observe(3, true, drafts, parents, prob, 4, tokens, 1);
  check(t.samples(0, true) == 3, "a drafter it was not sized for: nothing read");
}

// Trees whose likely branches (q 0.6) are accepted and unlikely ones (q 0.05) not, sharper than q: the slope rises
// above 1; trees whose branches are accepted alike whatever q: it falls toward FLYX_TREE_SLOPE_MIN, never below.
void slopes() {
  for (bool sharp : {true, false}) {
    TreeCalibration t;
    t.resize(1);
    std::mt19937_64 rng(sharp ? 3 : 4);
    std::bernoulli_distribution coin(0.5);
    for (int r = 0; r < 4000; ++r) {
      // the anchor's two children: one likely, one unlikely; which one the target takes
      const bool likely_taken = sharp ? true : coin(rng);
      const int32_t drafts[] = {21, 22}, parents[] = {-1, -1};
      const float prob[] = {0.6f, 0.05f};
      const int32_t tokens[] = {likely_taken ? 21 : 22, 0};
      t.observe(0, false, drafts, parents, prob, 2, tokens, 1);
    }
    const flyx_tree_calibration c = get(t, 0, false);
    if (sharp)
      check(c.a[0] > 1.5f, "branches sharper than their q: a slope above 1 (" + std::to_string(c.a[0]) + ")");
    else
      check(c.a[0] < 0.6f && c.a[0] >= FLYX_TREE_SLOPE_MIN,
            "branches accepted alike whatever q: a slope toward the floor, never below it (" + std::to_string(c.a[0]) +
                ")");
  }
}

// A drafter apart from another, and resize() starting over.
void drafters() {
  TreeCalibration t;
  t.resize(2);
  for (int r = 0; r < 200; ++r) chain_round(&t, 1, false, 3, 0.2f, 3);
  check(identity(get(t, 0, false)) && !identity(get(t, 1, false)), "each drafter its own calibration");
  t.resize(2);
  check(identity(get(t, 1, false)) && t.samples(1, false) == 0, "resize starts over");
}

}  // namespace

int main() {
  chain_rows();
  logits();
  cold_start();
  chain_bias();
  known_law();
  tested_only();
  slopes();
  drafters();
  return flyx::test::finish("tree_calibration_test");
}
