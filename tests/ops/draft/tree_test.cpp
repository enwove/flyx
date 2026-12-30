// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A drafter's tree (ops/draft/ref.h best_first_tree, which selector_tree drafts on the GPU): best first by its
// calibrated edge values (log sigmoid(a_d logit(q) + b_d), q a child's share of its parent's candidates), the rows
// chain first.  Checked by brute force: the tree is the most valuable nodes (no child left out is worth more than a
// node taken), the same nodes as a naive best-first search, its first rows the walk's chain (greedy and coupled to the
// target's noise) down to a node with no child in the tree, each node's children taken in their probabilities' order
// whatever the calibration (monotone edges); the identity calibration drafts the uncalibrated tree, a depth's bias
// deepens or widens the tree as it says the chain is accepted more or less often, the clamps hold, each draft's edge
// probability is reported, a node at the last position gets no children, and with no child left, the anchor's first
// candidate again.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "ops/draft/ref.h"
#include "ops/sampling/sampling.h"
#include "tests/common/check.h"

using flyx::test::check;

namespace {

constexpr int32_t kAnchor = 1234;
constexpr int64_t kPosition = 10;  // the anchor's (DevParams::position): draft d sits at kPosition + 1 + d
constexpr double kNone = -std::numeric_limits<double>::infinity();

// A pair's term in a block drafter's score (its selector's bilinear correction), as a fixed function of the pair.
double pair_term(int32_t prev, int32_t token) {
  uint64_t z = (uint64_t(uint32_t(prev)) << 32 | uint32_t(token)) + 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z ^= z >> 31;
  return double(z >> 11) / double(1ull << 53) * 2.0 - 1.0;  // [-1, 1)
}

// k candidates at each of `depths` positions (distinct within a position), each scored by its logit plus its pair's
// term with the token before it.  confident: candidate 0 of every position far above the others.
struct Block {
  int depths = 0, k = 0;
  std::vector<int32_t> cand;
  std::vector<double> unary;
  double edge = 0.5;
  double operator()(int32_t prev, int d, int c) const {
    return unary[size_t(d) * size_t(k) + size_t(c)] + edge * pair_term(prev, cand[size_t(d) * size_t(k) + size_t(c)]);
  }
};

Block make_block(int depths, int k, double spread, bool confident, std::mt19937_64& rng) {
  Block b;
  b.depths = depths;
  b.k = k;
  std::normal_distribution<double> nd(0.0, spread);
  for (int d = 0; d < depths; ++d)
    for (int c = 0; c < k; ++c) {
      b.cand.push_back(int32_t(100 + 37 * d + 1009 * c));
      b.unary.push_back(nd(rng) + (confident && c == 0 ? 30.0 : 0.0));
    }
  return b;
}

using Sampling = flyx::ops::DraftSampling;

// The candidates' pick scores at depth d after `prev` (sampling: couple_drafts').
std::vector<double> picks(const Block& b, int32_t prev, int d, const Sampling& smp) {
  std::vector<double> s(size_t(b.k));
  for (int c = 0; c < b.k; ++c) s[size_t(c)] = b(prev, d, c);
  if (!(smp.temperature > 0.f)) return s;
  std::vector<float> f(s.begin(), s.end());
  flyx::ops::couple_drafts(&f, b.cand.data() + size_t(d) * size_t(b.k), smp, d);
  return {f.begin(), f.end()};
}

// log q of a node's children (q: each one's share of the softmax of the k pick scores).
std::vector<double> log_shares(const Block& b, int32_t prev, int d, Sampling smp) {
  std::vector<double> s = picks(b, prev, d, smp);
  const double m = *std::max_element(s.begin(), s.end());
  double z = 0;
  for (int c = 0; c < b.k; ++c) z += std::exp(s[size_t(c)] - m);
  for (int c = 0; c < b.k; ++c) s[size_t(c)] = s[size_t(c)] - m - std::log(z);
  return s;
}

// The walk's chain of n drafts (k_selector_walk): each the best pick score after the one before it (ties: the lower
// candidate).
std::vector<int32_t> walk(const Block& b, int n, Sampling smp = {}) {
  std::vector<int32_t> out;
  int32_t prev = kAnchor;
  for (int d = 0; d < n; ++d) {
    const std::vector<double> s = picks(b, prev, d, smp);
    prev = b.cand[size_t(d) * size_t(b.k) + size_t(std::max_element(s.begin(), s.end()) - s.begin())];
    out.push_back(prev);
  }
  return out;
}

flyx_tree_calibration calibration(double a, double bias) {
  flyx_tree_calibration cal{};
  for (int d = 0; d < FLYX_MAX_ROWS; ++d) cal.a[d] = float(a), cal.b[d] = float(bias);
  return cal;
}

double edge_value(double lq, const flyx_tree_calibration* cal, int d) {
  const int at = std::min(d, FLYX_MAX_ROWS - 1);
  return flyx::ops::tree_edge(lq, cal ? cal->a[at] : 1.0, cal ? cal->b[at] : 0.0);
}

struct Tree {
  std::vector<int32_t> drafts, parents;
  std::vector<double> prob;
};

Tree draft_tree(const Block& b, int width, const flyx_tree_calibration* cal = nullptr, Sampling smp = {}) {
  Tree t{std::vector<int32_t>(size_t(width)), std::vector<int32_t>(size_t(width)), std::vector<double>(size_t(width))};
  flyx::ops::best_first_tree(width, b.depths, b.k, kAnchor, b.cand.data(), b, t.drafts.data(), t.parents.data(), cal,
                             smp, t.prob.data());
  return t;
}

// What the round reads of a tree (TreeRows): node i + 1 for draft i, node 0 the anchor.
struct Shape {
  std::vector<int> depth;       // [width + 1]
  std::vector<int> child_of;    // [width]: the candidate draft i is of its parent's position (-1: a duplicate)
  std::vector<double> value;    // [width + 1]: the path's sum of calibrated edges
  std::vector<double> lq;       // [width + 1]: log q of the node's own edge
  std::vector<int32_t> token;   // [width + 1]
  int branches = 0;             // drafts that do not continue the draft before them
  int deepest = 0;
  int chain = 0;                // rows from 0 on that continue the row before them
};

// Checks the tree's form and returns its shape: parents before children, depths up to `depths`, no child of a node at
// the last position, siblings distinct, each draft a candidate of its parent's position.
Shape shape_of(const Block& b, const Tree& t, const flyx_tree_calibration* cal, Sampling smp, const std::string& what) {
  const int width = int(t.drafts.size());
  Shape s{std::vector<int>(size_t(width) + 1, 0), std::vector<int>(size_t(width), -1),
          std::vector<double>(size_t(width) + 1, 0.0), std::vector<double>(size_t(width) + 1, 0.0),
          std::vector<int32_t>(size_t(width) + 1, kAnchor)};
  bool parents_before = true, depths_ok = true, leaves_ok = true, siblings_ok = true;
  while (s.chain < width && t.parents[size_t(s.chain)] == s.chain - 1) ++s.chain;
  for (int i = 0; i < width; ++i) {
    const int p = t.parents[size_t(i)];
    if (p < -1 || p >= i) {
      parents_before = false;
      continue;
    }
    const int u = p + 1, r = i + 1, d = s.depth[size_t(u)];
    s.depth[size_t(r)] = d + 1;
    s.token[size_t(r)] = t.drafts[size_t(i)];
    depths_ok = depths_ok && d + 1 <= b.depths;
    leaves_ok = leaves_ok && d < b.depths;
    for (int j = 0; j < i; ++j)
      siblings_ok = siblings_ok && !(t.parents[size_t(j)] == p && t.drafts[size_t(j)] == t.drafts[size_t(i)]);
    if (d < b.depths && s.value[size_t(u)] != kNone)
      for (int c = 0; c < b.k; ++c)
        if (b.cand[size_t(d) * size_t(b.k) + size_t(c)] == t.drafts[size_t(i)]) s.child_of[size_t(i)] = c;
    if (s.child_of[size_t(i)] >= 0) {
      const std::vector<double> lq = log_shares(b, s.token[size_t(u)], d, smp);
      s.lq[size_t(r)] = lq[size_t(s.child_of[size_t(i)])];
      s.value[size_t(r)] = s.value[size_t(u)] + edge_value(s.lq[size_t(r)], cal, d);
    } else {
      s.value[size_t(r)] = kNone;  // a duplicate
    }
    s.branches += p != i - 1;
    s.deepest = std::max(s.deepest, d + 1);
  }
  check(parents_before, what + ": every draft's parent comes before it (-1 <= parent < i)");
  check(depths_ok, what + ": no draft deeper than the positions scored");
  check(leaves_ok, what + ": no draft continues a node at the last position");
  check(siblings_ok, what + ": siblings are distinct tokens");
  return s;
}

// The tree is the most valuable nodes: no child of a node in the tree that is not itself in it (the frontier) is worth
// more than any node taken (values only fall down a path, so best first takes the width most valuable nodes).
void check_most_valuable(const Block& b, const Tree& t, const Shape& s, const flyx_tree_calibration* cal, Sampling smp,
                         const std::string& what) {
  const int width = int(t.drafts.size());
  double least_taken = std::numeric_limits<double>::infinity();
  for (int r = 1; r <= width; ++r)
    if (s.value[size_t(r)] != kNone) least_taken = std::min(least_taken, s.value[size_t(r)]);
  double best_left = kNone;
  for (int u = 0; u <= width; ++u) {
    const int d = s.depth[size_t(u)];
    if (d >= b.depths || s.value[size_t(u)] == kNone) continue;
    const std::vector<double> lq = log_shares(b, s.token[size_t(u)], d, smp);
    for (int c = 0; c < b.k; ++c) {
      bool taken = false;
      for (int j = 0; j < width && !taken; ++j) taken = t.parents[size_t(j)] == u - 1 && s.child_of[size_t(j)] == c;
      if (!taken) best_left = std::max(best_left, s.value[size_t(u)] + edge_value(lq[size_t(c)], cal, d));
    }
  }
  check(best_left <= least_taken + 1e-12, what + ": no child left out is worth more than a node taken");
}

// A naive best-first search (every node's every child each step, no reordering): the token paths of its nodes.
std::set<std::vector<int32_t>> naive_tree(const Block& b, int width, const flyx_tree_calibration* cal, Sampling smp) {
  struct Node {
    std::vector<int32_t> path;
    double value;
  };
  std::vector<Node> tree{{{}, 0.0}};
  std::set<std::vector<int32_t>> taken;
  for (int n = 0; n < width; ++n) {
    double best = kNone;
    std::vector<int32_t> best_path;
    for (const Node& u : tree) {
      const int d = int(u.path.size());
      if (d >= b.depths) continue;
      const std::vector<double> lq = log_shares(b, d ? u.path.back() : kAnchor, d, smp);
      for (int c = 0; c < b.k; ++c) {
        std::vector<int32_t> path = u.path;
        path.push_back(b.cand[size_t(d) * size_t(b.k) + size_t(c)]);
        if (taken.count(path)) continue;
        const double v = u.value + edge_value(lq[size_t(c)], cal, d);
        if (v > best) best = v, best_path = path;
      }
    }
    if (best_path.empty()) break;  // no child left
    taken.insert(best_path);
    tree.push_back({best_path, best});
  }
  return taken;
}

std::set<std::vector<int32_t>> paths_of(const Tree& t) {
  std::set<std::vector<int32_t>> out;
  std::vector<std::vector<int32_t>> path(t.drafts.size());
  for (size_t i = 0; i < t.drafts.size(); ++i) {
    const int p = t.parents[i];
    path[i] = p < 0 ? std::vector<int32_t>{} : path[size_t(p)];
    path[i].push_back(t.drafts[i]);
    out.insert(path[i]);
  }
  return out;
}

// Chain first: the first s.chain rows are the walk's chain, and the chain's last node has no child in the tree; each
// node's children are in the tree in their q's order (a child left out is less probable than its siblings taken).
void check_chain_first(const Block& b, const Tree& t, const Shape& s, Sampling smp, const std::string& what) {
  const int width = int(t.drafts.size());
  const std::vector<int32_t> chain = walk(b, std::min(width, b.depths), smp);
  bool ok = s.chain >= 1;
  for (int i = 0; ok && i < s.chain; ++i) ok = t.drafts[size_t(i)] == chain[size_t(i)];
  for (int i = s.chain; i < width; ++i) ok = ok && t.parents[size_t(i)] != s.chain - 1;
  check(ok, what + ": its first " + std::to_string(s.chain) + " rows the walk's chain, whose last has no child");
  bool ordered = true;
  for (int u = 0; u <= width; ++u) {
    const int d = s.depth[size_t(u)];
    if (d >= b.depths || s.value[size_t(u)] == kNone) continue;
    const std::vector<double> lq = log_shares(b, s.token[size_t(u)], d, smp);
    double least_in = 0, most_out = kNone;
    bool any_in = false;
    for (int c = 0; c < b.k; ++c) {
      bool in = false;
      for (int j = 0; j < width && !in; ++j) in = t.parents[size_t(j)] == u - 1 && s.child_of[size_t(j)] == c;
      if (in) least_in = any_in ? std::min(least_in, lq[size_t(c)]) : lq[size_t(c)], any_in = true;
      else most_out = std::max(most_out, lq[size_t(c)]);
    }
    ordered = ordered && (!any_in || most_out <= least_in + 1e-12);
  }
  check(ordered, what + ": each node's children taken in their probabilities' order");
}

void check_probs(const Tree& t, const Shape& s, const std::string& what) {
  bool ok = true;
  for (size_t i = 0; i < t.drafts.size(); ++i) {
    const double want = s.child_of[i] < 0 ? 0.0 : std::exp(s.lq[i + 1]);
    ok = ok && std::fabs(t.prob[i] - want) <= 1e-12;
  }
  check(ok, what + ": each draft's edge probability q reported (0 for a duplicate)");
}

// Every check on one tree.
Shape check_tree(const Block& b, int width, const flyx_tree_calibration* cal, Sampling smp, const std::string& what,
                 Tree* out = nullptr) {
  const Tree t = draft_tree(b, width, cal, smp);
  const Shape s = shape_of(b, t, cal, smp, what);
  check_most_valuable(b, t, s, cal, smp, what);
  check(paths_of(t) == naive_tree(b, width, cal, smp), what + ": the nodes a naive best-first search takes");
  check_chain_first(b, t, s, smp, what);
  check_probs(t, s, what);
  if (out) *out = t;
  return s;
}

// The edge: log sigmoid(a logit(q) + b), the identity log q, at most 0 (0 at q = 1), increasing in q at every slope
// and bias, and the slope and bias clamped (NaN: the low end).
void edges() {
  using flyx::ops::tree_edge;
  bool identity = true, monotone = true, nonpositive = true;
  for (double q : {1e-30, 1e-5, 1e-3, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.99999})
    identity = identity && std::fabs(tree_edge(std::log(q), 1.0, 0.0) - std::log(q)) <= 1e-12 * (1 - std::log(q));
  for (double a : {0.0, 0.05, 0.3, 1.0, 4.0, 40.0})
    for (double bias : {-30.0, -4.0, 0.0, 2.5, 30.0}) {
      double before = kNone;
      for (double lq = -14.0; lq <= 0.0; lq += 0.25) {
        const double e = tree_edge(lq - 1e-9, a, bias);
        monotone = monotone && e > before;
        nonpositive = nonpositive && e <= 0.0;
        before = e;
      }
    }
  check(identity, "edge: the identity calibration is log q");
  check(tree_edge(0.0, 0.3, -2.0) == 0.0, "edge: q = 1, the edge 0");
  check(monotone, "edge: increasing in q at every slope and bias");
  check(nonpositive, "edge: a log-probability, at most 0");
  check(tree_edge(kNone, 1.0, 0.0) == kNone && tree_edge(std::nan(""), 1.0, 0.0) == kNone, "edge: no candidate, -inf");
  const double lq = std::log(0.2);
  check(tree_edge(lq, 0.0, 0.0) == tree_edge(lq, FLYX_TREE_SLOPE_MIN, 0.0) &&
            tree_edge(lq, std::nan(""), 0.0) == tree_edge(lq, FLYX_TREE_SLOPE_MIN, 0.0) &&
            tree_edge(lq, 100.0, 0.0) == tree_edge(lq, FLYX_TREE_SLOPE_MAX, 0.0),
        "edge: the slope within [FLYX_TREE_SLOPE_MIN, FLYX_TREE_SLOPE_MAX], NaN the low end");
  check(tree_edge(lq, 1.0, 100.0) == tree_edge(lq, 1.0, FLYX_TREE_BIAS_MAX) &&
            tree_edge(lq, 1.0, -100.0) == tree_edge(lq, 1.0, -FLYX_TREE_BIAS_MAX) &&
            tree_edge(lq, 1.0, std::nan("")) == tree_edge(lq, 1.0, -FLYX_TREE_BIAS_MAX),
        "edge: the bias within +-FLYX_TREE_BIAS_MAX, NaN the low end");
}

// A cold start: no calibration and the identity draft the same tree, the uncalibrated best-first one.
void cold_start(std::mt19937_64& rng) {
  const flyx_tree_calibration identity = calibration(1.0, 0.0);
  for (int width : {3, 7, 11, 15})
    for (int depths : {7, 15}) {
      const Block b = make_block(depths, 16, 1.0, false, rng);
      for (Sampling smp : {Sampling{}, Sampling{0.8f, 91, kPosition}, Sampling{0.8f, 91, kPosition, 0.9f, 5}}) {
        const std::string what = "cold start, tree of " + std::to_string(width) + " over " + std::to_string(depths) +
                                 (smp.temperature > 0.f ? ", sampled" : ", greedy");
        Tree none, ident;
        check_tree(b, width, nullptr, smp, what + " (no calibration)", &none);
        check_tree(b, width, &identity, smp, what + " (identity)", &ident);
        check(none.drafts == ident.drafts && none.parents == ident.parents, what + ": identity = no calibration");
      }
    }
}

// The 8-token blocks (DFlash2's of 8, DSpark's of 7: 7 positions) and the 16-token one (15 positions) under trees of
// 3, 7, 11 and 15 at the identity: uncertain scores branch (three drafts may well be a chain: not asked of them),
// confident ones are the walk's chain to the last position.
void blocks(std::mt19937_64& rng) {
  for (int depths : {7, 15})
    for (int width : {3, 7, 11, 15})
      for (Sampling smp : {Sampling{}, Sampling{0.8f, 7, kPosition}, Sampling{0.8f, 7, kPosition, 0.9f, 5}}) {
        const std::string at = "tree of " + std::to_string(width) + " over " + std::to_string(depths) + " positions" +
                               (smp.temperature > 0.f ? ", sampled" : ", greedy");
        const Block uncertain = make_block(depths, 16, 1.0, false, rng);
        const Shape s = check_tree(uncertain, width, nullptr, smp, at + ", uncertain");
        check(s.branches > 0 || width == 3,
              at + ", uncertain: branches (" + std::to_string(s.branches) + " off the chain)");
        const Block confident = make_block(depths, 16, 1.0, true, rng);
        const Shape c = check_tree(confident, width, nullptr, smp, at + ", confident");
        const int reach = std::min(width, depths);
        check(c.chain == reach && c.deepest == reach,
              at + ", confident: the walk's chain to the last position it reaches (" + std::to_string(c.chain) + ")");
      }
}

// A depth's bias says how often its edges are accepted beyond their q: a higher bias at every depth makes the chain
// cheaper to extend (its edges near 0 at high q) and the tree deeper, a lower one a wider, shallower tree; random
// calibrations keep every property.
void calibrated_branching(std::mt19937_64& rng) {
  for (int depths : {7, 15}) {
    int low_depth = 0, id_depth = 0, high_depth = 0, low_chain = 0, high_chain = 0;
    for (int trial = 0; trial < 8; ++trial) {
      const Block b = make_block(depths, 16, 1.0, false, rng);
      const flyx_tree_calibration low = calibration(1.0, -4.0), high = calibration(1.0, 4.0);
      const std::string at = "tree of 15 over " + std::to_string(depths) + ", trial " + std::to_string(trial);
      const Shape s_low = check_tree(b, 15, &low, {}, at + ", bias -4");
      const Shape s_id = check_tree(b, 15, nullptr, {}, at + ", identity");
      const Shape s_high = check_tree(b, 15, &high, {}, at + ", bias +4");
      low_depth += s_low.deepest, id_depth += s_id.deepest, high_depth += s_high.deepest;
      low_chain += s_low.chain, high_chain += s_high.chain;
    }
    std::printf("depths %d, 8 trees of 15: deepest %d (bias -4), %d (identity), %d (bias +4); chains %d, %d\n", depths,
                low_depth, id_depth, high_depth, low_chain, high_chain);
    check(low_depth <= id_depth && id_depth <= high_depth && low_depth < high_depth && low_chain <= high_chain,
          "depths " + std::to_string(depths) + ": trees deeper as the bias rises");
  }
  std::uniform_real_distribution<double> slope(0.0, 6.0), bias(-6.0, 6.0);
  for (int trial = 0; trial < 12; ++trial) {
    flyx_tree_calibration cal{};
    for (int d = 0; d < FLYX_MAX_ROWS; ++d) cal.a[d] = float(slope(rng)), cal.b[d] = float(bias(rng));
    const Block b = make_block(trial % 2 ? 15 : 7, 8 + trial, 1.0 + 0.2 * trial, false, rng);
    for (Sampling smp : {Sampling{}, Sampling{0.6f, uint64_t(trial), kPosition, 0.95f, 20}})
      check_tree(b, 9 + 2 * (trial % 4), &cal, smp,
                 "random calibration " + std::to_string(trial) + (smp.temperature > 0.f ? ", sampled" : ", greedy"));
  }
  // A depth past the calibration's rows reads its last (FLYX_MAX_ROWS - 1): every depth of a tree is within it.
  const flyx_tree_calibration clamped = calibration(100.0, 100.0);
  const flyx_tree_calibration at_max = calibration(FLYX_TREE_SLOPE_MAX, FLYX_TREE_BIAS_MAX);
  const Block b = make_block(15, 16, 1.0, false, rng);
  const Tree t1 = draft_tree(b, 15, &clamped), t2 = draft_tree(b, 15, &at_max);
  check(t1.drafts == t2.drafts && t1.parents == t2.parents,
        "a calibration past its clamps drafts the clamped one's tree");
}

// Few positions: depths 3 under a tree of 11 (k 4: nodes at depth 3 are leaves, so the tree branches early), and k 1
// under a tree wider than its positions (after the chain no child is left: the anchor's first candidate again, a
// duplicate whose parent is the anchor, its edge probability 0).
void few_positions(std::mt19937_64& rng) {
  const Block b = make_block(3, 4, 1.0, false, rng);
  const Shape s = check_tree(b, 11, nullptr, {}, "tree of 11 over 3 positions of 4 candidates");
  check(s.deepest == 3, "tree of 11 over 3 positions: as deep as its positions");

  const Block one = make_block(3, 1, 1.0, false, rng);
  const Tree d = draft_tree(one, 5);
  check(d.parents == std::vector<int32_t>{-1, 0, 1, -1, -1} &&
            d.drafts == std::vector<int32_t>{one.cand[0], one.cand[1], one.cand[2], one.cand[0], one.cand[0]},
        "one candidate a position, 5 drafts over 3 positions: the chain, then the anchor's first candidate again");
  check(d.prob == std::vector<double>{1.0, 1.0, 1.0, 0.0, 0.0},
        "one candidate a position: the chain's edges q = 1, the duplicates' 0");
}

}  // namespace

int main() {
  std::mt19937_64 rng(20261219);
  edges();
  cold_start(rng);
  blocks(rng);
  calibrated_branching(rng);
  few_positions(rng);
  return flyx::test::finish("draft_tree_test");
}
