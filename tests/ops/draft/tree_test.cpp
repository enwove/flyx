// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A drafter's tree (ops/draft/ref.h best_first_tree, which selector_tree drafts on the GPU): its trunk the walk's
// chain for tree_trunk(width, depths) drafts, at most FLYX_SEQUENTIAL_TRUNK, then branches best first.  A block that
// reaches past the tree (DFlash2's of 16 rows: width == depths == 15) branches where its scores are uncertain and stays
// the walk's chain of 15 where they are confident; an 8-row block's (depths 7) and DSpark's block of 7 keep the trees
// they drafted before the cap; greedy and sampled (the trunk the walk's coupled choices); a node at the last position
// gets no children; and with no child left, the anchor's first candidate again.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "ops/draft/ref.h"
#include "ops/sampling/sampling.h"
#include "tests/common/check.h"

using flyx::test::check;

namespace {

constexpr int32_t kAnchor = 1234;
constexpr int64_t kPosition = 10;  // the anchor's (DevParams::position): draft d sits at kPosition + 1 + d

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

// The walk's chain of n drafts (k_selector_walk): each the best score after the one before it (ties: the lower
// candidate); sampling (temperature > 0), the best coupled score at its position (ops::coupled_draft_score).
std::vector<int32_t> walk(const Block& b, int n, float temperature = 0.f, uint64_t seed = 0) {
  std::vector<int32_t> out;
  int32_t prev = kAnchor;
  for (int d = 0; d < n; ++d) {
    int best = 0;
    double bs = -std::numeric_limits<double>::infinity();
    for (int c = 0; c < b.k; ++c) {
      const int32_t tok = b.cand[size_t(d) * size_t(b.k) + size_t(c)];
      const double s = b(prev, d, c);
      const double v = temperature > 0.f ? double(flyx::ops::coupled_draft_score(float(s), temperature, seed,
                                                                                 kPosition + 1 + d, tok))
                                         : s;
      if (v > bs) bs = v, best = c;
    }
    prev = b.cand[size_t(d) * size_t(b.k) + size_t(best)];
    out.push_back(prev);
  }
  return out;
}

struct Tree {
  std::vector<int32_t> drafts, parents;
};

Tree draft_tree(const Block& b, int width, float temperature = 0.f, uint64_t seed = 0) {
  Tree t{std::vector<int32_t>(size_t(width)), std::vector<int32_t>(size_t(width))};
  if (temperature > 0.f)
    flyx::ops::best_first_tree(width, b.depths, b.k, kAnchor, b.cand.data(), b, t.drafts.data(), t.parents.data(),
                               flyx::ops::CoupledChild{temperature, seed, kPosition, b.cand.data()});
  else
    flyx::ops::best_first_tree(width, b.depths, b.k, kAnchor, b.cand.data(), b, t.drafts.data(), t.parents.data());
  return t;
}

// What the round reads of a tree (TreeRows): node i + 1 for draft i, node 0 the anchor.
struct Shape {
  std::vector<int> depth;       // [width + 1]
  std::vector<int> child_of;    // [width]: the candidate draft i is of its parent's position
  std::vector<double> value;    // [width + 1]: the path's log-probability over its nodes' candidates
  int branches = 0;             // drafts that do not continue the draft before them
  int deepest = 0;
};

// Checks the tree's form and returns its shape: parents before children, depths up to `depths`, no child of a node at
// the last position, siblings distinct, each draft a candidate of its parent's position.
Shape shape_of(const Block& b, const Tree& t, const std::string& what) {
  const int width = int(t.drafts.size());
  Shape s{std::vector<int>(size_t(width) + 1, 0), std::vector<int>(size_t(width), -1),
          std::vector<double>(size_t(width) + 1, 0.0)};
  std::vector<int32_t> token(size_t(width) + 1, kAnchor);
  bool parents_before = true, depths_ok = true, leaves_ok = true, siblings_ok = true, candidates_ok = true;
  for (int i = 0; i < width; ++i) {
    const int p = t.parents[size_t(i)];
    if (p < -1 || p >= i) {
      parents_before = false;
      continue;
    }
    const int u = p + 1, r = i + 1, d = s.depth[size_t(u)];
    s.depth[size_t(r)] = d + 1;
    token[size_t(r)] = t.drafts[size_t(i)];
    depths_ok = depths_ok && d + 1 <= b.depths;
    leaves_ok = leaves_ok && d < b.depths;
    for (int j = 0; j < i; ++j)
      siblings_ok = siblings_ok && !(t.parents[size_t(j)] == p && t.drafts[size_t(j)] == t.drafts[size_t(i)]);
    if (d < b.depths)
      for (int c = 0; c < b.k; ++c)
        if (b.cand[size_t(d) * size_t(b.k) + size_t(c)] == t.drafts[size_t(i)]) s.child_of[size_t(i)] = c;
    candidates_ok = candidates_ok && s.child_of[size_t(i)] >= 0;
    if (s.child_of[size_t(i)] >= 0) {  // the child's log-probability over its parent's candidates
      double m = -std::numeric_limits<double>::infinity(), z = 0;
      for (int c = 0; c < b.k; ++c) m = std::max(m, b(token[size_t(u)], d, c));
      for (int c = 0; c < b.k; ++c) z += std::exp(b(token[size_t(u)], d, c) - m);
      s.value[size_t(r)] = s.value[size_t(u)] + b(token[size_t(u)], d, s.child_of[size_t(i)]) - m - std::log(z);
    }
    s.branches += p != i - 1;
    s.deepest = std::max(s.deepest, d + 1);
  }
  check(parents_before, what + ": every draft's parent comes before it (-1 <= parent < i)");
  check(depths_ok, what + ": no draft deeper than the positions scored");
  check(leaves_ok, what + ": no draft continues a node at the last position (a leaf: its row of the pool stays -inf)");
  check(siblings_ok, what + ": siblings are distinct tokens");
  check(candidates_ok, what + ": every draft is a candidate of its parent's position");
  return s;
}

// Best first past the trunk: each later draft is the highest-valued child, not yet taken, of a node already in the
// tree (brute force over every node and candidate).
void check_best_first(const Block& b, const Tree& t, const Shape& s, int trunk, const std::string& what) {
  const int width = int(t.drafts.size());
  std::vector<int32_t> token(size_t(width) + 1, kAnchor);
  for (int i = 0; i < width; ++i) token[size_t(i) + 1] = t.drafts[size_t(i)];
  bool ok = true;
  for (int n = trunk; n < width; ++n) {  // draft n, chosen from the children of nodes 0 .. n
    const double chosen = s.value[size_t(n) + 1];
    for (int u = 0; u <= n; ++u) {
      const int d = s.depth[size_t(u)];
      if (d >= b.depths) continue;
      double m = -std::numeric_limits<double>::infinity(), z = 0;
      for (int c = 0; c < b.k; ++c) m = std::max(m, b(token[size_t(u)], d, c));
      for (int c = 0; c < b.k; ++c) z += std::exp(b(token[size_t(u)], d, c) - m);
      for (int c = 0; c < b.k; ++c) {
        bool taken = false;
        for (int j = 0; j < n && !taken; ++j) taken = t.parents[size_t(j)] == u - 1 && s.child_of[size_t(j)] == c;
        if (taken) continue;
        const double v = s.value[size_t(u)] + b(token[size_t(u)], d, c) - m - std::log(z);
        ok = ok && v <= chosen + 1e-12;
      }
    }
  }
  check(ok, what + ": past the trunk, each draft the highest-valued child not yet taken");
}

void check_trunk(const Tree& t, const std::vector<int32_t>& chain, int trunk, const std::string& what) {
  bool ok = int(chain.size()) >= trunk;
  for (int i = 0; ok && i < trunk; ++i) ok = t.drafts[size_t(i)] == chain[size_t(i)] && t.parents[size_t(i)] == i - 1;
  check(ok, what + ": its first " + std::to_string(trunk) + " drafts the walk's chain");
}

// The rule before the trunk's cap (trunk min(width, depths)), as blocks of at most 8 rows (depths <= 7: DFlash2's of 8,
// DSpark's of 7) drafted their trees: the cap must leave those trees as they were.
Tree uncapped_tree(const Block& b, int width) {
  const double none = -std::numeric_limits<double>::infinity();
  const int k = b.k;
  Tree t{std::vector<int32_t>(size_t(width)), std::vector<int32_t>(size_t(width))};
  std::vector<double> pool(size_t(width + 1) * size_t(k), none), value(size_t(width) + 1, 0.0);
  std::vector<int32_t> token(size_t(width) + 1, kAnchor), depth(size_t(width) + 1, 0);
  for (int n = 0; n < width; ++n) {
    if (depth[size_t(n)] < b.depths) {
      const int d = depth[size_t(n)];
      double m = none, z = 0;
      for (int c = 0; c < k; ++c) m = std::max(m, b(token[size_t(n)], d, c));
      for (int c = 0; c < k; ++c) z += std::exp(b(token[size_t(n)], d, c) - m);
      for (int c = 0; c < k; ++c)
        pool[size_t(n * k + c)] = value[size_t(n)] + b(token[size_t(n)], d, c) - m - std::log(z);
    }
    const int from = n < std::min(width, b.depths) ? n * k : 0;
    int best = -1;
    for (int i = from; i < (n + 1) * k; ++i)
      if (pool[size_t(i)] != none && (best < 0 || pool[size_t(i)] > pool[size_t(best)])) best = i;
    const int r = n + 1;
    if (best < 0) {
      t.parents[size_t(n)] = -1, token[size_t(r)] = b.cand[0], value[size_t(r)] = none, depth[size_t(r)] = 1;
    } else {
      const int u = best / k;
      t.parents[size_t(n)] = u - 1;
      token[size_t(r)] = b.cand[size_t(depth[size_t(u)] * k + best % k)];
      value[size_t(r)] = pool[size_t(best)];
      depth[size_t(r)] = depth[size_t(u)] + 1;
      pool[size_t(best)] = none;
    }
    t.drafts[size_t(n)] = token[size_t(r)];
  }
  return t;
}

void trunk_lengths() {
  using flyx::ops::tree_trunk;
  check(FLYX_SEQUENTIAL_TRUNK == 7, "the trunk's cap: 7 drafts");
  check(tree_trunk(9, 7) == 7 && tree_trunk(11, 7) == 7 && tree_trunk(15, 7) == 7,
        "a block of 8 rows (7 positions): its trees' trunk its chain of 7");
  check(tree_trunk(9, 9) == 7 && tree_trunk(11, 11) == 7 && tree_trunk(15, 15) == 7,
        "a block of 16 rows (positions as many as the tree's drafts): a trunk of 7, the rest of the tree branches");
  check(tree_trunk(5, 2) == 2 && tree_trunk(11, 3) == 3, "fewer positions than the cap: the trunk all of them");
  check(tree_trunk(3, 15) == 3, "a tree narrower than the cap: all trunk");
}

// DFlash2's block of 16 rows, its 15 positions as deep as a tree of 15 (width == depths == 15) and trees of 9 and 11
// over as many positions as their drafts (the round runs the head on the tree's rows): with uncertain scores the tree
// branches past its trunk of 7; with confident ones best first extends the chain to the last position.
void wide_block(std::mt19937_64& rng) {
  for (int width : {9, 11, 15}) {
    const std::string at = "tree of " + std::to_string(width) + " over " + std::to_string(width) + " positions";
    for (float temperature : {0.f, 0.8f}) {
      const std::string how = at + (temperature > 0.f ? ", sampled" : ", greedy");
      const uint64_t seed = 77 + uint64_t(width);
      const Block uncertain = make_block(width, 16, 1.0, false, rng);
      const Tree t = draft_tree(uncertain, width, temperature, seed);
      const Shape s = shape_of(uncertain, t, how + ", uncertain");
      check_trunk(t, walk(uncertain, width, temperature, seed), 7, how + ", uncertain");
      check_best_first(uncertain, t, s, 7, how + ", uncertain");
      bool siblings = false;  // a node with two children or more
      for (int i = 0; i < width && !siblings; ++i)
        for (int j = i + 1; j < width && !siblings; ++j) siblings = t.parents[size_t(i)] == t.parents[size_t(j)];
      check(s.branches > 0 && siblings && s.deepest < width,
            how + ", uncertain: branches (" + std::to_string(s.branches) + " drafts off the chain, depth " +
                std::to_string(s.deepest) + "), not the chain of " + std::to_string(width));

      const Block confident = make_block(width, 16, 1.0, true, rng);
      const Tree c = draft_tree(confident, width, temperature, seed);
      const Shape cs = shape_of(confident, c, how + ", confident");
      check_trunk(c, walk(confident, width, temperature, seed), width, how + ", confident: the whole tree");
      check(cs.branches == 0 && cs.deepest == width, how + ", confident: the chain to the last position (depth " +
                                                        std::to_string(cs.deepest) + ")");
    }
  }
}

// Blocks of at most 8 rows (DFlash2's of 8: 7 positions; DSpark's of 7 from the anchor's row: 7) under trees of 9, 11
// and 15: the trunk the chain of all 7 positions, every later draft a branch (the chain's last node is at the last
// position), and the trees the rule before the cap drafted.
void narrow_block(std::mt19937_64& rng) {
  for (int width : {9, 11, 15}) {
    const Block b = make_block(7, 16, 1.0, false, rng);
    const std::string what = "tree of " + std::to_string(width) + " over 7 positions";
    const Tree t = draft_tree(b, width);
    const Shape s = shape_of(b, t, what);
    check_trunk(t, walk(b, 7), 7, what);
    check_best_first(b, t, s, 7, what);
    check(s.branches == width - 7, what + ": every draft past the trunk a branch");
    const Tree before = uncapped_tree(b, width);
    check(t.drafts == before.drafts && t.parents == before.parents,
          what + ": the tree the rule before the cap drafted");
    const Tree sampled = draft_tree(b, width, 0.8f, 5);
    shape_of(b, sampled, what + ", sampled");
    check_trunk(sampled, walk(b, 7, 0.8f, 5), 7, what + ", sampled: the coupled walk's");
  }
}

// Few positions: depths 3 under a tree of 11 (k 4: nodes at depth 3 are leaves, so the tree branches early), and k 1
// under a tree wider than its positions (after the chain no child is left: the anchor's first candidate again, a
// duplicate whose parent is the anchor).
void few_positions(std::mt19937_64& rng) {
  const Block b = make_block(3, 4, 1.0, false, rng);
  const Tree t = draft_tree(b, 11);
  const Shape s = shape_of(b, t, "tree of 11 over 3 positions of 4 candidates");
  check_trunk(t, walk(b, 3), 3, "tree of 11 over 3 positions");
  check_best_first(b, t, s, 3, "tree of 11 over 3 positions");
  check(s.deepest == 3, "tree of 11 over 3 positions: as deep as its positions");

  const Block one = make_block(3, 1, 1.0, false, rng);
  const Tree d = draft_tree(one, 5);
  check(d.parents == std::vector<int32_t>{-1, 0, 1, -1, -1} &&
            d.drafts == std::vector<int32_t>{one.cand[0], one.cand[1], one.cand[2], one.cand[0], one.cand[0]},
        "one candidate a position, 5 drafts over 3 positions: the chain, then the anchor's first candidate again");
}

}  // namespace

int main() {
  std::mt19937_64 rng(20261219);
  trunk_lengths();
  wide_block(rng);
  narrow_block(rng);
  few_positions(rng);
  return flyx::test::finish("draft_tree_test");
}
