// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
//
// Drafting: a drafter's tree of drafts: its chain, then branches best first (FLYX_DRAFT_TREE;
// docs/design/tree-verification.md).
//
// A drafter that scores k candidates at each of `depths` positions after the round's anchor (candidate c at depth
// d + 1 is token cand[d * k + c]; score(p, d, c) is its score after the token p before it, a log-probability up to a
// constant) proposes `width` drafts as a tree rooted at the anchor:
//
//   * a child c of node u (depth(u) < depths) has log-probability
//       score(token(u), depth(u), c) - log sum_c' exp(score(token(u), depth(u), c'))
//     (the k candidates' softmax), and value = value(u) + that (the anchor's value: 0);
//   * the trunk: drafts 0 .. tree_trunk(width, depths) - 1 are the chain the selector walk drafts, each the
//     highest-scored child of the draft before it (of the anchor for draft 0; ties: the lower candidate); sampling,
//     the walk's coupled choice (CoupledChild);
//   * every later draft is the highest-valued child not yet taken of a node already in the tree; ties: the child of
//     the node that entered the tree first, then the lower candidate;
//   * when no child is left (k = 1 and width > depths), the draft is the anchor's first candidate again (a duplicate,
//     which the round rejects with its sibling).
//
// parents[i] = the draft it continues (-1: the anchor), always < i.  The branches are EAGLE-2's dynamic tree
// (docs/prior-art.md) on the drafter's own scores; the trunk comes first because a drafter's softmax can rate its
// chain's later drafts far below how often they are accepted (DFlash2 on the 27B: a best-first tree of 15 accepted
// fewer drafts than the chain of 7), so the tree is the chain and
// what its budget adds.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "flyx/backend_abi.h"
#include "ops/sampling/sampling.h"

namespace flyx::ops {

// A tree's trunk: its first drafts, the walk's chain over the positions the drafter's block scores (depths), at most
// FLYX_SEQUENTIAL_TRUNK of them (7: a sequential drafter's trunk, EAGLE-4's, and an 8-row block's whole chain).  A
// block that reaches past the tree (DFlash2's of 16 rows: 15 positions) would otherwise make the whole tree its trunk,
// a chain with no branch; capped, a tree of 9, 11 or 15 drafts is the chain of 7 and 2, 4 or 8 branches whatever the
// block.  The engine counts the same trunk (Engine::round_trunks: SpecController learns the chain from it).
constexpr int tree_trunk(int width, int depths) { return std::min({width, depths, FLYX_SEQUENTIAL_TRUNK}); }

// The trunk's child of a node at depth d: of its k candidates (s: their scores, value: their values, -inf where
// none), greedy, the highest-valued (ties: the lower candidate; -1: none left).
struct BestChild {
  int operator()(int /*d*/, const double* /*s*/, const double* value, int k) const {
    int best = -1;
    for (int c = 0; c < k; ++c)
      if (value[c] != -std::numeric_limits<double>::infinity() && (best < 0 || value[c] > value[best])) best = c;
    return best;
  }
};

// Sampling: the walk's coupled choice (k_selector_walk), the candidate whose score, as the kernel holds it (float),
// over T plus the target's noise at the draft's position (position + 1 + d) is the highest (coupled_draft_score; ties
// and every score -inf: the lower candidate).
struct CoupledChild {
  float temperature;
  uint64_t seed;
  int64_t position;      // the anchor's (DevParams::position)
  const int32_t* cand;   // [depths * k]: as best_first_tree's
  int operator()(int d, const double* s, const double* /*value*/, int k) const {
    int best = 0;
    float bs = -std::numeric_limits<float>::infinity();
    for (int c = 0; c < k; ++c) {
      const int32_t token = cand[size_t(d) * size_t(k) + size_t(c)];
      const float v = coupled_draft_score(float(s[c]), temperature, seed, position + 1 + d, token);
      if (v > bs) bs = v, best = c;
    }
    return best;
  }
};

// A DFlash2 selector's score of a candidate: its logit (unary) plus the pair's bilinear correction (edge), with the
// soft cap of flyx_dflash2_block, softcap * tanh(z / softcap), on the logit before the correction is added
// (FLYX_DFLASH2_SOFTCAP_BEFORE) or on their sum (FLYX_DFLASH2_SOFTCAP_AFTER); no cap at softcap 0.
inline double dflash2_selector_score(double unary, double edge, double softcap = 0.0,
                                     int softcap_mode = FLYX_DFLASH2_SOFTCAP_BEFORE) {
  if (softcap <= 0.0) return unary + edge;
  if (softcap_mode == FLYX_DFLASH2_SOFTCAP_AFTER) return softcap * std::tanh((unary + edge) / softcap);
  return softcap * std::tanh(unary / softcap) + edge;
}

// pick: the trunk's choice of a child (BestChild; sampling, CoupledChild).
template <class Score, class Pick = BestChild>
void best_first_tree(int width, int depths, int k, int32_t anchor, const int32_t* cand, Score score, int32_t* drafts,
                     int32_t* parents, Pick pick = Pick{}) {
  const double none = -std::numeric_limits<double>::infinity();
  // Children of node n (0: the anchor, i + 1: draft i) at pool[n * k + c].
  std::vector<double> pool(size_t(width + 1) * size_t(k), none);
  std::vector<int32_t> token(size_t(width) + 1), depth(size_t(width) + 1, 0);
  std::vector<double> value(size_t(width) + 1, 0.0), s(static_cast<size_t>(k), none);
  token[0] = anchor;
  const int trunk = tree_trunk(width, depths);
  for (int n = 0; n < width; ++n) {
    const int d = depth[size_t(n)];
    if (d < depths) {  // node n's children (a node at depth `depths` has none: its pool stays -inf)
      double m = none;
      for (int c = 0; c < k; ++c) {
        s[size_t(c)] = score(token[size_t(n)], d, c);
        m = std::max(m, s[size_t(c)]);
      }
      double z = 0;
      for (int c = 0; c < k; ++c) z += std::exp(s[size_t(c)] - m);
      for (int c = 0; c < k; ++c) pool[size_t(n) * size_t(k) + size_t(c)] = value[size_t(n)] + s[size_t(c)] - m - std::log(z);
    }
    int best = -1;
    if (n < trunk) {  // the trunk: node n's own children (node n is the trunk's last, at depth n < depths)
      const int c = pick(d, s.data(), &pool[size_t(n) * size_t(k)], k);
      if (c >= 0) best = n * k + c;
    } else {  // then every node's
      for (int i = 0; i < (n + 1) * k; ++i)
        if (pool[size_t(i)] != none && (best < 0 || pool[size_t(i)] > pool[size_t(best)])) best = i;
    }
    const int r = n + 1;
    if (best < 0) {
      parents[n] = -1;
      token[size_t(r)] = cand[0];
      value[size_t(r)] = none;
      depth[size_t(r)] = 1;
    } else {
      const int u = best / k;
      parents[n] = u - 1;
      token[size_t(r)] = cand[depth[size_t(u)] * k + best % k];
      value[size_t(r)] = pool[size_t(best)];
      depth[size_t(r)] = depth[size_t(u)] + 1;
      pool[size_t(best)] = none;
    }
    drafts[n] = token[size_t(r)];
  }
}

// Gemma 4's clustered assistant head (E2B, E4B; flyx_kv_shared_mtp_block): the tokens a step scores are those of its
// top_k clusters, cluster by cluster as ranked (clusters[0] the best), each cluster's per tokens as the token order
// lists them: cand[c per + j] = order[clusters[c] per + j].
inline void cluster_candidates(const int32_t* clusters, int top_k, const int32_t* order, int per, int32_t* cand) {
  for (int c = 0; c < top_k; ++c)
    for (int j = 0; j < per; ++j)
      cand[size_t(c) * size_t(per) + size_t(j)] = order[size_t(clusters[c]) * size_t(per) + size_t(j)];
}

// DSpark Markov RNN head step (Inkling-2): updates `state` [rank] in place and writes `markov` [rank]
// from joint_out = joint_proj([state | w1_prev | hidden_i | f_rnn]) + joint_proj_b ([3 * rank]).
inline void dspark_markov_gate(const double* joint_out, int rank, double* state, double* markov) {
  for (int j = 0; j < rank; ++j) {
    const double g = 1.0 / (1.0 + std::exp(-joint_out[j]));
    const double c = std::tanh(joint_out[rank + j]);
    state[j] = c + g * (state[j] - c);
    markov[j] = std::tanh(joint_out[2 * rank + j]);
  }
}

}  // namespace flyx::ops
