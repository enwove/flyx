// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
//
// Drafting: a drafter's tree of drafts, best first by its calibrated edge probabilities (FLYX_DRAFT_TREE;
// docs/design/tree-verification.md).
//
// A drafter that scores k candidates at each of `depths` positions after the round's anchor (candidate c at depth
// d + 1 is token cand[d * k + c]; score(p, d, c) is its score after the token p before it, a log-probability up to a
// constant) proposes `width` drafts as a tree rooted at the anchor:
//
//   * a child c of node u (depth(u) = d < depths) has the edge probability q_c, its share of the softmax of the k
//     candidates' pick scores: greedy, their scores; sampling (DraftSampling), couple_drafts' at the child's position
//     (position + 1 + d), so the node's most probable child is the walk's choice (k_selector_walk) either way;
//   * its edge is worth tree_edge(log q_c, a[d], b[d]) = log sigmoid(a[d] logit(q_c) + b[d]): the chance the round
//     accepts the child once it accepted u, as the drafter's verified
//     rounds taught it depth by depth (flyx_tree_calibration, Platt scaling: core/speculation/tree_calibration.h; no
//     calibration: the identity, log q_c), and a node's value is its path's sum of them (the anchor's 0);
//   * every draft is the highest-valued child not yet taken of a node already in the tree (ties: the child of the
//     node that entered the tree first, then the lower candidate), so the tree is the `width` nodes of most value, the
//     tree of the most drafts the round is expected to accept (EAGLE-2's dynamic tree on calibrated values,
//     docs/prior-art.md);
//   * when no child is left (k = 1 and width > depths), the draft is the anchor's first candidate again (a duplicate,
//     which the round rejects with its sibling; its edge probability 0).
//
// The rows are then put in chain-first order: the anchor's first child taken (its most probable), that child's first
// child taken, and so on (the drafter's chain, as far down as the tree's budget reached), then the rest in the order
// they were taken.  The chain's last node has no child in the tree (its first one would have continued the chain), so
// the chain is the rows from 0 on that continue the row before them (core/speculation/tree_calibration.h
// tree_chain_rows): the trunk the engine learns the chain's acceptance from.  parents[i] = the draft it continues
// (-1: the anchor), always < i.  No trunk is forced: a drafter's softmax can rate its chain's later drafts far below
// how often they are accepted (DFlash2 on the 27B: an uncalibrated best-first tree of 15 accepted fewer drafts than
// the chain of 7), which the calibration's per-depth bias corrects from what the rounds accepted.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "flyx/backend_types.h"
#include "ops/sampling/sampling.h"

namespace flyx::ops {

// The sampling a walk's or a tree's pick scores follow (sampling: temperature > 0; greedy: 0, the scores themselves).
struct DraftSampling {
  float temperature = 0.f;
  uint64_t seed = 0;
  int64_t position = 0;  // the anchor's (DevParams::position)
  float top_p = 1.f;
  int top_k = 0;
};

// The scores of a position's k candidates (tokens cand [k]), d positions past the anchor's next, made the ones a
// drafter picks by: the largest is its draft (ops/sampling/sampling.h draft_pick_score).
inline void couple_drafts(std::vector<float>* scores, const int32_t* cand, const DraftSampling& g, int d) {
  if (!(g.temperature > 0.f)) return;
  std::vector<float>& z = *scores;
  const int k = static_cast<int>(z.size());
  float top = -std::numeric_limits<float>::infinity();
  for (const float s : z) top = std::fmax(top, s);
  for (float& s : z) s = (s - top) / g.temperature;
  std::vector<uint32_t> mass(z.size());
  std::vector<float> picks(z.size());
  for (int c = 0; c < k; ++c) mass[size_t(c)] = draft_mass(z.data(), k, c, g.top_k);
  for (int c = 0; c < k; ++c)
    picks[size_t(c)] = draft_pick_score(z.data(), mass.data(), k, c, g.top_p, g.seed, g.position + 1 + d, cand[c]);
  z = std::move(picks);
}

// A calibration's slope and bias as a tree reads them: within [FLYX_TREE_SLOPE_MIN, FLYX_TREE_SLOPE_MAX] and
// +-FLYX_TREE_BIAS_MAX, a NaN the low end (as fminf(fmaxf(v, lo), hi) takes it).
inline double tree_slope(double a) {
  return !(a >= FLYX_TREE_SLOPE_MIN) ? FLYX_TREE_SLOPE_MIN : std::min(a, double(FLYX_TREE_SLOPE_MAX));
}
inline double tree_bias(double b) {
  return !(b >= -FLYX_TREE_BIAS_MAX) ? -FLYX_TREE_BIAS_MAX : std::min(b, double(FLYX_TREE_BIAS_MAX));
}

// logit(q) from lq = log q (q = 1: +inf).
inline double tree_logit(double lq) { return lq - std::log1p(-std::exp(lq)); }

// A child's edge value: log sigmoid(a logit(q) + b), a and b as tree_slope / tree_bias take them (0 at q = 1); -inf
// where lq is -inf or NaN (no candidate).  Increasing in q at every calibration.
inline double tree_edge(double lq, double a, double b) {
  if (!(lq > -std::numeric_limits<double>::infinity())) return -std::numeric_limits<double>::infinity();
  const double z = tree_slope(a) * tree_logit(lq) + tree_bias(b);
  return z < 0 ? z - std::log1p(std::exp(z)) : -std::log1p(std::exp(-z));
}

// A DFlash2 selector's score of a candidate: its logit (unary) plus the pair's bilinear correction (edge), with the
// soft cap of flyx_dflash2_block, softcap * tanh(z / softcap), on the logit before the correction is added
// (FLYX_DFLASH2_SOFTCAP_BEFORE) or on their sum (FLYX_DFLASH2_SOFTCAP_AFTER); no cap at softcap 0.
inline double dflash2_selector_score(double unary, double edge, double softcap = 0.0,
                                     int softcap_mode = FLYX_DFLASH2_SOFTCAP_BEFORE) {
  if (softcap <= 0.0) return unary + edge;
  if (softcap_mode == FLYX_DFLASH2_SOFTCAP_AFTER) return softcap * std::tanh((unary + edge) / softcap);
  return softcap * std::tanh(unary / softcap) + edge;
}

// calibration: the edges' per-depth slopes and biases (null: the identity); edge_prob (optional, width values): each
// draft's own edge probability q (0 for a duplicate): what the round result reports (flyx_round_result::draft_prob)
// for the calibration to learn from.
template <class Score>
void best_first_tree(int width, int depths, int k, int32_t anchor, const int32_t* cand, Score score, int32_t* drafts,
                     int32_t* parents, const flyx_tree_calibration* calibration = nullptr, DraftSampling sampling = {},
                     double* edge_prob = nullptr) {
  const double none = -std::numeric_limits<double>::infinity();
  // The edges to node n's children (0: the anchor, i + 1: draft i) at edge[n * k + c], their log q at lq[n * k + c].
  std::vector<double> edge(size_t(width + 1) * size_t(k), none), lq(edge.size(), none);
  std::vector<int32_t> token(size_t(width) + 1), depth(size_t(width) + 1, 0), parent(size_t(width) + 1, -1);
  std::vector<double> value(size_t(width) + 1, 0.0), prob(size_t(width) + 1, 0.0), s(static_cast<size_t>(k), none);
  token[0] = anchor;
  for (int n = 0; n < width; ++n) {
    const int d = depth[size_t(n)];
    if (d < depths && value[size_t(n)] != none) {  // node n's children (none at depth `depths`, nor a duplicate's)
      for (int c = 0; c < k; ++c) s[size_t(c)] = score(token[size_t(n)], d, c);
      if (sampling.temperature > 0.f) {  // (as the kernel holds them: float)
        std::vector<float> picks(s.begin(), s.end());
        couple_drafts(&picks, cand + size_t(d) * size_t(k), sampling, d);
        s.assign(picks.begin(), picks.end());
      }
      const double m = *std::max_element(s.begin(), s.end());
      double z = 0;
      for (int c = 0; c < k; ++c) z += std::exp(s[size_t(c)] - m);
      const int at = std::min(d, FLYX_MAX_ROWS - 1);
      const double a = calibration ? double(calibration->a[at]) : 1.0;
      const double b = calibration ? double(calibration->b[at]) : 0.0;
      for (int c = 0; c < k; ++c) {
        const size_t i = size_t(n) * size_t(k) + size_t(c);
        lq[i] = s[size_t(c)] - m - std::log(z);
        edge[i] = tree_edge(lq[i], a, b);
      }
    }
    int best = -1;
    double best_value = none;
    for (int i = 0; i < (n + 1) * k; ++i) {
      if (edge[size_t(i)] == none) continue;
      const double v = value[size_t(i / k)] + edge[size_t(i)];
      if (best < 0 || v > best_value) best = i, best_value = v;
    }
    const int r = n + 1;
    if (best < 0) {
      parent[size_t(r)] = 0;
      token[size_t(r)] = cand[0];
      value[size_t(r)] = none;
      depth[size_t(r)] = 1;
    } else {
      const int u = best / k;
      parent[size_t(r)] = u;
      token[size_t(r)] = cand[depth[size_t(u)] * k + best % k];
      value[size_t(r)] = best_value;
      depth[size_t(r)] = depth[size_t(u)] + 1;
      prob[size_t(r)] = std::exp(lq[size_t(best)]);
      edge[size_t(best)] = none;
    }
  }
  // Chain first: from the anchor down each node's first child taken, then the other rows as taken.
  std::vector<int> order, at(size_t(width) + 1, -1);
  order.push_back(0);
  at[0] = 0;
  for (int u = 0;;) {
    int next = -1;
    for (int r = 1; r <= width && next < 0; ++r)
      if (parent[size_t(r)] == u && at[size_t(r)] < 0) next = r;
    if (next < 0) break;
    at[size_t(next)] = static_cast<int>(order.size());
    order.push_back(next);
    u = next;
  }
  for (int r = 1; r <= width; ++r)
    if (at[size_t(r)] < 0) {
      at[size_t(r)] = static_cast<int>(order.size());
      order.push_back(r);
    }
  for (int j = 1; j <= width; ++j) {
    const int r = order[size_t(j)];
    drafts[j - 1] = token[size_t(r)];
    parents[j - 1] = at[size_t(parent[size_t(r)])] - 1;
    if (edge_prob) edge_prob[j - 1] = prob[size_t(r)];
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
