// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a drafter's tree rates its edges by (flyx_tree_calibration, ops/draft/ref.h best_first_tree): the probability
// that the round accepts a draft once it has accepted the draft's parent, p = sigmoid(a_d logit(q) + b_d), fitted
// online depth by depth (Platt scaling: PlattScaler) from every verified round of the drafter.
//
// q is the draft's own edge probability, its share of the softmax of its parent's candidates' scores (sampling: of
// their coupled scores, ops::coupled_draft_score), which the round's result gives (flyx_round_result::draft_prob):
//   * a tree round's drafts each, the drafter's tree rated by a calibration;
//   * a chain round's draft at each position, its walk's choice there (each node's best candidate: a tree's chain);
// so a reply that drafts chains only teaches the trees its drafter would draft (where its drafts at a depth are
// accepted more often than their q says, the depth's bias grows) and a tree round teaches the depths' slopes from its
// branches.  A draft is put to the test once its parent was accepted (the anchor always is): the anchor's children
// and the children of every accepted draft, accepted (1) or not (0).  Drafts the round's stop or limit ended
// (flyx_round_result::stopped) and lossy acceptance teach nothing.
//
// Greedy and sampled replies' edges are rated apart (their q are different quantities); a depth starts at the
// identity, log q (best first by the drafter's own probabilities), and the engine's sessions share one calibration
// (each reply's first tree drafts by what the replies before it taught).  Any thread.
#pragma once

#include <array>
#include <cstdint>
#include <mutex>
#include <vector>

#include "core/speculation/confidence.h"
#include "flyx/backend_abi.h"

namespace flyx {

// The rows a drafted tree's round result starts with that are its drafter's chain: those from row 0 on that continue
// the row before them (parents[i] == i - 1), as best_first_tree orders them (the chain first, and no later row
// continues the chain's last), at most `most`.  A chain round's every row.
int tree_chain_rows(const int32_t* parents, int n_drafts, int most);

// The calibration's feature of an edge probability q: logit(q), clamped to +-TreeCalibration::kLogitClamp.
float tree_edge_logit(float q);

class TreeCalibration {
 public:
  // The depths a tree's edges come from: a round of FLYX_MAX_ROWS rows is at most FLYX_MAX_ROWS - 1 drafts deep.
  static constexpr int kDepths = FLYX_MAX_ROWS;
  // The feature's range: what the fit learns from (an edge of q past it extrapolates the depth's line).
  static constexpr float kLogitClamp = 12.f;
  // The slope stays above FLYX_TREE_SLOPE_MIN (a depth keeps its candidates in their order) and at most 4, the bias
  // within +-4, as the head's calibration (ConfidenceStopper).
  static constexpr PlattScaler::Limits kLimits{FLYX_TREE_SLOPE_MIN, 4.f, -4.f, 4.f};

  // Drafters' calibrations, each at the identity.
  void resize(int drafters);
  // Drafter d's calibration as a tree round of a greedy (sampled false) or sampled reply launches with.
  void get(int drafter, bool sampled, flyx_tree_calibration* out) const;
  // A round of drafter d's verified n_drafts drafts (parents: each one's, -1 the anchor; a chain's i - 1) with their
  // edge probabilities (0: none known, the draft teaches nothing) and accepted the first n_accepted of `tokens` (the
  // round's emitted tokens, the accepted drafts first).
  void observe(int drafter, bool sampled, const int32_t* drafts, const int32_t* parents, const float* edge_prob,
               int n_drafts, const int32_t* tokens, int n_accepted);
  // Drafts that taught drafter d's calibration (tests, diagnostics).
  int64_t samples(int drafter, bool sampled) const;

 private:
  struct Fit {
    std::array<PlattScaler, kDepths> depth;
    int64_t samples = 0;
  };
  mutable std::mutex mu_;
  std::vector<std::array<Fit, 2>> fit_;  // per drafter: greedy, sampled
};

}  // namespace flyx
