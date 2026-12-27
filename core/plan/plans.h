// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure plan container and width/round-row helpers (no backend calls; lowering and freeing live in core/exec/plans.h).
#pragma once

#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

struct Plans {
  flyx_plan* prefill = nullptr;   // prompt rows, prefill_chunk at a time
  flyx_plan* vision = nullptr;    // optional vision encoder (FLYX_PHASE_VISION)
  // Prompt passes on a session's bound decode layout wider than `prefill`, up to the rows every session keeps room for
  // (flyx_seq_layout::bound_pass_rows), in the sessions' own row buffers (flyx_program::bound); null: none.
  flyx_plan* bound = nullptr;
  // The rounds to choose from: plain decoding, then each drafter's widths, ascending, then the trees its drafter
  // drafts (draft_tree_widths(), where the backend has them).
  std::vector<int> widths;           // drafts a round verifies (0 = plain decoding)
  std::vector<int> drafters;         // the drafter that drafts them (-1: none)
  std::vector<bool> drafter_trees;   // the drafter drafts them as a tree (FLYX_DRAFT_TREE)
  std::vector<flyx_plan*> rounds;    // one per round
  // Rounds whose drafts the engine gives (looked up in the text):
  // no drafter runs, so they can be wider than the drafter's.
  std::vector<int> given_widths;     // ascending
  std::vector<flyx_plan*> given;     // one per given width
  // Rounds that verify a tree of given drafts (gen.parents; docs/design/tree-verification.md), where the backend
  // takes them: tree_widths()'s.
  std::vector<int> tree_widths;      // ascending
  std::vector<flyx_plan*> trees;     // one per tree width
  // Optional intra-round adaptive confidence-stopping plan per drafter (indexed by drafter d; null if unsupported).
  std::vector<flyx_plan*> adaptive;
  std::vector<std::vector<int>> adaptive_checkpoints;
  // True when build() failed due to device memory exhaustion (FLYX_ERR_OOM).
  bool oom = false;

  int widest() const;  // the most drafts a round verifies
  // Rows of the widest round any lowered round plan runs (width + 1 for its anchor: drafted, given, tree and adaptive
  // rounds alike), 0 when none is lowered: the rounds a decode plan's pageable expert stage covers
  // (WorkBatch::widest_round_rows, core/plan/pageable_stage.h).
  int widest_round_rows() const;
  void clear_handles();
};

// The draft counts of rounds whose drafts are given: up to a full round. Solo
// picks the widest that the match fills (15 on long copies);
// narrower widths let a lookup round share a batch with other running sessions
// or use shorter matches instead of falling back to a drafter.
inline const std::vector<int>& given_widths() {
  static const std::vector<int> w = {3, 7, FLYX_MAX_ROWS - 1};
  return w;
}

// Wider rounds of given drafts (a long copy verified at once), where the backend lowers them (FLYX_MAX_WIDE_ROWS):
// the chooser widens to them only after full rounds of FLYX_MAX_ROWS - 1 (RoundChooser).
inline const std::vector<int>& wide_given_widths() {
  static const std::vector<int> w = {31, 47, FLYX_MAX_WIDE_ROWS - 1};
  return w;
}

// The drafts a tree round may verify (its nodes; rows past the tree a caller gives continue the last row's chain).
// None wider: the given trees of more than FLYX_MAX_ROWS rows (on a backend's wide rows: the cuda option wide) are
// lowered by those that run them (golden_test, tree_bench), not by every engine.
inline const std::vector<int>& tree_widths() {
  static const std::vector<int> w = {3, 7, FLYX_MAX_ROWS - 1};
  return w;
}

// The drafts of a round whose drafter drafts them as a tree (EngineOptions::draft_trees): best first by the drafter's
// calibrated edge probabilities (ops/draft/ref.h best_first_tree; EAGLE-4: its chain of 7 and a beam beside it).
inline const std::vector<int>& draft_tree_widths() {
  static const std::vector<int> w = {9, 11, FLYX_MAX_ROWS - 1};
  return w;
}

// Expected verify rows per decode round (drafts + 1) for backend cold-path pricing, matching build()'s width and
// tree-only drafter pinning rules (draft_trees with a pinned width: its tree's).  Returns 1 for plain decoding,
// fixed_width == 0, or models with no drafters.
int expected_round_rows(const interfaces::Model& model, bool speculative, int fixed_width, bool adaptive,
                        bool draft_trees = false);
// The drafts a round of drafter `d` alone is expected to verify, by the same rules (0: none).
int expected_draft_rows(const interfaces::Model& model, int d, bool speculative, int fixed_width, bool adaptive,
                        bool draft_trees = false);

}  // namespace flyx::plan
