// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which of two decode layouts the drafters' weights their draft step alone reads take where the device cannot hold
// them beside the model's: held on the device, or read from host memory by the rounds that draft
// (WorkBatch::draft_share).  A layout is rated by the tokens a millisecond its best round gives (plain decoding's one
// token, a drafter's chain what the acceptance the sessions saw says it gives), and the better one changes with the
// text (chat accepts a few drafts a round, code continued or a document copied many), while a move copies weights and
// recaptures every round's graph.  So a move is a rental decision: decoding stays in the current layout until what it
// lost against the other reaches what the move costs.  Weighed after every token, that spends at most twice what the
// better of never moving and moving at once would have, however long the other layout leads; weighed where the engine
// can move (a lone session's decode home, Engine::choose_draft_layout), each weighing can add past that bound what the
// tokens decoded since the one before lost.
#pragma once

namespace flyx::plan {

class DraftLayoutRental {
 public:
  // `tokens` decoded in the current layout since the last call, at `current` tokens a millisecond against the other
  // layout's `other`, a move to which costs `move_ms`: whether to move now (the loss then starts over).  A call where
  // the other layout does not lead forgets the loss.
  bool leave(double tokens, double current, double other, double move_ms) {
    if (other <= current) {
      lost_ms_ = 0.0;
      return false;
    }
    lost_ms_ += tokens * (1.0 / current - 1.0 / other);
    if (lost_ms_ < move_ms) return false;
    lost_ms_ = 0.0;
    return true;
  }
  double lost_ms() const { return lost_ms_; }

 private:
  double lost_ms_ = 0.0;
};

}  // namespace flyx::plan
