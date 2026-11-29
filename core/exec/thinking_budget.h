// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A limit on how many tokens a reply thinks (Anthropic's thinking.budget_tokens): its thinking sections' tokens
// counted, all of them together, and once the budget is spent the section closed by the format's own marker, the
// model writing its answer after it (after the start of an answer the budget writes too, for a format whose reply may
// go on otherwise after a section: harmony's).  The way SGLang's, TensorRT-LLM's and vLLM's thinking budgets end
// thinking (docs/prior-art.md): past the budget only the marker's next token may come.  Here that is the reply's
// constraint the way a grammar is (Generation::rejected / choose_again): a token that may not come is chosen again
// under the mask that allows only the marker's, so a speculative round gives the tokens plain decoding gives.  Where
// the budget is spent the model's own choice comes first: a close it writes itself there is its own, and so is what
// follows; only a close the budget had to write (the model chose another token) brings the answer's start after it.
#pragma once

#include <cstdint>
#include <vector>

namespace flyx {

class ThinkingBudget {
 public:
  ThinkingBudget() = default;
  // open, close: the tokens that open and close a thinking section (the format's markers, as the model's tokenizer
  // writes them); answer: the tokens the budget writes after a close of its own, where the format's reply may go on
  // otherwise after a section than with its answer (harmony's final channel's header: after an analysis message the
  // model may write another, or call a tool), none where the close is all; budget: the most tokens inside the
  // sections, the closing marker's own not counted; inside: the prompt leaves a section open; prompt: the tokens the
  // reply follows, whose end may begin an open marker the reply goes on with (harmony's generation prompt ends at
  // <|start|>assistant, an analysis message's header begun).  An empty close, or a budget below 0: no limit (active()
  // false).
  ThinkingBudget(std::vector<int32_t> open, std::vector<int32_t> close, std::vector<int32_t> answer, int budget,
                 bool inside, const std::vector<int32_t>& prompt);

  bool active() const { return budget_ >= 0 && !close_.empty(); }
  // Whether token t may come next.
  bool allows(int32_t t) const;
  // Token t came (allows(t) held); again: the model chose another token there, which was refused, and t was chosen in
  // its place under the mask.  The closing marker's tokens are not counted, nor the answer's start.
  void take(int32_t t, bool again);
  // The one token that must come next, or -1 where any may.
  int32_t forced() const;
  // Whether the budget writes that token whatever the model would choose, so that a mask may give it at once: the rest
  // of a close the budget began, the answer's start after it.  Not before: past the budget the model chooses first, a
  // token other than the close's next refused and chosen again (take's again).
  bool imposed() const { return active() && (answering_ || forced_now_); }
  int spent() const { return spent_; }    // tokens thought so far
  bool closed_early() const { return closed_early_; }  // a section was closed by the budget

 private:
  std::vector<int32_t> open_, close_, answer_;
  int budget_ = -1;
  bool inside_ = false;
  int spent_ = 0;
  size_t open_at_ = 0, close_at_ = 0;  // how much of the marker the last tokens matched
  bool forced_now_ = false;            // the budget wrote a token of the marker being written (the model chose another)
  bool closed_early_ = false;
  bool answering_ = false;             // the budget closed a section: the answer's start comes next
  size_t answer_at_ = 0;               // how much of it has come
};

}  // namespace flyx
