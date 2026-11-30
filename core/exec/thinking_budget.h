// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A limit on how many tokens a reply thinks (Anthropic's thinking.budget_tokens): its thinking sections' tokens
// counted, all of them together, and once the budget is spent the section closed by the format's own marker, the
// model writing its answer after it.  The way SGLang's, TensorRT-LLM's and vLLM's thinking budgets end thinking
// (docs/prior-art.md): past the budget only the marker's next token may come.  Here that is the reply's constraint
// the way a grammar is (Generation::rejected / choose_again): a token that may not come is chosen again under the
// mask that allows only the marker's, so a speculative round gives the tokens plain decoding gives.  Where the budget
// is spent the model's own choice comes first: a close it writes itself there is its own.  What follows a close is
// the model's; once the budget is spent, a format whose reply goes on by choices of its own after a section (harmony's
// message headers) refuses the tokens that would not make it the answer or a tool call (Refusals), and the stop tokens
// where the reply may not end yet, each such token chosen again in its place under the mask that leaves them out.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace flyx::interfaces {
class SpentBudget;  // core/interfaces/chat.h
}

namespace flyx {

class ThinkingBudget {
 public:
  // What a spent budget refuses outside a section, as a model's tokenizer has it: the format's rule
  // (interfaces::SpentBudget: Chat::spent_budget), each token's text, and the tokens indexed by their texts' first
  // bytes, all of them and those the rule may refuse where it holds tokens free (SpentBudget::may_refuse), so that a
  // mask asks the rule about few tokens one by one.  Made once a model (Engine::thinking_refusals, at load): the
  // vocabulary is read here, n_tokens texts.
  struct Refusals {
    Refusals(const interfaces::SpentBudget& rule, int32_t n_tokens, std::function<std::string_view(int32_t)> text);
    const interfaces::SpentBudget& rule;
    std::function<std::string_view(int32_t)> text;
    int32_t n_tokens;
    // The tokens whose texts begin with byte b, tokens[first[b], first[b + 1]); of them those may_refuse() names,
    // asked[first_asked[b], first_asked[b + 1]).  A token with no text is in neither: no rule refuses it.
    std::vector<int32_t> tokens, asked;
    std::array<uint32_t, 257> first{}, first_asked{};
  };

  ThinkingBudget() = default;
  // open, close: the tokens that open and close a thinking section (the format's markers, as the model's tokenizer
  // writes them); refusals: what a spent budget refuses outside a section (harmony's: what would not make the reply its
  // final message or a tool call), null where a section the reply opens again is closed at once (<think>, Inkling-2's);
  // budget: the most tokens inside the sections, the closing marker's own not counted; inside: the prompt leaves a
  // section open; prompt: the tokens the reply follows, whose end may begin an open marker the reply goes on with
  // (harmony's generation prompt ends at <|start|>assistant, an analysis message's header begun); stops: the tokens
  // that end the reply (sorted), which a spent budget refuses where its rule says the reply may not end yet.  An empty
  // close, or a budget below 0: no limit (active() false).
  ThinkingBudget(std::vector<int32_t> open, std::vector<int32_t> close, std::shared_ptr<const Refusals> refusals,
                 int budget, bool inside, const std::vector<int32_t>& prompt, std::vector<int32_t> stops);

  bool active() const { return budget_ >= 0 && !close_.empty(); }
  // Whether token t may come next: forced()'s where that names one, any but those refuse() clears otherwise.
  bool allows(int32_t t) const;
  // Token t came (allows(t) held); again: the model chose another token there, which was refused, and t was chosen in
  // its place under the mask.  The closing marker's tokens are not counted.
  void take(int32_t t, bool again);
  // The one token that must come next, or -1 where any may.
  int32_t forced() const;
  // Whether the format's rule holds the reply: outside a section once the budget is spent.
  bool refusing() const { return refusals_ && active() && !inside_ && spent_ >= budget_; }
  // Clears in `mask` (a bit a token, 32 to a word, `words` words) the tokens that may not come next while refusing():
  // what the format's rule refuses after the reply's text since the section closed (harmony's: a header that could no
  // longer begin the final message or a tool call, or that would end where it begins neither), and the stop tokens
  // where the rule says the reply may not end yet.
  void refuse(uint32_t* mask, size_t words) const;
  // The tokens refuse() clears, of the tokenizer's (sorted).
  std::vector<int32_t> refused() const;
  // Whether the budget writes the forced token whatever the model would choose, so that a mask may give it at once:
  // the rest of a close the budget began.  Not before: past the budget the model chooses first, a token other than
  // the close's next refused and chosen again (take's again).  A refused token is the model's to replace the same
  // way: only where it chose one.
  bool imposed() const { return active() && forced_now_; }
  int spent() const { return spent_; }    // tokens thought so far
  bool closed_early() const { return closed_early_; }  // a section was closed by the budget

 private:
  bool refuses(int32_t t) const;
  std::string_view text(int32_t t) const;

  std::vector<int32_t> open_, close_;
  std::shared_ptr<const Refusals> refusals_;
  std::vector<int32_t> stops_;
  std::string after_;  // what the rule reads of the reply's text since a section's close (SpentBudget::follow)
  int budget_ = -1;
  bool inside_ = false;
  int spent_ = 0;
  size_t open_at_ = 0, close_at_ = 0;  // how much of the marker the last tokens matched
  bool forced_now_ = false;  // the budget wrote a token of the marker being written (the model chose another)
  bool closed_early_ = false;
};

}  // namespace flyx
