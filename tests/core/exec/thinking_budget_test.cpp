// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ThinkingBudget (core/exec/thinking_budget.h): the tokens of a reply's thinking counted, and once the budget is spent
// only the closing marker's next token allowed, then the answer's start where the format has one (harmony's) after a
// close the budget had to write; a close the model writes itself as the budget runs out is its own, and so is what
// follows.  No model: the markers are token ids picked here, the model's choices a list.
#include <string>
#include <vector>

#include "core/exec/thinking_budget.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

constexpr int32_t kOpen = 7, kClose1 = 8, kClose2 = 9, kText = 1;

// The model's own choices, taken while the budget allows them; returns how many were.
int feed(ThinkingBudget& b, const std::vector<int32_t>& tokens) {
  int n = 0;
  for (int32_t t : tokens) {
    if (!b.allows(t)) break;
    b.take(t, false);
    ++n;
  }
  return n;
}

// A reply as Generation makes it from the model's choices: each one the budget refuses is chosen again under the mask,
// the forced token taken in its place.  The tokens that came.
std::vector<int32_t> reply(ThinkingBudget& b, const std::vector<int32_t>& choices) {
  std::vector<int32_t> came;
  for (int32_t t : choices) {
    const bool again = !b.allows(t);
    if (again) t = b.forced();
    b.take(t, again);
    came.push_back(t);
  }
  return came;
}

std::string str(const std::vector<int32_t>& v) {
  std::string s;
  for (int32_t t : v) s += (s.empty() ? "" : " ") + std::to_string(t);
  return s;
}

void spent_then_closed() {
  ThinkingBudget b({kOpen}, {kClose1, kClose2}, {}, 3, /*inside=*/true, {});
  check(b.active() && b.forced() == -1, "inside, nothing spent: any token");
  check(feed(b, {kText, kText, kText}) == 3, "three tokens of thinking taken");
  check(b.forced() == kClose1 && !b.allows(kText) && b.allows(kClose1) && !b.imposed(),
        "budget spent: the marker's first token only, the model's own choice first");
  check(reply(b, {kText}) == std::vector<int32_t>{kClose1} && b.forced() == kClose2 && b.imposed(),
        "  the model thinks on: the marker's first chosen in its place, its second next, the budget's to write");
  check(reply(b, {kText}) == std::vector<int32_t>{kClose2}, "  then its second");
  check(b.forced() == -1 && b.allows(kText) && b.closed_early() && !b.imposed(),
        "  then the answer, any token; closed by the budget");
  check(b.spent() == 3, "the marker is not counted as thinking (" + std::to_string(b.spent()) + ")");
}

void closed_by_the_model() {
  ThinkingBudget b({kOpen}, {kClose1, kClose2}, {}, 5, true, {});
  check(feed(b, {kText, kClose1, kClose2, kText, kText, kText, kText, kText}) == 8,
        "the model closes its thinking before the budget: nothing forced after, the answer free");
  check(!b.closed_early(), "  not closed by the budget");
}

void closed_by_the_model_as_the_budget_ends() {
  // A section exactly as long as the budget, closed by the model: the close is its own, nothing written for it.
  ThinkingBudget b({kOpen}, {kClose1, kClose2}, {}, 3, true, {});
  check(feed(b, {kText, kText, kText, kClose1, kClose2, kText, kText}) == 7 && !b.closed_early() && b.spent() == 3 &&
            b.forced() == -1,
        "the model closes its thinking as the budget runs out: its own close, the answer free");
  // The model begins the close there and turns away: the rest is the budget's, and so is the close.
  ThinkingBudget c({kOpen}, {kClose1, kClose2}, {}, 2, true, {});
  check(feed(c, {kText, kText, kClose1}) == 3 && c.forced() == kClose2 && !c.imposed(),
        "the model begins the close as the budget runs out: its second token next, the model's choice first");
  check(reply(c, {kText}) == std::vector<int32_t>{kClose2} && c.closed_early() && c.spent() == 2,
        "  it chooses another: the second chosen in its place, the close the budget's");
}

void a_marker_begun() {
  // The tokens of a marker the model has begun are not thinking until it turns out not to be one.
  ThinkingBudget b({kOpen}, {kClose1, kClose2}, {}, 2, true, {});
  check(feed(b, {kText, kClose1}) == 2 && b.forced() == -1 && b.spent() == 1,
        "a token, then the marker's first: one token thought, nothing forced");
  const int fed = feed(b, {kText});  // first: MSVC builds a call's arguments right to left
  check(fed == 1 && b.spent() == 3 && b.forced() == kClose1,
        "  the match broken: both counted (" + std::to_string(b.spent()) + "), the budget spent, the marker forced");
  // Spent with the marker begun by the budget: its next token is the marker's next, never a second marker.
  check(reply(b, {kText}) == std::vector<int32_t>{kClose1} && b.forced() == kClose2,
        "  the marker's second token next (" + std::to_string(b.forced()) + ")");
}

void counted_across_sections() {
  // Outside thinking any token goes; a section the model opens counts on from what earlier ones spent.
  ThinkingBudget b({kOpen}, {kClose1, kClose2}, {}, 3, /*inside=*/false, {});
  check(feed(b, {kText, kText, kText, kText}) == 4 && b.forced() == -1, "outside thinking: nothing counted");
  check(feed(b, {kOpen, kText, kText, kClose1, kClose2}) == 5, "a section of 2 tokens (and its marker)");
  const int fed = feed(b, {kOpen, kText});  // first: MSVC builds a call's arguments right to left
  check(fed == 2 && b.forced() == kClose1,
        "a second section: the budget spent across both (" + std::to_string(b.spent()) + " of 3)");
}

// Harmony's shape (gpt-oss): a section is an analysis message with no recipient, opened by its header (<|start|>
// assistant <|channel|> analysis <|message|>; gpt-oss's generation prompt ends at <|start|> assistant, the reply
// writes the rest of its first message's) and closed by its <|end|>; after it the reply may go on with another
// message of any channel.  After a close of the budget's the final channel's header comes (<|start|> assistant
// <|channel|> final <|message|>), the answer's start; after one the model writes itself, whatever it writes.
constexpr int32_t kStart = 20, kChannel = 21, kMessage = 22, kEnd = 23, kCall = 24, kAnalysis = 30, kFinal = 31,
                  kAssistant = 32, kCommentary = 33, kTo = 34, kFunction = 35, kUser = 36;
const std::vector<int32_t> kAnalysisHeader = {kStart, kAssistant, kChannel, kAnalysis, kMessage}, kEndOnly = {kEnd},
                           kFinalHeader = {kStart, kAssistant, kChannel, kFinal, kMessage},
                           kPrompt = {kStart, kUser, kMessage, kText, kEnd, kStart, kAssistant};
// The rest of the reply's first message's header, after the generation prompt's <|start|>assistant.
const std::vector<int32_t> kFirstAnalysis = {kChannel, kAnalysis, kMessage};
// A tool call on commentary after an analysis message's <|end|>.
const std::vector<int32_t> kCommentaryCall = {kStart, kAssistant, kChannel, kCommentary, kTo, kFunction, kMessage,
                                              kText, kText, kText, kCall};

std::vector<int32_t> join(std::initializer_list<std::vector<int32_t>> parts) {
  std::vector<int32_t> all;
  for (const auto& p : parts) all.insert(all.end(), p.begin(), p.end());
  return all;
}

void answer_after_a_close_of_its_own() {
  ThinkingBudget b(kAnalysisHeader, kEndOnly, kFinalHeader, 3, /*inside=*/false, kPrompt);
  check(feed(b, kFirstAnalysis) == 3 && b.forced() == -1 && b.spent() == 0,
        "harmony: the generation prompt's <|start|>assistant and the reply's analysis header open a section, the "
        "header not counted");
  check(feed(b, {kText, kText, kText}) == 3 && b.forced() == kEnd && !b.imposed(),
        "  three tokens thought: <|end|> the one token, the model's choice first");
  const std::vector<int32_t> came = reply(b, {kText, kText, kText, kText, kText, kText, kText});
  check(came == join({kEndOnly, kFinalHeader, {kText}}),
        "  the model thinks on: <|end|> in its place, then the final channel's header whatever it chooses (" +
            str(came) + ")");
  check(b.allows(kEnd) && b.closed_early() && !b.imposed() && b.spent() == 3,
        "  then the answer, any token; the close and the header not counted (" + std::to_string(b.spent()) + ")");
}

void the_model_closes_harmony_analysis() {
  // Analysis, then a tool call on commentary: the call is not thinking, and nothing is forced inside it.
  ThinkingBudget b(kAnalysisHeader, kEndOnly, kFinalHeader, 3, false, kPrompt);
  const std::vector<int32_t> call = join({kFirstAnalysis, {kText, kText, kEnd}, kCommentaryCall});
  const int fed = feed(b, call);  // first: MSVC builds a call's arguments right to left
  check(fed == int(call.size()) && b.spent() == 2 && !b.closed_early() && b.forced() == -1,
        "harmony: analysis of 2 tokens then a tool call: the call free, uncounted (" + std::to_string(b.spent()) + ")");
  // A second analysis message counts on from the first's, and the budget closes it: the final header after.
  check(feed(b, join({kAnalysisHeader, {kText}})) == 6 && b.forced() == kEnd,
        "  a second analysis message: the budget spent across both, <|end|> the one token");
  check(reply(b, {kText, kChannel}) == std::vector<int32_t>({kEnd, kStart}) && !b.allows(kChannel),
        "  the model thinks on: <|end|>, then the final header's first token, nothing else");
}

void the_model_closes_harmony_analysis_as_the_budget_ends() {
  // gpt-oss asked for the weather: its analysis exactly as long as the budget, its own <|end|>, then the call.
  for (bool inside : {false, true}) {
    ThinkingBudget b(kAnalysisHeader, kEndOnly, kFinalHeader, 2, inside, kPrompt);
    const std::vector<int32_t> call =
        join({inside ? std::vector<int32_t>() : kFirstAnalysis, {kText, kText, kEnd}, kCommentaryCall});
    const int fed = feed(b, call);  // first: MSVC builds a call's arguments right to left
    check(fed == int(call.size()) && b.spent() == 2 && !b.closed_early() && b.forced() == -1,
          std::string("harmony, ") + (inside ? "the prompt inside the analysis" : "gpt-oss's generation prompt") +
              ": analysis as long as the budget, the model's own <|end|>, then its tool call, all its own (" +
              std::to_string(fed) + " of " + std::to_string(call.size()) + " tokens)");
  }
}

void harmony_recipients() {
  // A message with a recipient is no thinking, on the analysis channel too: in its channel (built-in tools) or in its
  // role.  Nothing counted or written in it, the budget spent or not.
  ThinkingBudget b(kAnalysisHeader, kEndOnly, kFinalHeader, 2, false, kPrompt);
  check(feed(b, join({kFirstAnalysis, {kText, kText, kEnd}})) == 6 && b.spent() == 2 && b.forced() == -1,
        "harmony: analysis of 2 tokens, the budget's all, closed by the model");
  const std::vector<int32_t> in_role = {kStart, kAssistant, kTo, kFunction, kChannel, kAnalysis, kMessage,
                                        kText, kText, kText, kCall},
                             in_channel = {kStart, kAssistant, kChannel, kAnalysis, kTo, kFunction, kMessage,
                                           kText, kText, kText, kCall};
  const int role = feed(b, in_role);
  const int channel = feed(b, in_channel);
  check(role == int(in_role.size()) && channel == int(in_channel.size()) && b.spent() == 2 && b.forced() == -1,
        "  then calls on analysis, the recipient in the role and in the channel: free, uncounted (" +
            std::to_string(role) + ", " + std::to_string(channel) + " tokens)");
  // Only a generation prompt that ends at the header's start begins it: a reply's bare channel and message are none.
  ThinkingBudget none(kAnalysisHeader, kEndOnly, kFinalHeader, 2, false, {kStart, kUser, kMessage, kText, kEnd});
  check(feed(none, join({kFirstAnalysis, {kText, kText, kText}})) == 6 && none.spent() == 0,
        "  a prompt that does not end at <|start|>assistant: the reply's <|channel|>analysis<|message|> opens nothing");
  ThinkingBudget start(kAnalysisHeader, kEndOnly, kFinalHeader, 2, false, {kText, kEnd, kStart});
  check(feed(start, {kAssistant, kChannel, kAnalysis, kMessage, kText, kText}) == 6 && start.forced() == kEnd,
        "  one that ends at <|start|>: the reply's assistant<|channel|>analysis<|message|> opens a section");
}

void a_close_of_one_token() {
  // A close of one token with an answer's start after it (harmony's <|end|> and final channel's header), the budget
  // spent by the one token thought: only the close may come, the model's choice first.
  ThinkingBudget spent({kOpen}, {kClose1}, kFinalHeader, 1, true, {});
  check(feed(spent, {kText}) == 1 && spent.forced() == kClose1 && !spent.imposed(),
        "a close of one token, the budget spent: the close next, the model's choice first");
  ThinkingBudget own({kOpen}, {kClose1}, kFinalHeader, 1, true, {});
  check(feed(own, {kText, kClose1, kText, kText}) == 4 && !own.closed_early() && own.spent() == 1,
        "  the model writes it: its own, no answer's start after it");
  ThinkingBudget forced({kOpen}, {kClose1}, kFinalHeader, 1, true, {});
  check(reply(forced, {kText, kText, kText}) == std::vector<int32_t>({kText, kClose1, kStart}) &&
            forced.closed_early() && forced.imposed() && forced.spent() == 1,
        "  the model chooses another: the close in its place, the budget's, the answer's start after it");
}

void no_budget() {
  ThinkingBudget none;
  check(!none.active() && none.allows(kText) && none.forced() == -1 && !none.imposed(),
        "no budget: inactive, any token");
  ThinkingBudget no_marker({kOpen}, {}, {}, 3, true, {});
  check(!no_marker.active(), "no closing marker (a format without thinking): inactive");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  spent_then_closed();
  closed_by_the_model();
  closed_by_the_model_as_the_budget_ends();
  a_marker_begun();
  counted_across_sections();
  answer_after_a_close_of_its_own();
  the_model_closes_harmony_analysis();
  the_model_closes_harmony_analysis_as_the_budget_ends();
  harmony_recipients();
  a_close_of_one_token();
  no_budget();
  return flyx::test::finish("thinking_budget_test");
}
