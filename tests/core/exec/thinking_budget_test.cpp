// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ThinkingBudget (core/exec/thinking_budget.h): the tokens of a reply's thinking counted, and once the budget is spent
// only the closing marker's next token allowed, a close the model writes itself as the budget runs out its own; what
// follows a close is the model's, but for what a spent budget refuses where the format has a rule for it: harmony's
// (models/formats/harmony.h), on the reply's text as its parser reads it: a header's channel word only a beginning of
// final (or with tools of commentary) as it is typed, and ended only as all of one; a message header may end only
// where it begins the final message or a tool call (its recipient in the role or after the channel, with or without a
// content type), commentary's recipient only functions.'s beginning until it is a function's; until the reply's first
// message, no stop token; control tokens spelled in ordinary tokens count as theirs.  The
// rule's mask at every state reached by a few tokens is every token's verdict, and every header reached can end.  No
// model: the markers are token ids picked here, with texts for them, the model's choices a list.
#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/exec/thinking_budget.h"
#include "models/formats/harmony.h"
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

void spent_then_closed() {
  ThinkingBudget b({kOpen}, {kClose1, kClose2}, {}, 3, /*inside=*/true, {}, {});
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
  ThinkingBudget b({kOpen}, {kClose1, kClose2}, {}, 5, true, {}, {});
  check(feed(b, {kText, kClose1, kClose2, kText, kText, kText, kText, kText}) == 8,
        "the model closes its thinking before the budget: nothing forced after, the answer free");
  check(!b.closed_early(), "  not closed by the budget");
}

void closed_by_the_model_as_the_budget_ends() {
  // A section exactly as long as the budget, closed by the model: the close is its own, nothing written for it.
  ThinkingBudget b({kOpen}, {kClose1, kClose2}, {}, 3, true, {}, {});
  check(feed(b, {kText, kText, kText, kClose1, kClose2, kText, kText}) == 7 && !b.closed_early() && b.spent() == 3 &&
            b.forced() == -1,
        "the model closes its thinking as the budget runs out: its own close, the answer free");
  // The model begins the close there and turns away: the rest is the budget's, and so is the close.
  ThinkingBudget c({kOpen}, {kClose1, kClose2}, {}, 2, true, {}, {});
  check(feed(c, {kText, kText, kClose1}) == 3 && c.forced() == kClose2 && !c.imposed(),
        "the model begins the close as the budget runs out: its second token next, the model's choice first");
  check(reply(c, {kText}) == std::vector<int32_t>{kClose2} && c.closed_early() && c.spent() == 2,
        "  it chooses another: the second chosen in its place, the close the budget's");
}

void a_marker_begun() {
  // The tokens of a marker the model has begun are not thinking until it turns out not to be one.
  ThinkingBudget b({kOpen}, {kClose1, kClose2}, {}, 2, true, {}, {});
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
  ThinkingBudget b({kOpen}, {kClose1, kClose2}, {}, 3, /*inside=*/false, {}, {});
  check(feed(b, {kText, kText, kText, kText}) == 4 && b.forced() == -1, "outside thinking: nothing counted");
  check(feed(b, {kOpen, kText, kText, kClose1, kClose2}) == 5, "a section of 2 tokens (and its marker)");
  const int fed = feed(b, {kOpen, kText});  // first: MSVC builds a call's arguments right to left
  check(fed == 2 && b.forced() == kClose1,
        "a second section: the budget spent across both (" + std::to_string(b.spent()) + " of 3)");
}

// Harmony's shape (gpt-oss): a section is an analysis message with no recipient, opened by its header (<|start|>
// assistant <|channel|> analysis <|message|>; gpt-oss's generation prompt ends at <|start|> assistant, the reply
// writes the rest of its first message's header) and closed by its <|end|>; after it the reply goes on with a message
// of the model's own: of any channel while the budget lasts; once it is spent, its final message or a tool call.  The
// vocabulary spells words in pieces as a real one may: commentary as comment and ary (gpt-oss's tokenizer has no token
// for it), as c, omment and ary, or as one token; analysis as one token, or as anal and ysis; final as fin and al; a
// recipient as =functions.get_weather, or as =, fun, ctions, . and a name; a control token's text in pieces too (<,
// |, channel, |, >); and words a channel must not be, as gpt-oss's tokenizer has them (" final", "Final").  The stop
// tokens are <|call|> and <|return|>.
constexpr int32_t kStart = 20, kChannel = 21, kMessage = 22, kEnd = 23, kCall = 24, kConstrain = 25, kReturn = 26,
                  kAnalysis = 30, kFinal = 31, kAssistant = 32, kComment = 33, kTo = 34, kFunction = 35, kUser = 36,
                  kAry = 37, kJson = 38, kLess = 39, kA = 40, kAn = 41, kAnal = 42, kYsis = 43, kC = 44, kOmment = 45,
                  kCommentary = 46, kSpace = 47, kWord = 48, kEqUser = 49, kBar = 50, kChannelWord = 51, kMore = 52,
                  kMessageWord = 53, kFin = 54, kAl = 55, kAnalysisSpace = 56, kSpaceLess = 57, kLy = 58, kLyLess = 59,
                  kEndWord = 60, kSpaceFinal = 61, kCapFinal = 62, kSpaceAnalysis = 63, kSpaceCommentary = 64,
                  kFinally = 65, kEq = 66, kFun = 67, kCtions = 68, kDot = 69, kX = 70, kLetters = 71;
// And a token of each letter final, commentary and functions. need but a and c, as a byte-level vocabulary has.
constexpr std::string_view kLetterTexts = "filnmoertyus";
constexpr int32_t kF = kLetters, kL = kLetters + 2, kN = kLetters + 3, kVocabulary = kLetters + 12;
const std::map<int32_t, std::string> kTexts = {
    {kText, "text"}, {kStart, "<|start|>"}, {kChannel, "<|channel|>"}, {kMessage, "<|message|>"}, {kEnd, "<|end|>"},
    {kCall, "<|call|>"}, {kConstrain, "<|constrain|>"}, {kReturn, "<|return|>"}, {kAnalysis, "analysis"},
    {kFinal, "final"}, {kAssistant, "assistant"}, {kComment, "comment"}, {kTo, " to"},
    {kFunction, "=functions.get_weather"}, {kUser, "user"}, {kAry, "ary"}, {kJson, " json"}, {kLess, "<"}, {kA, "a"},
    {kAn, "an"}, {kAnal, "anal"}, {kYsis, "ysis"}, {kC, "c"}, {kOmment, "omment"}, {kCommentary, "commentary"},
    {kSpace, " "}, {kWord, "json"}, {kEqUser, "=user"}, {kBar, "|"}, {kChannelWord, "channel"}, {kMore, ">"},
    {kMessageWord, "message"}, {kFin, "fin"}, {kAl, "al"}, {kAnalysisSpace, "analysis "}, {kSpaceLess, " <"},
    {kLy, "ly"}, {kLyLess, "ly<"}, {kEndWord, "end"}, {kSpaceFinal, " final"}, {kCapFinal, "Final"},
    {kSpaceAnalysis, " analysis"}, {kSpaceCommentary, " commentary"}, {kFinally, "finally"}, {kEq, "="},
    {kFun, "fun"}, {kCtions, "ctions"}, {kDot, "."}, {kX, "x"}};

std::string_view text_of(int32_t id) {
  if (id >= kLetters && id < kVocabulary) return kLetterTexts.substr(size_t(id - kLetters), 1);
  const auto it = kTexts.find(id);
  return it == kTexts.end() ? std::string_view() : std::string_view(it->second);
}
const std::vector<int32_t> kStops = {kCall, kReturn};

// Harmony's rule on this vocabulary, as Engine::thinking_refusals makes it from a tokenizer.
std::shared_ptr<const ThinkingBudget::Refusals> harmony(bool calls) {
  return std::make_shared<const ThinkingBudget::Refusals>(*models::formats::harmony_spent_budget(calls), kVocabulary,
                                                          text_of);
}

const std::vector<int32_t> kAnalysisHeader = {kStart, kAssistant, kChannel, kAnalysis, kMessage}, kEndOnly = {kEnd},
                           kPrompt = {kStart, kUser, kMessage, kText, kEnd, kStart, kAssistant};
// The rest of the reply's first message's header, after the generation prompt's <|start|>assistant.
const std::vector<int32_t> kFirstAnalysis = {kChannel, kAnalysis, kMessage};
// Tool calls after an analysis message's <|end|>: the recipient after the channel (gpt-oss's own way), and in the role
// with the content type after the channel (gpt-oss's template's way to write a call in the prompt).
const std::vector<int32_t> kCommentaryCall = {kStart, kAssistant, kChannel, kComment, kAry, kTo, kFunction, kSpace,
                                              kConstrain, kWord, kMessage, kText, kText, kCall},
                           kRoleCall = {kStart, kAssistant, kTo, kFunction, kChannel, kComment, kAry, kJson, kMessage,
                                        kText, kText, kCall};

std::vector<int32_t> join(std::initializer_list<std::vector<int32_t>> parts) {
  std::vector<int32_t> all;
  for (const auto& p : parts) all.insert(all.end(), p.begin(), p.end());
  return all;
}

// The tokens of the vocabulary refuse() clears, none while the rule does not hold the reply.
std::vector<int32_t> masked(const ThinkingBudget& b) {
  std::vector<int32_t> all;
  if (!b.refusing()) return all;
  std::vector<uint32_t> mask(size_t(kVocabulary + 31) / 32, ~0u);
  b.refuse(mask.data(), mask.size());
  for (int32_t t = 0; t < kVocabulary; ++t)
    if (!(mask[size_t(t) / 32] >> (t % 32) & 1u)) all.push_back(t);
  return all;
}

// The model's choice t where the budget allows it, else the token chosen again in its place under the mask: the one
// the budget forces, or (a choice refused) the model's next choice, `instead`, which the mask must allow.  The token
// that came.
int32_t choose(ThinkingBudget& b, int32_t t, int32_t instead) {
  const bool again = !b.allows(t);
  if (again) {
    const std::vector<int32_t> refused = masked(b);
    check(b.forced() >= 0 || (std::binary_search(refused.begin(), refused.end(), t) &&
                              !std::binary_search(refused.begin(), refused.end(), instead)),
          "  the refused choice " + std::to_string(t) + " among the masked, the next choice " +
              std::to_string(instead) + " not");
    t = b.forced() >= 0 ? b.forced() : instead;
  }
  b.take(t, again);
  return t;
}

// The budget of 2 spent on harmony's first analysis message and closed by it: the reply goes on after its <|end|>.
ThinkingBudget cut(bool calls) {
  ThinkingBudget b(kAnalysisHeader, kEndOnly, harmony(calls), 2, /*inside=*/false, kPrompt, kStops);
  feed(b, join({kFirstAnalysis, {kText, kText}}));
  reply(b, {kText});
  return b;
}

std::string names(const std::vector<int32_t>& tokens) {
  std::string all;
  for (int32_t t : tokens) all += (all.empty() ? "\"" : " \"") + std::string(text_of(t)) + "\"";
  return all;
}

// The tokens of the vocabulary the budget does not allow next.
std::vector<int32_t> not_allowed(const ThinkingBudget& b) {
  std::vector<int32_t> all;
  for (int32_t t = 0; t < kVocabulary; ++t)
    if (!b.allows(t)) all.push_back(t);
  return all;
}

// The vocabulary's tokens that have text, but those in `but`.
std::vector<int32_t> all_but(std::vector<int32_t> but) {
  std::vector<int32_t> all;
  for (int32_t t = 0; t < kVocabulary; ++t)
    if (!text_of(t).empty() && std::find(but.begin(), but.end(), t) == but.end()) all.push_back(t);
  return all;
}

void a_cut_analysis_then_a_call() {
  for (const auto* call : {&kCommentaryCall, &kRoleCall}) {
    const std::string form = call == &kCommentaryCall ? "the recipient after the channel" : "the recipient in the role";
    ThinkingBudget b(kAnalysisHeader, kEndOnly, harmony(true), 3, /*inside=*/false, kPrompt, kStops);
    check(feed(b, kFirstAnalysis) == 3 && b.forced() == -1 && b.spent() == 0,
          "harmony: the generation prompt's <|start|>assistant and the reply's analysis header open a section, the "
          "header not counted");
    check(feed(b, {kText, kText, kText}) == 3 && b.forced() == kEnd && !b.imposed(),
          "  three tokens thought: <|end|> the one token, the model's choice first");
    check(reply(b, {kText}) == kEndOnly && b.closed_early() && !b.imposed() && b.forced() == -1,
          "  the model thinks on: <|end|> in its place, the budget's, and nothing written after it");
    const int fed = feed(b, *call);  // first: MSVC builds a call's arguments right to left
    check(fed == int(call->size()) && b.spent() == 3,
          "  then the model's own tool call on commentary, " + form + ", all of it, uncounted (" +
              std::to_string(fed) + " of " + std::to_string(call->size()) + " tokens; " + std::to_string(b.spent()) +
              " thought)");
  }
}

void what_may_follow_a_cut() {
  // Tools offered, the budget spent: a header the parser reads as the final channel's or as a call may end, the
  // recipient in the role or after the channel, typed in whatever pieces, with or without a content type; one that
  // may yet become either is refused at its end, at <|message|> and at the < that would begin to spell it.
  const std::vector<std::vector<int32_t>> allowed = {
      {kStart, kAssistant, kChannel, kFinal, kMessage, kText, kReturn},
      {kStart, kAssistant, kChannel, kFin, kAl, kMessage, kText, kReturn},
      {kStart, kAssistant, kChannel, kComment, kAry, kTo, kFunction, kSpace, kConstrain, kWord, kMessage, kText, kCall},
      {kStart, kAssistant, kChannel, kComment, kAry, kTo, kFunction, kJson, kMessage, kText, kCall},
      {kStart, kAssistant, kChannel, kCommentary, kTo, kFunction, kMessage, kText, kCall},
      {kStart, kAssistant, kChannel, kCommentary, kTo, kEq, kFun, kCtions, kDot, kX, kMessage, kText, kCall},
      {kStart, kAssistant, kTo, kFunction, kChannel, kComment, kAry, kMessage, kText, kCall},
      {kStart, kAssistant, kTo, kFunction, kChannel, kC, kOmment, kAry, kJson, kMessage, kText, kCall},
      {kStart, kAssistant, kTo, kFunction, kChannel, kComment, kAry, kConstrain, kWord, kMessage, kText, kCall},
      {kStart, kAssistant, kTo, kFunction, kMessage, kText, kCall}};
  for (const auto& form : allowed) {
    ThinkingBudget b = cut(true);
    const int fed = feed(b, form);  // first: MSVC builds a call's arguments right to left
    check(b.closed_early() && fed == int(form.size()),
          "harmony, tools offered, the budget spent: " + names(form) + " the model's to write (" +
              std::to_string(fed) + " of " + std::to_string(form.size()) + " tokens)");
  }
  const std::vector<std::vector<int32_t>> unended = {
      {kStart, kAssistant, kChannel, kComment, kAry, kJson},
      {kStart, kAssistant, kChannel, kComment, kAry, kConstrain, kWord},
      {kStart, kAssistant, kChannel, kComment, kAry, kSpace},
      {kStart, kAssistant},
      {kStart, kAssistant, kChannel, kC, kOmment, kAry}};
  for (const auto& head : unended) {
    ThinkingBudget b = cut(true);
    const int fed = feed(b, head);  // first: MSVC builds a call's arguments right to left
    check(fed == int(head.size()) && !b.allows(kMessage) && !b.allows(kLess) && !b.allows(kSpaceLess) &&
              b.allows(kTo) && b.allows(kSpace) && b.allows(kConstrain),
          "  " + names(head) + ", neither final nor a call yet: refused at its end (<|message|>, <, \" <\"), the "
          "rest of a header the model's");
  }
  // A word that could no longer become a channel or a recipient a header may end with: refused where it would come.
  struct Cut {
    std::vector<int32_t> head;
    int32_t refused;
    std::vector<int32_t> allowed;
  };
  const std::vector<Cut> words = {
      {{kStart, kAssistant, kChannel}, kUser, {kFinal, kComment}},
      {{kStart, kAssistant, kChannel, kComment}, kSpace, {kAry}},
      {{kStart, kAssistant, kChannel, kComment}, kTo, {kAry}},
      {{kStart, kAssistant, kChannel, kComment}, kConstrain, {kAry}},
      {{kStart, kAssistant, kChannel, kComment, kAry, kTo}, kEqUser, {kFunction, kEq}},
      {{kStart, kAssistant, kChannel, kComment, kAry, kTo, kEq}, kX, {kFun}},
      {{kStart, kAssistant, kChannel, kComment, kAry, kTo, kEq, kFun}, kSpace, {kCtions}},
      {{kStart, kAssistant, kTo, kEqUser, kChannel}, kComment, {kFinal}}};
  for (const Cut& w : words) {
    ThinkingBudget b = cut(true);
    const int fed = feed(b, w.head);  // first: MSVC builds a call's arguments right to left
    bool rest = true;
    for (int32_t t : w.allowed) rest = rest && b.allows(t);
    check(fed == int(w.head.size()) && !b.allows(w.refused) && rest,
          "  " + names(w.head) + ": \"" + std::string(text_of(w.refused)) + "\" refused, " + names(w.allowed) +
              " the model's");
  }
  // The model chooses the header's end where it would begin neither: its next choice comes in its place, a recipient,
  // and the call goes on.
  ThinkingBudget b = cut(true);
  feed(b, {kStart, kAssistant, kChannel, kComment, kAry});
  check(choose(b, kMessage, kTo) == kTo && feed(b, {kFunction, kSpace, kConstrain, kWord, kMessage, kText, kCall}) == 7,
        "  <|message|> chosen right after commentary: refused, the model's next choice, a recipient, in its place, "
        "then its call");
  // What is refused where a header's channel comes, as a set: every token but the beginnings of final (with tools of
  // commentary too), each of the vocabulary's words the parser would read as another channel.
  for (bool calls : {false, true}) {
    ThinkingBudget at = cut(calls);
    feed(at, {kStart, kAssistant, kChannel});
    std::vector<int32_t> may = {kF, kFin, kFinal};
    if (calls) may.insert(may.end(), {kComment, kC, kCommentary});
    std::sort(may.begin(), may.end());
    check(masked(at) == all_but(may) && not_allowed(at) == all_but(may),
          std::string("  at a header's channel ") + (calls ? "(tools)" : "(no tools)") + ", allowed: " +
              names(may) + "; refused: " + names(masked(at)));
  }
}

void a_channel_word_held_to_final() {
  // The budget spent: as a header's channel is typed, only a beginning of final (or with tools of commentary); the
  // parser reads " final" and " analysis" (a space ends the word) as the channel "", Final as Final, finally as
  // finally: each refused where it would come, and a word that has become final ends there or nowhere.
  for (bool calls : {false, true}) {
    const std::string tools = calls ? " (tools offered)" : " (no tools)";
    ThinkingBudget b = cut(calls);
    feed(b, {kStart, kAssistant, kChannel});
    check(!b.allows(kSpaceFinal) && !b.allows(kSpaceAnalysis) && !b.allows(kSpaceCommentary) && !b.allows(kCapFinal) &&
              !b.allows(kFinally) && !b.allows(kSpace) && !b.allows(kMessage) && !b.allows(kConstrain) &&
              b.allows(kFinal) && b.allows(kFin),
          "harmony, the budget spent: at a header's channel \" final\", \" analysis\", \" commentary\", Final, "
          "finally, the word ended at once refused; final, fin the model's" + tools);
    check(choose(b, kSpaceFinal, kFin) == kFin && !b.allows(kLy) && !b.allows(kSpace) && !b.allows(kMessage) &&
              b.allows(kAl),
          "  the model chooses \" final\": fin in its place; then only final's rest" + tools);
    check(feed(b, {kAl}) == 1 && !b.allows(kLy) && !b.allows(kFinally) && b.allows(kMessage) && b.allows(kSpace) &&
              b.allows(kJson) && b.allows(kConstrain),
          "  final: a word past it refused, its end the model's" + tools);
  }
}

void stops_before_the_answer() {
  // The budget spent: until the reply's first message since the close has begun, a token that would end the reply
  // (the stop tokens, <|call|> and <|return|>) is refused, right after the close, after <|start|>assistant and in a
  // header that may end; <|end|> there is the header's text to the parser, the model's to write.  In a message's text
  // the reply may end, and after it.
  for (bool calls : {false, true}) {
    const std::string tools = calls ? " (tools offered)" : " (no tools)";
    ThinkingBudget b = cut(calls);
    const auto stops = [](const ThinkingBudget& at) { return !at.allows(kReturn) && !at.allows(kCall); };
    const std::vector<int32_t> refused = masked(b);
    check(stops(b) && b.allows(kEnd) && std::binary_search(refused.begin(), refused.end(), kReturn) &&
              std::binary_search(refused.begin(), refused.end(), kCall),
          "harmony, the budget spent: right after the close, <|return|> and <|call|> refused, <|end|> the model's" +
              tools);
    check(choose(b, kReturn, kStart) == kStart && stops(b) && feed(b, {kAssistant, kChannel, kFinal}) == 3 &&
              stops(b) && b.allows(kEnd),
          "  the model chooses <|return|>: its next choice in its place; after <|start|>assistant and after final, "
          "still refused" + tools);
    check(feed(b, {kMessage}) == 1 && b.allows(kReturn) && b.allows(kCall) && b.allows(kEnd) &&
              feed(b, {kText, kEnd}) == 2 && b.allows(kReturn) && b.allows(kEnd),
          "  the final message's text: the reply may end there, and after its <|end|>" + tools);
  }
  ThinkingBudget call = cut(true);
  check(feed(call, {kStart, kAssistant, kTo, kFunction}) == 4 && !call.allows(kCall) && !call.allows(kReturn) &&
            feed(call, {kMessage, kText}) == 2 && call.allows(kCall),
        "  a call's header, the recipient in the role: no end before its <|message|>, its <|call|> after it");
  ThinkingBudget again = cut(false);
  check(feed(again, {kEnd, kStart, kAssistant, kChannel, kFinal, kMessage, kText, kReturn}) == 8,
        "  <|end|> right after the close, then a header and the final message: the model's, the reply ending after it");
}

// Every token's verdict at every state reached from the close by up to 3 of a header's pieces and the spellings the
// rule refuses, the rule's mask against asking each token (refused() against allows()), with tools offered and
// without; and from each header reached, one of the ways the vocabulary has to complete a header (the rest of final,
// of commentary and a recipient, of a recipient, a channel) and <|message|> allowed: every header reached can end.
void every_state_reached() {
  const std::vector<int32_t> pieces = {kStart, kAssistant, kChannel, kMessage, kEnd,       kConstrain, kFinal, kFin,
                                       kComment, kC,     kCommentary, kAry,  kTo,        kEq,        kFun,   kFunction,
                                       kEqUser,  kSpace, kLess,       kBar,  kMore,      kA,         kSpaceFinal,
                                       kCapFinal};
  const int32_t kI = kLetters + 1, kO = kLetters + 5, kM = kLetters + 4, kE = kLetters + 6, kR = kLetters + 7,
                kT = kLetters + 8, kY = kLetters + 9;
  const std::vector<int32_t> call = {kTo, kFunction};
  auto then = [](std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
  };
  const std::vector<std::vector<int32_t>> rests = {
      {}, {kFinal}, {kI, kN, kA, kL}, {kN, kA, kL}, {kA, kL}, {kL}, {kChannel, kFinal},
      then({kO, kM, kM, kE, kN, kT, kA, kR, kY}, call), then({kOmment, kAry}, call), then({kAry}, call),
      then({kN, kT, kA, kR, kY}, call), then({kT, kA, kR, kY}, call), then({kA, kR, kY}, call), then({kR, kY}, call),
      then({kY}, call), call, {kFunction}, {kFun, kCtions, kDot, kX}, {kCtions, kDot, kX}, {kDot, kX}, {kX},
      then({kChannel, kCommentary}, call)};
  for (bool calls : {false, true}) {
    std::vector<std::pair<ThinkingBudget, std::vector<int32_t>>> layer = {{cut(calls), {}}};
    long states = 0;
    std::string wrong, stuck;
    for (int depth = 0; depth <= 3; ++depth) {
      std::vector<std::pair<ThinkingBudget, std::vector<int32_t>>> next;
      for (const auto& [b, path] : layer) {
        ++states;
        if (masked(b) != not_allowed(b) && wrong.empty()) wrong = names(path);
        if (std::find(path.begin(), path.end(), kMessage) == path.end()) {  // a header: it can end
          bool ends = false;
          for (size_t k = 0; k < rests.size() && !ends; ++k) {
            ThinkingBudget r = b;
            ends = feed(r, rests[k]) == int(rests[k].size()) && r.allows(kMessage);
          }
          if (!ends && stuck.empty()) stuck = names(path);
        }
        if (depth == 3) continue;
        for (int32_t t : pieces)
          if (b.allows(t)) {
            ThinkingBudget n = b;
            n.take(t, false);
            next.emplace_back(n, then(path, {t}));
          }
      }
      layer = std::move(next);
    }
    check(wrong.empty() && stuck.empty(),
          std::string("harmony, the budget spent") + (calls ? ", tools offered" : ", no tools") + ": " +
              std::to_string(states) + " states reached, at each the mask every token's verdict" +
              (wrong.empty() ? "" : " (not after " + wrong + ")") + ", every header among them able to end" +
              (stuck.empty() ? "" : " (not after " + stuck + ")"));
  }
}

// The budget spent and tools offered, where a commentary recipient is being typed (after the channel, and in the
// role): the rule's mask against asking each token (refused() against allows()).
void a_recipient_typed() {
  const std::vector<std::vector<int32_t>> heads = {
      {kStart, kAssistant, kChannel, kComment, kAry, kTo, kEq},
      {kStart, kAssistant, kChannel, kComment, kAry, kTo, kEq, kFun},
      {kStart, kAssistant, kChannel, kComment, kAry, kTo, kEq, kFun, kCtions},
      {kStart, kAssistant, kChannel, kComment, kAry, kTo, kEq, kFun, kCtions, kDot},
      {kStart, kAssistant, kTo, kEq},
      {kStart, kAssistant, kTo, kEq, kFun}};
  for (const auto& h : heads) {
    ThinkingBudget b = cut(true);
    const int fed = feed(b, h);  // first: MSVC builds a call's arguments right to left
    check(fed == int(h.size()) && masked(b) == not_allowed(b),
          "  tools offered, after " + names(h) + ": the mask every token's verdict");
  }
}

void a_reopened_analysis_refused() {
  // The budget spent: analysis as a header's channel is refused wherever the reply writes one, in any of its
  // spellings' first pieces (a word followed by a space too), the header's role and recipient whatever they are, and
  // the model's next choice comes in its place.  The word in a message's text is no channel.
  for (bool calls : {false, true}) {
    const std::string tools = calls ? " (tools offered)" : " (no tools)";
    ThinkingBudget b = cut(calls);
    check(b.closed_early() && b.spent() == 2 && b.forced() == -1 && !b.imposed() && feed(b, {kStart, kAssistant}) == 2,
          "harmony, budget 2: the analysis cut, <|end|> the budget's" + tools);
    check(feed(b, {kChannel}) == 1 && !b.allows(kAnalysis) && !b.allows(kAnal) && !b.allows(kAn) && !b.allows(kA) &&
              !b.allows(kAnalysisSpace) && !b.allows(kYsis) && !b.allows(kText) && b.allows(kFinal) && b.allows(kFin),
          "  the next header's channel: analysis refused, as one token, followed by a space, or begun in pieces "
          "(anal, then ysis), as any word but final's beginnings" + tools);
    check(choose(b, kAnal, kFinal) == kFinal && b.spent() == 2,
          "  the model chooses anal: refused, its next choice, final, in its place, nothing counted");
    check(feed(b, {kMessage, kText, kAnalysis, kLess, kChannel, kAnalysis, kMessage, kText, kEnd}) == 9,
          "  the final message's text is free: analysis, <, even <|channel|>analysis<|message|> in it");
    check(feed(b, {kStart, kAssistant, kTo, kFunction, kChannel}) == 5 && !b.allows(kAnalysis),
          "  a later header, a recipient in its role: analysis refused there too");
  }
}

void commentary_with_no_tools() {
  // No tools offered: a commentary message could only be text, the cut thinking going on as the reply's answer; its
  // channel is refused as analysis is, in each of its spellings' first pieces, and of the headers only final's may end.
  ThinkingBudget b = cut(false);
  feed(b, {kStart, kAssistant, kChannel});
  check(!b.allows(kComment) && !b.allows(kC) && !b.allows(kCommentary) && b.allows(kFinal) && !b.allows(kOmment) &&
            !b.allows(kUser),
        "harmony, no tools, the budget spent: commentary refused at the channel (comment, c, commentary), final "
        "allowed");
  check(choose(b, kComment, kFinal) == kFinal && feed(b, {kMessage, kText, kCall}) == 3,
        "  the model chooses comment: final in its place, then its answer");
  for (const auto& head : std::vector<std::vector<int32_t>>{{kStart, kAssistant},
                                                            {kStart, kAssistant, kTo, kFunction},
                                                            {kStart, kAssistant, kChannel, kFinal, kLyLess}}) {
    ThinkingBudget h = cut(false);
    const bool spelled = head.back() == kLyLess;  // "finally<": the < the end of a channel that is no longer final
    const int fed = feed(h, spelled ? std::vector<int32_t>(head.begin(), head.end() - 1) : head);
    check(fed == int(head.size()) - (spelled ? 1 : 0) && !h.allows(spelled ? kLyLess : kMessage),
          "  " + names(head) + ": " + (spelled ? "refused at ly<, which would make the channel finally" :
                                       "no final channel, no tools: refused at its end"));
  }
  ThinkingBudget role = cut(false);
  check(feed(role, {kStart, kAssistant, kTo, kFunction, kChannel, kFinal, kMessage, kText}) == 8,
        "  a recipient in the role and the final channel: final's message, no call (no tools), the model's to write");
  ThinkingBudget before(kAnalysisHeader, kEndOnly, harmony(false), 3, false, kPrompt, kStops);
  check(feed(before, join({kFirstAnalysis, {kText, kText, kEnd},
                           {kStart, kAssistant, kChannel, kComment, kAry, kMessage, kText, kEnd}})) == 14,
        "  while the budget lasts, a commentary message is the model's to write");
}

void control_tokens_spelled() {
  // The parser reads the reply's text: a control token spelled in ordinary tokens (<, |, channel, |, >) is that
  // token to it, and to the budget's rule.  In a header that may not end, its < is refused (it begins to spell
  // <|message|>); in one that may end (a call, the recipient in the role) it is the model's, and a spelled
  // <|channel|> is the header's channel's marker: analysis refused after it.  A final header ends at a spelled
  // <|message|>, its body is free, and a spelled <|end|> ends that message: the next header is held again.
  ThinkingBudget open = cut(true);
  feed(open, {kStart, kAssistant});
  check(!open.allows(kLess) && !open.allows(kSpaceLess) && open.allows(kBar) && open.allows(kMore),
        "harmony, the budget spent: in a header that may not end, the < that would begin a spelled control token "
        "refused");
  ThinkingBudget call = cut(true);
  check(feed(call, {kStart, kAssistant, kTo, kFunction, kLess, kBar, kChannelWord, kBar, kMore}) == 9 &&
            !call.allows(kAnalysis) && !call.allows(kA) && call.allows(kComment),
        "  a call, its recipient in the role, then <|channel|> spelled: analysis refused after it, commentary the "
        "model's");
  ThinkingBudget answer = cut(false);
  check(feed(answer, {kStart, kAssistant, kChannel, kFinal, kLess, kBar, kMessageWord, kBar, kMore, kAnalysis, kText,
                      kLess, kBar, kEndWord, kBar, kMore, kStart, kAssistant, kChannel}) == 19 &&
            !answer.allows(kAnalysis) && !answer.allows(kComment) && answer.allows(kFinal),
        "  final, then <|message|> spelled: its body free; <|end|> spelled ends it, and the next header's channel is "
        "held");
}

void the_model_closes_harmony_analysis() {
  // Analysis, then a tool call on commentary: the call is not thinking, and nothing is forced inside it.
  ThinkingBudget b(kAnalysisHeader, kEndOnly, harmony(true), 3, false, kPrompt, kStops);
  const std::vector<int32_t> call = join({kFirstAnalysis, {kText, kText, kEnd}, kCommentaryCall});
  const int fed = feed(b, call);  // first: MSVC builds a call's arguments right to left
  check(fed == int(call.size()) && b.spent() == 2 && !b.closed_early() && b.forced() == -1,
        "harmony: analysis of 2 tokens then a tool call: the call free, uncounted (" + std::to_string(b.spent()) + ")");
  // While the budget lasts a second analysis message is the model's to write: counted on from the first's, and the
  // budget closes it; a third is refused at its channel.
  check(feed(b, join({kAnalysisHeader, {kText}})) == 6 && b.forced() == kEnd,
        "  a second analysis message: the budget spent across both, <|end|> the one token");
  check(reply(b, {kText}) == kEndOnly && b.closed_early() && feed(b, {kStart, kAssistant, kChannel}) == 3 &&
            !b.allows(kAnalysis),
        "  the model thinks on: <|end|> in its place; a third analysis message refused at its channel");
}

void the_model_closes_harmony_analysis_as_the_budget_ends() {
  // gpt-oss asked for the weather: its analysis exactly as long as the budget, its own <|end|>, then the call.  The
  // budget is spent all the same: the rule holds from that <|end|> on (the call is one it allows).
  for (bool inside : {false, true}) {
    ThinkingBudget b(kAnalysisHeader, kEndOnly, harmony(true), 2, inside, kPrompt, kStops);
    const std::vector<int32_t> call =
        join({inside ? std::vector<int32_t>() : kFirstAnalysis, {kText, kText, kEnd}, kCommentaryCall});
    const int fed = feed(b, call);  // first: MSVC builds a call's arguments right to left
    check(fed == int(call.size()) && b.spent() == 2 && !b.closed_early() && b.forced() == -1,
          std::string("harmony, ") + (inside ? "the prompt inside the analysis" : "gpt-oss's generation prompt") +
              ": analysis as long as the budget, the model's own <|end|>, then its tool call, all its own (" +
              std::to_string(fed) + " of " + std::to_string(call.size()) + " tokens)");
    check(feed(b, {kStart, kAssistant, kChannel}) == 3 && !b.allows(kAnalysis) && feed(b, {kComment, kAry}) == 2 &&
              !b.allows(kMessage),
          "  then another message: analysis refused at its channel, and a commentary header's end, the budget spent");
  }
}

void harmony_recipients() {
  // A message with a recipient is no thinking, on the analysis channel too: in its channel (built-in tools) or in its
  // role.  While the budget lasts nothing is counted or written in it; once it is spent its channel is refused as any
  // analysis message's is.
  ThinkingBudget b(kAnalysisHeader, kEndOnly, harmony(true), 3, false, kPrompt, kStops);
  check(feed(b, join({kFirstAnalysis, {kText, kText, kEnd}})) == 6 && b.spent() == 2 && b.forced() == -1,
        "harmony: analysis of 2 tokens of a budget of 3, closed by the model");
  const std::vector<int32_t> in_role = {kStart, kAssistant, kTo, kFunction, kChannel, kAnalysis, kMessage,
                                        kText, kText, kText, kCall},
                             in_channel = {kStart, kAssistant, kChannel, kAnalysis, kTo, kFunction, kMessage,
                                           kText, kText, kText, kCall};
  const int role = feed(b, in_role);
  const int channel = feed(b, in_channel);
  check(role == int(in_role.size()) && channel == int(in_channel.size()) && b.spent() == 2 && b.forced() == -1,
        "  then calls on analysis, the recipient in the role and in the channel: free, uncounted (" +
            std::to_string(role) + ", " + std::to_string(channel) + " tokens)");
  for (const auto* header : {&in_role, &in_channel}) {
    ThinkingBudget spent(kAnalysisHeader, kEndOnly, harmony(true), 2, false, kPrompt, kStops);
    const int fed = feed(spent, join({kFirstAnalysis, {kText, kText, kEnd}, *header}));
    const int channel_at = int(std::find(header->begin(), header->end(), kAnalysis) - header->begin());
    check(fed == 6 + channel_at && !spent.allows(kAnalysis),
          std::string("  the budget spent: a call on analysis, the recipient in its ") +
              (header == &in_role ? "role" : "channel") + ", refused at its channel (" + std::to_string(fed) +
              " tokens)");
  }
  // Only a generation prompt that ends at the header's start begins it: a reply's bare channel and message are none.
  ThinkingBudget none(kAnalysisHeader, kEndOnly, harmony(true), 2, false, {kStart, kUser, kMessage, kText, kEnd},
                      kStops);
  check(feed(none, join({kFirstAnalysis, {kText, kText, kText}})) == 6 && none.spent() == 0,
        "  a prompt that does not end at <|start|>assistant: the reply's <|channel|>analysis<|message|> opens nothing");
  ThinkingBudget start(kAnalysisHeader, kEndOnly, harmony(true), 2, false, {kText, kEnd, kStart}, kStops);
  check(feed(start, {kAssistant, kChannel, kAnalysis, kMessage, kText, kText}) == 6 && start.forced() == kEnd,
        "  one that ends at <|start|>: the reply's assistant<|channel|>analysis<|message|> opens a section");
}

void the_rule_as_the_tokenizer_has_it() {
  // The vocabulary as the rule's mask reads it (Refusals): every token with text, by its text's first byte; and of
  // them those the rule may refuse where it holds tokens free, the ones whose text holds a piece of a control token
  // (<, |, >) or the = of to=, with tools offered and without.
  std::vector<int32_t> pieces = {kStart, kChannel, kMessage, kEnd, kCall, kConstrain, kReturn, kLess, kBar, kMore,
                                 kSpaceLess, kLyLess, kFunction, kEqUser, kEq};
  std::sort(pieces.begin(), pieces.end());
  for (bool calls : {false, true}) {
    const auto r = harmony(calls);
    std::vector<int32_t> asked = r->asked, tokens = r->tokens;
    std::sort(asked.begin(), asked.end());
    std::sort(tokens.begin(), tokens.end());
    bool by_byte = r->first[256] == r->tokens.size() && r->first_asked[256] == r->asked.size();
    for (size_t b = 0; b < 256; ++b) {
      for (uint32_t i = r->first[b]; i < r->first[b + 1]; ++i)
        by_byte = by_byte && static_cast<unsigned char>(text_of(r->tokens[i])[0]) == b;
      for (uint32_t i = r->first_asked[b]; i < r->first_asked[b + 1]; ++i)
        by_byte = by_byte && static_cast<unsigned char>(text_of(r->asked[i])[0]) == b;
    }
    check(asked == pieces && tokens == all_but({}) && by_byte,
          std::string("harmony's rule ") + (calls ? "(tools)" : "(no tools)") + " asked one by one where it holds "
          "tokens free about these alone: " + names(asked) + "; every token with text indexed by its first byte");
  }
}

void a_close_of_one_token() {
  // A close of one token (harmony's <|end|>), the budget spent by the one token thought: only the close may come, the
  // model's choice first; what follows it is the model's either way.
  ThinkingBudget spent({kOpen}, {kClose1}, harmony(true), 1, true, {}, {});
  check(feed(spent, {kText}) == 1 && spent.forced() == kClose1 && !spent.imposed(),
        "a close of one token, the budget spent: the close next, the model's choice first");
  ThinkingBudget own({kOpen}, {kClose1}, harmony(true), 1, true, {}, {});
  check(feed(own, {kText, kClose1, kText, kText}) == 4 && !own.closed_early() && own.spent() == 1,
        "  the model writes it: its own, the tokens after it the model's");
  ThinkingBudget forced({kOpen}, {kClose1}, harmony(true), 1, true, {}, {});
  check(reply(forced, {kText, kText, kText}) == std::vector<int32_t>({kText, kClose1, kText}) &&
            forced.closed_early() && !forced.imposed() && forced.spent() == 1,
        "  the model chooses another: the close in its place, the budget's, then the model's own token");
}

void no_budget() {
  ThinkingBudget none;
  check(!none.active() && none.allows(kText) && none.forced() == -1 && !none.refusing() && !none.imposed(),
        "no budget: inactive, any token");
  ThinkingBudget no_marker({kOpen}, {}, {}, 3, true, {}, {});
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
  a_cut_analysis_then_a_call();
  what_may_follow_a_cut();
  a_channel_word_held_to_final();
  stops_before_the_answer();
  every_state_reached();
  a_recipient_typed();
  a_reopened_analysis_refused();
  commentary_with_no_tools();
  control_tokens_spelled();
  the_model_closes_harmony_analysis();
  the_model_closes_harmony_analysis_as_the_budget_ends();
  harmony_recipients();
  the_rule_as_the_tokenizer_has_it();
  a_close_of_one_token();
  no_budget();
  return flyx::test::finish("thinking_budget_test");
}
