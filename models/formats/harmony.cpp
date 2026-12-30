// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/formats/harmony.h"

#include <algorithm>
#include <array>
#include <utility>

#include "models/formats/message_parser.h"
#include "models/formats/parse_util.h"

namespace flyx::models::formats {
namespace {

using interfaces::ojson;

constexpr std::string_view kStart = "<|start|>", kChannel = "<|channel|>", kMessage = "<|message|>",
                           kEnd = "<|end|>", kReturn = "<|return|>", kCall = "<|call|>", kConstrain = "<|constrain|>";
constexpr std::array kEnds = {kEnd, kReturn, kCall};
constexpr std::array kControl = {kStart, kChannel, kConstrain, kEnd, kReturn, kCall};
constexpr MessageTokens kTokens = {kMessage, kEnds, kStart, kControl};
constexpr std::string_view kFunctions = "functions.", kTo = "to=", kFinal = "final", kCommentary = "commentary";
// An analysis message's header, from its <|start|>: a message with a recipient, in its role
// (<|start|>assistant to=functions.NAME<|channel|>analysis<|message|>) or its channel, has another.
constexpr std::string_view kAnalysisHeader = "<|start|>assistant<|channel|>analysis<|message|>";

// The word of a header after its first `key`, up to a space or a control token: where `key` is (npos: not in the
// header) and where the word stops (npos: at the header's end, so that more text may lengthen it).
struct Word {
  size_t at = std::string_view::npos, end = std::string_view::npos;
  std::string_view text;
  bool found() const { return at != std::string_view::npos; }
  bool open() const { return found() && end == std::string_view::npos; }
};

Word word_after(std::string_view header, std::string_view key) {
  Word w;
  w.at = header.find(key);
  if (!w.found()) return w;
  const size_t from = w.at + key.size();
  w.end = header.find_first_of(" <", from);
  w.text = header.substr(from, w.open() ? std::string_view::npos : w.end - from);
  return w;
}

// A message's header (its text before <|message|>) as the parser reads it, and as a spent thinking budget judges it:
// its channel, the word after its first <|channel|>; and, where the request offers tools, the tool it calls, whatever
// its channel and content type: a recipient functions.NAME (the word after its first "to="), in its role or after its
// channel.  Its words are the header's text.
struct Header {
  Word channel, to;
  bool call = false;
  std::string_view tool;  // call: NAME
};

Header read_header(std::string_view header, bool tools) {
  Header h;
  h.channel = word_after(header, kChannel);
  h.to = word_after(header, kTo);
  h.call = tools && h.to.text.starts_with(kFunctions);
  if (h.call) h.tool = h.to.text.substr(kFunctions.size());
  return h;
}

// Where the part of `text` not yet ended begins, as the parser reads it: `text` a message's header and what follows
// it, or (body) a message's body from its header's <|message|> on; the part left a header without its <|message|>,
// or a body from its <|message|>.  Each header that ends in `text` is given to ended(), which stops the reading
// (npos) where it says false; `last_end` is where the last message that ended in `text` ended, at its end token (npos:
// none ended).
template <class Ended>
size_t unended(std::string_view text, bool body, size_t* last_end, Ended&& ended) {
  for (size_t at = 0;; body = false) {
    if (!body) {
      const size_t m = text.find(kMessage, at);
      if (m == std::string_view::npos) return at;
      if (!ended(text.substr(at, m - at))) return std::string_view::npos;
      at = m;
    }
    size_t end = std::string_view::npos, len = 0;
    for (std::string_view t : kEnds)
      if (const size_t p = text.find(t, at + kMessage.size()); p < end) end = p, len = t.size();
    if (end == std::string_view::npos) return at;
    *last_end = end;
    at = end + len;
  }
}

class HarmonyParser final : public MessageParser {
 public:
  HarmonyParser(bool in_reasoning, const std::vector<ojson>* tools)
      : MessageParser(kTokens, in_reasoning), tools_(tools && !tools->empty()) {}

 private:
  Mode read_header(std::string_view text) override {
    const Header h = formats::read_header(text, tools_);
    if (h.call) return tool_ = h.tool, kTool;
    return h.channel.text == "analysis" ? kReasoning : kText;
  }
  // A message to functions.NAME: its arguments the body's JSON object.
  bool read_call(const std::string& body, interfaces::ToolCall* call) override {
    ojson args = interfaces::parse_json(body);
    if (!args.is_object()) return false;
    call->name = tool_;
    call->arguments = std::move(args);
    return true;
  }

  bool tools_;  // the request offers tools
  std::string tool_;
};

// What a spent thinking budget refuses (harmony_spent_budget), so that the reply goes on only as its final message or
// a tool call, on the reply's text as the parser reads it (read_header), control tokens spelled in ordinary tokens as
// much as written as themselves.  `after` holds what the rule reads of the reply's text since the section closed
// (follow()): the body being written, from its header's <|message|> on, cut to the last bytes an end token may begin
// with; or the header being written, cut to what read_header reads of it, after the <|message|> and the end token of
// the message before it where one has ended since the close (a header itself never begins with <|message|>).
class Spent final : public interfaces::SpentBudget {
 public:
  explicit Spent(bool calls) : calls_(calls) {}

  Hold holds(std::string_view after, std::string_view beginning) const override {
    const Read r = read(after, beginning);
    if (r.refused) return Hold::kAll;
    if (r.body()) return Hold::kFree;
    const Header h = read_header(r.part(), calls_);
    if (!live(h)) return Hold::kAll;
    return word_held(h) ? Hold::kAsk : Hold::kFree;
  }

  bool may_refuse(std::string_view token) const override {
    // A piece of a control token (<, |, >) or the = of to=: what may end or begin a header, its channel or its
    // recipient, or end a body.  Where no word is held, other text changes none of that.
    return token.find_first_of("<|>=") != std::string_view::npos;
  }

  bool refuses(std::string_view after, std::string_view token) const override {
    const Read r = read(after, token);
    if (r.refused) return true;
    if (r.body()) return false;  // a message's text is free
    const std::string_view header = r.part();
    if (!live(read_header(header, calls_))) return true;
    // A header ending with <|message|>'s beginning spelled: what comes before it must be a header that may end.
    for (size_t k = std::min(header.size(), kMessage.size() - 1); k > 0; --k)
      if (header.ends_with(kMessage.substr(0, k))) return !may_end(header.substr(0, header.size() - k));
    return false;
  }

  // The reply may end once its first message since the close has begun: `after` a body, or a header after one.
  bool may_stop(std::string_view after) const override { return after.starts_with(kMessage); }

  void follow(std::string* after, std::string_view token) const override {
    std::string text = *after;
    text.append(token);
    size_t ended = std::string_view::npos;
    const size_t rest = unended(text, after->starts_with(kMessage), &ended, [](std::string_view) { return true; });
    const std::string_view part = std::string_view(text).substr(rest);
    if (part.starts_with(kMessage)) {  // a body: its <|message|> and its last bytes
      const std::string_view body = part.substr(kMessage.size());
      *after = std::string(kMessage).append(body.substr(body.size() - std::min(body.size(), kEndBegun)));
    } else if (ended != std::string_view::npos) {  // a header after a message's end: <|message|>, the end, the header
      *after = std::string(kMessage).append(std::string_view(text).substr(ended, rest - ended)).append(cut(part));
    } else {
      *after = cut(part);
    }
  }

 private:
  static constexpr size_t kEndBegun = kReturn.size() - 1;  // the most of an end token a body's last bytes may hold

  // `after` and a token's text, read as the parser reads them: refused where a header ends that may not; else where
  // the part not yet ended begins (a header, or a body).
  struct Read {
    std::string text;
    size_t rest = 0;
    bool refused = false;
    std::string_view part() const { return std::string_view(text).substr(rest); }
    bool body() const { return part().starts_with(kMessage); }
  };
  Read read(std::string_view after, std::string_view token) const {
    Read r;
    r.text.reserve(after.size() + token.size());
    r.text.append(after).append(token);
    size_t ended = std::string_view::npos;
    r.rest = unended(r.text, after.starts_with(kMessage), &ended, [&](std::string_view h) { return may_end(h); });
    r.refused = r.rest == std::string_view::npos;
    return r;
  }

  // Whether a header's channel word as read so far is `name` or may still become it: all of it once the word has
  // ended, its beginning while it is typed.
  static bool fits(const Word& channel, std::string_view name) {
    return channel.open() ? name.starts_with(channel.text) : channel.text == name;
  }

  // Whether a header names a function as its recipient or may still: functions.NAME read, no recipient yet, or one
  // being typed that is still functions.'s beginning.
  static bool may_call(const Header& h) {
    return h.call || !h.to.found() || (h.to.open() && kFunctions.starts_with(h.to.text));
  }

  // Whether a header not yet ended may still end where the parser reads it as the final channel's message or as a
  // call: no channel yet; a channel that is final or may become it; or, where the request offers tools, commentary
  // (or its beginning), its recipient a function or one still to come.
  bool live(const Header& h) const {
    return !h.channel.found() || fits(h.channel, kFinal) || (calls_ && fits(h.channel, kCommentary) && may_call(h));
  }

  // Whether the reply is typing a word the rule holds to a spelling, so that a token of any text may be refused next: a
  // header's channel, or (commentary, tools offered) a recipient not yet a function's.
  bool word_held(const Header& h) const {
    return h.channel.open() || (calls_ && h.channel.text == kCommentary && h.to.open() && !h.call);
  }

  // Whether a header may end (<|message|> right after it): its channel, if it has one, all of final or (tools offered)
  // of commentary, and the parser reading it as the final channel's message or as a call.
  bool may_end(std::string_view header) const {
    const Header h = read_header(header, calls_);
    if (h.channel.found() && h.channel.text != kFinal && !(calls_ && h.channel.text == kCommentary)) return false;
    return h.call || h.channel.text == kFinal;
  }

  // A header cut to what the rule reads of it, read_header reading the cut, with whatever text comes after it, as the
  // header with that text: its first <|channel|> and the beginning of the word after it (a byte longer than
  // commentary, or up to what ends it), its first to= and the beginning of its word (functions.'s length, or up to what
  // ends it), and its last bytes (where <|message|> or a key may be begun, spelled); each stretch left out a space,
  // which no key holds and which ends a word.
  std::string cut(std::string_view header) const {
    std::vector<std::pair<size_t, size_t>> keep;
    const Header h = read_header(header, calls_);
    auto word = [&](const Word& w, size_t key, size_t most) {
      if (w.found()) keep.emplace_back(w.at, std::min(w.open() ? header.size() : w.end + 1, w.at + key + most));
    };
    word(h.channel, kChannel.size(), kCommentary.size() + 1);
    word(h.to, kTo.size(), kFunctions.size());
    keep.emplace_back(header.size() - std::min(header.size(), kMessage.size() - 1), header.size());
    std::sort(keep.begin(), keep.end());
    std::string out;
    size_t at = 0;
    for (const auto& [from, to] : keep) {
      if (from > at) out += ' ';
      if (to > std::max(from, at)) out.append(header.substr(std::max(from, at), to - std::max(from, at)));
      at = std::max(at, to);
    }
    return out;
  }

  bool calls_;
};

}  // namespace

bool is_harmony_template(std::string_view source) {
  return has(source, kChannel) && has(source, kMessage) && has(source, kStart) && has(source, kEnd);
}

bool harmony_opens_reasoning(std::string_view generation_prompt) {
  return opens_message(generation_prompt, kAnalysisHeader, kTokens);
}

std::unique_ptr<interfaces::OutputParser> make_harmony_parser(bool in_reasoning, const std::vector<ojson>* tools) {
  return std::make_unique<HarmonyParser>(in_reasoning, tools);
}

void harmony_thinking_markers(std::string* open, std::string* close) {
  *open = kAnalysisHeader;
  *close = kEnd;
}

const interfaces::SpentBudget* harmony_spent_budget(bool calls) {
  static const Spent kNoCalls(false), kCalls(true);
  return calls ? &kCalls : &kNoCalls;
}

std::vector<std::string> harmony_reply_tokens() {
  return {std::string(kStart), std::string(kChannel), std::string(kMessage), std::string(kEnd),
          std::string(kConstrain)};
}

std::vector<std::string> harmony_stop_tokens() { return {std::string(kReturn), std::string(kCall)}; }

}  // namespace flyx::models::formats
