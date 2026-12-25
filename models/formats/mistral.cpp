// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/formats/mistral.h"

#include <algorithm>

#include "models/formats/buffered_parser.h"
#include "models/formats/parse_util.h"

namespace flyx::models::formats {
namespace {

using interfaces::ojson;
using interfaces::OutputEvent;

constexpr std::string_view kThinkOpen = "[THINK]", kThinkClose = "[/THINK]", kCallMark = "[TOOL_CALLS]",
                           kArgsMark = "[ARGS]";
constexpr const char* kSpaces = " \t\r\n\f\v";

std::string_view trimmed(std::string_view s) {
  const size_t b = s.find_first_not_of(kSpaces);
  if (b == std::string_view::npos) return {};
  return s.substr(b, s.find_last_not_of(kSpaces) + 1 - b);
}

class MistralParser final : public BufferedParser {
 public:
  MistralParser(bool in_reasoning, const std::vector<ojson>* tools)
      : tools_(tools && !tools->empty()), mode_(in_reasoning ? kThought : kText) {}

 private:
  enum Mode { kText, kThought, kName, kArguments };

  // The first mark that ends text or a thought, and which: a call's only where the request has tools (without them,
  // its text is text).
  size_t first_mark(std::string_view s, std::string_view* mark) const {
    size_t at = std::string_view::npos;
    for (std::string_view m : {kThinkOpen, kThinkClose, kCallMark})
      if (const size_t p = s.find(m); p < at && (m != kCallMark || tools_)) at = p, *mark = m;
    return at;
  }
  // How much of s's end could begin a mark: held back until the next text says.
  size_t partial_mark(std::string_view s) const {
    return tools_ ? max_partial_tail(s, {kThinkOpen, kThinkClose, kCallMark})
                  : max_partial_tail(s, {kThinkOpen, kThinkClose});
  }

  // Text and reasoning go out as they come, but newlines are held back: a thought's first and last ones, the answer's
  // first ones and those before a call are the format's, not the reply's.
  void out(std::vector<OutputEvent>* ev, std::string_view s) {
    const bool thought = mode_ == kThought;
    const OutputEvent::Kind kind = thought ? OutputEvent::kReasoning : OutputEvent::kContent;
    bool& started = thought ? thought_started_ : text_started_;
    for (size_t pos = 0; pos < s.size();) {
      size_t end = s.find_first_not_of('\n', pos);
      if (end != pos) {
        end = std::min(end, s.size());
        nl_.append(s.substr(pos, end - pos));
        pos = end;
        continue;
      }
      end = std::min(s.find('\n', pos), s.size());
      if (started) push_text(ev, kind, nl_);
      nl_.clear();
      push_text(ev, kind, s.substr(pos, end - pos));
      started = true;
      pos = end;
    }
  }

  // What looked like a call is none: `raw`, the text it was read from so far, goes out as text (after the newlines
  // held before its mark), and what follows is read as text.
  void not_a_call(std::vector<OutputEvent>* ev, std::string_view raw) {
    mode_ = kText;
    nl_ = std::move(call_nl_);
    call_nl_.clear();
    out(ev, raw);
    value_ = 0;
  }

  // The call's name: up to [ARGS], the spaces around it left out.  A mark before [ARGS], a name with a space inside it
  // or none at all, or the reply's end first: no call.
  bool read_name(std::vector<OutputEvent>* ev, bool final) {
    std::string_view mark;
    const size_t args = buf_.find(kArgsMark), end = std::min(args, first_mark(buf_, &mark));
    const bool ended = end != std::string_view::npos;
    // the name so far: up to [ARGS] or the mark, else all of it but what may begin one
    const size_t held = ended || final ? 0 : max_partial_tail(buf_, {kArgsMark, kThinkOpen, kThinkClose, kCallMark});
    const size_t seen = ended ? end : buf_.size() - held;
    const std::string_view name = trimmed(std::string_view(buf_).substr(0, seen));
    if (name.find_first_of(kSpaces) != std::string_view::npos || (ended ? end != args || name.empty() : final)) {
      not_a_call(ev, kCallMark);
      return true;
    }
    if (!ended) return false;
    name_ = std::string(name);
    head_ = std::string(kCallMark) + buf_.substr(0, args + kArgsMark.size());
    buf_.erase(0, args + kArgsMark.size());
    mode_ = kArguments;
    value_ = 0;
    scan_ = 0;
    depth_ = 0;
    in_string_ = escape_ = false;
    return true;
  }

  // The arguments: the spaces after [ARGS], then one JSON value, read to where it closes (its strings' brackets and
  // escaped quotes are text): an object, or a string that holds one.  Another value, a mark outside its strings, a
  // value nested deeper than interfaces::kMaxJsonDepth or the reply's end first: no call.
  bool read_arguments(std::vector<OutputEvent>* ev, bool final) {
    for (; scan_ < buf_.size(); ++scan_) {
      const char c = buf_[scan_];
      if (in_string_) {
        if (escape_) escape_ = false;
        else if (c == '\\') escape_ = true;
        else if (c == '"') {
          in_string_ = false;
          if (value_ == '"') return end_call(ev, scan_ + 1), true;
        }
        continue;
      }
      if (c == '[') {  // a mark here is none of JSON's: the call ends there, as text
        const std::string_view rest = std::string_view(buf_).substr(scan_);
        bool may_be_mark = false;
        for (std::string_view m : {kCallMark, kArgsMark, kThinkOpen, kThinkClose}) {
          if (rest.starts_with(m)) return not_call_text(ev, scan_), true;
          may_be_mark |= !final && rest.size() < m.size() && m.starts_with(rest);
        }
        if (may_be_mark) return false;
      }
      if (!value_) {
        if (is_ascii_space(c)) continue;
        if (c != '{' && c != '[' && c != '"') return not_call_text(ev, scan_), true;
        value_ = c;
        value_begin_ = scan_;
        if (c == '"') in_string_ = true;
        else depth_ = 1;
        continue;
      }
      if (c == '"') {
        in_string_ = true;
      } else if (c == '{' || c == '[') {
        if (++depth_ > interfaces::kMaxJsonDepth) return not_call_text(ev, scan_ + 1), true;
      } else if (c == '}' || c == ']') {
        if (--depth_ == 0) return end_call(ev, scan_ + 1), true;
      }
    }
    if (final) return not_call_text(ev, buf_.size()), true;
    return false;
  }

  // The call read up to `upto` (of buf_) was none: its text so far goes out as text.
  void not_call_text(std::vector<OutputEvent>* ev, size_t upto) {
    const std::string raw = head_ + buf_.substr(0, upto);
    buf_.erase(0, upto);
    head_.clear();
    not_a_call(ev, raw);
  }

  // The arguments' value closed at `end` (of buf_): the call, if they are an object.
  void end_call(std::vector<OutputEvent>* ev, size_t end) {
    ojson args = interfaces::parse_json(std::string_view(buf_).substr(value_begin_, end - value_begin_));
    if (args.is_string()) args = interfaces::parse_json(args.get<std::string>());
    if (!args.is_object()) return not_call_text(ev, end);
    interfaces::ToolCall tc;
    tc.name = std::move(name_);
    tc.arguments = std::move(args);
    emit_tool_call(ev, std::move(tc));
    ++n_calls_;
    buf_.erase(0, end);
    head_.clear();
    call_nl_.clear();
    value_ = 0;
    mode_ = kText;
    after_call_ = true;
  }

  void run(std::vector<OutputEvent>* ev, bool final) override {
    for (;;) {
      if (mode_ == kName) {
        if (!read_name(ev, final)) return;
        continue;
      }
      if (mode_ == kArguments) {
        if (!read_arguments(ev, final)) return;
        continue;
      }
      if (after_call_) {  // the spaces after a call's arguments are the format's
        const size_t text = buf_.find_first_not_of(kSpaces);
        buf_.erase(0, std::min(text, buf_.size()));
        if (buf_.empty()) return;
        after_call_ = false;
      }
      // text or a thought: the first mark
      std::string_view mark;
      const size_t at = first_mark(buf_, &mark);
      if (at == std::string_view::npos) {
        const size_t keep = final ? 0 : partial_mark(buf_);
        out(ev, std::string_view(buf_).substr(0, buf_.size() - keep));
        buf_.erase(0, buf_.size() - keep);
        return;
      }
      out(ev, std::string_view(buf_).substr(0, at));
      buf_.erase(0, at + mark.size());
      if (mark == kThinkOpen) {  // a thought (in one already: a doubled mark, dropped)
        if (mode_ == kText) {
          nl_.clear();
          mode_ = kThought;
          thought_started_ = false;
        }
      } else if (mark == kThinkClose) {  // the thought's end (in text: a stray mark, dropped)
        nl_.clear();
        mode_ = kText;
      } else {  // a call, from text or from a thought it ends; the text's newlines before it kept should it be none
        call_nl_ = mode_ == kText ? std::move(nl_) : std::string();
        nl_.clear();
        mode_ = kName;
      }
    }
  }

  bool tools_;
  Mode mode_;
  std::string nl_, call_nl_;
  bool text_started_ = false, thought_started_ = false;
  bool after_call_ = false;
  // The call being read: its name, its text up to [ARGS] (head_), and the scan of its arguments' value in buf_:
  // value_ is its first character ('{', '[' or '"'; 0 before it), depth_ the brackets open, in_string_ and escape_
  // where a string's text is.
  std::string name_, head_;
  char value_ = 0;
  size_t value_begin_ = 0, scan_ = 0;
  int depth_ = 0;
  bool in_string_ = false, escape_ = false;
};

}  // namespace

const TagSyntax kMistralSyntax = [] {
  // A call's arguments end where their value closes: no end mark, and nothing between two calls.
  static const CallSyntax calls = {"[TOOL_CALLS]", "[ARGS]", "", "[TOOL_CALLS]", "json"};
  TagSyntax t;
  t.thinking = true;
  t.written = &calls;
  t.think_open = "[THINK]";
  t.think_close = "[/THINK]";
  t.think_after = "";  // nothing after a thought's end
  return t;
}();

bool is_mistral_template(std::string_view source) {
  for (std::string_view mark : {kCallMark, kArgsMark, kThinkOpen, kThinkClose, std::string_view("[SYSTEM_PROMPT]"),
                                std::string_view("[MODEL_SETTINGS]")})
    if (!has(source, mark)) return false;
  return !has(source, "[CALL_ID]");
}

std::unique_ptr<interfaces::OutputParser> make_mistral_parser(bool in_reasoning, const std::vector<ojson>* tools) {
  return std::make_unique<MistralParser>(in_reasoning, tools);
}

std::vector<std::string> mistral_reply_tokens() {
  std::vector<std::string> marks;
  for (std::string_view mark : {kThinkOpen, kThinkClose, kCallMark, kArgsMark}) marks.emplace_back(mark);
  return marks;
}

}  // namespace flyx::models::formats
