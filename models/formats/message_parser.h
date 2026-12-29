// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The replies that are a row of messages, each a header, <|message|>, a body and an end token (Harmony's and Muse
// Glimmer's): reading them is the same but for the tokens, what a header says and how a tool is called.
#pragma once

#include <algorithm>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "models/formats/buffered_parser.h"
#include "models/formats/parse_util.h"

namespace flyx::models::formats {

struct MessageTokens {
  std::string_view message;                // between a header and its body
  std::span<const std::string_view> ends;  // what ends a body
  std::string_view start;                  // a message's first; where it ends the body before, the next header has it
  std::span<const std::string_view> all;   // every control token: a reply with no message is text without them
};

// Whether a prompt ends inside the body of a message with this header (from its <|start|> to its <|message|>).
inline bool opens_message(std::string_view prompt, std::string_view header, const MessageTokens& t) {
  const size_t open = prompt.rfind(header);
  if (open == std::string_view::npos) return false;
  const std::string_view body = prompt.substr(open + header.size());
  return std::none_of(t.ends.begin(), t.ends.end(), [&](std::string_view e) { return has(body, e); });
}

class MessageParser : public BufferedParser {
 protected:
  enum Mode { kHeader, kReasoning, kText, kTool };

  // The prompt ends in the reply's first header, or (in_reasoning) inside a message of reasoning: its body.
  MessageParser(const MessageTokens& tokens, bool in_reasoning)
      : tokens_(tokens), mode_(in_reasoning ? kReasoning : kHeader), messages_(in_reasoning ? 1 : 0) {}

  // What the message under `header` is.
  virtual Mode read_header(std::string_view header) = 0;
  // The call of a message to a tool; false: its body calls none, and is the reply's text.
  virtual bool read_call(const std::string& body, interfaces::ToolCall* call) = 0;

 private:
  using Events = std::vector<interfaces::OutputEvent>;

  void body(Events* ev, std::string_view s) {
    using interfaces::OutputEvent;
    if (mode_ == kTool) call_.append(s);
    else push_text(ev, mode_ == kReasoning ? OutputEvent::kReasoning : OutputEvent::kContent, s);
  }

  void end_call(Events* ev) {
    interfaces::ToolCall tc;
    if (read_call(call_, &tc)) {
      emit_tool_call(ev, std::move(tc));
      ++n_calls_;
    } else {
      push_text(ev, interfaces::OutputEvent::kContent, call_);
    }
    call_.clear();
  }

  void run(Events* ev, bool final) override {
    for (;;) {
      if (mode_ == kHeader) {
        const size_t m = buf_.find(tokens_.message);
        if (m == std::string::npos) {
          if (final) {  // never a message: a reply not in this format, as text; after one, a header cut short, left out
            std::string text = messages_ > 0 ? std::string() : std::move(buf_);
            for (std::string_view t : tokens_.all)
              for (size_t at; (at = text.find(t)) != std::string::npos;) text.erase(at, t.size());
            push_text(ev, interfaces::OutputEvent::kContent, text);
            buf_.clear();
          }
          return;
        }
        ++messages_;
        mode_ = read_header(std::string_view(buf_).substr(0, m));
        buf_.erase(0, m + tokens_.message.size());
        continue;
      }
      size_t at = std::string::npos, len = 0;
      for (std::string_view t : tokens_.ends)
        if (const size_t p = buf_.find(t); p < at) at = p, len = t == tokens_.start ? 0 : t.size();
      if (at != std::string::npos) {
        body(ev, std::string_view(buf_).substr(0, at));
        buf_.erase(0, at + len);
        if (mode_ == kTool) end_call(ev);
        mode_ = kHeader;
        continue;
      }
      size_t keep = 0;  // what may be the beginning of an end token: held back until the next text says
      if (!final)
        for (std::string_view t : tokens_.ends) keep = std::max(keep, partial_tail(buf_, t));
      body(ev, std::string_view(buf_).substr(0, buf_.size() - keep));
      buf_.erase(0, buf_.size() - keep);
      if (final && mode_ == kTool) end_call(ev);
      return;
    }
  }

  const MessageTokens& tokens_;
  std::string call_;  // a message's to a tool, so far
  Mode mode_;
  int messages_;  // messages begun (their headers read, or the prompt's)
};

}  // namespace flyx::models::formats
