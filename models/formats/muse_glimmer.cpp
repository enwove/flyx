// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/formats/muse_glimmer.h"

#include <algorithm>
#include <array>

#include "models/formats/calls.h"
#include "models/formats/parse_util.h"

namespace flyx::models::formats {
namespace {

using interfaces::ojson;
using interfaces::OutputEvent;

constexpr std::string_view kStart = "<|start|>", kMessage = "<|message|>", kEom = "<|eom|>", kEot = "<|eot|>",
                           kTo = "to=", kCalls = "<atem:function_calls>";
// A message to self's header, from its <|start|>.
constexpr std::string_view kSelfHeader = "<|start|>assistant to=self<|message|>";
// What ends a message's body: its end tokens, or the next message's <|start|> where the reply left the end out (the
// template writes no <|start|> in a body: its "<|" in a client's text is "< |").
constexpr std::array kBodyEnds = {kEom, kEot, kStart};

// A header's recipient: the word after its "to=", up to a space or a control token ("": none named).
std::string_view recipient(std::string_view header) {
  const size_t at = header.find(kTo);
  if (at == std::string_view::npos) return {};
  const size_t from = at + kTo.size();
  const size_t end = header.find_first_of(" \t\r\n<", from);
  return header.substr(from, end == std::string_view::npos ? std::string_view::npos : end - from);
}

class MuseGlimmerParser final : public interfaces::OutputParser {
 public:
  MuseGlimmerParser(bool in_reasoning, const std::vector<ojson>* tools)
      : tools_(tools && !tools->empty() ? tools : nullptr),
        mode_(in_reasoning ? kReasoning : kHeader),
        messages_(in_reasoning ? 1 : 0) {}

  std::vector<OutputEvent> feed(std::string_view text) override {
    std::vector<OutputEvent> ev;
    buf_.append(text);
    run(&ev, false);
    return ev;
  }

  std::vector<OutputEvent> finish() override {
    std::vector<OutputEvent> ev;
    run(&ev, true);
    return ev;
  }

  int tool_calls() const override { return n_calls_; }

 private:
  enum Mode { kHeader, kReasoning, kText, kTool };

  void body(std::vector<OutputEvent>* ev, std::string_view s) {
    if (mode_ == kTool) call_.append(s);
    else push_text(ev, mode_ == kReasoning ? OutputEvent::kReasoning : OutputEvent::kContent, s);
  }

  // A message to a tool ended: its atem block the call (else the body as text).
  void end_call(std::vector<OutputEvent>* ev) {
    interfaces::ToolCall tc;
    if (has(call_, kCalls) && read_atem_call(call_, tools_, &tc)) {
      emit_tool_call(ev, std::move(tc));
      ++n_calls_;
    } else {
      push_text(ev, OutputEvent::kContent, call_);
    }
    call_.clear();
  }

  void run(std::vector<OutputEvent>* ev, bool final) {
    for (;;) {
      if (mode_ == kHeader) {
        const size_t m = buf_.find(kMessage);
        if (m == std::string::npos) {
          if (final) {  // never a message: a reply not in this format, as text (its control tokens left out); after
                        // one, a header the reply was cut short in, left out
            std::string text = messages_ > 0 ? std::string() : buf_;
            for (std::string_view t : {kStart, kMessage, kEom, kEot})
              for (size_t at; (at = text.find(t)) != std::string::npos;) text.erase(at, t.size());
            push_text(ev, OutputEvent::kContent, text);
            buf_.clear();
          }
          return;
        }
        const std::string_view to = recipient(std::string_view(buf_).substr(0, m));
        ++messages_;
        if (to == "self") {
          mode_ = kReasoning;
        } else if (to.empty() || to == "commentary" || to == "user" || !tools_) {
          mode_ = kText;
        } else {
          mode_ = kTool;
        }
        buf_.erase(0, m + kMessage.size());
        continue;
      }
      size_t at = std::string::npos, len = 0;
      for (std::string_view t : kBodyEnds)
        if (const size_t p = buf_.find(t); p < at) at = p, len = t == kStart ? 0 : t.size();
      if (at != std::string::npos) {
        body(ev, std::string_view(buf_).substr(0, at));
        buf_.erase(0, at + len);
        if (mode_ == kTool) end_call(ev);
        mode_ = kHeader;
        continue;
      }
      const size_t keep = final ? 0 : max_partial_tail(buf_, {kEom, kEot, kStart});
      body(ev, std::string_view(buf_).substr(0, buf_.size() - keep));
      buf_.erase(0, buf_.size() - keep);
      if (final && mode_ == kTool) end_call(ev);
      return;
    }
  }

  const std::vector<ojson>* tools_;  // null: the request offers none, a message to a tool is text
  std::string buf_, call_;
  // The generation prompt ends "<|start|>assistant": the reply's first message's header; or inside a message to
  // self: its body.
  Mode mode_;
  int n_calls_ = 0;
  int messages_;  // messages begun (their headers read, or the prompt's)
};

}  // namespace

bool is_muse_glimmer_template(std::string_view source) {
  return has(source, kStart) && has(source, kMessage) && has(source, kEom) && has(source, kEot) &&
         has(source, "assistant to=") && has(source, kCalls);
}

bool muse_glimmer_opens_reasoning(std::string_view generation_prompt) {
  const size_t open = generation_prompt.rfind(kSelfHeader);
  if (open == std::string_view::npos) return false;
  const std::string_view body = generation_prompt.substr(open + kSelfHeader.size());
  return std::none_of(kBodyEnds.begin(), kBodyEnds.end(), [&](std::string_view t) { return has(body, t); });
}

std::unique_ptr<interfaces::OutputParser> make_muse_glimmer_parser(bool in_reasoning,
                                                                   const std::vector<ojson>* tools) {
  return std::make_unique<MuseGlimmerParser>(in_reasoning, tools);
}

void muse_glimmer_thinking_markers(std::string* open, std::string* close) {
  *open = kSelfHeader;
  *close = kEom;
}

std::vector<std::string> muse_glimmer_reply_tokens() {
  return {std::string(kStart), std::string(kMessage), std::string(kEom)};
}

}  // namespace flyx::models::formats
