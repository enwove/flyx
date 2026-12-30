// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/formats/muse_glimmer.h"

#include <algorithm>
#include <array>

#include "models/formats/calls.h"
#include "models/formats/message_parser.h"
#include "models/formats/parse_util.h"

namespace flyx::models::formats {
namespace {

using interfaces::ojson;

constexpr std::string_view kStart = "<|start|>", kMessage = "<|message|>", kEom = "<|eom|>", kEot = "<|eot|>",
                           kTo = "to=", kCalls = "<atem:function_calls>";
// A message to self's header, from its <|start|>.
constexpr std::string_view kSelfHeader = "<|start|>assistant to=self<|message|>";
// What ends a message's body: its end tokens, or the next message's <|start|> where the reply left the end out (the
// template writes no <|start|> in a body: its "<|" in a client's text is "< |").
constexpr std::array kBodyEnds = {kEom, kEot, kStart};
constexpr std::array kControl = {kStart, kMessage, kEom, kEot};
constexpr MessageTokens kTokens = {kMessage, kBodyEnds, kStart, kControl};

// A header's recipient: the word after its "to=", up to a space or a control token ("": none named).
std::string_view recipient(std::string_view header) {
  const size_t at = header.find(kTo);
  if (at == std::string_view::npos) return {};
  const size_t from = at + kTo.size();
  const size_t end = header.find_first_of(" \t\r\n<", from);
  return header.substr(from, end == std::string_view::npos ? std::string_view::npos : end - from);
}

class MuseGlimmerParser final : public MessageParser {
 public:
  MuseGlimmerParser(bool in_reasoning, const std::vector<ojson>* tools)
      : MessageParser(kTokens, in_reasoning), tools_(tools && !tools->empty() ? tools : nullptr) {}

 private:
  Mode read_header(std::string_view header) override {
    const std::string_view to = recipient(header);
    if (to == "self") return kReasoning;
    return to.empty() || to == "commentary" || to == "user" || !tools_ ? kText : kTool;
  }
  bool read_call(const std::string& body, interfaces::ToolCall* call) override {
    return has(body, kCalls) && read_atem_call(body, tools_, call);
  }

  const std::vector<ojson>* tools_;  // null: the request offers none, a message to a tool is text
};

}  // namespace

bool is_muse_glimmer_template(std::string_view source) {
  return has(source, kStart) && has(source, kMessage) && has(source, kEom) && has(source, kEot) &&
         has(source, "assistant to=") && has(source, kCalls);
}

bool muse_glimmer_opens_reasoning(std::string_view generation_prompt) {
  return opens_message(generation_prompt, kSelfHeader, kTokens);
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
