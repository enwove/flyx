// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A reply read back by a chat format's parser (interfaces::OutputParser), for the format tests: its thinking, its
// text and its tool calls, the same whether it arrives at once, a few bytes at a time or in two pieces cut anywhere.
#pragma once

#include <functional>
#include <memory>
#include <source_location>
#include <string>
#include <vector>

#include "core/interfaces/chat.h"
#include "tests/common/check.h"

namespace flyx::test {

struct Reply {
  std::string reasoning, content;
  std::vector<interfaces::ToolCall> calls;
};

// A new parser for each reading: the format's, for the request's tools.
using MakeParser = std::function<std::unique_ptr<interfaces::OutputParser>()>;

// The reply's pieces fed one after another, neighbouring deltas joined.
inline Reply read_pieces(const std::vector<std::string>& pieces, const MakeParser& make_parser) {
  using interfaces::OutputEvent;
  auto p = make_parser();
  Reply r;
  auto take = [&](std::vector<OutputEvent> ev) {
    for (auto& e : ev) {
      if (e.kind == OutputEvent::kReasoning) r.reasoning += e.text;
      else if (e.kind == OutputEvent::kContent) r.content += e.text;
      else if (e.kind == OutputEvent::kToolCall) r.calls.push_back(e.call);
    }
  };
  for (const std::string& piece : pieces) take(p->feed(piece));
  take(p->finish());
  return r;
}

// The reply's events fed `step` bytes at a time, neighbouring deltas joined.
inline Reply read(const std::string& reply, size_t step, const MakeParser& make_parser) {
  std::vector<std::string> pieces;
  for (size_t i = 0; i < reply.size(); i += step) pieces.push_back(reply.substr(i, step));
  return read_pieces(pieces, make_parser);
}

// The same thinking, text and calls (names and arguments).
inline bool same_reply(const Reply& a, const Reply& b) {
  if (a.reasoning != b.reasoning || a.content != b.content || a.calls.size() != b.calls.size()) return false;
  for (size_t i = 0; i < a.calls.size(); ++i)
    if (a.calls[i].name != b.calls[i].name || a.calls[i].arguments != b.calls[i].arguments) return false;
  return true;
}

// The reply reads as `want` at once, 7 bytes and 1 byte at a time (a failure names the caller's line).
inline void same_at_every_step(const std::string& what, const std::string& reply, const Reply& want,
                               const MakeParser& make_parser,
                               std::source_location where = std::source_location::current()) {
  for (size_t step : {reply.size(), size_t(7), size_t(1)}) {
    const Reply got = read(reply, step, make_parser);
    check(same_reply(got, want),
          what + " (" + std::to_string(step) + " bytes at a time): thinking \"" + got.reasoning + "\", text \"" +
              got.content + "\", " + std::to_string(got.calls.size()) + " calls",
          where);
  }
}

// The reply in two pieces, cut at every byte, reads as `want` (a failure names the caller's line).
inline void same_cut_anywhere(const std::string& what, const std::string& reply, const Reply& want,
                              const MakeParser& make_parser,
                              std::source_location where = std::source_location::current()) {
  int cuts_apart = 0;
  for (size_t cut = 1; cut < reply.size(); ++cut)
    cuts_apart += !same_reply(read_pieces({reply.substr(0, cut), reply.substr(cut)}, make_parser), want);
  check(cuts_apart == 0, what + ": in two pieces, " + std::to_string(cuts_apart) + " cuts read otherwise", where);
}

}  // namespace flyx::test
