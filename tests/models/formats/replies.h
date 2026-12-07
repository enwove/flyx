// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A reply read back by a chat format's parser (interfaces::OutputParser), for the format tests: its thinking, its
// text and its tool calls, the same whether it arrives at once or a few bytes at a time.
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

// The reply's events fed `step` bytes at a time, neighbouring deltas joined.
inline Reply read(const std::string& reply, size_t step, const MakeParser& make_parser) {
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
  for (size_t i = 0; i < reply.size(); i += step) take(p->feed(reply.substr(i, step)));
  take(p->finish());
  return r;
}

// The reply reads as `want` at once, 7 bytes and 1 byte at a time (a failure names the caller's line).
inline void same_at_every_step(const std::string& what, const std::string& reply, const Reply& want,
                               const MakeParser& make_parser,
                               std::source_location where = std::source_location::current()) {
  for (size_t step : {reply.size(), size_t(7), size_t(1)}) {
    const Reply got = read(reply, step, make_parser);
    bool calls = got.calls.size() == want.calls.size();
    for (size_t i = 0; calls && i < got.calls.size(); ++i)
      calls = got.calls[i].name == want.calls[i].name && got.calls[i].arguments == want.calls[i].arguments;
    check(got.reasoning == want.reasoning && got.content == want.content && calls,
          what + " (" + std::to_string(step) + " bytes at a time): thinking \"" + got.reasoning + "\", text \"" +
              got.content + "\", " + std::to_string(got.calls.size()) + " calls",
          where);
  }
}

}  // namespace flyx::test
