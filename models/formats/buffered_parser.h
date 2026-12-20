// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The buffering half the streaming reply parsers of models/formats share.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/chat.h"

namespace flyx::models::formats {

// A streaming parser that holds the reply's text in buf_: each feed parses what it can of it (run(ev, false)), finish
// the rest (run(ev, true)).  n_calls_ counts the tool calls it emitted.
class BufferedParser : public interfaces::OutputParser {
 public:
  std::vector<interfaces::OutputEvent> feed(std::string_view text) override {
    buf_.append(text);
    return parse(false);
  }
  std::vector<interfaces::OutputEvent> finish() override { return parse(true); }
  int tool_calls() const override { return n_calls_; }

 protected:
  virtual void run(std::vector<interfaces::OutputEvent>* ev, bool final) = 0;

  std::string buf_;  // not yet parsed
  int n_calls_ = 0;

 private:
  std::vector<interfaces::OutputEvent> parse(bool final) {
    std::vector<interfaces::OutputEvent> ev;
    run(&ev, final);
    return ev;
  }
};

}  // namespace flyx::models::formats
