// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The commands that open a model themselves, each the process's exit status, and the steps they share.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <string_view>

#include "apps/flyx-cli/args.h"
#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/request.h"
#include "core/render/chat.h"
#include "core/session/session.h"

namespace flyx::cli {

int cmd_run(const Args& a);  // chat.cpp
int cmd_chat(const Args& a);
int cmd_bench(const Args& a);    // bench.cpp
int cmd_capture(const Args& a);  // inspect.cpp
int cmd_score(const Args& a);
int cmd_tokenize(const Args& a);
int cmd_template(const Args& a);
int cmd_solve_plan(const Args& a);  // solve_plan.cpp

struct Command {
  std::string_view name;
  int (*run)(const Args&);
  bool engine;  // runs the model; the others read its file alone
};
const Command* find_command(std::string_view name);  // null: none of that name

// Says `why` on stderr; the exit status a command returns then: 1, or 2 where its command line is what is wrong.
int fail(const std::string& why, int status = 1);

// Written whole and at once, whatever stdout buffers.
void print(std::string_view text);
// `text` on stdout, or in `file` where one is named.
int write_output(const std::string& text, const std::string& file);

// The model with the command line's options; a load that fails ends the process.
std::unique_ptr<Engine> load(const Args& a);
// The rounds the engine may run, with their times.
std::string widths_str(const Engine& e);

ChatMessage msg(const std::string& role, const std::string& content);
// The messages and tools of a JSON file: OpenAI's messages, or {"messages": [...], "tools": [...]}.
bool read_messages(const std::string& file, std::vector<ChatMessage>* messages, std::vector<ojson>* tools,
                   std::string* err);

// A request made ready for a session by the steps every entry point shares (core/exec/request.h); one that cannot be
// ends the process.  branch_points: a later request may continue this conversation (checkpoints are kept where it
// could branch).
PreparedRequest prepare(Engine& e, const Session& s, const Request& rq, bool branch_points);

// A prompt's prefill on a terminal: once it has taken a second, how far it is, on one line of standard error redrawn
// at most twice a second and wiped when the last pass goes in (a long document's prefill takes minutes, and said
// nothing).  Not on a terminal: nothing.
std::function<void(int, int)> prefill_progress();

}  // namespace flyx::cli
