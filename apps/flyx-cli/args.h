// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The command line of the commands that take a model (or, flyx bench --url, a server): what each option asks.
#pragma once

#include <string>
#include <vector>

#include "apps/common/engine_flags.h"
#include "apps/flyx-cli/bench_url.h"
#include "core/exec/engine.h"
#include "core/render/chat.h"

namespace flyx::cli {

struct Args {
  std::string cmd, model, prompt, extra, rounds;
  bool chat = false, ignore_eos = false, json = false;
  ChatOptions chat_options;
  int n = 256, verbose = 0;
  bool n_given = false;                 // -n was on the command line (a prompt set's default is its own)
  std::string json_file;                // --json FILE: the record goes there, not to stdout
  std::vector<std::string> images;      // run --image FILE (repeatable)
  std::vector<std::string> read_files;  // -f FILE, --chat-template FILE: read as the command line is parsed
  std::vector<std::string> command;     // the command line, for a prompt set's record
  std::string out_file;                 // solve-plan --out FILE, capture -o FILE

  // bench
  std::string prompts, suffix;  // --prompts FILE.jsonl, --suffix S
  bool reuse_session = false;   // one session for the whole prompt set
  int limit = 0;                // --limit N: the first N prompts of the set (0: all)
  bench::Server remote;         // --url: a server's speed, no model opened here

  // capture and score: the prompt (-p and -f, in `prompt`, or one of these)
  struct Input {
    bool prompt_given = false, no_prefix_reuse = false;
    std::string tokens, messages, tools;
  } input;
  struct Capture {
    std::string layers, projections, sides, positions;
  } capture;
  struct Score {
    bool continuation_given = false;
    std::string continuation, continuation_tokens;
    int top_logprobs = 0;
  } score;
  struct Solve {
    int rows = 32768;
    int max_sub_rows = 0;
    int pass_rows = 0, sub_rows = 0;  // one shape alone (0: the search's)
    std::string order;                // lbl | pbp (empty: either)
    std::string plan_name;
    int quote_threads = 0;  // 0: the engine's count
  } solve;

  EngineOptions engine;  // the engine's options (apps/common/engine_flags.h)
  apps::SamplingOverrides sampling_overrides;
  SamplingParams sampling;  // greedy unless --temperature
};

// The command line as Args.  One that asks for help, or cannot be followed, is answered here and ends the process.
Args parse(int argc, char** argv);

bool asks_help(const std::string& s);

// The usage: asked for (--help) it goes to stdout and the exit status is 0; printed for a command line that names
// no command or model, to stderr with status 2.
[[noreturn]] void usage(bool asked = false);

// Whether the file the command writes is none that it reads; says which on stderr otherwise.
bool writes_no_input(const Args& a);

}  // namespace flyx::cli
