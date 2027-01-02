// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// flyx command line: the one executable, the HTTP server one of its commands.
//
//   flyx run      MODEL -p "text" [--chat] [--no-think] [-n N]   generate once
//   flyx chat     MODEL                                          interactive, multi-turn
//   flyx bench    MODEL [-n N] [--json [FILE]]                   speed and draft acceptance
//   flyx bench    MODEL --prompts FILE.jsonl [--suffix S] [--limit N] [--json [FILE]]   ... on a prompt set
//   flyx bench    --url URL --prompts IDS.jsonl [--api API]         streamed server benchmark
//   flyx tokenize MODEL "text"                                   print token ids
//   flyx template MODEL MESSAGES.json [--no-think]               render the chat template
//   flyx serve    MODEL [--port 8080] [options]                  OpenAI / Anthropic HTTP API (apps/flyx-server/)
//   flyx ui       [--url URL] [options]                          native CPUI desktop console (flyx-ui)
//   flyx monitor  [URL]                                          live panel of a running server
//   flyx pack     MODEL -o FILE.flyx [options]                   a GGUF and its drafters in one file (pack.cpp)
//
// Called by the name flyx-server (the release package's link to it), it is `flyx serve`.
//
// The engine's options (--ctx, --backend, --no-spec, ...) are apps/common/engine_flags.h's, shared with
// flyx serve; sampling: --temperature T, --top-p P, --top-k K, --seed S, --presence-penalty P,
// --frequency-penalty F; relaxed acceptance of drafts (lossy): --accept-min-p P, --accept-typical E
#include <algorithm>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "apps/common/model_source.h"
#include "apps/common/version.h"
#include "apps/flyx-cli/args.h"
#include "apps/flyx-cli/commands.h"
#include "apps/flyx-cli/monitor.h"
#include "apps/flyx-cli/pack.h"
#include "apps/flyx-server/ui_launch.h"
#include "core/os/os.h"

namespace flyx::server {
int run(int argc, char** argv);  // apps/flyx-server/main.cpp: argv[1] the model
}

using namespace flyx;

namespace {

int cmd_ui(int argc, char** argv) {
  for (int i = 2; i < argc; ++i) {
    if (cli::asks_help(argv[i])) {
      std::printf("usage: flyx ui [options]   (launch the native flyx-ui console)\n"
                  "  --url URL       server URL (default: saved or http://127.0.0.1:8080)\n"
                  "  --page TAB      initial tab: overview|model|requests|chat|logs|integration|settings\n"
                  "  --lang CODE     UI language: en|zh|es|fr|de|ja|ko\n"
                  "  --theme MODE    theme: system|light|dark\n"
                  "  --version       print flyx's version\n"
                  "  FLYX_UI_API_KEY in the environment sets the API key (falls back to FLYX_API_KEY / FLYX_KEY)\n");
      return 0;
    }
    // Answered here: the console is started without a terminal to print to.
    if (const std::string_view s = argv[i]; s == "--version" || s == "-V") {
      std::printf("flyx %s\n", apps::kVersion);
      return 0;
    }
  }
  if (!os::has_desktop_session())
    return cli::fail(std::string("no desktop to open ") + server::kUiExecutableName +
                     " on (an SSH session or no display)");
  const std::string exe = os::find_executable(server::kUiExecutableName);
  if (exe.empty())
    return cli::fail(std::string(server::kUiExecutableName) + " was not found beside flyx or on PATH");
  const std::vector<std::string> ui_args(argv + std::min(argc, 2), argv + argc);
  std::string err;
  if (!os::spawn_gui_detached(exe, ui_args, {}, {}, &err))
    return cli::fail(std::string("could not start ") + server::kUiExecutableName + " (" +
                     (err.empty() ? "spawn failed" : err) + ")");
  return 0;
}

// Whether the executable was called by this name (the last part of argv[0], without a ".exe").
bool called_as(const char* argv0, std::string_view name) {
  std::string_view s = argv0 ? argv0 : "";
  if (const size_t slash = s.find_last_of("/\\"); slash != std::string_view::npos) s.remove_prefix(slash + 1);
  if (s.ends_with(".exe")) s.remove_suffix(4);
  return s == name;
}

// A Hugging Face name's files, fetched; the drafters only for the commands that draft.
bool fetch_model(cli::Args* a, bool engine, std::string* err) {
  if (engine) return apps::fetch_named(&a->model, &a->engine, err, true);
  EngineOptions files_only;
  files_only.speculative = false;
  files_only.vision = false;
  files_only.shards = a->engine.shards;
  if (!apps::fetch_named(&a->model, &files_only, err, false)) return false;
  a->engine.shards = files_only.shards;
  return true;
}

int run_model_command(int argc, char** argv) {
  cli::Args a = cli::parse(argc, argv);
  if (!cli::writes_no_input(a)) return 1;  // before a Hub model is fetched, and again for the files that adds
  const cli::Command& command = *cli::find_command(a.cmd);
  if (a.remote.url.empty()) {
    std::string err;
    if (!fetch_model(&a, command.engine, &err)) return cli::fail(err);
    if (!cli::writes_no_input(a)) return 1;
  }
  return command.run(a);
}

}  // namespace

int run_command(int argc, char** argv) {
  os::raw_utf8_stdio();
  std::vector<std::string> args = os::utf8_arguments(argc, argv);  // Windows: from UTF-16, not the code page
  std::vector<char*> utf8_argv;
  for (std::string& a : args) utf8_argv.push_back(a.data());
  utf8_argv.push_back(nullptr);
  argc = int(args.size());
  argv = utf8_argv.data();
  const std::string_view cmd = argc >= 2 ? argv[1] : "";
  if (argc == 2 && (cmd == "--version" || cmd == "-V" || cmd == "version")) {
    std::printf("flyx %s\n", apps::kVersion);
    return 0;
  }
  if (called_as(argv[0], "flyx-server")) return server::run(argc, argv);
  // Double-clicking flyx.exe in Windows Explorer starts with no arguments in a console of its own:
  // launch the server (which opens the native flyx-ui console) instead of flashing usage text and exiting.
  if (argc == 1 && os::owns_console()) return server::run(argc, argv);
  if (cmd == "serve") return server::run(argc - 1, argv + 1);
  if (cmd == "ui") return cmd_ui(argc, argv);
  if (cmd == "monitor") return monitor::run(argc, argv);
  if (cmd == "pack") return pack::run(argc, argv);
  return run_model_command(argc, argv);
}
