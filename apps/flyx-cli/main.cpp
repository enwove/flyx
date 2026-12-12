// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// flyx command line: the one executable, the HTTP server one of its commands.
//
//   flyx run      MODEL -p "text" [--chat] [--no-think] [-n N]   generate once
//   flyx chat     MODEL                                          interactive, multi-turn
//   flyx bench    MODEL [-n N] [--json [FILE]]                   speed and draft acceptance
//   flyx bench    MODEL --prompts FILE.jsonl [--suffix S] [--limit N] [--json [FILE]]   ... on a prompt set
//   flyx tokenize MODEL "text"                                   print token ids
//   flyx template MODEL MESSAGES.json [--no-think]               render the chat template
//   flyx serve    MODEL [--port 8080] [options]                  OpenAI / Anthropic HTTP API (apps/flyx-server/)
//   flyx monitor  [URL]                                          live panel of a running server
//   flyx pack     MODEL -o FILE.flyx [options]                   a GGUF and its drafters in one file (pack.cpp)
//
// Called by the name flyx-server (the release package's link to it), it is `flyx serve`.
//
// The engine's options (--ctx, --backend, --no-spec, ...) are apps/common/engine_flags.h's, shared with
// flyx serve; sampling: --temperature T, --top-p P, --top-k K, --seed S, --presence-penalty P,
// --frequency-penalty F; relaxed acceptance of drafts (lossy): --accept-min-p P, --accept-typical E
#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "apps/common/engine_flags.h"
#include "apps/common/sampling_defaults.h"
#include "apps/common/model_source.h"
#include "apps/common/numbers.h"
#include "apps/common/version.h"
#include "apps/flyx-cli/monitor.h"
#include "apps/flyx-cli/pack.h"
#include "apps/flyx-cli/shape_flags.h"
#include "core/exec/engine.h"
#include "core/exec/request.h"
#include "core/exec/telemetry.h"
#include "core/hub/hub.h"
#include "core/modelfile/modelfile.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/session/session.h"
#include "core/render/chat.h"
#include "core/render/chat_json.h"
#include "nlohmann/json.hpp"

using namespace flyx;

namespace flyx::server {
int run(int argc, char** argv);  // apps/flyx-server/main.cpp: argv[1] the model
}
#ifdef FLYX_STANDALONE_EXE
namespace flyx::apps {
void register_builtin_backends();  // apps/flyx-cli/builtin_backends.cpp
}
#endif

namespace {

struct Args {
  std::string cmd, model, prompt, extra, rounds;
  bool chat = false, ignore_eos = false, json = false, strict = false;
  ChatOptions chat_options;
  int n = 256, verbose = 0;
  bool n_given = false;     // -n was on the command line (a prompt set's default is its own)
  std::string json_file;    // --json FILE: the record goes there, not to stdout
  std::string prompts, suffix;  // bench --prompts FILE.jsonl, --suffix S
  bool reuse_session = false;  // bench: preserve one session across the prompt set
  int limit = 0;                // bench --limit N: the first N prompts of the set (0: all)
  std::vector<std::string> images;   // run --image FILE (repeatable)
  std::vector<std::string> read_files;  // -f FILE, --chat-template FILE: read as the command line is parsed
  std::vector<std::string> command;  // the command line, for a prompt set's record
  std::string out_file;       // solve-plan --out FILE
  int solve_rows = 32768;     // solve-plan --rows N
  int solve_max_sub_rows = 16384; // solve-plan --max-sub-rows N
  int solve_pass_rows = 0;    // solve-plan --solve-pass-rows N (optional single-shape filter)
  int solve_sub_rows = 0;     // solve-plan --solve-sub-rows N
  std::string solve_order;    // solve-plan --solve-order lbl|pbp
  std::string solve_plan_name; // solve-plan --plan-name NAME
  apps::ShapeFlags shape;   // bench --shape-*: the 2D shape a request is forced to (apps/flyx-cli/shape_flags.h)
  EngineOptions engine;     // the engine's options (apps/common/engine_flags.h)
  apps::SamplingOverrides sampling_overrides;
  SamplingParams sampling;  // greedy unless --temperature
};

// A prompt set's answers get as many tokens as bifill-dv's GSM8K runs gave theirs (the references DV is held to).
constexpr int kPromptSetMaxNew = 512;

// The usage: asked for (--help) it goes to stdout and the exit status is 0; printed for a command line that names
// no command or model, to stderr with status 2.
[[noreturn]] void usage(bool asked = false) {
  std::fprintf(asked ? stdout : stderr,
               "usage: flyx {run|chat|bench|tokenize|template} MODEL [options]\n"
               "       flyx serve [MODEL] [options]   (the HTTP API; flyx serve --help lists its options)\n"
               "       flyx --version\n"
               "  MODEL                a .gguf or .flyx file, or a Hugging Face name (org/name:QUANT), fetched into\n"
               "                       the Hugging Face cache\n"
               "       flyx monitor [URL] [--key KEY] [--interval S] [--once]   (a running server)\n"
               "       flyx pack MODEL -o FILE.flyx [options]   (a GGUF and its drafters in one file; flyx pack --help)\n"
               "  -p TEXT              prompt (run)\n"
               "  -f FILE              the prompt from a file (run; a long one: a command line holds 128 KB at most)\n"
               "  --image FILE         attach an image file to the prompt (run, repeatable; implies --chat)\n"
               "  --chat               wrap the prompt as a user message (run)\n"
               "  --no-think           disable the thinking block in chat mode\n"
               "  --chat-template-kwargs JSON  template variables for run --chat, chat and template (JSON object)\n"
               "  -n N                 max new tokens (default 256; 0: the model's own limit if its file has one,\n"
               "                       else up to the end of the context)\n"
               "  --ignore-eos         do not stop at end-of-sequence tokens\n"
               "  --sampling-profile NAME  chat thinking preset: thinking (default) or thinking_coding\n"
               "  --temperature T, --top-p P, --top-k K, --seed S   sampling (run/bench default: greedy, chat: model defaults)\n"
               "  --presence-penalty P, --frequency-penalty F       what a token already in the reply loses\n"
               "                       from its logit, once and per time it was chosen (run/bench: 0, chat: model defaults)\n"
               "  --accept-min-p P, --accept-typical E   relaxed acceptance of drafts (lossy: the output may differ\n"
               "                       from plain decoding): a draft within P of the top token's probability, or\n"
               "                       above min(E, sqrt(E) exp(-entropy)) (default 0: off)\n"
               "  --json [FILE]        bench: one JSON record (every prompt, the totals, the device's clocks) on\n"
               "                       stdout, or in FILE (opened before the run) when the next argument is not an\n"
               "                       option; never a file the command reads (--rounds neither)\n"
               "  --prompts FILE       bench: a prompt set, a JSON object a line, each prompt in a fresh session\n"
               "                       up to the model's end token (default -n 512): {\"ids\": [...]} the prompt\n"
               "                       as tokens, {\"messages\": [...]} a chat (OpenAI's format), or\n"
               "                       {\"question\": \"...\"} one user message, the question then --suffix; chats\n"
               "                       without thinking. Every prompt is checked before the first runs. The record\n"
               "                       has each prompt's tokens, its answer's (the end token last) and every\n"
               "                       round's [tokens, accepted drafts, 1 when its last token was a draft].\n"
               "                       Each object may also carry \"prefill_chunk\": N (1..INT_MAX, this request's\n"
               "                       prefill pass width through the same forced-width path as --prefill-chunk,\n"
               "                       restored after so nothing leaks to the next request) and \"prefix_reuse\":\n"
               "                       bool (default true; false prefills from token 0, skipping prefix-cache\n"
               "                       lookup/reuse for a repeated prompt).\n"
               "                       With the new planner, \"uniform_decode_experts\": true requires the\n"
               "                       largest uniform routed-expert placement that fits for decode.\n"
               "  --reuse-session      bench --prompts: run every request in one session\n"
               "  --suffix S           bench --prompts: after each question (\\n in S a newline, \\\\ a backslash)\n"
               "  --limit N            bench --prompts: the set's first N prompts\n"
               "  --strict             bench: refuse elastic load adjustments (fail instead of adapting to VRAM)\n"
               "  --rounds FILE        run: every round the device gave, a JSON line each (position, tokens, drafts,\n"
               "                       accepted)\n"
               "%s"
                "  -v                   verbose\n"
               "the engine:\n%s",
               apps::shape_flags_help().c_str(), apps::engine_flags_help(EngineOptions{}.max_ctx).c_str());
  std::exit(asked ? 0 : 2);
}

// A command line that cannot be followed: what is wrong with it, not the sixty lines of usage it would be lost in.
[[noreturn]] void bad_usage(const std::string& why) {
  std::fprintf(stderr, "error: %s (flyx --help lists the commands and options)\n", why.c_str());
  std::exit(2);
}

bool asks_help(const std::string& s) { return s == "-h" || s == "--help"; }

Args parse(int argc, char** argv) {
  Args a;
  if (argc >= 2 && (asks_help(argv[1]) || std::strcmp(argv[1], "help") == 0)) usage(true);
  if (argc < 2) usage();
  a.cmd = argv[1];
  static const char* const kCommands[] = {"run", "chat", "bench", "tokenize", "template", "solve-plan"};
  if (std::none_of(std::begin(kCommands), std::end(kCommands), [&](const char* c) { return a.cmd == c; }))
    bad_usage("unknown command '" + a.cmd + "'");
  if (argc < 3) bad_usage(a.cmd + " needs a model: a .gguf or .flyx file, or a Hugging Face name");
  a.model = argv[2];
  if (asks_help(a.model)) usage(true);
  a.command.assign(argv, argv + argc);
  bool no_think = false;
  ojson chat_defaults = ojson::object();
  for (int i = 3; i < argc; ++i) {
    std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) bad_usage(s + " needs a value");
      return argv[++i];
    };
    if (asks_help(s)) usage(true);
    if (s == "-p") a.prompt = next();
    else if (s == "-f") {
      const std::string path = next();
      a.read_files.push_back(path);
      if (!apps::read_text_file(path, &a.prompt))
        std::fprintf(stderr, "error: cannot read %s\n", path.c_str()), std::exit(2);
    } else if (s == "--chat") a.chat = true;
    else if (s == "--image") a.images.push_back(next());
    else if (s == "--no-think") no_think = true;
    else if (s == "--chat-template-kwargs") {
      if (a.cmd != "run" && a.cmd != "chat" && a.cmd != "template")
        bad_usage("--chat-template-kwargs applies to run, chat and template");
      chat_defaults = apps::chat_template_kwargs_flag(next());
    }
    else if (s == "-n") a.n = apps::whole_flag("-n", next(), 0, INT_MAX), a.n_given = true;
    else if (s == "--ignore-eos") a.ignore_eos = true;
    else if (s == "--sampling-profile" && a.cmd == "chat")
      a.sampling_overrides.thinking_profile = apps::thinking_profile_flag(next());
    else if (apps::sampling_flag(s, next, &a.sampling_overrides, true)) continue;
    else if (s == "-v") a.verbose = 1;
    else if (s == "--json") {
      a.json = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') a.json_file = next();
    } else if (s == "--prompts") a.prompts = next();
    else if (s == "--suffix") a.suffix = next();
    else if (s == "--reuse-session") a.reuse_session = true;
    else if (s == "--limit") a.limit = apps::whole_flag("--limit", next(), 0, INT_MAX);
    else if (s == "--strict") {
      if (a.cmd != "bench") bad_usage("--strict applies to bench");
      a.strict = true;
    } else if (s == "--rounds") a.rounds = next();
    else if (a.cmd == "solve-plan" && s == "--out") a.out_file = next();
    else if (a.cmd == "solve-plan" && s == "--rows") a.solve_rows = apps::whole_flag("--rows", next(), 1, INT_MAX);
    else if (a.cmd == "solve-plan" && s == "--max-sub-rows")
      a.solve_max_sub_rows = apps::whole_flag("--max-sub-rows", next(), 0, INT_MAX);
    else if (a.cmd == "solve-plan" && s == "--solve-pass-rows")
      a.solve_pass_rows = apps::whole_flag("--solve-pass-rows", next(), 1, INT_MAX);
    else if (a.cmd == "solve-plan" && s == "--solve-sub-rows")
      a.solve_sub_rows = apps::whole_flag("--solve-sub-rows", next(), 0, INT_MAX);
    else if (a.cmd == "solve-plan" && s == "--solve-order") {
      a.solve_order = next();
      if (a.solve_order != "lbl" && a.solve_order != "layer_by_layer" && a.solve_order != "pbp" &&
          a.solve_order != "pass_by_pass") {
        bad_usage("--solve-order must be lbl, layer_by_layer, pbp, or pass_by_pass");
      }
    } else if (a.cmd == "solve-plan" && s == "--plan-name") a.solve_plan_name = next();
    else if (apps::shape_flag(s, next, &a.shape)) {
      if (a.cmd != "bench") bad_usage(s + " applies to bench");
    } else if (apps::engine_flag(s, next, &a.engine)) {
      if (s == "--chat-template") a.read_files.push_back(argv[i]);  // next() moved i to its file
      continue;
    } else if (a.extra.empty() && !s.empty() && s[0] != '-') a.extra = s;
    else bad_usage(!s.empty() && s[0] == '-' ? "unknown option " + s : "unexpected argument '" + s + "'");
  }
  a.sampling_overrides.apply(&a.sampling);
  if (no_think) chat_defaults["enable_thinking"] = false;
  a.chat_options = apps::resolve_chat_options(chat_defaults, ojson::object());
  if (!a.images.empty() && a.cmd != "run") bad_usage("--image is only supported with 'flyx run'");
  // What the command needs from the command line, said before the model is looked for (a Hub name is fetched).
  if (a.cmd == "template" && a.extra.empty()) bad_usage("template needs a MESSAGES.json path after the model");
  if (a.cmd == "run" && a.prompt.empty() && !a.chat && a.images.empty())
    bad_usage("run needs a prompt: -p TEXT or -f FILE (with --chat, an empty one is a user message)");
  return a;
}

void print(std::string_view text) {
  std::fwrite(text.data(), 1, text.size(), stdout);
  std::fflush(stdout);
}

void report(const Engine& e, const GenerateResult& res) {
  const flyx_usage& u = res.usage;
  // The tokens the model chose, its stop token among them (GenerateResult::output_tokens): the first with the prefill,
  // the others from the rounds, which the rate and the tokens a round count, as the server's request log does.
  const int out = res.output_tokens();
  const double tps = apps::decode_rate(out, u.decode_ms);
  double acc = u.rounds && out > 1 ? double(out - 1) / u.rounds : 0;
  // Which drafter drafted how many rounds, when there are several, and the lookup rounds.
  std::string by;
  if (e.model().drafters() > 1)
    for (size_t d = 0; d < res.drafter_rounds.size(); ++d)
      by += std::string(by.empty() ? " | " : ", ") + e.model().drafter_name(int(d)) + " " +
            std::to_string(res.drafter_rounds[d]);
  if (res.lookup_rounds > 0) by += std::string(by.empty() ? " | " : ", ") + "lookup " + std::to_string(res.lookup_rounds);
  std::fprintf(stderr,
               "\n[prompt %d (reused %d) | prefill %.1f ms | %d tokens in %.1f ms = %.1f tok/s | %d rounds, %.2f "
               "tokens/round, %.1f drafts/round%s | finish %d]\n",
               u.prompt_tokens, u.reused_tokens, u.prefill_ms, out, u.decode_ms, tps, u.rounds, acc,
               u.rounds ? double(u.drafted) / u.rounds : 0.0, by.c_str(), u.finish_reason);
}

// A prompt's prefill on a terminal: once it has taken a second, how far it is, on one line of standard error redrawn
// at most twice a second and wiped when the last pass goes in (a long document's prefill takes minutes, and said
// nothing).  Not on a terminal: nothing.
//
// The time left: a token at position p costs a + b p (its attention reads the p before it), so the time a pass ends
// is c + a (p - p0) + b (p^2 - p0^2) / 2 from position p0 on, c the time the first passes were launched ahead of the
// device; c, a and b fitted (least squares) to the passes past the first second.  A rate alone says a long document's
// prefill ends sooner than it does.
bool solve3(double m[3][3], double r[3], double out[3]) {  // Gaussian elimination, partial pivoting
  int row[3] = {0, 1, 2};
  for (int c = 0; c < 3; ++c) {
    int best = c;
    for (int i = c + 1; i < 3; ++i)
      if (std::abs(m[row[i]][c]) > std::abs(m[row[best]][c])) best = i;
    std::swap(row[c], row[best]);
    const double piv = m[row[c]][c];
    if (std::abs(piv) < 1e-12) return false;
    for (int i = c + 1; i < 3; ++i) {
      const double f = m[row[i]][c] / piv;
      for (int j = c; j < 3; ++j) m[row[i]][j] -= f * m[row[c]][j];
      r[row[i]] -= f * r[row[c]];
    }
  }
  for (int c = 2; c >= 0; --c) {
    double v = r[row[c]];
    for (int j = c + 1; j < 3; ++j) v -= m[row[c]][j] * out[j];
    out[c] = v / m[row[c]][c];
  }
  return true;
}

std::function<void(int, int)> prefill_progress() {
  if (!os::stderr_is_terminal()) return {};
  struct Shown {
    double start = 0, last = 0;
    double p0 = -1;                     // the tokens reused (the first call's)
    double mm[3][3] = {}, mr[3] = {};   // the fit's normal equations, over (1, u, v): u, v the terms scaled to 0..1
    int fitted = 0;                     // passes in them
    size_t width = 0;                   // of the line on the terminal, 0: none
  };
  auto st = std::make_shared<Shown>();
  return [st](int done, int total) {
    const double now = os::now_ms();
    if (st->p0 < 0) st->p0 = done, st->start = now;
    const double p0 = st->p0, span = std::max(1.0, total - p0);
    const double sq = std::max(1.0, (double(total) * total - p0 * p0) / 2);
    const double f[3] = {1, (done - p0) / span, (double(done) * done - p0 * p0) / 2 / sq};
    const double t = (now - st->start) / 1000;
    if (t >= 1) {
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) st->mm[i][j] += f[i] * f[j];
        st->mr[i] += f[i] * t;
      }
      ++st->fitted;
    }
    std::string line;
    if (done < total) {
      if (t < 1 || now - st->last < 500) return;
      double m[3][3], r[3], k[3] = {0, 0, 0};
      std::copy(&st->mm[0][0], &st->mm[0][0] + 9, &m[0][0]);
      std::copy(st->mr, st->mr + 3, r);
      double end = 0;  // when the last pass ends: the fit at u = v = 1, or, too few passes to tell, the rate alone
      if (st->fitted >= 4 && solve3(m, r, k) && k[1] >= 0 && k[2] >= 0) end = k[0] + k[1] + k[2];
      else if (done > p0) end = t * span / (done - p0);
      const int left = int(std::max(0.0, end - t));
      char buf[160];
      std::snprintf(buf, sizeof(buf), "prefill %d / %d tokens (%d%%), %.0f tokens/s, about %d:%02d left", done, total,
                    int(100.0 * done / total), (done - p0) / t, left / 60, left % 60);
      line = buf;
    } else if (st->width == 0) {
      return;
    }
    st->last = now;
    // Over the last line: the new one, blanks where the last was longer; the cursor back at the start once wiped.
    const std::string blanks(st->width > line.size() ? st->width - line.size() : 0, ' ');
    std::fprintf(stderr, "\r%s%s%s", line.c_str(), blanks.c_str(), line.empty() ? "\r" : "");
    st->width = line.size();
  };
}

std::string widths_str(const Engine& e) {
  std::string s;
  for (size_t i = 0; i < e.widths().size(); ++i) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%s%s (%.1f ms)", i ? ", " : "", e.round_name(i).c_str(), e.round_ms()[i]);
    s += buf;
  }
  return s;
}

// Every command loads as `flyx serve` does, through the elastic fit (EngineOptions::elastic_load): what the command
// line names (--gpu-experts, --gpu-layers, --prefill-chunk, --ctx, a --drafter) it keeps, the rest fits the device.
// bench loads elastically by default so it benchmarks the same configuration run and serve load (any adjustments are
// printed to stderr and listed in load_adjustments); `bench --strict` disables elastic adjustments so load fails
// instead of silently adapting to VRAM.
std::unique_ptr<Engine> load(const Args& a) {
  EngineOptions o = a.engine;
  o.verbose = a.verbose;
  o.elastic_load = !a.strict;
  if (a.shape.given || a.shape.facts) o.movable_residency = true;  // dense weights move only where the open bound them so
  auto e = std::make_unique<Engine>();
  std::string err;
  if (!e->load(a.model, o, &err)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    std::exit(1);
  }
  if (a.verbose)
    std::fprintf(stderr, "backend %s, widths %s\n", e->backend_name().c_str(), widths_str(*e).c_str());
  return e;
}

ChatMessage msg(const std::string& role, const std::string& content) {
  ChatMessage m;
  m.role = role;
  m.content = content;
  return m;
}

// A request made ready for a session by the steps every entry point shares
// (core/exec/request.h).  branch_points: a later request may continue this
// conversation (checkpoints are kept where it could branch).
PreparedRequest prepare(Engine& e, const Session& s, const Request& rq, bool branch_points) {
  std::string err;
  RenderedChat rc;
  PreparedRequest p;
  if (!render_request(e.chat(), e.tokenizer(), rq, &rc, &err, branch_points) ||
      !prepare_request(e, s, rq, rc, &p, &err)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    std::exit(1);
  }
  return p;
}

int cmd_run(const Args& a) {
  std::string err;
  std::vector<std::shared_ptr<const interfaces::ImageInput>> loaded_images;
  loaded_images.reserve(a.images.size());
  for (const std::string& img_path : a.images) {
    interfaces::ImageInput img;
    if (!vision::load_image_file(img_path, &img, &err))
      return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
    loaded_images.push_back(std::make_shared<interfaces::ImageInput>(std::move(img)));
  }
  auto e = load(a);
  Session s(e.get());
  if (!s.init(&err)) return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
  Request rq;
  rq.chat = a.chat || !loaded_images.empty();
  rq.split_output = false;  // the reply as the model wrote it, thinking included
  if (!loaded_images.empty()) {
    ChatMessage um = msg("user", a.prompt);
    for (const auto& img : loaded_images) um.parts.push_back(interfaces::ContentPart::make_image(img));
    if (!a.prompt.empty()) um.parts.push_back(interfaces::ContentPart::make_text(a.prompt));
    rq.messages = {std::move(um)};
  } else if (a.chat) {
    rq.messages = {msg("user", a.prompt)};
  } else {
    rq.text = a.prompt;
  }
  rq.chat_options = a.chat_options;
  rq.gen.max_new_tokens = a.n;
  rq.gen.ignore_eos = a.ignore_eos;
  rq.gen.sampling = a.sampling;
  PreparedRequest p = prepare(*e, s, rq, false);
  p.gen.on_prefill = prefill_progress();
  GenerateResult res;
  TextSink sink = [](std::string_view text, const int32_t*, int) {
    print(text);
    return true;
  };
  std::vector<flyx_round_result> trace;
  std::vector<int> which;  // the round each entry was (Engine::round_name's index; -1 lookup, -2 the prefill's)
  if (!a.rounds.empty()) s.trace = &trace, s.trace_rounds = &which;
  if (generate(s, p.gen, sink, &res, &err) != 0) return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
  s.trace = nullptr;
  s.trace_rounds = nullptr;
  report(*e, res);
  if (!a.rounds.empty()) {  // the prefill's result first, then a round's each
    std::ofstream f(os::to_path(a.rounds));
    for (size_t k = 0; k < trace.size(); ++k) {
      const flyx_round_result& r = trace[k];
      const int w = k < which.size() ? which[k] : -3;
      const std::string round = w >= 0 ? e->round_name(size_t(w)) : w == -1 ? "lookup" : w == -2 ? "prefill" : "?";
      nlohmann::json row{{"position", r.position}, {"tokens", r.n_tokens}, {"drafts", r.n_drafts},
                         {"accepted", r.n_accepted}, {"round", round}};
      const int nc = std::min(r.n_drafts, FLYX_MAX_ROWS);
      if (nc > 0 && r.draft_prob[0] > 0.f) {
        row["prob"] = std::vector<float>(r.draft_prob, r.draft_prob + nc);
        row["margin"] = std::vector<float>(r.draft_margin, r.draft_margin + nc);
      }
      f << row.dump() << "\n";
    }
    if (!f) return std::fprintf(stderr, "error: cannot write %s\n", a.rounds.c_str()), 1;
  }
  return 0;
}

int cmd_chat(const Args& a) {
  auto e = load(a);
  auto defaults = apps::sampling_defaults(e->model_file().header(), a.sampling_overrides, !a.engine.lora_file.empty());
  std::fprintf(stderr, "sampling_defaults %s\n", defaults.log_text().c_str());
  auto mode = a.chat_options.enable_thinking ? apps::SamplingMode::Thinking : apps::SamplingMode::NonThinking;
  SamplingParams sampling = defaults.get(mode).params();
  a.sampling_overrides.apply_controls(&sampling);
  Session s(e.get());
  std::string err;
  if (!s.init(&err)) return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
  std::vector<ChatMessage> msgs;
  std::string line;
  std::fprintf(stderr, "(empty line to quit)\n");
  while (std::fprintf(stdout, "\n> "), std::fflush(stdout), std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) break;
    msgs.push_back(msg("user", line));
    Request rq;
    rq.messages = msgs;
    rq.chat_options = a.chat_options;
    rq.gen.max_new_tokens = a.n;
    rq.gen.sampling = sampling;
    PreparedRequest p = prepare(*e, s, rq, true);
    p.gen.on_prefill = prefill_progress();
    // The reply as the next turn's history needs it: thinking apart from the answer.
    ChatMessage reply = msg("assistant", "");
    bool thinking = false;
    auto show = [&](const std::vector<OutputEvent>& events) {
      for (const auto& ev : events) {
        if (ev.kind != OutputEvent::kReasoning && ev.kind != OutputEvent::kContent) continue;  // no tools are offered here
        const bool reasoning = ev.kind == OutputEvent::kReasoning;
        if (thinking && !reasoning) print("\n</think>\n\n");
        thinking = reasoning;
        if (reasoning) reply.reasoning = reply.reasoning.value_or("") + ev.text;
        else reply.content += ev.text;
        print(ev.text);
      }
    };
    TextSink sink = [&](std::string_view text, const int32_t*, int) {
      if (p.parser) show(p.parser->feed(text));
      else show({{OutputEvent::kContent, std::string(text), {}}});
      return true;
    };
    GenerateResult res;
    if (generate(s, p.gen, sink, &res, &err) != 0) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    if (p.parser) show(p.parser->finish());
    report(*e, res);
    msgs.push_back(reply);
  }
  return 0;
}

// The device's clocks, power and temperature, and what limits its clocks (for benchmark records); null when the
// backend has none.
nlohmann::json print_device(const Engine& e, const char* when) {
  flyx_device_stats d{};
  if (!e.device_stats(&d)) return nullptr;
  const std::string limits = clock_limit_names(d.clock_limits);
  std::fprintf(stderr, "device %s: sm %d MHz, mem %d MHz, %.0f of %.0f W, %d C%s%s\n", when, d.sm_clock_mhz,
               d.mem_clock_mhz, d.power_w, d.power_limit_w, d.temp_c, limits.empty() ? "" : ", clocks limited by: ",
               limits.c_str());
  return {{"sm_mhz", d.sm_clock_mhz}, {"mem_mhz", d.mem_clock_mhz}, {"power_w", d.power_w},
          {"power_limit_w", d.power_limit_w}, {"temp_c", d.temp_c}, {"clocks_limited_by", limits}};
}

// What the load changed from the command line to fit the device (the elastic fit's steps, as run and serve log them;
// empty where it loaded as asked), for benchmark records: a measurement says the configuration it ran.
nlohmann::json load_adjustments(const Engine& e) {
  nlohmann::json out = nlohmann::json::array();
  for (const LoadAdjustment& a : e.load_adjustments())
    out.push_back({{"kind", a.kind}, {"from", a.from}, {"to", a.to}, {"detail", a.detail}});
  return out;
}

void print_load_adjustments(const Engine& e) {
  for (const LoadAdjustment& a : e.load_adjustments()) {
    std::fprintf(stderr, "flyx bench: load adjusted %s (%s -> %s%s%s); pass --strict to fail instead\n",
                 a.kind.c_str(), a.from.c_str(), a.to.c_str(), a.detail.empty() ? "" : ", ", a.detail.c_str());
  }
}

// The per-request plans' changes since `epoch` (expert residency and the session's placement moved at a request's
// boundary), for benchmark records: a prompt after a move runs on another split, which its timings carry.  bench
// loads as run and serve do, with the plans on where they apply, so its record says where they moved.
nlohmann::json plan_changes_since(const Engine& e, uint64_t epoch) {
  nlohmann::json out = nlohmann::json::array();
  for (const Engine::PlanChange& c : e.plan_changes())
    if (c.epoch > epoch)
      out.push_back({{"epoch", c.epoch}, {"type", c.type}, {"from", c.from}, {"to", c.to}, {"seconds", c.seconds},
                     {"bytes", c.bytes}, {"pages", c.pages}, {"why", c.why}});
  return out;
}

// The files a command reads: the model's (every file of a split), the files --shard names, its drafters, projector
// and LoRA adapter (a folder's: the weights and configs a load reads there), and the ones its command line gives it.
std::vector<std::filesystem::path> files_read(const Args& a) {
  namespace fs = std::filesystem;
  std::vector<std::string> named = {a.model, a.engine.mmproj_file, a.engine.lora_file, a.prompts};
  if (hub::SplitGguf sp; hub::parse_split_gguf_name(a.model, &sp))
    for (const std::string& part : gguf_part_paths(a.model, sp.count)) named.push_back(part);
  for (const auto* list : {&a.engine.shards, &a.engine.drafter_files, &a.images, &a.read_files})
    named.insert(named.end(), list->begin(), list->end());
  if (a.cmd == "template") named.push_back(a.extra);  // its MESSAGES.json
  std::vector<fs::path> files;
  for (const std::string& name : named) {
    if (name.empty()) continue;
    const fs::path p = os::to_path(name);
    std::error_code ec;
    if (!fs::is_directory(p, ec)) {
      files.push_back(p);
      continue;
    }
    for (fs::directory_iterator it(p, ec), end; !ec && it != end; it.increment(ec)) {
      std::string file = os::from_path(it->path().filename());
      std::transform(file.begin(), file.end(), file.begin(), [](unsigned char c) { return char(std::tolower(c)); });
      if (file.ends_with(".safetensors") || file.ends_with(".gguf") || file.ends_with(".flyx") ||
          file == "config.json" || file == "adapter_config.json")
        files.push_back(it->path());
    }
  }
  return files;
}

// Whether the file a command writes (bench --json FILE, run --rounds FILE) is none it reads, by the file system's
// identity (a link to one, another spelling of its path): opened to write, a file is emptied, and bench opens its
// record before the model.
bool writes_no_input(const Args& a) {
  const std::string out = a.cmd == "bench" ? a.json_file : a.cmd == "run" ? a.rounds : "";
  if (out.empty()) return true;
  for (const auto& in : files_read(a)) {
    std::error_code ec;
    if (std::filesystem::equivalent(in, os::to_path(out), ec)) {
      std::fprintf(stderr, "error: %s is %s, a file this command reads: not written over\n", out.c_str(),
                   os::from_path(in).c_str());
      return false;
    }
  }
  return true;
}

// Whether the per-request plans run (null), else why not.
nlohmann::json plan_switch_off(const Engine& e) {
  return e.plan_dynamic() ? nlohmann::json(nullptr) : nlohmann::json(e.plan_dynamic_off());
}

// --json FILE, opened (emptied) before anything runs: a path that cannot be written fails at once, not after the
// whole run.
bool open_record(const Args& a, std::ofstream* f) {
  if (!a.json || a.json_file.empty()) return true;
  f->open(os::to_path(a.json_file), std::ios::binary);
  if (!*f) std::fprintf(stderr, "error: cannot write %s\n", a.json_file.c_str());
  return bool(*f);
}

// A bench's JSON record, on stdout or in the file open_record opened.
bool write_record(const std::string& text, const Args& a, std::ofstream& f) {
  if (a.json_file.empty()) {
    print(text);
    return true;
  }
  f << text;
  f.flush();
  if (!f) std::fprintf(stderr, "error: cannot write %s\n", a.json_file.c_str());
  return bool(f);
}

// The text --suffix S stands for: \n a newline, \\ a backslash, any other backslash itself (S is often a LaTeX
// instruction such as GSM8K's "\boxed{}").
std::string unescape_suffix(const std::string& s) {
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\\' && i + 1 < s.size() && (s[i + 1] == 'n' || s[i + 1] == '\\')) {
      out += s[i + 1] == 'n' ? '\n' : '\\';
      ++i;
    } else {
      out += s[i];
    }
  }
  return out;
}

const char* kv_name(int kv) {
  return kv == FLYX_KV_FP8 ? "fp8" : kv == FLYX_KV_16 ? "16" : "default";
}

// One line of a prompt set as the request it asks for (see usage: --prompts).  Chats without thinking, as the
// built-in prompts; the rest (limits, sampling) is the command line's.
bool prompt_set_request(const ojson& j, const std::string& suffix, Request* rq, std::string* err) {
  rq->chat_options.enable_thinking = false;
  rq->split_output = false;
  rq->prefill_chunk_override = 0;
  rq->uniform_decode_experts = false;
  rq->prefix_reuse = true;
  if (!j.is_object()) return *err = "not a JSON object", false;
  bool have_prompt = false;
  if (j.contains("ids")) {
    const ojson& ids = j["ids"];
    if (!ids.is_array() || ids.empty()) return *err = "\"ids\" is not a list of token ids", false;
    for (const ojson& t : ids) {
      if (!t.is_number_integer() || t.get<int64_t>() < 0 || t.get<int64_t>() > INT32_MAX)
        return *err = "\"ids\" holds " + t.dump() + ", not a token id", false;
      rq->tokens.push_back(t.get<int32_t>());
    }
    rq->chat = false;
    have_prompt = true;
  } else if (j.contains("messages")) {
    if (!messages_from_openai(j["messages"], &rq->messages, err)) return false;
    have_prompt = true;
  } else if (j.contains("question") && j["question"].is_string()) {
    rq->messages = {msg("user", j["question"].get<std::string>() + suffix)};
    have_prompt = true;
  }
  if (!have_prompt) return *err = "a line needs \"ids\", \"messages\" or \"question\" (a string)", false;
  // Optional per-request controls (documented in usage: --prompts): validated with line numbers like the prompt.
  if (j.contains("prefill_chunk")) {
    const ojson& pc = j["prefill_chunk"];
    if (!pc.is_number_integer()) return *err = "\"prefill_chunk\" is not a positive integer", false;
    const int64_t v = pc.get<int64_t>();
    if (v < 1 || v > INT_MAX) return *err = "\"prefill_chunk\" is not in 1..INT_MAX", false;
    rq->prefill_chunk_override = int(v);
  }
  if (j.contains("uniform_decode_experts")) {
    const auto& uniform = j["uniform_decode_experts"];
    if (!uniform.is_boolean()) return *err = "\"uniform_decode_experts\" is not a boolean", false;
    rq->uniform_decode_experts = uniform.get<bool>();
  }
  if (j.contains("prefix_reuse")) {
    const ojson& pr = j["prefix_reuse"];
    if (!pr.is_boolean()) return *err = "\"prefix_reuse\" is not a boolean", false;
    rq->prefix_reuse = pr.get<bool>();
  }
  return true;
}

// Whether a round's last token was one of its drafts.  A draft that is the target's choice and a stop token ends the
// round with itself, and the ring counts it among the round's tokens but not its accepted drafts
// (ops::accepted_drafts, ops::accept_tree), as it counts the target's own token after the drafts it accepted; other
// counts (bifill-dv's: check_dv.py) take it for an accepted draft.  The last token was a draft when a child of the
// last accepted draft (of the anchor when none was) carries it: siblings are distinct tokens, and a child that
// carries the target's choice is taken unless it stops the reply.
bool last_token_drafted(const flyx_round_result& r) {
  if (r.n_tokens != r.n_accepted + 1) return false;
  const int drafts = std::min<int>(r.n_drafts, FLYX_MAX_WIDE_ROWS);
  int at = -1;  // the row last taken: -1 the anchor, else a draft
  for (int k = 0; k <= r.n_accepted; ++k) {
    int child = -2;
    for (int c = at + 1; c < drafts && child == -2; ++c)
      if (r.parents[c] == at && r.drafts[c] == r.tokens[k]) child = c;
    if (child == -2) return false;  // token k is the target's own (only the last can be)
    at = child;
  }
  return true;
}

// bench --shape-*: forces the 2D shape every request of the run takes (Engine::set_forced_shape) and writes the
// executor's facts (--shape-facts) into the record.  False, an error printed: the shape cannot be run exactly.
bool setup_shape(Engine& e, const Args& a, nlohmann::json* record) {
  if (a.shape.facts) {
    const nlohmann::json facts = apps::shape_facts_json(e);
    if (record) (*record)["shape_facts"] = facts;
    const std::string text = facts.dump(1) + "\n";
    if (!a.shape.facts_file.empty()) {
      std::ofstream f(os::to_path(a.shape.facts_file), std::ios::binary);
      f << text;
      if (!f) return std::fprintf(stderr, "error: cannot write %s\n", a.shape.facts_file.c_str()), false;
    } else if (!a.json) {
      std::fwrite(text.data(), 1, text.size(), stdout);
      std::fflush(stdout);
    }
  }
  if (!a.shape.given) return true;
  ForcedShape shape;
  std::string err;
  if (!apps::build_forced_shape(e, a.shape, &shape, &err) || !e.set_forced_shape(shape, &err))
    return std::fprintf(stderr, "error: forced shape: %s\n", err.c_str()), false;
  if (record) (*record)["shape"] = apps::forced_shape_json(shape);
  return true;
}

// bench --prompts FILE.jsonl: every prompt of a set in a fresh session, one after another, until the model's end
// token (or -n).  A line a prompt on stderr, then the totals; the JSON record (--json) has every prompt's tokens and
// the generated ones, and every round's [tokens, accepted drafts, its last token a draft, the round it was, the
// drafts it verified] (the ring's, as `run --rounds` writes them; the round an index into the record's "rounds",
// "widths" and "round_drafters" (-1: plain decoding's), -1 a lookup round) and when the host had it ("trace_ms",
// milliseconds after the prefill's token), for scoring the answers and counting rounds the way other implementations
// count theirs (tests/e2e/check_dv.py) and for a round's time by what it was (bench/ab/rounds_by_kind.py).  When a
// prompt fails to run, the record still has the prompts before it, and the error.
int cmd_bench_prompts(const Args& a) {
  std::ifstream in(os::to_path(a.prompts), std::ios::binary);
  if (!in) return std::fprintf(stderr, "error: cannot read %s\n", a.prompts.c_str()), 1;
  const std::string suffix = unescape_suffix(a.suffix);
  // Every line read before the model loads, and every prompt checked before the first runs: a mistake in line 900
  // is found before the first 899 have run.  Errors name the file's line; the record numbers prompts from 0.
  std::vector<Request> set;
  std::vector<int> line_of;
  std::string line;
  for (int line_no = 1; std::getline(in, line) && (a.limit == 0 || int(set.size()) < a.limit); ++line_no) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.find_first_not_of(" \t") == std::string::npos) continue;
    Request rq;
    std::string err;
    bool ok = false;
    try {
      ok = prompt_set_request(ojson::parse(line), suffix, &rq, &err);
    } catch (const std::exception& ex) {
      err = ex.what();
    }
    if (!ok) return std::fprintf(stderr, "error: %s line %d: %s\n", a.prompts.c_str(), line_no, err.c_str()), 1;
    set.push_back(std::move(rq));
    line_of.push_back(line_no);
  }
  if (set.empty()) return std::fprintf(stderr, "error: %s has no prompts\n", a.prompts.c_str()), 1;
  std::ofstream out;
  if (!open_record(a, &out)) return 1;

  auto e = load(a);
  print_load_adjustments(*e);
  nlohmann::json shape_record = nlohmann::json::object();
  if (!setup_shape(*e, a, &shape_record)) return 1;
  const int max_new = a.n_given ? a.n : kPromptSetMaxNew;
  // The prompts as tokens (a fresh session's: no history to continue), each one the engine can run.  Each stays with
  // its PreparedRequest, which owns the reply grammar its GenerateRequest points to: a chat without thinking has one
  // where only a grammar keeps the thinking out (Inkling-2's format).
  std::vector<PreparedRequest> prepared(set.size());
  {
    Session fresh(e.get());
    for (size_t i = 0; i < set.size(); ++i) {
      Request& rq = set[i];
      rq.gen.max_new_tokens = max_new;
      rq.gen.ignore_eos = a.ignore_eos;
      rq.gen.sampling = a.sampling;
      RenderedChat rc;
      std::string err;
      if (!render_request(e->chat(), e->tokenizer(), rq, &rc, &err, false) ||
          !prepare_request(*e, fresh, rq, rc, &prepared[i], &err) || !prompt_runs(*e, prepared[i].gen.prompt, &err))
        return std::fprintf(stderr, "error: %s line %d: %s\n", a.prompts.c_str(), line_of[i], err.c_str()), 1;
    }
  }
  std::vector<std::string> round_names;
  for (size_t i = 0; i < e->widths().size(); ++i) round_names.push_back(e->round_name(i));
  nlohmann::json record = {{"model", a.model},
                           {"backend", e->backend_name()},
                           {"device", std::string(e->device().name)},
                           {"command", a.command},
                           {"prompt_set", a.prompts},
                           {"suffix", suffix},
                           {"max_new_tokens", max_new},
                           {"ignore_eos", a.ignore_eos},
                           {"eos_ids", e->eos()},
                           {"sampling", {{"temperature", a.sampling.temperature},
                                         {"top_p", a.sampling.top_p},
                                         {"top_k", a.sampling.top_k},
                                         {"seed", a.sampling.seed},
                                         {"presence_penalty", a.sampling.presence_penalty},
                                         {"frequency_penalty", a.sampling.frequency_penalty},
                                         {"accept_min_p", a.sampling.accept_min_p},
                                         {"accept_typical", a.sampling.accept_typical}}},
                           {"ctx", e->options().max_ctx},
                           {"backend_options", e->options().backend_options},
                           {"kv", kv_name(e->options().kv)},
                           {"lookup", e->options().lookup},
                           {"drafter", e->drafter()},
                           {"drafter_refused", e->refused()},
                           {"widths", e->widths()},
                           {"round_drafters", e->round_drafters()},
                           {"rounds", round_names},
                           {"round_ms", e->round_ms()},
                           {"load_adjustments", load_adjustments(*e)},
                           {"plans_off", plan_switch_off(*e)},
                           {"device_before", print_device(*e, "before")}};
  for (auto& [key, value] : shape_record.items()) record[key] = value;
  {
    flyx_memory_info mem{};
    const flyx_backend_api* api = e->api();
    if (api->memory && api->memory(e->bmodel(), &mem) == 0)
      record["memory"] = {{"weights", mem.weights}, {"workspace", mem.workspace}, {"free", mem.free},
                          {"total", mem.total}, {"process", mem.process}};
  }
  std::vector<std::string> lines;  // a prompt's record each
  long tok = 0, rounds = 0, ended = 0;
  double ms = 0;
  const double cpu0 = os::process_usage().cpu_seconds, wall0 = os::now_ms();
  // The totals, then the record (with `error` when a prompt failed: the prompts before it).
  auto finish = [&](const std::string& error) {
    record["device_after"] = print_device(*e, "after ");
    const double cpu_ms = (os::process_usage().cpu_seconds - cpu0) * 1000.0, wall_ms = os::now_ms() - wall0;
    const double tok_s = ms > 0 ? tok * 1000.0 / ms : 0, per_round = rounds ? double(tok) / rounds : 0;
    record["decode_tok_s"] = tok_s;
    record["tokens_per_round"] = per_round;
    record["cpu_us_per_round"] = rounds ? cpu_ms * 1000.0 / rounds : 0;
    record["cpu_core_percent"] = wall_ms > 0 ? 100.0 * cpu_ms / wall_ms : 0;
    record["wall_s"] = wall_ms / 1000.0;
    if (!error.empty()) record["error"] = error;
    // On stdout unless the record is all of it.
    std::fprintf(a.json && a.json_file.empty() ? stderr : stdout,
                 "%zu prompts, %ld ended: %ld tokens after the first in %ld rounds = %.3f tokens/round, %.1f tok/s "
                 "(decode), %.0f s in all (%s, widths %s)\n",
                 lines.size(), ended, tok, rounds, per_round, tok_s, wall_ms / 1000.0, e->backend_name().c_str(),
                 widths_str(*e).c_str());
    std::fflush(stdout);
    if (!a.json) return error.empty() ? 0 : 1;
    // The record with a prompt a line, so that it reads (and diffs) by prompt.
    std::string text = record.dump(1, ' ', false, nlohmann::json::error_handler_t::replace);
    text.resize(text.size() - 2);  // the closing "\n}"
    text += ",\n \"prompts\": [\n";
    for (size_t i = 0; i < lines.size(); ++i) text += "  " + lines[i] + (i + 1 < lines.size() ? ",\n" : "\n");
    text += " ]\n}\n";
    return write_record(text, a, out) && error.empty() ? 0 : 1;
  };
  std::optional<Session> shared;
  if (a.reuse_session) shared.emplace(e.get());
  for (size_t i = 0; i < prepared.size(); ++i) {
    const PreparedRequest ran = std::move(prepared[i]);  // its grammar's state goes with it once the prompt has run
    const GenerateRequest& gen = ran.gen;
    std::string err;
    std::optional<Session> fresh;
    if (!shared) fresh.emplace(e.get());
    Session& s = shared ? *shared : *fresh;
    const uint64_t epoch = e->plan_epoch();
    // The reply's tokens as they are shown (no stop strings here: all of them), then the end token that ended it.
    std::vector<int32_t> ids;
    TextSink sink = [&ids](std::string_view, const int32_t* t, int n) {
      ids.insert(ids.end(), t, t + n);
      return true;
    };
    std::vector<flyx_round_result> trace;
    std::vector<int> which;
    std::vector<double> when;
    s.trace = &trace;
    s.trace_rounds = &which;
    s.trace_ms = &when;
    GenerateResult res;
    // Every round read: rows verified, drafts accepted, tokens, the round plan, its cost and the time since the last.
    nlohmann::json round_detail = nlohmann::json::array();
    GenerateRequest timed_gen = gen;
    timed_gen.on_round_detail = [&round_detail](const GenerateRequest::RoundDetail& r) {
      round_detail.push_back({r.rows, r.accepted, r.tokens, r.round, r.took_ms, r.interval_ms});
    };
    const double request_started_s = os::unix_seconds();
    if ((!s.seq() && !s.init(&err)) || generate(s, timed_gen, sink, &res, &err) != 0) {
      const std::string error = a.prompts + " line " + std::to_string(line_of[i]) + ": " + err;
      std::fprintf(stderr, "error: %s\n", error.c_str());
      return finish(error);
    }
    const double request_finished_s = os::unix_seconds();
    s.trace = nullptr;
    s.trace_rounds = nullptr;
    s.trace_ms = nullptr;
    if (res.stop_token >= 0) ids.push_back(res.stop_token), ++ended;
    // The ring's entries after the prefill's (which gave the first token): one a round, in order, the rounds
    // still in flight when the reply ended included, as usage.rounds counts them; each its tokens, its drafts
    // accepted, whether its last token was a draft, the round it was (an index into "rounds"; -1 a lookup round), and
    // the drafts it verified (an adaptive round's: those its stop chose).
    // "trace_ms": when the host had each of those rounds, in milliseconds after the prefill's token.
    nlohmann::json steps = nlohmann::json::array(), steps_ms = nlohmann::json::array();
    for (size_t k = 1; k < trace.size(); ++k) {
      steps.push_back({trace[k].n_tokens, trace[k].n_accepted, last_token_drafted(trace[k]) ? 1 : 0,
                       k < which.size() ? which[k] : -3, trace[k].n_drafts});
      steps_ms.push_back(k < when.size() ? std::round((when[k] - when[0]) * 1000.0) / 1000.0 : -1.0);
    }
    const flyx_usage& u = res.usage;
    const char* finish_reason = u.finish_reason == FLYX_FINISH_STOP     ? "stop"
                                : u.finish_reason == FLYX_FINISH_LENGTH ? "length"
                                                                        : "other";
    std::fprintf(stderr,
                 "%4zu/%zu | prompt %3d tok | plan %6.1f ms | prefill %6.1f ms | %3d tok %7.1f ms = %6.1f tok/s | %.2f tok/round "
                 "| %s\n",
                 i + 1, prepared.size(), u.prompt_tokens, res.plan_ms, std::max(0.0, u.prefill_ms - res.plan_ms),
                 u.new_tokens, u.decode_ms,
                 u.decode_ms > 0 ? (u.new_tokens - 1) * 1000.0 / u.decode_ms : 0,
                 u.rounds ? double(u.new_tokens - 1) / u.rounds : 0, finish_reason);
    tok += u.new_tokens - 1;
    ms += u.decode_ms;
    rounds += u.rounds;
    // What the rounds cost by now at the context this reply ended at, learned from the rounds read (null: the load's
    // costs throughout, FLYX_LEARN_COSTS=0, or nothing to choose among: one plan, no lookup).
    nlohmann::json learned = nullptr;
    if (const RoundCosts* costs = e->round_costs()) {
      learned = nlohmann::json::array();
      const int at = u.prompt_tokens + u.new_tokens;
      for (size_t k = 0; k < e->widths().size(); ++k) learned.push_back(costs->cost(k, at));
    }
    // The plan chooser's shadow record of this prompt (null: none, or not this prompt's).
    nlohmann::json plan = nullptr;
    if (const PlanShadow* sh = e->plan_shadow()) {
      const PlanRecord r = sh->last();
      if (r.present && r.outputs == u.new_tokens && r.prompt_start + r.prompt_rows == u.prompt_tokens)
        plan = nlohmann::json::parse(plan_record_json(r), nullptr, false);
    }
    lines.push_back(nlohmann::json{{"i", i},
                                   {"request_started_unix_s", request_started_s},
                                   {"request_finished_unix_s", request_finished_s},
                                   {"prompt_tokens", u.prompt_tokens},
                                   {"plan_ms", res.plan_ms},
                                   {"prefill_ms", std::max(0.0, u.prefill_ms - res.plan_ms)},
                                   {"prefill_chunk", gen.prefill_chunk_override > 0 ? gen.prefill_chunk_override
                                                                                    : e->prefill_chunk()},
                                   {"prefix_reuse", gen.prefix_reuse},
                                   {"uniform_decode_experts", gen.uniform_decode_experts},
                                   {"new_tokens", u.new_tokens},
                                   {"decode_ms", u.decode_ms},
                                   {"rounds", u.rounds},
                                   {"drafted", u.drafted},
                                   {"accepted_drafts", u.accepted_drafts},
                                   {"drafter_rounds", res.drafter_rounds},
                                   {"round_choices", res.round_choices},
                                   {"round_accepted", res.round_accepted},
                                   {"lookup_rounds", res.lookup_rounds},
                                   {"round_ms_learned", learned},
                                   {"plan", plan},
                                   {"plan_changes", plan_changes_since(*e, epoch)},
                                   {"round_detail_rows_accepted_tokens_round_tookms_intervalms", round_detail},
                                   {"forced_shape", a.shape.given ? apps::forced_report_json(e->forced_shape_report())
                                                                  : nlohmann::json(nullptr)},
                                   {"finish", finish_reason},
                                   {"prompt_ids", gen.prompt},
                                   {"ids", ids},
                                   {"trace", steps},
                                   {"trace_ms", steps_ms}}
                        .dump());
  }
  return finish("");
}

int cmd_bench(const Args& a) {
  if (!a.prompts.empty()) return cmd_bench_prompts(a);
  std::ofstream out;
  if (!open_record(a, &out)) return 1;
  auto e = load(a);
  print_load_adjustments(*e);
  nlohmann::json shape_record = nlohmann::json::object();
  if (!setup_shape(*e, a, &shape_record)) return 1;
  if (a.shape.facts && !a.shape.given && !a.json) return 0;  // facts alone
  std::vector<std::string> round_names;
  for (size_t i = 0; i < e->widths().size(); ++i) round_names.push_back(e->round_name(i));
  nlohmann::json record = {{"model", a.model},
                           {"backend", e->backend_name()},
                           {"device", std::string(e->device().name)},
                           {"max_new_tokens", a.n},
                           {"ctx", e->options().max_ctx},
                           {"drafter", e->drafter()},
                           {"drafter_refused", e->refused()},
                           {"widths", e->widths()},
                           {"rounds", round_names},
                           {"round_ms", e->round_ms()},
                           {"load_adjustments", load_adjustments(*e)},
                           {"plans_off", plan_switch_off(*e)},
                           {"device_before", print_device(*e, "before")},
                           {"prompts", nlohmann::json::array()}};
  for (auto& [key, value] : shape_record.items()) record[key] = value;
  const char* prompts[] = {
      "Write a Python function that parses an ISO 8601 date string without using datetime, with tests.",
      "Explain how a CPU cache works to a new engineer, with a concrete example of a cache miss.",
      "Copy this list exactly, one item per line: alpha, bravo, charlie, delta, echo, foxtrot, golf, hotel, india, "
      "juliet, kilo, lima, mike, november, oscar, papa, quebec, romeo, sierra, tango, uniform, victor, whiskey.",
  };
  double tok = 0, ms = 0, rounds = 0;
  // The process's CPU time (all threads) against wall time, over the requests together: os::process_usage, since
  // std::clock is wall time with MSVC (every wait 100% a core), and on Windows it counts whole clock ticks of 15.6 ms,
  // so one reading for the run rather than one a request.
  const double cpu0 = os::process_usage().cpu_seconds, wall0 = os::now_ms();
  for (const char* p : prompts) {
    Session s(e.get());
    std::string err;
    if (!s.init(&err)) return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
    Request rq;
    rq.messages = {msg("user", p)};
    rq.chat_options.enable_thinking = false;
    rq.split_output = false;
    rq.gen.max_new_tokens = a.n;
    rq.gen.ignore_eos = true;
    rq.gen.sampling = a.sampling;
    PreparedRequest pr = prepare(*e, s, rq, false);
    const uint64_t epoch = e->plan_epoch();
    GenerateResult res;
    if (generate(s, pr.gen, TextSink(), &res, &err) != 0)
      return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
    const flyx_usage& u = res.usage;
    std::fprintf(stderr,
                 "prompt %3d tok | prefill %7.1f ms | decode %4d tok %8.1f ms = %6.1f tok/s | %.2f tok/round, "
                 "%.1f drafts/round\n",
                 u.prompt_tokens, u.prefill_ms, u.new_tokens, u.decode_ms, apps::decode_rate(u.new_tokens, u.decode_ms),
                 u.rounds && u.new_tokens > 1 ? double(u.new_tokens - 1) / u.rounds : 0,
                 u.rounds ? double(u.drafted) / u.rounds : 0.0);
    tok += std::max(0, u.new_tokens - 1);
    ms += u.decode_ms;
    rounds += u.rounds;
    record["prompts"].push_back({{"prompt_tokens", u.prompt_tokens},
                                 {"plan_ms", res.plan_ms},
                                 {"prefill_ms", std::max(0.0, u.prefill_ms - res.plan_ms)},
                                 {"new_tokens", u.new_tokens},
                                 {"decode_ms", u.decode_ms},
                                 {"rounds", u.rounds},
                                 {"drafted", u.drafted},
                                 {"accepted_drafts", u.accepted_drafts},
                                 {"drafter_rounds", res.drafter_rounds},
                                 {"round_choices", res.round_choices},
                                 {"round_accepted", res.round_accepted},
                                 {"lookup_rounds", res.lookup_rounds},
                                 {"plan_changes", plan_changes_since(*e, epoch)}});
    record["device_after"] = print_device(*e, "after ");
  }
  // CPU time of the whole run (prefill and the requests' setup included), charged to the rounds.
  const double cpu_ms = (os::process_usage().cpu_seconds - cpu0) * 1000.0, wall_ms = os::now_ms() - wall0;
  const double tok_s = ms > 0 ? tok * 1000.0 / ms : 0, per_round = rounds ? tok / rounds : 0;
  const double cpu_us = rounds ? cpu_ms * 1000.0 / rounds : 0, core = wall_ms > 0 ? 100.0 * cpu_ms / wall_ms : 0;
  if (a.json) {
    record["decode_tok_s"] = tok_s;
    record["tokens_per_round"] = per_round;
    record["cpu_us_per_round"] = cpu_us;
    record["cpu_core_percent"] = core;
    if (!write_record(record.dump(1) + "\n", a, out)) return 1;
    if (a.json_file.empty()) return 0;  // the record is all of stdout
  }
  std::printf("decode: %.1f tok/s, %.2f tokens/round (%s, widths %s)\n", tok_s, per_round, e->backend_name().c_str(),
              widths_str(*e).c_str());
  std::printf("cpu: %.0f us per round, %.1f%% of one core\n", cpu_us, core);
  return 0;
}

int cmd_tokenize(const Args& a) {
  ModelFile file;
  Tokenizer tok;
  std::string err;
  if (!file.open(a.model, &err, {}, a.engine.shards) || !tok.load(file, &err))
    return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
  auto ids = tok.encode_prompt(a.extra.empty() ? a.prompt : a.extra);  // what `flyx run` feeds for this text
  for (size_t i = 0; i < ids.size(); ++i) std::printf(i ? " %d" : "%d", ids[i]);
  std::printf("\n");
  return 0;
}

int cmd_template(const Args& a) {
  if (a.extra.empty()) {
    std::fprintf(stderr, "error: template requires a MESSAGES.json path\n");
    return 2;
  }
  ModelFile file;
  Tokenizer tok;
  ChatTemplate chat;
  std::string err;
  if (!file.open(a.model, &err, {}, a.engine.shards) || !tok.load(file, &err) ||
      !chat.load(file, a.engine.chat_template, &err))
    return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
  std::ifstream f(os::to_path(a.extra));
  if (!f) return std::fprintf(stderr, "error: cannot read %s\n", a.extra.c_str()), 1;
  // Either a list of OpenAI-format messages or {"messages": [...], "tools": [...]}.
  auto j = ojson::parse(f, nullptr, false);
  if (j.is_discarded() || (!j.is_array() && (!j.is_object() || !j.contains("messages"))))
    return std::fprintf(stderr, "error: %s is not valid messages JSON\n", a.extra.c_str()), 1;
  const ojson& jm = j.is_object() ? j["messages"] : j;
  std::vector<ChatMessage> msgs;
  std::vector<ojson> tools;
  if (!messages_from_openai(jm, &msgs, &err)) return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
  if (j.is_object() && j.contains("tools") && !tools_from_openai(j["tools"], &tools, &err))
    return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
  RenderedChat rc;
  if (!chat.render(msgs, tools, a.chat_options, &rc, &err)) return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
  auto ids = tok.encode(rc.text, &rc.literal);
  nlohmann::json out = {{"text", rc.text},
                        {"ids", ids},
                        {"boundaries", token_positions(tok, ids, rc.boundaries)},
                        {"boundary_bytes", rc.boundaries},
                        {"format", chat.format()},
                        {"native", chat.native()},
                        {"in_reasoning", rc.in_reasoning}};
  std::printf("%s\n", out.dump().c_str());
  return 0;
}

int cmd_solve_plan(const Args& a) {
  Args load_args = a;
  if (load_args.engine.max_ctx < load_args.solve_rows) {
    load_args.engine.max_ctx = load_args.solve_rows + 512;
  }
  auto e = load(load_args);
  plan::PrefillBudgets b;
  std::string err;
  plan::HandPlanShape shape;
  shape.rows = a.solve_rows;
  shape.order = interfaces::ManifestOrder::layer_by_layer;
  shape.sub_rows = std::min(a.solve_max_sub_rows > 0 ? a.solve_max_sub_rows : a.solve_rows, a.solve_rows);
  if (!e->prefill_budgets(shape, &b, &err)) {
    std::fprintf(stderr, "error: prefill_budgets: %s\n", err.c_str());
    return 1;
  }
  std::fprintf(stderr, "runtime prefill budgets: device %.1f MiB, pinned %.1f MiB, ram %.1f MiB\n",
               double(b.device_bytes) / double(1ull << 20), double(b.pinned_bytes) / double(1ull << 20),
               double(b.ram_bytes) / double(1ull << 20));
  std::vector<plan::HandPlanShape> forced_cands;
  if (a.solve_pass_rows > 0 || a.solve_sub_rows > 0 || !a.solve_order.empty()) {
    plan::HandPlanShape sh;
    sh.rows = a.solve_rows;
    const int pr = a.solve_pass_rows > 0 ? a.solve_pass_rows : a.solve_rows;
    sh.pass_rows = (pr < a.solve_rows) ? pr : 0;
    const bool is_lbl = a.solve_order == "lbl" || a.solve_order == "layer_by_layer" ||
                        (a.solve_order.empty() && a.solve_sub_rows > 0 && a.solve_sub_rows < pr);
    sh.order = is_lbl ? interfaces::ManifestOrder::layer_by_layer : interfaces::ManifestOrder::pass_by_pass;
    sh.sub_rows = is_lbl ? (a.solve_sub_rows > 0 ? a.solve_sub_rows : pr) : 0;
    forced_cands.push_back(sh);
  }
  plan::ResidencySolverResult solved;
  if (!e->solve_prefill_plan(a.solve_rows, load_args.engine.max_ctx, a.solve_max_sub_rows, a.solve_plan_name,
                              &solved, &err, 0.0, forced_cands)) {
    std::fprintf(stderr, "error: solve_prefill_plan: %s\n", err.c_str());
    return 1;
  }
  if (!solved.evaluated_shapes.empty()) {
    std::fprintf(stderr, "solve candidate shapes (%zu):\n", solved.evaluated_shapes.size());
    for (const auto& cs : solved.evaluated_shapes) {
      const int c_pr = cs.shape.pass_rows > 0 ? cs.shape.pass_rows : cs.shape.rows;
      const char* c_ord = cs.shape.order == interfaces::ManifestOrder::layer_by_layer ? "lbl" : "pbp";
      if (cs.feasible) {
        const uint64_t total_weights = 0;  // printed per-category below
        (void)total_weights;
        std::fprintf(
            stderr,
            "  cand pass_rows=%d order=%s sub_rows=%d pull=%d stage=%d | ttft=%.1f pass=%.1f comp=%.1f exp=%.1f "
            "vmm=%.1f dec_cb=%.1f kv_rel=%.1f tr_vmm=%.1f | held=%.1f res=%.1f pin=%.1f pg=%.1f priv=%.1f "
            "h2d=%.1f d2h=%.1f stg=%.1f MiB | FEASIBLE\n",
            c_pr, c_ord, cs.shape.sub_rows, cs.pull_ahead, cs.stage_ahead, cs.total_ms, cs.pass_ms, cs.compute_ms,
            cs.exposed_transfer_ms, cs.vmm_pass_ms, cs.decode_copy_back_ms, cs.kv_reload_ms, cs.transition_vmm_ms,
            double(cs.held_vram_bytes) / double(1ull << 20), double(cs.resident_weight_bytes) / double(1ull << 20),
            double(cs.pinned_peak_bytes) / double(1ull << 20), double(cs.pageable_bytes) / double(1ull << 20),
            double(cs.private_host_ram_bytes) / double(1ull << 20), double(cs.h2d_total_bytes) / double(1ull << 20),
            double(cs.d2h_total_bytes) / double(1ull << 20), double(cs.stage_bytes_total) / double(1ull << 20));
      } else {
        std::fprintf(stderr, "  cand pass_rows=%d order=%s sub_rows=%d | INFEASIBLE: %s\n", c_pr, c_ord,
                     cs.shape.sub_rows, cs.error.c_str());
      }
    }
  }
  std::fprintf(stderr,
               "solved plan: pass_rows=%d order=%s sub_rows=%d pull_ahead=%d stage_ahead=%d | "
               "ttft=%.1f ms (pass=%.1f comp=%.1f exp=%.1f vmm=%.1f | dec_cb=%.1f kv_reload=%.1f trans_vmm=%.1f) | "
               "dec_only=%.1f MiB tail_ovlp=%.1f MiB non_ovlp=(pin=%.1f, pg=%.1f) MiB kv_reload=%.1f MiB | "
               "held=%.1f MiB res=%.1f MiB pinned=%.1f MiB pg=%.1f MiB privRAM=%.1f MiB\n",
               solved.hand_plan.shape.pass_rows > 0 ? solved.hand_plan.shape.pass_rows : solved.hand_plan.shape.rows,
               solved.hand_plan.shape.order == interfaces::ManifestOrder::layer_by_layer ? "lbl" : "pbp",
               solved.hand_plan.shape.sub_rows, solved.hand_plan.pull_ahead, solved.hand_plan.stage_ahead,
               solved.timing.ttft_ms, solved.timing.pass_ms, solved.timing.compute_total_ms,
               solved.timing.exposed_transfer_total_ms, solved.timing.vmm_pass_total_ms,
               solved.timing.decode_copy_back_ms, solved.timing.kv_reload_ms, solved.timing.transition_vmm_ms,
               double(solved.timing.decode_only_weight_bytes) / double(1ull << 20),
               double(solved.timing.tail_overlapped_decode_bytes) / double(1ull << 20),
               double(solved.timing.non_overlappable_pinned_bytes) / double(1ull << 20),
               double(solved.timing.non_overlappable_pageable_bytes) / double(1ull << 20),
               double(solved.timing.kv_reload_bytes) / double(1ull << 20),
               double(solved.held_vram_bytes) / double(1ull << 20),
               double(solved.resident_weight_bytes) / double(1ull << 20),
               double(solved.pinned_peak_bytes) / double(1ull << 20),
               double(solved.walk_result.private_pageable_bytes) / double(1ull << 20),
               double(solved.private_host_ram_bytes) / double(1ull << 20));
  if (!a.out_file.empty()) {
    std::ofstream ofs(os::to_path(a.out_file), std::ios::binary);
    ofs << solved.plan_json;
    if (!ofs) {
      std::fprintf(stderr, "error: cannot write %s\n", a.out_file.c_str());
      return 1;
    }
    std::fprintf(stderr, "wrote solved plan JSON to %s\n", a.out_file.c_str());
  } else {
    print(solved.plan_json);
  }
  return 0;
}

// Whether the executable was called by this name (the last part of argv[0], without a ".exe").
bool called_as(const char* argv0, std::string_view name) {
  std::string_view s = argv0 ? argv0 : "";
  if (const size_t slash = s.find_last_of("/\\"); slash != std::string_view::npos) s.remove_prefix(slash + 1);
  if (s.ends_with(".exe")) s.remove_suffix(4);
  return s == name;
}

}  // namespace

int run_command(int argc, char** argv);

// Nothing a command throws ends the process without a word: a model file or a request no check foresaw is an error
// with its reason and status 1, not an abort.
int main(int argc, char** argv) {
  try {
    return run_command(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "error: an unexpected failure\n");
  }
  return 1;
}

int run_command(int argc, char** argv) {
#ifdef FLYX_STANDALONE_EXE
  flyx::apps::register_builtin_backends();
#endif
  flyx::os::raw_utf8_stdio();
  std::vector<std::string> args = flyx::os::utf8_arguments(argc, argv);  // Windows: from UTF-16, not the code page
  std::vector<char*> utf8_argv;
  for (std::string& a : args) utf8_argv.push_back(a.data());
  utf8_argv.push_back(nullptr);
  argc = int(args.size());
  argv = utf8_argv.data();
  if (argc == 2 && (std::strcmp(argv[1], "--version") == 0 || std::strcmp(argv[1], "-V") == 0 ||
                    std::strcmp(argv[1], "version") == 0)) {
    std::printf("flyx %s\n", apps::kVersion);
    return 0;
  }
  if (called_as(argv[0], "flyx-server")) return flyx::server::run(argc, argv);
  // Double-clicking flyx.exe in Windows Explorer starts with no arguments in a console of its own:
  // launch the server (which opens the web dashboard) instead of flashing usage text and exiting.
  if (argc == 1 && flyx::os::owns_console()) return flyx::server::run(argc, argv);
  if (argc >= 2 && std::strcmp(argv[1], "serve") == 0) return flyx::server::run(argc - 1, argv + 1);
  if (argc >= 2 && std::strcmp(argv[1], "monitor") == 0) return flyx::monitor::run(argc, argv);
  if (argc >= 2 && std::strcmp(argv[1], "pack") == 0) return flyx::pack::run(argc, argv);
  Args a = parse(argc, argv);
  if (!writes_no_input(a)) return 1;  // the files named here, before a Hub model is fetched; again for what it adds
  {  // a Hugging Face name: its files fetched; the drafters only for the commands that draft
    std::string err;
    const bool engine = a.cmd == "run" || a.cmd == "chat" || a.cmd == "bench" || a.cmd == "solve-plan";
    EngineOptions files_only;
    files_only.speculative = false;
    files_only.vision = false;
    files_only.shards = a.engine.shards;
    if (!apps::fetch_named(&a.model, engine ? &a.engine : &files_only, &err, engine)) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    if (!engine) a.engine.shards = files_only.shards;
  }
  if (!writes_no_input(a)) return 1;
  if (a.cmd == "run") return cmd_run(a);
  if (a.cmd == "chat") return cmd_chat(a);
  if (a.cmd == "bench") return cmd_bench(a);
  if (a.cmd == "tokenize") return cmd_tokenize(a);
  if (a.cmd == "template") return cmd_template(a);
  if (a.cmd == "solve-plan") return cmd_solve_plan(a);
  usage();
}
