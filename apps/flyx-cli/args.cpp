// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "apps/flyx-cli/args.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <string_view>

#include "apps/common/numbers.h"
#include "apps/flyx-cli/commands.h"
#include "core/ascii.h"
#include "core/hub/hub.h"
#include "core/modelfile/modelfile.h"
#include "core/os/path.h"
#include "flyx/backend_abi.h"

namespace flyx::cli {

void usage(bool asked) {
  std::fprintf(asked ? stdout : stderr,
               "usage: flyx {run|chat|bench|capture|score|tokenize|template} MODEL [options]\n"
               "       flyx bench --url http://HOST:PORT --prompts IDS.jsonl [-n N] [--json [FILE]]\n"
               "                  [--api flyx|llamacpp|sglang|basalt] [--warmup N] [--repeat N]\n"
               "                  Stream token IDs, greedy, fixed length (default 512), no prefix reuse.\n"
               "                  Warm up with the first prompt (default 0), then repeat the set (default 1).\n"
               "       flyx capture MODEL [--lora PATH] (-p TEXT | --prompt-file F | --tokens 1,2,3 |\n"
               "                          --messages FILE [--tools FILE]) --layers 0,3\n"
               "                          --projections gdn.out,attn.o,mlp.down [--sides in,out]\n"
               "                          [--positions -1] [--no-prefix-reuse] -o OUT.safetensors\n"
               "       flyx score MODEL [--lora PATH] (-p TEXT | -f FILE | --prompt-file F | --tokens 1,2,3 |\n"
               "                        --messages FILE [--tools FILE]) (--continuation TEXT |\n"
               "                        --continuation-tokens 1,2,3) [--top-logprobs K] [--no-prefix-reuse] [--json]\n"
               "       flyx solve-plan MODEL [--rows N] [--out FILE] [--plan-name NAME]\n"
               "                       Preview a fresh prefill with the runtime planner and export its JSON plan.\n"
               "                       Optional constraints: --max-sub-rows N, --solve-order lbl|pbp,\n"
               "                       --solve-pass-rows N, --solve-sub-rows N.  --quote-threads N: the threads\n"
               "                       a quote computes its passes on (default: as many as the CPU pools keep\n"
               "                       busy; every count gives the same plan).\n"
               "       flyx serve [MODEL] [options]   (the HTTP API; flyx serve --help lists its options)\n"
               "       flyx ui [--url URL] [--page TAB] [--lang CODE] [--theme MODE]   (the native desktop console)\n"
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
               "  --rounds FILE        run: every round the device gave, a JSON line each (position, tokens, drafts,\n"
               "                       accepted)\n"
               "  -v                   verbose\n"
               "the engine:\n%s",
               apps::engine_flags_help().c_str());
  std::exit(asked ? 0 : 2);
}

bool asks_help(const std::string& s) { return s == "-h" || s == "--help"; }

namespace {

// A command line that cannot be followed: what is wrong with it, not the sixty lines of usage it would be lost in.
[[noreturn]] void bad_usage(const std::string& why) {
  std::fprintf(stderr, "error: %s (flyx --help lists the commands and options)\n", why.c_str());
  std::exit(2);
}

// The arguments in turn: the one being read, and its value taken from the next.
class Options {
 public:
  Options(int argc, char** argv, int first) : argc_(argc), argv_(argv), at_(first - 1) {}
  bool next() {
    if (at_ + 1 >= argc_) return false;
    name_ = argv_[++at_];
    return true;
  }
  const std::string& name() const { return name_; }
  bool is(std::string_view name) const { return name_ == name; }
  int at() const { return at_; }
  std::string value() {
    if (at_ + 1 >= argc_) bad_usage(name_ + " needs a value");
    return value_ = argv_[++at_];
  }
  int whole(int least, int most) { return apps::whole_flag(name_.c_str(), value(), least, most); }
  // Whether the next argument is a value, for an option that may have none.
  bool value_follows() const { return at_ + 1 < argc_ && argv_[at_ + 1][0] != '-'; }
  const std::string& last_value() const { return value_; }

 private:
  int argc_;
  char** argv_;
  int at_;
  std::string name_, value_;
};

// Each of these takes the option at `o` where it is one of its own.

bool any_command_option(Options& o, Args* a) {
  if (o.is("-n")) {
    a->n = o.whole(0, INT_MAX);
    a->n_given = true;
  } else if (o.is("--ignore-eos")) {
    a->ignore_eos = true;
  } else if (o.is("--prompts")) {
    a->prompts = o.value();
  } else if (o.is("--limit")) {
    a->limit = o.whole(0, INT_MAX);
  } else if (o.is("--json")) {
    a->json = true;
    if (o.value_follows()) a->json_file = o.value();
  } else {
    return false;
  }
  return true;
}

// flyx bench --url URL, which takes no option of a model's.
bool server_option(Options& o, Args* a) {
  if (o.is("--url") && o.at() == 2) a->remote.url = o.value();
  else if (o.is("--api")) a->remote.api = o.value();
  else if (o.is("--warmup")) a->remote.warmup = o.whole(0, INT_MAX);
  else if (o.is("--repeat")) a->remote.repeat = o.whole(1, INT_MAX);
  else return false;
  return true;
}

// The prompt of capture and score, and where a cached prefix may serve it.
bool input_option(Options& o, Args* a) {
  if (o.is("--tokens")) {
    a->input.tokens = o.value();
  } else if (o.is("--messages") || o.is("--tools")) {
    std::string& file = o.is("--tools") ? a->input.tools : a->input.messages;
    file = o.value();
    a->read_files.push_back(file);
  } else if (o.is("--no-prefix-reuse")) {
    a->input.no_prefix_reuse = true;
  } else {
    return false;
  }
  return true;
}

bool capture_option(Options& o, Args* a) {
  if (o.is("--layers")) a->capture.layers = o.value();
  else if (o.is("--projections")) a->capture.projections = o.value();
  else if (o.is("--sides")) a->capture.sides = o.value();
  else if (o.is("--positions")) a->capture.positions = o.value();
  else if (o.is("-o") || o.is("--out")) a->out_file = o.value();
  else return input_option(o, a);
  return true;
}

bool score_option(Options& o, Args* a) {
  if (o.is("--continuation")) {
    a->score.continuation = o.value();
    a->score.continuation_given = true;
  } else if (o.is("--continuation-tokens")) {
    a->score.continuation_tokens = o.value();
  } else if (o.is("--top-logprobs")) {
    a->score.top_logprobs = o.whole(0, FLYX_MAX_TOP_LOGPROBS);
  } else {
    return input_option(o, a);
  }
  return true;
}

bool solve_option(Options& o, Args* a) {
  Args::Solve& s = a->solve;
  if (o.is("--out")) a->out_file = o.value();
  else if (o.is("--rows")) s.rows = o.whole(1, INT_MAX);
  else if (o.is("--max-sub-rows")) s.max_sub_rows = o.whole(0, INT_MAX);
  else if (o.is("--solve-pass-rows")) s.pass_rows = o.whole(1, INT_MAX);
  else if (o.is("--solve-sub-rows")) s.sub_rows = o.whole(0, INT_MAX);
  else if (o.is("--plan-name")) s.plan_name = o.value();
  else if (o.is("--quote-threads")) s.quote_threads = o.whole(1, INT_MAX);
  else if (o.is("--solve-order")) {
    s.order = o.value();
    static const char* const kOrders[] = {"lbl", "layer_by_layer", "pbp", "pass_by_pass"};
    if (std::none_of(std::begin(kOrders), std::end(kOrders), [&](const char* known) { return s.order == known; }))
      bad_usage("--solve-order must be lbl, layer_by_layer, pbp, or pass_by_pass");
  } else return false;
  return true;
}

bool own_option(Options& o, Args* a) {
  if (a->cmd == "capture") return capture_option(o, a);
  if (a->cmd == "score") return score_option(o, a);
  if (a->cmd == "solve-plan") return solve_option(o, a);
  if (a->cmd != "chat" || !o.is("--sampling-profile")) return false;
  a->sampling_overrides.thinking_profile = apps::thinking_profile_flag(o.value());
  return true;
}

// The prompt, the chat it is put in and the output: options a command that has no use for one ignores.
bool shared_option(Options& o, Args* a, ojson* chat_defaults, bool* no_think) {
  const bool prompt_file = o.is("--prompt-file") && (a->cmd == "capture" || a->cmd == "score");
  if (o.is("-p")) {
    a->prompt = o.value();
    a->input.prompt_given = true;
  } else if (o.is("-f") || prompt_file) {
    const std::string path = o.value();
    a->read_files.push_back(path);
    if (!apps::read_text_file(path, &a->prompt))
      std::fprintf(stderr, "error: cannot read %s\n", path.c_str()), std::exit(2);
    a->input.prompt_given = true;
  } else if (o.is("--chat-template-kwargs")) {
    static const char* const kTemplated[] = {"run", "chat", "template", "capture", "score"};
    if (std::none_of(std::begin(kTemplated), std::end(kTemplated), [&](const char* c) { return a->cmd == c; }))
      bad_usage("--chat-template-kwargs applies to run, chat, capture, score and template");
    *chat_defaults = apps::chat_template_kwargs_flag(o.value());
  } else if (o.is("--chat")) {
    a->chat = true;
  } else if (o.is("--image")) {
    a->images.push_back(o.value());
  } else if (o.is("--no-think")) {
    *no_think = true;
  } else if (o.is("-v")) {
    a->verbose = 1;
  } else if (o.is("--suffix")) {
    a->suffix = o.value();
  } else if (o.is("--reuse-session")) {
    a->reuse_session = true;
  } else if (o.is("--rounds")) {
    a->rounds = o.value();
  } else {
    return false;
  }
  return true;
}

// The sampling's and the engine's, which flyx serve takes too.
bool engine_option(Options& o, Args* a) {
  const auto value = [&] { return o.value(); };
  if (apps::sampling_flag(o.name(), value, &a->sampling_overrides, true)) return true;
  if (!apps::engine_flag(o.name(), value, &a->engine)) return false;
  if (o.is("--chat-template")) a->read_files.push_back(o.last_value());
  return true;
}

// What the command needs from the command line, said before the model is looked for (a Hub name is fetched).
void check_needs(const Args& a) {
  const auto needs_one_input = [&] {
    const Args::Input& in = a.input;
    if (int(in.prompt_given) + int(!in.tokens.empty()) + int(!in.messages.empty()) != 1)
      bad_usage(a.cmd + " needs exactly one of -p/--prompt-file/-f, --tokens, or --messages");
    if (!in.tools.empty() && in.messages.empty()) bad_usage(a.cmd + ": --tools requires --messages");
  };
  if (!a.images.empty() && a.cmd != "run") bad_usage("--image is only supported with 'flyx run'");
  if (a.cmd == "template" && a.extra.empty()) bad_usage("template needs a MESSAGES.json path after the model");
  if (a.cmd == "run" && a.prompt.empty() && !a.chat && a.images.empty())
    bad_usage("run needs a prompt: -p TEXT or -f FILE (with --chat, an empty one is a user message)");
  if (a.cmd == "capture") {
    needs_one_input();
    if (a.capture.layers.empty()) bad_usage("capture requires --layers (e.g. --layers 0,3)");
    if (a.capture.projections.empty())
      bad_usage("capture requires --projections (e.g. --projections gdn.out,attn.o,mlp.down)");
    if (a.out_file.empty()) bad_usage("capture requires -o FILE.safetensors");
  }
  if (a.cmd == "score") {
    needs_one_input();
    if (int(a.score.continuation_given) + int(!a.score.continuation_tokens.empty()) != 1)
      bad_usage("score needs exactly one of --continuation or --continuation-tokens");
  }
}

// flyx bench --url URL ...: a server's speed.
Args parse_server_bench(Options o, Args a) {
  while (o.next()) {
    if (asks_help(o.name())) usage(true);
    if (!any_command_option(o, &a) && !server_option(o, &a))
      bad_usage("unsupported option for bench --url: " + o.name());
  }
  if (a.remote.url.empty() || a.prompts.empty()) bad_usage("bench --url needs a server URL and --prompts IDS.jsonl");
  if (a.n_given && a.n < 2) bad_usage("bench --url needs at least two output tokens");
  return a;
}

}  // namespace

Args parse(int argc, char** argv) {
  Args a;
  if (argc >= 2 && (asks_help(argv[1]) || std::strcmp(argv[1], "help") == 0)) usage(true);
  if (argc < 2) usage();
  a.cmd = argv[1];
  if (!find_command(a.cmd)) bad_usage("unknown command '" + a.cmd + "'");
  if (argc < 3) bad_usage(a.cmd + " needs a model: a .gguf or .flyx file, or a Hugging Face name");
  a.command.assign(argv, argv + argc);
  if (a.cmd == "bench" && std::string_view(argv[2]) == "--url") return parse_server_bench(Options(argc, argv, 2), a);
  a.model = argv[2];
  if (asks_help(a.model)) usage(true);

  bool no_think = false;
  ojson chat_defaults = ojson::object();
  for (Options o(argc, argv, 3); o.next();) {
    const std::string& s = o.name();
    if (asks_help(s)) usage(true);
    if (any_command_option(o, &a) || own_option(o, &a) || shared_option(o, &a, &chat_defaults, &no_think) ||
        engine_option(o, &a))
      continue;
    const bool option = !s.empty() && s[0] == '-';
    if (option || s.empty() || !a.extra.empty())
      bad_usage(option ? "unknown option " + s : "unexpected argument '" + s + "'");
    a.extra = s;
  }
  a.sampling_overrides.apply(&a.sampling);
  if (no_think) chat_defaults["enable_thinking"] = false;
  a.chat_options = apps::resolve_chat_options(chat_defaults, ojson::object());
  check_needs(a);
  return a;
}

namespace {

// The files a command reads: the model's (every file of a split), the files --shard names, its drafters, projector
// and LoRA adapter (a folder's: the weights and configs a load reads there), and the ones its command line gives it.
std::vector<std::filesystem::path> files_read(const Args& a) {
  namespace fs = std::filesystem;
  std::vector<std::string> named = {a.model, a.engine.mmproj_file, a.engine.lora_file, a.prompts,
                                    a.engine.resource_plan_file};
  if (SplitGguf sp; parse_split_gguf_name(a.model, &sp))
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
      const std::string file = ascii_lower(os::from_path(it->path().filename()));
      if (file.ends_with(".safetensors") || file.ends_with(".gguf") || file.ends_with(".flyx") ||
          file == "config.json" || file == "adapter_config.json")
        files.push_back(it->path());
    }
  }
  return files;
}

}  // namespace

// Before any file is truncated, and by the file itself: another name of an input is that input.
bool writes_no_input(const Args& a) {
  const std::string out = a.cmd == "bench" ? a.json_file : a.cmd == "run" ? a.rounds : a.out_file;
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

}  // namespace flyx::cli
