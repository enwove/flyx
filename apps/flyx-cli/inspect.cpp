// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a model makes of a text without a reply: its tokens, its template's rendering, a continuation's probability, and
// what its layers compute.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <utility>
#include <vector>

#include "apps/common/numbers.h"
#include "apps/flyx-cli/commands.h"
#include "core/exec/activations.h"
#include "core/exec/score.h"
#include "core/modelfile/modelfile.h"
#include "core/os/path.h"
#include "core/render/chat_json.h"
#include "nlohmann/json.hpp"

namespace flyx::cli {
namespace {

// Every list on these commands' lines is checked before the model loads; `err` says what is wrong with one.

std::vector<std::string> split_csv(const std::string& csv) {
  std::vector<std::string> out;
  for (size_t at = 0; at <= csv.size();) {
    const size_t end = std::min(csv.find(',', at), csv.size());
    const size_t first = csv.find_first_not_of(" \t", at), last = csv.find_last_not_of(" \t", end - 1);
    if (first < end) out.push_back(csv.substr(first, last + 1 - first));
    at = end + 1;
  }
  return out;
}

bool parse_i32(const std::string& s, int32_t* out) {
  long long v = 0;
  if (!apps::parse_whole(s, INT32_MIN, INT32_MAX, &v)) return false;
  *out = static_cast<int32_t>(v);
  return true;
}

// The whole numbers of a list, at least one, each at least `least`.
bool parse_numbers(const std::string& csv, const char* flag, int32_t least, std::vector<int32_t>* out,
                   std::string* err) {
  for (const std::string& item : split_csv(csv)) {
    int32_t v = 0;
    if (!parse_i32(item, &v) || v < least)
      return *err = std::string("invalid ") + flag + " entry '" + item + "'", false;
    out->push_back(v);
  }
  if (out->empty()) return *err = std::string(flag) + " must be non-empty", false;
  return true;
}

// Layers and ranges of them (0,3,8-11; a negative one counts from the last), no more than a capture may name.
bool parse_layers(const std::string& csv, std::vector<int32_t>* out, std::string* err) {
  for (const std::string& item : split_csv(csv)) {
    const size_t dash = item.find('-', 1);
    int32_t lo = 0, hi = 0;
    if (dash == std::string::npos) {
      if (!parse_i32(item, &lo)) return *err = "invalid --layers entry '" + item + "'", false;
      hi = lo;
    } else if (!parse_i32(item.substr(0, dash), &lo) || !parse_i32(item.substr(dash + 1), &hi) || lo < 0 || hi < lo ||
               int64_t(hi) - int64_t(lo) >= 4096) {
      return *err = "invalid --layers range '" + item + "'", false;
    }
    for (int64_t l = lo; l <= hi; ++l) out->push_back(static_cast<int32_t>(l));
    if (out->size() > kMaxCaptureHooks)
      return *err = "--layers exceeds maximum count of " + std::to_string(kMaxCaptureHooks), false;
  }
  return true;
}

// Which sides of a projection are wanted: both where the command line names none.
bool parse_sides(const std::string& csv, bool* in, bool* out, std::string* err) {
  *in = *out = csv.empty();
  if (csv.empty()) return true;
  for (const std::string& side : split_csv(csv)) {
    if (side == "in" || side == "input") *in = true;
    else if (side == "out" || side == "output") *out = true;
    else return *err = "unknown --sides entry '" + side + "' (expected in/input/out/output)", false;
  }
  if (!*in && !*out) return *err = "--sides must be non-empty", false;
  return true;
}

bool parse_capture(const Args& a, ActivationCaptureSpec* spec, std::string* err) {
  std::vector<int32_t> layers;
  bool in = true, out = true;
  if (!parse_layers(a.capture.layers, &layers, err)) return false;
  const std::vector<std::string> projections = split_csv(a.capture.projections);
  if (layers.empty() || projections.empty()) return *err = "--layers and --projections must be non-empty", false;
  if (!parse_sides(a.capture.sides, &in, &out, err)) return false;
  if (!a.capture.positions.empty() &&
      !parse_numbers(a.capture.positions, "--positions", INT32_MIN, &spec->positions, err))
    return false;
  spec->no_prefix_reuse = a.input.no_prefix_reuse;
  for (const int32_t layer : layers)
    for (const std::string& projection : projections) spec->hooks.push_back({layer, projection, in, out, true});
  return true;
}

// The prompt of capture and score as a request that is read and not answered; the exit status of a refusal.
int read_input(const Args& a, Request* rq) {
  rq->split_output = false;
  rq->prefix_reuse = !a.input.no_prefix_reuse;
  rq->chat_options = a.chat_options;
  rq->gen.prefill_only = true;
  rq->gen.max_new_tokens = 0;
  std::string err;
  if (!a.input.tokens.empty()) {
    rq->chat = false;
    return parse_numbers(a.input.tokens, "--tokens", 0, &rq->tokens, &err) ? 0 : fail(err, 2);
  }
  if (a.input.messages.empty()) {
    rq->chat = a.chat;
    if (a.chat) rq->messages = {msg("user", a.prompt)};
    else rq->text = a.prompt;
    return 0;
  }
  if (!read_messages(a.input.messages, &rq->messages, &rq->tools, &err)) return fail(err);
  if (a.input.tools.empty()) return 0;
  std::ifstream f(os::to_path(a.input.tools));
  if (!f) return fail("cannot read " + a.input.tools);
  const ojson tools = ojson::parse(f, nullptr, false);
  if (tools.is_discarded()) return fail("invalid tools JSON");
  return tools_from_openai(tools, &rq->tools, &err) ? 0 : fail(err);
}

// The request's prompt read by the model, which stays open in `e`.
int run_input(const Args& a, const Request& rq, std::unique_ptr<Engine>* e, GenerateResult* res) {
  *e = load(a);
  Session s(e->get());
  std::string err;
  if (!s.init(&err)) return fail(err);
  PreparedRequest p = prepare(**e, s, rq, false);
  p.gen.on_prefill = prefill_progress();
  return generate(s, p.gen, TextSink(), res, &err) == 0 ? 0 : fail(err);
}

nlohmann::json token_json(const Tokenizer& tok, int32_t id, float logprob) {
  const std::string_view raw = tok.token_bytes(id);
  nlohmann::json bytes = nlohmann::json::array();
  for (const char c : raw) bytes.push_back(int(uint8_t(c)));
  return {{"id", id}, {"token", std::string(raw)}, {"bytes", std::move(bytes)}, {"logprob", double(logprob)}};
}

int top_count(const flyx_token_logprob& lp) { return std::min<int>(lp.n_top, FLYX_MAX_TOP_LOGPROBS); }

std::string score_json(const std::string& model, const Tokenizer& tok, const ScoreResult& score) {
  const ScoreContinuationResult& scored = score.results[0];
  nlohmann::json tokens = nlohmann::json::array();
  for (const auto& t : scored.tokens) {
    nlohmann::json top = nlohmann::json::array();
    for (int k = 0; k < top_count(t.lp); ++k) top.push_back(token_json(tok, t.lp.top_ids[k], t.lp.top_logprobs[k]));
    nlohmann::json token = token_json(tok, t.token_id, t.lp.logprob);
    token["top_logprobs"] = std::move(top);
    tokens.push_back(std::move(token));
  }
  const nlohmann::json out = {{"model", model},
                              {"usage",
                               {{"prompt_tokens", score.prompt_tokens},
                                {"cached_tokens", score.cached_tokens},
                                {"scored_tokens", score.scored_tokens}}},
                              {"sum_logprob", scored.sum_logprob},
                              {"mean_logprob", scored.mean_logprob},
                              {"tokens", std::move(tokens)}};
  return out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
}

void print_score(const Tokenizer& tok, const ScoreResult& score) {
  const ScoreContinuationResult& scored = score.results[0];
  std::printf("prompt_tokens=%d cached_tokens=%d scored_tokens=%d sum_logprob=%.6f mean_logprob=%.6f\n",
              score.prompt_tokens, score.cached_tokens, score.scored_tokens, scored.sum_logprob, scored.mean_logprob);
  for (size_t i = 0; i < scored.tokens.size(); ++i) {
    const auto& t = scored.tokens[i];
    const nlohmann::json text = std::string(tok.token_bytes(t.token_id));
    std::printf("  [%zu] id=%d logprob=%.6f token=%s", i, t.token_id, double(t.lp.logprob),
                text.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace).c_str());
    for (int k = 0; k < top_count(t.lp); ++k)
      std::printf("%s%d:%.4f", k ? ", " : " top=[", t.lp.top_ids[k], double(t.lp.top_logprobs[k]));
    std::printf(top_count(t.lp) > 0 ? "]\n" : "\n");
  }
}

}  // namespace

int cmd_capture(const Args& a) {
  std::string err;
  ActivationCaptureSpec spec;
  if (!parse_capture(a, &spec, &err)) return fail(err, 2);
  Request rq;
  if (const int status = read_input(a, &rq); status != 0) return status;
  rq.capture = std::move(spec);

  std::unique_ptr<Engine> e;
  GenerateResult res;
  if (const int status = run_input(a, rq, &e, &res); status != 0) return status;
  if (!res.capture) return fail("activation capture produced no result");
  const ActivationCapturePlan& plan = *res.capture;
  const flyx_usage& u = res.usage;
  std::string bytes;
  if (!plan.to_safetensors(u.prompt_tokens, u.reused_tokens, a.model, a.engine.lora_file, &bytes, &err))
    return fail(err);
  if (const int status = write_output(bytes, a.out_file); status != 0) return status;
  std::fprintf(stderr, "captured %zu tensors (%zu positions, %d prompt tokens, %d reused) -> %s\n",
               plan.views().size(), plan.positions.size(), u.prompt_tokens, u.reused_tokens, a.out_file.c_str());
  return 0;
}

int cmd_score(const Args& a) {
  Request rq;
  if (const int status = read_input(a, &rq); status != 0) return status;
  ScoreSpec spec;
  spec.top_logprobs = a.score.top_logprobs;
  spec.no_prefix_reuse = a.input.no_prefix_reuse;
  if (!a.score.continuation_tokens.empty()) {
    std::string err;
    std::vector<int32_t>& tokens = spec.continuations.emplace_back();
    if (!parse_numbers(a.score.continuation_tokens, "--continuation-tokens", 0, &tokens, &err)) return fail(err, 2);
  } else {
    if (a.score.continuation.empty()) return fail("--continuation must be non-empty", 2);
    rq.score_text_continuations.push_back(a.score.continuation);
  }
  rq.score = std::move(spec);

  std::unique_ptr<Engine> e;
  GenerateResult res;
  if (const int status = run_input(a, rq, &e, &res); status != 0) return status;
  if (!res.score || res.score->results.empty()) return fail("score produced no result");
  if (a.json) return write_output(score_json(a.model, e->tokenizer(), *res.score), a.json_file);
  print_score(e->tokenizer(), *res.score);
  return 0;
}

int cmd_tokenize(const Args& a) {
  ModelFile file;
  Tokenizer tok;
  std::string err;
  if (!file.open(a.model, &err, {}, a.engine.shards) || !tok.load(file, &err)) return fail(err);
  const auto ids = tok.encode_prompt(a.extra.empty() ? a.prompt : a.extra);  // what `flyx run` feeds for this text
  for (size_t i = 0; i < ids.size(); ++i) std::printf(i ? " %d" : "%d", ids[i]);
  std::printf("\n");
  return 0;
}

int cmd_template(const Args& a) {
  ModelFile file;
  Tokenizer tok;
  ChatTemplate chat;
  std::string err;
  std::vector<ChatMessage> messages;
  std::vector<ojson> tools;
  RenderedChat rc;
  if (!file.open(a.model, &err, {}, a.engine.shards) || !tok.load(file, &err) ||
      !chat.load(file, a.engine.chat_template, &err) || !read_messages(a.extra, &messages, &tools, &err) ||
      !chat.render(messages, tools, a.chat_options, &rc, &err))
    return fail(err);
  const auto ids = tok.encode(rc.text, &rc.literal);
  const nlohmann::json out = {{"text", rc.text},
                              {"ids", ids},
                              {"boundaries", token_positions(tok, ids, rc.boundaries)},
                              {"boundary_bytes", rc.boundaries},
                              {"format", chat.format()},
                              {"native", chat.native()},
                              {"in_reasoning", rc.in_reasoning}};
  std::printf("%s\n", out.dump().c_str());
  return 0;
}

}  // namespace flyx::cli
