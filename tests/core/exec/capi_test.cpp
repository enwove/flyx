// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The C API (include/flyx/flyx.h) on the tiny model: a chat request is
// rendered with the model file's template, or with the one the load options
// give (chat_template), and the two give different prompts; a tool call
// required together with a JSON answer is refused, the reader's words for it;
// the objective's workload and first_output_weight are refused in the
// server's words by a load and by each call that takes a request, and a
// reply taken whole decodes a streamed one's tokens.  Behind the header
// (capi_internal.h), a choice taken reaches the engine: a load's is its
// options' and resolves a request that gives none; a request's, and
// whole_reply as whether its reply streams, resolve the request the C API
// builds.
//
//   capi_test TINY.flyx BACKEND
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "core/exec/capi_internal.h"
#include "flyx/flyx.h"
#include "tests/common/check.h"

namespace {

// A template of our own: ChatML after a line of plain text, so its prompt differs from the file's template.
const char* kTemplate =
    "Rendered by the override.\n"
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
const char* kRendered = "Rendered by the override.\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";

struct Prompt {
  int tokens = -1;       // the request's prompt tokens (flyx_usage)
  int override_ids = -1;  // the tokens of kRendered, by this engine's tokenizer
};

// One chat message on an engine loaded with `tmpl` (null: the file's template).
Prompt prompt_of(const char* model, const char* backend, const char* tmpl, std::string* err) {
  Prompt p;
  flyx_load_options o{};
  o.max_ctx = 256;
  o.backend = backend;
  o.speculative = 0;
  o.chat_template = tmpl;
  flyx_error e{};
  flyx_engine* eng = flyx_load(model, &o, &e);
  if (!eng) {
    *err = e.message;
    return p;
  }
  p.override_ids = flyx_tokenize(eng, kRendered, nullptr, 0);
  flyx_session* s = flyx_session_new(eng);
  flyx_message m{"user", "hi", nullptr};
  flyx_request rq{};
  rq.messages = &m;
  rq.n_messages = 1;
  rq.max_new_tokens = tmpl ? 1 : 0;
  rq.ignore_eos = 1;
  flyx_usage u{};
  if (!s) *err = "no session";
  else if (flyx_generate(s, &rq, nullptr, nullptr, &u, &e) != 0) *err = e.message;
  else {
    p.tokens = u.prompt_tokens;
    if (!tmpl) check(u.new_tokens > 1 && u.finish_reason == FLYX_FINISH_LENGTH,
                     "a zero C API output limit generates until the context is full");
  }
  if (s) flyx_session_free(s);
  flyx_unload(eng);
  return p;
}

void check_handle_lifetime(const char* model, const char* backend) {
  flyx_load_options opts{};
  opts.max_ctx = 64;
  opts.backend = backend;
  flyx_error err{};
  flyx_engine* engine = flyx_load(model, &opts, &err);
  if (!engine) {
    check(false, err.message);
    return;
  }
  flyx_session* first = flyx_session_new(engine);
  flyx_session* second = flyx_session_new(engine);
  flyx_unload(engine);
  check(first && second, "two sessions share the loaded model");
  if (first && second) {
    const int32_t tokens[80]{};
    auto reject = [&](flyx_session* s, int n, flyx_error* error) {
      flyx_request rq{};
      rq.tokens = tokens;
      rq.n_tokens = n;
      return flyx_generate(s, &rq, nullptr, nullptr, nullptr, error);
    };
    int result = 0;
    flyx_error worker_err{};
    std::thread worker([&] { result = reject(first, 64, &worker_err); });
    const int other = reject(second, 80, &err);
    worker.join();
    check(result != 0 && other != 0 && std::string(worker_err.message).find("64 tokens") != std::string::npos &&
              std::string(err.message).find("80 tokens") != std::string::npos,
          "concurrent callers keep the error for their own request after the engine handle is released");
  }
  flyx_session_free(first);
  if (second) {
    flyx_request rq{};
    rq.text = "hello";
    rq.max_new_tokens = 4;
    rq.ignore_eos = 1;
    flyx_usage usage{};
    check(flyx_generate(second, &rq, nullptr, nullptr, &usage, &err) == 0 && usage.new_tokens == 4,
          "the last session can generate after its engine handle and sibling are released");
    flyx_session_free(second);
  }
}

// tool_choice "required" or a named function together with a JSON response_format: a reply is a call or the answer,
// so the request is refused, before anything runs, in the words of the OpenAI fields the C API reads; tool_choice auto
// with the same answer is taken, on a template whose tool calls this build reads (XML ones).
void check_call_or_json(const char* model, const char* backend) {
  flyx_load_options opts{};
  opts.max_ctx = 256;
  opts.backend = backend;
  opts.speculative = 0;
  opts.chat_template = "{# XML tool syntax: <tool_call> <function= <parameter= #}"
                       "{% for m in messages %}{{ m.content }}|{% endfor %}";
  flyx_error err{};
  flyx_engine* engine = flyx_load(model, &opts, &err);
  if (!engine) return check(false, std::string("load for tool_choice with a JSON answer: ") + err.message);
  flyx_session* s = flyx_session_new(engine);
  const char* tools = R"([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
    "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])";
  flyx_message m{"user", "The weather in Paris, as JSON.", nullptr};
  auto ask = [&](const char* choice, flyx_error* e) {
    flyx_request rq{};
    rq.messages = &m;
    rq.n_messages = 1;
    rq.max_new_tokens = 2;
    rq.tools_json = tools;
    rq.split_output = 1;
    rq.tool_choice_json = choice;
    rq.response_format_json = R"({"type": "json_object"})";
    return flyx_generate(s, &rq, nullptr, nullptr, nullptr, e);
  };
  for (const char* choice : {R"("required")", R"({"type": "function", "function": {"name": "get_weather"}})"}) {
    flyx_error e{};
    const int rc = ask(choice, &e);
    check(rc != 0 && std::string(e.message) == "tool_choice 'required' or a named tool cannot be combined with "
                                               "response_format",
          std::string("tool_choice ") + choice + " with a JSON response_format: refused (" + e.message + ")");
  }
  flyx_error e{};
  const int taken = ask(R"("auto")", &e);  // first: MSVC builds a call's arguments right to left
  check(taken == 0, std::string("tool_choice auto with a JSON response_format: taken ") + e.message);
  flyx_session_free(s);
  flyx_unload(engine);
}

// The objective's two arguments (docs/server.md, "The reply's objective"): a load takes each kind and a weight from 0
// to 1e6, as the engine's own choice, and refuses any other value in the words the server answers a request's with; so
// does each call that takes a request, on an engine loaded without a choice.  A request's choice and whole_reply are
// what the engine resolves its objective from, and a reply the caller takes whole, under a choice of its own, decodes
// the tokens of a streamed one.
void check_workload(const char* model, const char* backend) {
  using Kind = flyx::plan::WorkloadKind;
  using Objective = flyx::plan::ReplyObjective;
  const std::string bad_kind = "workload must be auto, chat, agent or batch";
  const std::string bad_weight = "first_output_weight must be a number from 0 to 1e6";
  const auto number = [](double weight) {
    char b[32];
    std::snprintf(b, sizeof b, "%g", weight);
    return std::string(b);
  };
  auto load = [&](const char* workload, const double* weight, flyx_error* e) {
    flyx_load_options o{};
    o.max_ctx = 256;
    o.backend = backend;
    o.speculative = 0;
    o.workload = workload;
    o.first_output_weight = weight;
    return flyx_load(model, &o, e);
  };
  struct Choice {
    const char* workload;
    Kind kind;                     // what the engine holds it as
    std::optional<double> weight;  // none: not given
    Objective worth;               // a streamed request's that gives no choice of its own
  };
  for (const Choice& c : {Choice{"auto", Kind::automatic, {}, {10.0, true}},
                          Choice{"chat", Kind::chat, 0.0, {0.0, true}}, Choice{"agent", Kind::agent, 1e6, {1e6, true}},
                          Choice{"batch", Kind::batch, 2.5, {2.5, false}}}) {
    flyx_error e{};
    flyx_engine* engine = load(c.workload, c.weight ? &*c.weight : nullptr, &e);
    const std::string what = std::string("a load with workload ") + c.workload + " and first_output_weight " +
                             (c.weight ? number(*c.weight) : "none");
    check(engine != nullptr, what + ": taken " + e.message);
    if (!engine) continue;
    const flyx::plan::WorkloadChoice& taken = engine->e->options().workload;
    const Objective worth = engine->e->reply_objective(flyx::GenerateRequest{});
    check(taken.kind == c.kind && taken.first_output_weight == c.weight && worth == c.worth,
          what + ": the engine's choice, a request with none weighing " + number(worth.first_output_weight) +
              (worth.queue_counts ? ", the queue's wait counted" : ", the queue's wait not counted"));
    flyx_unload(engine);
  }
  for (const char* kind : {"fast", "", "Chat"}) {
    flyx_error e{};
    flyx_engine* engine = load(kind, nullptr, &e);
    check(!engine && bad_kind == e.message, std::string("a load with workload \"") + kind + "\": refused (" +
                                                e.message + ")");
    flyx_unload(engine);
  }
  for (const double weight : {-1.0, 1000001.0, std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::infinity()}) {
    flyx_error e{};
    flyx_engine* engine = load(nullptr, &weight, &e);
    check(!engine && bad_weight == e.message,
          "a load with first_output_weight " + number(weight) + ": refused (" + e.message + ")");
    flyx_unload(engine);
  }

  flyx_error e{};
  flyx_engine* engine = load(nullptr, nullptr, &e);
  if (!engine) return check(false, std::string("load for the objective's requests: ") + e.message);
  flyx_session* s = flyx_session_new(engine);
  const char* prompt = "The quick brown fox jumps";
  const double minus_one = -1;
  struct Refused {
    const char* workload;
    const double* weight;
    const std::string* words;
    const char* what;
  };
  for (const Refused& r : {Refused{"fast", nullptr, &bad_kind, "workload \"fast\""},
                           Refused{nullptr, &minus_one, &bad_weight, "first_output_weight -1"}}) {
    flyx_request rq{};
    rq.text = prompt;
    rq.max_new_tokens = 2;
    rq.workload = r.workload;
    rq.first_output_weight = r.weight;
    flyx_error ge{}, se{}, ce{};
    const int generated = flyx_generate(s, &rq, nullptr, nullptr, nullptr, &ge);
    check(generated == -1 && *r.words == ge.message,
          std::string("flyx_generate with ") + r.what + ": refused (" + ge.message + ")");
    flyx_score_req sreq{};
    sreq.continuation = " over the lazy dog";
    flyx_score_result* scored = nullptr;
    const int score_rc = flyx_score(s, &rq, &sreq, &scored, nullptr, &se);
    check(score_rc == -1 && !scored && *r.words == se.message,
          std::string("flyx_score with ") + r.what + ": refused (" + se.message + ")");
    flyx_score_result_free(scored);
    const flyx_capture_hook hook{0, "mlp.down_proj", 0, 1};
    const int32_t last = -1;
    const flyx_capture_req cap{&hook, 1, &last, 1, 0};
    flyx_capture_result* captured = nullptr;
    const int capture_rc = flyx_capture_activations(s, &rq, &cap, &captured, nullptr, &ce);
    check(capture_rc == -1 && !captured && *r.words == ce.message,
          std::string("flyx_capture_activations with ") + r.what + ": refused (" + ce.message + ")");
    flyx_capture_result_free(captured);
  }

  auto tokens_of = [&](const flyx_request& rq, std::string* why) {
    std::vector<int32_t> out;
    auto on_event = [](const flyx_event* ev, void* user) -> int {
      auto* tokens = static_cast<std::vector<int32_t>*>(user);
      if (ev->kind == FLYX_EVENT_TEXT) tokens->insert(tokens->end(), ev->tokens, ev->tokens + ev->n_tokens);
      return 0;
    };
    flyx_error ge{};
    if (flyx_generate(s, &rq, on_event, &out, nullptr, &ge) != 0) *why += ge.message;
    return out;
  };
  flyx_request streamed{};
  streamed.text = prompt;
  streamed.max_new_tokens = 8;
  streamed.ignore_eos = 1;
  flyx_request whole = streamed;
  const double weight = 2.5;
  whole.workload = "agent";
  whole.first_output_weight = &weight;
  whole.whole_reply = 1;
  std::string why;
  const std::vector<int32_t> plain = tokens_of(streamed, &why);
  const std::vector<int32_t> taken_whole = tokens_of(whole, &why);
  check(plain.size() == 8 && taken_whole == plain,
        "a reply taken whole, an agent's at first_output_weight 2.5, decodes a streamed one's 8 tokens " + why);

  // The request the C API builds for flyx_generate (and flyx_score and flyx_capture_activations), and what the engine
  // resolves its reply's worth to on this load of no choice (auto).
  const auto resolved = [&](const flyx_request& rq, flyx::Request* built, Objective* worth) {
    std::string msg;
    if (!flyx::build_capi_request(s, &rq, built, &msg)) return false;
    *worth = engine->e->reply_objective(built->gen);
    return true;
  };
  flyx::Request built;
  Objective worth;
  check(resolved(streamed, &built, &worth) && built.gen.streams && worth == Objective{10.0, true},
        "a request with whole_reply 0 on an auto load: streamed, its first output weighing a chat's 10");
  flyx_request read_whole = streamed;
  read_whole.whole_reply = 1;
  check(resolved(read_whole, &built, &worth) && !built.gen.streams && worth == Objective{0.0, true},
        "a request with whole_reply 1 on an auto load: taken whole, its first output weighing an agent's 0");
  check(resolved(whole, &built, &worth) && built.gen.workload.kind == Kind::agent &&
            built.gen.workload.first_output_weight == 2.5 && worth == Objective{2.5, true},
        "a request with workload agent and first_output_weight 2.5: its own choice, weighing 2.5");
  flyx_session_free(s);
  flyx_unload(engine);
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 3) {
    std::fprintf(stderr, "usage: capi_test TINY.flyx BACKEND\n");
    return 2;
  }
  check(flyx_api_version() == FLYX_API_VERSION && FLYX_API_VERSION == 10u,
        "the library answers the header's API version (10)");
  {
    flyx_load_options o{};
    o.max_ctx = 64;
    o.backend = argv[2];
    o.speculative = 0;
    o.kv = 99;
    flyx_error e{};
    check(flyx_load(argv[1], &o, &e) == nullptr &&
              std::string(e.message).find("kv: unknown value 99") != std::string::npos,
          "flyx_load refuses an unknown kv value instead of ignoring it");
    o.kv = FLYX_KV_NVFP4;
    e = {};
    flyx_engine* eng4 = flyx_load(argv[1], &o, &e);
    check(eng4 != nullptr, std::string("flyx_load accepts FLYX_KV_NVFP4: ") + e.message);
    flyx_unload(eng4);
    o.kv = FLYX_KV_DEFAULT;
    o.auto_level = FLYX_AUTO_AGGRESSIVE;
    e = {};
    flyx_engine* aggressive = flyx_load(argv[1], &o, &e);
    check(aggressive != nullptr, std::string("flyx_load accepts FLYX_AUTO_AGGRESSIVE: ") + e.message);
    flyx_unload(aggressive);
    o.auto_level = 2;
    e = {};
    check(flyx_load(argv[1], &o, &e) == nullptr &&
              std::string(e.message).find("auto_level: unknown value 2") != std::string::npos,
          "flyx_load refuses an unknown auto_level");
  }
  {
    flyx_error e{};
    check(flyx_load(nullptr, nullptr, &e) == nullptr, "flyx_load rejects null path");
    check(flyx_session_new(nullptr) == nullptr, "flyx_session_new rejects null engine");
    check(std::string(flyx_backend_name(nullptr)).empty(), "flyx_backend_name handles null engine");
    check(flyx_tokenize(nullptr, "hi", nullptr, 0) < 0, "flyx_tokenize rejects null engine");
    check(flyx_generate(nullptr, nullptr, nullptr, nullptr, nullptr, &e) != 0, "flyx_generate rejects null args");
    flyx_cancel(nullptr);
    flyx_session_free(nullptr);
    flyx_unload(nullptr);
  }
  const auto adapter = (std::filesystem::path(argv[1]).parent_path() / "peft_qwen35").string();
  for (bool projector : {false, true}) {
    flyx_load_options opts{};
    opts.backend = argv[2];
    opts.speculative = 0;
    if (projector) opts.mmproj_file = adapter.c_str();
    else opts.drafter_file = adapter.c_str();
    flyx_error error{};
    auto* engine = flyx_load(argv[1], &opts, &error);
    check(!engine && std::string(error.message).find("LoRA adapter requires --lora") != std::string::npos,
          "LoRA supplied as an optional companion is refused even in plain decoding");
    flyx_unload(engine);
  }
  check_handle_lifetime(argv[1], argv[2]);
  check_call_or_json(argv[1], argv[2]);
  check_workload(argv[1], argv[2]);
  std::string err;
  const Prompt own = prompt_of(argv[1], argv[2], nullptr, &err);
  check(own.tokens > 0, "a chat request with the file's template: " + std::to_string(own.tokens) + " prompt tokens " +
                            err);
  err.clear();
  const Prompt over = prompt_of(argv[1], argv[2], kTemplate, &err);
  check(over.tokens > 0 && over.tokens == over.override_ids && over.tokens != own.tokens,
        "chat_template in the load options renders the request (" + std::to_string(over.tokens) +
            " prompt tokens, the override's text " + std::to_string(over.override_ids) + ") " + err);
  // API v7: flyx_capture_activations + flyx_capture_result_free
  {
    flyx_load_options o{};
    o.max_ctx = 256;
    o.backend = argv[2];
    o.speculative = 0;
    flyx_error e{};
    flyx_engine* eng = flyx_load(argv[1], &o, &e);
    check(eng != nullptr, std::string("capture C API load: ") + e.message);
    if (eng) {
      flyx_session* s = flyx_session_new(eng);
      check(s != nullptr, "capture C API session");
      if (s) {
        const flyx_capture_hook hooks[3] = {
            {0, "linear_attn.out_proj", 1, 1},
            {3, "self_attn.o_proj", 1, 1},
            {0, "mlp.down_proj", 0, 1},
        };
        const int32_t positions[2] = {-2, -1};
        flyx_capture_req cap{};
        cap.hooks = hooks;
        cap.n_hooks = 3;
        cap.positions = positions;
        cap.n_positions = 2;
        cap.no_prefix_reuse = 0;

        flyx_request rq{};
        rq.text = "The quick brown fox jumps over the lazy dog";
        flyx_capture_result* res = nullptr;
        flyx_usage u{};
        const int rc = flyx_capture_activations(s, &rq, &cap, &res, &u, &e);
        check(rc == 0 && res != nullptr, std::string("flyx_capture_activations succeeds: ") + e.message);
        if (res) {
          check(res->n_tensors == 5 && res->n_positions == 2 && res->prompt_tokens >= 2 &&
                    res->positions[0] == res->prompt_tokens - 2 && res->positions[1] == res->prompt_tokens - 1 &&
                    u.new_tokens == 0 && u.prompt_tokens == res->prompt_tokens,
                "capture C API returns 5 tensors at [-2,-1] with 0 decoded tokens");
          bool all_finite = true, any_nonzero = false;
          for (int32_t i = 0; i < res->n_tensors; ++i) {
            const flyx_capture_tensor& t = res->tensors[i];
            check(t.rows == 2 && t.cols > 0 && t.data != nullptr && t.name != nullptr,
                  std::string("capture C API tensor ") + (t.name ? t.name : "<null>"));
            for (int32_t k = 0; k < t.rows * t.cols; ++k) {
              if (!std::isfinite(t.data[k])) all_finite = false;
              if (t.data[k] != 0.f) any_nonzero = true;
            }
          }
          check(all_finite && any_nonzero, "capture C API tensors are finite and non-zero");
          flyx_capture_result_free(res);
        }
        // Invalid requests: null args, unknown projection, out-of-range position
        flyx_capture_result* bad = nullptr;
        check(flyx_capture_activations(nullptr, &rq, &cap, &bad, nullptr, &e) != 0 && bad == nullptr,
              "flyx_capture_activations rejects null session");
        const flyx_capture_hook bad_hk = {0, "no_such_proj", 1, 0};
        flyx_capture_req bad_cap{&bad_hk, 1, positions, 2, 0};
        check(flyx_capture_activations(s, &rq, &bad_cap, &bad, nullptr, &e) != 0 && bad == nullptr,
              "flyx_capture_activations rejects unknown projection");
        const int32_t bad_pos = 9999;
        flyx_capture_req bad_pos_cap{hooks, 1, &bad_pos, 1, 0};
        check(flyx_capture_activations(s, &rq, &bad_pos_cap, &bad, nullptr, &e) != 0 && bad == nullptr,
              "flyx_capture_activations rejects out-of-range position");
        flyx_capture_result_free(nullptr);
        flyx_session_free(s);
      }
      flyx_unload(eng);
    }
  }
  // API v8: flyx_request logprobs/top_logprobs + flyx_score / flyx_score_result_free
  {
    flyx_load_options o{};
    o.max_ctx = 256;
    o.backend = argv[2];
    o.speculative = 0;
    flyx_error e{};
    flyx_engine* eng = flyx_load(argv[1], &o, &e);
    check(eng != nullptr, std::string("logprobs/score C API load: ") + e.message);
    if (eng) {
      flyx_session* s = flyx_session_new(eng);
      check(s != nullptr, "logprobs/score C API session");
      if (s) {
        const char* prompt = "The quick brown fox jumps";
        // 1. Plain generation with logprobs=0 -> ev->logprobs == nullptr
        std::vector<int32_t> toks_off;
        bool saw_non_null_lp = false;
        auto cb_off = [](const flyx_event* ev, void* user) -> int {
          auto* st = static_cast<std::pair<std::vector<int32_t>*, bool*>*>(user);
          if (ev->kind == FLYX_EVENT_TEXT) {
            if (ev->logprobs != nullptr) *st->second = true;
            st->first->insert(st->first->end(), ev->tokens, ev->tokens + ev->n_tokens);
          }
          return 0;
        };
        flyx_request rq_off{};
        rq_off.text = prompt;
        rq_off.max_new_tokens = 8;
        rq_off.ignore_eos = 1;
        std::pair<std::vector<int32_t>*, bool*> st_off{&toks_off, &saw_non_null_lp};
        check(flyx_generate(s, &rq_off, cb_off, &st_off, nullptr, &e) == 0 && toks_off.size() == 8 && !saw_non_null_lp,
              "flyx_generate logprobs=0 yields ev->logprobs == nullptr");

        // 2. Generation with logprobs=1, top_logprobs=5 -> exact same tokens + valid logprobs
        struct LpCap {
          std::vector<int32_t> toks;
          std::vector<flyx_token_logprob> lps;
          bool missing = false;
        } cap_on;
        auto cb_on = [](const flyx_event* ev, void* user) -> int {
          auto* st = static_cast<LpCap*>(user);
          if (ev->kind == FLYX_EVENT_TEXT && ev->n_tokens > 0) {
            if (!ev->logprobs) {
              st->missing = true;
            } else {
              st->lps.insert(st->lps.end(), ev->logprobs, ev->logprobs + ev->n_tokens);
            }
            st->toks.insert(st->toks.end(), ev->tokens, ev->tokens + ev->n_tokens);
          }
          return 0;
        };
        flyx_request rq_on = rq_off;
        rq_on.logprobs = 1;
        rq_on.top_logprobs = 5;
        check(flyx_generate(s, &rq_on, cb_on, &cap_on, nullptr, &e) == 0 && !cap_on.missing &&
                  cap_on.toks == toks_off && cap_on.lps.size() == toks_off.size(),
              "flyx_generate logprobs=1 top_logprobs=5 keeps identical tokens and populates ev->logprobs");
        bool lp_valid = true;
        for (const auto& lp : cap_on.lps) {
          if (!std::isfinite(lp.logprob) || lp.logprob > 1e-5f || lp.n_top != 5) lp_valid = false;
          for (int k = 0; k < lp.n_top; ++k) {
            if (!std::isfinite(lp.top_logprobs[k]) || lp.top_ids[k] < 0) lp_valid = false;
            if (k > 0 && lp.top_logprobs[k] > lp.top_logprobs[k - 1] + 1e-6f) lp_valid = false;
          }
          if (lp.n_top > 0 && lp.logprob > lp.top_logprobs[0] + 1e-5f) lp_valid = false;
        }
        check(lp_valid, "flyx_generate logprobs are finite, <= 0, and top_logprobs sorted descending");

        // Invalid logprobs combinations rejected
        flyx_request rq_bad = rq_off;
        rq_bad.logprobs = 0;
        rq_bad.top_logprobs = 5;
        check(flyx_generate(s, &rq_bad, nullptr, nullptr, nullptr, &e) != 0,
              "flyx_generate rejects top_logprobs > 0 when logprobs == 0");
        rq_bad.logprobs = 1;
        rq_bad.top_logprobs = FLYX_MAX_TOP_LOGPROBS + 1;
        check(flyx_generate(s, &rq_bad, nullptr, nullptr, nullptr, &e) != 0,
              "flyx_generate rejects top_logprobs > FLYX_MAX_TOP_LOGPROBS");

        // 3. flyx_score on generated tokens -> exact parity with generation logprobs + warm prefix reuse
        flyx_request score_prompt{};
        score_prompt.text = prompt;
        flyx_score_req sreq{};
        sreq.continuation_tokens = cap_on.toks.data();
        sreq.n_continuation_tokens = int32_t(cap_on.toks.size());
        sreq.top_logprobs = 5;
        sreq.no_prefix_reuse = 1;
        flyx_score_result* sres = nullptr;
        flyx_usage su{};
        e = {};
        const int src = flyx_score(s, &score_prompt, &sreq, &sres, &su, &e);
        check(src == 0 && sres != nullptr, std::string("flyx_score cold succeeds: ") + e.message);
        if (sres) {
          check(sres->n_tokens == int32_t(cap_on.toks.size()) && sres->reused_tokens == 0 && sres->prompt_tokens > 0 &&
                    su.new_tokens == 0 && su.prompt_tokens == sres->prompt_tokens,
                "flyx_score cold populates metadata and usage");
          double sum_check = 0.0;
          double max_diff = 0.0;
          bool top_ok = true;
          for (int32_t i = 0; i < sres->n_tokens; ++i) {
            check(sres->token_ids[i] == cap_on.toks[size_t(i)], "flyx_score token_id matches");
            sum_check += double(sres->logprobs[i].logprob);
            max_diff = std::max(max_diff, std::fabs(double(sres->logprobs[i].logprob) -
                                                    double(cap_on.lps[size_t(i)].logprob)));
            if (sres->logprobs[i].n_top != cap_on.lps[size_t(i)].n_top) top_ok = false;
            for (int k = 0; top_ok && k < sres->logprobs[i].n_top; ++k) {
              if (sres->logprobs[i].top_ids[k] != cap_on.lps[size_t(i)].top_ids[k] ||
                  std::fabs(double(sres->logprobs[i].top_logprobs[k]) -
                            double(cap_on.lps[size_t(i)].top_logprobs[k])) > 1e-5)
                top_ok = false;
            }
          }
          check(max_diff < 1e-5 && top_ok,
                "flyx_score matches generation logprobs & top_logprobs (max_diff=" + std::to_string(max_diff) + ")");
          check(std::fabs(sres->sum_logprob - sum_check) < 1e-5 &&
                    std::fabs(sres->mean_logprob - sum_check / double(sres->n_tokens)) < 1e-5,
                "flyx_score sum_logprob and mean_logprob are consistent");
          flyx_score_result_free(sres);
        }

        // Repeat with prefix reuse -> reused_tokens == prompt_tokens (exercises score_head!)
        sreq.no_prefix_reuse = 0;
        flyx_score_result* sres_warm = nullptr;
        e = {};
        check(flyx_score(s, &score_prompt, &sreq, &sres_warm, nullptr, &e) == 0 && sres_warm != nullptr,
              std::string("flyx_score warm succeeds: ") + e.message);
        if (sres_warm) {
          double warm_diff = 0.0;
          for (int32_t i = 0; i < sres_warm->n_tokens; ++i)
            warm_diff = std::max(warm_diff, std::fabs(double(sres_warm->logprobs[i].logprob) -
                                                      double(cap_on.lps[size_t(i)].logprob)));
          check(sres_warm->reused_tokens == sres_warm->prompt_tokens && warm_diff < 1e-5,
                "flyx_score warm reuses full prompt via score_head (reused=" +
                    std::to_string(sres_warm->reused_tokens) + "/" + std::to_string(sres_warm->prompt_tokens) +
                    ", max_diff=" + std::to_string(warm_diff) + ")");
          flyx_score_result_free(sres_warm);
        }

        // Text continuation
        flyx_score_req treq{};
        treq.continuation = " over the lazy dog";
        treq.top_logprobs = 3;
        flyx_score_result* tres = nullptr;
        e = {};
        check(flyx_score(s, &score_prompt, &treq, &tres, nullptr, &e) == 0 && tres != nullptr && tres->n_tokens > 0 &&
                  std::isfinite(tres->sum_logprob),
              std::string("flyx_score text continuation succeeds: ") + e.message);
        flyx_score_result_free(tres);

        // Invalid flyx_score calls
        flyx_score_result* bad = nullptr;
        check(flyx_score(nullptr, &score_prompt, &sreq, &bad, nullptr, &e) != 0 && bad == nullptr,
              "flyx_score rejects null session");
        flyx_score_req both_req{};
        both_req.continuation = "hi";
        both_req.continuation_tokens = cap_on.toks.data();
        both_req.n_continuation_tokens = 1;
        check(flyx_score(s, &score_prompt, &both_req, &bad, nullptr, &e) != 0 && bad == nullptr,
              "flyx_score rejects both continuation and continuation_tokens");
        flyx_score_req none_req{};
        check(flyx_score(s, &score_prompt, &none_req, &bad, nullptr, &e) != 0 && bad == nullptr,
              "flyx_score rejects missing continuation");
        flyx_score_req bad_top = sreq;
        bad_top.top_logprobs = FLYX_MAX_TOP_LOGPROBS + 1;
        check(flyx_score(s, &score_prompt, &bad_top, &bad, nullptr, &e) != 0 && bad == nullptr,
              "flyx_score rejects top_logprobs > 20");
        flyx_score_result_free(nullptr);
        flyx_session_free(s);
      }
      flyx_unload(eng);
    }
  }
  return flyx::test::finish("capi_test");
}
