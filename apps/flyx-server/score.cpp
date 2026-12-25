// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Teacher-forcing continuation scoring endpoint: POST /v1/score.
#include <climits>
#include <cstdint>
#include <string>
#include <vector>

#include "apps/flyx-server/openai_chat.h"
#include "apps/flyx-server/server.h"
#include "core/exec/score.h"

namespace flyx::server {
namespace {

bool parse_int32_value(const ojson& v, int32_t* out) {
  if (v.is_boolean()) return false;
  if (v.is_number_unsigned()) {
    const uint64_t x = v.get<uint64_t>();
    if (x > static_cast<uint64_t>(INT32_MAX)) return false;
    *out = static_cast<int32_t>(x);
    return true;
  }
  if (v.is_number_integer()) {
    const int64_t x = v.get<int64_t>();
    if (x < INT32_MIN || x > INT32_MAX) return false;
    *out = static_cast<int32_t>(x);
    return true;
  }
  return false;
}

bool parse_token_array(const ojson& arr, const char* name, size_t max_len, std::vector<int32_t>* out,
                       std::string* err) {
  if (!arr.is_array() || arr.empty()) {
    *err = std::string(name) + " must be a non-empty array of non-negative integers";
    return false;
  }
  if (max_len > 0 && arr.size() > max_len) {
    *err = std::string(name) + " exceeds maximum length of " + std::to_string(max_len);
    return false;
  }
  out->clear();
  out->reserve(arr.size());
  for (const auto& elem : arr) {
    int32_t id = 0;
    if (!parse_int32_value(elem, &id) || id < 0) {
      *err = std::string(name) + " entries must be non-negative 32-bit integers";
      return false;
    }
    out->push_back(id);
  }
  return true;
}

void send_score_job_error(httplib::Response& res, const JobEvent& ev, const char* what) {
  const ClassifiedJobError c = classify_job_error(ev);
  if (c.kind == ClassifiedJobError::Kind::kContextLength) {
    send_openai_error(res, c.status,
                      "This model's maximum context length is " + std::to_string(ev.prompt_limit) +
                          " tokens. However, your " + what + " resulted in " + std::to_string(ev.prompt_tokens) +
                          " tokens. Please reduce the length of the " + what + ".",
                      c.openai_type, what, "context_length_exceeded");
    return;
  }
  send_openai_error(res, c.status, ev.text, c.openai_type);
}

ojson continuation_result_json(const Tokenizer& tok, const ScoreContinuationResult& cr) {
  ojson toks = ojson::array();
  for (const auto& e : cr.tokens) toks.push_back(format_token_logprob_json(tok, e, /*include_id=*/true));
  return {{"sum_logprob", cr.sum_logprob}, {"mean_logprob", cr.mean_logprob}, {"tokens", std::move(toks)}};
}

void handle_score(Server* s, const httplib::Request& req, httplib::Response& res) {
  const RequestLog::Arrival arrival;
  if (!require_auth(*s, req, res)) return;
  ojson body;
  if (!parse_json_object(req, res, &body)) return;

  auto present = [&](const char* key) {
    const auto it = body.find(key);
    return it != body.end() && !it->is_null();
  };

  const bool has_prompt_tokens = present("prompt_tokens");
  const bool has_prompt = present("prompt");
  const bool has_messages = present("messages");
  if (int(has_prompt_tokens) + int(has_prompt) + int(has_messages) != 1) {
    return send_openai_error(res, 400, "specify exactly one of 'prompt_tokens', 'prompt', or 'messages'");
  }

  const bool has_cont = present("continuation");
  const bool has_cont_tokens = present("continuation_tokens");
  const bool has_conts = present("continuations");
  const bool has_cont_tokens_list = present("continuation_tokens_list");
  if (int(has_cont) + int(has_cont_tokens) + int(has_conts) + int(has_cont_tokens_list) != 1) {
    return send_openai_error(
        res, 400,
        "specify exactly one of 'continuation', 'continuation_tokens', 'continuations', or 'continuation_tokens_list'");
  }
  const bool is_batch = has_conts || has_cont_tokens_list;

  Request in;
  in.label = "score";
  in.session_key = session_key(req, &body);
  in.split_output = false;
  in.gen.prefill_only = true;
  in.gen.max_new_tokens = 0;

  std::string err;
  const char* input_what = "prompt";
  if (has_prompt_tokens) {
    input_what = "prompt_tokens";
    in.chat = false;
    if (!parse_token_array(body["prompt_tokens"], "prompt_tokens", 0, &in.tokens, &err)) {
      return send_openai_error(res, 400, err);
    }
  } else if (has_prompt) {
    input_what = "prompt";
    in.chat = false;
    if (!body["prompt"].is_string() || body["prompt"].get<std::string>().empty()) {
      return send_openai_error(res, 400, "prompt must be a non-empty string");
    }
    in.text = body["prompt"].get<std::string>();
  } else {
    input_what = "messages";
    in.chat = true;
    if (!parse_openai_chat_prompt(s, body, &in, &err)) {
      return send_openai_error(res, 400, err);
    }
  }

  ScoreSpec spec;
  if (present("top_logprobs")) {
    int32_t tk = 0;
    if (!parse_int32_value(body["top_logprobs"], &tk) || tk < 0 || tk > FLYX_MAX_TOP_LOGPROBS) {
      return send_openai_error(
          res, 400, "top_logprobs must be an integer between 0 and " + std::to_string(FLYX_MAX_TOP_LOGPROBS));
    }
    spec.top_logprobs = tk;
  }

  bool prefix_reuse = true;
  if (!read_optional_bool(body, "prefix_reuse", &prefix_reuse, &err)) {
    return send_openai_error(res, 400, err);
  }
  in.prefix_reuse = prefix_reuse;
  spec.no_prefix_reuse = !prefix_reuse;

  if (has_cont) {
    if (!body["continuation"].is_string() || body["continuation"].get<std::string>().empty()) {
      return send_openai_error(res, 400, "continuation must be a non-empty string");
    }
    in.score_text_continuations.push_back(body["continuation"].get<std::string>());
  } else if (has_cont_tokens) {
    std::vector<int32_t> c;
    if (!parse_token_array(body["continuation_tokens"], "continuation_tokens", kMaxScoreTotalTokens, &c, &err)) {
      return send_openai_error(res, 400, err);
    }
    spec.continuations.push_back(std::move(c));
  } else if (has_conts) {
    const ojson& arr = body["continuations"];
    if (!arr.is_array() || arr.empty()) {
      return send_openai_error(res, 400, "continuations must be a non-empty array of non-empty strings");
    }
    if (arr.size() > kMaxScoreContinuations) {
      return send_openai_error(
          res, 400, "continuations supports at most " + std::to_string(kMaxScoreContinuations) + " entries");
    }
    in.score_text_continuations.reserve(arr.size());
    for (const auto& elem : arr) {
      if (!elem.is_string() || elem.get<std::string>().empty()) {
        return send_openai_error(res, 400, "each entry in continuations must be a non-empty string");
      }
      in.score_text_continuations.push_back(elem.get<std::string>());
    }
  } else {
    const ojson& arr = body["continuation_tokens_list"];
    if (!arr.is_array() || arr.empty()) {
      return send_openai_error(res, 400, "continuation_tokens_list must be a non-empty array of token arrays");
    }
    if (arr.size() > kMaxScoreContinuations) {
      return send_openai_error(
          res, 400, "continuation_tokens_list supports at most " + std::to_string(kMaxScoreContinuations) + " entries");
    }
    spec.continuations.reserve(arr.size());
    size_t total_cont_tokens = 0;
    for (const auto& elem : arr) {
      if (total_cont_tokens >= kMaxScoreTotalTokens) {
        return send_openai_error(res, 400,
                                 "continuation_tokens_list total tokens must not exceed " +
                                     std::to_string(kMaxScoreTotalTokens));
      }
      std::vector<int32_t> c;
      if (!parse_token_array(elem, "continuation_tokens_list[]", kMaxScoreTotalTokens - total_cont_tokens, &c, &err)) {
        return send_openai_error(res, 400, err);
      }
      total_cont_tokens += c.size();
      spec.continuations.push_back(std::move(c));
    }
  }

  in.score = std::move(spec);

  AdmittedJob ad;
  if (!admit_job(s, res, std::move(in), "score", "score-", false, body, arrival, false, false,
                 [input_what](httplib::Response& r, const JobEvent& ev) { send_score_job_error(r, ev, input_what); },
                 &ad)) {
    return;
  }

  const Collected c = collect(ad.job, req, ad.rec.get());
  if (!c.ok) return send_score_job_error(res, c.failure, input_what);
  if (c.result.usage.finish_reason == FLYX_FINISH_CANCEL) {
    return send_openai_error(res, c.superseded ? 409 : 503, c.superseded ? kSupersededMessage : kCancelledMessage,
                             c.superseded ? "conflict_error" : "server_error");
  }
  if (!c.result.score || c.result.score->results.empty()) {
    return send_openai_error(res, 500, "score produced no result", "server_error");
  }

  const ScoreResult& sr = *c.result.score;
  const Tokenizer& tok = ad.served.sched->tokenizer();
  try {
    ojson usage = {{"prompt_tokens", sr.prompt_tokens},
                   {"cached_tokens", sr.cached_tokens},
                   {"scored_tokens", sr.scored_tokens}};

    if (!is_batch) {
      ojson out = continuation_result_json(tok, sr.results[0]);
      ojson resp = {{"model", ad.served.name},
                    {"usage", std::move(usage)},
                    {"sum_logprob", out["sum_logprob"]},
                    {"mean_logprob", out["mean_logprob"]},
                    {"tokens", std::move(out["tokens"])}};
      return send_json(res, 200, resp);
    }

    ojson results = ojson::array();
    for (const auto& cr : sr.results) results.push_back(continuation_result_json(tok, cr));
    ojson resp = {{"model", ad.served.name}, {"usage", std::move(usage)}, {"results", std::move(results)}};
    return send_json(res, 200, resp);
  } catch (const std::bad_alloc&) {
    return send_openai_error(res, 500, "out of memory serializing score response", "server_error");
  }
}

}  // namespace

void add_score_routes(httplib::Server& http, Server* s) {
  http.Post("/v1/score", [s](const httplib::Request& q, httplib::Response& r) { handle_score(s, q, r); });
}

}  // namespace flyx::server
