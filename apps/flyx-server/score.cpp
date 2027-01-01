// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Teacher-forcing continuation scoring endpoint: POST /v1/score.
#include <cstdint>
#include <new>
#include <string>
#include <vector>

#include "apps/flyx-server/openai_chat.h"
#include "apps/flyx-server/server.h"
#include "core/exec/score.h"

namespace flyx::server {
namespace {

ojson continuation_result_json(const Tokenizer& tok, const ScoreContinuationResult& cr) {
  ojson toks = ojson::array();
  for (const auto& e : cr.tokens) toks.push_back(format_token_logprob_json(tok, e, /*include_id=*/true));
  return {{"sum_logprob", cr.sum_logprob}, {"mean_logprob", cr.mean_logprob}, {"tokens", std::move(toks)}};
}

// The texts of `continuations`, or the token arrays of `continuation_tokens_list`: a non-empty array of `what`, at most
// kMaxScoreContinuations of them.
bool is_continuation_list(const ojson& arr, const std::string& key, const char* what, std::string* err) {
  if (!arr.is_array() || arr.empty()) return *err = key + " must be a non-empty array of " + what, false;
  if (arr.size() > kMaxScoreContinuations)
    return *err = key + " supports at most " + std::to_string(kMaxScoreContinuations) + " entries", false;
  return true;
}

// What to score, in one of its four forms: texts go to `in`, tokens to `spec`.
bool parse_continuations(const ojson& body, Request* in, ScoreSpec* spec, std::string* err) {
  int forms = 0;
  for (const char* key : {"continuation", "continuation_tokens", "continuations", "continuation_tokens_list"})
    forms += json_has(body, key);
  if (forms != 1)
    return *err = "specify exactly one of 'continuation', 'continuation_tokens', 'continuations', or "
                  "'continuation_tokens_list'",
           false;
  const auto text = [&](const ojson& v, const char* refusal) {
    if (!v.is_string() || v.get<std::string>().empty()) return *err = refusal, false;
    in->score_text_continuations.push_back(v.get<std::string>());
    return true;
  };
  const auto tokens = [&](const ojson& v, const char* name, size_t most) {
    std::vector<int32_t> c;
    if (!parse_token_array(v, name, most, &c, err)) return false;
    spec->continuations.push_back(std::move(c));
    return true;
  };
  if (json_has(body, "continuation")) return text(body["continuation"], "continuation must be a non-empty string");
  if (json_has(body, "continuation_tokens"))
    return tokens(body["continuation_tokens"], "continuation_tokens", kMaxScoreTotalTokens);
  if (json_has(body, "continuations")) {
    const ojson& arr = body["continuations"];
    if (!is_continuation_list(arr, "continuations", "non-empty strings", err)) return false;
    for (const ojson& v : arr)
      if (!text(v, "each entry in continuations must be a non-empty string")) return false;
    return true;
  }
  const ojson& arr = body["continuation_tokens_list"];
  if (!is_continuation_list(arr, "continuation_tokens_list", "token arrays", err)) return false;
  size_t total = 0;
  for (const ojson& v : arr) {
    if (total >= kMaxScoreTotalTokens)
      return *err = "continuation_tokens_list total tokens must not exceed " + std::to_string(kMaxScoreTotalTokens),
             false;
    if (!tokens(v, "continuation_tokens_list[]", kMaxScoreTotalTokens - total)) return false;
    total += spec->continuations.back().size();
  }
  return true;
}

// The answer: the one continuation's figures beside the usage, or `results`, one of each.
ojson score_json(const Tokenizer& tok, const std::string& model, const ScoreResult& sr, bool many) {
  ojson out = {{"model", model},
               {"usage",
                {{"prompt_tokens", sr.prompt_tokens},
                 {"cached_tokens", sr.cached_tokens},
                 {"scored_tokens", sr.scored_tokens}}}};
  if (!many) {
    out.update(continuation_result_json(tok, sr.results[0]));
    return out;
  }
  ojson& results = out["results"] = ojson::array();
  for (const auto& cr : sr.results) results.push_back(continuation_result_json(tok, cr));
  return out;
}

void handle_score(Server* s, const httplib::Request& req, httplib::Response& res) {
  const RequestLog::Arrival arrival;
  ojson body;
  if (!read_body(*s, req, res, &body)) return;

  Request in;
  ScoreSpec spec;
  const char* input_what = "prompt";
  std::string err;
  if (!parse_prefill_prompt(s, req, body, "score", &in, &input_what, &err) ||
      !parse_continuations(body, &in, &spec, &err))
    return send_openai_error(res, 400, err);
  spec.no_prefix_reuse = !in.prefix_reuse;
  if (json_has(body, "top_logprobs") &&
      (!parse_int32_value(body["top_logprobs"], &spec.top_logprobs) || spec.top_logprobs < 0 ||
       spec.top_logprobs > FLYX_MAX_TOP_LOGPROBS))
    return send_openai_error(
        res, 400, "top_logprobs must be an integer between 0 and " + std::to_string(FLYX_MAX_TOP_LOGPROBS));
  in.score = std::move(spec);

  AdmittedJob ad;
  Collected c;
  if (!run_openai_job(s, req, res, std::move(in), "score", "score-", body, arrival, input_what, &ad, &c)) return;
  if (!c.result.score || c.result.score->results.empty())
    return send_openai_error(res, 500, "score produced no result", "server_error");
  const bool many = json_has(body, "continuations") || json_has(body, "continuation_tokens_list");
  try {
    send_json(res, 200, score_json(ad.served.sched->tokenizer(), ad.served.name, *c.result.score, many));
  } catch (const std::bad_alloc&) {
    send_openai_error(res, 500, "out of memory serializing score response", "server_error");
  }
}

}  // namespace

void add_score_routes(httplib::Server& http, Server* s) {
  http.Post("/v1/score", [s](const httplib::Request& q, httplib::Response& r) { handle_score(s, q, r); });
}

}  // namespace flyx::server
