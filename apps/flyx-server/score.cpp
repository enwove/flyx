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

void handle_score(Server* s, const httplib::Request& req, httplib::Response& res) {
  const RequestLog::Arrival arrival;
  if (!require_auth(*s, req, res)) return;
  ojson body;
  if (!parse_json_object(req, res, &body)) return;

  Request in;
  const char* input_what = "prompt";
  std::string err;
  if (!parse_prefill_prompt(s, req, body, "score", &in, &input_what, &err)) {
    return send_openai_error(res, 400, err);
  }

  const bool has_cont = json_has(body, "continuation");
  const bool has_cont_tokens = json_has(body, "continuation_tokens");
  const bool has_conts = json_has(body, "continuations");
  const bool has_cont_tokens_list = json_has(body, "continuation_tokens_list");
  if (int(has_cont) + int(has_cont_tokens) + int(has_conts) + int(has_cont_tokens_list) != 1) {
    return send_openai_error(
        res, 400,
        "specify exactly one of 'continuation', 'continuation_tokens', 'continuations', or 'continuation_tokens_list'");
  }
  const bool is_batch = has_conts || has_cont_tokens_list;

  ScoreSpec spec;
  spec.no_prefix_reuse = !in.prefix_reuse;
  if (json_has(body, "top_logprobs")) {
    int32_t tk = 0;
    if (!parse_int32_value(body["top_logprobs"], &tk) || tk < 0 || tk > FLYX_MAX_TOP_LOGPROBS) {
      return send_openai_error(
          res, 400, "top_logprobs must be an integer between 0 and " + std::to_string(FLYX_MAX_TOP_LOGPROBS));
    }
    spec.top_logprobs = tk;
  }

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
  Collected c;
  if (!run_openai_job(s, req, res, std::move(in), "score", "score-", body, arrival, input_what, &ad, &c)) return;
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
