// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "apps/flyx-cli/bench_url.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "apps/common/numbers.h"
#include "core/exec/request.h"
#include "core/hub/sha256.h"
#include "core/os/os.h"
#include "httplib/httplib.h"
#include "nlohmann/json.hpp"

namespace flyx::bench {
namespace {

using nlohmann::json;
using std::runtime_error;

// All adapters take the same IDs and skip rendering. Basalt's resident GEN adapter speaks
// the same token stream as flyx. Never use times or throughput reported by a server.
void prepare(httplib::Request& req, const std::string& api, const std::vector<int32_t>& ids, int n) {
  req.method = "POST";
  req.set_header("Content-Type", "application/json");
  req.set_header("Accept", "text/event-stream");
  if (api == "sglang") {
    req.path = "/generate";
    const json sampling = {{"max_new_tokens", n}, {"temperature", 0}, {"stream_interval", 1}, {"ignore_eos", true}};
    std::random_device random;
    req.body = json{{"input_ids", ids}, {"stream", true}, {"sampling_params", sampling},
                    {"cache_salt", std::to_string(random()) + "-" + std::to_string(random())}}.dump();
  } else if (api == "llamacpp") {
    req.path = "/completion";
    // By default the closing frame echoes the entire decoded prompt, even for a 256K input.
    req.body = json{{"prompt", ids}, {"stream", true}, {"temperature", 0}, {"top_k", 1}, {"n_predict", n},
                    {"response_fields", {"stop", "stop_type", "truncated", "tokens", "tokens_evaluated",
                                         "tokens_predicted", "timings"}},
                    {"ignore_eos", true}, {"return_tokens", true}, {"cache_prompt", false}}.dump();
  } else {
    req.path = "/v1/completions";
    // A model's default sampling profile can apply penalties even at temperature zero.
    req.body = json{{"prompt", ids}, {"stream", true}, {"temperature", 0}, {"max_tokens", n},
                    {"presence_penalty", 0}, {"frequency_penalty", 0},
                    {"ignore_eos", true}, {"prefix_reuse", false}, {"return_token_ids", true},
                    {"stream_options", {{"include_usage", true}}}}.dump();
  }
}

void check_count(const json& obj, const char* field, size_t expected) {
  if (!obj.contains(field) || !obj.at(field).is_number_integer() || obj.at(field) != expected)
    throw runtime_error(std::string("expected ") + field + "=" + std::to_string(expected) +
                        ", got " + (obj.contains(field) ? obj.at(field).dump() : "no count"));
}

struct Reply {
  const std::string& api;
  size_t prompt, limit;
  std::vector<int32_t> ids;
  std::vector<std::pair<size_t, double>> arrivals;  // cumulative tokens, ms after sending
  bool finished = false, usage = false, done = false;

  Reply(const std::string& api, size_t prompt, size_t limit) : api(api), prompt(prompt), limit(limit) {}

  void finish(bool length) {
    if (finished || !length || ids.size() != limit)
      throw runtime_error("expected a single length finish after " + std::to_string(limit) +
                          " token IDs, received " + std::to_string(ids.size()));
    finished = true;
  }

  void append(const json& tokens, double ms, size_t skip = 0) {
    if (!tokens.is_array() || tokens.size() < skip || tokens.size() - skip > limit - ids.size())
      throw runtime_error("invalid token ID count");
    for (size_t i = 0; i < tokens.size(); ++i) {
      const json& token = tokens[i];
      if (!token.is_number_integer() || token.get<int64_t>() < 0 || token.get<int64_t>() > INT32_MAX)
        throw runtime_error("invalid token ID");
      if (i < skip) {
        if (token != ids[i]) throw runtime_error("output prefix changed during streaming");
      } else {
        ids.push_back(token.get<int32_t>());
      }
    }
    if (tokens.size() > skip) arrivals.emplace_back(ids.size(), ms);
  }

  void event(std::string_view data, double ms) {
    if (done) throw runtime_error("data after [DONE]");
    if (data == "[DONE]") {
      done = true;
      return;
    }
    const json j = json::parse(data);
    if (!j.is_object()) throw runtime_error("expected a JSON object");
    if (j.contains("error")) throw runtime_error(j.at("error").dump());
    if (api == "llamacpp") {
      if (j.contains("tokens")) append(j.at("tokens"), ms);
      if (j.value("stop", false)) {
        if (j.at("truncated") != false) throw runtime_error("truncated prompt");
        check_count(j, "tokens_evaluated", prompt);
        check_count(j, "tokens_predicted", limit);
        // tokens_cached includes this request. Only timings.cache_n counts reused tokens.
        check_count(j.at("timings"), "cache_n", 0);
        usage = true;
        finish(j.at("stop_type") == "limit");
      }
    } else if (api == "sglang") {
      const auto& meta = j.at("meta_info");
      const auto& tokens = j.at("output_ids");
      // Depending on the server's streaming mode, output_ids is a delta or the whole prefix.
      const size_t skip = meta.at("completion_tokens") == tokens.size() ? ids.size() : 0;
      append(tokens, ms, skip);
      check_count(meta, "completion_tokens", ids.size());
      if (meta.contains("finish_reason") && !meta.at("finish_reason").is_null()) {
        check_count(meta, "prompt_tokens", prompt);
        check_count(meta, "cached_tokens", 0);
        usage = true;
        const auto& reason = meta.at("finish_reason");
        finish(reason.at("type") == "length");
        if (reason.contains("length")) check_count(reason, "length", limit);
      }
    } else {
      const auto& choices = j.at("choices");
      if (!choices.is_array() || choices.size() > 1) throw runtime_error("expected a single completion");
      if (!choices.empty()) {
        const auto& c = choices.front();
        if (c.contains("token_ids")) append(c.at("token_ids"), ms);
        if (c.contains("finish_reason") && !c.at("finish_reason").is_null())
          finish(c.at("finish_reason") == "length");
      }
      if (j.contains("usage") && !j.at("usage").is_null()) {
        const auto& u = j.at("usage");
        check_count(u, "prompt_tokens", prompt);
        check_count(u, "completion_tokens", limit);
        check_count(u.at("prompt_tokens_details"), "cached_tokens", 0);
        usage = true;
      }
    }
  }

  json metrics(double end) const {
    if (!finished || !usage || ids.size() != limit || (!done && api != "llamacpp"))
      throw runtime_error("incomplete stream: expected length finish, usage and " + std::to_string(limit) +
                          " token IDs, received " + std::to_string(ids.size()));
    const double first = arrivals.front().second, last = arrivals.back().second;
    if (last <= first) throw runtime_error("all tokens arrived together; no measurable streaming interval");
    // GenAI-Bench's TPOT includes stream finalization. Keep the first-to-last ID rate separately.
    const double tpot = (end - first) / double(limit - 1);
    return {{"prompt_tokens", prompt}, {"cached_tokens", 0}, {"completion_tokens", limit},
            {"ttft_ms", first}, {"last_token_ms", last}, {"e2e_ms", end}, {"tpot_ms", tpot},
            {"output_tok_s", 1000.0 / tpot}, {"decode_ms", last - first},
            {"decode_tok_s", apps::decode_rate(int(limit), last - first)},
            {"ids", ids}, {"arrivals", arrivals}};
  }
};

json request(httplib::Client& client, const std::string& api, const std::vector<int32_t>& ids, int n) {
  httplib::Request req;
  prepare(req, api, ids, n);
  httplib::Response res;
  httplib::Error error;
  Reply reply(api, ids.size(), size_t(n));
  std::string line, failure;
  double start = 0;
  req.content_receiver = [&](const char* bytes, size_t length, uint64_t, uint64_t) {
    const double ms = os::now_ms() - start;
    if (res.status != 200) {
      failure.append(bytes, std::min(length, size_t(512) - failure.size()));
      return true;
    }
    // These services send one JSON object per data line. A network read may split a
    // line or contain several. Timestamp all complete lines at the read, before parsing.
    try {
      std::string_view chunk(bytes, length);
      while (!chunk.empty()) {
        const size_t nl = chunk.find('\n');
        line.append(chunk.substr(0, nl));
        if (nl == std::string_view::npos) break;
        if (line.starts_with("data:")) {
          const size_t a = line.find_first_not_of(" \t\r", 5);
          if (a != std::string::npos)
            reply.event(std::string_view(line).substr(a, line.find_last_not_of(" \t\r") - a + 1), ms);
        }
        line.clear();
        chunk.remove_prefix(nl + 1);
      }
      return true;
    } catch (const std::exception& ex) {
      failure = ex.what();
      return false;
    }
  };
  start = os::now_ms();
  const bool ok = client.send(req, res, error);
  const double end = os::now_ms() - start;
  if (res.status > 0 && res.status != 200) throw runtime_error("HTTP " + std::to_string(res.status) + " " + failure);
  if (!failure.empty()) throw runtime_error(failure);
  if (!ok) throw runtime_error(httplib::to_string(error));
  if (!line.empty()) throw runtime_error("incomplete event at end of stream");
  return reply.metrics(end);
}

double median(const json& rows, const char* key) {
  std::vector<double> values;
  for (const auto& row : rows) values.push_back(row.at(key).get<double>());
  std::sort(values.begin(), values.end());
  return (values[(values.size() - 1) / 2] + values[values.size() / 2]) * 0.5;
}

}  // namespace

json measure(const Server& server, const std::vector<Request>& prompts, int n) {
  std::string url = server.url;
  if (url.ends_with('/')) url.pop_back();
  if (!url.starts_with("http://") || url.size() <= 7 || url.find_first_of("/@?# \t\r\n", 7) != std::string::npos)
    throw runtime_error("expected an HTTP server origin, e.g. http://127.0.0.1:8080");
  const auto& api = server.api;
  if (api != "flyx" && api != "basalt" && api != "sglang" && api != "llamacpp")
    throw runtime_error("--api must be flyx, basalt, sglang or llamacpp");
  httplib::Client client(url);
  if (!client.is_valid() || client.port() < 1 || client.port() > 65535) throw runtime_error("invalid server URL");
  client.set_connection_timeout(10, 0);
  client.set_read_timeout(1200, 0);
  client.set_write_timeout(1200, 0);
  client.set_keep_alive(false);
  json report = {{"url", url}, {"api", api}, {"warmup", server.warmup}, {"repeat", server.repeat},
                 {"max_new_tokens", n}, {"requests", json::array()}};
  auto& rows = report["requests"];
  std::vector<std::string> hashes;
  for (const Request& p : prompts) {
    const std::string text = json(p.tokens).dump();
    hub::Sha256 hash;
    hash.update(text.data(), text.size());
    hashes.push_back(hash.hex());
  }
  for (int i = 0; i < server.warmup; ++i) request(client, api, prompts.front().tokens, n);
  for (int i = 0; i < server.repeat; ++i) {
    for (size_t p = 0; p < prompts.size(); ++p) {
      json row = request(client, api, prompts[p].tokens, n);
      row["prompt_index"] = p;
      row["prompt_sha256"] = hashes[p];
      rows.push_back(std::move(row));
    }
  }
  json& summary = report["median"];
  for (const char* k : {"ttft_ms", "e2e_ms", "tpot_ms", "output_tok_s", "decode_tok_s"})
    summary[k] = median(rows, k);
  std::fprintf(stderr, "%s, %zu requests, median TTFT %.2f ms, E2E %.2f ms, TPOT %.3f ms, %.2f tok/s (output), "
                       "%.2f tok/s (first to last token)\n",
               api.c_str(), rows.size(), summary["ttft_ms"].get<double>(), summary["e2e_ms"].get<double>(),
               summary["tpot_ms"].get<double>(), summary["output_tok_s"].get<double>(), summary["decode_tok_s"].get<double>());
  return report;
}

}  // namespace flyx::bench
