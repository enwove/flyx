// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// OpenAI-compatible endpoints: /v1/chat/completions, /v1/completions, /v1/models.
//
// Extensions understood (as in vLLM): top_k; chat_template_kwargs.enable_thinking
// (or enable_thinking at the top level); the reply's thinking comes back as
// message.reasoning_content (delta.reasoning_content when streaming).
#include "apps/flyx-server/openai_chat.h"
#include "core/render/chat_json.h"

namespace flyx::server {
namespace {

std::string make_sse_prefix(const std::string& id, std::string_view object_type, long long created,
                            const std::string& model, std::string_view choices_tail) {
  std::string out = "data: {\"id\":";
  append_json_string(&out, id);
  out += ",\"object\":\"" + std::string(object_type) + "\",\"created\":" + std::to_string(created) + ",\"model\":";
  append_json_string(&out, model);
  out += ",\"choices\":[{\"index\":0,";
  out += choices_tail;
  return out;
}

// A job's error and its status: a prompt longer than the context is the request's (400, context_length_exceeded,
// worded as OpenAI words it: clients look for either to shorten the conversation), as tools or a schema no grammar
// can be made from are (400); one the server stopped serving before it ran is to be sent again (503); any other is
// the server's (500).
// `what` is what the prompt came in ("messages", "prompt").
int job_error(const JobEvent& ev, const char* what, ojson* body) {
  const ClassifiedJobError c = classify_job_error(ev);
  if (c.kind == ClassifiedJobError::Kind::kContextLength) {
    *body = openai_error_body("This model's maximum context length is " + std::to_string(ev.prompt_limit) +
                                  " tokens. However, your " + what + " resulted in " +
                                  std::to_string(ev.prompt_tokens) + " tokens. Please reduce the length of the " +
                                  what + ".",
                              c.openai_type, what, "context_length_exceeded");
    return c.status;
  }
  *body = openai_error_body(ev.text, c.openai_type);
  return c.status;
}

void send_job_error(httplib::Response& res, const JobEvent& ev, const char* what) {
  ojson body;
  const int status = job_error(ev, what, &body);
  send_json(res, status, body);
}

void send_cancel_error(httplib::Response& res, bool superseded) {
  if (superseded) send_openai_error(res, 409, kSupersededMessage, "conflict_error");
  else send_openai_error(res, 503, kCancelledMessage, "server_error");
}

// A reply collected whole (no stream); false where the job failed or was cancelled, the error sent.
bool collect_reply(const AdmittedJob& ad, const httplib::Request& req, httplib::Response& res, const char* what,
                   Collected* c) {
  *c = collect(ad.job, req, ad.rec.get());
  if (!c->ok) return send_job_error(res, c->failure, what), false;
  if (c->result.usage.finish_reason == FLYX_FINISH_CANCEL) return send_cancel_error(res, c->superseded), false;
  return true;
}

// The fields every chat or text completion object and chunk begins with ("usage" goes after them).
ojson completion_object(const std::string& id, const char* object, long long created, const std::string& model,
                        ojson choices) {
  return {{"id", id}, {"object", object}, {"created", created}, {"model", model}, {"choices", std::move(choices)}};
}

const char* finish_reason(const GenerateResult& r, int tool_calls) {
  if (r.usage.finish_reason == FLYX_FINISH_LENGTH) return "length";
  return tool_calls > 0 ? "tool_calls" : "stop";
}

ojson usage_json(const GenerateResult& r) {
  const int out = output_tokens(r.usage, r.stop_token);
  return with_capped_images({{"prompt_tokens", r.usage.prompt_tokens},
                             {"completion_tokens", out},
                             {"total_tokens", r.usage.prompt_tokens + out},
                             {"prompt_tokens_details", {{"cached_tokens", r.usage.reused_tokens}}}},
                            r.images);
}

// Shared terminal frame sequence for OpenAI SSE streams (chat completions & text completions).
template <class EmitFinal>
bool finish_openai_stream(httplib::DataSink& sink, const JobEvent& ev, const char* what, const char* object_type,
                          const std::string& id, long long created, const std::string& model, bool include_usage,
                          EmitFinal&& emit_final) {
  if (ev.kind == JobEvent::kDone && ev.result.usage.finish_reason != FLYX_FINISH_CANCEL) {
    bool ok = emit_final(ev.result);
    if (ok && include_usage) {
      ojson chunk = completion_object(id, object_type, created, model, ojson::array());
      chunk["usage"] = usage_json(ev.result);
      ok = sse_data(sink, chunk);
    }
    static const std::string fin = "data: [DONE]\n\n";
    if (ok) sink.write(fin.data(), fin.size());
    return true;
  }
  JobEvent ce = ev;
  if (ev.kind == JobEvent::kDone) {
    ce.kind = JobEvent::kError;
    ce.text = ev.superseded ? kSupersededMessage : kCancelledMessage;
  }
  ojson body;
  job_error(ce, what, &body);
  const std::string s = "data: " + dump_json(body) + "\n\ndata: [DONE]\n\n";
  sink.write(s.data(), s.size());
  return true;
}

ojson tool_call_json(const ToolCall& c, int index, bool with_index) {
  ojson j = ojson::object();
  if (with_index) j["index"] = index;
  j["id"] = new_id("call_");
  j["type"] = "function";
  j["function"] = {{"name", c.name}, {"arguments", dump_json(c.arguments)}};
  return j;
}

bool parse_int_in_range(const ojson& v, int lo, int hi, int* out) {
  if (v.is_boolean()) return false;
  if (v.is_number_unsigned()) {
    const uint64_t x = v.get<uint64_t>();
    if (hi < 0 || x < static_cast<uint64_t>(std::max(0, lo)) || x > static_cast<uint64_t>(hi)) return false;
    *out = static_cast<int>(x);
    return true;
  }
  if (v.is_number_integer()) {
    const int64_t x = v.get<int64_t>();
    if (x < lo || x > hi) return false;
    *out = static_cast<int>(x);
    return true;
  }
  return false;
}

bool read_chat_logprobs(const ojson& body, Request* in, std::string* err) {
  bool want_lp = false;
  if (!read_optional_bool(body, "logprobs", &want_lp, err)) return false;
  int top_k = 0;
  bool has_top = false;
  if (const auto it = body.find("top_logprobs"); it != body.end() && !it->is_null()) {
    if (!parse_int_in_range(*it, 0, FLYX_MAX_TOP_LOGPROBS, &top_k)) {
      *err = "top_logprobs must be an integer between 0 and " + std::to_string(FLYX_MAX_TOP_LOGPROBS);
      return false;
    }
    has_top = true;
  }
  if (has_top && !want_lp) {
    *err = "top_logprobs requires logprobs to be true";
    return false;
  }
  in->gen.logprobs = want_lp;
  in->gen.top_logprobs = want_lp ? top_k : 0;
  return true;
}

bool read_completions_logprobs(const ojson& body, Request* in, std::string* err) {
  const auto it = body.find("logprobs");
  if (it == body.end() || it->is_null()) return true;
  int top_k = 0;
  if (!parse_int_in_range(*it, 0, FLYX_MAX_TOP_LOGPROBS, &top_k)) {
    *err = "logprobs must be null or an integer between 0 and " + std::to_string(FLYX_MAX_TOP_LOGPROBS);
    return false;
  }
  in->gen.logprobs = true;
  in->gen.top_logprobs = top_k;
  return true;
}

ojson chat_logprobs_json(const Tokenizer& tok, const std::vector<TokenLogprobEntry>& entries) {
  ojson content = ojson::array();
  for (const auto& e : entries) content.push_back(format_token_logprob_json(tok, e, /*include_id=*/false));
  return {{"content", std::move(content)}};
}

ojson completions_logprobs_json(const Tokenizer& tok, const std::vector<TokenLogprobEntry>& entries, int* text_offset) {
  ojson tokens = ojson::array();
  ojson token_logprobs = ojson::array();
  ojson top_logprobs = ojson::array();
  ojson offsets = ojson::array();
  for (const auto& e : entries) {
    const std::string tok_str = utf8_lossy(tok.token_bytes(e.token_id));
    tokens.push_back(tok_str);
    token_logprobs.push_back(static_cast<double>(e.lp.logprob));
    ojson top = ojson::object();
    for (int k = 0; k < e.lp.n_top && k < FLYX_MAX_TOP_LOGPROBS; ++k) {
      const std::string key = utf8_lossy(tok.token_bytes(e.lp.top_ids[k]));
      if (!top.contains(key)) top[key] = static_cast<double>(e.lp.top_logprobs[k]);
    }
    top_logprobs.push_back(std::move(top));
    offsets.push_back(*text_offset);
    *text_offset += static_cast<int>(tok_str.size());
  }
  return {{"tokens", std::move(tokens)},
          {"token_logprobs", std::move(token_logprobs)},
          {"top_logprobs", std::move(top_logprobs)},
          {"text_offset", std::move(offsets)}};
}

// Common request fields -> job input.  Returns false with an error message.
bool read_common(const ojson& body, Request* in, bool* stream, bool* include_usage, std::string* err) {
  if (!read_optional_bool(body, "stream", stream, err)) return false;
  const auto opt = body.find("stream_options");
  if (opt != body.end() && !opt->is_null()) {
    if (!opt->is_object()) return *err = "stream_options must be an object", false;
    if (!read_optional_bool(*opt, "include_usage", include_usage, err)) return false;
  }
  if (const auto n = body.find("n"); n != body.end() && !n->is_null()) {
    const bool ok_one = (n->is_number_unsigned() && n->get<uint64_t>() == 1) ||
                        (n->is_number_integer() && n->get<int64_t>() == 1);
    if (!ok_one) {
      *err = "only n = 1 is supported";
      return false;
    }
  }
  int limit = 0;
  bool has_limit = false;
  for (const char* key : {"max_tokens", "max_completion_tokens"}) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) continue;
    if (!read_optional_token_limit(body, key, false, nullptr, &limit, err)) return false;
    has_limit = true;
  }
  if (has_limit) in->gen.max_new_tokens = limit;
  if (body.contains("stop") && !read_stop(body["stop"], &in->gen.stop, err)) return false;
  return read_ignore_eos(body, in, err);
}

void handle_chat(Server* s, const httplib::Request& req, httplib::Response& res) {
  const RequestLog::Arrival arrival;
  if (!require_auth(*s, req, res)) return;
  ojson body;
  if (!parse_json_object(req, res, &body)) return;
  Request in;
  in.label = "chat";
  in.session_key = session_key(req, &body);
  // A named session is the conversation for the replacement rule too: two clients of one text are two
  // conversations once each names its own (docs/server.md, Session affinity).
  in.conversation_id = conversation_id(req, in.session_key, ConversationScope::kChat);
  std::string err;
  bool stream = false, include_usage = false;
  if (!parse_openai_chat_prompt(s, body, &in, &err)) return send_openai_error(res, 400, err);
  if (!read_common(body, &in, &stream, &include_usage, &err)) return send_openai_error(res, 400, err);
  if (!read_chat_logprobs(body, &in, &err)) return send_openai_error(res, 400, err);
  const bool want_logprobs = in.gen.logprobs;

  AdmittedJob ad;
  if (!admit_job(s, res, std::move(in), "chat", "chatcmpl-", stream, body, arrival, false, true,
                 [](httplib::Response& r, const JobEvent& ev) { send_job_error(r, ev, "messages"); }, &ad))
    return;
  const long long created = unix_now();
  const std::string& id = ad.id;
  const std::string& model = ad.served.name;

  if (!stream) {
    Collected c;
    if (!collect_reply(ad, req, res, "messages", &c)) return;
    ojson msg = {{"role", "assistant"}};
    msg["content"] = (c.content.empty() && !c.calls.empty()) ? ojson(nullptr) : ojson(c.content);
    if (!c.reasoning.empty()) msg["reasoning_content"] = c.reasoning;
    if (!c.calls.empty()) {
      msg["tool_calls"] = ojson::array();
      for (size_t i = 0; i < c.calls.size(); ++i) msg["tool_calls"].push_back(tool_call_json(c.calls[i], int(i), false));
    }
    ojson lp = want_logprobs ? chat_logprobs_json(ad.served.sched->tokenizer(), c.logprobs) : ojson(nullptr);
    ojson out = completion_object(id, "chat.completion", created, model,
                                  ojson::array({{{"index", 0},
                                                 {"message", msg},
                                                 {"logprobs", std::move(lp)},
                                                 {"finish_reason", finish_reason(c.result, int(c.calls.size()))}}}));
    out["usage"] = usage_json(c.result);
    return send_json(res, 200, out);
  }

  auto sched_for_tok = ad.served.sched;
  stream_events(res, ad.job, ad.served.sched, ad.rec, kKeepAlive,
                [id, created, model, include_usage, want_logprobs, sched_for_tok](httplib::DataSink& sink, auto& next) {
                  auto chunk = [&](const ojson& delta, const ojson& finish, const ojson& lp = nullptr) {
                    return sse_data(sink, completion_object(id, "chat.completion.chunk", created, model,
                                                            ojson::array({{{"index", 0},
                                                                           {"delta", delta},
                                                                           {"logprobs", lp},
                                                                           {"finish_reason", finish}}})));
                  };
                  const std::string delta_base =
                      make_sse_prefix(id, "chat.completion.chunk", created, model, "\"delta\":{");
                  const std::string content_prefix = delta_base + "\"content\":";
                  const std::string reasoning_prefix = delta_base + "\"reasoning_content\":";
                  const std::string call_delta_prefix = delta_base + "\"tool_calls\":[{\"index\":";
                  constexpr std::string_view kDeltaSuffix = "},\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                  std::string frame;
                  frame.reserve(call_delta_prefix.size() + 128);
                  auto text_chunk = [&](const std::string& prefix, std::string_view text) {
                    frame.assign(prefix);
                    append_json_string(&frame, text);
                    frame.append(kDeltaSuffix);
                    return sink.write(frame.data(), frame.size());
                  };
                  auto tool_delta_chunk = [&](int index, std::string_view args_delta) {
                    frame.assign(call_delta_prefix);
                    append_int(&frame, index);
                    frame.append(",\"function\":{\"arguments\":");
                    append_json_string(&frame, args_delta);
                    frame.append("}}]");
                    frame.append(kDeltaSuffix);
                    return sink.write(frame.data(), frame.size());
                  };
                  bool ok = chunk({{"role", "assistant"}, {"content", ""}}, nullptr);
                  int calls = 0;
                  bool call_open = false;
                  JobEvent ev;
                  while (ok && next(&ev)) {
                    if (ev.kind == JobEvent::kReasoning) {
                      ok = text_chunk(reasoning_prefix, ev.text);
                    } else if (ev.kind == JobEvent::kContent) {
                      if (want_logprobs && !ev.logprobs.empty()) {
                        ok = chunk({{"content", ev.text}}, nullptr,
                                   chat_logprobs_json(sched_for_tok->tokenizer(), ev.logprobs));
                      } else {
                        ok = text_chunk(content_prefix, ev.text);
                      }
                    } else if (ev.kind == JobEvent::kToolCallStart) {
                      call_open = true;
                      ok = chunk({{"tool_calls", ojson::array({{{"index", calls},
                                                                {"id", new_id("call_")},
                                                                {"type", "function"},
                                                                {"function", {{"name", ev.call.name}, {"arguments", ""}}}}})}},
                                 nullptr);
                    } else if (ev.kind == JobEvent::kToolCallDelta) {
                      if (!ev.text.empty()) ok = tool_delta_chunk(calls, ev.text);
                    } else if (ev.kind == JobEvent::kToolCall) {
                      if (call_open) {
                        call_open = false;
                      } else {
                        ok = chunk({{"tool_calls", ojson::array({tool_call_json(ev.call, calls, true)})}}, nullptr);
                      }
                      ++calls;
                    } else {
                      return finish_openai_stream(
                          sink, ev, "messages", "chat.completion.chunk", id, created, model, include_usage,
                          [&](const GenerateResult& r) { return chunk(ojson::object(), finish_reason(r, calls)); });
                    }
                  }
                  return false;  // the client went away
                });
}

void handle_completions(Server* s, const httplib::Request& req, httplib::Response& res) {
  const RequestLog::Arrival arrival;
  if (!require_auth(*s, req, res)) return;
  ojson body;
  if (!parse_json_object(req, res, &body)) return;
  Request in;
  in.label = "completion";
  in.chat = false;
  in.session_key = session_key(req, &body);
  std::string err;
  bool stream = false, include_usage = false;
  if (!body.contains("prompt") || !body["prompt"].is_string())
    return send_openai_error(res, 400, "prompt must be a string (lists of prompts are not supported)");
  in.text = body["prompt"].get<std::string>();
  in.gen.max_new_tokens = 16;  // the legacy Completions default, also used for max_tokens: null
  if (!read_common(body, &in, &stream, &include_usage, &err)) return send_openai_error(res, 400, err);
  if (!read_completions_logprobs(body, &in, &err)) return send_openai_error(res, 400, err);
  const bool want_logprobs = in.gen.logprobs;

  AdmittedJob ad;
  if (!admit_job(s, res, std::move(in), "completions", "cmpl-", stream, body, arrival, false, false,
                 [](httplib::Response& r, const JobEvent& ev) { send_job_error(r, ev, "prompt"); }, &ad))
    return;
  const long long created = unix_now();
  const std::string& id = ad.id;
  const std::string& model = ad.served.name;

  if (!stream) {
    Collected c;
    if (!collect_reply(ad, req, res, "prompt", &c)) return;
    int text_offset = 0;
    ojson lp = want_logprobs ? completions_logprobs_json(ad.served.sched->tokenizer(), c.logprobs, &text_offset)
                             : ojson(nullptr);
    ojson out = completion_object(id, "text_completion", created, model,
                                  ojson::array({{{"index", 0},
                                                 {"text", c.content},
                                                 {"logprobs", std::move(lp)},
                                                 {"finish_reason", finish_reason(c.result, 0)}}}));
    out["usage"] = usage_json(c.result);
    return send_json(res, 200, out);
  }
  auto sched_for_tok = ad.served.sched;
  stream_events(res, ad.job, ad.served.sched, ad.rec, kKeepAlive,
                [id, created, model, include_usage, want_logprobs, sched_for_tok](httplib::DataSink& sink, auto& next) {
                  auto chunk = [&](const std::string& text, const ojson& finish, const ojson& lp = nullptr) {
                    return sse_data(sink, completion_object(id, "text_completion", created, model,
                                                            ojson::array({{{"index", 0},
                                                                           {"text", text},
                                                                           {"logprobs", lp},
                                                                           {"finish_reason", finish}}})));
                  };
                  const std::string text_prefix =
                      make_sse_prefix(id, "text_completion", created, model, "\"text\":");
                  constexpr std::string_view kTextSuffix = ",\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                  std::string frame;
                  frame.reserve(text_prefix.size() + 128);
                  int text_offset = 0;
                  JobEvent ev;
                  bool ok = true;
                  while (ok && next(&ev)) {
                    if (ev.kind == JobEvent::kContent) {
                      if (want_logprobs && !ev.logprobs.empty()) {
                        ok = chunk(ev.text, nullptr,
                                   completions_logprobs_json(sched_for_tok->tokenizer(), ev.logprobs, &text_offset));
                      } else {
                        frame.assign(text_prefix);
                        append_json_string(&frame, ev.text);
                        frame.append(kTextSuffix);
                        ok = sink.write(frame.data(), frame.size());
                      }
                    } else if (ev.kind == JobEvent::kError || ev.kind == JobEvent::kDone) {
                      return finish_openai_stream(
                          sink, ev, "prompt", "text_completion", id, created, model, include_usage,
                          [&](const GenerateResult& r) { return chunk("", finish_reason(r, 0)); });
                    }
                  }
                  return false;  // the client went away
                });
}

}  // namespace

std::string utf8_lossy(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  const size_t n = raw.size();
  for (size_t i = 0; i < n;) {
    const uint8_t b0 = static_cast<uint8_t>(raw[i]);
    if (b0 < 0x80u) {
      out.push_back(static_cast<char>(b0));
      ++i;
      continue;
    }
    int len = 0;
    uint32_t cp = 0;
    uint32_t min_cp = 0;
    if ((b0 & 0xE0u) == 0xC0u) {
      len = 2;
      cp = b0 & 0x1Fu;
      min_cp = 0x80u;
    } else if ((b0 & 0xF0u) == 0xE0u) {
      len = 3;
      cp = b0 & 0x0Fu;
      min_cp = 0x800u;
    } else if ((b0 & 0xF8u) == 0xF0u) {
      len = 4;
      cp = b0 & 0x07u;
      min_cp = 0x10000u;
    }
    bool ok = len >= 2 && i + size_t(len) <= n;
    for (int k = 1; ok && k < len; ++k) {
      const uint8_t bk = static_cast<uint8_t>(raw[i + size_t(k)]);
      if ((bk & 0xC0u) != 0x80u) ok = false;
      cp = (cp << 6) | (bk & 0x3Fu);
    }
    if (ok && cp >= min_cp && cp <= 0x10FFFFu && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
      out.append(raw.data() + i, size_t(len));
      i += size_t(len);
    } else {
      out.append("\xEF\xBF\xBD", 3);
      ++i;
    }
  }
  return out;
}

ojson token_bytes_json(std::string_view raw) {
  ojson arr = ojson::array();
  for (char c : raw) arr.push_back(static_cast<int>(static_cast<uint8_t>(c)));
  return arr;
}

ojson format_token_logprob_json(const Tokenizer& tok, const TokenLogprobEntry& entry, bool include_id) {
  const std::string_view raw = tok.token_bytes(entry.token_id);
  ojson top = ojson::array();
  for (int k = 0; k < entry.lp.n_top && k < FLYX_MAX_TOP_LOGPROBS; ++k) {
    const int32_t tid = entry.lp.top_ids[k];
    const std::string_view traw = tok.token_bytes(tid);
    ojson item = ojson::object();
    if (include_id) item["id"] = tid;
    item["token"] = utf8_lossy(traw);
    item["logprob"] = static_cast<double>(entry.lp.top_logprobs[k]);
    item["bytes"] = token_bytes_json(traw);
    top.push_back(std::move(item));
  }
  ojson obj = ojson::object();
  if (include_id) obj["id"] = entry.token_id;
  obj["token"] = utf8_lossy(raw);
  obj["logprob"] = static_cast<double>(entry.lp.logprob);
  obj["bytes"] = token_bytes_json(raw);
  obj["top_logprobs"] = std::move(top);
  return obj;
}

bool parse_openai_chat_prompt(Server* s, const ojson& body, Request* in, std::string* err) {
  if (!body.contains("messages") ||
      !messages_from_openai(body["messages"], &in->messages, err, document_options(s))) {
    if (err && err->empty()) *err = "messages missing";
    return false;
  }
  if (body.contains("tools") && !tools_from_openai(body["tools"], &in->tools, err)) return false;
  if (!rules_from_openai(body, in->tools, &in->rules, err)) return false;
  if (in->rules.tools == ReplyRules::kNone) in->tools.clear();  // as if none were offered
  ojson request_kwargs = ojson::object();
  if (const auto it = body.find("reasoning_effort"); it != body.end() && !it->is_null()) {
    if (!read_reasoning_effort(*it, "reasoning_effort", nullptr, &request_kwargs, err)) return false;
  }
  if (const auto it = body.find("enable_thinking"); it != body.end() && !it->is_null()) {
    if (!it->is_boolean()) {
      if (err) *err = "enable_thinking must be a boolean";
      return false;
    }
    request_kwargs["enable_thinking"] = *it;
  }
  if (!read_chat_options(body, s->cfg.chat_defaults, request_kwargs, &in->chat_options, err)) return false;
  return true;
}

void add_openai_chat_routes(httplib::Server& http, Server* s) {
  auto model_object = [](const ModelHost::Served& m) -> ojson {
    return {{"id", m.name},
            {"object", "model"},
            {"created", unix_now()},
            {"owned_by", "flyx"},
            {"max_model_len", m.sched->max_ctx()}};
  };
  http.Post("/v1/chat/completions", [s](const httplib::Request& q, httplib::Response& r) { handle_chat(s, q, r); });
  http.Post("/v1/completions", [s](const httplib::Request& q, httplib::Response& r) { handle_completions(s, q, r); });
  http.Get("/v1/models", [s, model_object](const httplib::Request& q, httplib::Response& r) {
    if (!require_auth(*s, q, r)) return;
    const ModelHost::Served m = s->host->served();
    ojson data = ojson::array();  // none while no model is loaded
    if (m.sched) data.push_back(model_object(m));
    send_json(r, 200, {{"object", "list"}, {"data", data}});
  });
  http.Get(R"(/v1/models/(.+))", [s, model_object](const httplib::Request& q, httplib::Response& r) {
    if (!require_auth(*s, q, r)) return;
    const std::string id = q.matches[1].str();
    const ModelHost::Served m = s->host->served();
    if (!m.sched || m.name != id)
      return send_openai_error(r, 404, "The model '" + id + "' does not exist", "invalid_request_error", "model",
                               "model_not_found");
    send_json(r, 200, model_object(m));
  });
}

}  // namespace flyx::server
