// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// OpenAI-compatible endpoints: /v1/chat/completions, /v1/completions, /v1/models.
//
// Extensions understood (as in vLLM): top_k; chat_template_kwargs.enable_thinking
// (or enable_thinking at the top level); the reply's thinking comes back as
// message.reasoning_content (delta.reasoning_content when streaming).
#include "apps/flyx-server/openai_chat.h"

namespace flyx::server {
namespace {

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

// What every chunk of a streamed completion repeats, and what the request asked of the stream.
struct StreamOf {
  const char* object;  // the chunks' type
  const char* input;   // the request's field an error names ("messages", "prompt")
  std::string id;
  long long created;
  std::string model;
  bool include_usage, logprobs;
  std::shared_ptr<Scheduler> sched;

  ojson chunk(ojson choices) const { return completion_object(id, object, created, model, std::move(choices)); }
};

// The end of a stream of completion chunks: after its last choice (`last`, sent for a reply that came to its end), the
// usage where the request asked for it and [DONE]; or the error.
template <class Last>
bool end_stream(httplib::DataSink& sink, const StreamOf& of, const JobEvent& ev, Last&& last) {
  if (ev.kind == JobEvent::kDone && ev.result.usage.finish_reason != FLYX_FINISH_CANCEL) {
    bool ok = last(ev.result);
    if (ok && of.include_usage) {
      ojson chunk = of.chunk(ojson::array());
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
  openai_job_error(ce, of.input, &body);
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

bool read_chat_logprobs(const ojson& body, Request* in, std::string* err) {
  bool want_lp = false;
  if (!read_optional_bool(body, "logprobs", &want_lp, err)) return false;
  int32_t top_k = 0;
  bool has_top = false;
  if (const auto it = body.find("top_logprobs"); it != body.end() && !it->is_null()) {
    if (!parse_int32_value(*it, &top_k) || top_k < 0 || top_k > FLYX_MAX_TOP_LOGPROBS) {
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
  int32_t top_k = 0;
  if (!parse_int32_value(*it, &top_k) || top_k < 0 || top_k > FLYX_MAX_TOP_LOGPROBS) {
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

// A chunk of one text choice, written without a JSON tree, as a stream writes one a token: what comes before the text
// and after it is the same in all of them.
class TextChunk {
 public:
  // `choice`: the choice's fields after its index, up to the text.
  TextChunk(httplib::DataSink& sink, const StreamOf& of, std::string_view choice)
      : sink_(sink), head_("data: {\"id\":") {
    append_json_string(&head_, of.id);
    head_ += ",\"object\":\"" + std::string(of.object) + "\",\"created\":" + std::to_string(of.created) + ",\"model\":";
    append_json_string(&head_, of.model);
    head_ += ",\"choices\":[{\"index\":0,";
    head_ += choice;
    frame_.reserve(head_.size() + 128);
  }
  // `field`: more of the choice before the text; `close`: what ends the text's own object.
  bool write(std::string_view field, std::string_view text, std::string_view close) {
    frame_ = head_;
    frame_ += field;
    append_json_string(&frame_, text);
    frame_ += close;
    frame_ += ",\"logprobs\":null,\"finish_reason\":null}]}\n\n";
    return sink_.write(frame_.data(), frame_.size());
  }

 private:
  httplib::DataSink& sink_;
  std::string head_, frame_;
};

// A chat completion's chunks.
class ChatStream final : public ReplyWriter {
 public:
  ChatStream(httplib::DataSink& sink, const StreamOf& of) : sink_(sink), of_(of), text_(sink, of, "\"delta\":{") {}

  bool begin() { return delta({{"role", "assistant"}, {"content", ""}}); }
  bool reasoning(const std::string& text) override { return text_.write("\"reasoning_content\":", text, "}"); }
  bool content(const JobEvent& ev) override {
    if (!of_.logprobs || ev.logprobs.empty()) return text_.write("\"content\":", ev.text, "}");
    return delta({{"content", ev.text}}, nullptr, chat_logprobs_json(of_.sched->tokenizer(), ev.logprobs));
  }
  bool call_start(const std::string& name) override {
    return delta({{"tool_calls", ojson::array({{{"index", calls_},
                                                {"id", new_id("call_")},
                                                {"type", "function"},
                                                {"function", {{"name", name}, {"arguments", ""}}}}})}});
  }
  bool call_delta(const std::string& arguments) override {
    return text_.write("\"tool_calls\":[{\"index\":" + std::to_string(calls_) + ",\"function\":{\"arguments\":",
                       arguments, "}}]}");
  }
  bool call_end() override { return ++calls_, true; }
  bool call(const ToolCall& c) override {
    return delta({{"tool_calls", ojson::array({tool_call_json(c, calls_++, true)})}});
  }
  bool end(const JobEvent& ev) override {
    return end_stream(sink_, of_, ev,
                      [&](const GenerateResult& r) { return delta(ojson::object(), finish_reason(r, calls_)); });
  }

 private:
  bool delta(ojson delta, ojson finish = nullptr, ojson logprobs = nullptr) {
    return sse_data(sink_, of_.chunk(ojson::array({{{"index", 0},
                                                    {"delta", std::move(delta)},
                                                    {"logprobs", std::move(logprobs)},
                                                    {"finish_reason", std::move(finish)}}})));
  }

  httplib::DataSink& sink_;
  const StreamOf& of_;
  TextChunk text_;
  int calls_ = 0;
};

// A text completion's: its output is text alone.
class CompletionStream final : public ReplyWriter {
 public:
  CompletionStream(httplib::DataSink& sink, const StreamOf& of, bool token_ids)
      : sink_(sink), of_(of), text_(sink, of, "\"text\":"), token_ids_(token_ids) {}

  bool content(const JobEvent& ev) override {
    if (token_ids_ || (of_.logprobs && !ev.logprobs.empty())) return choice(ev, nullptr);
    return text_.write("", ev.text, "");
  }
  bool end(const JobEvent& ev) override {
    return end_stream(sink_, of_, ev, [&](const GenerateResult& r) { return choice(ev, finish_reason(r, 0)); });
  }

 private:
  bool choice(const JobEvent& ev, ojson finish) {
    ojson c{{"index", 0}, {"text", ev.text}, {"logprobs", nullptr}, {"finish_reason", std::move(finish)}};
    if (token_ids_) c["token_ids"] = ev.token_ids;
    if (of_.logprobs && !ev.logprobs.empty())
      c["logprobs"] = completions_logprobs_json(of_.sched->tokenizer(), ev.logprobs, &text_offset_);
    return sse_data(sink_, of_.chunk(ojson::array({std::move(c)})));
  }

  httplib::DataSink& sink_;
  const StreamOf& of_;
  TextChunk text_;
  const bool token_ids_;
  int text_offset_ = 0;
};

void handle_chat(Server* s, const httplib::Request& req, httplib::Response& res) {
  const RequestLog::Arrival arrival;
  ojson body;
  if (!read_body(*s, req, res, &body)) return;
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
                 [](httplib::Response& r, const JobEvent& ev) { send_openai_job_error(r, ev, "messages"); }, &ad))
    return;
  const long long created = unix_now();
  const std::string& id = ad.id;
  const std::string& model = ad.served.name;

  if (!stream) {
    Collected c;
    if (!collect_openai_reply(ad, req, res, "messages", &c)) return;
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

  const StreamOf of{"chat.completion.chunk", "messages", id, created, model, include_usage, want_logprobs,
                    ad.served.sched};
  stream_events(res, ad.job, ad.served.sched, ad.rec, kKeepAlive, [of](httplib::DataSink& sink, auto& next) {
    ChatStream out(sink, of);
    return out.begin() && write_reply(next, out);
  });
}

void handle_completions(Server* s, const httplib::Request& req, httplib::Response& res) {
  const RequestLog::Arrival arrival;
  ojson body;
  if (!read_body(*s, req, res, &body)) return;
  Request in;
  in.label = "completion";
  in.chat = false;
  in.session_key = session_key(req, &body);
  std::string err;
  bool stream = false, include_usage = false;
  const auto prompt = body.find("prompt");
  if (prompt == body.end() || !(prompt->is_string() || prompt->is_array()))
    return send_openai_error(res, 400, "prompt must be a string or an array of token IDs");
  if (prompt->is_string()) in.text = prompt->get<std::string>();
  else if (!parse_token_array(*prompt, "prompt", 0, &in.tokens, &err)) return send_openai_error(res, 400, err);
  in.gen.max_new_tokens = 16;  // the legacy Completions default, also used for max_tokens: null
  if (!read_common(body, &in, &stream, &include_usage, &err)) return send_openai_error(res, 400, err);
  if (!read_completions_logprobs(body, &in, &err)) return send_openai_error(res, 400, err);
  if (!read_optional_bool(body, "prefix_reuse", &in.prefix_reuse, &err) ||
      !read_optional_bool(body, "return_token_ids", &in.gen.stream_token_ids, &err))
    return send_openai_error(res, 400, err);
  const bool token_ids = in.gen.stream_token_ids;
  if (token_ids && !stream) return send_openai_error(res, 400, "return_token_ids requires stream=true");
  const bool want_logprobs = in.gen.logprobs;

  AdmittedJob ad;
  if (!admit_job(s, res, std::move(in), "completions", "cmpl-", stream, body, arrival, false, false,
                 [](httplib::Response& r, const JobEvent& ev) { send_openai_job_error(r, ev, "prompt"); }, &ad))
    return;
  const long long created = unix_now();
  const std::string& id = ad.id;
  const std::string& model = ad.served.name;

  if (!stream) {
    Collected c;
    if (!collect_openai_reply(ad, req, res, "prompt", &c)) return;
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
  const StreamOf of{"text_completion", "prompt", id, created, model, include_usage, want_logprobs, ad.served.sched};
  stream_events(res, ad.job, ad.served.sched, ad.rec, kKeepAlive, [of, token_ids](httplib::DataSink& sink, auto& next) {
    CompletionStream out(sink, of, token_ids);
    return write_reply(next, out);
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
