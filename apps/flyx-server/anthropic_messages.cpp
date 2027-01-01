// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Anthropic-compatible endpoints: /v1/messages, /v1/messages/count_tokens.
//
// Thinking comes back as "thinking" blocks (with an empty signature), tool
// calls as "tool_use" blocks; usage reports reused prompt tokens as
// cache_read_input_tokens.
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "apps/flyx-server/server.h"
#include "core/render/chat_json.h"

namespace flyx::server {
namespace {

void conflict(httplib::Response& res) {
  // Retrying the old request could cancel its replacement.
  res.set_header("x-should-retry", "false");
  send_anthropic_error(res, 409, kSupersededMessage, "conflict_error");
}

// A job's error and its status: a prompt longer than the context is the request's (400, worded as the Messages API
// words it: clients look for "prompt is too long" to compact the conversation), as tools or a schema no grammar can
// be made from are (400); one the server stopped serving before it ran is to be sent again (503); any other is the
// server's (500).
int job_error(const JobEvent& ev, ojson* body) {
  const ClassifiedJobError c = classify_job_error(ev);
  if (c.kind == ClassifiedJobError::Kind::kSuperseded) {
    *body = anthropic_error_body(kSupersededMessage, c.anthropic_type);
    return c.status;
  }
  if (c.kind == ClassifiedJobError::Kind::kContextLength) {
    *body = anthropic_error_body("prompt is too long: " + std::to_string(ev.prompt_tokens) + " tokens > " +
                                     std::to_string(ev.prompt_limit) + " maximum",
                                 c.anthropic_type);
    return c.status;
  }
  *body = anthropic_error_body(ev.text, c.anthropic_type);
  return c.status;
}

void send_job_error(httplib::Response& res, const JobEvent& ev) {
  if (ev.superseded) return conflict(res);
  ojson body;
  const int status = job_error(ev, &body);
  send_json(res, status, body);
}

std::string stop_reason(const GenerateResult& r, int tool_calls) {
  if (r.usage.finish_reason == FLYX_FINISH_LENGTH) return "max_tokens";
  if (!r.stop_string.empty()) return "stop_sequence";
  return tool_calls > 0 ? "tool_use" : "end_turn";
}

// Claude Code can label a summary and the first turn that consumes it. Keep only the documented values in
// the request log, so these optional diagnostic headers cannot put arbitrary text or identifiers in the reader.
ojson gateway_hints(const httplib::Request& req) {
  ojson hints = ojson::object();
  auto keep = [&](const char* header, const char* field, std::initializer_list<const char*> allowed) {
    const std::string value = req.get_header_value(header);
    for (const char* candidate : allowed) {
      if (value == candidate) {
        hints[field] = candidate;
        break;
      }
    }
  };
  keep("x-claude-code-request-class", "request_class", {"main", "subagent", "workflow", "compaction", "auxiliary"});
  const auto triggers = {"manual", "auto", "reactive"};
  keep("x-claude-code-compaction", "compaction", triggers);
  keep("x-claude-code-context-compacted", "context_compacted", triggers);
  return hints;
}

ojson usage_json(const flyx_usage& u, int stop_token = -1) {
  return {{"input_tokens", u.prompt_tokens - u.reused_tokens},
          {"cache_creation_input_tokens", 0},
          {"cache_read_input_tokens", u.reused_tokens},
          {"output_tokens", output_tokens(u, stop_token)}};
}

// A finished reply's usage: the prompt's and the reply's tokens, and its images where one was capped.
ojson usage_json(const GenerateResult& r) { return with_capped_images(usage_json(r.usage, r.stop_token), r.images); }

bool read_request(Server* s, const ojson& body, Request* in, std::string* err) {
  bool dropped = false;
  if (!chat_from_anthropic(body, &in->messages, &in->tools, err, s->cfg.keep_billing_header, &dropped,
                           &in->cache_points, document_options(s)))
    return false;
  static std::atomic<bool> told{false};
  if (dropped && !told.exchange(true))
    std::fprintf(stderr,
                 "flyx-server: leaving out Claude Code's x-anthropic-billing-header line: it changes on every "
                 "request and would make every turn compute the whole prompt again (--keep-billing-header keeps "
                 "it)\n");
  if (!rules_from_anthropic(body, in->tools, &in->rules, err)) return false;
  if (in->rules.tools == ReplyRules::kNone) in->tools.clear();  // as if none were offered
  ojson request_kwargs = ojson::object();
  bool enabled = false;  // thinking.type "enabled": the reply must think, refused where the format has no thinking
                         // markers
  if (const auto t_it = body.find("thinking"); t_it != body.end() && !t_it->is_null()) {
    if (!t_it->is_object()) return *err = "thinking must be an object", false;
    std::string t = "enabled";
    if (const auto ty = t_it->find("type"); ty != t_it->end() && !ty->is_null()) {
      if (!ty->is_string()) return *err = "thinking.type must be a string", false;
      t = ty->get<std::string>();
      if (t != "enabled" && t != "disabled" && t != "adaptive")
        return *err = "thinking.type must be enabled, disabled, or adaptive", false;
    }
    request_kwargs["enable_thinking"] = t != "disabled";
    enabled = t == "enabled";
    // The most tokens the reply thinks: its thinking is closed when they are spent (core/exec/thinking_budget.h).
    if (t != "disabled") {
      if (!read_optional_token_limit(*t_it, "budget_tokens", false, nullptr, &in->thinking_budget, err)) {
        *err = "thinking." + *err;
        return false;
      }
    }
  } else if (!s->cfg.chat_defaults.contains("enable_thinking") && !s->cfg.chat_defaults.contains("reasoning_effort")) {
    // No thinking asked for: none, as Anthropic's API gives (a client that wants it says so; Claude Code sends
    // {"type": "adaptive"} with every request), unless the server's own defaults (--no-think, --chat-template-kwargs)
    // say what a request that names nothing gets.
    request_kwargs["enable_thinking"] = false;
  }
  // Validate chat_template_kwargs and resolve chat options once: the server's defaults (--no-think,
  // --chat-template-kwargs), this request's thinking, and its own chat_template_kwargs.
  if (!read_chat_options(body, s->cfg.chat_defaults, request_kwargs, &in->chat_options, err)) return false;
  const bool thinking_off = !in->chat_options.enable_thinking;
  // "enabled" asks for thinking, which a format without any cannot give (render_request refuses it before anything
  // streams), unless chat_template_kwargs turn thinking off; "adaptive" leaves it to the model (Claude Code sends it
  // with every request) and "disabled" asks for none, so both are taken whatever the format.
  in->thinking_required = enabled && !thinking_off;
  if (const auto oc = body.find("output_config"); oc != body.end() && oc->is_object()) {
    if (const auto ef = oc->find("effort"); ef != oc->end() && !ef->is_null()) {
      if (!ef->is_string()) return *err = "output_config.effort must be a string", false;
      const std::string effort = ef->get<std::string>();
      if (effort != "low" && effort != "medium" && effort != "high" && effort != "xhigh" && effort != "max")
        return *err = "output_config.effort must be low, medium, high, xhigh, or max", false;
      // The effort of the thinking: none to give it with thinking off (a template that reads an effort, Inkling-2's,
      // would take it for thinking on). An explicit chat_template_kwargs.reasoning_effort still wins over effort.
      if (!thinking_off && !request_kwargs.contains("reasoning_effort"))
        in->chat_options.kwargs["reasoning_effort"] = effort;
    }
  }
  if (!read_optional_token_limit(body, "max_tokens", true, &in->gen.prefill_only, &in->gen.max_new_tokens, err))
    return false;
  if (body.contains("stop_sequences") && !read_stop(body["stop_sequences"], &in->gen.stop, err)) return false;
  if (!read_ignore_eos(body, in, err)) return false;
  // A JSON answer cannot go on from an assistant message the client wrote: the payload's fault, count_tokens's too.
  if (in->rules.json && !in->messages.empty() && in->messages.back().role == "assistant")
    return *err = "output_config.format cannot be combined with an assistant message prefill", false;
  return true;
}

// A message's events.  A text, a thinking or a tool call is a content block: started, added to, stopped.
class MessageStream final : public ReplyWriter {
 public:
  MessageStream(httplib::DataSink& sink, const std::string& id, const std::string& model)
      : sink_(sink), id_(id), model_(model) {
    frame_.reserve(256);
  }

  bool begin(const flyx_usage& prompt) {
    return event("message_start", {{"type", "message_start"},
                                   {"message", {{"id", id_},
                                                {"type", "message"},
                                                {"role", "assistant"},
                                                {"model", model_},
                                                {"content", ojson::array()},
                                                {"stop_reason", nullptr},
                                                {"stop_sequence", nullptr},
                                                {"usage", usage_json(prompt)}}}}) &&
           event("ping", {{"type", "ping"}});
  }
  bool reasoning(const std::string& text) override {
    if (open_ != Block::kThinking &&
        !start(Block::kThinking, {{"type", "thinking"}, {"thinking", ""}, {"signature", ""}}))
      return false;
    return delta("thinking_delta", "thinking", text);
  }
  bool content(const JobEvent& ev) override {
    if (open_ != Block::kText && !start(Block::kText, {{"type", "text"}, {"text", ""}})) return false;
    return delta("text_delta", "text", ev.text);
  }
  bool call_start(const std::string& name) override {
    ++calls_;
    return start(Block::kToolUse,
                 {{"type", "tool_use"}, {"id", new_id("toolu_")}, {"name", name}, {"input", ojson::object()}});
  }
  bool call_delta(const std::string& arguments) override {
    return delta("input_json_delta", "partial_json", arguments);
  }
  bool call_end() override { return stop(); }
  bool call(const ToolCall& c) override {
    return call_start(c.name) && call_delta(dump_json(c.arguments)) && call_end();
  }
  bool end(const JobEvent& ev) override {
    const GenerateResult& r = ev.result;
    if (ev.kind == JobEvent::kError) return fail(ev);
    // A superseded live stream ends with the normal message_delta + message_stop terminal sequence
    // (not an SSE error event) so Anthropic SDK clients do not auto-retry the replaced request.
    if (r.usage.finish_reason == FLYX_FINISH_CANCEL && !ev.superseded)
      return event("error", anthropic_error_body(kCancelledMessage, "overloaded_error")), true;
    if (stop() && event("message_delta", {{"type", "message_delta"},
                                          {"delta", {{"stop_reason", stop_reason(r, calls_)},
                                                     {"stop_sequence", str_or_null(r.stop_string)}}},
                                          {"usage", usage_json(r)}}))
      event("message_stop", {{"type", "message_stop"}});
    return true;
  }
  bool fail(const JobEvent& ev) {
    ojson body;
    job_error(ev, &body);
    event("error", body);
    return true;
  }

 private:
  enum class Block { kNone, kThinking, kText, kToolUse };

  bool event(const char* name, const ojson& data) { return sse_event(sink_, name, data); }
  bool start(Block type, const ojson& block) {
    if (!stop()) return false;
    open_ = type;
    ++index_;
    return event("content_block_start",
                 {{"type", "content_block_start"}, {"index", index_}, {"content_block", block}});
  }
  // More of the open block, a token's worth: written without a JSON tree.
  bool delta(std::string_view type, std::string_view field, std::string_view text) {
    frame_ = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":";
    append_int(&frame_, index_);
    frame_.append(",\"delta\":{\"type\":\"").append(type).append("\",\"").append(field).append("\":");
    append_json_string(&frame_, text);
    frame_ += "}}\n\n";
    return sink_.write(frame_.data(), frame_.size());
  }
  bool stop() {
    if (open_ == Block::kNone) return true;
    const bool signed_off = open_ != Block::kThinking || delta("signature_delta", "signature", "");
    open_ = Block::kNone;
    return signed_off && event("content_block_stop", {{"type", "content_block_stop"}, {"index", index_}});
  }

  httplib::DataSink& sink_;
  const std::string &id_, &model_;
  std::string frame_;
  Block open_ = Block::kNone;  // the open content block's type
  int index_ = -1, calls_ = 0;
};

// A message's reply to a request that does not stream.
ojson message_json(const std::string& id, const std::string& model, const Collected& c) {
  ojson content = ojson::array();
  if (!c.reasoning.empty()) content.push_back({{"type", "thinking"}, {"thinking", c.reasoning}, {"signature", ""}});
  if (!c.content.empty()) content.push_back({{"type", "text"}, {"text", c.content}});
  for (const auto& call : c.calls)
    content.push_back({{"type", "tool_use"}, {"id", new_id("toolu_")}, {"name", call.name}, {"input", call.arguments}});
  return {{"id", id},
          {"type", "message"},
          {"role", "assistant"},
          {"model", model},
          {"content", std::move(content)},
          {"stop_reason", stop_reason(c.result, int(c.calls.size()))},
          {"stop_sequence", str_or_null(c.result.stop_string)},
          {"usage", usage_json(c.result)}};
}

void handle_messages(Server* s, const httplib::Request& req, httplib::Response& res) {
  const RequestLog::Arrival arrival;
  ojson body;
  if (!read_body(*s, req, res, &body, true)) return;
  Request in;
  in.label = "messages";
  in.session_key = session_key(req, &body);
  in.conversation_id = conversation_id(req, in.session_key, ConversationScope::kMessages);
  std::string err;
  if (!read_request(s, body, &in, &err)) return send_anthropic_error(res, 400, err);
  bool stream = false;
  if (!read_optional_bool(body, "stream", &stream, &err)) return send_anthropic_error(res, 400, err);
  if (in.gen.prefill_only) {
    const auto thinking = body.find("thinking");
    const auto kwargs = body.find("chat_template_kwargs");
    const bool explicit_thinking = (thinking != body.end() && thinking->is_object() &&
                                    thinking->value("type", ojson()) == "enabled") ||
                                   (kwargs != body.end() && kwargs->contains("enable_thinking"));
    if (stream || (explicit_thinking && in.chat_options.enable_thinking) || in.rules.json ||
        in.rules.tools == ReplyRules::kRequired || in.rules.tools == ReplyRules::kForced)
      return send_anthropic_error(
          res, 400, "max_tokens: 0 cannot be combined with streaming, enabled thinking, an output format, or a required tool");
  }

  AdmittedJob ad;
  if (!admit_job(s, res, std::move(in), "messages", "msg_", stream, body, arrival, true, false, send_job_error, &ad))
    return;
  if (ad.rec) ad.rec->set_client_hints(gateway_hints(req));
  const std::string& id = ad.id;
  const std::string& model = ad.served.name;

  if (!stream) {
    Collected c = collect(ad.job, req, ad.rec.get());
    if (c.superseded) return conflict(res);
    if (!c.ok) return send_job_error(res, c.failure);
    if (c.result.usage.finish_reason == FLYX_FINISH_CANCEL)
      return send_anthropic_error(res, 503, kCancelledMessage, "overloaded_error");
    return send_json(res, 200, message_json(id, model, c));
  }

  // A ping is an event of its own here (the Messages API's), not an SSE comment.
  static const std::string kPing = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
  stream_events(
      res, ad.job, ad.served.sched, ad.rec, kPing, [id, model, job = ad.job](httplib::DataSink& sink, auto& next) {
        flyx_usage prompt{};
        if (!job->wait_prompt_usage(&prompt, 0)) {
          // Queued or restoring the prefix: keep the stream live before message_start has its prompt counts.
          const std::string comment = kKeepAlive;
          if (!sink.write(comment.data(), comment.size()) ||
              !wait_stream(sink, comment, [&](int ms) { return job->wait_prompt_usage(&prompt, ms); }))
            return false;
        }
        // If the job failed before prefill (prompt_tokens == 0, e.g. context overflow or queue error after
        // kStartWaitMs), emit the error event directly without a bogus 0-token message_start/ping. Superseded
        // streams still emit message_start so the client sees the replaced message id.
        MessageStream out(sink, id, model);
        std::optional<JobEvent> first;
        if (prompt.prompt_tokens == 0) {
          if (!next(&first.emplace())) return false;
          if (first->kind == JobEvent::kError && !first->superseded) return out.fail(*first);
        }
        auto rest = [&](JobEvent* ev) {
          if (!first) return next(ev);
          *ev = std::move(*first);
          first.reset();
          return true;
        };
        return out.begin(prompt) && write_reply(rest, out);
      });
}

}  // namespace

void add_anthropic_messages_routes(httplib::Server& http, Server* s) {
  http.Post("/v1/messages", [s](const httplib::Request& q, httplib::Response& r) { handle_messages(s, q, r); });
  http.Post("/v1/messages/count_tokens", [s](const httplib::Request& q, httplib::Response& r) {
    ojson body;
    if (!read_body(*s, q, r, &body, true)) return;
    Request in;
    std::string err;
    if (!read_request(s, body, &in, &err)) return send_anthropic_error(r, 400, err);
    apps::SamplingOverrides sampling;
    apps::SamplingMode mode;
    if (!read_sampling(body, in.chat_options.enable_thinking, &sampling, &mode, &err)) return send_anthropic_error(r, 400, err);
    if (!read_workload(body, &in.gen.workload, &err)) return send_anthropic_error(r, 400, err);
    ModelHost::Served m;
    if (!serving(s, r, &m, true)) return;
    int n = m.sched->count_tokens(in, &err);
    if (n < 0) return send_anthropic_error(r, 400, err);
    send_json(r, 200, {{"input_tokens", n}});
  });
}

}  // namespace flyx::server
