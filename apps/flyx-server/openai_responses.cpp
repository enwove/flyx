// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// OpenAI Responses API: POST /v1/responses (streamed or not), GET and DELETE
// /v1/responses/{id}, GET /v1/responses/{id}/input_items.
//
// Function tools only. Thinking comes back as reasoning items with
// reasoning_text content (as OpenAI's open-weight models return it); a
// reasoning item sent back is rendered as its turn's thinking, so the prompt
// continues what was generated and the session's state is reused. With
// include: ["reasoning.encrypted_content"] the item also carries its text in
// encrypted_content (not encrypted: this server keeps nothing secret from its
// client), for clients that send back only that field.
//
// Responses are kept in memory for previous_response_id unless the request
// says store: false: each response's own input and output items and the
// response it continued (a chain, not a copy of the conversation per
// response), the oldest dropped past a byte budget.
#include <algorithm>
#include <functional>
#include <iterator>
#include <optional>
#include <unordered_map>

#include "apps/common/numbers.h"
#include "apps/flyx-server/response_store.h"
#include "apps/flyx-server/server.h"
#include "core/render/chat_json.h"

namespace flyx::server {
namespace {

// A job's error (code, message) and its status: a prompt longer than the context is the request's (400,
// context_length_exceeded, as clients look for), as tools or a schema no grammar can be made from are (400); one the
// server stopped serving before it ran is to be sent again (503); any other is the server's (500).
int job_error(const JobEvent& ev, std::string* code, std::string* msg, const char** type = nullptr) {
  const ClassifiedJobError c = classify_job_error(ev);
  if (type) *type = c.openai_type;
  if (c.kind == ClassifiedJobError::Kind::kContextLength) {
    *code = "context_length_exceeded";
    *msg = "Your input exceeds the context window of this model: " + std::to_string(ev.prompt_tokens) +
           " tokens, at most " + std::to_string(ev.prompt_limit) + ". Please adjust your input and try again.";
    return c.status;
  }
  *code = c.openai_type;
  *msg = ev.text;
  return c.status;
}

void send_job_error(httplib::Response& res, const JobEvent& ev) {
  std::string code, msg;
  const char* type = nullptr;
  const int status = job_error(ev, &code, &msg, &type);
  send_openai_error(res, status, msg, type, ev.prompt_tokens > 0 ? ojson("input") : ojson(nullptr), code);
}

// A job a newer request for its conversation replaced while it waited in the queue ends as one replaced while it ran
// does: cancelled, its response incomplete (docs/server.md), not an error a client would send again.  True when `ev`
// was that end, now the cancelled job's.
bool superseded_as_cancelled(JobEvent* ev) {
  if (ev->kind != JobEvent::kError || !ev->superseded) return false;
  ev->kind = JobEvent::kDone;
  ev->text.clear();
  ev->result = {};
  ev->result.usage.finish_reason = FLYX_FINISH_CANCEL;
  return true;
}

// A response as its reply arrives: its output items in the order the model wrote them and, where it streams, the events
// that build them.
class ResponseWriter final : public ReplyWriter {
 public:
  // What keeps the finished response (none: the request asked for it not to be stored).
  using Store = std::function<void(ojson done)>;

  // `sink`: null where the response does not stream.  `response`: its fields as it begins.
  ResponseWriter(httplib::DataSink* sink, ojson response, bool encrypted, const ResponsesNamespaces& namespaces,
                 const Scheduler& sched, Store store)
      : sink_(sink), response_(std::move(response)), encrypted_(encrypted), namespaces_(namespaces), sched_(sched),
        store_(std::move(store)) {
    frame_.reserve(256);
  }

  bool begin() {
    return emit("response.created", {{"response", response_}}) &&
           emit("response.in_progress", {{"response", response_}});
  }

  bool reasoning(const std::string& t) override {
    if (kind_ != kReasoning && !open(kReasoning)) return false;
    return delta("response.reasoning_text.delta", t, ",\"content_index\":0", "");
  }

  bool content(const JobEvent& ev) override {
    if (kind_ == kText) return text_delta(ev.text);
    // Whitespace between the thinking and the calls makes no message.
    pending_ += ev.text;
    if (pending_.find_first_not_of(" \t\r\n") == std::string::npos) return true;
    return open(kText) && text_delta(std::exchange(pending_, {}));
  }

  bool call_start(const std::string& name) override {
    pending_.clear();
    if (!close(true)) return false;
    kind_ = kCall;
    text_.clear();
    id_ = new_id("fc_");
    call_item_ = {{"id", id_}, {"type", "function_call"}, {"status", "in_progress"},
                  {"call_id", new_id("call_")}, {"name", name}, {"arguments", ""}};
    const auto scope = namespaces_.find(name);
    if (scope != namespaces_.end()) {
      call_item_["namespace"] = scope->second;
      call_item_["name"] = name.substr(scope->second.size() + 1);
    }
    return emit("response.output_item.added", {{"output_index", index()}, {"item", call_item_}});
  }
  bool call_delta(const std::string& arguments) override {
    return delta("response.function_call_arguments.delta", arguments, "", "");
  }
  bool call_end() override { return close(true); }
  bool call(const ToolCall& c) override {
    return call_start(c.name) && call_delta(dump_json(c.arguments)) && call_end();
  }

  bool end(const JobEvent& last) override {
    JobEvent ev = last;
    superseded_as_cancelled(&ev);
    if (ev.kind == JobEvent::kError) {
      close(false);
      std::string code, msg;
      job_error(ev, &code, &msg);
      response_["status"] = "failed";
      response_["error"] = {{"code", code}, {"message", msg}};
      response_["output"] = std::move(items_);
      emit("response.failed", {{"response", std::move(response_)}});
      return true;
    }
    const bool complete = ev.result.usage.finish_reason == FLYX_FINISH_STOP, told = close(complete);
    ojson done = finish(ev.result);
    if (store_) store_(done);
    if (told) emit(complete ? "response.completed" : "response.incomplete", {{"response", std::move(done)}});
    return true;
  }

  // The finished response: status, output items and usage.
  ojson finish(const GenerateResult& g) {
    const bool complete = g.usage.finish_reason == FLYX_FINISH_STOP;
    close(complete);
    ojson r = std::move(response_);
    r["status"] = complete ? "completed" : "incomplete";
    if (complete) r["completed_at"] = unix_now();
    if (g.usage.finish_reason == FLYX_FINISH_LENGTH) r["incomplete_details"] = {{"reason", "max_output_tokens"}};
    r["output"] = std::move(items_);
    const int produced = output_tokens(g.usage, g.stop_token);
    const int thinking = thinking_.empty() ? 0 : std::min(produced, sched_.count_text_tokens(thinking_));
    r["usage"] = with_capped_images(
        {{"input_tokens", g.usage.prompt_tokens},
         {"input_tokens_details", {{"cached_tokens", g.usage.reused_tokens}, {"cache_write_tokens", 0}}},
         {"output_tokens", produced},
         {"output_tokens_details", {{"reasoning_tokens", thinking}}},
         {"total_tokens", g.usage.prompt_tokens + produced}},
        g.images);
    return r;
  }

 private:
  enum Kind { kNone, kReasoning, kText, kCall };

  int index() const { return static_cast<int>(items_.size()); }  // the open item's place

  // An event and its fields past its type, moved into the frame.
  bool emit(const std::string& type, ojson fields) {
    if (!sink_) return true;
    ojson ev = {{"type", type}, {"sequence_number", seq_++}};
    for (auto it = fields.begin(); it != fields.end(); ++it) ev[it.key()] = std::move(it.value());
    return sse_event(*sink_, type, ev);
  }
  // More of the open item, a token's worth: written without a JSON tree.  `place` and `tail`: fields before the delta
  // and after it.
  bool delta(std::string_view type, std::string_view t, std::string_view place, std::string_view tail) {
    text_ += t;
    if (!sink_) return true;
    frame_.assign("event: ").append(type).append("\ndata: {\"type\":");
    append_json_string(&frame_, type);
    frame_ += ",\"sequence_number\":";
    append_int(&frame_, seq_++);
    frame_ += ",\"item_id\":";
    append_json_string(&frame_, id_);
    frame_ += ",\"output_index\":";
    append_int(&frame_, index());
    frame_.append(place).append(",\"delta\":");
    append_json_string(&frame_, t);
    frame_.append(tail).append("}\n\n");
    return sink_->write(frame_.data(), frame_.size());
  }
  bool text_delta(const std::string& t) {
    return delta("response.output_text.delta", t, ",\"content_index\":0", ",\"logprobs\":[]");
  }

  bool open(Kind k) {
    if (!close(true)) return false;
    kind_ = k;
    text_.clear();
    id_ = new_id(k == kReasoning ? "rs_" : "msg_");
    ojson item = k == kReasoning ? ojson{{"id", id_}, {"type", "reasoning"}, {"summary", ojson::array()},
                                         {"content", ojson::array()}, {"status", "in_progress"}}
                                 : ojson{{"id", id_}, {"type", "message"}, {"status", "in_progress"},
                                         {"role", "assistant"}, {"content", ojson::array()}};
    ojson part = k == kReasoning ? ojson{{"type", "reasoning_text"}, {"text", ""}}
                                 : ojson{{"type", "output_text"}, {"text", ""}, {"annotations", ojson::array()}};
    return emit("response.output_item.added", {{"output_index", index()}, {"item", item}}) &&
           emit("response.content_part.added",
                {{"item_id", id_}, {"output_index", index()}, {"content_index", 0}, {"part", part}});
  }

  // Ends the open item, if any.  A limit or cancellation leaves the last one incomplete.
  bool close(bool complete) {
    const Kind k = std::exchange(kind_, kNone);
    if (k == kNone) return true;
    const int i = index();
    const char* status = complete ? "completed" : "incomplete";
    ojson item;
    bool ok = true;
    if (k == kCall) {
      ok = emit("response.function_call_arguments.done",
                {{"item_id", id_}, {"output_index", i}, {"name", call_item_["name"]}, {"arguments", text_}});
      item = std::move(call_item_);
      item["arguments"] = text_;
      item["status"] = status;
    } else {
      ojson part;
      if (k == kReasoning) {
        thinking_ += text_;
        part = {{"type", "reasoning_text"}, {"text", text_}};
        item = {{"id", id_}, {"type", "reasoning"}, {"summary", ojson::array()}, {"content", ojson::array({part})},
                {"status", status}};
        if (encrypted_) item["encrypted_content"] = std::string(kReasoningMark) + text_;
        ok = emit("response.reasoning_text.done",
                  {{"item_id", id_}, {"output_index", i}, {"content_index", 0}, {"text", text_}});
      } else {
        part = {{"type", "output_text"}, {"text", text_}, {"annotations", ojson::array()},
                {"logprobs", ojson::array()}};
        item = {{"id", id_}, {"type", "message"}, {"status", status}, {"role", "assistant"},
                {"content", ojson::array({part})}};
        ok = emit("response.output_text.done", {{"item_id", id_}, {"output_index", i}, {"content_index", 0},
                                                {"text", text_}, {"logprobs", ojson::array()}});
      }
      ok = ok && emit("response.content_part.done",
                      {{"item_id", id_}, {"output_index", i}, {"content_index", 0}, {"part", part}});
    }
    items_.push_back(std::move(item));
    return ok && emit("response.output_item.done", {{"output_index", i}, {"item", items_.back()}});
  }

  httplib::DataSink* const sink_;
  ojson response_;
  const bool encrypted_;
  const ResponsesNamespaces& namespaces_;
  const Scheduler& sched_;
  const Store store_;
  int seq_ = 0;
  std::string frame_;
  ojson items_ = ojson::array();  // the finished items
  std::string thinking_;          // all reasoning text (for reasoning_tokens)
  Kind kind_ = kNone;             // the open item: its id, its text, and a call's fields
  std::string id_, text_;
  ojson call_item_;
  std::string pending_;  // whitespace that may begin a message
};

// The list endpoint returns typed content parts even for the compact string forms accepted on input.  Only text parts
// are retyped: every other part the request was read with (images, and documents in each API's spelling: input_file,
// file, document) stays as it came, so a response that continues this one reads the same content again.
void stored_text_parts(ojson& parts, bool output) {
  if (parts.is_null()) parts = ojson::array();
  if (parts.is_string()) parts = ojson::array({parts});
  for (auto& part : parts) {
    if (!part.is_object()) part = {{"text", part.is_string() ? part : ojson("")}};
    const auto type = part.find("type");  // a part without a string type is read as text (chat_json.cpp)
    if (type != part.end() && type->is_string() && *type != "text" && *type != "input_text" && *type != "output_text")
      continue;
    if (!part.contains("text") || !part["text"].is_string()) part["text"] = "";
    part["type"] = output ? "output_text" : "input_text";
    if (output && !part.contains("annotations")) part["annotations"] = ojson::array();
  }
}

ojson stored_input(ojson input) {
  // A list cursor names one item. Reserve every supplied id before minting any for missing or repeated ids.
  std::unordered_map<std::string, size_t> owner;
  for (size_t i = 0; i < input.size(); ++i) {
    const auto id = json_str(input[i], "id");
    if (!id.empty()) owner.try_emplace(id, i);
  }
  for (size_t i = 0; i < input.size(); ++i) {
    auto& item = input[i];
    if (!item.contains("type")) item["type"] = "message";  // a role and content are enough on input
    const auto type = json_str(item, "type");
    auto id = json_str(item, "id");
    if (id.empty() || owner.at(id) != i) {
      const char* prefix = type == "function_call_output" ? "fco_" : type == "function_call" ? "fc_"
                           : type == "reasoning" ? "rs_" : "msg_";
      do {
        id = new_id(prefix);
      } while (!owner.try_emplace(id, i).second);
      item["id"] = std::move(id);
    }
    if (type == "message") {
      stored_text_parts(item["content"], item["role"] == "assistant");
    } else if (type == "function_call_output" && item.contains("output") && item["output"].is_array()) {
      stored_text_parts(item["output"], false);
    } else if (type == "function_call" && item.contains("arguments") && item["arguments"].is_object()) {
      item["arguments"] = dump_json(item["arguments"]);
    } else if (type == "reasoning" && !item.contains("summary")) {
      item["summary"] = ojson::array();
    }
    if (!item.contains("status")) item["status"] = "completed";
  }
  return input;
}

// What a request says past the job it makes.
struct ResponsesAsk {
  bool stream = false, keep = true, parallel_tool_calls = true;
  bool encrypted = false;  // the reasoning items carry their text in encrypted_content too
  std::string previous, instructions;
  ojson effort = nullptr;  // reasoning.effort
  ResponsesNamespaces namespaces;
};

// The fields that stand alone.  Returns false with an error message, as the readers below do.
bool read_ask(const ojson& body, ResponsesAsk* ask, std::string* err) {
  bool background = false;
  if (!read_optional_bool(body, "background", &background, err) ||
      !read_optional_bool(body, "store", &ask->keep, err) ||
      !read_optional_bool(body, "parallel_tool_calls", &ask->parallel_tool_calls, err) ||
      !read_optional_bool(body, "stream", &ask->stream, err))
    return false;
  if (background) return *err = "background responses are not supported", false;
  for (const char* key : {"conversation", "prompt"})
    if (body.contains(key) && !body[key].is_null()) return *err = std::string(key) + " is not supported", false;
  return read_optional_string(body, "previous_response_id", &ask->previous, err) &&
         read_optional_string(body, "instructions", &ask->instructions, err);
}

// An input that is a string: a user's message.
ojson text_item(ojson text) { return {{"type", "message"}, {"role", "user"}, {"content", std::move(text)}}; }

// The conversation's messages: of the responses this one continues, then of its input.
bool read_conversation(ResponseStore* store, const ResponsesAsk& ask, const document::Options& documents, ojson* body,
                       std::vector<ChatMessage>* messages, std::string* err) {
  ojson items = ojson::array();
  std::string missing;
  if (!ask.previous.empty() && !store->conversation(ask.previous, &items, &missing))
    return *err = "previous response '" + missing + "' not found (not stored, or dropped)", false;
  const auto input = body->find("input");
  if (input == body->end() || (!input->is_string() && !input->is_array()))
    return *err = "input must be a string or a list of items", false;
  // Its items are lent to the list and given back, not copied: the request log and the store read them after this.
  auto& all = items.get_ref<ojson::array_t&>();
  const size_t before = all.size();
  if (input->is_string()) all.push_back(text_item(*input));
  else std::move(input->begin(), input->end(), std::back_inserter(all));
  const bool ok = messages_from_responses(ask.instructions, items, messages, err, documents);
  if (input->is_array()) std::move(all.begin() + before, all.end(), input->begin());
  return ok;
}

// Thinking: reasoning.effort "none" turns it off; chat_template_kwargs as in chat completions.
bool read_reasoning(const ojson& body, const ojson& chat_defaults, ResponsesAsk* ask, Request* in, std::string* err) {
  ojson request_kwargs = ojson::object();
  if (const auto r = body.find("reasoning"); r != body.end() && !r->is_null()) {
    if (!r->is_object()) return *err = "reasoning must be an object", false;
    if (const auto e = r->find("effort"); e != r->end() && !e->is_null())
      if (!read_reasoning_effort(*e, "reasoning.effort", &ask->effort, &request_kwargs, err)) return false;
  }
  return read_chat_options(body, chat_defaults, request_kwargs, &in->chat_options, err);
}

bool read_include(const ojson& body, ResponsesAsk* ask, std::string* err) {
  const auto include = body.find("include");
  if (include == body.end() || include->is_null()) return true;
  if (!include->is_array()) return *err = "include must be a list of strings", false;
  for (const auto& i : *include) {
    if (!i.is_string()) return *err = "include must be a list of strings", false;
    ask->encrypted |= i == "reasoning.encrypted_content";
  }
  return true;
}

bool read_responses_request(Server* s, ResponseStore* store, ojson* body, ResponsesAsk* ask, Request* in,
                            std::string* err) {
  if (!read_ask(*body, ask, err) ||
      !read_conversation(store, *ask, document_options(s), body, &in->messages, err))
    return false;
  if (body->contains("tools") && !tools_from_responses((*body)["tools"], &in->tools, err, &ask->namespaces))
    return false;
  if (!rules_from_responses(*body, in->tools, &in->rules, err, ask->namespaces)) return false;
  if (in->rules.tools == ReplyRules::kNone) in->tools.clear();  // as if none were offered
  if (!read_reasoning(*body, s->cfg.chat_defaults, ask, in, err) ||
      !read_optional_token_limit(*body, "max_output_tokens", false, nullptr, &in->gen.max_new_tokens, err))
    return false;
  if (body->contains("stop") && !read_stop((*body)["stop"], &in->gen.stop, err)) return false;
  if (!read_ignore_eos(*body, in, err) || !read_include(*body, ask, err)) return false;
  if (const auto md = body->find("metadata"); md != body->end() && !md->is_null() && !md->is_object())
    return *err = "metadata must be an object", false;
  return true;
}

// The response as it begins.
ojson response_json(const ojson& body, const ResponsesAsk& ask, const AdmittedJob& ad) {
  const auto given = [&](const char* key, ojson otherwise) {
    const auto it = body.find(key);
    return it == body.end() || it->is_null() ? std::move(otherwise) : ojson(*it);
  };
  const ojson text = given("text", ojson::object()), tools = given("tools", ojson::array());
  const bool formatted = text.is_object() && text.contains("format") && !text["format"].is_null();
  return {{"id", ad.id},
          {"object", "response"},
          {"created_at", unix_now()},
          {"status", "in_progress"},
          {"background", false},
          {"error", nullptr},
          {"incomplete_details", nullptr},
          {"instructions", str_or_null(ask.instructions)},
          {"max_output_tokens", given("max_output_tokens", nullptr)},
          {"max_tool_calls", nullptr},
          {"model", ad.served.name},
          {"output", ojson::array()},
          {"parallel_tool_calls", ask.parallel_tool_calls},
          {"previous_response_id", str_or_null(ask.previous)},
          {"reasoning", {{"effort", ask.effort}, {"summary", nullptr}}},
          {"store", ask.keep},
          {"temperature", ad.sampling.temperature},
          {"text", {{"format", formatted ? text["format"] : ojson{{"type", "text"}}}}},
          {"tool_choice", given("tool_choice", "auto")},
          {"tools", tools.is_array() ? tools : ojson::array()},
          {"top_p", ad.sampling.top_p},
          {"truncation", "disabled"},
          {"usage", nullptr},
          {"user", nullptr},
          {"metadata", given("metadata", ojson::object())}};
}

// A stream of a job that ended before it started: its end is the only event it has to tell.
template <class Write>
void stream_end(httplib::Response& res, JobEvent end, Write write) {
  res.set_header("Cache-Control", "no-cache");
  res.set_chunked_content_provider(
      "text/event-stream", [write = std::move(write), end = std::move(end)](size_t, httplib::DataSink& sink) mutable {
        bool told = false;
        auto next = [&](JobEvent* ev) {
          if (told) return false;
          *ev = end;
          return told = true;
        };
        if (!write(sink, next)) return false;
        sink.done();
        return true;
      });
}

void handle_responses(Server* s, ResponseStore* store, const httplib::Request& req, httplib::Response& res) {
  const RequestLog::Arrival arrival;
  ojson body;
  if (!read_body(*s, req, res, &body)) return;
  Request in;
  in.label = "responses";
  in.session_key = session_key(req, &body);
  in.conversation_id = conversation_id(req, in.session_key, ConversationScope::kResponses);
  in.join_leading_system = true;
  ResponsesAsk ask;
  std::string err;
  if (!read_responses_request(s, store, &body, &ask, &in, &err)) return send_openai_error(res, 400, err);

  AdmittedJob ad;
  std::optional<JobEvent> replaced;  // its end, when a newer request replaced it before it started
  auto refused = [&replaced](httplib::Response& out, const JobEvent& ev) {
    JobEvent end = ev;
    if (superseded_as_cancelled(&end)) replaced = std::move(end);
    else send_job_error(out, ev);
  };
  if (!admit_job(s, res, std::move(in), "responses", "resp_", ask.stream, body, arrival, false, false, refused, &ad) &&
      !replaced)
    return;

  ojson r = response_json(body, ask, ad);
  std::shared_ptr<Scheduler> sched = ad.served.sched;
  // The request log has read the original body. Only a persisted response still needs its own input.
  ResponseWriter::Store store_response;
  if (ask.keep) {
    ojson& input = body["input"];
    store_response = [store, previous = ask.previous,
                      input = input.is_array() ? std::move(input)
                                               : ojson::array({text_item(std::move(input))})](ojson done) mutable {
      store->put({std::move(done), stored_input(std::move(input)), previous});
    };
  }

  if (!ask.stream) {
    ResponseWriter out(nullptr, std::move(r), ask.encrypted, ask.namespaces, *sched, nullptr);
    JobEvent end = replaced ? std::move(*replaced) : collect_events(ad.job, req, ad.rec.get(), [&](JobEvent& ev) {
      if (ev.kind == JobEvent::kReasoning) out.reasoning(ev.text);
      else if (ev.kind == JobEvent::kContent) out.content(ev);
      else if (ev.kind == JobEvent::kToolCall) out.call(ev.call);
    });
    superseded_as_cancelled(&end);
    if (end.kind == JobEvent::kError) return send_job_error(res, end);
    ojson done = out.finish(end.result);
    // send_json fills res.body in memory before the handler returns, so the response is stored before any wire
    // bytes are sent while moving `done` without a deep copy.
    send_json(res, 200, done);
    if (store_response) store_response(std::move(done));
    return;
  }

  auto write_stream = [r = std::move(r), ask = std::move(ask), sched,
                       store_response = std::move(store_response)](httplib::DataSink& sink, auto& next) mutable {
    ResponseWriter out(&sink, std::move(r), ask.encrypted, ask.namespaces, *sched, std::move(store_response));
    return out.begin() && write_reply(next, out);
  };
  if (replaced) return stream_end(res, std::move(*replaced), std::move(write_stream));
  stream_events(res, ad.job, sched, ad.rec, kKeepAlive, std::move(write_stream));
}

}  // namespace

void add_openai_responses_routes(httplib::Server& http, Server* s) {
  auto store = std::make_shared<ResponseStore>(size_t(256) << 20);
  http.Post("/v1/responses", [s, store](const httplib::Request& q, httplib::Response& r) {
    handle_responses(s, store.get(), q, r);
  });
  http.Get(R"(/v1/responses/([^/]+))", [s, store](const httplib::Request& q, httplib::Response& r) {
    if (!require_auth(*s, q, r)) return;
    auto e = store->get(q.matches[1]);
    if (!e) return send_openai_error(r, 404, "no response '" + q.matches[1].str() + "'");
    send_json(r, 200, e->response);
  });
  http.Delete(R"(/v1/responses/([^/]+))", [s, store](const httplib::Request& q, httplib::Response& r) {
    if (!require_auth(*s, q, r)) return;
    if (!store->erase(q.matches[1])) return send_openai_error(r, 404, "no response '" + q.matches[1].str() + "'");
    send_json(r, 200, {{"id", q.matches[1].str()}, {"object", "response"}, {"deleted", true}});
  });
  http.Get(R"(/v1/responses/([^/]+)/input_items)", [s, store](const httplib::Request& q, httplib::Response& r) {
    if (!require_auth(*s, q, r)) return;
    const std::string order = q.has_param("order") ? q.get_param_value("order") : "desc";
    if (order != "asc" && order != "desc") return send_openai_error(r, 400, "order must be asc or desc");
    long long limit = 20;
    if (q.has_param("limit") && !apps::parse_whole(q.get_param_value("limit"), 1, 100, &limit))
      return send_openai_error(r, 400, "limit must be an integer from 1 to 100");
    auto e = store->get(q.matches[1]);
    if (!e) return send_openai_error(r, 404, "no response '" + q.matches[1].str() + "'");
    const auto& items = e->input;
    const bool asc = order == "asc";
    auto item = [&](size_t i) -> const ojson& { return items[asc ? i : items.size() - 1 - i]; };
    size_t next = 0;
    if (q.has_param("after")) {
      const std::string after = q.get_param_value("after");
      while (next < items.size() && item(next).at("id") != after) ++next;
      if (next == items.size()) return send_openai_error(r, 400, "no input item '" + after + "' in this response");
      ++next;  // the cursor itself was on the previous page
    }
    ojson page = ojson::array();
    while (next < items.size() && page.size() < static_cast<size_t>(limit)) page.push_back(item(next++));
    send_json(r, 200, {{"object", "list"},
                       {"data", page},
                       {"first_id", page.empty() ? ojson(nullptr) : page.front()["id"]},
                       {"last_id", page.empty() ? ojson(nullptr) : page.back()["id"]},
                       {"has_more", next < items.size()}});
  });
}

}  // namespace flyx::server
