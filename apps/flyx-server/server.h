// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// flyx-server: OpenAI- (chat completions, Responses) and Anthropic-compatible HTTP API over one engine.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "apps/common/defaults.h"
#include "apps/common/numbers.h"
#include "apps/flyx-server/http_util.h"
#include "apps/flyx-server/model_host.h"
#include "apps/flyx-server/request_log.h"
#include "apps/flyx-server/system_log.h"
#include "core/exec/scheduler.h"
#include "core/plan/file_fit.h"
#include "httplib/httplib.h"

namespace flyx::server {

struct Config {
  ojson chat_defaults = ojson::object();
  std::string api_key;
  // The origins whose pages a browser lets call the inference API (--cors): this machine's own pages unless that is
  // turned off, the origins named, or any.  The model panel, the request log, the logs and the telemetry are never
  // another origin's, whatever is set here.
  bool cors_loopback = true;
  bool cors_any = false;
  std::vector<std::string> cors_origins;  // as a browser writes them, lower case: "https://chat.example.com", "null"
  bool keep_billing_header = false;             // Anthropic: keep Claude Code's per-request billing line
};

struct ListenConfig {
  std::string host;
  int port = 0;
  bool lan = false;
  std::vector<std::string> accepted_hosts;
};

struct LanManage {
  bool from_cli = false;
  std::atomic<bool> saved{false};
  static bool requested_for(bool from_cli_v, bool saved_v, bool api_key_set) {
    return from_cli_v || (!api_key_set && saved_v);
  }
  static bool effective_for(bool from_cli_v, bool saved_v, const ListenConfig& l, bool api_key_set) {
    return l.lan && !api_key_set && requested_for(from_cli_v, saved_v, api_key_set);
  }
  bool effective(const ListenConfig& l, bool api_key_set) const {
    return effective_for(from_cli, saved.load(std::memory_order_acquire), l, api_key_set);
  }
};

struct Server {
  ModelHost* host;
  Config cfg;
  EngineOptions base;  // the command line's engine options: what a model named in the dashboard starts from
  double started_at = 0;  // unix seconds
  ojson device_probe;     // the GPU found at start when no model was named (telemetry's device until one loads)
  uint64_t device_reserve_floor = 0;  // backend-reported reserve floor from start-up probe (for idle telemetry)
  // The probed device's used bytes, refreshed by /v1/device/* (idle VRAM bars update after closing apps) from a
  // reading of that device alone (GpuAppSnapshot::device_unique); -1: none (0 is a reading).
  std::atomic<int64_t> probe_mem_used{-1};
  RequestLog* requests = nullptr;  // the last finished requests, for GET /v1/requests
  SystemLog* logs = nullptr;       // the last lines on standard error, for GET /v1/logs
  std::vector<std::string> models_dirs{};  // canonicalized --models-dir + FLYX_MODELS_DIR roots
  ListenConfig listener{};         // immutable listener bind identity constructed at startup
  LanManage lan_manage{};          // opt-in (--no-auth or saved setting) for keyless LAN management
  std::atomic<bool> stop{false};   // POST /v1/shutdown: the process ends as on Ctrl-C
};

// How long a request waits for its job to start before it answers.  A job refused at the start (its prompt longer than
// the context) gets an error status, as clients look for, not an error inside a stream already answered 200; a job
// still queued after it streams, its errors inside the stream.
constexpr int kStartWaitMs = apps::kStartWaitMs;

// Output of a finished job, collected (non-streaming responses).
struct Collected {
  bool ok = false;
  bool superseded = false;
  JobEvent failure;  // !ok: the job's error
  std::string reasoning, content;
  std::vector<ToolCall> calls;
  std::vector<TokenLogprobEntry> logprobs;
  GenerateResult result;
};
// Per-thread CoreLedger lease held while an HTTP worker reads, parses, and submits a large request body.
// Released before blocking on scheduler start/collection, on post-routing, and when the connection task exits.
void acquire_request_core();
void release_request_core();

// Consume a nonstreaming job, checking for disconnects both during prefill and while tokens are arriving.
// Nonterminal events go to consume; the finished or failed event is returned. The recording sees all of them.
JobEvent collect_events(const std::shared_ptr<Job>& job, const httplib::Request& req, Recording* rec,
                        const std::function<void(JobEvent&)>& consume);
Collected collect(const std::shared_ptr<Job>& job, const httplib::Request& req, Recording* rec);

// Check the connection every second while waiting for the scheduler, sending a keep-alive every five seconds.
template <class Poll>
bool wait_stream(httplib::DataSink& sink, const std::string& ping, Poll poll) {
  for (int quiet = 1; !poll(1000); ++quiet) {
    if (!sink.is_writable()) return false;
    if (quiet % 5 == 0 && !sink.write(ping.data(), ping.size())) return false;
  }
  return true;
}

// A job's events to the client as server-sent events (streaming responses), the part every API's stream shares.
// write(sink, next) writes the whole stream in the API's own events: next(&ev) gives the job's next event, sending
// `ping` every 5 s it waits (so proxies keep the connection), and is false once the client has gone; write is
// true when the stream is whole, false when the client went away.  A client gone, here or as the connection
// drops, cancels the job.  The stream holds the scheduler (`sched`) until it ends: a job reaches back into it.
// Every event of the job is shown to `rec` (null: the request log is off), logged once the job has ended, so that
// a request whose client went away is logged with what it cost: its usage and timing come with the terminal event,
// which a cancelled job sends within a round (collect_events waits for it so too).
template <class Write>
void stream_events(httplib::Response& res, const std::shared_ptr<Job>& job, std::shared_ptr<Scheduler> sched,
                   std::shared_ptr<Recording> rec, std::string ping, Write write) {
  res.set_header("Cache-Control", "no-cache");
  // Whether the job's terminal event was read, and the request logged: by the provider, or by the releaser where
  // the connection dropped before the provider ran.
  struct Ending {
    bool ended = false, logged = false;
  };
  auto ending = std::make_shared<Ending>();
  auto see = [rec, ending](const JobEvent& ev) {
    if (rec) rec->see(ev);
    ending->ended = ending->ended || ev.kind == JobEvent::kDone || ev.kind == JobEvent::kError;
  };
  // The client is gone: cancel the job; when request logging is on, drain to the terminal event so usage and timing
  // are recorded before releasing the worker thread.
  auto abandon = [job, rec, ending, see] {
    job->cancel();
    if (rec) {
      for (JobEvent ev; !ending->ended;)
        if (job->next(&ev, 1000)) see(ev);
      if (!ending->logged) rec->finish();
    }
    ending->logged = true;
  };
  res.set_chunked_content_provider(
      "text/event-stream",
      [job, sched, rec, ending, see, abandon, ping = std::move(ping), write = std::move(write)](
          size_t, httplib::DataSink& sink) mutable {
        auto next = [&](JobEvent* ev) {
          if (!wait_stream(sink, ping, [&](int ms) { return job->next(ev, ms); })) return false;
          see(*ev);
          return true;
        };
        if (!write(sink, next)) {
          abandon();
          return false;
        }
        if (rec) rec->finish();
        ending->logged = true;
        sink.done();
        return true;
      },
      [sched, ending, abandon](bool success) {
        if (!success && !ending->logged) abandon();
      });
}

// A streamed reply in an API's own events.  Each call says whether the client is still there; what an API has no event
// for, its writer leaves as it is here.
class ReplyWriter {
 public:
  virtual ~ReplyWriter() = default;
  virtual bool reasoning(const std::string& /*text*/) { return true; }
  virtual bool content(const JobEvent& ev) = 0;  // text, and its tokens' ids and logprobs where asked for
  // A tool call as the model writes it: its name, more of its arguments (JSON text), its end.
  virtual bool call_start(const std::string& /*name*/) { return true; }
  virtual bool call_delta(const std::string& /*arguments*/) { return true; }
  virtual bool call_end() { return true; }
  virtual bool call(const ToolCall& /*whole*/) { return true; }
  virtual bool end(const JobEvent& ev) = 0;  // kDone or kError; true: the stream is whole
};

// Writes a job's events by `out` to its end: stream_events' write, past what an API's stream begins with.
template <class Next>
bool write_reply(Next& next, ReplyWriter& out) {
  bool ok = true, call_open = false;
  JobEvent ev;
  while (ok && next(&ev)) {
    switch (ev.kind) {
      case JobEvent::kReasoning: ok = out.reasoning(ev.text); break;
      case JobEvent::kContent: ok = out.content(ev); break;
      case JobEvent::kToolCallStart:
        call_open = true;
        ok = out.call_start(ev.call.name);
        break;
      case JobEvent::kToolCallDelta: ok = ev.text.empty() || out.call_delta(ev.text); break;
      case JobEvent::kToolCall:
        ok = call_open ? out.call_end() : out.call(ev.call);
        call_open = false;
        break;
      case JobEvent::kDone:
      case JobEvent::kError: return out.end(ev);
    }
  }
  return false;  // the client went away
}

void add_openai_chat_routes(httplib::Server& http, Server* s);
void add_activations_routes(httplib::Server& http, Server* s);
void add_score_routes(httplib::Server& http, Server* s);
void add_anthropic_messages_routes(httplib::Server& http, Server* s);
void add_openai_responses_routes(httplib::Server& http, Server* s);
void add_telemetry_routes(httplib::Server& http, Server* s);
// What the model library counts a file not yet loaded against (plan::fit_file), in telemetry.cpp: the GPU budget the
// dashboard's memory figures give (the served model's ledger budget, else the device's free memory less the planner's
// reserve; 0 where the server has no reading) and the host memory a load may take.
plan::FitRoom fit_room(const Server& s);
void add_manage_routes(httplib::Server& http, Server* s);  // manage.cpp: the dashboard's model panel
ListenConfig make_listen_config(const std::string& bound_host, int port,
                                std::string_view requested_host = {});  // network.cpp
void add_network_routes(httplib::Server& http, Server* s, bool host_from_cli);
void add_request_log_routes(httplib::Server& http, Server* s);  // request_log.cpp: GET /v1/requests
void add_system_log_routes(httplib::Server& http, Server* s);   // system_log.cpp: GET /v1/logs

}  // namespace flyx::server
