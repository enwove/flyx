// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared HTTP, JSON, SSE, auth, security, query-parameter, and job-admission helpers for flyx-server routes.
#pragma once

#include <charconv>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "apps/common/engine_flags.h"
#include "apps/flyx-server/model_host.h"
#include "apps/flyx-server/request_log.h"
#include "core/ascii.h"
#include "core/document/document.h"
#include "core/exec/scheduler.h"
#include "httplib/httplib.h"

namespace flyx::server {

struct Server;
struct Collected;

inline constexpr const char* kSupersededMessage = "A newer request took over this conversation.";
inline constexpr const char* kCancelledMessage = "request cancelled";
// The SSE comment a stream sends while it waits (stream_events' ping where the API has no ping event of its own).
inline constexpr const char* kKeepAlive = ": keep-alive\n\n";

inline int output_tokens(const flyx_usage& u, int stop_token = -1) {
  return u.new_tokens + (stop_token >= 0 ? 1 : 0);
}

std::string new_id(const char* prefix);
long long unix_now();
std::string dump_json(const ojson& body);
// Appends `s` as a compact JSON string literal (including quotes), byte-identical to dump_json(ojson(s)).
void append_json_string(std::string* out, std::string_view s);
inline void append_int(std::string* dst, int v) {
  char buf[16];
  const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
  if (ec == std::errc{}) dst->append(buf, size_t(ptr - buf));
  else dst->append(std::to_string(v));
}
inline std::string json_str(const ojson& j, const char* key) {
  if (!j.is_object()) return {};
  const auto it = j.find(key);
  return (it != j.end() && it->is_string()) ? it->get<std::string>() : std::string();
}
inline bool json_has(const ojson& j, const char* key) {
  if (!j.is_object()) return false;
  const auto it = j.find(key);
  return it != j.end() && !it->is_null();
}
inline ojson str_or_null(std::string_view s) { return s.empty() ? ojson(nullptr) : ojson(s); }
void send_json(httplib::Response& res, int status, const ojson& body);
ojson openai_error_body(const std::string& msg, const char* type = "invalid_request_error",
                        const ojson& param = nullptr, const ojson& code = nullptr);
ojson anthropic_error_body(const std::string& msg, const char* type = "invalid_request_error");
void send_openai_error(httplib::Response& res, int status, const std::string& msg,
                       const char* type = "invalid_request_error", const ojson& param = nullptr,
                       const ojson& code = nullptr);
void send_anthropic_error(httplib::Response& res, int status, const std::string& msg,
                          const char* type = "invalid_request_error");
// The server's own error envelope, {"error": {"message", "type"}} (no param or code: not an API's).
void send_error(httplib::Response& res, int status, const std::string& msg, const char* type);

// Shared classification of a terminal JobEvent error across OpenAI Chat, Responses, and Anthropic handlers:
// each wire endpoint formats its own JSON envelope and wording from this classification.
struct ClassifiedJobError {
  enum class Kind {
    kContextLength,   // 400: prompt longer than the loaded context (ev.prompt_tokens > 0)
    kSuperseded,      // 409: replaced by a newer request for the same conversation
    kInvalidRequest,  // 400: tools or schema no grammar can be made from
    kUnavailable,     // 503: server stopped serving or queue wait expired
    kServer,          // 500: internal server error
  };
  Kind kind = Kind::kServer;
  int status = 500;
  const char* openai_type = "server_error";
  const char* anthropic_type = "api_error";
};
ClassifiedJobError classify_job_error(const JobEvent& ev);

// Format a terminal JobEvent error in OpenAI's wire envelope (`what` names the prompt field: "messages", "prompt",
// or "prompt_tokens") and return its HTTP status code.
int openai_job_error(const JobEvent& ev, const char* what, ojson* body);
void send_openai_job_error(httplib::Response& res, const JobEvent& ev, const char* what);
void send_openai_cancel_error(httplib::Response& res, bool superseded);

bool sse_data(httplib::DataSink& sink, const ojson& payload);
bool sse_event(httplib::DataSink& sink, std::string_view event, const ojson& payload);

enum class Access {
  kDashboardRead,  // Private dashboard metadata (/v1/telemetry, GET /v1/load): API key, direct loopback, or keyless
                   // LAN with a trusted listener Host (never forwarded)
  kManage,         // API key, direct loopback, or keyless LAN when lan_manage is effective and Host matches listener
  kLocalOrKeyed,   // API key or direct loopback (never keyless LAN; e.g. Hub mirror mutation)
  kLocalOnly,      // Direct loopback only (desktop dialogs, shell launch, closing local apps)
};

#if defined(_WIN32)
inline constexpr bool kDefaultWindowsPaths = true;
#else
inline constexpr bool kDefaultWindowsPaths = false;
#endif

// Result of probing whether a Windows path component is a reparse point (symlink/junction).
enum class ReparseState {
  kNone,            // Not a reparse point (ordinary file/directory or does not exist).
  kTarget,          // Symlink or mount point with decoded substitute target in `target`.
  kUnknownOrError,  // Reparse point inspection failed or encountered an unsupported/malformed tag (fail closed).
};

struct ReparseResult {
  ReparseState state = ReparseState::kNone;
  std::string target;
};

// Injectable filesystem probe for testing Windows mapped-drive and reparse-point checks without touching SMB.
struct PathSafetyProbe {
  std::function<bool(char drive_letter)> is_remote_drive;
  std::function<ReparseResult(std::string_view path)> reparse_info;
};

// Bearer token or x-api-key, when the server has a key.
bool authorized(const Server& s, const httplib::Request& req);
// Unified management access policy check.
bool has_access(const Server& s, const httplib::Request& req, Access level);
// Whether `req` came directly from this machine itself (loopback peer without proxy forwarding headers).
bool from_this_machine(const httplib::Request& req);
bool is_loopback_ip(const std::string& address);
// True for Windows UNC shares (\\server\share, //server/share) and Win32 device namespaces (\\?\..., \\.\...).
// Always false when windows_paths is false (POSIX paths like ///mnt/models are ordinary local paths).
bool is_unc_or_device_path(std::string_view path, bool windows_paths = kDefaultWindowsPaths);
// Whether `req` may pass `path` to local filesystem inspection: direct loopback always may; on Windows, remote
// callers may not trigger UNC/device lookups, mapped network drives (DRIVE_REMOTE), or symlinks/junctions whose
// target points to a UNC/device path or remote drive, unless lexically under an operator-configured --models-dir.
bool remote_path_allowed(const Server& s, const httplib::Request& req, std::string_view path,
                         bool windows_paths = kDefaultWindowsPaths, const PathSafetyProbe* probe = nullptr);
// Returns a lifetime-independent path predicate for async/deep filesystem operations (Hub cache reads, split shards,
// LoRA/drafter dir files, companion scans). Returns an empty predicate when loopback or !windows_paths.
PathAllowFn remote_path_policy(const Server& s, const httplib::Request& req,
                               bool windows_paths = kDefaultWindowsPaths, const PathSafetyProbe* probe = nullptr);
// Guard handler helper: returns true if remote_path_allowed; otherwise answers 403 and returns false.
bool require_local_path(const Server& s, const httplib::Request& req, httplib::Response& res, std::string_view path);
// Reject browser CSRF (all keyless requests) and loopback DNS rebinding when no --api-key guards the server.
bool browser_request_safe(const Server& s, const httplib::Request& req);
// Whether `req` is a page of another origin calling the inference API with leave to (Config's cors_*): a browser
// then lets the page read the answer, which says so.
bool cors_allowed(const Server& s, const httplib::Request& req);
// A --cors value as the origin it names ("https://host[:port]", an extension's "chrome-extension://ID", "null"), in
// lower case; "" when it names none.
std::string cors_origin_of(std::string_view value);
// What a request gets before any handler: the leave a browser asks for on behalf of another origin's page (its
// preflight answered, the answer to come marked), or a refusal of what a browser must not bring.  false when the
// request was answered here.
bool admit_browser_request(const Server& s, const httplib::Request& req, httplib::Response& res);

bool require_auth(const Server& s, const httplib::Request& req, httplib::Response& res, bool anthropic = false);
bool require_access(const Server& s, const httplib::Request& req, httplib::Response& res, Access level,
                    const char* what);
bool parse_json_object(const httplib::Request& req, httplib::Response& res, ojson* out, bool anthropic = false);
// What every generating endpoint does first: require_auth, then parse_json_object.
bool read_body(const Server& s, const httplib::Request& req, httplib::Response& res, ojson* body,
               bool anthropic = false);

// Query parameter parsers backed by apps::parse_whole / apps::parse_seed (falling back to dflt if absent/non-numeric).
int query_int(const httplib::Request& req, const char* name, int dflt, int lo, int hi);
uint64_t query_u64(const httplib::Request& req, const char* name, uint64_t dflt);

// Leave the caller's default in place when the field is missing or null.
bool read_optional_bool(const ojson& body, const char* key, bool* value, std::string* err);
bool read_optional_string(const ojson& body, const char* key, std::string* value, std::string* err);
// Strict JSON 32-bit signed integer parser: rejects booleans, floats, strings, and out-of-range uint64/int64 values.
bool parse_int32_value(const ojson& v, int32_t* out);
// Parse a non-empty JSON array of non-negative 32-bit token IDs (enforces `max_len` when > 0).
bool parse_token_array(const ojson& arr, const char* name, size_t max_len, std::vector<int32_t>* out, std::string* err);
// Parse OpenAI chat prompt fields (`messages`, `tools`, `tool_choice`/`response_format`, `reasoning_effort`,
// `enable_thinking`, `chat_template_kwargs`) into `in`.
bool parse_openai_chat_prompt(Server* s, const ojson& body, Request* in, std::string* err);
// Initialize a prefill-only Request (`label`, session key, `split_output = false`, `prefill_only = true`,
// `max_new_tokens = 0`) and parse its mutually exclusive prompt input (`prompt_tokens`, `prompt`, or `messages`)
// plus optional `prefix_reuse` (default true). On success, sets `*input_what` to the chosen field name.
bool parse_prefill_prompt(Server* s, const httplib::Request& req, const ojson& body, const char* label, Request* in,
                          const char** input_what, std::string* err);
// OpenAI reasoning effort ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max"):
// "none" and "off" disable thinking, other values enable it, and all reach the template as kwargs["reasoning_effort"].
bool read_reasoning_effort(const ojson& v, const char* field, ojson* effort, ojson* request_kwargs, std::string* err);
// Request kwargs override structured fields and startup defaults.
bool read_chat_options(const ojson& body, const ojson& defaults, ojson& request_kwargs, ChatOptions* out, std::string* err);
// Parse an optional integer token limit (clamping values above INT_MAX without signed overflow).
// Missing or null leaves *out unchanged; when allow_zero is true, 0 sets *is_zero = true.
bool read_optional_token_limit(const ojson& body, const char* key, bool allow_zero, bool* is_zero, int* out,
                               std::string* err);
// temperature / top_p / top_k / seed / presence_penalty / frequency_penalty
// from a request body; request values win over the server defaults for the thinking mode.
// When explicit_profile is non-null, sets *explicit_profile = true if the request named a sampling_profile.
bool read_sampling(const ojson& body, bool thinking, apps::SamplingOverrides* out, apps::SamplingMode* mode,
                   std::string* err, bool* explicit_profile = nullptr);
// "ignore_eos" (a benchmark's fixed-length reply): true goes on past the model's end-of-sequence tokens, so a reply
// ends only at its token limit or a stop string.  Missing, null or false keeps the default: the model's end ends it.
bool read_ignore_eos(const ojson& body, Request* in, std::string* err);
// "workload" ("auto", "chat", "agent" or "batch") and "first_output_weight" (a number from 0 to 1e6): the request's own
// choice of what its reply's time is worth (GenerateRequest::workload), which the engine holds against the load's
// (Engine::reply_objective); POST /v1/load's pair, the load's choice (want_from_json, whose weight may also be "auto").
// Missing or null leaves each unset; a body that is refused leaves `out` as it was.
bool read_workload(const ojson& body, plan::WorkloadChoice* out, std::string* err);
// "stop": a string or a list of strings.
bool read_stop(const ojson& v, std::vector<std::string>* out, std::string* err);

// The session a request names, as Request::session_key: a digest of the client's value (never the value itself, which
// can be a secret), from the first of these that holds one: the headers x-flyx-session-id, x-session-id,
// x-claude-code-session-id, x-codex-session-id, x-conversation-id and thread-id, then the body's prompt_cache_key
// (OpenAI's; a client can give one to several conversations, so it comes after the headers that name one).  A Claude
// Code subagent's x-claude-code-agent-id is part of the key.  A value counts with its surrounding spaces and tabs
// removed, when that leaves 1 to kMaxSessionValue bytes and no control characters.  "" when nothing names a session.
// (Anthropic's metadata.user_id is not read: it names a user, who can hold many conversations at once.)
inline constexpr size_t kMaxSessionValue = 512;
std::string session_key(const httplib::Request& req, const ojson* body);

// Conversation identity used by the replacement rule (docs/server.md, Session affinity): each API keeps its own
// namespace prefix so opaque client ids cannot collide across protocols.
enum class ConversationScope {
  kChat,       // /v1/chat/completions: "chat:" + session_key
  kResponses,  // /v1/responses: "responses:" + thread-id header
  kMessages,   // /v1/messages: "messages:" + len(session) + ":" + x-claude-code-session-id + x-claude-code-agent-id
};
std::string conversation_id(const httplib::Request& req, std::string_view session_key, ConversationScope scope);

// How a request's documents are read for the model served now: a scanned PDF page as its image where it reads images.
document::Options document_options(Server* s);

// The model a request goes to (*out), or false with 503 answered when the server has none.
bool serving(Server* s, httplib::Response& res, ModelHost::Served* out, bool anthropic = false);

struct AdmittedJob {
  ModelHost::Served served;
  SamplingParams sampling;
  std::shared_ptr<Job> job;
  std::string id;
  std::shared_ptr<Recording> rec;
};

// Shared admission pipeline: check serving -> mint id -> submit -> wait_start -> start RequestLog recording.
bool admit_job(Server* s, httplib::Response& res, Request in, const char* api, const char* id_prefix, bool stream,
               const ojson& body, RequestLog::Arrival arrival, bool anthropic, bool set_response_id,
               const std::function<void(httplib::Response&, const JobEvent&)>& on_refused, AdmittedJob* out);
// Collect a non-streaming OpenAI-format job; returns false with the job or cancellation error already sent.
bool collect_openai_reply(const AdmittedJob& ad, const httplib::Request& req, httplib::Response& res, const char* what,
                          Collected* out);
// Admit and collect a non-streaming OpenAI-format job (used by /v1/activations and /v1/score).
// Returns false with the HTTP error already written to `res`.
bool run_openai_job(Server* s, const httplib::Request& req, httplib::Response& res, Request in, const char* api,
                    const char* id_prefix, const ojson& body, RequestLog::Arrival arrival, const char* input_what,
                    AdmittedJob* ad_out, Collected* collected_out);

}  // namespace flyx::server
