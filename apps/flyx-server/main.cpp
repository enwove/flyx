// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// flyx serve: OpenAI- and Anthropic-compatible HTTP API, a command of the one flyx executable (apps/flyx-cli/main.cpp;
// called by the name flyx-server, a link to it, the same).
//
//   flyx serve [MODEL] [--host 127.0.0.1] [--port 8080] [options]
//
// MODEL: a .gguf or .flyx file, or a Hugging Face name (org/name:QUANT), fetched into the Hugging Face cache.  Without
// one the server starts with the model it served last (the settings file), else none: the dashboard's model panel
// loads one, and loads another while it runs.
//
// Endpoints: POST /v1/chat/completions, POST /v1/completions, GET /v1/models,
// POST /v1/responses, GET / DELETE /v1/responses/{id} (OpenAI); POST
// /v1/messages, POST /v1/messages/count_tokens (Anthropic); GET /v1/telemetry
// (monitoring), GET /v1/requests (the last requests), GET
// /v1/logs (the last lines on standard error), GET
// /health; GET / (a browser: the dashboard page, else the endpoints as JSON),
// GET /dashboard and its files under /dashboard/. One thread runs the model; requests queue behind it.
//
// On a terminal it draws its dashboard there (monitor.h: the model loading,
// then the live panel and its log) and opens the native console (flyx-ui) or
// the web dashboard once it serves; --no-monitor and --ui none / --no-browser
// leave either out, and neither auto-opens when its output is not a terminal
// (unless --ui is given explicitly).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

#include "apps/common/api_key.h"
#include "apps/common/defaults.h"
#include "apps/common/engine_flags.h"
#include "apps/common/model_source.h"
#include "apps/common/numbers.h"
#include "apps/flyx-cli/monitor.h"
#include "apps/flyx-server/server.h"
#include "apps/flyx-server/ui_launch.h"
#include "core/interfaces/options.h"
#include "core/os/env.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/resources/core_ledger.h"

namespace {

// A request body this large holds a core of the ledger while it is handled (set_pre_routing_handler below).
constexpr uint64_t kLeasedBody = uint64_t(64) << 10;

volatile std::sig_atomic_t g_stop_signal = 0;

class Listener : public httplib::Server {
 public:
  std::string bound_host(const std::string& requested) const {
    std::string address;
    int port = 0;
    httplib::detail::get_local_ip_and_port(svr_sock_, address, port);
    return address.empty() ? requested : address;
  }
};

void on_signal(int) { g_stop_signal = 1; }

// The address a browser on this machine reaches a server listening on `host` at.
std::string local_url(const std::string& host, int port) {
  std::string h = host;
  if (h == "::") h = "::1";
  else if (h == "0.0.0.0" || h.empty()) h = "127.0.0.1";
  if (h.find(':') != std::string::npos && h.front() != '[') h = "[" + h + "]";
  return "http://" + h + ":" + std::to_string(port);
}

bool flyx_running_at(const std::string& url) {
  httplib::Client cli(url);
  cli.set_connection_timeout(0, 200000);
  cli.set_read_timeout(0, 300000);
  auto res = cli.Get("/", {{"Accept", "application/json"}});
  if (!res || res->status != 200) return false;
  const flyx::ojson body = flyx::interfaces::parse_json(res->body);
  return body.is_object() && body.contains("name") && body["name"] == "flyx";
}

// Keep an Explorer-launched console window open long enough for the user to read a startup error.
void pause_owned_console() {
  if (!flyx::os::owns_console()) return;
  flyx::os::write_original_stderr("\nPress Enter to close...");
  (void)std::getchar();
}

[[noreturn]] void usage(bool asked = false) {
  std::fprintf(asked ? stdout : stderr,
               "usage: flyx serve [MODEL] [options]      (flyx-server [MODEL] [options]: the same)\n"
               "  MODEL                a .gguf or .flyx file, or a Hugging Face name (org/name:QUANT), fetched into\n"
               "                       the Hugging Face cache; without it the last model served, or none until the\n"
               "                       dashboard's model panel loads one\n"
               "  --host H             listen address, overriding the dashboard LAN setting (default 127.0.0.1)\n"
               "  --port P             port (default 8080, 0 lets the OS choose)\n"
               "  --name NAME          model name reported by the API (default: the file's name)\n"
               "  --models-dir DIR     a directory of model files (.gguf, .flyx) the dashboard lists beside the\n"
               "                       Hugging Face cache's, searched 6 directories deep (repeatable; FLYX_MODELS_DIR:\n"
               "                       more, separated as PATH is); flyx never deletes from it\n"
               "  --sessions N         concurrent conversations, no more than fit (default up to 8 while keeping\n"
               "                       AUTO's resident exact KV prefix on GPU before its Strata switch)\n"
               "  --host-cache GB      host memory for the checkpoints of conversations that gave their session\n"
               "                       to another, loaded when they come back (default 8, less when a long context's\n"
               "                       K/V take host memory first; 0: none)\n"
               "  --kv-disk DIR[:GB]   keep reusable prompt prefixes on disk as the conversation grows, and spill\n"
               "                       host checkpoints there when memory runs short (default GB: 64, at most\n"
               "                       half the free space)\n"
               "  --no-batch           requests running at once take turns, a round each, instead of sharing rounds\n"
               "  --no-think           requests that do not say otherwise get no thinking block\n"
               "  --chat-template-kwargs JSON  default chat template variables for every chat request (JSON object)\n"
               "  --keep-billing-header  keep Claude Code's x-anthropic-billing-header line in the system prompt\n"
               "                       (left out by default: it changes on every request and defeats prompt reuse)\n"
               "  --sampling-profile NAME  thinking (default) or thinking_coding for thinking requests\n"
               "  --temperature T      default sampling for requests that do not set it\n"
               "  --top-p P / --top-k K\n"
               "  --presence-penalty P  default presence penalty (-2..2; default: model's own, else 0)\n"
               "  --frequency-penalty F  default frequency penalty (-2..2; default: model's own, else 0)\n"
               "  --api-key KEY        require this key (Authorization: Bearer KEY or x-api-key; default: FLYX_API_KEY)\n"
               "  --no-auth            allow LAN management (loading models, logs, requests, settings) without an API\n"
               "                       key on a trusted network; overrides FLYX_API_KEY (cannot combine with --api-key)\n"
               "  --cors ORIGIN        let the pages of ORIGIN call the API from a browser (repeatable): https://host[:port],\n"
               "                       an extension's origin, null (a page opened from a file); '*': any page; none: not\n"
               "                       even this machine's own pages (localhost), which may by default\n"
               "  --max-tokens N       the most tokens a reply takes when its request names no limit (default 0: the\n"
               "                       model's own generation limit if its file has one, else up to the end of the\n"
               "                       context, as other servers do)\n"
               "  --queue N            requests allowed to wait (default 16)\n"
               "  --queue-timeout S    longest wait in the queue (default 600)\n"
               "  --idle-unload S      free sessions after S idle seconds (default 0 = never)\n"
               "  --keep-alive S       unload the model after S idle seconds, reload on demand (default 0 = never)\n"
               "  --exit-on-device-failure  exit non-zero after finishing in-flight error responses if a fatal\n"
               "                       device error or persistent OOM latches (for process supervisors)\n"
               "  --threads N          HTTP worker threads (default 64): one per request in flight, queued or running\n"
               "  --no-monitor         no dashboard on the terminal, the log as it comes (also when the output is\n"
               "                       not a terminal)\n"
               "  --ui MODE            UI to open once serving: auto (default: flyx-ui if installed, else browser),\n"
               "                       native (flyx-ui only), web (browser only), or none\n"
               "  --no-browser         same as --ui none (cannot combine with --ui)\n"
               "  --no-request-log     keep no log of requests: by default the last 50 prompts and answers are kept\n"
               "                       in memory (never on disk) for the dashboard, readable from this machine or\n"
               "                       with the API key (GET /v1/requests)\n"
               "  --no-system-log      keep no log of what the server writes to standard error: by default the last\n"
               "                       2000 lines are kept in memory for the dashboard's Logs page (GET /v1/logs)\n"
               "  --dashboard-dir DIR  serve the dashboard's files from DIR (apps/flyx-server/dashboard in the\n"
               "                       repository) where it has them: a change to the page shows on a reload\n"
               "  -v                   log every request\n"
               "the engine:\n%s",
               flyx::apps::engine_flags_help().c_str());
  std::exit(asked ? 0 : 2);
}

// An option that cannot be followed: which one and why, not the usage it would be lost in.
[[noreturn]] void bad_usage(const std::string& why) {
  std::fprintf(stderr, "error: %s (flyx serve --help lists the options)\n", why.c_str());
  std::exit(2);
}

// --host takes an address alone.  "0.0.0.0:3456" or "[::]:3456" would be looked up as a host name, and its failed
// listen would read as a port in use, so a port after the address is refused with the flags that say it.  An IPv6
// address without brackets ("::", "fe80::1") has more than one colon and is taken as it is.
std::string host_flag(const std::string& v) {
  const size_t colon = v.rfind(':');
  if (colon == std::string::npos || colon + 1 == v.size() ||
      v.find_first_not_of("0123456789", colon + 1) != std::string::npos)
    return v;
  const bool bracketed = v.front() == '[' && colon > 0 && v[colon - 1] == ']';
  if (!bracketed && v.find(':') != colon) return v;
  const std::string address = bracketed ? v.substr(1, colon - 2) : v.substr(0, colon);
  bad_usage("--host " + v + ": the address alone, the port with --port (--host " + address + " --port " +
            v.substr(colon + 1) + ")");
}

// --kv-disk DIR[:GB]: GB after the last colon when it is a number (a Windows drive's colon is not).
void kv_disk(const std::string& v, flyx::SchedulerOptions* so) {
  const size_t colon = v.rfind(':');
  std::string dir = v;
  double gb = -1;
  if (colon != std::string::npos && colon + 1 < v.size() &&
      v.find_first_not_of("0123456789.", colon + 1) == std::string::npos) {
    dir = v.substr(0, colon);
    gb = flyx::apps::number_flag("--kv-disk", v.substr(colon + 1), 0, 1e6);
  }
  if (dir.empty()) std::fprintf(stderr, "error: --kv-disk DIR[:GB]\n"), std::exit(2);
  uint64_t bytes = gb >= 0 ? uint64_t(gb * 1e9) : flyx::apps::kDefaultDiskCacheBytes;
  if (gb < 0) {
    std::error_code ec;
    auto p = flyx::os::to_path(dir);
    while (!p.empty() && !std::filesystem::exists(p, ec) && p.has_parent_path() && p.parent_path() != p)
      p = p.parent_path();
    const std::filesystem::space_info s = std::filesystem::space(p, ec);
    if (!ec) bytes = std::min<uint64_t>(bytes, s.available / 2);
  }
  so->disk_cache_dir = dir;
  so->disk_cache_bytes = bytes;
}

}  // namespace

namespace flyx::server {

namespace {

// What the command line asks for.
struct ServeArgs {
  std::string model, name;
  std::optional<std::string> host;
  std::vector<std::string> models_dirs;
  std::string dashboard_dir;  // --dashboard-dir: the page's files read from here first
  int port = flyx::apps::kDefaultPort, threads = flyx::apps::kDefaultHttpThreads;
  bool port_given = false, no_auth = false, exit_on_device_failure = false;
  bool monitor_wanted = true, request_log = true, system_log = true;
  UiMode ui_mode = UiMode::Auto;
  bool ui_explicit = false, no_browser = false;
  EngineOptions eo;
  SchedulerOptions so;
  apps::SamplingOverrides sampling;
  Config cfg;
};

// One optional positional MODEL (before or after options) and the options (argv[0]: "serve", or the name the
// executable was called by).  A bad option prints the usage and exits.
ServeArgs parse_args(int argc, char** argv) {
  ServeArgs a;
  a.eo.ctx_max = true;  // default: model's trained context, or the longest GPU and host memory hold
  bool no_think = false;
  for (int i = 1; i < argc; ++i) {
    const std::string f = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) bad_usage(f + " needs a value");
      return argv[++i];
    };
    if (f == "--host") a.host = host_flag(next());
    else if (f == "--port") {
      a.port = apps::whole_flag("--port", next(), 0, 65535);
      a.port_given = true;
    }
    else if (f == "--name") a.name = next();
    else if (f == "--models-dir") a.models_dirs.push_back(next());
    else if (f == "--help" || f == "-h") usage(true);
    else if (f == "--sessions") a.so.max_sessions = apps::whole_flag("--sessions", next(), 1, INT_MAX);
    else if (f == "--host-cache") a.so.host_cache_bytes = uint64_t(apps::number_flag("--host-cache", next(), 0, 1e9) * 1e9);
    else if (f == "--kv-disk") kv_disk(next(), &a.so);
    else if (f == "--no-batch") a.so.batch_rounds = false;
    else if (f == "--no-think") no_think = true;
    else if (f == "--chat-template-kwargs") a.cfg.chat_defaults = apps::chat_template_kwargs_flag(next());
    else if (f == "--keep-billing-header") a.cfg.keep_billing_header = true;
    else if (f == "--sampling-profile") a.sampling.thinking_profile = apps::thinking_profile_flag(next());
    else if (apps::sampling_flag(f, next, &a.sampling)) continue;
    else if (f == "--api-key") a.cfg.api_key = next();
    else if (f == "--no-auth") a.no_auth = true;
    else if (f == "--cors") {
      const std::string v = next();
      if (v == "*") a.cfg.cors_any = true;
      else if (v == "none") a.cfg.cors_loopback = false;
      else if (const std::string o = cors_origin_of(v); !o.empty()) a.cfg.cors_origins.push_back(o);
      else bad_usage("--cors " + v + ": an origin (https://host[:port], chrome-extension://ID, null), '*' or none");
    }
    else if (f == "--max-tokens") a.eo.max_new_tokens = apps::whole_flag("--max-tokens", next(), 0, INT_MAX);
    else if (f == "--queue") a.so.queue_limit = apps::whole_flag("--queue", next(), 1, INT_MAX);
    else if (f == "--queue-timeout") a.so.queue_timeout_ms = apps::whole_flag("--queue-timeout", next(), 1, INT_MAX / 1000) * 1000;
    else if (f == "--idle-unload") a.so.idle_unload_ms = apps::whole_flag("--idle-unload", next(), 0, INT_MAX / 1000) * 1000;
    else if (f == "--keep-alive") a.so.keep_alive_ms = apps::whole_flag("--keep-alive", next(), 0, INT_MAX / 1000) * 1000;
    else if (f == "--exit-on-device-failure") a.exit_on_device_failure = true;
    else if (f == "--threads") a.threads = apps::whole_flag("--threads", next(), 1, 4096);
    else if (f == "--no-monitor") a.monitor_wanted = false;
    else if (f == "--ui") {
      const std::string v = next();
      if (!parse_ui_mode(v, &a.ui_mode)) bad_usage("--ui expects auto, native, web, or none");
      a.ui_explicit = true;
    }
    else if (f == "--no-browser") {
      a.no_browser = true;
      a.ui_mode = UiMode::None;
    }
    else if (f == "--no-request-log") a.request_log = false;
    else if (f == "--no-system-log") a.system_log = false;
    else if (f == "--dashboard-dir") a.dashboard_dir = next();
    else if (f == "-v") a.so.verbose = a.eo.verbose = 1;
    else if (!apps::engine_flag(f, next, &a.eo)) {
      if (!f.empty() && f[0] == '-') bad_usage("unknown option " + f);
      if (!a.model.empty()) bad_usage("unexpected argument '" + f + "' (one model at most)");
      a.model = f;
    }
  }
  if (no_think) a.cfg.chat_defaults["enable_thinking"] = false;
  if (a.no_auth && !a.cfg.api_key.empty()) bad_usage("--no-auth cannot be combined with --api-key");
  if (a.no_browser && a.ui_explicit) bad_usage("--no-browser cannot be combined with --ui");
  if (!a.no_auth && a.cfg.api_key.empty()) a.cfg.api_key = apps::api_key_from_env();
  for (const std::string& d : apps::models_dirs_from_env()) a.models_dirs.push_back(d);
  return a;
}

// The dashboard's files: built in, or from --dashboard-dir where that has the file, so a change to
// the page shows on a reload.  `path` is the file's path under /dashboard/; nothing outside the directory is read.
const char* content_type(const std::string& path) {
  const size_t dot = path.rfind('.');
  if (dot == std::string::npos) return "application/octet-stream";
  const std::string ext = path.substr(dot + 1);
  return ext == "html" ? "text/html; charset=utf-8" : ext == "js" ? "text/javascript; charset=utf-8"
       : ext == "css" ? "text/css; charset=utf-8" : ext == "svg" ? "image/svg+xml"
       : ext == "ico" ? "image/x-icon" : ext == "png" ? "image/png" : "application/octet-stream";
}
bool dashboard_file(const std::string& dir, const std::string& path, bool allow_gzip, std::string* body,
                    bool* gzipped) {
  *gzipped = false;
  if (path.empty() || path.find("..") != std::string::npos || path.find('\\') != std::string::npos ||
      path.find(':') != std::string::npos || path.find('\0') != std::string::npos || path[0] == '/')
    return false;
  if (!dir.empty()) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path rel = os::to_path(path);
    if (!rel.is_absolute() && !rel.has_root_name() && !rel.has_root_directory()) {
      const fs::path base = fs::weakly_canonical(os::to_path(dir), ec);
      const fs::path target = ec ? fs::path{} : fs::weakly_canonical(base / rel, ec);
      bool inside = !ec && !base.empty() && !target.empty();
      if (inside) {
        auto bi = base.begin(), ti = target.begin();
        for (; bi != base.end() && ti != target.end(); ++bi, ++ti)
          if (*bi != *ti) {
            inside = false;
            break;
          }
        if (bi != base.end() || ti == target.end()) inside = false;
      }
      constexpr uintmax_t kMaxAssetBytes = uintmax_t(16) << 20;
      if (inside && fs::is_regular_file(target, ec) && !ec) {
        const uintmax_t sz = fs::file_size(target, ec);
        if (!ec && sz <= kMaxAssetBytes) {
          std::ifstream f(target, std::ios::binary);
          if (f) {
            body->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            return true;
          }
        }
      }
    }
  }
  for (size_t i = 0; i < kDashboardFilesCount; ++i)
    if (path == kDashboardFiles[i].path) {
      const EmbeddedFile& e = kDashboardFiles[i];
      if (e.raw_size == 0) {
        body->assign(reinterpret_cast<const char*>(e.data), e.size);
        return true;
      }
      if (allow_gzip) {
        body->assign(reinterpret_cast<const char*>(e.data), e.size);
        *gzipped = true;
        return true;
      }
      return gunzip_embedded(e.data, e.size, e.raw_size, body);
    }
  return false;
}

// The routes besides the APIs': /health, the dashboard (built in: to a browser at /, at /dashboard to anyone, its
// files under /dashboard/), and errors as JSON.
void add_base_routes(httplib::Server& http, ModelHost& models, const std::string& dashboard_dir) {
  http.Get("/health", [&models](const httplib::Request&, httplib::Response& res) {
    const ModelHost::Served m = models.served();
    // A lost device serves nothing more (Scheduler::device_failure): unhealthy until flyx restarts.
    const std::string failure = m.sched ? m.sched->device_failure() : std::string();
    ojson body{{"status", failure.empty() ? "ok" : "error"}, {"model", m.sched ? ojson(m.name) : ojson(nullptr)},
               {"queued", m.sched ? m.sched->queued() : 0}, {"loaded", m.sched && m.sched->is_loaded()},
               {"load", models.status().value("state", "none")}};
    if (!failure.empty()) body["error"] = failure;
    send_json(res, failure.empty() ? 200 : 503, body);
  });
  // no-cache: the browser asks again each time, so a new build (or a file edited under --dashboard-dir) is what loads.
  auto file = [dashboard_dir](const httplib::Request& req, const std::string& path, httplib::Response& res) {
    std::string body;
    bool gzipped = false;
    const bool allow_gzip = accepts_gzip(req.get_header_value("Accept-Encoding"));
    if (!dashboard_file(dashboard_dir, path, allow_gzip, &body, &gzipped)) {
      send_error(res, 404, "no such file: /dashboard/" + path, "not_found");
      return;
    }
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Vary", "Accept-Encoding");
    if (gzipped) res.set_header("Content-Encoding", "gzip");
    res.set_content(std::move(body), content_type(path));
  };
  auto page = [file](const httplib::Request& req, httplib::Response& res) { file(req, "index.html", res); };
  http.Get("/", [&models, page](const httplib::Request& req, httplib::Response& res) {
    if (req.get_header_value("Accept").find("text/html") != std::string::npos) return page(req, res);
    const ModelHost::Served m = models.served();
    send_json(res, 200, {{"name", "flyx"}, {"model", m.sched ? ojson(m.name) : ojson(nullptr)},
                         {"endpoints", {"/v1/chat/completions", "/v1/completions", "/v1/activations", "/v1/score",
                                        "/v1/models", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens",
                                        "/v1/telemetry", "/v1/load", "/v1/unload", "/v1/hub/config", "/v1/hub/search",
                                        "/v1/hub/files", "/v1/hub/cached", "/v1/hub/dir", "/v1/requests",
                                        "/v1/logs", "/v1/settings/network", "/v1/settings/startup", "/health",
                                        "/dashboard"}}});
  });
  http.Get("/favicon.ico", [file](const httplib::Request& req, httplib::Response& res) {
    file(req, "brand/favicon.ico", res);
  });
  http.Get("/dashboard", [page](const httplib::Request& req, httplib::Response& res) { page(req, res); });
  http.Get("/dashboard/", [page](const httplib::Request& req, httplib::Response& res) { page(req, res); });
  http.Get(R"(/dashboard/(.+))", [file](const httplib::Request& req, httplib::Response& res) {
    file(req, req.matches[1], res);
  });
  http.set_exception_handler([](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
    std::string msg = "internal error";
    try {
      std::rethrow_exception(ep);
    } catch (const std::exception& e) {
      msg = e.what();
    } catch (...) {
    }
    if (req.path.starts_with("/v1/messages")) send_anthropic_error(res, 500, msg, "api_error");
    else send_error(res, 500, msg, "server_error");
  });
}

// Coordinates clean shutdown when --exit-on-device-failure is enabled: records the latched reason once, rejects
// late requests with 503 immediately without letting them extend the drain, and waits for requests that were already
// in flight to finish writing their full HTTP/SSE responses before closing the listening socket.
class DeviceFailureShutdown {
 public:
  explicit DeviceFailureShutdown(bool enabled) : enabled_(enabled) {}

  void trigger(const std::string& why) {
    if (!enabled_) return;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (triggered_) return;
      triggered_ = true;
      reason_ = why;
      triggered_fast_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
  }

  // Returns true if this request entered before device-failure shutdown triggered (and is now tracked in in_flight_);
  // returns false with *reason if shutdown has already triggered so the caller can return 503 immediately.
  bool enter_request(std::string* reason) {
    if (!enabled_) return true;
    leave_request();  // clear any stale mark if an earlier request on a keep-alive connection aborted before logger
    std::lock_guard<std::mutex> lock(mu_);
    if (triggered_) {
      if (reason) *reason = reason_;
      return false;
    }
    ++in_flight_;
    t_in_flight() = true;
    return true;
  }

  void leave_request() {
    if (!t_in_flight()) return;
    t_in_flight() = false;
    std::lock_guard<std::mutex> lock(mu_);
    if (in_flight_ > 0 && --in_flight_ == 0 && triggered_) cv_.notify_all();
  }

  bool enabled() const { return enabled_; }

  bool triggered_fast() const { return triggered_fast_.load(std::memory_order_acquire); }

  bool is_triggered(std::string* reason = nullptr) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (triggered_ && reason) *reason = reason_;
    return triggered_;
  }

  int in_flight_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return in_flight_;
  }

  template <class Pred>
  void wait_until(Pred&& pred, int poll_ms) {
    std::unique_lock<std::mutex> lock(mu_);
    while (!pred(triggered_, in_flight_)) cv_.wait_for(lock, std::chrono::milliseconds(poll_ms));
  }

 private:
  static bool& t_in_flight() {
    thread_local bool active = false;
    return active;
  }

  const bool enabled_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool triggered_ = false;
  std::atomic<bool> triggered_fast_{false};
  std::string reason_;
  int in_flight_ = 0;
};

}  // namespace

int run(int argc, char** argv) {
  const ServeArgs args = parse_args(argc, argv);
  const std::string& model = args.model;
  const std::string host = args.host ? *args.host : ModelHost::lan_access() ? "0.0.0.0" : apps::kDefaultHost;
  int port = args.port;
  const EngineOptions& eo = args.eo;
  const Config& cfg = args.cfg;
  const bool interactive = os::stdout_is_terminal() && os::stdin_is_terminal();

  // The port first: one in use says so (or steps aside to a free port when --port was not pinned) before the
  // terminal dashboard opens or the model takes its time to load.
  // One server a port.  httplib's default lets a second process bind a port in use (SO_REUSEPORT on Linux, where the
  // kernel then deals connections between the two; SO_REUSEADDR on Windows, where which of them answers is not
  // defined), so a second `flyx serve` started by mistake would take half the requests with another model.
  auto make_http = [] {
    auto s = std::make_unique<Listener>();
    s->set_socket_options([](socket_t sock) {
      const int on = 1;
#ifdef _WIN32
      setsockopt(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&on), sizeof(on));
#else
      setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));  // a restart binds while old connections linger
#endif
    });
    return s;
  };
  std::unique_ptr<Listener> http_ptr;
  for (int p = port; p > 0 && p <= std::min(65535, port + 32); ++p) {
    auto cand = make_http();
    if (cand->bind_to_port(host, p)) {
      http_ptr = std::move(cand);
      port = p;
      break;
    }
    if (args.port_given) break;
    const std::string existing = local_url(host, p);
    if (flyx_running_at(existing)) {
      if (os::owns_console()) {
        if (args.ui_mode != UiMode::None) {
          const UiLaunchResult r = launch_ui(args.ui_mode, existing, cfg.api_key, /*has_browser_fallback=*/true);
          if (!r.notice.empty()) os::write_original_stderr("flyx-server: " + r.notice + "\n");
        }
        os::write_original_stderr("flyx-server: already running at " + existing + "/\n");
        return 0;
      }
      os::write_original_stderr("error: flyx-server is already running at " + existing +
                                "/ (--port N starts another)\n");
      return 1;
    }
  }
  if (!http_ptr && (port == 0 || !args.port_given)) {
    auto cand = make_http();
    const int any = cand->bind_to_any_port(host);
    if (any > 0) {
      http_ptr = std::move(cand);
      port = any;
    }
  }
  if (!http_ptr) {
    os::write_original_stderr("error: cannot listen on " + host + ":" + std::to_string(port) +
                              " (in use by another flyx serve or another program? --port N takes another)\n");
    pause_owned_console();
    return 1;
  }
  httplib::Server& http = *http_ptr;
  const std::string bound_host = http_ptr->bound_host(host);

  // On a terminal: the dashboard from now on (what the process writes to standard error goes into its log), and the
  // page in the browser once the server answers.
  const std::string base = local_url(host, port);
  // Immortal singleton: os::capture_stderr()'s detached reader thread runs until process exit, so anything its
  // callback touches must outlive static destructors.
  struct StderrState {
    std::atomic<bool> into_dashboard{false};
    SystemLog system_log;  // single stderr buffer backing both GET /v1/logs and the terminal dashboard
    std::mutex exit_log_mu;
    std::condition_variable exit_log_cv;
    bool saw_device_failure_exit_log = false;
  };
  static auto* const stderr_state = new StderrState();
  stderr_state->into_dashboard.store(false, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(stderr_state->exit_log_mu);
    stderr_state->saw_device_failure_exit_log = false;
  }
  static constexpr char kDeviceFailureExitLogPrefix[] = "flyx-server: exiting due to --exit-on-device-failure:";
  const bool captured = (args.system_log || (args.monitor_wanted && interactive)) &&
                        os::capture_stderr([](const std::string& line) {
                          stderr_state->system_log.add(line);
                          if (!stderr_state->into_dashboard.load(std::memory_order_acquire))
                            os::write_original_stderr(line + "\n");
                          if (line.find(kDeviceFailureExitLogPrefix) != std::string::npos) {
                            {
                              std::lock_guard<std::mutex> lock(stderr_state->exit_log_mu);
                              stderr_state->saw_device_failure_exit_log = true;
                            }
                            stderr_state->exit_log_cv.notify_all();
                          }
                        });
  stderr_state->system_log.set_enabled(captured && args.system_log);
  monitor::ServeView view;
  view.model = model.empty() ? "no model yet: name one on the page" : model;
  view.url = base;
  view.key = cfg.api_key;
  view.page = base + "/";
  view.recent_logs = [](size_t n) { return stderr_state->system_log.last(n); };
  // Pressing `o` in the terminal monitor opens the UI even if startup auto-open was disabled with --no-browser.
  const UiMode open_mode = args.ui_mode == UiMode::None ? UiMode::Auto : args.ui_mode;
  view.open_page = [open_mode, base, api_key = cfg.api_key]() -> std::string {
    return launch_ui(open_mode, base, api_key, /*has_browser_fallback=*/true).notice;
  };
  g_stop_signal = 0;
  std::atomic<bool> startup_abort{false};
  std::thread dashboard;
  if (args.monitor_wanted && interactive && captured) {
    stderr_state->into_dashboard.store(true, std::memory_order_release);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    dashboard = std::thread([&view, &startup_abort] {
      monitor::serve_dashboard(&view);
      if (view.listening || startup_abort.load()) return;
      // Quit while the model loads: the loading cannot be cut short, so the process goes now (as Ctrl-C did).
      stderr_state->into_dashboard.store(false, std::memory_order_release);
      std::string tail;
      for (const auto& l : stderr_state->system_log.last(12)) tail += l + "\n";
      os::write_original_stderr(tail + "flyx-server: stopped while loading\n");
      std::_Exit(130);
    });
  }
  // The dashboard gone (the user quit, a signal, an error): the terminal back, with the last lines its log showed.
  auto end_dashboard = [&](bool aborting = false) {
    if (!dashboard.joinable()) return;
    if (aborting) startup_abort = true;
    view.quit = true;
    dashboard.join();
    stderr_state->into_dashboard.store(false, std::memory_order_release);
    std::string tail;
    for (const auto& l : stderr_state->system_log.last(12)) tail += l + "\n";
    os::write_original_stderr(tail);
  };
  if (!args.port_given && port != args.port)
    std::fprintf(stderr, "flyx-server: port %d is in use; listening on %s instead\n", args.port, base.c_str());

  std::string err;
  if (os::getenv_str(env::kHfEndpoint).empty()) {
    const std::string saved_ep = ModelHost::remembered_hub_endpoint();
    if (!saved_ep.empty()) {
      std::string ep_err;
      if (!hub::set_endpoint(saved_ep, &ep_err))
        std::fprintf(stderr, "flyx-server: ignoring saved hub_endpoint (%s)\n", ep_err.c_str());
    }
  }
  auto shutdown = std::make_shared<DeviceFailureShutdown>(args.exit_on_device_failure);
  SchedulerOptions so = args.so;
  if (args.exit_on_device_failure) {
    so.on_device_failure = [shutdown](const std::string& reason) { shutdown->trigger(reason); };
  }
  ModelHost models(so, args.sampling);
  EngineOptions start_from = eo;
  start_from.drafter_files.clear();  // the command line's model's own: a model named on the page names its drafters
  start_from.mmproj_file.clear();    // likewise: a model named on the page names its own vision projector
  start_from.lora_file.clear();     // and the command line's LoRA adapter is its model's, not another's
  start_from.shards.clear();        // as are its files given beside it (--shard)
  Server srv{&models, cfg, start_from, os::unix_seconds(), {}};
  srv.listener = make_listen_config(bound_host, port, args.host ? std::string_view(*args.host) : std::string_view{});
  RequestLog requests(args.request_log);
  srv.requests = &requests;
  srv.logs = args.system_log ? &stderr_state->system_log : nullptr;
  for (const std::string& d : args.models_dirs) {
    const std::string canon = apps::canonical_model_dir(d);
    if (!canon.empty() && std::find(srv.models_dirs.begin(), srv.models_dirs.end(), canon) == srv.models_dirs.end())
      srv.models_dirs.push_back(canon);
  }
  srv.lan_manage.from_cli = args.no_auth;
  srv.lan_manage.saved.store(ModelHost::remote_manage(), std::memory_order_release);
  // The model named here loads now, before the server listens; without one, the last one served loads once it
  // listens (the page shows it coming), or the server waits for the page to name one: where there is none, or the
  // settings say a start loads none ("load_last": false).
  ModelHost::Want later;
  const bool load_last = model.empty() && ModelHost::load_last();
  const bool remembered = load_last && ModelHost::remembered(&later, start_from);
  if (!model.empty()) {
    EngineOptions init_eo = start_from;
    init_eo.mmproj_file = eo.vision ? eo.mmproj_file : "";
    init_eo.lora_file = eo.lora_file;  // the command line's adapter is this model's
    init_eo.shards = eo.shards;        // and its files given beside it
    std::string init_dh = flyx::interfaces::backend_opt_get(init_eo.backend_options, "draft_head");
    if (init_dh != "full") init_dh.clear();
    std::string init_dw;
    if (const std::string raw_dw = flyx::interfaces::backend_opt_get(init_eo.backend_options, "draft_weights");
        !raw_dw.empty()) {
      std::string canon;
      if (flyx::interfaces::parse_draft_weights(raw_dw, nullptr, &canon, nullptr) && canon != "auto") init_dw = canon;
    }
    if (!models.run(ModelHost::Want{model, eo.drafter_files, init_eo, args.name, init_dh, init_dw}, &err)) {
      end_dashboard(true);
      os::write_original_stderr("error: " + err + "\n");
      pause_owned_console();
      return 1;
    }
  } else if (remembered) {
    std::fprintf(stderr, "flyx-server: no model named: loading the last one served, %s\n", later.model.c_str());
  } else if (!load_last) {
    std::fprintf(stderr, "flyx-server: no model named, and a start loads none (Server settings): choose one in the "
                         "dashboard's model panel\n");
  } else {
    std::fprintf(stderr, "flyx-server: no model named: choose one in the dashboard's model panel\n");
  }
  if (model.empty()) {  // probe GPU up front so fit tags work while loading or if a remembered load fails
    std::string backend;
    flyx_device_info info{};
    if (probe_device(start_from, &backend, &info, &err)) {
      srv.device_probe = {{"name", info.name}, {"mem_total", info.mem_total ? ojson(info.mem_total) : ojson(nullptr)},
                          {"mem_used", info.mem_total ? ojson(info.mem_total - info.mem_free) : ojson(nullptr)},
                          {"backend", backend}};
      srv.device_reserve_floor = info.reserve_floor;
      if (info.mem_total) srv.probe_mem_used.store(int64_t(info.mem_total - info.mem_free), std::memory_order_relaxed);
      if (!remembered)
        std::fprintf(stderr, "flyx-server: %s (%s), %.1f GB free\n", info.name, backend.c_str(), info.mem_free / 1e9);
    }
  }
  // Connections past the workers wait for one, as many again at most: more are closed at once, not left to hang.
  // Wrap each connection task so an aborted body read or exception cannot leave a CoreLedger lease or in-flight mark.
  struct ReleasingTaskQueue final : httplib::TaskQueue {
    httplib::ThreadPool pool;
    std::shared_ptr<DeviceFailureShutdown> gate;
    ReleasingTaskQueue(size_t n, std::shared_ptr<DeviceFailureShutdown> g) : pool(n, n), gate(std::move(g)) {}
    bool enqueue(std::function<void()> fn) override {
      return pool.enqueue([f = std::move(fn), g = gate]() mutable {
        struct Guard {
          std::shared_ptr<DeviceFailureShutdown> gate;
          ~Guard() {
            if (gate) gate->leave_request();
            release_request_core();
          }
        } guard{std::move(g)};
        f();
      });
    }
    void shutdown() override { pool.shutdown(); }
    void on_idle() override { pool.on_idle(); }
  };
  http.new_task_queue = [threads = args.threads, shutdown] { return new ReleasingTaskQueue(threads, shutdown); };
  http.set_payload_max_length(flyx::apps::kHttpMaxPayloadBytes);
  // What httplib answers itself (no route, a body past the limit, a request it cannot read) in the error body the
  // API's clients read, as the handlers' own errors are: Anthropic's on its paths, OpenAI's elsewhere.  A response
  // that already has a body (a handler's error) is left as it is.
  http.set_error_handler([](const httplib::Request& req, httplib::Response& res) {
    if (!res.body.empty()) return httplib::Server::HandlerResponse::Unhandled;
    std::string message;
    const char* type = "invalid_request_error";
    switch (res.status) {
      case 404: message = "no such endpoint: " + req.method + " " + req.path, type = "not_found_error"; break;
      case 405: message = req.method + " is not allowed on " + req.path; break;
      case 413:
        // httplib parses a body named a form into fields before any handler (or the API key's check) runs, so such a
        // body keeps its 8 KiB limit (CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH); curl -d names one so.
        message = req.get_header_value("Content-Type").starts_with("application/x-www-form-urlencoded")
                      ? "a body sent as application/x-www-form-urlencoded is read up to " +
                            std::to_string(CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH >> 10) +
                            " KiB: send JSON with Content-Type: application/json"
                      : "request body larger than " + std::to_string(flyx::apps::kHttpMaxPayloadBytes >> 20) + " MiB";
        type = "request_too_large";
        break;
      case 414: message = "request line too long"; break;
      case 431: message = "request headers too large"; break;
      default:
        message = res.status < 500 ? "malformed HTTP request (a POST needs a Content-Length or a chunked body)"
                                   : "internal server error";
        if (res.status >= 500) type = "api_error";
    }
    if (req.path.starts_with("/v1/messages")) flyx::server::send_anthropic_error(res, res.status, message, type);
    else flyx::server::send_openai_error(res, res.status, message, type);
    return httplib::Server::HandlerResponse::Handled;
  });
  http.set_read_timeout(flyx::apps::kHttpReadTimeoutSec, 0);
  http.set_write_timeout(flyx::apps::kHttpTimeoutSec, 0);
  // A request with a large body (a document, a long prompt: 64 KiB or more) keeps its handler's thread busy reading,
  // parsing and submitting it: the thread holds a core of the process's ledger (core/resources/core_ledger.h) until it
  // either waits on the scheduler (admit_job / collect_events), finishes routing, or exits the connection task, so
  // under a CPU quota the backend's CPU pools give one up while the body is parsed without losing a core while asleep.
  http.set_pre_routing_handler([&srv, &models, shutdown](const httplib::Request& req, httplib::Response& res) {
    shutdown->leave_request();
    release_request_core();
    if (!admit_browser_request(srv, req, res)) return httplib::Server::HandlerResponse::Handled;
    std::string why;
    if (!shutdown->enter_request(&why)) {
      res.set_header("Connection", "close");
      if (req.path == "/health") {
        const ModelHost::Served m = models.served();
        send_json(res, 503, {{"status", "error"}, {"model", m.sched ? ojson(m.name) : ojson(nullptr)},
                             {"queued", m.sched ? m.sched->queued() : 0},
                             {"loaded", m.sched && m.sched->is_loaded()},
                             {"load", models.status().value("state", "none")}, {"error", why}});
      } else {
        const bool anthropic = req.path.starts_with("/v1/messages");
        if (!require_auth(srv, req, res, anthropic)) return httplib::Server::HandlerResponse::Handled;
        if (anthropic) send_anthropic_error(res, 503, why, "overloaded_error");
        else send_openai_error(res, 503, why, "server_error");
      }
      return httplib::Server::HandlerResponse::Handled;
    }
    if (req.get_header_value_u64("Content-Length") >= kLeasedBody) acquire_request_core();
    return httplib::Server::HandlerResponse::Unhandled;
  });
  http.set_post_routing_handler([&models, shutdown](const httplib::Request&, httplib::Response& res) {
    release_request_core();
    bool closing = shutdown->triggered_fast();
    if (!closing && shutdown->enabled()) {
      if (auto sched = models.served().sched) closing = !sched->device_failure().empty();
    }
    if (closing) {
      res.headers.erase("Connection");
      res.set_header("Connection", "close");
      res.headers.erase("Keep-Alive");
    }
  });
  http.set_logger([shutdown](const httplib::Request&, const httplib::Response&) { shutdown->leave_request(); });
  add_base_routes(http, models, args.dashboard_dir);
  add_openai_chat_routes(http, &srv);
  add_activations_routes(http, &srv);
  add_score_routes(http, &srv);
  add_anthropic_messages_routes(http, &srv);
  add_openai_responses_routes(http, &srv);
  add_telemetry_routes(http, &srv);
  add_manage_routes(http, &srv);
  add_network_routes(http, &srv, args.host.has_value());
  add_request_log_routes(http, &srv);
  add_system_log_routes(http, &srv);

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  std::fprintf(stderr, "flyx-server: listening on http://%s:%d, the dashboard at %s\n", host.c_str(), port,
               view.page.c_str());
  if (srv.lan_manage.effective(srv.listener, !cfg.api_key.empty()))
    std::fprintf(stderr,
                 "flyx-server: warning: LAN management without an API key is enabled (%s): anyone on this network can "
                 "load or delete cached models, browse folders, and view logs or requests\n",
                 args.no_auth ? "--no-auth" : "saved setting");
  if (cfg.cors_any && cfg.api_key.empty())
    std::fprintf(stderr, "flyx-server: --cors '*' without --api-key: any web page opened in a browser that reaches this "
                         "server can use the model\n");
  if (remembered && !models.start(later, &err)) std::fprintf(stderr, "flyx-server: %s\n", err.c_str());
  std::atomic<bool> listener_done{false};
  std::thread serving_thread([&http, &listener_done] {
    http.listen_after_bind();
    listener_done = true;
  });
  while (!http.is_running() && !listener_done) os::sleep_ms(1);
  view.listening = true;
  if (!listener_done && args.ui_mode != UiMode::None && (interactive || args.ui_explicit)) {
    const UiLaunchResult r = launch_ui(args.ui_mode, base, cfg.api_key, /*has_browser_fallback=*/true);
    if (!r.notice.empty()) std::fprintf(stderr, "flyx-server: %s\n", r.notice.c_str());
  }
  shutdown->wait_until([&](bool failed, int) {
    return listener_done.load() || view.quit.load() || g_stop_signal != 0 || failed;
  }, 50);
  std::string failure_reason;
  const bool exit_on_failure = !g_stop_signal && !view.quit && shutdown->is_triggered(&failure_reason);
  end_dashboard();
  if (exit_on_failure) {
    {
      std::lock_guard<std::mutex> lock(stderr_state->exit_log_mu);
      stderr_state->saw_device_failure_exit_log = false;
    }
    log::error("%s %s", kDeviceFailureExitLogPrefix, failure_reason.c_str());
    std::fflush(stderr);
    models.cancel();
    // Wait for every request already in flight when the failure latched to finish writing its complete HTTP/SSE error
    // response before http.stop() closes svr_sock_ (httplib's chunked writer aborts once svr_sock_ is invalid).
    constexpr double kDrainTimeoutMs = 5000.0;
    const double deadline = os::now_ms() + kDrainTimeoutMs;
    shutdown->wait_until([&](bool, int in_flight) {
      return in_flight == 0 || listener_done.load() || g_stop_signal != 0 || os::now_ms() >= deadline;
    }, 50);
    if (shutdown->in_flight_count() > 0) {
      if (auto sched = models.served().sched) sched->close();
    }
    if (!listener_done) http.stop();
    serving_thread.join();
    if (auto sched = models.served().sched) sched->close();
    if (captured) {
      std::unique_lock<std::mutex> lock(stderr_state->exit_log_mu);
      stderr_state->exit_log_cv.wait_for(lock, std::chrono::milliseconds(2000),
                                         [] { return stderr_state->saw_device_failure_exit_log; });
    }
    return 1;
  }
  models.cancel();
  if (auto sched = models.served().sched) sched->close();
  if (!listener_done) http.stop();
  serving_thread.join();
  os::write_original_stderr("flyx-server: stopped\n");
  return 0;
}

}  // namespace flyx::server
