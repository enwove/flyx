// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the server does on its own machine's desktop: the folder dialog, a coding agent's window, the applications that
// hold memory a model could have.
//
//   POST /v1/hub/dir      {"title": TEXT, "start": PATH} asks the person at the server's machine for a folder, with
//                         the desktop's own dialog, and answers as GET does for the one chosen ({"path": null} when
//                         they cancel).  For a browser on that machine only: 403 from another, 501 where no dialog
//                         can be shown, 409 while one is open
//   POST /v1/agents/launch  {"agent": "claude|codex", "dir": PATH} opens a window of PowerShell on the server's
//                         machine, in folder dir (without it, one the person picks in the desktop's folder dialog),
//                         running that coding agent against the model served (agent_launch.h), with an optional
//                         permission_mode for Claude Code: {"launched": true,
//                         "dir"}, or {"launched": false} when the dialog is cancelled.  For a browser on that machine
//                         only: 403 from another, 409 with no model served or a dialog open, 501 where no window can
//                         be opened (not Windows, SSH, a service)
//   GET /v1/device/processes  ?kind=vram|ram: the other applications that hold the graphics card's memory, or this
//                         machine's
//   POST /v1/device/close  {"id": ID, "force": BOOL, "kind": "vram|ram"} closes one of those.  For a browser on that
//                         machine only: 403 from another
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "apps/flyx-server/agent_launch.h"
#include "apps/flyx-server/gpu_apps.h"
#include "apps/flyx-server/manage_routes.h"
#include "apps/flyx-server/model_library.h"
#include "core/interfaces/chat.h"
#include "core/os/os.h"
#include "core/os/path.h"

namespace flyx::server {

namespace {

// Single desktop folder dialog guard shared across POST /v1/hub/dir and POST /v1/agents/launch.
std::atomic<bool> g_dialog_open{false};

struct DialogGuard {
  bool held = false;
  bool acquire() { return (held = !g_dialog_open.exchange(true)); }
  ~DialogGuard() {
    if (held) g_dialog_open.store(false);
  }
};

void pick_dir(Server& s, const httplib::Request& q, httplib::Response& r) {
  DialogGuard dialog;
  if (!dialog.acquire()) return send_error(r, 409, "a folder dialog is already open on the server's machine",
                                           "conflict");
  const ojson body = interfaces::parse_json(q.body);
  const std::string title = json_str(body, "title");
  std::string path, err;
  const os::Picked picked =
      os::pick_folder(title.empty() ? "Choose a folder of model files" : title, json_str(body, "start"), &path, &err);
  if (picked == os::Picked::kUnavailable) return send_error(r, 501, err, "not_supported");
  if (picked == os::Picked::kCancelled) return send_json(r, 200, {{"path", nullptr}});
  ojson out;
  if (!dir_json(s, q, path, &out, &err)) return send_error(r, 404, err, "not_found");
  send_json(r, 200, out);
}

// The project folder the person at this machine picks for `agent`.  False: `r` says why there is none.
bool ask_project_folder(const std::string& agent, httplib::Response& r, std::string* dir) {
  DialogGuard dialog;
  if (!dialog.acquire())
    return send_error(r, 409, "a folder dialog is already open on the server's machine", "conflict"), false;
  std::string err;
  const os::Picked picked =
      os::pick_folder(agent == "claude" ? "Choose the project folder for Claude Code"
                                        : "Choose the project folder for Codex",
                      "", dir, &err);
  if (picked == os::Picked::kUnavailable) return send_error(r, 501, err, "not_supported"), false;
  if (picked == os::Picked::kCancelled) return send_json(r, 200, {{"launched", false}}), false;
  return true;
}

void launch_agent(Server& s, const httplib::Request& q, httplib::Response& r) {
  const ojson body = interfaces::parse_json(q.body);
  if (!body.is_object()) return send_error(r, 400, "request body is not a JSON object", "invalid_request_error");
  const std::string agent = json_str(body, "agent");
  const auto& agents = launch_agents();
  if (std::find(agents.begin(), agents.end(), agent) == agents.end())
    return send_error(r, 400, "agent must be one of: claude, codex", "invalid_request_error");
  const std::string mode = json_str(body, "permission_mode");
  if (body.contains("permission_mode") &&
      (agent != "claude" ||
       (mode != "default" && mode != "acceptEdits" && mode != "auto" && mode != "bypassPermissions")))
    return send_error(
        r, 400, "permission_mode is for Claude Code and must be default, acceptEdits, auto or bypassPermissions",
        "invalid_request_error");
  if (!os::shell_window_supported())
    return send_error(r, 501, "opening a terminal window is supported on Windows only", "not_supported");
  const ModelHost::Served served = s.host->served();
  if (!served.sched) return send_error(r, 409, "no model is served: load one first", "conflict");
  // The server as this request reached it: a loopback address, the agent being on the same machine.
  std::string host = q.local_addr.empty() ? "127.0.0.1" : q.local_addr;
  if (host.find(':') != std::string::npos) host = "[" + host + "]";
  const AgentTarget target{"http://" + host + ":" + std::to_string(q.local_port), served.name,
                           served.sched->max_ctx(), !s.cfg.api_key.empty(), mode};
  const std::string command = agent_powershell(agent, target);
  if (command.empty())
    return send_error(r, 409, "the model id has one of \" & | < > ^ % in it, which cannot be passed to Codex from "
                         "PowerShell: run the command on the page", "conflict");
  std::string dir = json_str(body, "dir"), err;
  if (dir.empty() && !ask_project_folder(agent, r, &dir)) return;
  std::error_code ec;
  if (!std::filesystem::is_directory(os::to_path(dir), ec))
    return send_error(r, 404, "no such folder: " + dir, "not_found");
  std::vector<std::pair<std::string, std::string>> env;
  if (target.keyed) env.emplace_back("FLYX_KEY", s.cfg.api_key);
  if (!os::open_shell_window(dir, command, env, &err)) return send_error(r, 501, err, "not_supported");
  send_json(r, 200, {{"launched", true}, {"dir", dir}});
}

// The device the figures are of: the served model's, else the one the start's probe found.
std::string device_hint(const Server& s) {
  const ModelHost::Served served = s.host->served();
  if (served.sched) {
    TelemetrySnapshot t;
    flyx_device_stats d{};
    bool ok = false;
    served.sched->telemetry(&t, &d, &ok);
    if (!t.model.device.empty()) return t.model.device;
  }
  if (s.device_probe.is_object() && s.device_probe.contains("name") && s.device_probe["name"].is_string())
    return s.device_probe["name"].get<std::string>();
  return "";
}

void refresh_probe_mem(Server& s, bool ram, const GpuAppSnapshot& snap) {
  // Only a reading of the device itself (not of one of several of its name) refreshes the probe's.
  if (!ram && snap.mem_total > 0 && snap.device_unique)
    s.probe_mem_used.store(int64_t(snap.mem_used), std::memory_order_relaxed);
}

ojson gpu_snapshot_json(const GpuAppSnapshot& snap, const char* kind, bool can_close) {
  ojson apps = ojson::array();
  for (const auto& a : snap.apps) {
    apps.push_back({{"id", a.id},
                    {"name", a.name},
                    {"process", a.process_name},
                    {"bytes", a.bytes},
                    {"local_bytes", a.local_bytes},
                    {"processes", a.processes},
                    {"closable", a.closable},
                    {"reason", str_or_null(a.reason)}});
  }
  return ojson{{"kind", kind},
               {"supported", snap.supported},
               {"can_close", can_close},
               {"device", str_or_null(snap.device_name)},
               {"mem_total", snap.mem_total},
               {"mem_used", snap.mem_used},
               {"mem_free", snap.mem_free},
               {"own_bytes", snap.own_bytes},
               {"others_bytes", snap.others_bytes},
               {"system_bytes", snap.system_bytes},
               {"idle_igpu", str_or_null(snap.idle_igpu)},
               {"apps", std::move(apps)}};
}

void list_processes(Server& s, const httplib::Request& q, httplib::Response& r) {
  const std::string kind = q.has_param("kind") ? q.get_param_value("kind") : "vram";
  if (kind != "vram" && kind != "ram") return send_error(r, 400, "kind must be vram or ram", "invalid_request_error");
  r.set_header("Cache-Control", "no-store");
  const bool ram = kind == "ram";
  const GpuAppSnapshot snap = ram ? list_ram_apps() : list_gpu_apps(device_hint(s));
  refresh_probe_mem(s, ram, snap);
  send_json(r, 200, gpu_snapshot_json(snap, ram ? "ram" : "vram", from_this_machine(q)));
}

void close_process(Server& s, const httplib::Request& q, httplib::Response& r) {
  const ojson body = interfaces::parse_json(q.body);
  if (!body.is_object()) return send_error(r, 400, "request body is not a JSON object", "invalid_request_error");
  if (!body.contains("id") || !body["id"].is_string() || body["id"].get<std::string>().empty())
    return send_error(r, 400, "id: an application id from GET /v1/device/processes", "invalid_request_error");
  bool force = false;
  if (body.contains("force") && !body["force"].is_null()) {
    if (!body["force"].is_boolean()) return send_error(r, 400, "force: true or false", "invalid_request_error");
    force = body["force"].get<bool>();
  }
  std::string kind = "vram";
  if (body.contains("kind") && !body["kind"].is_null()) {
    if (!body["kind"].is_string()) return send_error(r, 400, "kind must be vram or ram", "invalid_request_error");
    kind = body["kind"].get<std::string>();
    if (kind != "vram" && kind != "ram") return send_error(r, 400, "kind must be vram or ram",
                                                           "invalid_request_error");
  }
  const bool ram = kind == "ram";
  const GpuCloseResult res =
      ram ? close_ram_app(body["id"].get<std::string>(), force)
          : close_gpu_app(device_hint(s), body["id"].get<std::string>(), force);
  refresh_probe_mem(s, ram, res.snapshot);
  if (res.status == CloseStatus::kUnsupported)
    return send_error(r, 501, "closing applications is not supported on this system", "not_supported");
  if (res.status == CloseStatus::kNotFound)
    return send_error(r, 404, "that application is no longer listed", "not_found");
  if (res.status == CloseStatus::kForbidden)
    return send_error(r, 403, "that application is protected and cannot be closed from FLYX", "permission_error");
  if (res.status == CloseStatus::kAccessDenied)
    return send_error(r, 403, "permission denied: close that application manually", "permission_error");
  const char* status = res.status == CloseStatus::kClosed   ? "closed"
                     : res.status == CloseStatus::kNoWindow ? "no_window"
                                                            : "still_running";
  send_json(r, 200, {{"status", status},
                     {"windows_signaled", res.windows_signaled},
                     {"name", res.app_name},
                     {"snapshot", gpu_snapshot_json(res.snapshot, ram ? "ram" : "vram", true)}});
}

}  // namespace

void add_desktop_routes(httplib::Server& http, Server* s) {
  // The dialog opens on this machine's desktop: of use, and polite, only to someone sitting at it; so does an agent's
  // window.
  http.Post("/v1/hub/dir", gated(s, Access::kLocalOnly, "opening a folder dialog", pick_dir));
  http.Post("/v1/agents/launch", gated(s, Access::kLocalOnly, "starting coding agents", launch_agent));
  http.Get("/v1/device/processes", gated(s, Access::kManage, "inspecting memory usage", list_processes));
  http.Post("/v1/device/close", gated(s, Access::kLocalOnly, "closing applications", close_process));
}

}  // namespace flyx::server
