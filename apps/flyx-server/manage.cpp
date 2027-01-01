// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The dashboard's model panel: what the server serves, loading another, and how it starts and ends.
//
//   GET /v1/load          the load's state (ModelHost::status; also telemetry's "load")
//   POST /v1/load         {"model": PATH or HUB NAME, "drafters": [...], "lora": DIR or HUB NAME, "ctx": N,
//                         "drafter": "mtp|dflash2|dflash|dspark|dspine|eagle4|all|none", "speculative": BOOL,
//                         "prefer": "context|quality", "workload": "auto|chat|agent|batch",
//                         "first_output_weight": X|"auto", "kv": "fp8|16", "name": ID}
//                         -> 202 and the state; 409 while one loads
//   DELETE /v1/load       stops a fetch under way (what came stays for the next try)
//   GET /v1/settings/startup   {"load_last": BOOL}: whether a start with no model named loads the last one served
//   POST /v1/settings/startup  {"load_last": BOOL} saves it in serve.json (the next start takes it)
//   POST /v1/unload       the model served goes; the settings file still names it
//   POST /v1/shutdown     the server ends, as on Ctrl-C
//
// The models a load can name: library_routes.cpp; the Hub's: hub_routes.cpp; this machine's desktop:
// desktop_routes.cpp.  GET /v1/load is gated by the API key and Access::kDashboardRead; the other routes change machine
// state or reach the Hub and require Access::kManage, or more: Access::kLocalOnly (the desktop's dialogs, windows and
// applications, and ending the server) or Access::kLocalOrKeyed (saving the Hub's settings).
#include <cstdio>
#include <string>

#include "apps/flyx-server/manage_routes.h"
#include "core/interfaces/chat.h"

namespace flyx::server {

namespace {

void load_status(Server& s, const httplib::Request& q, httplib::Response& r) {
  if (!require_auth(s, q, r)) return;
  if (!require_access(s, q, r, Access::kDashboardRead, "reading load status")) return;
  send_json(r, 200, s.host->status());
}

void load_model(Server& s, const httplib::Request& q, httplib::Response& r) {
  ojson body;
  if (!parse_json_object(q, r, &body)) return;
  ModelHost::Want w;
  std::string err;
  if (!want_from_json(body, s.base, &w, &err)) return send_error(r, 400, err, "invalid_request_error");
  if (!require_local_path(s, q, r, w.model) || !require_local_path(s, q, r, w.eo.mmproj_file) ||
      !require_local_path(s, q, r, w.eo.lora_file))
    return;
  for (const std::string& d : w.drafters)
    if (!require_local_path(s, q, r, d)) return;
  for (const std::string& f : w.eo.shards)
    if (!require_local_path(s, q, r, f)) return;
  w.eo.allow_path = remote_path_policy(s, q);
  if (!s.host->start(w, &err)) return send_error(r, 409, err, "conflict");
  send_json(r, 202, s.host->status());
}

void cancel_load(Server& s, const httplib::Request& /*q*/, httplib::Response& r) {
  s.host->cancel();
  send_json(r, 200, s.host->status());
}

void unload_model(Server& s, const httplib::Request& /*q*/, httplib::Response& r) {
  std::string err;
  if (!s.host->unload(&err)) return send_error(r, 409, err, "conflict");
  send_json(r, 200, s.host->status());
}

void startup_settings(Server& /*s*/, const httplib::Request& /*q*/, httplib::Response& r) {
  send_json(r, 200, {{"load_last", ModelHost::load_last()}});
}

void save_startup_settings(Server& /*s*/, const httplib::Request& q, httplib::Response& r) {
  const ojson body = interfaces::parse_json(q.body);
  if (!body.is_object() || body.size() != 1 || !body.contains("load_last") || !body["load_last"].is_boolean())
    return send_error(r, 400, "expected {\"load_last\": true or false}", "invalid_request_error");
  const bool on = body["load_last"].get<bool>();
  std::string err;
  if (!ModelHost::save_load_last(on, &err)) return send_error(r, 500, err, "server_error");
  send_json(r, 200, {{"load_last", on}});
}

void shut_down(Server& s, const httplib::Request& /*q*/, httplib::Response& r) {
  std::fprintf(stderr, "flyx-server: stopping (POST /v1/shutdown)\n");
  send_json(r, 200, {{"status", "stopping"}});
  s.stop = true;
}

}  // namespace

httplib::Server::Handler gated(Server* s, Access level, const char* what, RouteHandler handle) {
  return [=](const httplib::Request& q, httplib::Response& r) {
    if (require_access(*s, q, r, level, what)) handle(*s, q, r);
  };
}

void add_manage_routes(httplib::Server& http, Server* s) {
  http.Get("/v1/load", [s](const httplib::Request& q, httplib::Response& r) { load_status(*s, q, r); });
  http.Post("/v1/load", gated(s, Access::kManage, "loading models", load_model));
  http.Delete("/v1/load", gated(s, Access::kManage, "loading models", cancel_load));
  http.Post("/v1/unload", gated(s, Access::kManage, "loading models", unload_model));
  http.Get("/v1/settings/startup", gated(s, Access::kManage, "server settings", startup_settings));
  http.Post("/v1/settings/startup", gated(s, Access::kManage, "server settings", save_startup_settings));
  // Ending the process is for someone sitting at this machine: nobody else could start it again.
  http.Post("/v1/shutdown", gated(s, Access::kLocalOnly, "stopping the server", shut_down));
  add_library_routes(http, s);
  add_hub_routes(http, s);
  add_desktop_routes(http, s);
}

}  // namespace flyx::server
