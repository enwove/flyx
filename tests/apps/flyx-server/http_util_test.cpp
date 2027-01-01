// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for flyx-server HTTP security guards: DNS rebinding Host validation, proxy forwarding isolation,
// keyless LAN management scoping, local-or-keyed restriction (POST /v1/hub/config), and Windows UNC/device path guards.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "apps/common/model_source.h"
#include "apps/flyx-server/http_util.h"
#include "apps/flyx-server/server.h"
#include "core/hub/hub.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "tests/common/check.h"

namespace {

using namespace flyx::server;

// POST /v1/load's "kv_gpu": a cap, "auto" (as many as fit, whatever the server's --kv-gpu: a dashboard field cleared
// beside a loaded model), or absent / null (the server's own setting).
// serve.json's bytes as model_host reads them (read_chunks, read_whole_file): all of them, or none where a read fails,
// even a short read that brought a prefix that is whole JSON (so a save does not take it for the file and write over
// the rest).  The stand-in gives `bytes` then stops, its error and end flags as a FILE*'s ferror and feof would say.
void test_read_whole() {
  const auto source = [](std::string bytes, bool error, bool end) {
    auto at = std::make_shared<size_t>(0);
    return ChunkSource{[bytes, at](char* buf, size_t n) {
                         const size_t got = std::min(n, bytes.size() - *at);
                         std::copy_n(bytes.data() + *at, got, buf);
                         *at += got;
                         return got;
                       },
                       [error] { return error; }, [end] { return end; }};
  };
  std::string text;
  check(!read_chunks(source(R"({"lan_access": true})", /*error=*/true, /*end=*/false), &text),
        "a short read with an I/O error after a whole JSON prefix gives no file");
  check(!read_chunks(source(R"({"lan_access": true})", true, true), &text),
        "nor where the stream says both its end and an error");
  const std::string big = "{\"pad\": \"" + std::string(40000, 'x') + "\"}";  // past two chunks
  check(read_chunks(source(big, false, true), &text) && text == big, "a clean read gives every byte, over several chunks");
  check(read_chunks(source("", false, true), &text) && text.empty(), "an empty file is read as empty");
  const std::filesystem::path file = std::filesystem::temp_directory_path() / "flyx-read-whole-test.json";
  { std::ofstream(file, std::ios::binary) << big; }
  check(read_whole_file(flyx::os::from_path(file), &text) && text == big, "a file on disk read whole through fread");
  std::filesystem::remove(file);
  check(!read_whole_file(flyx::os::from_path(file), &text), "a file not there cannot be read");
}

void test_load_kv_gpu() {
  using ojson = nlohmann::ordered_json;
  flyx::EngineOptions cli;
  cli.kv_gpu = 4096;  // flyx serve --kv-gpu 4096
  auto kv_gpu = [&](const ojson& j, std::string* err) {
    ModelHost::Want w;
    return want_from_json(j, cli, &w, err) ? w.eo.kv_gpu : -2;
  };
  std::string err;
  check(kv_gpu({{"model", "m"}}, &err) == 4096 && kv_gpu({{"model", "m"}, {"kv_gpu", nullptr}}, &err) == 4096,
        "kv_gpu absent or null: the server's --kv-gpu");
  check(kv_gpu({{"model", "m"}, {"kv_gpu", "auto"}}, &err) == -1, "kv_gpu \"auto\": as many as fit, past --kv-gpu");
  check(kv_gpu({{"model", "m"}, {"kv_gpu", 1024}}, &err) == 1024 && kv_gpu({{"model", "m"}, {"kv_gpu", 0}}, &err) == 0,
        "kv_gpu a whole number: that cap");
  for (const ojson& bad : {ojson(-1), ojson(1.5), ojson("max"), ojson(true)}) {
    err.clear();
    const int got = kv_gpu({{"model", "m"}, {"kv_gpu", bad}}, &err);
    check(got == -2 && err.find("\"kv_gpu\"") != std::string::npos, "kv_gpu " + bad.dump() + " refused: " + err);
  }
}

void test_load_auto() {
  using ojson = nlohmann::ordered_json;
  using flyx::plan::AutoLevel;
  flyx::EngineOptions cli;
  cli.auto_level = AutoLevel::kAggressive;  // flyx serve --auto aggressive
  auto level = [&](const ojson& j, std::string* err) {
    ModelHost::Want w;
    return want_from_json(j, cli, &w, err) ? int(w.eo.auto_level) : -1;
  };
  std::string err;
  check(level({{"model", "m"}}, &err) == int(AutoLevel::kAggressive) &&
            level({{"model", "m"}, {"auto", nullptr}}, &err) == int(AutoLevel::kAggressive),
        "auto absent or null: the server's --auto");
  check(level({{"model", "m"}, {"auto", "default"}}, &err) == int(AutoLevel::kDefault) &&
            level({{"model", "m"}, {"auto", "aggressive"}}, &err) == int(AutoLevel::kAggressive),
        "auto \"default\" or \"aggressive\": that, whatever the server's");
  for (const ojson& bad : {ojson("on"), ojson(true), ojson(1)}) {
    err.clear();
    check(level({{"model", "m"}, {"auto", bad}}, &err) == -1 && err.find("\"auto\"") != std::string::npos,
          "auto " + bad.dump() + " refused: " + err);
  }
}

void test_load_prefer() {
  using ojson = nlohmann::ordered_json;
  flyx::EngineOptions cli;
  cli.prefer_quality = true;  // flyx serve --prefer quality
  auto prefer = [&](const ojson& j, std::string* err) {
    ModelHost::Want w;
    return want_from_json(j, cli, &w, err) ? int(w.eo.prefer_quality) : -1;
  };
  std::string err;
  check(prefer({{"model", "m"}}, &err) == 1 && prefer({{"model", "m"}, {"prefer", nullptr}}, &err) == 1,
        "prefer absent or null (a settings file from before it): the server's --prefer");
  check(prefer({{"model", "m"}, {"prefer", "context"}}, &err) == 0 &&
            prefer({{"model", "m"}, {"prefer", "quality"}}, &err) == 1,
        "prefer \"context\" or \"quality\": that, whatever the server's");
  for (const ojson& bad : {ojson("long"), ojson(true), ojson(1)}) {
    err.clear();
    check(prefer({{"model", "m"}, {"prefer", bad}}, &err) == -1 && err.find("\"prefer\"") != std::string::npos,
          "prefer " + bad.dump() + " refused: " + err);
  }
}

// What a load saves (serve.json's "last") is what the next start reads back, whatever flags that server has: a setting
// the request made is kept, one it left to the server stays the server's.
void test_saved_load_settings() {
  using ojson = nlohmann::ordered_json;
  const auto restored = [](const ojson& request, const flyx::EngineOptions& next) {
    ModelHost::Want asked, again;
    std::string err;
    check(want_from_json(request, {}, &asked, &err) && want_from_json(want_json(asked), next, &again, &err),
          "a saved load reads back: " + request.dump() + " " + err);
    return again.eo;
  };
  flyx::EngineOptions next;  // flyx serve --kv fp8 --kv-gpu 4096 --no-lookup
  next.kv = FLYX_KV_FP8;
  next.kv_gpu = 4096;
  next.lookup = false;
  next.lookup_given = true;
  for (const auto& [word, kv] : {std::pair{"auto", FLYX_KV_DEFAULT}, {"fp8", FLYX_KV_FP8}, {"nvfp4", FLYX_KV_NVFP4},
                                 {"16", FLYX_KV_16}})
    check(restored({{"model", "m"}, {"kv", word}}, next).kv == kv, std::string("kv \"") + word + "\" is kept");
  check(restored({{"model", "m"}, {"kv_gpu", "auto"}}, next).kv_gpu == -1, "kv_gpu \"auto\" is kept");
  check(restored({{"model", "m"}, {"lookup", true}}, next).lookup && !restored({{"model", "m"}, {"lookup", false}}, {}).lookup,
        "lookup, chosen, is kept");
  const flyx::EngineOptions open = restored({{"model", "m"}}, {});
  check(open.lookup && !open.lookup_given && !open.draft_trees_given,
        "lookup and draft_trees, not chosen, are not taken for a choice (FLYX_LOOKUP and FLYX_DRAFT_TREES still count)");
  using Kind = flyx::plan::WorkloadKind;
  next.workload.kind = Kind::chat;
  next.workload.first_output_weight = 3.0;
  const auto defaults = restored({{"model", "m"}}, next).workload;
  check(defaults.kind == Kind::automatic && !defaults.first_output_weight,
        "a saved automatic workload keeps its own weight on a server with different defaults");
  const auto given = restored({{"model", "m"}, {"workload", "batch"}, {"first_output_weight", 0.0}}, next).workload;
  check(given.kind == Kind::batch && given.first_output_weight == 0.0,
        "a saved workload keeps an explicit zero first-output weight");
}

// POST /v1/load's workload and first_output_weight over a server started with --workload chat --first-output-weight
// 3: each one given replaces the server's, absent or null keeps it, a weight "auto" drops the server's, and a value a
// request could not give is refused in the words a request's is (read_workload).
void test_load_workload() {
  using ojson = nlohmann::ordered_json;
  using Kind = flyx::plan::WorkloadKind;
  flyx::EngineOptions cli;
  cli.workload.kind = Kind::chat;
  cli.workload.first_output_weight = 3.0;
  std::string err;
  auto takes = [&](const ojson& j, Kind kind, std::optional<double> weight) {
    ModelHost::Want w;
    return want_from_json(j, cli, &w, &err) && w.eo.workload.kind == kind &&
           w.eo.workload.first_output_weight == weight;
  };
  check(takes({{"model", "m"}}, Kind::chat, 3) &&
            takes({{"model", "m"}, {"workload", nullptr}, {"first_output_weight", nullptr}}, Kind::chat, 3),
        "workload and first_output_weight absent or null: the server's --workload and --first-output-weight");
  check(takes({{"model", "m"}, {"workload", "agent"}}, Kind::agent, 3) &&
            takes({{"model", "m"}, {"workload", "auto"}}, Kind::automatic, 3),
        "a workload alone replaces the server's, the server's weight kept");
  check(takes({{"model", "m"}, {"first_output_weight", 0}}, Kind::chat, 0),
        "a first_output_weight of 0 alone replaces the server's, the server's workload kept");
  check(takes({{"model", "m"}, {"workload", "batch"}, {"first_output_weight", 2.5}}, Kind::batch, 2.5),
        "a workload and a first_output_weight: both the load's");
  check(takes({{"model", "m"}, {"first_output_weight", "auto"}}, Kind::chat, std::nullopt) &&
            takes({{"model", "m"}, {"workload", "agent"}, {"first_output_weight", "auto"}}, Kind::agent, std::nullopt),
        "a first_output_weight \"auto\": no weight, the server's dropped (the workload's own holds)");
  for (const ojson& bad : {ojson("fast"), ojson(""), ojson(1)}) {
    ModelHost::Want w;
    err.clear();
    check(!want_from_json({{"model", "m"}, {"workload", bad}}, cli, &w, &err) &&
              err == "workload must be auto, chat, agent or batch",
          "workload " + bad.dump() + " refused in a request's words: " + err);
  }
  {
    ModelHost::Want w;
    err.clear();
    check(!want_from_json({{"model", "m"}, {"workload", "fast"}, {"first_output_weight", "auto"}}, cli, &w, &err) &&
              err == "workload must be auto, chat, agent or batch",
          "workload \"fast\" beside a first_output_weight \"auto\" refused in a request's words: " + err);
  }
  for (const ojson& bad : {ojson(-1), ojson("2"), ojson("Auto"), ojson(1000001)}) {
    ModelHost::Want w;
    err.clear();
    check(!want_from_json({{"model", "m"}, {"first_output_weight", bad}}, cli, &w, &err) &&
              err == "first_output_weight must be a number from 0 to 1e6",
          "first_output_weight " + bad.dump() + " refused in a request's words: " + err);
  }
}

void test_chat_kwargs() {
  flyx::ChatOptions options;
  std::string err;
  const flyx::ojson defaults = {{"context", {{"initial", 1}}}, {"preserve_thinking", true}, {"reasoning_effort", "medium"}};
  flyx::ojson request = flyx::ojson::object();
  const flyx::ojson body = {{"chat_template_kwargs", {{"enable_thinking", false}, {"context", {{"next", 2}}}}}};
  check(read_chat_options(body, defaults, request, &options, &err) && !options.enable_thinking &&
            options.kwargs == flyx::ojson{{"context", {{"next", 2}}}, {"preserve_thinking", true}},
        "request kwargs replace whole values and thinking off drops the inherited effort");
  const flyx::ojson empty = flyx::ojson::object(), none = {{"reasoning_effort", "none"}};
  request = {{"enable_thinking", false}, {"reasoning_effort", "medium"}};
  check(read_chat_options(empty, defaults, request, &options, &err) && !options.enable_thinking &&
            options.kwargs["reasoning_effort"] == "medium", "an explicit request effort survives thinking off");
  request = empty;
  check(read_chat_options(empty, none, request, &options, &err) && !options.enable_thinking &&
            options.kwargs["reasoning_effort"] == "none", "startup effort none selects thinking off");
  request = {{"enable_thinking", true}};
  check(read_chat_options(empty, none, request, &options, &err) && options.enable_thinking &&
            !options.kwargs.contains("reasoning_effort"), "a request enabling thinking drops the inherited none");

  const flyx::ojson off = {{"reasoning_effort", "off"}};
  request = empty;
  check(read_chat_options(empty, off, request, &options, &err) && !options.enable_thinking &&
            options.kwargs["reasoning_effort"] == "off", "startup effort off selects thinking off");
  request = {{"enable_thinking", true}};
  check(read_chat_options(empty, off, request, &options, &err) && options.enable_thinking &&
            !options.kwargs.contains("reasoning_effort"), "a request enabling thinking drops the inherited off");

  for (const char* level : {"none", "off", "minimal", "low", "medium", "high", "xhigh", "max"}) {
    flyx::ojson effort, rk = flyx::ojson::object();
    err.clear();
    const bool ok = read_reasoning_effort(flyx::ojson(level), "reasoning_effort", &effort, &rk, &err);
    const bool want_think = std::string(level) != "none" && std::string(level) != "off";
    check(ok && effort == level && rk["reasoning_effort"] == level && !rk.contains("enable_thinking"),
          std::string("read_reasoning_effort accepts ") + level + ": " + err);
    check(read_chat_options(empty, {{"enable_thinking", !want_think}}, rk, &options, &err) &&
              options.enable_thinking == want_think && options.kwargs["reasoning_effort"] == level,
          std::string("explicit reasoning_effort=") + level + " derives enable_thinking=" +
              (want_think ? "true" : "false"));
  }
  {
    // chat_template_kwargs.reasoning_effort wins over outer reasoning_effort and drives enable_thinking when no
    // explicit enable_thinking was provided.
    flyx::ojson rk = flyx::ojson::object();
    check(read_reasoning_effort(flyx::ojson("high"), "reasoning_effort", nullptr, &rk, &err), err);
    const flyx::ojson override_off = {{"chat_template_kwargs", {{"reasoning_effort", "off"}}}};
    check(read_chat_options(override_off, empty, rk, &options, &err) && !options.enable_thinking &&
              options.kwargs["reasoning_effort"] == "off",
          "chat_template_kwargs reasoning_effort=off overrides outer reasoning_effort=high");

    rk = flyx::ojson::object();
    check(read_reasoning_effort(flyx::ojson("off"), "reasoning_effort", nullptr, &rk, &err), err);
    const flyx::ojson override_high = {{"chat_template_kwargs", {{"reasoning_effort", "high"}}}};
    check(read_chat_options(override_high, {{"enable_thinking", false}}, rk, &options, &err) &&
              options.enable_thinking && options.kwargs["reasoning_effort"] == "high",
          "chat_template_kwargs reasoning_effort=high overrides outer reasoning_effort=off and --no-think");

    // Explicit enable_thinking still takes precedence over effort-derived thinking.
    rk = flyx::ojson::object();
    check(read_reasoning_effort(flyx::ojson("high"), "reasoning_effort", nullptr, &rk, &err), err);
    const flyx::ojson explicit_false = {{"chat_template_kwargs", {{"enable_thinking", false}}}};
    check(read_chat_options(explicit_false, empty, rk, &options, &err) && !options.enable_thinking &&
              options.kwargs["reasoning_effort"] == "high",
          "explicit chat_template_kwargs enable_thinking=false still wins over outer reasoning_effort=high");
  }
  for (const flyx::ojson& bad : {flyx::ojson("bogus"), flyx::ojson(""), flyx::ojson(3), flyx::ojson(true)}) {
    flyx::ojson effort, rk = flyx::ojson::object();
    err.clear();
    check(!read_reasoning_effort(bad, "reasoning_effort", &effort, &rk, &err) && !err.empty(),
          "read_reasoning_effort rejects " + bad.dump());
  }
}

httplib::Request make_req(const std::string& remote_addr, const std::string& local_addr, int local_port,
                          const std::string& host, const std::string& origin = "",
                          const std::string& sec_fetch_site = "") {
  httplib::Request req;
  req.method = "GET";
  req.path = "/v1/logs";
  req.remote_addr = remote_addr;
  req.local_addr = local_addr;
  req.local_port = local_port;
  if (!host.empty()) req.set_header("Host", host);
  if (!origin.empty()) req.set_header("Origin", origin);
  if (!sec_fetch_site.empty()) req.set_header("Sec-Fetch-Site", sec_fetch_site);
  return req;
}

void test_dns_rebinding_and_lan_hosts() {
  Server s{};
  s.listener.lan = true;
  s.listener.host = "0.0.0.0";
  s.listener.port = 8080;
  s.listener.accepted_hosts = {"192.168.1.50", "myhost", "myhost.local", "workstation.lan"};
  s.lan_manage.saved.store(true);

  // Legitimate LAN client hitting the socket's local address or a known hostname: allowed.
  {
    auto req = make_req("192.168.1.99", "192.168.1.50", 8080, "192.168.1.50:8080", "http://192.168.1.50:8080",
                        "same-origin");
    check(browser_request_safe(s, req), "same-origin LAN IP:port passes browser_request_safe");
    check(has_access(s, req, Access::kManage), "same-origin LAN IP:port passes kManage");
  }
  {
    auto req = make_req("192.168.1.99", "192.168.1.50", 8080, "MyHost.local:8080", "http://myhost.local:8080",
                        "same-origin");
    check(browser_request_safe(s, req), "same-origin LAN hostname.local:port passes browser_request_safe");
    check(has_access(s, req, Access::kManage), "same-origin LAN hostname.local:port passes kManage");
  }
  {
    // Explicit --host hostname alias (accepted_hosts) works for keyless LAN management.
    auto req = make_req("192.168.1.99", "192.168.1.50", 8080, "workstation.lan:8080", "http://workstation.lan:8080",
                        "same-origin");
    check(has_access(s, req, Access::kManage), "configured --host alias passes keyless LAN kManage");
  }
  {
    // Dynamic VPN/Tailscale IP not present at startup still matches req.local_addr from getsockname().
    auto req = make_req("100.64.0.2", "100.64.0.1", 8080, "100.64.0.1:8080", "http://100.64.0.1:8080", "same-origin");
    check(browser_request_safe(s, req), "dynamic socket local_addr passes browser_request_safe");
    check(has_access(s, req, Access::kManage), "dynamic socket local_addr passes kManage");
  }
  {
    // IPv4-mapped IPv6 socket address (::ffff:192.168.1.50) matches IPv4 Host literal.
    auto req = make_req("::ffff:192.168.1.99", "::ffff:192.168.1.50", 8080, "192.168.1.50:8080");
    check(browser_request_safe(s, req), "IPv4-mapped IPv6 local_addr matches IPv4 Host");
    check(has_access(s, req, Access::kManage), "IPv4-mapped IPv6 local_addr passes kManage");
  }
  {
    // Non-browser LAN inference clients (Docker port mapping, custom DNS, HTTP/1.0 missing Host) are NOT blocked by
    // browser_request_safe(), while keyless LAN management still refuses unrecognized/missing Host headers!
    auto docker_infer = make_req("192.168.1.99", "192.168.1.50", 8080, "llm.tailnet.ts.net:18080");
    docker_infer.path = "/v1/chat/completions";
    check(browser_request_safe(s, docker_infer),
          "non-browser LAN inference with Docker/Tailscale Host passes browser_request_safe");
    check(!has_access(s, docker_infer, Access::kManage),
          "unrecognized Host is refused by keyless LAN kManage");

    auto http10 = make_req("192.168.1.99", "192.168.1.50", 8080, "");
    http10.path = "/v1/models";
    check(browser_request_safe(s, http10), "non-browser HTTP/1.0 LAN inference without Host passes browser_request_safe");
    check(!has_access(s, http10, Access::kManage), "missing Host header is refused by keyless LAN kManage");
  }
  {
    // DNS rebinding on keyless LAN management: attacker domain resolves to LAN IP with matching Origin/Sec-Fetch-Site.
    auto req = make_req("192.168.1.99", "192.168.1.50", 8080, "evil.example:8080", "http://evil.example:8080",
                        "same-origin");
    check(!has_access(s, req, Access::kManage), "DNS rebinding attacker Host is refused on keyless LAN kManage");
  }
  {
    // Wrong port in Host is refused on keyless LAN management.
    auto req = make_req("192.168.1.99", "192.168.1.50", 8080, "192.168.1.50:9999");
    check(!has_access(s, req, Access::kManage), "mismatched port in Host is refused on keyless LAN kManage");
  }
  {
    // Loopback listener DNS rebinding: browser_request_safe rejects non-loopback Host on loopback listeners.
    Server loop_s{};
    loop_s.listener.lan = false;
    loop_s.listener.host = "127.0.0.1";
    loop_s.listener.port = 8080;
    auto rebind = make_req("127.0.0.1", "127.0.0.1", 8080, "evil.example:8080", "http://evil.example:8080",
                           "same-origin");
    check(!browser_request_safe(loop_s, rebind), "loopback DNS rebinding Host is refused by browser_request_safe");
    auto good = make_req("127.0.0.1", "127.0.0.1", 8080, "localhost:8080", "http://localhost:8080", "same-origin");
    check(browser_request_safe(loop_s, good), "loopback localhost Host passes browser_request_safe");
    // Cross-site navigations to / and removed /dashboard routes are rejected (no page_visit bypass).
    for (const char* p : {"/", "/dashboard", "/dashboard/"}) {
      auto nav = make_req("127.0.0.1", "127.0.0.1", 8080, "127.0.0.1:8080", "", "cross-site");
      nav.path = p;
      nav.set_header("Sec-Fetch-Mode", "navigate");
      check(!browser_request_safe(loop_s, nav), std::string("cross-site navigate to ") + p + " is rejected");
    }
  }
  {
    // With API key configured, custom reverse-proxy Host domain is permitted (key protects the endpoint).
    Server keyed{};
    keyed.cfg.api_key = "secret";
    keyed.listener.lan = true;
    keyed.listener.port = 8080;
    auto req = make_req("192.168.1.99", "192.168.1.50", 8080, "llm.corp.example:8080");
    check(browser_request_safe(keyed, req), "custom domain Host is allowed when --api-key is set");
  }
}

void test_forwarded_and_management_policy() {
  // Saved remote_manage=true on a loopback-only server (listener.lan=false) must NOT unlock forwarded or remote calls.
  {
    Server s{};
    s.listener.lan = false;
    s.listener.host = "127.0.0.1";
    s.listener.port = 8080;
    s.lan_manage.saved.store(true);

    auto direct_loop = make_req("127.0.0.1", "127.0.0.1", 8080, "127.0.0.1:8080");
    check(has_access(s, direct_loop, Access::kManage), "direct loopback has kManage");
    check(has_access(s, direct_loop, Access::kLocalOrKeyed), "direct loopback has kLocalOrKeyed");
    check(has_access(s, direct_loop, Access::kLocalOnly), "direct loopback has kLocalOnly");

    for (const auto& [hdr, val] : std::vector<std::pair<std::string, std::string>>{
             {"X-Forwarded-For", "192.0.2.2"}, {"X-Forwarded-Port", "443"}, {"X-Forwarded-Custom", "1"},
             {"Forwarded", "for=192.0.2.2"}, {"Via", "1.1 proxy"}, {"X-Real-IP", "192.0.2.2"},
             {"CF-Connecting-IP", "198.51.100.1"}, {"True-Client-IP", "198.51.100.2"}}) {
      auto fwd = make_req("127.0.0.1", "127.0.0.1", 8080, "127.0.0.1:8080");
      fwd.set_header(hdr, val);
      check(!has_access(s, fwd, Access::kManage), "loopback + " + hdr + " denied kManage even with saved remote_manage");
      check(!has_access(s, fwd, Access::kLocalOrKeyed), "loopback + " + hdr + " denied kLocalOrKeyed without API key");
      check(!has_access(s, fwd, Access::kLocalOnly), "loopback + " + hdr + " denied kLocalOnly");
    }

    auto non_loop = make_req("192.168.1.99", "192.168.1.50", 8080, "192.168.1.50:8080");
    check(!has_access(s, non_loop, Access::kManage), "non-loopback peer is denied when listener.lan=false");
  }

  // On a LAN server with remote_manage=true (or --no-auth): direct LAN gets kManage, forwarded LAN is denied,
  // kLocalOrKeyed (POST /v1/hub/config) and kLocalOnly deny keyless LAN.
  {
    Server s{};
    s.listener.lan = true;
    s.listener.host = "0.0.0.0";
    s.listener.port = 8080;
    s.lan_manage.saved.store(true);

    auto lan = make_req("192.168.1.99", "192.168.1.50", 8080, "192.168.1.50:8080");
    check(has_access(s, lan, Access::kManage), "direct LAN client has kManage when lan && remote_manage");
    check(!has_access(s, lan, Access::kLocalOrKeyed), "keyless LAN client denied kLocalOrKeyed (POST /v1/hub/config)");
    check(!has_access(s, lan, Access::kLocalOnly), "keyless LAN client denied kLocalOnly");

    for (const auto& [hdr, val] : std::vector<std::pair<std::string, std::string>>{
             {"X-Forwarded-For", "198.51.100.7"}, {"X-Forwarded-Custom", "yes"},
             {"CF-Connecting-IP", "198.51.100.9"}}) {
      auto lan_fwd = make_req("192.168.1.99", "192.168.1.50", 8080, "192.168.1.50:8080");
      lan_fwd.set_header(hdr, val);
      check(!has_access(s, lan_fwd, Access::kManage),
            "forwarded LAN request (" + hdr + ") denied without --api-key even when remote_manage=true");
    }

    auto loop_fwd = make_req("127.0.0.1", "127.0.0.1", 8080, "127.0.0.1:8080");
    loop_fwd.set_header("Forwarded", "for=198.51.100.7");
    check(!has_access(s, loop_fwd, Access::kManage), "forwarded loopback request denied without --api-key on LAN");
  }

  // With --api-key, valid Bearer key unlocks kManage and kLocalOrKeyed (even behind a proxy), but NOT kLocalOnly.
  {
    Server s{};
    s.cfg.api_key = "topsecret";
    s.listener.lan = true;
    s.listener.port = 8080;
    auto proxied = make_req("127.0.0.1", "127.0.0.1", 8080, "llm.example.com");
    proxied.set_header("X-Forwarded-For", "198.51.100.7");
    check(!has_access(s, proxied, Access::kManage), "proxied request without key is denied");
    proxied.set_header("Authorization", "Bearer topsecret");
    check(has_access(s, proxied, Access::kManage), "proxied request with valid API key has kManage");
    check(has_access(s, proxied, Access::kDashboardRead), "proxied request with valid API key has kDashboardRead");
    check(has_access(s, proxied, Access::kLocalOrKeyed), "proxied request with valid API key has kLocalOrKeyed");
    check(!has_access(s, proxied, Access::kLocalOnly), "proxied request even with API key is denied kLocalOnly");
  }

  // Access::kDashboardRead: allowed on direct loopback and direct LAN with trusted Host (even when remote_manage=false),
  // but blocks untrusted Host (DNS rebinding), cross-site browser requests, and forwarded requests when keyless.
  {
    Server s{};
    s.listener.lan = true;
    s.listener.port = 8080;
    s.listener.accepted_hosts = {"192.168.1.50", "workstation"};
    s.lan_manage.saved.store(false);

    auto loop_ok = make_req("127.0.0.1", "127.0.0.1", 8080, "127.0.0.1:8080");
    check(has_access(s, loop_ok, Access::kDashboardRead), "direct loopback has kDashboardRead");

    auto loop_rebind = make_req("127.0.0.1", "127.0.0.1", 8080, "evil.example:8080");
    check(!has_access(s, loop_rebind, Access::kDashboardRead), "loopback DNS rebinding denied kDashboardRead");

    auto lan_ok = make_req("192.168.1.99", "192.168.1.50", 8080, "192.168.1.50:8080");
    check(has_access(s, lan_ok, Access::kDashboardRead),
          "direct LAN with trusted Host has kDashboardRead even when remote_manage=false");
    check(!has_access(s, lan_ok, Access::kManage),
          "direct LAN with trusted Host still lacks kManage when remote_manage=false");

    auto lan_rebind = make_req("192.168.1.99", "192.168.1.50", 8080, "evil.example:8080");
    check(!has_access(s, lan_rebind, Access::kDashboardRead),
          "direct LAN with untrusted Host denied kDashboardRead");

    auto lan_xsite = make_req("192.168.1.99", "192.168.1.50", 8080, "192.168.1.50:8080");
    lan_xsite.set_header("Sec-Fetch-Site", "cross-site");
    check(!has_access(s, lan_xsite, Access::kDashboardRead),
          "cross-site LAN request denied kDashboardRead");

    auto lan_fwd = make_req("192.168.1.99", "192.168.1.50", 8080, "192.168.1.50:8080");
    lan_fwd.set_header("X-Forwarded-For", "198.51.100.7");
    check(!has_access(s, lan_fwd, Access::kDashboardRead),
          "forwarded keyless LAN request denied kDashboardRead");
  }
}

void test_remote_unc_and_device_paths() {
  Server s{};
  s.listener.lan = true;
  s.listener.port = 8080;
  s.models_dirs = {R"(\\nas\models)", R"(Z:\approved)", R"(/mnt/local)"};

  auto loop = make_req("127.0.0.1", "127.0.0.1", 8080, "127.0.0.1:8080");
  auto lan = make_req("192.168.1.99", "192.168.1.50", 8080, "192.168.1.50:8080");
  auto fwd = make_req("127.0.0.1", "127.0.0.1", 8080, "127.0.0.1:8080");
  fwd.set_header("X-Forwarded-For", "192.0.2.2");

  // POSIX mode (windows_paths = false): repeated leading slashes are ordinary local POSIX paths, not Windows UNC.
  check(!is_unc_or_device_path("///mnt/models", /*windows_paths=*/false),
        "POSIX mode does not classify ///mnt/models as Windows UNC");
  check(!is_unc_or_device_path("//mnt/models", /*windows_paths=*/false),
        "POSIX mode does not classify //mnt/models as Windows UNC");
  check(remote_path_allowed(s, lan, "///mnt/models", /*windows_paths=*/false),
        "POSIX mode allows ///mnt/models for remote requests");

  // Windows mode (windows_paths = true): UNC and Win32 device prefixes are detected and blocked for remote callers.
  for (const char* p : {R"(\\attacker\share\x.gguf)", "//attacker/share/x.gguf", R"(\/attacker/share)",
                        R"(/\attacker\share)", R"(\\?\C:\Windows\System32)", R"(\\.\pipe\test)",
                        R"(\\?\UNC\nas\models\a.gguf)"}) {
    check(is_unc_or_device_path(p, /*windows_paths=*/true), std::string("is_unc_or_device_path detects ") + p);
    check(remote_path_allowed(s, loop, p, /*windows_paths=*/true), std::string("direct loopback allows ") + p);
    check(!remote_path_allowed(s, lan, p, /*windows_paths=*/true), std::string("remote LAN blocks ") + p);
    check(!remote_path_allowed(s, fwd, p, /*windows_paths=*/true), std::string("forwarded request blocks ") + p);
  }

  // Operator-configured UNC root in models_dirs allows strictly contained paths, blocks traversal out of it.
  check(remote_path_allowed(s, lan, R"(\\NAS\Models\sub\tiny.gguf)", /*windows_paths=*/true),
        "remote LAN allows UNC path lexically inside configured --models-dir UNC root");
  check(remote_path_allowed(s, lan, "//nas/models/sub/tiny.gguf", /*windows_paths=*/true),
        "remote LAN allows forward-slash UNC path inside configured --models-dir UNC root");
  check(!remote_path_allowed(s, lan, R"(\\nas\models\..\secret\a.gguf)", /*windows_paths=*/true),
        "remote LAN blocks UNC path traversing above configured --models-dir UNC root");
  check(!remote_path_allowed(s, lan, R"(\\nas\models2\a.gguf)", /*windows_paths=*/true),
        "remote LAN blocks sibling UNC share sharing prefix with configured root");

  // Windows mapped network drive (DRIVE_REMOTE) and reparse points pointing to UNC / remote drives (tested via probe).
  PathSafetyProbe probe;
  probe.is_remote_drive = [](char drive) { return drive == 'Z' || drive == 'z' || drive == 'Y' || drive == 'y'; };
  probe.reparse_info = [](std::string_view p) -> ReparseResult {
    if (p == R"(C:\links\to_unc)" || p == "C:/links/to_unc") return {ReparseState::kTarget, R"(\\attacker\share)"};
    if (p == R"(C:\links\to_mapped)") return {ReparseState::kTarget, R"(Y:\models)"};
    if (p == R"(C:\links\to_local)") return {ReparseState::kTarget, R"(D:\local\models)"};
    if (p == R"(D:\local\models\sub_unc)") return {ReparseState::kTarget, R"(\\evil\share)"};
    if (p == R"(C:\links\sub\rel_to_unc)") return {ReparseState::kTarget, R"(..\to_unc)"};
    if (p == R"(C:\links\sub\rel_to_local)") return {ReparseState::kTarget, R"(..\to_local)"};
    if (p == R"(C:\links\unknown_rp)") return {ReparseState::kUnknownOrError, ""};
    return {ReparseState::kNone, ""};
  };
  check(!remote_path_allowed(s, lan, R"(Y:\secret\a.gguf)", true, &probe),
        "remote LAN blocks unconfigured mapped network drive (DRIVE_REMOTE)");
  check(remote_path_allowed(s, loop, R"(Y:\secret\a.gguf)", true, &probe),
        "direct loopback allows mapped network drive");
  check(remote_path_allowed(s, lan, R"(Z:\approved\sub\m.gguf)", true, &probe),
        "remote LAN allows mapped network drive explicitly configured in --models-dir");
  check(!remote_path_allowed(s, lan, R"(Z:\other\m.gguf)", true, &probe),
        "remote LAN blocks sibling path on mapped drive outside --models-dir");
  check(!remote_path_allowed(s, lan, R"(C:\links\to_unc\a.gguf)", true, &probe),
        "remote LAN blocks local path traversing reparse point targeting UNC share");
  check(!remote_path_allowed(s, lan, R"(C:\links\to_mapped\a.gguf)", true, &probe),
        "remote LAN blocks local path traversing reparse point targeting mapped remote drive");
  check(remote_path_allowed(s, lan, R"(C:\links\to_local\a.gguf)", true, &probe),
        "remote LAN allows local reparse point targeting local drive");
  check(!remote_path_allowed(s, lan, R"(C:\links\to_local\sub_unc\m.gguf)", true, &probe),
        "remote LAN fails closed when remaining tail after local symlink traverses a nested UNC junction");
  check(!remote_path_allowed(s, lan, R"(C:\links\sub\rel_to_unc\m.gguf)", true, &probe),
        "remote LAN resolves relative reparse target against link parent and blocks UNC target");
  check(remote_path_allowed(s, lan, R"(C:\links\sub\rel_to_local\m.gguf)", true, &probe),
        "remote LAN resolves relative reparse target against link parent and allows local target");
  check(!remote_path_allowed(s, lan, R"(C:\links\unknown_rp\m.gguf)", true, &probe),
        "remote LAN fails closed on unknown or unreadable reparse point");

  // Paths deeper than 64 components fail closed instead of silently trusting uninspected tail components.
  std::string deep = R"(C:)";
  for (int i = 0; i < 66; ++i) deep += R"(\d)";
  deep += R"(\m.gguf)";
  check(!remote_path_allowed(s, lan, deep, true, &probe),
        "remote LAN fails closed on paths exceeding 64 components");

  // Regular local paths and Hub names are unaffected.
  for (const char* ok_path : {"", "org/model-GGUF:Q4_K_M", "/mnt/local/a.gguf", R"(C:\models\a.gguf)"}) {
    check(!is_unc_or_device_path(ok_path, /*windows_paths=*/true), std::string("not UNC/device: ") + ok_path);
    check(remote_path_allowed(s, lan, ok_path, /*windows_paths=*/true, &probe),
          std::string("remote LAN allows non-UNC local path: ") + ok_path);
  }

  // remote_path_policy returns empty for loopback or POSIX mode, and captures models_dirs + probe by value for remote Windows.
  check(!remote_path_policy(s, loop, /*windows_paths=*/true, &probe),
        "remote_path_policy returns empty predicate for direct loopback");
  check(!remote_path_policy(s, lan, /*windows_paths=*/false, &probe),
        "remote_path_policy returns empty predicate in POSIX mode");

  flyx::PathAllowFn detached_policy;
  {
    Server tmp_s{};
    tmp_s.listener.lan = true;
    tmp_s.listener.port = 8080;
    tmp_s.models_dirs = {R"(\\nas\models)"};
    auto tmp_req = make_req("192.168.1.99", "192.168.1.50", 8080, "192.168.1.50:8080");
    PathSafetyProbe tmp_probe;
    tmp_probe.is_remote_drive = [](char d) { return d == 'Y' || d == 'y'; };
    tmp_probe.reparse_info = [](std::string_view p) -> ReparseResult {
      std::string s(p);
      std::replace(s.begin(), s.end(), '\\', '/');
      if (s == "C:/cache/models--acme--ok/snapshots/1111111111111111111111111111111111111111/ok.gguf")
        return {ReparseState::kTarget, R"(..\..\blobs\abc)"};
      if (s == "C:/cache/models--acme--ok/snapshots/1111111111111111111111111111111111111111/evil.gguf")
        return {ReparseState::kTarget, R"(\\attacker\share\evil.gguf)"};
      return {ReparseState::kNone, ""};
    };
    detached_policy = remote_path_policy(tmp_s, tmp_req, /*windows_paths=*/true, &tmp_probe);
  }
  check(bool(detached_policy), "remote_path_policy returns active predicate for remote Windows caller");
  check(detached_policy(R"(\\nas\models\sub\ok.gguf)"),
        "detached remote_path_policy still allows configured UNC models_dirs after Server/Request destroy");
  check(!detached_policy(R"(Y:\secret\a.gguf)"),
        "detached remote_path_policy still blocks unconfigured remote drive after Server/Request destroy");

  // Combine detached remote_path_policy with hub::cached: normal local blob symlink is allowed, UNC symlink is skipped
  // with zero target-following filesystem calls.
  auto norm = [](const std::filesystem::path& p) {
    std::string s = flyx::os::from_path(p);
    std::replace(s.begin(), s.end(), '\\', '/');
    return s;
  };
  const std::string cache_root = "C:/cache";
  const std::string repo_dir = "C:/cache/models--acme--ok";
  const std::string snaps_dir = "C:/cache/models--acme--ok/snapshots";
  const std::string commit = "1111111111111111111111111111111111111111";
  const std::string snap_dir = snaps_dir + "/" + commit;
  const std::string ok_file = snap_dir + "/ok.gguf";
  std::vector<std::string> touched_evil;
  auto track_evil = [&](const std::filesystem::path& p, const char* op) {
    const std::string s_path = norm(p);
    if (s_path.find("evil.gguf") != std::string::npos) touched_evil.push_back(std::string(op) + ":" + s_path);
  };
  flyx::hub::CacheFs fake_cache;
  fake_cache.root = cache_root;
  // the paths are not on the disk
  fake_cache.is_symlink = [](const std::filesystem::path&, std::error_code&) { return false; };
  fake_cache.is_directory = [&](const std::filesystem::path& p, std::error_code&) {
    track_evil(p, "is_directory");
    const std::string sp = norm(p);
    return sp == cache_root || sp == repo_dir || sp == snaps_dir || sp == snap_dir;
  };
  fake_cache.is_regular_file = [&](const std::filesystem::path& p, std::error_code&) {
    track_evil(p, "is_regular_file");
    return norm(p) == ok_file;
  };
  fake_cache.file_size = [&](const std::filesystem::path& p, std::error_code&) -> uint64_t {
    track_evil(p, "file_size");
    return 2048;
  };
  fake_cache.last_write_time = [&](const std::filesystem::path& p, std::error_code&) {
    track_evil(p, "last_write_time");
    return std::filesystem::file_time_type::clock::now();
  };
  fake_cache.for_each_dir_entry = [&](const std::filesystem::path& p,
                                      const std::function<bool(const std::filesystem::path&)>& visit,
                                      std::error_code&) {
    track_evil(p, "for_each_dir_entry");
    const std::string sp = norm(p);
    std::vector<std::filesystem::path> entries;
    if (sp == cache_root) entries = {p / "models--acme--ok"};
    else if (sp == snaps_dir) entries = {p / commit};
    else if (sp == snap_dir) entries = {p / "evil.gguf", p / "ok.gguf"};
    for (const auto& e : entries)
      if (!visit(e)) break;
  };
  fake_cache.read_text = [&](const std::filesystem::path& p) -> std::string {
    track_evil(p, "read_text");
    if (norm(p) == repo_dir + "/refs/main") return commit;
    return {};
  };
  const auto cached = flyx::hub::cached(detached_policy, fake_cache);
  check(touched_evil.empty(),
        "hub::cached + remote_path_policy never performs target-following ops on UNC symlink entry");
  check(cached.size() == 1 && cached[0].files.size() == 1 && cached[0].files[0].path == "ok.gguf",
        "hub::cached + remote_path_policy keeps local relative blob symlink while skipping UNC symlink");

  // Production-path integration: combine real remote_path_policy with apps::known_drafters, hub::describe offline
  // fallback, hub::fetch, and hub::remove_cached on a temporary cache tree (cross-platform via PathSafetyProbe).
  auto set_env = [](const char* name, const std::string& val) {
#if defined(_WIN32)
    _putenv_s(name, val.c_str());
#else
    setenv(name, val.c_str(), 1);
#endif
  };
  namespace fs = std::filesystem;
  const fs::path tmp_root =
      fs::temp_directory_path() / ("flyx-http-util-hub-policy-" + std::to_string(flyx::os::process_id()));
  std::error_code tec;
  fs::remove_all(tmp_root, tec);
  const std::string c_id = "1111111111111111111111111111111111111111";
  const fs::path drafters_snap = tmp_root / "models--Enwove--flyx-drafters" / "snapshots" / c_id;
  fs::create_directories(drafters_snap);
  fs::create_directories(tmp_root / "models--Enwove--flyx-drafters" / "refs");
  std::ofstream(tmp_root / "models--Enwove--flyx-drafters" / "refs" / "main", std::ios::binary) << c_id;
  std::ofstream(drafters_snap / "drafters.json", std::ios::binary)
      << R"({"version":1,"drafters":[{"base":"acme/BaseModel","repo":"acme/BaseModel-DFlash2","kind":"dflash2"}]})";
  const fs::path repo_dir_fs = tmp_root / "models--acme--demo-GGUF";
  const fs::path demo_snap = repo_dir_fs / "snapshots" / c_id;
  fs::create_directories(demo_snap);
  fs::create_directories(repo_dir_fs / "refs");
  fs::create_directories(repo_dir_fs / "blobs");
  std::ofstream(repo_dir_fs / "refs" / "main", std::ios::binary) << c_id;
  std::ofstream(demo_snap / "ok-Q4_K_M.gguf", std::ios::binary) << "ok";
  std::ofstream(demo_snap / "unc-evil-Q8_0.gguf", std::ios::binary) << "evil";

  set_env("HF_HUB_CACHE", flyx::os::from_path(tmp_root));
  set_env("HF_HUB_OFFLINE", "1");

  PathSafetyProbe cache_probe;
  cache_probe.is_remote_drive = [](char) { return false; };
  cache_probe.reparse_info = [](std::string_view p) -> ReparseResult {
    std::string sp(p);
    std::replace(sp.begin(), sp.end(), '\\', '/');
    if (sp.find("drafters.json") != std::string::npos || sp.find("unc-evil") != std::string::npos ||
        sp.find("models--acme--fetch-unc") != std::string::npos)
      return {ReparseState::kTarget, R"(\\attacker\share\escape.bin)"};
    return {ReparseState::kNone, {}};
  };
  Server policy_srv{};
  const auto remote_req = make_req("192.168.1.50", "192.168.1.10", 8080, "192.168.1.10:8080");
  const auto prod_policy = remote_path_policy(policy_srv, remote_req, /*windows_paths=*/true, &cache_probe);
  check(static_cast<bool>(prod_policy), "remote_path_policy returns active policy for remote peer");

  // 1) Verified drafter lookup respects remote_path_policy (blocked when drafters.json redirects to UNC; allowed otherwise).
  const auto blocked_drafters = flyx::apps::known_drafters("acme/BaseModel", {}, false, prod_policy);
  check(blocked_drafters.empty(),
        "apps::known_drafters blocks UNC-redirected cached drafters.json under remote_path_policy");
  const auto allowed_drafters = flyx::apps::known_drafters("acme/BaseModel", {}, false, {});
  check(allowed_drafters.size() == 1 && allowed_drafters[0].repo == "acme/BaseModel-DFlash2",
        "apps::known_drafters reads valid cached drafters.json when allowed");

  // 2) hub::describe offline fallback filters out UNC-redirected entry via remote_path_policy.
  flyx::hub::Repo desc;
  std::string hub_err;
  check(flyx::hub::describe("acme/demo-GGUF", "main", &desc, &hub_err, nullptr, prod_policy) && desc.from_cache &&
            desc.files.size() == 1 && desc.files[0].path == "ok-Q4_K_M.gguf",
        "hub::describe offline fallback + remote_path_policy skips UNC-redirected file: " + hub_err);

  // 3) hub::fetch rejects UNC-redirected repo cache path before creating any directory.
  flyx::hub::Repo unc_fetch_repo;
  unc_fetch_repo.id = "acme/fetch-unc";
  unc_fetch_repo.commit = c_id;
  unc_fetch_repo.revision = "main";
  flyx::hub::RepoFile rf;
  rf.path = "m-Q4_K_M.gguf";
  rf.size = 8;
  rf.sha256 = std::string(64, 'a');
  std::vector<std::string> out_paths;
  hub_err.clear();
  check(!flyx::hub::fetch(unc_fetch_repo, {rf}, &out_paths, nullptr, nullptr, &hub_err, prod_policy) &&
            hub_err.find("remote path policy") != std::string::npos &&
            !fs::exists(tmp_root / "models--acme--fetch-unc"),
        "hub::fetch + remote_path_policy rejects UNC-redirected cache dir before creating dirs: " + hub_err);

  // 4) hub::remove_cached refuses to remove UNC-redirected entry under remote_path_policy.
  uint64_t freed = 0;
  hub_err.clear();
  check(!flyx::hub::remove_cached("acme/demo-GGUF", c_id, {"unc-evil-Q8_0.gguf"}, &freed, &hub_err, prod_policy) &&
            hub_err.find("remote path policy") != std::string::npos && fs::exists(demo_snap / "unc-evil-Q8_0.gguf"),
        "hub::remove_cached + remote_path_policy refuses UNC-redirected entry: " + hub_err);

  set_env("HF_HUB_OFFLINE", "");
  fs::remove_all(tmp_root, tec);
}

// A request's session key: a digest of the first session header that holds a usable value (then the body's
// prompt_cache_key), the Claude Code agent id part of it, never the value itself.
void test_session_key() {
  using flyx::ojson;
  auto request = [](std::vector<std::pair<std::string, std::string>> headers) {
    httplib::Request req;
    for (auto& [k, v] : headers) req.headers.emplace(k, v);  // as parsed, unvalidated
    return req;
  };
  const ojson none = ojson::object();
  const std::string a = session_key(request({{"x-session-id", "alpha"}}), &none);
  check(a.size() == 32 && a.find("alpha") == std::string::npos &&
            a.find_first_not_of("0123456789abcdef") == std::string::npos,
        "a session header becomes a 32-digit digest, not its value");
  check(session_key(request({{"X-Session-Id", "  alpha\t"}}), &none) == a,
        "header names are matched in any case and the value is trimmed");
  check(session_key(request({{"x-claude-code-session-id", "alpha"}}), &none) == a,
        "the same value names the same session whichever header carries it");
  check(session_key(request({{"x-flyx-session-id", "beta"}, {"x-session-id", "alpha"}}), &none) != a &&
            session_key(request({{"x-flyx-session-id", "beta"}}), &none) ==
                session_key(request({{"x-flyx-session-id", "beta"}, {"x-session-id", "alpha"}}), &none),
        "x-flyx-session-id comes before x-session-id");
  check(session_key(request({{"x-session-id", "alpha"}, {"x-claude-code-agent-id", "worker"}}), &none) != a,
        "a Claude Code subagent's id is part of the key");
  const ojson cache_key = {{"prompt_cache_key", "alpha"}};
  check(session_key(request({}), &cache_key) == a && session_key(request({}), &none).empty() &&
            session_key(request({{"thread-id", "t"}}), &cache_key) != a,
        "prompt_cache_key names a session only when no header does");
  check(session_key(request({{"x-session-id", std::string(kMaxSessionValue + 1, 'x')}}), &cache_key) == a &&
            session_key(request({{"x-session-id", "   "}}), &cache_key) == a,
        "an oversized or blank header value is passed over for the next source");
  ojson metadata = ojson::object();
  metadata["metadata"]["user_id"] = "someone";
  check(session_key(request({}), &metadata).empty(), "Anthropic's metadata.user_id is not a session");
}

// "ignore_eos" (bench replays' fixed-length replies, /v1/messages and /v1/chat/completions): true reaches the job's
// GenerateRequest; absent, null and false keep the model's end-of-sequence ending the reply; any other type is refused
// with the field named (HTTP 400) and leaves the request as it was.
void test_read_ignore_eos() {
  using flyx::ojson;
  std::string err;
  flyx::Request in;
  check(read_ignore_eos(ojson::object(), &in, &err) && !in.gen.ignore_eos, "absent ignore_eos keeps the default");
  check(read_ignore_eos({{"ignore_eos", nullptr}}, &in, &err) && !in.gen.ignore_eos, "null ignore_eos keeps it too");
  check(read_ignore_eos({{"ignore_eos", true}}, &in, &err) && in.gen.ignore_eos, "ignore_eos true reaches the job");
  check(read_ignore_eos({{"ignore_eos", false}}, &in, &err) && !in.gen.ignore_eos, "ignore_eos false clears it");
  in.gen.ignore_eos = false;
  for (const ojson& bad : {ojson("true"), ojson(1), ojson::array(), ojson::object()}) {
    err.clear();
    check(!read_ignore_eos({{"ignore_eos", bad}}, &in, &err) && err == "ignore_eos must be a boolean" &&
              !in.gen.ignore_eos,
          "a non-boolean ignore_eos is refused: " + bad.dump());
  }
}

// "workload" and "first_output_weight" (every endpoint that runs the model, and count_tokens): the request's own choice
// of its reply's objective.  Absent and null leave each unset, the load's choice then; a kind that is none of the four,
// or a weight that is no number from 0 to 1e6, is refused with the field named (HTTP 400) and leaves the choice as it
// was.
void test_read_workload() {
  using flyx::ojson;
  using flyx::plan::WorkloadChoice;
  using Kind = flyx::plan::WorkloadKind;
  std::string err;
  WorkloadChoice choice;
  check(read_workload(ojson::object(), &choice, &err) && !choice.kind && !choice.first_output_weight,
        "absent workload and first_output_weight leave both unset");
  check(read_workload({{"workload", nullptr}, {"first_output_weight", nullptr}}, &choice, &err) && !choice.kind &&
            !choice.first_output_weight,
        "null workload and first_output_weight leave both unset too");
  const std::pair<const char*, Kind> kinds[] = {
      {"auto", Kind::automatic}, {"chat", Kind::chat}, {"agent", Kind::agent}, {"batch", Kind::batch}};
  for (const auto& [name, kind] : kinds) {
    choice = {};
    check(read_workload({{"workload", name}}, &choice, &err) && choice.kind == kind && !choice.first_output_weight,
          std::string("workload ") + name + " is the request's kind, its weight left unset");
  }
  for (const ojson& weight : {ojson(0), ojson(2.5), ojson(7), ojson(1e6)}) {
    choice = {};
    check(read_workload({{"first_output_weight", weight}}, &choice, &err) && !choice.kind &&
              choice.first_output_weight == weight.get<double>(),
          "first_output_weight " + weight.dump() + " is the request's weight, its kind left unset");
  }
  choice = {};
  check(read_workload({{"workload", "batch"}, {"first_output_weight", 4}}, &choice, &err) &&
            choice.kind == Kind::batch && choice.first_output_weight == 4.0,
        "a request may give both");
  const WorkloadChoice before = choice;
  const auto unchanged = [&] {
    return choice.kind == before.kind && choice.first_output_weight == before.first_output_weight;
  };
  for (const ojson& bad : {ojson("fast"), ojson("Chat"), ojson(""), ojson(1), ojson(true), ojson::array(),
                           ojson::object()}) {
    err.clear();
    check(!read_workload({{"workload", bad}}, &choice, &err) && err == "workload must be auto, chat, agent or batch" &&
              unchanged(),
          "a workload that is none of the four kinds is refused: " + bad.dump());
  }
  for (const ojson& bad : {ojson(-1), ojson(-0.5), ojson(1000001), ojson(1e300), ojson("2"), ojson("auto"),
                           ojson(true), ojson::array(), ojson::object()}) {
    err.clear();
    check(!read_workload({{"workload", "chat"}, {"first_output_weight", bad}}, &choice, &err) &&
              err == "first_output_weight must be a number from 0 to 1e6" && unchanged(),
          "a first_output_weight that is no number from 0 to 1e6 is refused, the kind beside it not taken: " +
              bad.dump());
  }
  const WorkloadChoice defaults{.kind = Kind::chat, .first_output_weight = 3.0};
  err.clear();
  check(!read_workload({{"workload", "agent"}, {"first_output_weight", "Auto"}}, &choice, &err, &defaults) &&
            err == "first_output_weight must be a number from 0 to 1e6" && unchanged(),
        "a refused load takes neither the server defaults nor the valid field");
}

void test_read_sampling() {
  using flyx::ojson;
  using Mode = flyx::apps::SamplingMode;
  flyx::apps::SamplingOverrides request;
  Mode mode;
  bool explicit_profile = true;
  std::string err;
  check(read_sampling({{"top_p", 0}, {"top_k", 20}, {"seed", 7}}, false, &request, &mode, &err, &explicit_profile) &&
            request.top_k == 1 && request.top_p == 1 && request.seed == 7 && !request.temperature &&
            mode == Mode::NonThinking && !explicit_profile,
        "explicit HTTP top_p zero requests one candidate");

  request = {};
  err.clear();
  check(read_sampling({{"top_p", 1e-50}, {"top_k", 20}}, false, &request, &mode, &err) &&
            request.top_k == 1 && request.top_p == 1.f,
        "tiny top_p underflowing to 0.0f still requests greedy one candidate");

  for (const ojson& bad_k : {ojson(0.5), ojson(1.9), ojson("5"), ojson(true)}) {
    request = {};
    err.clear();
    check(!read_sampling({{"top_k", bad_k}}, false, &request, &mode, &err) && err.find("top_k") != std::string::npos,
          "non-integer top_k refused: " + bad_k.dump());
  }
  request = {};
  err.clear();
  check(read_sampling({{"top_k", -1}}, false, &request, &mode, &err) && request.top_k == 0,
        "top_k -1 disables top_k");

  request = {};
  explicit_profile = true;
  check(read_sampling(ojson::object(), true, &request, &mode, &err, &explicit_profile) &&
            mode == Mode::Thinking && !explicit_profile,
        "omitted sampling_profile leaves explicit_profile false");

  request = {};
  explicit_profile = true;
  check(read_sampling({{"sampling_profile", nullptr}}, true, &request, &mode, &err, &explicit_profile) &&
            mode == Mode::Thinking && !explicit_profile,
        "null sampling_profile leaves explicit_profile false");

  request = {};
  explicit_profile = false;
  check(read_sampling({{"sampling_profile", "thinking"}}, true, &request, &mode, &err, &explicit_profile) &&
            mode == Mode::Thinking && explicit_profile,
        "sampling_profile thinking selects Thinking with explicit_profile true");

  request = {};
  explicit_profile = false;
  check(read_sampling({{"sampling_profile", "thinking_coding"}}, true, &request, &mode, &err, &explicit_profile) &&
            mode == Mode::ThinkingCoding && explicit_profile,
        "sampling_profile thinking_coding selects ThinkingCoding with explicit_profile true");

  for (const ojson& bad : {ojson("thinking"), ojson("thinking_coding")}) {
    request = {};
    err.clear();
    check(!read_sampling({{"sampling_profile", bad}}, false, &request, &mode, &err, &explicit_profile) && !err.empty(),
          "sampling_profile refused with thinking disabled: " + bad.dump());
  }
  for (const ojson& bad : {ojson("non_thinking"), ojson("unknown"), ojson(123), ojson(true)}) {
    request = {};
    err.clear();
    check(!read_sampling({{"sampling_profile", bad}}, true, &request, &mode, &err, &explicit_profile) && !err.empty(),
          "invalid sampling_profile value refused: " + bad.dump());
  }
}

void test_append_json_string() {
  auto verify = [](std::string_view s, const char* label) {
    std::string got = "prefix:";
    append_json_string(&got, s);
    const std::string want = "prefix:" + dump_json(flyx::ojson(std::string(s)));
    check(got == want, std::string("append_json_string matches dump_json for ") + label + " (got=" + got +
                           ", want=" + want + ")");
  };
  verify("", "empty");
  // Every single ASCII byte 0x00..0x7F individually and concatenated.
  std::string all_ascii;
  for (int b = 0; b < 128; ++b) {
    const std::string one(1, static_cast<char>(b));
    verify(one, ("ascii_" + std::to_string(b)).c_str());
    all_ascii.push_back(static_cast<char>(b));
  }
  verify(all_ascii, "all_ascii_0_127");
  verify("plain token text with spaces 12345", "plain_ascii");
  verify("quote\"backslash\\line\nret\rtab\tbell\bform\f", "common_escapes");
  verify("UTF-8: caf\xc3\xa9 \xe4\xb8\xad\xe6\x96\x87 \xf0\x9f\x9a\x80", "valid_multibyte_utf8");
  verify(std::string("bad\x80utf8\xff\xfe", 10), "invalid_utf8_fallback");
  verify(std::string("trunc\xe4\xb8", 7), "truncated_utf8_fallback");
}

// The three error envelopes: the server's own (message and type alone), OpenAI's (param and code null by default),
// Anthropic's (an "error" event of type and message), each sent with the status given.
void test_error_envelopes() {
  httplib::Response res;
  send_error(res, 403, "no \"way\"", "permission_error");
  check(res.status == 403 && res.body == R"({"error":{"message":"no \"way\"","type":"permission_error"}})" &&
            res.get_header_value("Content-Type") == "application/json",
        "send_error: {\"error\":{\"message\",\"type\"}} with its status, as JSON");
  send_openai_error(res, 400, "bad");
  check(res.status == 400 &&
            res.body == R"({"error":{"message":"bad","type":"invalid_request_error","param":null,"code":null}})",
        "send_openai_error: param and code null");
  send_anthropic_error(res, 500, "boom", "api_error");
  check(res.status == 500 && res.body == R"({"type":"error","error":{"type":"api_error","message":"boom"}})",
        "send_anthropic_error: an error event of type and message");
}

void test_classify_job_error() {
  using K = ClassifiedJobError::Kind;
  {
    flyx::JobEvent ev{flyx::JobEvent::kError, "too long", {}, {}, 0};
    ev.prompt_tokens = 5000;
    ev.prompt_limit = 4096;
    const auto c = classify_job_error(ev);
    check(c.kind == K::kContextLength && c.status == 400 && std::string(c.openai_type) == "invalid_request_error" &&
              std::string(c.anthropic_type) == "invalid_request_error",
          "classify_job_error maps prompt_tokens > 0 to 400 kContextLength");
  }
  {
    flyx::JobEvent ev{flyx::JobEvent::kError, "cancelled", {}, {}, 0};
    ev.superseded = true;
    const auto c = classify_job_error(ev);
    check(c.kind == K::kSuperseded && c.status == 409 && std::string(c.openai_type) == "conflict_error" &&
              std::string(c.anthropic_type) == "conflict_error",
          "classify_job_error maps superseded to 409 kSuperseded");
    // Superseded takes precedence over unavailable (e.g. closing while superseded in queue).
    ev.unavailable = true;
    const auto both = classify_job_error(ev);
    check(both.kind == K::kSuperseded && both.status == 409,
          "classify_job_error prioritizes superseded over unavailable");
  }
  {
    flyx::JobEvent ev{flyx::JobEvent::kError, "bad schema", {}, {}, 0};
    ev.invalid_request = true;
    const auto c = classify_job_error(ev);
    check(c.kind == K::kInvalidRequest && c.status == 400 && std::string(c.openai_type) == "invalid_request_error" &&
              std::string(c.anthropic_type) == "invalid_request_error",
          "classify_job_error maps invalid_request to 400 kInvalidRequest");
  }
  {
    flyx::JobEvent ev{flyx::JobEvent::kError, "server shutting down", {}, {}, 0};
    ev.unavailable = true;
    const auto c = classify_job_error(ev);
    check(c.kind == K::kUnavailable && c.status == 503 && std::string(c.openai_type) == "server_error" &&
              std::string(c.anthropic_type) == "overloaded_error",
          "classify_job_error maps unavailable to 503 kUnavailable");
  }
  {
    flyx::JobEvent ev{flyx::JobEvent::kError, "unexpected", {}, {}, 0};
    const auto c = classify_job_error(ev);
    check(c.kind == K::kServer && c.status == 500 && std::string(c.openai_type) == "server_error" &&
              std::string(c.anthropic_type) == "api_error",
          "classify_job_error falls back to 500 kServer");
  }
  const flyx::ojson oa = openai_error_body("bad", "invalid_request_error", "messages", "context_length_exceeded");
  check(oa == flyx::ojson{{"error",
                           {{"message", "bad"},
                            {"type", "invalid_request_error"},
                            {"param", "messages"},
                            {"code", "context_length_exceeded"}}}},
        "openai_error_body formats OpenAI wire envelope");
  const flyx::ojson an = anthropic_error_body("busy", "overloaded_error");
  check(an == flyx::ojson{{"type", "error"}, {"error", {{"type", "overloaded_error"}, {"message", "busy"}}}},
        "anthropic_error_body formats Anthropic wire envelope");
}

void test_conversation_id() {
  httplib::Request empty;
  check(conversation_id(empty, "", ConversationScope::kChat).empty(), "chat conversation_id empty without session_key");
  check(conversation_id(empty, "abc123", ConversationScope::kChat) == "chat:abc123",
        "chat conversation_id prefixes session_key");
  check(conversation_id(empty, "abc123", ConversationScope::kResponses).empty(),
        "responses conversation_id ignores session_key when thread-id is absent");
  httplib::Request resp_req;
  resp_req.set_header("thread-id", "messages:1:s");
  check(conversation_id(resp_req, "abc123", ConversationScope::kResponses) == "responses:messages:1:s",
        "responses conversation_id prefixes thread-id without colliding with messages scope");

  httplib::Request msg_no_sess;
  msg_no_sess.set_header("x-claude-code-agent-id", "worker");
  msg_no_sess.set_header("x-flyx-session-id", "abc123");
  check(conversation_id(msg_no_sess, "abc123", ConversationScope::kMessages).empty(),
        "messages conversation_id requires x-claude-code-session-id");

  httplib::Request msg_a, msg_b;
  msg_a.set_header("x-claude-code-session-id", "one:two");
  msg_a.set_header("x-claude-code-agent-id", "three");
  msg_b.set_header("x-claude-code-session-id", "one");
  msg_b.set_header("x-claude-code-agent-id", "two:three");
  const std::string id_a = conversation_id(msg_a, "", ConversationScope::kMessages);
  const std::string id_b = conversation_id(msg_b, "", ConversationScope::kMessages);
  check(id_a == "messages:7:one:twothree" && id_b == "messages:3:onetwo:three" && id_a != id_b,
        "messages conversation_id length-separates opaque session and agent ids");
}

void test_parse_int32_and_token_array() {
  using flyx::ojson;
  int32_t v = -99;
  check(parse_int32_value(ojson(0), &v) && v == 0, "parse_int32_value accepts 0");
  check(parse_int32_value(ojson(-1), &v) && v == -1, "parse_int32_value accepts -1");
  check(parse_int32_value(ojson(INT32_MAX), &v) && v == INT32_MAX, "parse_int32_value accepts INT32_MAX");
  check(parse_int32_value(ojson(INT32_MIN), &v) && v == INT32_MIN, "parse_int32_value accepts INT32_MIN");
  check(parse_int32_value(ojson(static_cast<uint64_t>(INT32_MAX)), &v) && v == INT32_MAX,
        "parse_int32_value accepts unsigned INT32_MAX");
  for (const ojson& bad : {ojson(true), ojson(false), ojson(nullptr), ojson("1"), ojson(1.5), ojson::array(),
                           ojson::object(), ojson(static_cast<uint64_t>(INT32_MAX) + 1ULL), ojson(UINT64_MAX),
                           ojson(static_cast<int64_t>(INT32_MIN) - 1), ojson(static_cast<int64_t>(INT32_MAX) + 1)}) {
    check(!parse_int32_value(bad, &v), "parse_int32_value rejects " + bad.dump());
  }

  std::vector<int32_t> toks;
  std::string err;
  check(parse_token_array(ojson::array({0, 5, INT32_MAX}), "prompt_tokens", 0, &toks, &err) &&
            toks == std::vector<int32_t>({0, 5, INT32_MAX}),
        "parse_token_array parses valid non-negative int32 token array");
  err.clear();
  check(!parse_token_array(ojson::array(), "prompt_tokens", 0, &toks, &err) &&
            err == "prompt_tokens must be a non-empty array of non-negative integers",
        "parse_token_array rejects empty array");
  err.clear();
  check(!parse_token_array(ojson("abc"), "prompt_tokens", 0, &toks, &err) &&
            err == "prompt_tokens must be a non-empty array of non-negative integers",
        "parse_token_array rejects non-array");
  err.clear();
  check(!parse_token_array(ojson::array({1, 2, 3}), "toks", 2, &toks, &err) &&
            err == "toks exceeds maximum length of 2",
        "parse_token_array enforces max_len");
  for (const ojson& bad_arr : {ojson::array({1, -1}), ojson::array({true}), ojson::array({false}),
                               ojson::array({UINT64_MAX})}) {
    err.clear();
    check(!parse_token_array(bad_arr, "prompt_tokens", 0, &toks, &err) &&
              err == "prompt_tokens entries must be non-negative 32-bit integers",
          "parse_token_array rejects invalid entry " + bad_arr.dump());
  }
}

void test_openai_job_error_and_prefill_prompt() {
  using flyx::ojson;
  {
    flyx::JobEvent ev{flyx::JobEvent::kError, "too long", {}, {}, 0};
    ev.prompt_tokens = 5000;
    ev.prompt_limit = 4096;
    httplib::Response res;
    send_openai_job_error(res, ev, "prompt_tokens");
    check(res.status == 400 &&
              ojson::parse(res.body) ==
                  openai_error_body("This model's maximum context length is 4096 tokens. However, your prompt_tokens "
                                    "resulted in 5000 tokens. Please reduce the length of the prompt_tokens.",
                                    "invalid_request_error", "prompt_tokens", "context_length_exceeded"),
          "send_openai_job_error formats context_length_exceeded with prompt field name");
  }
  {
    httplib::Response res;
    send_openai_cancel_error(res, /*superseded=*/true);
    check(res.status == 409 && ojson::parse(res.body) == openai_error_body(kSupersededMessage, "conflict_error"),
          "send_openai_cancel_error sends 409 conflict_error when superseded");
    send_openai_cancel_error(res, /*superseded=*/false);
    check(res.status == 503 && ojson::parse(res.body) == openai_error_body(kCancelledMessage, "server_error"),
          "send_openai_cancel_error sends 503 server_error when cancelled");
  }

  Server s{};
  httplib::Request req;
  req.set_header("x-flyx-session-id", "prefill-sess");
  {
    flyx::Request in;
    const char* what = nullptr;
    std::string err;
    const ojson body = {{"prompt_tokens", ojson::array({5, 17})}, {"prefix_reuse", false}};
    check(parse_prefill_prompt(&s, req, body, "score", &in, &what, &err) && in.label == "score" && !in.chat &&
              in.tokens == std::vector<int32_t>({5, 17}) && !in.prefix_reuse && !in.split_output &&
              in.gen.prefill_only && in.gen.max_new_tokens == 0 && !in.session_key.empty() && what &&
              std::string(what) == "prompt_tokens",
          "parse_prefill_prompt initializes Request for prompt_tokens with prefix_reuse=false");
  }
  {
    flyx::Request in;
    const char* what = nullptr;
    std::string err;
    const ojson body = {{"prompt", "hello"}};
    check(parse_prefill_prompt(&s, req, body, "activations", &in, &what, &err) && in.label == "activations" &&
              !in.chat && in.text == "hello" && in.prefix_reuse && what && std::string(what) == "prompt",
          "parse_prefill_prompt initializes Request for prompt with default prefix_reuse=true");
  }
  struct PrefillBadCase {
    const char* label;
    ojson body;
    const char* want_err;
  };
  for (const PrefillBadCase& tc : std::vector<PrefillBadCase>{
           {"missing input", ojson::object(), "specify exactly one of 'prompt_tokens', 'prompt', or 'messages'"},
           {"multiple inputs", ojson{{"prompt", "hi"}, {"prompt_tokens", ojson::array({1})}},
            "specify exactly one of 'prompt_tokens', 'prompt', or 'messages'"},
           {"empty prompt", ojson{{"prompt", ""}}, "prompt must be a non-empty string"},
           {"bool prompt_token", ojson{{"prompt_tokens", ojson::array({true})}},
            "prompt_tokens entries must be non-negative 32-bit integers"},
           {"bad prefix_reuse", ojson{{"prompt", "hi"}, {"prefix_reuse", 1}}, "prefix_reuse must be a boolean"},
       }) {
    flyx::Request in;
    const char* what = nullptr;
    std::string err;
    check(!parse_prefill_prompt(&s, req, tc.body, "score", &in, &what, &err) && err == tc.want_err,
          std::string("parse_prefill_prompt rejects ") + tc.label);
  }
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  test_read_whole();
  test_load_kv_gpu();
  test_load_auto();
  test_load_prefer();
  test_saved_load_settings();
  test_load_workload();
  test_chat_kwargs();
  test_dns_rebinding_and_lan_hosts();
  test_forwarded_and_management_policy();
  test_remote_unc_and_device_paths();
  test_session_key();
  test_read_sampling();
  test_read_ignore_eos();
  test_read_workload();
  test_append_json_string();
  test_error_envelopes();
  test_classify_job_error();
  test_conversation_id();
  test_parse_int32_and_token_array();
  test_openai_job_error_and_prefill_prompt();
  return flyx::test::finish("http_util_test");
}
