// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// GET /v1/telemetry: what the server is doing and has done, for monitors
// (`flyx monitor`, scripts). Read-only, versioned by schema_version; a
// figure the server cannot know is null. ?recent=N: the last N finished
// requests (default 20, at most 100).
//
// Schema 1: server, model, state (phase idle | loading | unloaded | prefill
// | decode, how many requests are running, and of those the one that started
// first), rates (decode tokens per second, tokens per round and draft
// acceptance now over every running request; tokens out, prompt tokens
// computed, rounds verified, their drafts and the drafts accepted per second
// over the last minute),
// memory (the engine's ledger, flyx's own CUDA runtime beside it where the
// system counts a process's share, the K/V's host memory mapped for the device
// only, resident sessions), device (load, memory, temperature, power, clocks,
// PCIe, the process's page-locked host memory where the system counts it; null
// without a GPU), process (CPU seconds, resident bytes, its RAM in all), system (RAM, CPUs),
// totals, recent (finished requests, newest first, each with the plan it ran on), load (the model being fetched or
// loaded, state none | fetching | loading | ready | failed, progress, error; model is null while none is served),
// plan (per-request placement and recent changes), plan_chooser (always null for compatibility).
#include <algorithm>
#include <optional>

#include "apps/common/chat_options.h"
#include "apps/common/version.h"
#include "apps/flyx-server/agent_launch.h"
#include "apps/flyx-server/gpu_apps.h"
#include "apps/flyx-server/server.h"
#include "core/document/document.h"
#include "core/interfaces/options.h"
#include "core/os/os.h"
#include "core/plan/budget.h"
#include "core/plan/residency_fitter.h"

namespace flyx::server {

namespace {

// What a request that names no thinking mode gets, as inference resolves it from the server's defaults
// (resolve_chat_options: --no-think, --chat-template-kwargs' enable_thinking, a reasoning_effort of "none"); null where
// the defaults say nothing of either, the chat template's own default then deciding.
ojson thinking_default(const ojson& defaults) {
  if (!defaults.is_object() || (!defaults.contains("enable_thinking") && !defaults.contains("reasoning_effort")))
    return nullptr;
  return apps::resolve_chat_options(defaults, ojson::object()).enable_thinking;
}

const char* phase_name(TelemetrySnapshot::Phase p) {
  switch (p) {
    case TelemetrySnapshot::kUnloaded: return "unloaded";
    case TelemetrySnapshot::kLoading: return "loading";
    case TelemetrySnapshot::kIdle: return "idle";
    case TelemetrySnapshot::kPrefill: return "prefill";
    case TelemetrySnapshot::kDecode: return "decode";
  }
  return "idle";
}

ojson known(double v) { return v < 0 ? ojson(nullptr) : ojson(v); }
ojson known(int v) { return v < 0 ? ojson(nullptr) : ojson(v); }

// The host memory the process holds: what its resident figure counts (`rss`: Linux's resident set, Windows' working
// set), and what it does not: the sessions' K/V mapped for the device only (`mapped`, from the engine's books).
// Linux's resident set holds the other page-locked memory (cudaHostAlloc: checkpoints, low-bit copies, parked
// conversations), so there it is rss + mapped.  Windows counts every page-locked byte the process holds for the
// device (`locked`), and that is the figure for them: its working set holds cudaHostAlloc's pages from their
// allocation until the working set is emptied (flyx does after a load) or trimmed, which keeps them locked but
// counts them no more (RTX 5070 Ti, a 1 GiB buffer: 1,024 MiB in the working set, untouched or not; 0 after
// SetProcessWorkingSetSize(-1, -1)).  So the working set past the other page-locked memory is taken as the pageable
// rest: short of flyx's real figure by at most that rest (MBs), where adding the whole working set could count GBs of
// page-locked memory twice.
uint64_t process_ram(uint64_t rss, uint64_t mapped, uint64_t locked) {
  if (locked < mapped) return rss + mapped;  // none counted (0), or a figure that cannot be all of it
  const uint64_t other_locked = locked - mapped;
  return locked + (rss > other_locked ? rss - other_locked : 0);
}

// The engine's per-request plans (Engine::plan_boundary): whether they move, why not, the plan epoch and its recent
// changes, oldest first; null without a model.
// The served model's per-request plans, copied under the scheduler's engine lock (a keep-alive unload or a reload
// replaces the engine on the scheduler thread); null while none is loaded.
ojson plan_json(const Scheduler* sched) {
  Scheduler::PlanState p;
  if (!sched || !sched->plan_state(&p)) return nullptr;
  ojson changes = ojson::array();
  for (const Engine::PlanChange& c : p.changes)
    changes.push_back({{"epoch", c.epoch}, {"type", c.type}, {"from", c.from}, {"to", c.to}, {"seconds", c.seconds},
                       {"bytes", c.bytes}, {"pages", c.pages}, {"why", c.why}});
  return {{"dynamic", p.dynamic}, {"off", p.dynamic ? ojson(nullptr) : ojson(p.off)}, {"epoch", p.epoch},
          {"changes", changes}};
}

ojson snapshot_json(const Server& s, int recent, bool pcie_wanted) {
  TelemetrySnapshot t;
  flyx_device_stats d{};
  bool device_ok = false;
  const ModelHost::Served served = s.host->served();
  if (served.sched) {
    served.sched->telemetry(&t, &d, &device_ok);
  } else {  // no model: none named yet, or one being fetched or loaded (the "load" object says which)
    s.host->telemetry(&t);  // what the models before counted
    t.loaded = false;
    t.phase = TelemetrySnapshot::kUnloaded;
    // The GPU's live figures all the same, from NVML alone (nvml_device_stats): no backend call, which would make a
    // CUDA context and hold GPU memory a server without a model has given back.  The device the start-up probe
    // found, else the one the models before ran on.
    const std::string hint = s.device_probe.is_object() ? s.device_probe.value("name", t.model.device) : t.model.device;
    std::string name;
    device_ok = nvml_device_stats(hint, &d, &name);
    if (device_ok) t.model.device = name;
  }
  t.started_at = s.started_at;  // the server's, not the served model's
  const double now = os::unix_seconds();
  const auto& m = t.model;

  ojson model = {{"id", served.sched ? ojson(served.name) : ojson(nullptr)}, {"loaded", t.loaded},
                 {"context", served.sched ? ojson(served.sched->max_ctx()) : ojson(nullptr)}};
  if (t.loaded) {
    model["device"] = m.device;
    model["backend"] = m.backend;
    model["drafter"] = m.drafter;
    model["draft_weights"] = m.draft_weights.empty() ? ojson(nullptr) : ojson(m.draft_weights);
    model["max_width"] = m.width;
    model["chat_format"] = m.chat_format;
    model["vision"] = m.vision;
    if (m.vision) {
      model["vision_device"] = m.vision_device;
      model["vision_quant"] = m.vision_quant;
      if (m.vision_max_tokens > 0) model["vision_max_tokens"] = m.vision_max_tokens;
    }
    model["max_sessions"] = m.max_sessions;
    model["full_context_sessions"] = m.full_context_sessions;
    model["memory"] = m.memory;
    model["load_s"] = m.load_s;
    model["loaded_at"] = t.loaded_at;  // the figures of "the last request" are of requests since
    model["degraded"] = ojson::array();
    if (m.ctx_limit != plan::CtxLimit::kNone) {  // memory cut the context under the one wanted
      const bool gpu = m.ctx_limit == plan::CtxLimit::kGpu;
      model["context_limit"] = {{"by", gpu ? "gpu" : "host"},
                                {"wanted", m.wanted_ctx},
                                {"short", m.ctx_short},
                                {"left", gpu ? m.sessions_room : m.host_budget},
                                {"need_more", m.ctx_need_more > 0 ? ojson(m.ctx_need_more) : ojson(nullptr)},
                                {"gpu_tokens", m.kv_gpu_tokens},
                                {"others", gpu ? ojson(m.held.others) : ojson(nullptr)},
                                {"closable", gpu && plan::closable(m.held)},
                                {"runtime", gpu && m.held.runtime_known ? ojson(m.held.runtime) : ojson(nullptr)}};
    }
  }
  const bool running = t.phase == TelemetrySnapshot::kPrefill || t.phase == TelemetrySnapshot::kDecode;
  ojson state = {{"phase", phase_name(t.phase)}, {"queued", t.queued}, {"running", t.running}};
  if (running) {
    state["label"] = t.label;
    if (!t.response_id.empty()) state["id"] = t.response_id;
    state["session"] = t.session;
    state["prompt_tokens"] = t.prompt_tokens;
    state["reused_tokens"] = known(t.reused_tokens);
    state["prefilled"] = t.prefilled;
    state["generated"] = t.generated;
    state["tokens_per_round"] = t.tokens_per_round;
    state["rounds"] = t.rounds;
    state["drafted"] = t.drafted;
    state["accepted"] = t.accepted;
    state["decode_tok_s"] = known(t.request_decode_tok_s);
    state["prefill_tok_s"] = known(t.request_prefill_tok_s);
    state["max_new_tokens"] = t.max_new_tokens;
    state["elapsed_s"] = t.elapsed_ms / 1000;
  }
  ojson sessions = ojson::array();
  for (const auto& sl : t.sessions)
    sessions.push_back({{"id", sl.id}, {"tokens", sl.tokens}, {"capacity", sl.capacity},
                        {"device_bytes", sl.device_bytes}, {"host_bytes", sl.host_bytes},
                        {"session_key", sl.session_key.empty() ? ojson(nullptr) : ojson(sl.session_key)}});
  ojson device = served.sched ? ojson(nullptr) : s.device_probe;  // no model: what the start-up probe found
  if (!served.sched && device.is_object()) {
    const int64_t fresh = s.probe_mem_used.load(std::memory_order_relaxed);  // -1: no reading (0 is one)
    if (fresh >= 0) device["mem_used"] = fresh;
  }
  if (device_ok) {
    device = {{"name", m.device},
              {"util", known(d.util)},
              {"mem_util", known(d.mem_util)},
              {"mem_used", d.mem_total ? ojson(d.mem_used) : ojson(nullptr)},
              {"mem_total", d.mem_total ? ojson(d.mem_total) : ojson(nullptr)},
              {"temp_c", known(d.temp_c)},
              {"power_w", known(d.power_w)},
              {"power_limit_w", known(d.power_limit_w)},
              {"sm_clock_mhz", known(d.sm_clock_mhz)},
              {"pcie_gen", known(d.pcie_gen)},
              {"pcie_width", known(d.pcie_width)},
              {"fan", known(d.fan)},
              {"mem_clock_mhz", known(d.mem_clock_mhz)},
              {"clock_limits", clock_limit_names(d.clock_limits)},
              {"process_host", d.process_host ? ojson(d.process_host) : ojson(nullptr)}};
    // The link's traffic each way, every process's (NVML's samples of the last second): null until the first are in,
    // and when the caller did not ask for it (?pcie=1): sampling runs a thread while someone reads it.
    PcieTraffic pcie;
    const bool pcie_ok = pcie_wanted && pcie_traffic(device["name"].get<std::string>(), &pcie);
    device["pcie_to_gpu_bytes_s"] = pcie_ok ? ojson(pcie.to_gpu) : ojson(nullptr);
    device["pcie_from_gpu_bytes_s"] = pcie_ok ? ojson(pcie.from_gpu) : ojson(nullptr);
  }
  if (d.bus_bill.present && device.is_object()) {
    const auto& bill = d.bus_bill;
    auto interval = [&](const flyx_bus_interval& v, uint64_t divisor) {
      auto bytes = [&](uint64_t n) -> ojson {
        if (!divisor || !bill.counters_valid) return nullptr;
        return double(n) / double(divisor);
      };
      return ojson{{"rx_bytes", bytes(v.rx_bytes)}, {"tx_bytes", bytes(v.tx_bytes)},
                   {"seconds", divisor ? ojson(v.seconds / double(divisor)) : ojson(nullptr)}};
    };
    constexpr const char* names[] = {"cold_experts", "hosted_copies", "exact_host_rows", "staging", "maintenance", "other"};
    ojson per_round = ojson::object(), estimated = ojson::object();
    for (int i = 0; i < FLYX_BUS_CLASSES; ++i) {
      if (i == FLYX_BUS_MAINTENANCE) continue;
      auto v = interval(bill.classes[i], bill.samples);
      v["observed_visits"] = bill.observed_visits[i];
      v["represented_visits"] = bill.represented_visits[i];
      v["observed"] = interval(bill.observed[i], 1);
      per_round[names[i]] = std::move(v);
      estimated[names[i]] = {{"rx_bytes", known(bill.estimated_rx_per_round[i])},
                             {"tx_bytes", known(bill.estimated_tx_per_round[i])}};
    }
    constexpr const char* paths[] = {"resident", "sm_mapped", "sm_mapped", "cpu"};
    device["bus_bill"] = {{"rounds", bill.rounds}, {"committed_tokens", bill.tokens}, {"sampled_rounds", bill.samples},
      {"decode", interval(bill.decode, 1)}, {"reference_rounds", bill.reference_rounds}, {"reference", interval(bill.reference, 1)}, {"per_sampled_round", per_round}, {"estimated_bytes_per_round", estimated},
      {"hosted_scan_payload_bytes", bill.hosted_scan_payload_bytes}, {"exact_scan_payload_bytes", bill.exact_scan_payload_bytes},
      {"copy_transitions", interval(bill.copy_transitions, 1)},
      {"copy_transitions_per_round", interval(bill.copy_transitions, bill.rounds)},
      {"reference_transitions", interval(bill.reference_transitions, 1)},
      {"maintenance", interval(bill.classes[FLYX_BUS_MAINTENANCE], 1)},
      {"maintenance_per_round", interval(bill.classes[FLYX_BUS_MAINTENANCE], bill.rounds)},
      {"overlapping_requests", bool(bill.shared_device)},
      {"hosted_copy_count", bill.hosted_copies}, {"max_scanned_prefix", bill.scanned_prefix},
      {"cpu_ms_per_token", bill.tokens && bill.process_cpu_seconds >= 0 ?
         ojson(1000 * bill.process_cpu_seconds / bill.tokens) : ojson(nullptr)},
      {"owner_paths", ojson::array({paths[std::min(bill.path, 3u)]})}, {"hybrid", bill.path == 2}, {"epoch", bill.epoch}};
  }
  const os::ProcessUsage pu = os::process_usage();
  const os::SystemMemory sm = os::system_memory();
  const os::DiskBytes disk = os::system_disk_bytes();
  ojson records = ojson::array();
  for (size_t i = 0; i < t.recent.size() && int(i) < recent; ++i) {
    const auto& r = t.recent[i];
    ojson j = {{"finished_at", r.finished_at},
               {"label", r.label},
               {"status", r.status},
               {"session", r.session},
               {"prompt_tokens", r.prompt_tokens},
               {"reused_tokens", r.reused_tokens},
               {"output_tokens", r.output_tokens},
               {"queue_ms", r.queue_ms},
               {"ttft_ms", known(r.ttft_ms)},
               {"prefill_ms", r.prefill_ms},
               {"decode_ms", r.decode_ms},
               {"decode_tok_s", apps::decode_rate(r.output_tokens, r.decode_ms)},
               {"tokens_per_round", r.tokens_per_round},
               {"drafted", r.drafted},
               {"accepted_drafts", r.accepted_drafts},
               {"tool_calls", r.tool_calls},
               {"grammar_fixes", r.grammar_fixes}};
    if (!r.response_id.empty()) j["id"] = r.response_id;
    if (r.images.images > 0) j["images"] = image_rows_json(r.images);
    if (!r.error.empty()) j["error"] = r.error;
    if (r.superseded) j["cancel_reason"] = "superseded";
    if (!r.session_key.empty()) {
      static const char* const kKeyed[] = {"", "own", "adopted", "other"};
      j["session_key"] = r.session_key;
      j["session_slot"] = kKeyed[int(r.keyed)];
    }
    j["plan"] = {{"epoch", r.plan_epoch},
                 {"experts", known(r.plan_experts)},
                 {"device_positions", known(r.plan_device_positions)},
                 {"prefill_rows", known(r.plan_prefill_rows)},
                 {"copies_host", known(r.plan_copies_host)},
                 {"note", r.plan_note.empty() ? ojson(nullptr) : ojson(r.plan_note)}};
    records.push_back(std::move(j));
  }
  const auto& tt = t.totals;
  const document::CacheStats docs = document::cache_stats();
  ojson device_reserve = nullptr;
  if (t.loaded) {
    device_reserve = m.device_reserve;
  } else if (device.is_object() && device.contains("mem_total") && device["mem_total"].is_number()) {
    device_reserve = plan::effective_device_reserve(device["mem_total"].get<uint64_t>(), os::gpu_memory_paged(),
                                                    s.base.vram_reserve, s.device_reserve_floor);
  }
  return {{"schema_version", 1},
          {"sampled_at", now},
          {"server", {{"name", "flyx-server"}, {"version", apps::kVersion}, {"pid", os::process_id()}, {"started_at", t.started_at},
                      {"uptime_s", now - t.started_at}, {"api_key_required", !s.cfg.api_key.empty()},
                      {"agent_launch", os::shell_window_supported() ? ojson(launch_agents()) : ojson::array()},
                      {"enable_thinking", thinking_default(s.cfg.chat_defaults)},
                      {"cors", {{"loopback", s.cfg.cors_loopback}, {"any", s.cfg.cors_any}, {"origins", s.cfg.cors_origins}}}}},
          {"model", model},
          {"plan", plan_json(served.sched.get())},
          {"sampling_defaults", served.sampling ? ojson(served.sampling->describe()) : ojson(nullptr)},
          {"state", state},
          {"rates", {{"decode_tok_s", t.decode_tok_s},
                     {"tokens_per_round", known(t.window_tokens_per_round)},
                     {"acceptance", known(t.window_acceptance)},
                     {"output_per_second", t.output_per_second},
                     {"prefill_per_second", t.prefill_per_second}, {"rounds_per_second", t.rounds_per_second},
                     {"drafted_per_second", t.drafted_per_second}, {"accepted_per_second", t.accepted_per_second}}},
          {"memory", {{"ledger_used", t.ledger_used}, {"ledger_budget", t.loaded ? ojson(m.ledger_budget) : ojson(nullptr)},
                      {"device_reserve", device_reserve},
                      {"runtime", t.loaded && m.held.runtime_known ? ojson(m.held.runtime) : ojson(nullptr)},
                      {"host_mapped", t.host_mapped},
                      {"sessions", sessions}}},
          {"device", device},
          {"plan_chooser", nullptr},
          {"process", {{"cpu_s", pu.cpu_seconds}, {"rss", pu.rss_bytes},
                       {"ram", process_ram(pu.rss_bytes, t.host_mapped, device_ok ? d.process_host : 0)}}},
          {"system", {{"ram_total", sm.total}, {"ram_available", sm.available}, {"cpus", os::cpu_count()},
                      {"cpu_s", os::system_cpu_seconds()},
                      {"disk_read_bytes", disk.known ? ojson(disk.read) : ojson(nullptr)},
                      {"disk_written_bytes", disk.known ? ojson(disk.written) : ojson(nullptr)}}},
          {"totals", {{"requests", tt.requests}, {"errors", tt.errors}, {"cancelled", tt.cancelled},
                      {"prompt_tokens", tt.prompt_tokens}, {"reused_tokens", tt.reused_tokens},
                      {"output_tokens", tt.output_tokens}, {"tool_calls", tt.tool_calls},
                      {"grammar_fixes", tt.grammar_fixes},
                      {"images", {{"count", tt.images}, {"capped", tt.images_capped}}},
                      {"session_keys", {{"requests", tt.keyed}, {"own", tt.keyed_own}, {"adopted", tt.keyed_adopted},
                                        {"other", tt.keyed_other}}},
                      {"documents", {{"read", docs.parsed}, {"cache_hits", docs.hits}, {"cached", docs.entries},
                                     {"cached_bytes", docs.bytes}}}}},
          {"recent", records},
          {"load", s.host->status()}};
}

}  // namespace

namespace {
// The page-locked memory the next load may pin on the GPU `hint` names (Windows: what DXGI's non-local segment lends,
// as the CUDA backend's pinned budget counts it, interfaces::pinned_left), with the served model's pins (of
// `served_host`, what it holds in host memory) given back as a switch does (plan_offload's held_pinned).  UINT64_MAX
// where no cap applies or none is read.
uint64_t page_locked_room(const std::string& hint, uint64_t served_host) {
  uint64_t budget = 0, usage = 0;
  if (!page_locked_memory(hint, &budget, &usage)) return UINT64_MAX;
  return interfaces::pinned_left(budget, usage - std::min(usage, served_host));
}
}  // namespace

plan::FitRoom fit_room(const Server& s) {
  plan::FitRoom room;
  room.ple_hot_bytes = s.base.ple_hot_bytes;
  const ModelHost::Served served = s.host->served();
  TelemetrySnapshot t;
  if (served.sched) {
    flyx_device_stats d{};
    bool device_ok = false;
    served.sched->telemetry(&t, &d, &device_ok);
  }
  if (const std::optional<SwitchRelease> r = switch_release(t)) {
    // Both rooms count the served model as gone, as a switch retires it before the next load opens: the ledger's
    // budget for the GPU, host memory with what it holds there now given back, under the profile its load measured.
    room.gpu = r->gpu_budget;
    room.host = plan::host_room_after_switch(os::host_memory(), r->host_held, s.base.host_reserved, s.base.ram_reserve,
                                             r->host_keep_profile);
    room.pinned = page_locked_room(r->device, r->host_held);
    return room;
  }
  // No model (none served, or a keep-alive unload released it): the host memory as a load reads it, its working set
  // sampled as Engine's constructor does.
  {
    const os::HostMemory mem = os::host_memory();
    plan::HostKeepProfile profile;
    profile.exec_working_set = plan::sample_exec_working_set(mem);
    room.host = plan::ResidencyFitter::ple_host_room(mem, s.base.host_reserved, s.base.ram_reserve, profile);
  }
  // No model: the device's free memory less the planner's reserve, from NVML alone as snapshot_json reads it.
  uint64_t total = 0, used = 0;
  bool used_known = false;
  std::string hint;
  if (s.device_probe.is_object()) {
    const auto mem_total = s.device_probe.find("mem_total");
    if (mem_total != s.device_probe.end() && mem_total->is_number_unsigned()) total = mem_total->get<uint64_t>();
    const int64_t fresh = s.probe_mem_used.load(std::memory_order_relaxed);
    if (fresh >= 0) used = uint64_t(fresh), used_known = true;
    const auto name = s.device_probe.find("name");
    if (name != s.device_probe.end() && name->is_string()) hint = name->get<std::string>();
  }
  room.pinned = page_locked_room(hint, 0);
  flyx_device_stats d{};
  if (nvml_device_stats(hint, &d) && d.mem_total) total = d.mem_total, used = d.mem_used, used_known = true;
  if (!total || !used_known) return room;  // gpu 0: unknown
  const uint64_t reserve =
      plan::effective_device_reserve(total, os::gpu_memory_paged(), s.base.vram_reserve, s.device_reserve_floor);
  const uint64_t taken = std::min(total, used + reserve);
  room.gpu = total - taken;
  return room;
}

void add_telemetry_routes(httplib::Server& http, Server* s) {
  http.Get("/v1/telemetry", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_auth(*s, q, r)) return;
    if (!require_access(*s, q, r, Access::kDashboardRead, "reading server telemetry")) return;
    const int recent = query_int(q, "recent", 20, 0, 100);
    const bool pcie = query_int(q, "pcie", 0, 0, 1) != 0;
    r.set_header("Cache-Control", "no-store");
    send_json(r, 200, snapshot_json(*s, recent, pcie));
  });
}

}  // namespace flyx::server
