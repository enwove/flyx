// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill-only intermediate activation readout endpoint: POST /v1/activations.
#include <cstdint>
#include <string>
#include <vector>

#include "apps/flyx-server/server.h"
#include "core/exec/activations.h"

namespace flyx::server {
namespace {

constexpr uint64_t kMaxJsonCaptureBytes = 32ULL << 20;  // 32 MiB float32 cap for JSON format

// Which sides of a projection to read (absent or null: both).
bool parse_sides(const ojson& of, ActivationHookSpec* hook, std::string* err) {
  const auto it = of.find("sides");
  hook->want_in = hook->want_out = true;
  if (it == of.end() || it->is_null()) return true;
  if (!it->is_array() || it->empty())
    return *err = "sides must be a non-empty array of 'input'/'in' and/or 'output'/'out'", false;
  hook->want_in = hook->want_out = false;
  for (const auto& v : *it) {
    if (!v.is_string()) return *err = "sides entries must be strings", false;
    const std::string s = v.get<std::string>();
    if (s == "input" || s == "in") hook->want_in = true;
    else if (s == "output" || s == "out") hook->want_out = true;
    else return *err = "unknown activation side '" + s + "' (expected 'input', 'in', 'output', or 'out')", false;
  }
  return true;
}

// One entry of `hooks`: {"layer", "proj", "sides"}.
bool parse_hook(const ojson& item, ActivationCaptureSpec* spec, std::string* err) {
  if (!item.is_object()) return *err = "each entry in hooks must be an object", false;
  ActivationHookSpec hook;
  if (!item.contains("layer") || !parse_int32_value(item["layer"], &hook.layer))
    return *err = "each hook requires an integer 'layer'", false;
  hook.proj = json_str(item, "proj");
  if (hook.proj.empty()) return *err = "each hook requires a non-empty string 'proj'", false;
  if (!parse_sides(item, &hook, err)) return false;
  spec->hooks.push_back(std::move(hook));
  return true;
}

// `layers` x `projections`: every one of the layers' projections that exists.
bool parse_hook_grid(const ojson& body, ActivationCaptureSpec* spec, std::string* err) {
  const ojson &layers = body["layers"], &projs = body["projections"];
  if (!layers.is_array() || layers.empty()) return *err = "layers must be a non-empty array", false;
  if (!projs.is_array() || projs.empty()) return *err = "projections must be a non-empty array", false;
  if (layers.size() > kMaxCaptureHooks / projs.size())
    return *err = "layers x projections exceeds maximum hook count of " + std::to_string(kMaxCaptureHooks), false;
  ActivationHookSpec hook;
  hook.skip_missing_on_layer = true;
  if (!parse_sides(body, &hook, err)) return false;
  for (const auto& l : layers) {
    if (!parse_int32_value(l, &hook.layer)) return *err = "layers entries must be integers", false;
    for (const auto& p : projs) {
      if (!p.is_string() || p.get<std::string>().empty())
        return *err = "projections entries must be non-empty strings", false;
      hook.proj = p.get<std::string>();
      spec->hooks.push_back(hook);
    }
  }
  return true;
}

bool parse_hooks(const ojson& body, ActivationCaptureSpec* spec, std::string* err) {
  const bool layers = json_has(body, "layers"), projs = json_has(body, "projections");
  if (!json_has(body, "hooks")) {
    if (layers && projs) return parse_hook_grid(body, spec, err);
    return *err = "specify either 'hooks' or both 'layers' and 'projections'", false;
  }
  if (layers || projs) return *err = "cannot combine 'hooks' with 'layers' or 'projections'", false;
  const ojson& hooks = body["hooks"];
  if (!hooks.is_array() || hooks.empty()) return *err = "hooks must be a non-empty array", false;
  if (hooks.size() > kMaxCaptureHooks)
    return *err = "hooks exceeds maximum count of " + std::to_string(kMaxCaptureHooks), false;
  for (const auto& item : hooks)
    if (!parse_hook(item, spec, err)) return false;
  return true;
}

bool parse_positions(const ojson& body, ActivationCaptureSpec* spec, std::string* err) {
  if (!json_has(body, "positions")) return true;
  const ojson& positions = body["positions"];
  if (!positions.is_array() || positions.empty())
    return *err = "positions must be a non-empty array of integers", false;
  if (positions.size() > kMaxCapturePositions)
    return *err = "positions exceeds maximum count of " + std::to_string(kMaxCapturePositions), false;
  for (const auto& v : positions) {
    int32_t pos = 0;
    if (!parse_int32_value(v, &pos)) return *err = "positions entries must be 32-bit integers", false;
    spec->positions.push_back(pos);
  }
  return true;
}

// "safetensors", the default, or "json".
bool parse_format(const ojson& body, std::string* format, std::string* err) {
  *format = "safetensors";
  if (!read_optional_string(body, "format", format, err)) return false;
  if (*format == "safetensors" || *format == "json") return true;
  return *err = "format must be 'safetensors' or 'json'", false;
}

ojson capture_json(const ActivationCapturePlan& plan, int prompt_tokens, int reused_tokens) {
  ojson tensors = ojson::object();
  for (const CapturedTensorView& v : plan.views())
    tensors[v.name] = {{"shape", ojson::array({v.rows, v.cols})},
                       {"data", std::vector<float>(v.data, v.data + v.count)}};
  return {{"prompt_tokens", prompt_tokens},
          {"reused_tokens", reused_tokens},
          {"positions", plan.positions},
          {"tensors", std::move(tensors)}};
}

void handle_activations(Server* s, const httplib::Request& req, httplib::Response& res) {
  const RequestLog::Arrival arrival;
  ojson body;
  if (!read_body(*s, req, res, &body)) return;

  Request in;
  ActivationCaptureSpec spec;
  const char* input_what = "prompt";
  std::string format, err;
  if (!parse_prefill_prompt(s, req, body, "activations", &in, &input_what, &err) || !parse_hooks(body, &spec, &err) ||
      !parse_positions(body, &spec, &err) || !parse_format(body, &format, &err))
    return send_openai_error(res, 400, err);
  spec.no_prefix_reuse = !in.prefix_reuse;
  in.capture = std::move(spec);

  AdmittedJob ad;
  Collected c;
  if (!run_openai_job(s, req, res, std::move(in), "activations", "act-", body, arrival, input_what, &ad, &c)) return;
  if (!c.result.capture)
    return send_openai_error(res, 500, "activation capture produced no result", "server_error");

  const ActivationCapturePlan& plan = *c.result.capture;
  const auto& usage = c.result.usage;
  res.set_header("X-Flyx-Prompt-Tokens", std::to_string(usage.prompt_tokens));
  res.set_header("X-Flyx-Reused-Tokens", std::to_string(usage.reused_tokens));
  if (format == "json") {
    const uint64_t payload_bytes = plan.total_bytes();
    if (payload_bytes > kMaxJsonCaptureBytes)
      return send_openai_error(
          res, 400,
          "activation capture payload (" + std::to_string(payload_bytes) + " bytes) exceeds the " +
              std::to_string(kMaxJsonCaptureBytes >> 20) + " MiB JSON limit; use format 'safetensors'");
    return send_json(res, 200, capture_json(plan, usage.prompt_tokens, usage.reused_tokens));
  }
  std::string payload;
  if (!plan.to_safetensors(usage.prompt_tokens, usage.reused_tokens, ad.served.name, ad.served.sched->lora_file(),
                           &payload, &err))
    return send_openai_error(res, 500, err, "server_error");
  res.status = 200;
  res.set_content(std::move(payload), "application/octet-stream");
}

}  // namespace

void add_activations_routes(httplib::Server& http, Server* s) {
  http.Post("/v1/activations",
            [s](const httplib::Request& q, httplib::Response& r) { handle_activations(s, q, r); });
}

}  // namespace flyx::server
