// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill-only intermediate activation readout endpoint: POST /v1/activations.
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "apps/flyx-server/server.h"
#include "core/exec/activations.h"
#include "core/modelfile/safetensors_write.h"

namespace flyx::server {
namespace {

constexpr uint64_t kMaxJsonCaptureBytes = 32ULL << 20;  // 32 MiB float32 cap for JSON format

bool parse_sides(const ojson& v, bool* want_in, bool* want_out, std::string* err) {
  if (!v.is_array() || v.empty()) {
    *err = "sides must be a non-empty array of 'input'/'in' and/or 'output'/'out'";
    return false;
  }
  *want_in = false;
  *want_out = false;
  for (const auto& elem : v) {
    if (!elem.is_string()) {
      *err = "sides entries must be strings";
      return false;
    }
    const std::string s = elem.get<std::string>();
    if (s == "input" || s == "in") *want_in = true;
    else if (s == "output" || s == "out") *want_out = true;
    else {
      *err = "unknown activation side '" + s + "' (expected 'input', 'in', 'output', or 'out')";
      return false;
    }
  }
  return true;
}

void handle_activations(Server* s, const httplib::Request& req, httplib::Response& res) {
  const RequestLog::Arrival arrival;
  if (!require_auth(*s, req, res)) return;
  ojson body;
  if (!parse_json_object(req, res, &body)) return;

  Request in;
  const char* input_what = "prompt";
  std::string err;
  if (!parse_prefill_prompt(s, req, body, "activations", &in, &input_what, &err)) {
    return send_openai_error(res, 400, err);
  }

  const bool has_hooks = json_has(body, "hooks");
  const bool has_layers = json_has(body, "layers");
  const bool has_projections = json_has(body, "projections");
  if (has_hooks && (has_layers || has_projections)) {
    return send_openai_error(res, 400, "cannot combine 'hooks' with 'layers' or 'projections'");
  }
  if (!has_hooks && !(has_layers && has_projections)) {
    return send_openai_error(res, 400, "specify either 'hooks' or both 'layers' and 'projections'");
  }

  ActivationCaptureSpec spec;
  if (has_hooks) {
    const ojson& arr = body["hooks"];
    if (!arr.is_array() || arr.empty()) {
      return send_openai_error(res, 400, "hooks must be a non-empty array");
    }
    if (arr.size() > kMaxCaptureHooks) {
      return send_openai_error(res, 400, "hooks exceeds maximum count of " + std::to_string(kMaxCaptureHooks));
    }
    spec.hooks.reserve(arr.size());
    for (const auto& item : arr) {
      if (!item.is_object()) return send_openai_error(res, 400, "each entry in hooks must be an object");
      int32_t layer = 0;
      if (!item.contains("layer") || !parse_int32_value(item["layer"], &layer)) {
        return send_openai_error(res, 400, "each hook requires an integer 'layer'");
      }
      if (!item.contains("proj") || !item["proj"].is_string() || item["proj"].get<std::string>().empty()) {
        return send_openai_error(res, 400, "each hook requires a non-empty string 'proj'");
      }
      bool want_in = true, want_out = true;
      if (const auto sit = item.find("sides"); sit != item.end() && !sit->is_null()) {
        if (!parse_sides(*sit, &want_in, &want_out, &err)) return send_openai_error(res, 400, err);
      }
      spec.hooks.push_back({layer, item["proj"].get<std::string>(), want_in, want_out, false});
    }
  } else {
    const ojson& larr = body["layers"];
    const ojson& parr = body["projections"];
    if (!larr.is_array() || larr.empty()) return send_openai_error(res, 400, "layers must be a non-empty array");
    if (!parr.is_array() || parr.empty()) return send_openai_error(res, 400, "projections must be a non-empty array");
    if (larr.size() > kMaxCaptureHooks || parr.size() > kMaxCaptureHooks || larr.size() > kMaxCaptureHooks / parr.size()) {
      return send_openai_error(res, 400,
                               "layers x projections exceeds maximum hook count of " +
                                   std::to_string(kMaxCaptureHooks));
    }
    bool want_in = true, want_out = true;
    if (json_has(body, "sides")) {
      if (!parse_sides(body["sides"], &want_in, &want_out, &err)) return send_openai_error(res, 400, err);
    }
    std::vector<int32_t> layers;
    layers.reserve(larr.size());
    for (const auto& lv : larr) {
      int32_t layer = 0;
      if (!parse_int32_value(lv, &layer)) return send_openai_error(res, 400, "layers entries must be integers");
      layers.push_back(layer);
    }
    std::vector<std::string> projs;
    projs.reserve(parr.size());
    for (const auto& pv : parr) {
      if (!pv.is_string() || pv.get<std::string>().empty()) {
        return send_openai_error(res, 400, "projections entries must be non-empty strings");
      }
      projs.push_back(pv.get<std::string>());
    }
    spec.hooks.reserve(layers.size() * projs.size());
    for (int32_t layer : layers) {
      for (const std::string& proj : projs) {
        spec.hooks.push_back({layer, proj, want_in, want_out, true});
      }
    }
  }

  if (json_has(body, "positions")) {
    const ojson& parr = body["positions"];
    if (!parr.is_array() || parr.empty()) {
      return send_openai_error(res, 400, "positions must be a non-empty array of integers");
    }
    if (parr.size() > kMaxCapturePositions) {
      return send_openai_error(res, 400, "positions exceeds maximum count of " + std::to_string(kMaxCapturePositions));
    }
    spec.positions.reserve(parr.size());
    for (const auto& pv : parr) {
      int32_t pos = 0;
      if (!parse_int32_value(pv, &pos)) return send_openai_error(res, 400, "positions entries must be 32-bit integers");
      spec.positions.push_back(pos);
    }
  }

  spec.no_prefix_reuse = !in.prefix_reuse;

  std::string format = "safetensors";
  if (!read_optional_string(body, "format", &format, &err)) {
    return send_openai_error(res, 400, err);
  }
  if (format != "safetensors" && format != "json") {
    return send_openai_error(res, 400, "format must be 'safetensors' or 'json'");
  }

  in.capture = std::move(spec);

  AdmittedJob ad;
  Collected c;
  if (!run_openai_job(s, req, res, std::move(in), "activations", "act-", body, arrival, input_what, &ad, &c)) return;
  if (!c.result.capture) {
    return send_openai_error(res, 500, "activation capture produced no result", "server_error");
  }

  const ActivationCapturePlan& plan = *c.result.capture;
  const int32_t prompt_tokens = c.result.usage.prompt_tokens;
  const int32_t reused_tokens = c.result.usage.reused_tokens;
  const std::vector<CapturedTensorView> views = plan.views();
  res.set_header("X-Flyx-Prompt-Tokens", std::to_string(prompt_tokens));
  res.set_header("X-Flyx-Reused-Tokens", std::to_string(reused_tokens));

  if (format == "json") {
    const uint64_t payload_bytes = plan.total_bytes();
    if (payload_bytes > kMaxJsonCaptureBytes) {
      return send_openai_error(
          res, 400,
          "activation capture payload (" + std::to_string(payload_bytes) + " bytes) exceeds the " +
              std::to_string(kMaxJsonCaptureBytes >> 20) + " MiB JSON limit; use format 'safetensors'");
    }
    ojson tensors = ojson::object();
    for (const CapturedTensorView& v : views) {
      ojson data = ojson::array();
      for (size_t i = 0; i < v.count; ++i) data.push_back(v.data[i]);
      tensors[v.name] = {{"shape", ojson::array({v.rows, v.cols})}, {"data", std::move(data)}};
    }
    ojson out = {{"prompt_tokens", prompt_tokens},
                 {"reused_tokens", reused_tokens},
                 {"positions", plan.positions},
                 {"tensors", std::move(tensors)}};
    return send_json(res, 200, out);
  }

  std::vector<modelfile::SafetensorsF32Tensor> st_tensors;
  st_tensors.reserve(views.size());
  for (const CapturedTensorView& v : views) {
    st_tensors.push_back({v.name, {v.rows, v.cols}, v.data, v.count});
  }
  std::map<std::string, std::string> meta;
  meta["prompt_tokens"] = std::to_string(prompt_tokens);
  meta["reused_tokens"] = std::to_string(reused_tokens);
  meta["positions"] = ojson(plan.positions).dump();
  meta["model"] = ad.served.name;
  meta["lora"] = ad.served.sched->lora_file();
  std::string payload;
  std::string serr;
  if (!modelfile::serialize_safetensors_f32(st_tensors, meta, &payload, &serr)) {
    return send_openai_error(res, 500, serr.empty() ? "failed to serialize safetensors payload" : serr, "server_error");
  }
  res.status = 200;
  res.set_content(std::move(payload), "application/octet-stream");
}

}  // namespace

void add_activations_routes(httplib::Server& http, Server* s) {
  http.Post("/v1/activations",
            [s](const httplib::Request& q, httplib::Response& r) { handle_activations(s, q, r); });
}

}  // namespace flyx::server
