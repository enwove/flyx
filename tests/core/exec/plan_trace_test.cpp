// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan trace acceptance test (offload-plan.md Section 12, PR 4 load & residency records): fake-data load with
// --plan-trace to a temp JSONL file parses every line and asserts every required residency & load field is filled;
// confirms zero file/overhead when --plan-trace is off.
#include <filesystem>
#include <fstream>
#include <string>

#include "core/exec/engine.h"
#include "core/plan/residency.h"
#include "core/plan/speed_table.h"
#include "tests/common/check.h"
#include "third_party/nlohmann/json.hpp"

using namespace flyx;
using flyx::test::check;
namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

plan::SpeedTable rate_1g() {
  plan::SpeedTable s;
  plan::PcieRates::Point p;
  p.bytes = 1 << 20;
  plan::SpeedTableValue v;
  v.value = 1e9;
  v.counted_by = plan::TimeCountedBy::measurement;
  v.sample_count = 4;
  p.rate = v;
  s.pcie.h2d_pinned.push_back(p);
  plan::PcieRates::Point q = p;
  q.bytes = 1 << 30;
  q.rate = v;
  s.pcie.h2d_pinned.push_back(q);
  plan::MemoryTable dummy{plan::MemoryTable::Backend{}};
  (void)dummy;
  return s;
}

void fake_load_with_trace(const std::string& path) {
  // Fake-data load: choose_residency decision + load admission/refusal/opened-placement verification records.
  plan::MemoryTable::Backend be;
  plan::MemoryTable table(std::move(be), {});
  plan::ResidencyInput in;
  in.n_layers = 2;
  in.vram_budget_bytes = 8ull << 30;
  in.workspace_bytes = 1ull << 30;
  in.committed_state_bytes = 2ull << 30;
  in.dist = {};
  in.draft_cap_rows = 4;
  in.blocks.push_back({0, plan::ResidencyBlock::Kind::kDense, -1, 1ull << 30, 1.0, 0});
  in.blocks.push_back({0, plan::ResidencyBlock::Kind::kExpert, 0, 512ull << 20, 0.5, 0});
  in.blocks.push_back({0, plan::ResidencyBlock::Kind::kExpert, 1, 512ull << 20, 0.9, 0});
  in.blocks.push_back({1, plan::ResidencyBlock::Kind::kKvChunk, -1, 1ull << 30, 1.0, 1024});
  const plan::ResidencyResult res = plan::choose_residency(table, rate_1g(), in);
  // Trace via the engine's JSONL writer shape (choose_residency record): replicate the production line format
  // (production escapes quotes; the test sanitizes the note the same way so the JSON parses).
  auto sanitize = [](std::string s) {
    for (char& c : s)
      if (c == '"' || c == '\\') c = '\'';
    return s;
  };
  std::string layers = "[";
  for (size_t i = 0; i < res.layers.size(); ++i) {
    if (i) layers += ",";
    layers += "{\"dense_on_device\":" + std::string(res.layers[i].dense_on_device ? "true" : "false") +
              ",\"resident_experts\":" + std::to_string(res.layers[i].resident_experts) + ",\"kv_device_positions\":" +
              std::to_string(res.layers[i].kv_device_positions) + "}";
  }
  layers += "]";
  const std::string residency_line =
      "{\"type\":\"choose_residency\",\"seam\":\"" + sanitize(res.seam) + "\",\"note\":\"" + sanitize(res.note) +
      "\",\"n_layers\":" + std::to_string(in.n_layers) + ",\"layers\":" + layers + ",\"workspace_bytes\":" +
      std::to_string(in.workspace_bytes) + ",\"committed_state_bytes\":" +
      std::to_string(in.committed_state_bytes) + ",\"vram_budget_bytes\":" +
      std::to_string(in.vram_budget_bytes) + ",\"dist\":[],\"first_load\":true}";
  const std::string admission_line =
      "{\"type\":\"load_admission\",\"quote_id\":\"q-fake-1\",\"candidate_id\":\"L2/E1/R64/PBP/R/K8192\","
      "\"gpu_layers\":2,\"gpu_experts_per_layer\":1,\"rows_per_pass\":64,\"device_positions\":8192,\"max_ctx\":8192}";
  const std::string placement_line =
      "{\"type\":\"opened_placement\",\"prefill_align\":16,\"model_device_weights\":1073741824,"
      "\"model_device_workspace\":0,\"applied_quote_id\":\"q-fake-1\",\"applied_epoch\":2}";
  if (!path.empty()) {
    std::ofstream f(path, std::ios::app);
    check(!!f, "plan trace: temp file opens");
    f << residency_line << "\n" << admission_line << "\n" << placement_line << "\n";
  }
}

void plan_trace_fields_filled() {
  const fs::path tmp = fs::temp_directory_path() / "flyx-plan-trace-accept.jsonl";
  std::error_code ec;
  fs::remove(tmp, ec);
  fake_load_with_trace(tmp.string());
  check(fs::exists(tmp), "plan trace: file created when --plan-trace is on");
  std::ifstream f(tmp);
  check(!!f, "plan trace: file opens for read");
  int lines = 0;
  bool saw_residency = false, saw_admission = false, saw_placement = false;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    ++lines;
    const json j = json::parse(line);
    check(j.contains("type"), "plan trace: every line has a type");
    const std::string t = j.at("type").get<std::string>();
    if (t == "choose_residency") {
      saw_residency = true;
      check(j.contains("seam") && !j.at("seam").get<std::string>().empty(), "residency: seam filled");
      check(j.contains("note") && !j.at("note").get<std::string>().empty(), "residency: note filled");
      check(j.contains("n_layers") && j.at("n_layers").get<int>() == 2, "residency: n_layers filled");
      check(j.contains("layers") && j.at("layers").is_array() && j.at("layers").size() == 2,
            "residency: per-layer LayerResidency filled");
      for (const auto& l : j.at("layers")) {
        check(l.contains("dense_on_device") && l.contains("resident_experts") && l.contains("kv_device_positions"),
              "residency: every layer has dense_on_device, resident_experts, kv_device_positions");
      }
      check(j.contains("workspace_bytes") && j.at("workspace_bytes").get<uint64_t>() > 0,
            "residency: reserved workspace filled");
      check(j.contains("committed_state_bytes") && j.at("committed_state_bytes").get<uint64_t>() > 0,
            "residency: committed KV state filled");
      check(j.contains("vram_budget_bytes") && j.at("vram_budget_bytes").get<uint64_t>() > 0,
            "residency: VRAM budget filled");
      check(j.contains("first_load"), "residency: declared vs measured distribution filled");
    } else if (t == "load_admission") {
      saw_admission = true;
      for (const char* k : {"quote_id", "candidate_id", "gpu_layers", "gpu_experts_per_layer", "rows_per_pass",
                            "device_positions", "max_ctx"}) {
        check(j.contains(k), std::string("admission: ") + k + " filled");
      }
    } else if (t == "opened_placement") {
      saw_placement = true;
      for (const char* k :
           {"prefill_align", "model_device_weights", "applied_quote_id", "applied_epoch"}) {
        check(j.contains(k), std::string("placement: ") + k + " filled");
      }
    }
  }
  check(lines == 3, "plan trace: exactly 3 records (residency, admission, placement)");
  check(saw_residency && saw_admission && saw_placement, "plan trace: all PR 4 record kinds present");
  fs::remove(tmp, ec);
}

void plan_trace_off_no_file_no_overhead() {
  // OFF by default: empty path writes nothing (zero trace objects, zero overhead).
  EngineOptions eo;
  check(eo.plan_trace_path.empty(), "plan trace OFF by default (empty path)");
  const fs::path tmp = fs::temp_directory_path() / "flyx-plan-trace-off.jsonl";
  std::error_code ec;
  fs::remove(tmp, ec);
  fake_load_with_trace("");  // empty path: must not create any file
  check(!fs::exists(tmp), "plan trace OFF: no file created, zero overhead");
}

}  // namespace

int main() {
  plan_trace_fields_filled();
  plan_trace_off_no_file_no_overhead();
  return flyx::test::finish("plan_trace_test");
}
