// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include "core/interfaces/model.h"
#include "core/plan/formula/links.h"
#include "core/plan/planner/planner.h"
#include "models/common/model_tree_builder.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::interfaces;
using namespace flyx::plan;

namespace {
constexpr uint64_t MiB = 1ull << 20;
class LoopModel final : public Model {
 public:
  ModuleNode root;
  flyx_model_desc descriptor{};
  mutable int builds = 0;
  LoopModel() {
    root.id = 0;
    root.dims.hidden = 256;
    auto& loop = root.children.emplace_back();
    loop.kind = ModuleKind::loop;
    loop.iterations = 3;
    loop.id = 1;
    for (int l = 0; l < 2; l++) {
      auto& layer = loop.children.emplace_back();
      layer.kind = ModuleKind::layer;
      layer.id = 2 + l;
      layer.physical_layer = l;
      layer.dims.hidden = 256;
      auto& mlp = layer.children.emplace_back();
      mlp.id = 4 + l;
      mlp.physical_layer = l;
      mlp.kind = ModuleKind::mlp;
      auto& weight = mlp.weights.emplace_back();
      weight.name = "W" + std::to_string(l);
      weight.bytes = (l + 1) * MiB;
      weight.kind = ObjectKind::dense_weights;
    }
  }
  const ModuleNode* model_tree() const override { return &root; }
  GeneratedManifest generate_tree_manifest(const ManifestRequest& req, const ManifestGenOptions& opts) const override {
    ++builds;
    return models::common::generate_tree_manifest(root, req, opts);
  }
  const flyx_model_desc& desc() const override { return descriptor; }
  int drafters() const override { return 0; }
  const char* drafter_name(int) const override { return ""; }
  const char* drafter() const override { return ""; }
  std::vector<int> draft_widths(int) const override { return {}; }
  int block_drafts(int) const override { return 0; }
  int trained_ctx() const override { return 65536; }
  bool kv_fp8_by_default() const override { return true; }
  std::vector<flyx_node> prefill_program() const override { return {}; }
  std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
};
void rows_and_binding() {
  LoopModel model;
  auto tree = model.bind_session({});
  HardwareProbe hw = HardwareProbe::conservative_defaults();
  PlanRequest r;
  r.speeds = &hw;
  r.bound_model = &tree;
  r.state.budgets.device_bytes = 2ull << 30;
  r.state.budgets.pinned_bytes = 1ull << 30;
  r.state.budgets.ram_bytes = 2ull << 30;
  Planner planner;
  for (int rows : {1, 2, 4, 7, 8, 32, 128, 511, 512, 1024, 4096, 16384, 32768}) {
    r.work.rows = rows;
    auto p = planner.plan(r);
    check(p.ok, p.error);
    if (!p.ok) continue;
    CHECK(p.shape.rows == rows);
    CHECK(p.manifest_req.rows <= rows && p.manifest_req.rows > 0);
    CHECK(p.walk_result.valid);
    CHECK(p.held_peak_bytes <= r.state.budgets.device_bytes);
    CHECK(std::isfinite(p.total_cost_ms) && p.total_cost_ms >= 0);
    int visits = 0, weights = 0;
    for (const auto& s : p.manifest->steps)
      if (s.kind == StepKind::layer) ++visits;
    for (const auto& o : p.manifest->objects)
      if (o.kind == ObjectKind::dense_weights) ++weights;
    CHECK(visits >= 6 && visits % 6 == 0);
    CHECK(weights == 2);
    int calls = model.builds;
    auto cached = planner.plan(r);
    CHECK(cached.cache_hit && calls == model.builds);
    auto cold = Planner{}.plan(r);
    CHECK(cold.ok && cold.layout_hash == p.layout_hash);
    CHECK(cold.total_cost_ms == cached.total_cost_ms);
  }
  // The formula is shared by layout ranking and the reported plan score.
  r.work.rows = 16;
  r.state.max_prefill_rows = 16;
  auto base = Planner{}.plan(r);
  Formula calibrated;
  calibrated.graph_ms = 0.75;
  auto with_graph = Planner(calibrated).plan(r);
  CHECK(base.ok && with_graph.ok && std::abs(with_graph.total_cost_ms - base.total_cost_ms - 0.75) < 1e-9);
  int estimates = 0;
  r.estimate_step_work = [&](const ResourceManifest& m, int i, int, int64_t pos) {
    ++estimates;
    return estimate_manifest_step_work(m, i, pos);
  };
  r.work.required_rows = 16;
  auto once = Planner{}.plan(r);
  CHECK(once.ok && estimates == int(once.manifest->steps.size()));
  r.estimate_step_work = {};
  r.work.required_rows = 0;
  r.work.rows = 0;
  CHECK(!planner.plan(r).ok);
  r.work.rows = 9;
  r.state.max_prefill_rows = 3;
  r.state.allow_layer_by_layer = false;
  auto split = planner.plan(r);
  CHECK(split.ok && split.manifest_req.rows == 3);
  r.work.required_rows = 9;
  auto together = planner.plan(r);
  CHECK(together.ok && together.manifest_req.round_rows == 9);
  r.state.budgets.device_bytes = 1;
  CHECK(!planner.plan(r).ok);
  r.bound_model = nullptr;
  CHECK(!planner.plan(r).ok);
}
void shared_capacity() {
  using namespace formula;
  DeviceParams a, b;
  a.capacity_bytes = 20 * MiB;
  a.reserve_bytes = 4 * MiB;
  a.h2d_bps = 100e9;
  b = a;
  b.device_id = 1;
  b.h2d_bps = 10e9;
  HostParams host;
  host.host_ddr_bps = 40e9;
  host.pinned_bytes = 128 * MiB;
  auto hw = make_hetero_multi_gpu_topology({a, b}, host);
  CHECK(hw.usable_bytes(0) == 16 * MiB);
  CHECK(check_node_budgets(hw, {{0, 16 * MiB}, {1, 16 * MiB}}).fits);
  CHECK(!check_node_budgets(hw, {{0, 16 * MiB + 1}}).fits);
  auto x = hw.find_link(2, 0), y = hw.find_link(2, 1);
  CHECK(x && y);
  if (x && y) {
    auto rates = allocate_bandwidth(hw, {{x->id, 100e9}, {y->id, 10e9}});
    CHECK(rates[0] == 30e9 && rates[1] == 10e9);
  }
}
}  // namespace
int main() {
  rows_and_binding();
  shared_capacity();
  return test::finish("tree_planner");
}
