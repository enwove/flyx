// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include <type_traits>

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
  // Distinct prompt positions cannot evict the steady layout.
  r.work.rows = 4;
  for (int pos = 0; pos < 40; ++pos) {
    r.work.pos_begin = pos;
    CHECK(planner.plan(r).ok);
  }
  r.work.pos_begin = 0;
  r.work.rows = 1;
  CHECK(planner.plan(r).cache_hit);
  r.dense_cpu_fits.push_back({0, MiB, 1024., 256, true, false});
  CHECK(!planner.plan(r).cache_hit);
  CHECK(planner.plan(r).cache_hit);
  r.dense_cpu_fits.front().bit_exact = true;
  CHECK(!planner.plan(r).cache_hit);
  r.dense_cpu_fits.clear();
  r.work.rows = 16;
  r.state.max_pass_rows = 16;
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
  auto once = Planner{}.plan(r);
  CHECK(once.ok && estimates == int(once.manifest->steps.size()));
  r.estimate_step_work = {};
  r.work.rows = 0;
  CHECK(!planner.plan(r).ok);
  r.work.rows = 9;
  r.state.max_pass_rows = 3;
  r.state.allow_layer_by_layer = false;
  auto split = planner.plan(r);
  CHECK(split.ok && split.manifest_req.rows == 3);
  r.state.max_pass_rows = 9;
  auto together = planner.plan(r);
  CHECK(together.ok && together.manifest_req.rows == 9);
  r.state.budgets.device_bytes = 1;
  CHECK(!planner.plan(r).ok);
  r.bound_model = nullptr;
  CHECK(!planner.plan(r).ok);
}
// Adding an overload, including a cache-only overload, breaks this contract.
static_assert(std::is_same_v<decltype(&Planner::plan), Plan (Planner::*)(const PlanRequest&)>);

void row_pricing() {
  HardwareProbe hw = HardwareProbe::conservative_defaults();
  PlanRequest req;
  req.speeds = &hw;
  req.work.max_ctx = 4096;
  req.state.budgets = {64 * MiB, 64 * MiB, 128 * MiB};
  req.state.active_weights = std::make_shared<ActiveWeightLayout>();
  int builds = 0, estimates = 0;
  req.build_manifest = [&](const ManifestRequest& mr) {
    ++builds;
    ResourceManifest m;
    ResourceObject o;
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, 0};
    o.bytes = MiB;
    int id = m.add_object(o);
    auto& step = m.steps.emplace_back();
    step.physical_layer = 0;
    step.rows = mr.rows;
    step.uses.push_back({id, 0, MiB, Access::read});
    return m;
  };
  req.estimate_step_work = [&](const ResourceManifest&, int, int rows, int64_t) {
    ++estimates;
    StepWorkEstimate w;
    w.weight_read_bytes = MiB;
    w.compute_flops = double(rows) * 1e8;
    return w;
  };
  Formula formula{0.75, 0.15, 0.5};
  Planner planner(formula);
  auto one = planner.plan(req);
  CHECK(one.ok && one.passes.passes() == 1 && builds == 1 && estimates == 1);
  if (!one.ok) return;
  CHECK(!one.cached.expired() && one.solver_walks_evaluated > 0);
  auto hit = planner.plan(req);
  CHECK(hit.cache_hit && hit.solver_walks_evaluated == 0 && builds == 1 && estimates == 1);
  req.work.pos_begin = 17;
  auto next = planner.plan(req);
  CHECK(next.ok && next.cache_hit && next.passes.first().pos == 17 && next.passes.first().end() == 18);
  CHECK(builds == 1 && estimates == 1);
  req.work.kv_indexer.emplace();
  const auto key = req.work.layout_key();
  ++req.work.kv_indexer->select_denom;
  CHECK(req.work.layout_key() != key);
  req.work.kv_indexer.reset();
  req.work.pos_begin = 0;
  auto cost = price_rows(
      {one.manifest.get(), &one.walk_plan, &one.object_locations, req.estimate_step_work, nullptr, &hw}, 1, 1);
  CHECK(cost.ok && std::abs(cost.ms - one.exec_ms) < 1e-9);
  CHECK(std::abs(formula.total_ms(one.exec_ms, one.move_in_ms) - one.total_cost_ms) < 1e-9);
  // Checkpoint constraints can require a one-row pass. Its work and costs
  // are identical, but binding it must never reuse a different program.
  req.work.passes = PassInputs{0, 1};
  auto tail = planner.plan(req);
  CHECK(tail.ok && !tail.cache_hit && tail.manifest_req.phase != one.manifest_req.phase);
  CHECK(tail.exec_ms == one.exec_ms && tail.total_cost_ms == one.total_cost_ms);
  req.work.passes.reset();
  req.work.rows = 9;
  req.state.max_pass_rows = 4;
  req.state.allow_layer_by_layer = false;
  auto chunked = planner.plan(req);
  CHECK(chunked.ok && chunked.passes.passes() == 3);
  CHECK(std::abs(formula.total_ms(chunked.exec_ms + chunked.move_to_decode_ms, chunked.move_in_ms, 3) -
                 chunked.total_cost_ms) < 1e-9);
  PassSplit split;
  auto invalid = [&](PassInputs input) {
    return PassSplit::make(input, chunked.shape, {}, &split, nullptr) == SplitStatus::invalid;
  };
  PassInputs bad{0, 9};
  bad.base_chunk = -1;
  CHECK(invalid(bad));
  bad.base_chunk = 0;
  bad.explicit_chunk = -1;
  CHECK(invalid(bad));
  bad.explicit_chunk = 0;
  bad.cut_count = 2;
  bad.cuts = {5, 4};
  CHECK(invalid(bad));
  bad.cuts = {5, 9};
  CHECK(invalid(bad));
  PassInputs high{int64_t(INT_MAX) + 1, int64_t(INT_MAX) + 10};
  CHECK(PassSplit::make(high, chunked.shape, {}, &split, nullptr) == SplitStatus::ok);
  CHECK(split.passes() == 3);
  auto cursor = chunked.passes.start();
  RowPass pass;
  for (int n : {4, 4, 1}) CHECK(chunked.passes.next(&cursor, &pass) && pass.rows == n);
  CHECK(!chunked.passes.next(&cursor, &pass));
  planner.clear_cache();
  CHECK(one.cached.expired() && !planner.plan(req).cache_hit);
  req.work.rows = 1;
  req.work.round_width = 7;
  auto spec = planner.plan(req);
  CHECK(spec.ok && spec.shape.rows == 1 && spec.manifest_req.round_rows == 8);
  CHECK(spec.exec_ms > one.exec_ms);
}
// A slow migration can make the current mixed layout cheaper than
// either extreme, even if every weight would fit on the device.
void retain_live_weights() {
  HardwareProbe hw = HardwareProbe::conservative_defaults();
  hw.pcie_h2d_bytes_per_ms = MiB;
  hw.pcie_mapped_bytes_per_ms = 10 * MiB;
  hw.gpu_hbm_bytes_per_ms = 100 * MiB;
  auto active = std::make_shared<ActiveWeightLayout>();
  ResourceManifest m;
  for (int i = 0; i < 12; ++i) {
    ResourceObject o;
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, i};
    o.bytes = MiB;
    const int id = m.add_object(o);
    auto& step = m.steps.emplace_back();
    step.physical_layer = i;
    step.rows = 1;
    step.uses.push_back({id, 0, MiB, Access::read});
    if (i % 2 == 0) active->resident[object_key_of(m.objects[id])] = {MiB, false};
  }
  PlanRequest req;
  req.work.max_ctx = 2048;
  req.speeds = &hw;
  req.state.active_weights = active;
  req.state.budgets = {64 * MiB, 64 * MiB, 128 * MiB};
  req.build_manifest = [&](const ManifestRequest&) { return m; };
  const auto plan = Planner().plan(req);
  CHECK(plan.ok && plan.move_in_ms == 0 && plan.host_read_keys.size() == 6);
  if (plan.ok) {
    for (const auto& o : m.objects)
      CHECK(plan.resident_keys.contains(object_key_of(o)) == active->resident.contains(object_key_of(o)));
  }

  // Two fewer slots than the live layout. Keep the last (device-only)
  // weight, evict two dual copies and avoid uploading unrelated layers.
  const auto last = object_key_of(m.objects[10]);
  active->resident.at(last).single_copy = true;
  req.state.budgets.device_bytes = 4 * MiB;
  req.search.max_walks = 2;
  const auto smaller = Planner().plan(req);
  CHECK(smaller.ok && smaller.resident_keys.size() == 4);
  CHECK(smaller.resident_keys.contains(last) && smaller.move_in_ms == 0);
  for (auto key : smaller.resident_keys) CHECK(active->resident.contains(key));

  req.search = {};
  req.state.min_shape_rows = 32;
  req.state.allow_layer_by_layer = false;
  req.state.current_layers.resize(m.steps.size());
  req.work.rows = req.state.min_shape_rows;
  for (auto& step : m.steps) step.rows = req.work.rows;
  const auto wide = Planner().plan(req);
  CHECK(wide.ok && wide.walk_result.h2d_total && wide.host_read_keys.empty());

  // No streaming arena fits here. A mapped fallback must still be legal.
  req.state.budgets.device_bytes = MiB / 2;
  const auto tight = Planner().plan(req);
  CHECK(tight.ok && tight.host_read_keys.size() == m.objects.size());

  // Optional expert promotions must leave a group of slack for the gap
  // between the pass arena and the first surviving resident slot.
  ResourceManifest experts;
  active->resident.clear();
  active->known_classes_mask = ~0u;
  for (int layer = 0; layer < 12; ++layer) {
    ResourceObject obj;
    obj.kind = ObjectKind::expert_group;
    obj.owner = {OwnerKind::layer, layer};
    obj.expert_count = 1;
    obj.bytes = MiB;
    const int id = experts.add_object(obj);
    if (id == 0) active->resident[object_key_of(experts.objects[id])] = {MiB, false};
  }
  for (int pass = 0; pass < 4; ++pass)
    for (const auto& obj : experts.objects) {
      auto& step = experts.steps.emplace_back();
      step.physical_layer = obj.owner.index;
      step.rows = 2;
      step.uses.push_back({obj.id, 0, obj.bytes, Access::read});
    }
  hw.pcie_h2d_bytes_per_ms = 8 * MiB;
  req.state.budgets.device_bytes = 6 * MiB;
  req.state.held_granule_bytes = MiB;
  req.work.rows = 2;
  req.build_manifest = [&](const ManifestRequest&) { return experts; };
  auto padded = Planner().plan(req);
  CHECK(padded.ok && padded.resident_keys.size() == 5);
  CHECK(padded.resident_keys.contains(object_key_of(experts.objects.front())));
  req.state.budgets.device_bytes = 6 * MiB + MiB / 2;
  req.state.held_granule_bytes = 2 * MiB;
  const auto rounded = Planner().plan(req);
  CHECK(rounded.ok && rounded.resident_keys.size() == 4);
  active->resident.clear();
  const auto empty = Planner().plan(req);
  CHECK(empty.ok && empty.resident_keys.size() == 6);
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
  row_pricing();
  retain_live_weights();
  shared_capacity();
  return test::finish("tree_planner");
}
