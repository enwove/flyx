// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The manifests a unified load reserves and publishes from (core/exec/load_manifests.h, Engine::
// reserve_load_resource_vas and Engine::publish_load_resource_manifest):
//   * tree route: an empty or refused prefill or decode fails with the model's reason (a drafter's wide round is not
//     replaced by one row);
//   * tree route: a refused layer-by-layer shape is optional (no error, nothing absorbed from it);
//   * a model without a tree that states nothing publishes nothing, without an error, as before;
//   * a tree stating only the one-row round of a request without a drafter gets that round as its decode;
//   * a tree stating the wide round keeps it (capacity rows, with and without a drafter): nothing shrinks;
//   * the backend prefill workspace minimum (exec::apply_prefill_workspace_minimums) over a CPU mock:
//     64/65/74/8192-row steps, a zero floor leaving the manifest untouched, an atomic refusal, one quote per
//     unique width, carry preserved under the raise, layer-by-layer enclosing rows (a narrow tail chunk's
//     own), a real walk whose budget one byte short refuses, and a carry+largest-op byte-ceiling overflow
//     refused atomically (never a wrapped workspace total);
//   * a refused shape publishes only its refusal (exec::refused_manifest: no objects, steps or visits).
// CPU only.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <unordered_map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/exec/load_expert_placement.h"
#include "core/exec/load_manifests.h"
#include "core/exec/load_weight_view.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/resource_walk.h"
#include "flyx/backend_abi.h"
#include "models/common/model_tree_builder.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::Access;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceStep;
using interfaces::StepKind;
using interfaces::StepUse;
using interfaces::WeightBlock;
using interfaces::WorkspaceOp;

namespace {

constexpr int kHidden = 256;
constexpr int kCapacityRows = FLYX_MAX_WIDE_ROWS;

std::vector<interfaces::WorkspaceOp> no_ws(int, bool) { return {}; }

WeightBlock weight(const std::string& name, ObjectKind kind, uint64_t bytes) {
  WeightBlock wb;
  wb.name = name;
  wb.kind = kind;
  wb.bytes = bytes;
  return wb;
}

// embed, two layers (full attention + MLP), head and a drafter: the shared generator's decoder shape.
ModuleNode build_tree() {
  models::common::ModelTreeBuilder tb;
  ModuleNode root = tb.make_node("load_manifests_synth", ModuleKind::model);
  root.dims.hidden = kHidden;
  root.children.push_back(tb.make_embed(kHidden, 1024, 1ull << 20, FLYX_DT_GGML_Q8_0, no_ws));
  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  body.dims.hidden = kHidden;
  for (int p = 0; p < 2; ++p) {
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);
    layer.dims.hidden = kHidden;
    ModuleNode a = tb.make_node(lp + ".attn", ModuleKind::attention, p);
    a.dims.hidden = kHidden;
    a.dims.n_heads = 4;
    a.dims.n_kv = 2;
    a.dims.head_dim = 64;
    a.weights.push_back(weight(lp + " attn dense", ObjectKind::dense_weights, 2ull << 20));
    interfaces::KvCache kv{};
    kv.n_kv = 2;
    kv.head_dim = 64;
    models::common::ModelTreeBuilder::add_kv_states(a, kv, /*attach_rebuildable_draft_2bit=*/false);
    a.scratch_fn = no_ws;
    layer.children.push_back(std::move(a));
    ModuleNode mlp = tb.make_node(lp + ".mlp", ModuleKind::mlp, p);
    mlp.dims.hidden = kHidden;
    mlp.dims.inter = 512;
    mlp.weights.push_back(weight(lp + " mlp dense", ObjectKind::dense_weights, 3ull << 20));
    mlp.scratch_fn = no_ws;
    layer.children.push_back(std::move(mlp));
    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));
  root.children.push_back(tb.make_head(kHidden, 1024, 1ull << 20, /*tied=*/false, 0, true, FLYX_DT_GGML_Q8_0, no_ws));
  ModuleNode dr = tb.make_node("drafter", ModuleKind::drafter);
  dr.dims.hidden = kHidden;
  dr.dims.n_heads = 4;
  dr.dims.n_kv = 2;
  dr.dims.head_dim = 64;
  dr.dims.inter = 512;
  dr.dims.top_k = 4;
  dr.dims.shared_inter = 1024;
  dr.weights.push_back(weight("drafter", ObjectKind::drafter_weights, 1ull << 20));
  root.children.push_back(std::move(dr));
  return root;
}

ManifestRequest primary_request(int rows, bool speculation) {
  ManifestRequest r;
  r.phase = ManifestPhase::prefill;
  r.order = ManifestOrder::pass_by_pass;
  r.rows = rows;
  r.pass_rows = rows;
  r.context = rows;
  r.speculation = speculation;
  r.kv_fp8 = false;
  return r;
}

void test_load_weight_view() {
  auto tree = build_tree();
  auto& body = tree.children[1];
  body.kind = ModuleKind::loop;
  body.iterations = 2;
  auto& mixer = body.children[0].children[0];
  mixer.dims.qsa_group = 4;
  mixer.dims.qsa_keep = 3;
  auto& moe = body.children[0].children[1];
  moe.kind = ModuleKind::moe;
  moe.dims.n_experts = 3;
  moe.dims.top_k = 2;
  models::common::ModelTreeBuilder builder;
  builder.add_packed_experts(moe, 0, "L0", 3, 2, 100, FLYX_DT_GGML_Q8_0);
  auto& local = std::get<interfaces::KvCache>(body.children[1].children[0].states.front().data);
  local.allow_fp8 = false;
  local.window = 32;

  std::vector<exec::LoadLayerMeta> layers;
  std::vector<plan::MemoryEntry> cells;
  int widest = -1;
  std::string why;
  constexpr auto loc = plan::MemoryLocation::pinned_ram;
  ManifestRequest req;
  req.kv_fp8 = true;
  req.speculation = true;
  req.expert_group = 8;
  interfaces::ManifestGenOptions options;
  options.target_weights_only = true;
  const auto weights = models::common::generate_tree_manifest(tree, req, options);
  const bool ok = exec::project_load_weights(weights, loc, layers, widest, cells, &why);
  check(ok, "weight view accepts the target tree: " + why);
  check(widest == 3 && layers.size() == 4 && cells.size() == 10, "two visits per layer, no embed/head/drafter");
  if (!ok || layers.size() != 4 || cells.size() != 10) return;
  const auto m = models::common::generate_tree_manifest(tree, primary_request(8, false)).manifest;
  check(m.refusal.empty(), "weight view reference manifest: " + m.refusal);
  uint64_t dense[2]{}, experts[2]{};
  for (const auto& o : m.objects) {
    if (o.owner.kind != OwnerKind::layer || o.owner.index < 0 || o.owner.index >= 2) continue;
    if (o.kind == ObjectKind::dense_weights) dense[o.owner.index] += o.bytes;
    if (o.kind == ObjectKind::expert_group) experts[o.owner.index] += o.bytes;
  }
  check(experts[0] == 100 && experts[1] == 0 && dense[0] == (5ull << 20) && dense[1] == dense[0],
        "manifest owns the physical weights once");
  for (int v = 0; v < 4; ++v) {
    const auto& layer = layers[v];
    const bool routed = v % 2 == 0;
    check(layer.has_kv && layer.kv_bytes_per_pos == (routed ? 272 : 512) && layer.kv_window == (routed ? 0 : 32) &&
              layer.kv_token_budget == (routed ? 12 : 0), "per-cache precision, window and native group budget");
    check(layer.expert_owner == (routed ? 0 : -1) && layer.per_expert_bytes == (routed ? 34 : 0) &&
              layer.n_experts == (routed ? 3 : 0), "repeated visits share the first expert table");
    uint64_t d = 0, e = 0;
    for (const auto& cell : cells) {
      if (cell.layer != v) continue;
      check(cell.location == loc && cell.drafter_id < 0, "target cells start at the requested location");
      if (cell.kind == plan::MemoryEntry::Kind::whole_layer) {
        d += cell.bytes;
      } else {
        check(cell.kind == plan::MemoryEntry::Kind::moe_expert && cell.bytes == (cell.expert ? 33 : 34),
              "packed remainder preserved per expert");
        e += cell.bytes;
      }
    }
    check(d == dense[v % 2] && e == experts[v % 2] && d == layer.dense_bytes, "visit matches its physical objects");
  }
  check(weights.manifest.steps.empty() && weights.manifest.objects.size() == 7 &&
            weights.provenance.size() == weights.manifest.objects.size(),
        "unbound physical objects only, no session or drafter state");
  moe.children[1].expert_index = 2;
  widest = -1;
  req.kv_fp8 = false;
  const auto bad = models::common::generate_tree_manifest(tree, req, options);
  check(!exec::project_load_weights(bad, loc, layers, widest, cells, &why) && !why.empty() &&
            widest == -1 && layers.size() == 4 && layers[0].kv_bytes_per_pos == 272 && cells.size() == 10,
        "unordered leaf refuses without replacing the prior view");
}

ResourceManifest refused(const std::string& why) {
  ResourceManifest m;
  m.refusal = why;
  return m;
}

// Every request a build was asked, in order.
struct Recorder {
  std::vector<ManifestRequest> asked;
  int decode_rounds_of(int rows) const {
    return int(std::count_if(asked.begin(), asked.end(), [&](const ManifestRequest& r) {
      return r.phase == ManifestPhase::decode && r.round_rows == rows;
    }));
  }
  int decodes() const {
    return int(std::count_if(asked.begin(), asked.end(),
                             [](const ManifestRequest& r) { return r.phase == ManifestPhase::decode; }));
  }
};

bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// The most rows any step of the manifest runs.
int most_step_rows(const ResourceManifest& m) {
  int most = 0;
  for (const auto& st : m.steps) most = std::max(most, st.rows);
  return most;
}

uint64_t total_object_bytes(const ResourceManifest& m) {
  uint64_t total = 0;
  for (const auto& o : m.objects) total += o.bytes;
  return total;
}

void test_tree_prefill_refused_or_empty(const ModuleNode& tree) {
  for (const bool empty : {false, true}) {
    const std::string tag = empty ? "tree, empty prefill" : "tree, refused prefill";
    Recorder rec;
    const exec::LoadManifests lm = exec::build_load_manifests(
        primary_request(4096, false), /*tree_route=*/true, 0, kCapacityRows, [&](const ManifestRequest& r) {
          rec.asked.push_back(r);
          if (r.phase == ManifestPhase::prefill) return empty ? ResourceManifest{} : refused("prefill: model says no");
          return models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr).manifest;
        });
    check(!lm.error.empty(), tag + ": the load fails");
    check(!lm.stated, tag + ": nothing is stated to reserve or publish");
    check(contains(lm.error, "prefill manifest (4096 rows)"), tag + ": the error names the prefill shape");
    check(contains(lm.error, empty ? "states no objects" : "prefill: model says no"),
          tag + ": the error carries the model's reason");
    check(rec.asked.size() == 1, tag + ": no other shape is asked after the required prefill fails");
  }
}

void test_tree_decode_refused(const ModuleNode& tree) {
  // No drafter: the wide round and the one-row round both refused (or empty): both reasons, the load fails.
  for (const bool empty : {false, true}) {
    const std::string tag = empty ? "tree, empty decode" : "tree, refused decode";
    Recorder rec;
    const exec::LoadManifests lm = exec::build_load_manifests(
        primary_request(4096, false), true, 0, kCapacityRows, [&](const ManifestRequest& r) {
          rec.asked.push_back(r);
          if (r.phase == ManifestPhase::decode) {
            return empty ? ResourceManifest{} : refused("decode of " + std::to_string(r.round_rows) + " refused");
          }
          return models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr).manifest;
        });
    check(!lm.error.empty(), tag + ": the load fails");
    check(lm.decode.objects.empty() && lm.decode.steps.empty(), tag + ": no decode manifest is left to absorb");
    check(rec.decode_rounds_of(kCapacityRows) == 1 && rec.decode_rounds_of(1) == 1,
          tag + ": the capacity round, then the one-row round of a request without a drafter, are asked");
    if (!empty) {
      check(contains(lm.error, "decode of " + std::to_string(kCapacityRows) + " refused") &&
                contains(lm.error, "decode of 1 refused"),
            tag + ": the error carries both of the model's reasons");
    } else {
      check(contains(lm.error, "a round of " + std::to_string(kCapacityRows) + " rows") &&
                contains(lm.error, "a round of 1 row"),
            tag + ": the error names both rounds");
    }
  }
  // A drafter: its rounds are wide; a refused wide round is not replaced by one row.
  Recorder rec;
  const exec::LoadManifests lm = exec::build_load_manifests(
      primary_request(4096, true), true, 0, kCapacityRows, [&](const ManifestRequest& r) {
        rec.asked.push_back(r);
        if (r.phase == ManifestPhase::decode) return refused("speculation: no drafter is declared");
        return models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr).manifest;
      });
  check(contains(lm.error, "speculation: no drafter is declared"), "tree, drafter, refused decode: the load fails");
  check(rec.decodes() == 1 && rec.decode_rounds_of(1) == 0,
        "tree, drafter, refused decode: no one-row round is asked in its place");
}

void test_optional_layer_by_layer_refused(const ModuleNode& tree) {
  Recorder rec;
  const exec::LoadManifests lm = exec::build_load_manifests(
      primary_request(16384, false), true, /*lbl_sub_rows=*/8192, kCapacityRows, [&](const ManifestRequest& r) {
        rec.asked.push_back(r);
        if (r.order == ManifestOrder::layer_by_layer) return refused("layer_by_layer order is not enabled");
        return models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr).manifest;
      });
  check(lm.error.empty(), "optional layer-by-layer refused: the load goes on");
  check(lm.stated, "optional layer-by-layer refused: the prefill is stated");
  check(lm.lbl.objects.empty() && lm.lbl.steps.empty(), "optional layer-by-layer refused: nothing absorbed from it");
  check(lm.lbl_refusal == "layer_by_layer order is not enabled", "optional layer-by-layer refused: its reason kept");
  check(exec::manifest_stated(lm.decode) && lm.decode_round_rows == kCapacityRows,
        "optional layer-by-layer refused: the wide decode round is still taken");
  // Stated where the model takes it.
  const exec::LoadManifests ok = exec::build_load_manifests(
      primary_request(16384, false), true, 8192, kCapacityRows, [&](const ManifestRequest& r) {
        return models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr).manifest;
      });
  check(exec::manifest_stated(ok.lbl) && ok.lbl_refusal.empty(), "layer-by-layer taken: stated and absorbed");
}

void test_legacy_empty(const ModuleNode& tree) {
  // A model without a tree and no manifest: nothing to publish, and no error (the existing semantics).
  Recorder rec;
  const exec::LoadManifests lm =
      exec::build_load_manifests(primary_request(4096, false), /*tree_route=*/false, 8192, kCapacityRows,
                                 [&](const ManifestRequest& r) {
                                   rec.asked.push_back(r);
                                   return ResourceManifest{};
                                 });
  check(lm.error.empty() && !lm.stated, "no tree, no manifest: nothing published, no error");
  check(rec.asked.size() == 1, "no tree, no manifest: only the prefill is asked");
  // A model without a tree whose decode is empty: published as before, the decode absorbs nothing, no fallback.
  Recorder rec2;
  const exec::LoadManifests lm2 = exec::build_load_manifests(
      primary_request(4096, false), false, 0, kCapacityRows, [&](const ManifestRequest& r) {
        rec2.asked.push_back(r);
        if (r.phase == ManifestPhase::decode) return ResourceManifest{};
        return models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr).manifest;
      });
  check(lm2.error.empty() && lm2.stated, "no tree, empty decode: the prefill is published, no error");
  check(lm2.decode.objects.empty() && rec2.decode_rounds_of(1) == 0 && rec2.decode_rounds_of(kCapacityRows) == 1,
        "no tree, empty decode: the capacity round only, nothing replaces it");
}

void test_one_row_round_without_drafter(const ModuleNode& tree) {
  // A tree that states only the one-row round of a request without a drafter (and refuses the layer-by-layer order).
  auto one_row_only = [&](const ManifestRequest& r) -> ResourceManifest {
    if (r.speculation) return refused("speculation: no drafter is declared (no-spec only)");
    if (r.order != ManifestOrder::pass_by_pass) return refused("layer_by_layer order is not enabled");
    if (r.phase == ManifestPhase::decode && r.round_rows != 1)
      return refused("decode: a no-spec round is one row, not " + std::to_string(r.round_rows));
    return models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr).manifest;
  };
  Recorder rec;
  const exec::LoadManifests lm = exec::build_load_manifests(
      primary_request(16384, false), true, 8192, kCapacityRows, [&](const ManifestRequest& r) {
        rec.asked.push_back(r);
        return one_row_only(r);
      });
  check(lm.error.empty() && lm.stated, "one-row tree, no drafter: the load goes on");
  check(lm.decode_round_rows == 1 && exec::manifest_stated(lm.decode),
        "one-row tree, no drafter: the decode is the stated one-row round");
  check(most_step_rows(lm.decode) == 1, "one-row tree, no drafter: its steps run one row");
  check(lm.decode.refusal.empty(), "one-row tree, no drafter: the taken round carries no refusal");
  check(contains(lm.capacity_refusal, "not " + std::to_string(kCapacityRows)), "one-row tree, no drafter: the capacity refusal is kept");
  check(!lm.lbl_refusal.empty() && lm.lbl.objects.empty(), "one-row tree, no drafter: layer-by-layer left out");
  // With a drafter the same tree refuses the prefill itself: the load fails with its reason.
  const exec::LoadManifests spec =
      exec::build_load_manifests(primary_request(4096, true), true, 0, kCapacityRows, one_row_only);
  check(contains(spec.error, "speculation: no drafter is declared"), "one-row tree, a drafter: the load fails");
}

void test_wide_round_kept(const ModuleNode& tree) {
  for (const bool speculation : {false, true}) {
    const std::string tag = speculation ? "wide tree, drafter" : "wide tree, no drafter";
    Recorder rec;
    const exec::LoadManifests lm = exec::build_load_manifests(
        primary_request(16384, speculation), true, 8192, kCapacityRows, [&](const ManifestRequest& r) {
          rec.asked.push_back(r);
          return models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr).manifest;
        });
    check(lm.error.empty() && lm.stated, tag + ": the load goes on");
    check(lm.decode_round_rows == kCapacityRows && lm.capacity_refusal.empty(), tag + ": the capacity round is taken");
    check(rec.decode_rounds_of(1) == 0, tag + ": no one-row round is asked");
    check(most_step_rows(lm.decode) == kCapacityRows, tag + ": the decode steps run the capacity rows");
    check(exec::manifest_stated(lm.lbl), tag + ": the layer-by-layer shape is absorbed");
    ManifestRequest one = rec.asked.back();
    one.round_rows = 1;
    const ResourceManifest one_row = models::common::generate_tree_manifest(tree, one, {}, nullptr, nullptr).manifest;
    check(total_object_bytes(lm.decode) > total_object_bytes(one_row),
          tag + ": the wide round's objects hold more than a one-row round's (the VA does not shrink)");
  }
}

// ---- The backend prefill workspace floor (exec::apply_prefill_workspace_minimums): a CPU mock of
// flyx_backend_api::prefill_workspace_minimum. The mock's layer floor stands in for a forced-split carve the
// model's generic sizing understates; embed and head name none, as the CUDA backend answers.

struct MinimumMock {
  std::vector<std::tuple<int, int, int>> asked;
  int fail_rows = -1;
  std::function<uint64_t(int, int, int)> price;
  exec::PrefillWorkspaceMinimumFn fn() {
    return [this](int32_t rows, int32_t enclosing, int32_t kind, uint64_t* out) {
      asked.emplace_back(rows, enclosing, kind);
      if (rows == fail_rows) return -1;
      *out = price ? price(rows, enclosing, kind) : 0;
      return 0;
    };
  }
  bool asked_combo(int rows, int enclosing, int kind) const {
    return std::find(asked.begin(), asked.end(), std::tuple{rows, enclosing, kind}) != asked.end();
  }
  size_t unique_asked() const { return std::set<std::tuple<int, int, int>>(asked.begin(), asked.end()).size(); }
};

ResourceStep ws_step(StepKind kind, int rows, int chunk, int slice, int visit, uint64_t carry,
                     std::vector<WorkspaceOp> ops) {
  ResourceStep st;
  st.kind = kind;
  st.rows = rows;
  st.chunk = chunk;
  st.slice = slice;
  st.visit = visit;
  st.workspace_carry_bytes = carry;
  st.workspace_ops = std::move(ops);
  return st;
}

ManifestRequest ws_request(ManifestOrder order) {
  ManifestRequest r;
  r.phase = ManifestPhase::prefill;
  r.order = order;
  return r;
}

// Embed, two layer visits at each of 8192/65/74/64 rows (one chunk a pass, narrow tails included), head.
ResourceManifest ws_manifest() {
  ResourceManifest m;
  interfaces::ResourceObject o;
  o.name = "weights";
  o.kind = ObjectKind::dense_weights;
  o.owner = {OwnerKind::layer, 0};
  o.bytes = 1000;
  m.add_object(o);
  m.steps.push_back(ws_step(StepKind::embed, 64, 0, 0, -1, 0, {{"embed", 100}}));
  int chunk = 0;
  for (const int rows : {8192, 65, 74, 64}) {
    for (int visit = 0; visit < 2; ++visit)
      m.steps.push_back(ws_step(StepKind::layer, rows, chunk, 0, visit, 0,
                                {{"layer", uint64_t(1000 + rows)}}));
    ++chunk;
  }
  m.steps.push_back(ws_step(StepKind::head, 64, 0, 0, -1, 0, {{"head", 100}}));
  return m;
}

void test_workspace_minimum_widths_and_cache() {
  MinimumMock mock;
  mock.price = [](int rows, int, int kind) -> uint64_t {
    return kind == int(StepKind::layer) ? uint64_t(100000) + uint64_t(rows) * 1000 : 0;
  };
  ResourceManifest m = ws_manifest();
  std::string err;
  check(exec::apply_prefill_workspace_minimums(m, ws_request(ManifestOrder::pass_by_pass), mock.fn(), &err),
        "widths: applied (" + err + ")");
  check(err.empty(), "widths: no error");
  for (const auto& st : m.steps) {
    if (st.kind == StepKind::layer)
      check(st.workspace_bytes() == uint64_t(100000) + uint64_t(st.rows) * 1000,
            "widths: a " + std::to_string(st.rows) + "-row layer step stands at its floor");
    else
      check(st.workspace_bytes() == 100, "widths: embed/head steps named no floor and stand");
  }
  // One quote per unique (rows, enclosing, kind): 4 layer widths (each asked for two visits) + embed + head.
  check(mock.asked.size() == 6 && mock.unique_asked() == 6, "widths: one quote per unique combination");
  check(mock.asked_combo(65, 0, int(StepKind::layer)) && mock.asked_combo(74, 0, int(StepKind::layer)) &&
            mock.asked_combo(8192, 0, int(StepKind::layer)) && mock.asked_combo(64, 0, int(StepKind::embed)) &&
            mock.asked_combo(64, 0, int(StepKind::head)),
        "widths: 64/65/74/8192 and the non-layer kinds were asked, pass-by-pass enclosing 0");
}

void test_workspace_minimum_default_unchanged() {
  MinimumMock mock;
  mock.price = [](int, int, int) -> uint64_t { return 0; };  // every floor 0: the default (flash) answer
  ResourceManifest m = ws_manifest();
  const ResourceManifest before = m;
  std::string err;
  check(exec::apply_prefill_workspace_minimums(m, ws_request(ManifestOrder::pass_by_pass), mock.fn(), &err),
        "default: applied");
  bool same = m.steps.size() == before.steps.size();
  for (size_t i = 0; same && i < m.steps.size(); ++i) {
    const auto& a = m.steps[i];
    const auto& b = before.steps[i];
    same = a.workspace_bytes() == b.workspace_bytes() && a.workspace_carry_bytes == b.workspace_carry_bytes &&
           a.workspace_ops.size() == b.workspace_ops.size();
    for (size_t k = 0; same && k < a.workspace_ops.size(); ++k)
      same = a.workspace_ops[k].bytes == b.workspace_ops[k].bytes &&
             a.workspace_ops[k].items.size() == b.workspace_ops[k].items.size();
  }
  check(same, "default: a zero floor everywhere leaves the manifest byte-for-byte as generated");
  // No hook at all: the same, and nothing asked.
  MinimumMock never;
  never.fail_rows = 65;
  check(exec::apply_prefill_workspace_minimums(m, ws_request(ManifestOrder::pass_by_pass), {}, &err) && err.empty(),
        "default: no hook, no change");
  // A decode request is never quoted (no decode calls), a refused manifest never quoted either.
  ManifestRequest dec = ws_request(ManifestOrder::pass_by_pass);
  dec.phase = ManifestPhase::decode;
  check(exec::apply_prefill_workspace_minimums(m, dec, never.fn(), &err) && never.asked.empty(),
        "default: a decode manifest is not asked");
  ResourceManifest refused_m = ws_manifest();
  refused_m.refusal = "model says no";
  check(exec::apply_prefill_workspace_minimums(refused_m, ws_request(ManifestOrder::pass_by_pass), never.fn(), &err) &&
            never.asked.empty(),
        "default: a refused manifest is not asked");
}

void test_workspace_minimum_refusal_is_atomic() {
  MinimumMock mock;
  mock.fail_rows = 74;
  mock.price = [](int rows, int, int kind) -> uint64_t {
    return kind == int(StepKind::layer) ? uint64_t(100000) + uint64_t(rows) * 1000 : 0;
  };
  ResourceManifest m;
  m.steps.push_back(ws_step(StepKind::layer, 64, 0, 0, 0, 0, {{"layer", 5000}}));
  m.steps.push_back(ws_step(StepKind::layer, 74, 0, 0, 1, 0, {{"layer", 6000}}));
  std::string err;
  check(!exec::apply_prefill_workspace_minimums(m, ws_request(ManifestOrder::pass_by_pass), mock.fn(), &err),
        "refusal: a refused quote fails the adjustment");
  check(contains(err, "rows=74") && contains(err, "refused"), "refusal: the error names the width");
  check(m.steps[0].workspace_bytes() == 5000 && m.steps[1].workspace_bytes() == 6000,
        "refusal: no step moved (the 64-row floor, already quoted, was not applied)");
  check(m.refusal.empty(), "refusal: the helper refuses by its error; the engine stamps it on the manifest");
}

void test_workspace_minimum_carry() {
  const std::map<int, uint64_t> floors{{64, 450}, {65, 800}, {74, 250}};
  MinimumMock mock;
  mock.price = [&](int rows, int, int kind) -> uint64_t {
    const auto it = floors.find(rows);
    return kind == int(StepKind::layer) && it != floors.end() ? it->second : 0;
  };
  const std::vector<WorkspaceOp> ops = {{"attn", 200, {{"attn", 200}}}, {"moe", 120}};
  ResourceManifest m;
  m.steps.push_back(ws_step(StepKind::layer, 64, 0, 0, 0, 300, ops));   // declared 500, floor 450
  m.steps.push_back(ws_step(StepKind::layer, 65, 0, 0, 1, 300, ops));   // declared 500, floor 800
  m.steps.push_back(ws_step(StepKind::layer, 74, 0, 0, 2, 100, {}));     // declared 100, floor 250
  std::string err;
  check(exec::apply_prefill_workspace_minimums(m, ws_request(ManifestOrder::pass_by_pass), mock.fn(), &err),
        "carry: applied (" + err + ")");
  check(m.steps[0].workspace_bytes() == 500 && m.steps[0].workspace_ops[0].bytes == 200,
        "carry: a floor under carry+largest op changes nothing");
  const auto& raised = m.steps[1];
  check(raised.workspace_carry_bytes == 300 && raised.workspace_bytes() == 800,
        "carry: kept, and the total is the floor (not floor + carry)");
  check(raised.workspace_ops[0].bytes == 500 && raised.workspace_ops[1].bytes == 120,
        "carry: only the shortfall lands on the largest op");
  uint64_t items_total = 0;
  for (const auto& item : raised.workspace_ops[0].items) items_total += item.bytes;
  check(items_total == raised.workspace_ops[0].bytes, "carry: the raised op's items still sum to its bytes");
  const auto& opless = m.steps[2];
  check(opless.workspace_bytes() == 250 && opless.workspace_ops.size() == 1 && opless.workspace_ops[0].bytes == 150,
        "carry: an op-less step gains one op of floor-carry");
}

void test_workspace_minimum_layer_by_layer_enclosing() {
  MinimumMock mock;
  mock.price = [](int rows, int enclosing, int kind) -> uint64_t {
    return kind == int(StepKind::layer) ? uint64_t(rows) * 10 + uint64_t(enclosing) : 0;
  };
  ResourceManifest m;
  // Chunk 0 slices to 16384 rows; chunk 1 is the narrow tail (8266), sliced 8192 + 74.
  const std::vector<std::vector<int>> chunks{{8192, 8192}, {8192, 74}};
  for (int chunk = 0; chunk < int(chunks.size()); ++chunk)
    for (int slice = 0; slice < int(chunks[size_t(chunk)].size()); ++slice)
      for (int visit = 0; visit < 2; ++visit)
        m.steps.push_back(ws_step(StepKind::layer, chunks[size_t(chunk)][size_t(slice)], chunk, slice, visit, 0,
                                  {{"layer", 100}}));
  std::string err;
  check(exec::apply_prefill_workspace_minimums(m, ws_request(ManifestOrder::layer_by_layer), mock.fn(), &err),
        "lbl: applied (" + err + ")");
  check(mock.asked_combo(8192, 16384, int(StepKind::layer)) && mock.asked_combo(8192, 8266, int(StepKind::layer)) &&
            mock.asked_combo(74, 8266, int(StepKind::layer)) && !mock.asked_combo(74, 16384, int(StepKind::layer)),
        "lbl: each slice is enclosed by its own chunk (the tail by 8266, not 16384)");
  check(mock.unique_asked() == 3, "lbl: one quote per unique (rows, enclosing, kind)");
  for (const auto& st : m.steps) {
    const uint64_t enclosing = st.chunk == 0 ? 16384 : 8266;
    check(st.workspace_bytes() == uint64_t(st.rows) * 10 + enclosing, "lbl: a step stands at its floor");
  }
}

void test_initial_expert_placement() {
  check(exec::load_prefill_rows(0, 8192, 38) == 38 && exec::load_prefill_rows(0, 16, 38) == 16,
        "keep the calibration width within the pass limit before a prompt is known");
  check(exec::load_prefill_rows(512, 8192, 38) == 512 && exec::load_prefill_rows(512, 256, 38) == 256,
        "a requested prefill chunk still takes precedence within the pass limit");
  check(exec::load_prefill_rows(0, 32768, 0) == 16384 && exec::load_prefill_rows(0, 128, 0) == 128,
        "loads without a calibration pass keep the default prefill width");
  ResourceManifest m;
  auto group = [](int part) {
    interfaces::ResourceObject o;
    o.name = "group " + std::to_string(part);
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, 0};
    o.part = part;
    o.bytes = 1024;
    o.expert_first = 4 * part;
    o.expert_count = 4;
    return o;
  };
  m.add_object(group(0));
  m.add_object(group(1));
  auto st = ws_step(StepKind::layer, 16, 0, 0, 0, 0, {{"layer", 512}});
  st.uses = {{0, 0, 1024, Access::read}, {1, 0, 1024, Access::read}};
  m.steps.push_back(st);

  // The prefill refers to the same physical groups in reverse order.
  auto src = std::make_shared<ResourceManifest>();
  src->add_object(group(1));
  src->add_object(group(0));
  plan::UnifiedPlan pf;
  pf.ok = true;
  pf.manifest = src;
  pf.walk_plan.keep = {plan::Keep::resident, plan::Keep::streamed};
  const auto key = m.objects[1].key;
  std::unordered_map<uint64_t, uint64_t> capacities{{key, 1024}};
  plan::WalkOptions options{};
  auto run = [&](uint64_t bytes) {
    auto load = plan::floor_plan(m);
    const auto old = load;
    const auto n = exec::place_initial_experts(m, pf, capacities, options, bytes, load);
    if (!n) {
      check(load.keep == old.keep && load.ownership == old.ownership, "declined placement retains the load plan");
      return uint64_t(0);
    }
    check(n == 1 && load.keep[0] == old.keep[0] && load.keep[1] == plan::Keep::resident &&
              load.ownership[1] == plan::OwnershipPolicy::single_copy,
          "only the prefill's resident group goes directly to the device");
    const auto wr = plan::walk(m, load, options);
    check(wr.valid && wr.held_peak_bytes >= options.held_granule_bytes && wr.host_peak_bytes == 1024,
          "the load charges a whole device granule and only the other group on the host");
    // The step workspace and the other group's streaming arena are VA reservations only at load.
    check(wr.held_peak_bytes > options.held_granule_bytes, "serving the full pass needs more than packing it");
    return options.held_granule_bytes;
  };
  const uint64_t need = run(UINT64_MAX);
  check(need > 0 && run(need) == need && !run(need - 1), "recheck the exact device budget before committing");
  pf.walk_plan.keep[1] = plan::Keep::resident;
  capacities[m.objects[0].key] = 1024;
  {
    auto load = plan::floor_plan(m);
    const auto n = exec::place_initial_experts(m, pf, capacities, options, 2 * need - 1, load);
    check(n == 1 && load.keep[0] == plan::Keep::resident && load.keep[1] != plan::Keep::resident,
          "one byte short for two standalone mappings still places the first whole group");
    load = plan::floor_plan(m);
    check(exec::place_initial_experts(m, pf, capacities, options, 2 * need, load) == 2,
          "two complete mappings fit exactly");
    plan::WalkOptions packed = options;
    packed.pack_resident_weights_in_pool = true;
    load = plan::floor_plan(m);
    check(exec::place_initial_experts(m, pf, capacities, packed, need, load) == 2,
          "packed shared pool fits both 1024-byte groups inside one VMM granule");
  }
  pf.walk_plan.keep[1] = plan::Keep::streamed;
  ++src->objects[0].expert_first;
  check(!run(UINT64_MAX), "same key, different range cannot be projected");
  --src->objects[0].expert_first;
  capacities[key]++;
  check(!run(UINT64_MAX), "a larger packed capacity may not use the smaller placement");
  capacities[key]--;
  pf.phase = 1;
  check(!run(UINT64_MAX), "no decode layout in place of a prefill");
  pf.phase = 0;
  pf.ok = false;
  check(!run(UINT64_MAX), "a refused prefill leaves the capacity-only load unchanged");
}

void test_workspace_minimum_walk_budget_short_one_byte() {
  ResourceManifest m;
  interfaces::ResourceObject o;
  o.name = "weights";
  o.kind = ObjectKind::dense_weights;
  o.owner = {OwnerKind::layer, 0};
  o.bytes = 1000;
  const int weights = m.add_object(o);
  ResourceStep st = ws_step(StepKind::layer, 65, 0, 0, 0, 0, {{"layer", 5000}});
  st.uses = {{weights, 0, 1000, Access::read}};
  m.steps.push_back(st);
  const ResourceManifest before = m;
  MinimumMock mock;
  mock.price = [](int rows, int, int kind) -> uint64_t {
    return kind == int(StepKind::layer) && rows == 65 ? 9000 : 0;
  };
  std::string err;
  check(exec::apply_prefill_workspace_minimums(m, ws_request(ManifestOrder::pass_by_pass), mock.fn(), &err),
        "walk: applied (" + err + ")");
  plan::WalkOptions wo;
  wo.held_granule_bytes = 1;  // the logical peak itself, no granule rounding between the bytes
  const auto wr_before = plan::walk(before, plan::keep_everything(before, plan::Keep::resident), wo);
  const auto wr = plan::walk(m, plan::keep_everything(m, plan::Keep::resident), wo);
  check(wr_before.valid && wr.valid, "walk: both manifests walk");
  check(wr_before.peak_bytes == 6000 && wr.peak_bytes == 10000,
        "walk: the raised step's peak is the floor plus the resident weights");
  const uint64_t need = wr.held_peak_bytes > 0 ? wr.held_peak_bytes
                        : wr.arena_peak_bytes > 0 ? wr.arena_peak_bytes
                                                  : wr.peak_bytes;
  check(plan::check_hand_plan_fit(wr, m, need, 0, &err), "walk: a budget at the walked need fits");
  err.clear();
  check(!plan::check_hand_plan_fit(wr, m, need - 1, 0, &err), "walk: a budget one byte short refuses");
  check(contains(err, "shortfall 1 bytes"), "walk: the refusal names the one-byte shortfall");
}

// The manifest a refused shape returns states nothing but its refusal (resource_manifest.h), whichever surface
// asks: the engine's workspace-floor failure converts its generated manifest to exactly this.
void test_refused_manifest_is_only_the_refusal() {
  const ResourceManifest m = exec::refused_manifest("the backend refused the prefill workspace minimum for rows=74: boom");
  check(m.refusal == "the backend refused the prefill workspace minimum for rows=74: boom",
        "only-refusal: the reason is kept verbatim");
  check(m.objects.empty() && m.steps.empty() && m.visits == 0,
        "only-refusal: no objects, steps or visits ride along under the refusal");
  check(!exec::manifest_stated(m) && exec::manifest_unstated_reason(m) == m.refusal,
        "only-refusal: unstated, and the unstated reason is the refusal itself");
}

// carry + largest op past the uint64 ceiling: workspace_bytes() would wrap, so a floor over the wrapped total
// (20 over a wrapped 4) would raise the op and claim the floor while the true total is past the ceiling, and a
// floor under the wrapped total would leave the wrapped total for the walk. Both refuse before any step moves.
void test_workspace_minimum_carry_overflow_is_atomic() {
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  for (const uint64_t huge_floor : {uint64_t(20), uint64_t(3)}) {
    MinimumMock mock;
    mock.price = [huge_floor](int rows, int, int kind) -> uint64_t {
      if (kind != int(StepKind::layer)) return 0;
      return rows == 64 ? 9000 : huge_floor;
    };
    ResourceManifest m;
    m.steps.push_back(ws_step(StepKind::layer, 64, 0, 0, 0, 0, {{"layer", 5000}}));
    m.steps.push_back(ws_step(StepKind::layer, 74, 0, 0, 1, kMax - 5, {{"layer", 10}}));
    std::string err;
    check(!exec::apply_prefill_workspace_minimums(m, ws_request(ManifestOrder::pass_by_pass), mock.fn(), &err),
          "carry overflow (floor " + std::to_string(huge_floor) + "): refused");
    check(contains(err, "overflows a step's workspace"),
          "carry overflow (floor " + std::to_string(huge_floor) + "): the error names the overflow");
    check(m.steps[0].workspace_bytes() == 5000 && m.steps[0].workspace_ops[0].bytes == 5000,
          "carry overflow (floor " + std::to_string(huge_floor) +
              "): no step moved (the valid 64-row raise was not applied)");
    check(m.steps[1].workspace_carry_bytes == kMax - 5 && m.steps[1].workspace_ops[0].bytes == 10,
          "carry overflow (floor " + std::to_string(huge_floor) + "): the huge step is untouched");
    check(m.refusal.empty(), "carry overflow: the helper refuses by its error; the engine stamps the refusal");
  }
}

}  // namespace

int main() {
  const ModuleNode tree = build_tree();
  test_load_weight_view();
  check(exec::draft_needs_q8_workspace("", "Q8_0") && exec::draft_needs_q8_workspace("", "Q8") &&
            exec::draft_needs_q8_workspace("q8", "auto") && exec::draft_needs_q8_workspace("auto", "q8_0"),
        "drafter workspace follows the loader's Q8 aliases and its active precision");
  check(!exec::draft_needs_q8_workspace("nvfp4", "q8") && !exec::draft_needs_q8_workspace("exact", "Q8") &&
            !exec::draft_needs_q8_workspace("", "auto") && !exec::draft_needs_q8_workspace("", "unrecognized"),
        "a changed draft precision after refit supersedes the original request");
  test_initial_expert_placement();
  test_tree_prefill_refused_or_empty(tree);
  test_tree_decode_refused(tree);
  test_optional_layer_by_layer_refused(tree);
  test_legacy_empty(tree);
  test_one_row_round_without_drafter(tree);
  test_wide_round_kept(tree);
  test_workspace_minimum_widths_and_cache();
  test_workspace_minimum_default_unchanged();
  test_workspace_minimum_refusal_is_atomic();
  test_workspace_minimum_carry();
  test_workspace_minimum_layer_by_layer_enclosing();
  test_workspace_minimum_walk_budget_short_one_byte();
  test_refused_manifest_is_only_the_refusal();
  test_workspace_minimum_carry_overflow_is_atomic();
  return flyx::test::finish("load_manifests_test");
}
