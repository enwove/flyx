// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The manifests a unified load reserves and publishes from (core/exec/load_manifests.h, Engine::
// reserve_load_resource_vas and Engine::place_load_weights):
//   * tree route: an empty or refused prefill or decode fails with the model's reason (a drafter's wide round is not
//     replaced by one row);
//   * tree route: a refused layer-by-layer shape is optional (no error, nothing absorbed from it);
//   * a model without a tree that states nothing publishes nothing, without an error, as before;
//   * a tree stating only the one-row round of a request without a drafter gets that round as its decode;
//   * a tree stating the wide round keeps it (capacity rows, with and without a drafter): nothing shrinks;
//   * a refused shape publishes only its refusal (exec::refused_manifest: no objects, steps or visits).
// CPU only.
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/load_manifests.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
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

namespace {

constexpr int kHidden = 256;
constexpr int kCapacityRows = FLYX_MAX_WIDE_ROWS;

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
  root.children.push_back(tb.make_embed(kHidden, 1024, 1ull << 20));
  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  body.dims.hidden = kHidden;
  for (int p = 0; p < 2; ++p) {
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);
    layer.dims.hidden = kHidden;
    ModuleNode a = tb.make_node(lp + ".attn", ModuleKind::attention, p);
    a.dims.hidden = kHidden;
    a.weights.push_back(weight(lp + " attn dense", ObjectKind::dense_weights, 2ull << 20));
    interfaces::KvCache kv{};
    kv.n_kv = 2;
    kv.head_dim = 64;
    models::common::ModelTreeBuilder::add_kv_states(a, kv, /*attach_rebuildable_draft_2bit=*/false);
    layer.children.push_back(std::move(a));
    ModuleNode mlp = tb.make_node(lp + ".mlp", ModuleKind::mlp, p);
    mlp.dims.hidden = kHidden;
    mlp.weights.push_back(weight(lp + " mlp dense", ObjectKind::dense_weights, 3ull << 20));
    layer.children.push_back(std::move(mlp));
    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));
  root.children.push_back(tb.make_head(kHidden, 1024, 1ull << 20, /*tied=*/false));
  ModuleNode dr = tb.make_node("drafter", ModuleKind::drafter);
  dr.dims.hidden = kHidden;
  dr.dims.top_k = 4;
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
  r.kv_format = kv_storage::KvFormat::binary16;
  return r;
}

void test_target_weight_view() {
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
  local.allow_scaled = false;
  local.window = 32;

  ManifestRequest req;
  req.kv_format = kv_storage::KvFormat::fp8;
  req.speculation = true;
  req.expert_group = 8;
  interfaces::ManifestGenOptions options;
  options.target_weights_only = true;
  const auto weights = models::common::generate_tree_manifest(tree, req, options);
  const auto& visits = weights.target_visits;
  check(weights.manifest.refusal.empty() && visits.size() == 4 && weights.manifest.visits == 4,
        "the load's weight view: two visits per layer, no embed/head/drafter: " + weights.manifest.refusal);
  if (visits.size() != 4) return;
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
  // The unbound view: one object per expert (groups of 1, whatever the request's group), in order, the packed
  // remainder kept per expert.
  uint64_t load_dense[2]{}, load_experts[2]{};
  std::vector<uint64_t> expert_bytes;
  for (const auto& o : weights.manifest.objects) {
    if (o.owner.kind != OwnerKind::layer || o.owner.index < 0 || o.owner.index >= 2) continue;
    if (o.kind == ObjectKind::dense_weights) load_dense[o.owner.index] += o.bytes;
    if (o.kind != ObjectKind::expert_group) continue;
    load_experts[o.owner.index] += o.bytes;
    check(o.owner.index == 0 && o.expert_first == expert_bytes.size() && o.expert_count == 1,
          "one ordered object per expert");
    expert_bytes.push_back(o.bytes);
  }
  check(expert_bytes == std::vector<uint64_t>{34, 33, 33}, "packed remainder preserved per expert");
  for (int v = 0; v < 4; ++v) {
    const auto& visit = visits[size_t(v)];
    const bool routed = v % 2 == 0;
    check(visit.physical_layer == v % 2, "repeated visits name their physical layer");
    check(visit.kv_row_bytes == (routed ? 272u : 512u) && visit.window == (routed ? 0 : 32) &&
              visit.index_budget == (routed ? 12 : 0), "per-cache precision, window and native group budget");
    check(visit.experts == (routed ? 3 : 0) && visit.top_k == (routed ? 2 : 0), "routed visits carry the table");
    check(load_dense[v % 2] == dense[v % 2] && load_experts[v % 2] == experts[v % 2],
          "visit matches its physical objects");
  }
  check(weights.manifest.steps.empty() && weights.manifest.objects.size() == 7,
        "unbound physical objects only, no session or drafter state");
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
          return models::common::generate_tree_manifest(tree, r, {}).manifest;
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
          return models::common::generate_tree_manifest(tree, r, {}).manifest;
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
        return models::common::generate_tree_manifest(tree, r, {}).manifest;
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
        return models::common::generate_tree_manifest(tree, r, {}).manifest;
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
        return models::common::generate_tree_manifest(tree, r, {}).manifest;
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
        return models::common::generate_tree_manifest(tree, r, {}).manifest;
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
    return models::common::generate_tree_manifest(tree, r, {}).manifest;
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
          return models::common::generate_tree_manifest(tree, r, {}).manifest;
        });
    check(lm.error.empty() && lm.stated, tag + ": the load goes on");
    check(lm.decode_round_rows == kCapacityRows && lm.capacity_refusal.empty(), tag + ": the capacity round is taken");
    check(rec.decode_rounds_of(1) == 0, tag + ": no one-row round is asked");
    check(most_step_rows(lm.decode) == kCapacityRows, tag + ": the decode steps run the capacity rows");
    check(exec::manifest_stated(lm.lbl), tag + ": the layer-by-layer shape is absorbed");
    ManifestRequest one = rec.asked.back();
    one.round_rows = 1;
    const ResourceManifest one_row = models::common::generate_tree_manifest(tree, one, {}).manifest;
    check(total_object_bytes(lm.decode) > total_object_bytes(one_row),
          tag + ": the wide round's objects hold more than a one-row round's (the VA does not shrink)");
  }
}

// The manifest a refused shape returns states nothing but its refusal (resource_manifest.h), whichever surface
// asks: the engine's failure to state its steps' workspaces converts its generated manifest to exactly this.
void test_refused_manifest_is_only_the_refusal() {
  const ResourceManifest m = exec::refused_manifest("the workspaces of a pass's steps (74 of 74 rows): boom");
  check(m.refusal == "the workspaces of a pass's steps (74 of 74 rows): boom",
        "only-refusal: the reason is kept verbatim");
  check(m.objects.empty() && m.steps.empty() && m.visits == 0,
        "only-refusal: no objects, steps or visits ride along under the refusal");
  check(!exec::manifest_stated(m) && exec::manifest_unstated_reason(m) == m.refusal,
        "only-refusal: unstated, and the unstated reason is the refusal itself");
}

void test_lbl_sub_rows_and_va_coverage(const ModuleNode& tree) {
  // Single-launch cap narrower than context (hosted QSA ring rows_cap=256 or launch ceiling=8192/16384):
  // load_lbl_sub_rows asks LBL sliced at primary_rows so row_result/feature_tap VAs cover full context.
  check(exec::load_lbl_sub_rows(256, 16384) == 256, "lbl_sub_rows: hosted ring 256 < ctx 16384 uses sub_rows 256");
  check(exec::load_lbl_sub_rows(8192, 16384) == 8192, "lbl_sub_rows: launch cap 8192 < ctx 16384 uses sub_rows 8192");
  check(exec::load_lbl_sub_rows(16384, 32768) == 16384, "lbl_sub_rows: launch cap 16384 < ctx 32768 uses sub_rows 16384");
  check(exec::load_lbl_sub_rows(16384, 16384) == 8192, "lbl_sub_rows: uncapped 16384 == ctx keeps 8192 headroom probe");
  check(exec::load_lbl_sub_rows(4096, 4096) == 0, "lbl_sub_rows: uncapped 4096 == ctx needs no extra LBL probe");
  check(exec::load_lbl_sub_rows(0, 16384) == 0, "lbl_sub_rows: non-positive width returns 0");

  // Simulate Qwen4 hosted QSA: pass_by_pass capped at rows_cap=256, context=16384, and the model refuses any
  // step wider than rows_cap=256 while accepting layer_by_layer with sub_rows <= 256.
  constexpr int kCap = 256;
  constexpr int kCtx = 16384;
  ManifestRequest primary = primary_request(kCap, false);
  primary.context = kCtx;
  auto hosted_build = [&](const ManifestRequest& r) -> ResourceManifest {
    if (r.phase == ManifestPhase::prefill) {
      const int pass = r.pass_rows > 0 ? std::min(r.pass_rows, r.rows) : r.rows;
      const int slice = (r.order == ManifestOrder::layer_by_layer && r.sub_rows > 0 && r.sub_rows < pass)
                            ? r.sub_rows
                            : pass;
      if (slice > kCap) return refused("prefill slice exceeds hosted ring rows_cap");
    }
    return models::common::generate_tree_manifest(tree, r, {}).manifest;
  };
  const int lbl_sub = exec::load_lbl_sub_rows(primary.rows, primary.context);
  const exec::LoadManifests lm = exec::build_load_manifests(primary, true, lbl_sub, kCapacityRows, hosted_build);
  check(lm.error.empty() && lm.stated && exec::manifest_stated(lm.lbl) && lm.lbl_sub_rows == kCap,
        "hosted QSA load manifests: LBL stated with sub_rows == rows_cap (" + lm.error + " / " + lm.lbl_refusal + ")");

  std::unordered_map<uint64_t, uint64_t> reserved;
  auto absorb = [&](const ResourceManifest& m) {
    for (const auto& o : m.objects) {
      const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
      reserved[k] = std::max(reserved[k], o.bytes);
    }
  };
  absorb(lm.prefill);
  absorb(lm.lbl);
  absorb(lm.decode);

  // Runtime submits an unchunked 5779-row layer_by_layer pass sliced at sub_rows=256.
  ManifestRequest runtime_lbl = primary;
  runtime_lbl.order = ManifestOrder::layer_by_layer;
  runtime_lbl.rows = 5779;
  runtime_lbl.pass_rows = 5779;
  runtime_lbl.sub_rows = kCap;
  const ResourceManifest run_m = hosted_build(runtime_lbl);
  check(exec::manifest_stated(run_m), "runtime 5779-row LBL (sub_rows=256) manifest stated");
  bool all_fit = true;
  for (const auto& o : run_m.objects) {
    const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
    if (reserved[k] < o.bytes) all_fit = false;
  }
  const uint64_t emb_key = interfaces::default_object_key(ObjectKind::row_result, {OwnerKind::model, 0}, 0);
  check(all_fit && reserved[emb_key] == uint64_t(kCtx) * uint64_t(kHidden) * sizeof(float),
        "reserved VA covers every object of a 5779-row LBL pass up to full context");
}

}  // namespace

int main() {
  const ModuleNode tree = build_tree();
  test_target_weight_view();
  test_tree_prefill_refused_or_empty(tree);
  test_tree_decode_refused(tree);
  test_optional_layer_by_layer_refused(tree);
  test_legacy_empty(tree);
  test_one_row_round_without_drafter(tree);
  test_wide_round_kept(tree);
  test_refused_manifest_is_only_the_refusal();
  test_lbl_sub_rows_and_va_coverage(tree);
  return flyx::test::finish("load_manifests_test");
}
