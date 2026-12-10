// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Hand-written plan files (core/plan/hand_plan.h): parsing a JSON plan into a walk plan (keep and
// hold_between_uses per object, pull-ahead, shape), rules matching by kind, layer, visit and part with later
// rules winning, errors naming the unknown kind/layer/visit/part, the shape a request actually runs refusing a
// different plan shape, pull_ahead 1 against 2 priced by hand on a toy manifest, device/pinned fit refusals naming
// the peak step and the shortfall, and the shipped ring-2 plan (tools/plans/) walked on Inkling-2's real manifest
// builder at 32768 rows.  With FLYX_HAND_PLAN_MODEL pointing at a real Inkling-2 model file, the same ring-2 walk
// runs on that model's own manifest and prints its peak and by-kind breakdown (on the current manifest,
// Inkling-2-Mini-NVFP4 at one 32768-row batch peaks at 12,369,274,624 bytes / 11,796.3 MiB; step 1 reported
// 12,372 MiB before the manifest's peak step stopped holding visit 30's two row slices as prefetch).
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/hand_plan.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "models/inkling2/manifest.h"
#include "tests/common/check.h"

using namespace flyx;
using interfaces::Access;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepUse;
using plan::HandPlan;
using plan::Keep;
using test::check;

namespace {

int add(ResourceManifest& m, const char* name, ObjectKind kind, OwnerKind owner, int index, uint64_t bytes,
        int part = 0, int slices = 1, bool persistent = false) {
  ResourceObject o;
  o.name = name;
  o.kind = kind;
  o.owner = {owner, index};
  o.bytes = bytes;
  o.part = part;
  o.slices = slices;
  o.persistent = persistent;
  return m.add_object(o);
}

ResourceStep step(const char* name, uint64_t workspace, std::vector<StepUse> uses) {
  ResourceStep s;
  s.name = name;
  s.uses = std::move(uses);
  s.workspace_ops = {{"op", workspace}};
  return s;
}

bool contains(const std::string& text, const std::string& needle) {
  return text.find(needle) != std::string::npos;
}

// Three layers, one 100-byte dense object each, steps 0..2 with workspaces 10, 20, 30 (resource_walk_test's toy).
ResourceManifest three_layers() {
  ResourceManifest m;
  int w[3];
  for (int i = 0; i < 3; ++i) w[i] = add(m, "w", ObjectKind::dense_weights, OwnerKind::layer, i, 100);
  m.steps.push_back(step("l0", 10, {{w[0], 0, 100, Access::read}}));
  m.steps.push_back(step("l1", 20, {{w[1], 0, 100, Access::read}}));
  m.steps.push_back(step("l2", 30, {{w[2], 0, 100, Access::read}}));
  return m;
}

void parse_rules_and_precedence() {
  ResourceManifest m;
  const int dense0 = add(m, "L0 dense", ObjectKind::dense_weights, OwnerKind::layer, 0, 100);
  const int dense1 = add(m, "L1 dense", ObjectKind::dense_weights, OwnerKind::layer, 1, 100);
  const int dense2 = add(m, "L2 dense", ObjectKind::dense_weights, OwnerKind::layer, 2, 100);
  const int exp0 = add(m, "L0 experts 0", ObjectKind::expert_group, OwnerKind::layer, 0, 50, 0);
  const int exp1 = add(m, "L0 experts 1", ObjectKind::expert_group, OwnerKind::layer, 0, 50, 1);
  const int kv0 = add(m, "K/V visit 0", ObjectKind::kv_exact, OwnerKind::visit, 0, 80, 0, 1, true);
  const int kv1 = add(m, "K/V visit 1", ObjectKind::kv_exact, OwnerKind::visit, 1, 80, 0, 1, true);
  const int rows0 = add(m, "output of visit 0", ObjectKind::row_result, OwnerKind::visit, 0, 40);
  const int staging = add(m, "expert gather buffer", ObjectKind::staging, OwnerKind::mover, 0, 60);
  m.steps.push_back(step("s0", 10,
                         {{dense0, 0, 100, Access::read},
                          {exp0, 0, 50, Access::read},
                          {exp1, 0, 50, Access::read},
                          {kv0, 0, 80, Access::read},
                          {rows0, 0, 40, Access::write}}));
  m.steps.push_back(step("s1", 20, {{dense1, 0, 100, Access::read}, {kv1, 0, 80, Access::read}}));
  m.steps.push_back(step("s2", 30, {{dense2, 0, 100, Access::read}, {staging, 0, 60, Access::read_write}}));

  const char* json = R"({
    "model": "inkling2",
    "shape": {"rows": 1000, "order": "layer_by_layer", "sub_rows": 250},
    "pull_ahead": 1,
    "default_keep": "streamed",
    "rules": [
      {"kind": "expert_group", "layers": [0], "parts": [0], "keep": "resident"},
      {"kind": "dense_weights", "layers": [0], "keep": "resident", "hold_between_uses": 1},
      {"kind": "dense_weights", "layers": [0], "keep": "host_read"},
      {"kind": "kv_exact", "visits": [1], "keep": "lent"},
      {"kind": "workspace", "keep": "lent"}
    ]
  })";
  HandPlan plan;
  std::string err;
  check(plan::parse_hand_plan_json(json, &plan, &err), "a hand plan parses (" + err + ")");
  check(plan.model == "inkling2" && plan.shape.rows == 1000 && plan.shape.sub_rows == 250 &&
            plan.shape.order == ManifestOrder::layer_by_layer,
        "shape and model are parsed");
  check(plan.pull_ahead == 1 && plan.default_keep == Keep::streamed && plan.rules.size() == 5,
        "pull-ahead, default and rules are parsed");

  plan::WalkPlan wp;
  check(plan::build_hand_plan_walk(plan, m, &wp, &err), "the walk plan builds (" + err + ")");
  check(wp.pull_ahead == 1, "the walk plan carries pull_ahead");
  check(wp.keep[size_t(dense0)] == Keep::host_read,
        "later rule wins for keep: dense layer 0 host_read over the earlier resident");
  check(!wp.hold_between_uses.empty() && wp.hold_between_uses[size_t(dense0)] == 1,
        "hold_between_uses from the earlier rule survives a later keep-only rule");
  check(wp.keep[size_t(dense1)] == Keep::streamed && wp.keep[size_t(dense2)] == Keep::streamed &&
            wp.hold_between_uses[size_t(dense1)] == 0,
        "unmatched dense layers keep the default, no hold");
  check(wp.keep[size_t(exp0)] == Keep::resident && wp.keep[size_t(exp1)] == Keep::streamed,
        "parts selector: expert group 0 resident, group 1 streamed");
  check(wp.keep[size_t(kv0)] == Keep::streamed && wp.keep[size_t(kv1)] == Keep::lent,
        "visits selector: visit 1 K/V lent, visit 0 streamed");
  check(wp.keep[size_t(rows0)] == Keep::streamed, "row results keep the default");
  check(wp.keep[size_t(staging)] == Keep::lent, "workspace alias: staging objects lent");

  // ring_visits is the owner's spelling of the same depth: ring of x visits is pull_ahead x - 1.  Depths beyond
  // a ring of 2 parse fine now that the executor waits on a pull_ahead + 1 event ring.
  check(plan::parse_hand_plan_json(R"({"shape": {"rows": 8}, "ring_visits": 3})", &plan, &err) &&
            plan.pull_ahead == 2,
        "ring_visits 3 parses as pull_ahead 2 (the executor event ring serves it): " + err);
  check(plan::parse_hand_plan_json(R"({"shape": {"rows": 8}, "pull_ahead": 2})", &plan, &err) &&
            plan.pull_ahead == 2,
        "pull_ahead 2 parses: " + err);
  check(plan::parse_hand_plan_json(R"({"shape": {"rows": 8}, "ring_visits": 2, "pull_ahead": 1})", &plan, &err) &&
            plan.pull_ahead == 1,
        "ring_visits 2 with pull_ahead 1 agree (a ring of 2)");

  // A graph left unresident is refused by name (a graph exists only on the device).
  ResourceManifest gm;
  const int graph = add(gm, "round graph", ObjectKind::graph, OwnerKind::region, 0, 25);
  gm.steps.push_back(step("s0", 0, {{graph, 0, 25, Access::read}}));
  check(plan::parse_hand_plan_json(
            R"({"shape": {"rows": 8}, "default_keep": "streamed", "rules": []})", &plan, &err),
        "a streamed-default plan parses");
  check(!plan::build_hand_plan_walk(plan, gm, &wp, &err), "a streamed graph is refused");
  check(contains(err, "round graph") && contains(err, "resident"), "the refusal names the graph object: " + err);

  // A kind this manifest does not carry, with no selector, matches nothing and is allowed (staging/workspace
  // and graph rules on a prefill manifest, as in tools/plans/inkling2-32k-ring2.json).
  check(plan::parse_hand_plan_json(
            R"({"shape": {"rows": 8}, "rules": [{"kind": "graph", "keep": "resident"}, {"kind": "staging", "keep": "lent"}]})",
            &plan, &err) &&
            plan::build_hand_plan_walk(plan, three_layers(), &wp, &err),
        "kind-only rules over absent kinds match nothing, allowed (" + err + ")");
}

void parse_and_build_errors() {
  HandPlan plan;
  plan::WalkPlan wp;
  std::string err;
  const ResourceManifest m = three_layers();

  check(!plan::parse_hand_plan_json("{", &plan, &err) && contains(err, "parse"),
        "bad JSON is refused: " + err);
  check(!plan::parse_hand_plan_json(R"({"shape": {"rows": 8}, "bogus": 1})", &plan, &err) &&
            contains(err, "bogus"),
        "an unknown top-level key is refused by name: " + err);
  check(!plan::parse_hand_plan_json(
            R"({"shape": {"rows": 8}, "rules": [{"kind": "bogus_kind", "keep": "resident"}]})", &plan, &err) &&
            contains(err, "bogus_kind"),
        "an unknown kind is refused by name: " + err);
  check(!plan::parse_hand_plan_json(R"({"shape": {"rows": 8}, "pull_ahead": 0})", &plan, &err) &&
            contains(err, "pull_ahead"),
        "pull_ahead 0 is refused: " + err);
  check(!plan::parse_hand_plan_json(R"({"shape": {"order": "layer_by_layer"}})", &plan, &err) &&
            contains(err, "rows"),
        "a shape without rows is refused: " + err);
  check(!plan::parse_hand_plan_json(R"({"shape": {"rows": 8, "order": "sideways"}})", &plan, &err) &&
            contains(err, "sideways"),
        "an unknown order is refused by name: " + err);
  check(!plan::parse_hand_plan_json(
            R"({"shape": {"rows": 8}, "rules": [{"kind": "dense_weights", "keep": "kept"}]})", &plan, &err) &&
            contains(err, "keep"),
        "an unknown keep is refused: " + err);

  const auto builds = [&](const char* json) {
    return plan::parse_hand_plan_json(json, &plan, &err) && plan::build_hand_plan_walk(plan, m, &wp, &err);
  };
  check(!builds(R"({"shape": {"rows": 8}, "rules": [{"kind": "dense_weights", "layers": [99], "keep": "resident"}]})") &&
            contains(err, "99") && contains(err, "dense_weights"),
        "an unknown layer is refused by name: " + err);
  check(!builds(R"({"shape": {"rows": 8}, "rules": [{"kind": "kv_exact", "visits": [7], "keep": "lent"}]})") &&
            contains(err, "visit 7"),
        "an unknown visit is refused by name: " + err);
  check(!builds(R"({"shape": {"rows": 8}, "rules": [{"kind": "dense_weights", "parts": [3], "keep": "resident"}]})") &&
            contains(err, "part 3"),
        "an unknown part is refused by name: " + err);
}

ManifestRequest req_of(int rows, ManifestOrder order, int sub_rows, int pass_rows) {
  ManifestRequest r;
  r.phase = ManifestPhase::prefill;
  r.rows = rows;
  r.pass_rows = pass_rows;
  r.order = order;
  r.sub_rows = sub_rows;
  return r;
}

void shape_mismatch_refusals() {
  HandPlan plan;
  std::string err;
  check(plan::parse_hand_plan_json(
            R"({"shape": {"rows": 32768, "order": "layer_by_layer", "sub_rows": 8192}})", &plan, &err),
        "the sub-8192 shape parses");
  check(plan::check_hand_plan_shape(plan, req_of(32768, ManifestOrder::layer_by_layer, 8192, 32768), &err),
        "the same shape passes (" + err + ")");
  check(!plan::check_hand_plan_shape(plan, req_of(16384, ManifestOrder::layer_by_layer, 8192, 16384), &err) &&
            contains(err, "32768") && contains(err, "16384"),
        "different rows refuse their shape mismatch by name: " + err);
  check(!plan::check_hand_plan_shape(plan, req_of(32768, ManifestOrder::pass_by_pass, 0, 32768), &err) &&
            contains(err, "sub_rows=8192"),
        "different sub-batching refuses: " + err);
  check(!plan::check_hand_plan_shape(plan, req_of(32768, ManifestOrder::layer_by_layer, 8192, 8192), &err),
        "a different pass width refuses: " + err);

  // One sub-batch a visit is the same steps in either order (the ring-2 plan's shape).
  check(plan::parse_hand_plan_json(
            R"({"shape": {"rows": 32768, "order": "layer_by_layer", "sub_rows": 32768}})", &plan, &err),
        "the ring-2 shape parses");
  check(plan::check_hand_plan_shape(plan, req_of(32768, ManifestOrder::pass_by_pass, 0, 32768), &err),
        "layer_by_layer sub_rows=rows matches a pass_by_pass request (one slice a visit) (" + err + ")");
  check(plan::check_hand_plan_shape(plan, req_of(32768, ManifestOrder::layer_by_layer, 32768, 32768), &err),
        "and matches itself");
  ManifestRequest decode = req_of(32768, ManifestOrder::pass_by_pass, 0, 32768);
  decode.phase = ManifestPhase::decode;
  check(!plan::check_hand_plan_shape(plan, decode, &err) && contains(err, "decode"),
        "a decode request refuses a prefill plan shape: " + err);

  // Solved plans with pass_rows < rows split the prompt into ceil(rows / pass_rows) per-pass executions.
  HandPlan chunked;
  check(plan::parse_hand_plan_json(
            R"({"shape": {"rows": 32768, "pass_rows": 8192, "order": "layer_by_layer", "sub_rows": 4096}})",
            &chunked, &err),
        "pass_rows < rows shape parses");
  ManifestRequest base_req;
  base_req.context = 33280;
  const ManifestRequest chunked_req = plan::hand_plan_request(chunked, base_req);
  check(chunked_req.rows == 32768 && chunked_req.pass_rows == 8192 &&
            chunked_req.order == ManifestOrder::layer_by_layer && chunked_req.sub_rows == 4096,
        "hand_plan_request preserves request rows and per-pass pass_rows/sub_rows");
  check(plan::check_hand_plan_shape(chunked, chunked_req, &err),
        "pass_rows < rows request passes shape check (" + err + ")");
  check(plan::check_hand_plan_shape(chunked, req_of(32768, ManifestOrder::layer_by_layer, 4096, 8192), &err),
        "explicit pass_rows < rows request matches (" + err + ")");
  check(!plan::check_hand_plan_shape(chunked, req_of(32768, ManifestOrder::layer_by_layer, 4096, 16384), &err) &&
            contains(err, "pass_rows=8192"),
        "pass_rows < rows refuses mismatched pass_rows: " + err);
  check(!plan::check_hand_plan_shape(chunked, req_of(16384, ManifestOrder::layer_by_layer, 4096, 8192), &err) &&
            contains(err, "32768"),
        "pass_rows < rows refuses mismatched total prompt rows: " + err);
  check(!plan::check_hand_plan_shape(chunked, req_of(32768, ManifestOrder::layer_by_layer, 8192, 8192), &err) &&
            contains(err, "sub_rows=4096"),
        "pass_rows < rows refuses mismatched sub_rows: " + err);
}

void pull_ahead_priced_by_hand() {
  const ResourceManifest m = three_layers();

  plan::WalkPlan p1 = plan::keep_everything(m, Keep::streamed);
  check(p1.pull_ahead == 1, "the walk plan default is pull_ahead 1 (a ring of 2)");
  const auto r1 = plan::walk(m, p1);
  check(r1.valid && r1.steps[0].live_bytes == 210 && r1.steps[1].live_bytes == 220 &&
            r1.steps[2].live_bytes == 130,
        "pull_ahead 1: own weights + next layer's prefetch + workspace, by hand 210/220/130");
  check(r1.peak_step == 1 && r1.peak_bytes == 220, "pull_ahead 1 peak 220 at step 1");
  check(r1.steps[0].pull_for_next.size() == 1 && r1.steps[0].pull_for_next[0].object == 1 &&
            r1.steps[1].pull_for_next.size() == 1 && r1.steps[1].pull_for_next[0].object == 2,
        "pull_ahead 1 issues each pull one step ahead");
  check(r1.pull_before_first.size() == 1 && r1.pull_before_first[0].object == 0,
        "pull_ahead 1 pulls layer 0 before the first step");
  check(r1.host_bytes_ever_needed == 300, "pull_ahead 1 host bytes: the three streamed layers, 300");

  // pull_ahead 2, by hand: layer 1 is pulled before step 0 and live during step 0; layer 2 is pulled during
  // step 0 and live during steps 0 and 1.
  plan::WalkPlan p2 = p1;
  p2.pull_ahead = 2;
  const auto r2 = plan::walk(m, p2);
  check(r2.valid && r2.steps[0].live_bytes == 310 && r2.steps[1].live_bytes == 220 &&
            r2.steps[2].live_bytes == 130,
        "pull_ahead 2: step 0 also holds layers 1 and 2 prefetched, by hand 310/220/130");
  check(r2.peak_step == 0 && r2.peak_bytes == 310, "pull_ahead 2 peak 310 at step 0 (the earlier pull stays live)");
  check(r2.steps[0].prefetch_bytes == 200 && r2.steps[1].prefetch_bytes == 100,
        "pull_ahead 2 prefetch bytes by hand: 200 then 100");
  bool layer1_before_first = false;
  for (const auto& piece : r2.pull_before_first) layer1_before_first |= piece.object == 1;
  check(r2.pull_before_first.size() == 2 && layer1_before_first,
        "pull_ahead 2 pulls layers 0 and 1 before the first step");
  check(r2.steps[0].pull_for_next.size() == 1 && r2.steps[0].pull_for_next[0].object == 2 &&
            r2.steps[1].pull_for_next.empty(),
        "pull_ahead 2 issues layer 2's pull at step 0, still live at step 1");
  check(r2.h2d_total == 300 && r2.host_bytes_ever_needed == 300,
        "pull_ahead 2 moves the same bytes, only earlier (300 H2D, 300 host-backed)");
  check(!plan::walk(m, plan::WalkPlan{p1.keep, {}, 0}).valid, "pull_ahead 0 is refused by the walk");
}

void fit_refusals_name_the_peak() {
  const ResourceManifest m = three_layers();
  plan::WalkOptions detail;
  detail.detail = true;
  const auto wr = plan::walk(m, plan::keep_everything(m, Keep::streamed), detail);
  check(wr.valid && wr.peak_bytes == 220 && wr.host_bytes_ever_needed == 300 && wr.host_peak_bytes == 300,
        "the toy walk's peak and host bytes for the fit checks (weights live whole-pass, so peak == ever)");
  // Default held_granule_bytes is 2 MiB: the pre-mapped transient arena rounds up to 1 granule (2 MiB).
  const uint64_t gran = plan::kLegacyVmmGranuleBytes;
  check(wr.held_peak_bytes == gran, "held_peak_bytes rounds the unified transient arena to 2 MiB granules");

  std::string err;
  check(plan::check_hand_plan_fit(wr, m, gran, 300, &err), "an exact held-VRAM budget fits (" + err + ")");
  check(!plan::check_hand_plan_fit(wr, m, 220, 300, &err),
        "logical peak alone (220 B) refuses when held VRAM is 2 MiB");
  check(!plan::check_hand_plan_fit(wr, m, gran - 1, 300, &err), "one byte under the held-VRAM budget refuses");
  check(contains(err, "step ") && contains(err, "peak held") && contains(err, "220 bytes") &&
            contains(err, "shortfall 1 bytes"),
        "the device refusal names peak step, held peak, logical peak and shortfall: " + err);
  check(contains(err, "dense_weights") && contains(err, "workspace"),
        "and what is live at the peak step: " + err);
  check(!plan::check_hand_plan_fit(wr, m, gran, 299, &err), "one byte over the pinned budget refuses");
  check(contains(err, "pinned") && contains(err, "300 bytes") && contains(err, "299 bytes") &&
            contains(err, "shortfall 1 bytes"),
        "the pinned refusal names need, budget and shortfall: " + err);
  check(plan::check_hand_plan_fit(wr, m, 0, 0, &err), "a 0 budget is unchecked");
  {  // Only private pageable copies count against available RAM, not file-backed bytes or the pinned cap.
    plan::WalkResult pw = wr;
    pw.pageable_bytes = 500;
    // Use held_granule_bytes = 2 MiB (plan::kLegacyVmmGranuleBytes) or walk granule here; private pageable
    // counts against net RAM budget (after crediting legacy_freed).
    pw.private_pageable_bytes = 500;
    check(plan::check_hand_plan_fit(pw, m, gran, 300, &err, 500), "private pageable bytes exactly at the RAM budget fit");
    check(!plan::check_hand_plan_fit(pw, m, gran, 300, &err, 499), "one byte over the RAM budget refuses");
    check(contains(err, "private pageable") && contains(err, "500 bytes") && contains(err, "499 bytes") &&
              contains(err, "shortfall 1 bytes"),
          "the RAM refusal names private pageable bytes, available RAM and shortfall: " + err);
    check(plan::check_hand_plan_fit(pw, m, gran, 300, &err, 200, 300),
          "legacy bytes freed by migration credit against final private bytes (500 - 300 <= 200)");
    check(!plan::check_hand_plan_fit(pw, m, gran, 300, &err, 199, 300),
          "net need exceeding available RAM refuses even after crediting legacy freed bytes");
    check(contains(err, "legacy freed 300 bytes") && contains(err, "net need 200 bytes") &&
              contains(err, "shortfall 1 bytes"),
          "net RAM refusal names final private, legacy freed, net need, available, shortfall: " + err);
    check(plan::check_hand_plan_fit(pw, m, gran, 300, &err, 0), "a 0 RAM budget is unchecked");
    pw.private_pageable_bytes = 0;
    check(plan::check_hand_plan_fit(pw, m, gran, 300, &err, 100),
          "file-backed pageable bytes (private_pageable_bytes == 0) fit inside small RAM budget");
  }
  {  // Pinned session union forces decode host_read keys pinned across prefill and refuses host_read+pageable rules.
    plan::HandPlan hp;
    hp.rules.push_back({ObjectKind::dense_weights, Keep::streamed, false, 0, true, plan::HostTier::pageable, true, {0}});
    plan::WalkPlan wp;
    check(plan::build_hand_plan_walk(hp, m, &wp, &err), "valid pageable rule builds (" + err + ")");
    const uint64_t l0_key = m.objects[0].key ? m.objects[0].key
                                             : interfaces::default_object_key(m.objects[0].kind, m.objects[0].owner, m.objects[0].part);
    std::unordered_set<uint64_t> pinned_union{l0_key};
    plan::apply_pinned_object_keys(m, pinned_union, &wp);
    check(wp.host_pageable[0] == 0, "apply_pinned_object_keys forces decode host_read object to pinned");

    plan::HandPlan bad_hp;
    bad_hp.rules.push_back({ObjectKind::dense_weights, Keep::host_read, false, 0, true, plan::HostTier::pageable});
    plan::WalkPlan bad_wp;
    check(!plan::build_hand_plan_walk(bad_hp, m, &bad_wp, &err),
          "host_read paired with host=pageable refuses in build_hand_plan_walk");
  }
}

// Inkling-2's manifest builder on a small synthetic layout (inkling2_manifest_test's: 2 prelude layers, 2 core
// layers run 3 times, 1 coda layer: 9 visits), at the ring-2 plan's own 32768 rows.
flyx::models::inkling2::Layout small_inkling_layout() {
  using namespace flyx::models::inkling2;
  Layout L;
  L.hidden = 64;
  L.vocab = 100;
  L.core_start = 2;
  L.core_end = 4;
  L.n_passes = 3;
  L.dense_bytes.assign(5, 1000);
  L.expert_bytes.assign(5, 16000);
  L.embed_bytes = 5000;
  L.head_bytes = 6000;
  auto visit = [&](int layer, int pass, bool push, int window, int loop) {
    VisitShape v;
    v.physical_layer = layer;
    v.pass = pass;
    v.res_push = push;
    v.window = window;
    v.loop_rank = loop;
    v.n_heads = 4, v.n_kv = 2, v.head_dim = 16, v.d_rel = 4, v.conv = 4;
    v.n_experts = 16, v.top_k = 2, v.inter = 32;
    L.visits.push_back(v);
  };
  visit(0, 0, true, 8, 0);
  visit(1, 0, false, 0, 0);
  for (int pass = 0; pass < 3; ++pass) {
    visit(2, pass, pass == 0, 8, pass > 0 ? 2 : 0);
    visit(3, pass, false, 0, pass > 0 ? 2 : 0);
  }
  visit(4, 0, true, 0, 0);
  return L;
}

void print_peak_breakdown(const char* what, const ResourceManifest& m, const plan::WalkResult& wr) {
  std::printf("%s: peak %llu bytes (%.1f MiB) at step %d", what, static_cast<unsigned long long>(wr.peak_bytes),
              double(wr.peak_bytes) / double(1ull << 20), wr.peak_step);
  if (wr.peak_step >= 0 && size_t(wr.peak_step) < m.steps.size())
    std::printf(" ('%s')", m.steps[size_t(wr.peak_step)].name.c_str());
  std::printf("\n");
  if (wr.peak_step < 0 || size_t(wr.peak_step) >= wr.steps.size()) return;
  const auto& w = wr.steps[size_t(wr.peak_step)];
  std::printf("%s: at the peak step resident %llu, lent %llu, streamed %llu, prefetch %llu, workspace %llu bytes; "
              "host-backed %llu bytes\n",
              what, static_cast<unsigned long long>(w.resident_bytes),
              static_cast<unsigned long long>(w.lent_bytes), static_cast<unsigned long long>(w.streamed_bytes),
              static_cast<unsigned long long>(w.prefetch_bytes),
              static_cast<unsigned long long>(w.workspace_bytes),
              static_cast<unsigned long long>(wr.host_bytes_ever_needed));
  std::map<std::string, uint64_t> by_kind;
  for (const auto& item : w.live)
    by_kind[item.object < 0 ? "workspace" : plan::hand_plan_object_kind_name(item.kind)] += item.bytes;
  for (const auto& [kind, bytes] : by_kind)
    std::printf("%s: live at peak, %-18s %llu bytes (%.1f MiB)\n", what, kind.c_str(),
                static_cast<unsigned long long>(bytes), double(bytes) / double(1ull << 20));
}

void ring2_on_inkling_manifest(const std::string& plans_dir) {
  std::string err;
  HandPlan ring2, sub8192;
  check(plan::load_hand_plan_file(plans_dir + "/inkling2-32k-ring2.json", &ring2, &err),
        "tools/plans/inkling2-32k-ring2.json loads (" + err + ")");
  check(ring2.shape.rows == 32768 && ring2.shape.order == ManifestOrder::layer_by_layer &&
            ring2.shape.sub_rows == 32768 && ring2.pull_ahead == 1,
        "ring-2: one 32768-row layer-by-layer pass, no sub-batching, pull_ahead 1 (a ring of 2)");
  check(plan::load_hand_plan_file(plans_dir + "/inkling2-32k-sub8192-floor.json", &sub8192, &err),
        "tools/plans/inkling2-32k-sub8192-floor.json loads (" + err + ")");
  check(sub8192.shape.rows == 32768 && sub8192.shape.sub_rows == 8192 && sub8192.pull_ahead == 1,
        "sub-8192 floor: 32768 rows in 8192-row sub-batches, pull_ahead 1");
  HandPlan pageable;
  check(plan::load_hand_plan_file(plans_dir + "/inkling2-32k-ring2-pageable.json", &pageable, &err),
        "tools/plans/inkling2-32k-ring2-pageable.json loads (" + err + ")");
  check(pageable.pull_ahead == 1 && pageable.stage_ahead == 2,
        "ring-2 pageable: pull_ahead 1 (device ring of 2), stage_ahead 2");

  ManifestRequest base;
  base.context = 33280;  // the step-1 walk's context for a 32768-row prompt
  const ManifestRequest ring_req = plan::hand_plan_request(ring2, base);
  check(plan::check_hand_plan_shape(ring2, ring_req, &err), "ring-2's shape is its request's shape (" + err + ")");
  check(!plan::check_hand_plan_shape(ring2, plan::hand_plan_request(sub8192, base), &err),
        "ring-2 refuses the sub-8192 shape: " + err);

  {
    const ResourceManifest m = flyx::models::inkling2::build_manifest(small_inkling_layout(), ring_req);
    check(!m.objects.empty() && m.visits == 9, "the Inkling manifest at 32768 rows (9 visits, synthetic layout)");
    plan::WalkPlan wp;
    check(plan::build_hand_plan_walk(ring2, m, &wp, &err), "ring-2 builds on the Inkling manifest (" + err + ")");
    bool all_streamed = wp.pull_ahead == 1;
    for (size_t i = 0; i < m.objects.size(); ++i) {
      const Keep want = m.objects[i].kind == ObjectKind::staging   ? Keep::lent
                        : m.objects[i].kind == ObjectKind::graph   ? Keep::resident
                                                                   : Keep::streamed;
      // This manifest declares no staging or graph objects (prefill, no gather/ring), so want is streamed
      // throughout; the workspace rule still applies the moment a manifest carries staging objects.
      all_streamed &= wp.keep[i] == want;
    }
    check(all_streamed, "ring-2 is the floor placement here: everything streamed (staging lent, graph resident "
                         "where a manifest declares them)");
    plan::WalkOptions detail;
    detail.detail = true;
    const auto wr = plan::walk(m, wp, detail);
    const auto floor_wr = plan::walk(m, plan::floor_plan(m));
    check(wr.valid && floor_wr.valid, "both walks are valid on the Inkling manifest");
    check(wr.peak_bytes == floor_wr.peak_bytes && wr.peak_step == floor_wr.peak_step,
          "ring-2's peak equals the walk's own number for that placement");
    print_peak_breakdown("hand_plan_test inkling2(synthetic layout) ring-2", m, wr);
    const ManifestRequest sub_req = plan::hand_plan_request(sub8192, base);
    const ResourceManifest subm = flyx::models::inkling2::build_manifest(small_inkling_layout(), sub_req);
    plan::WalkPlan sub_wp;
    check(plan::build_hand_plan_walk(sub8192, subm, &sub_wp, &err), "sub-8192 floor builds (" + err + ")");
    const auto sub_wr = plan::walk(subm, sub_wp);
    const auto sub_floor_wr = plan::walk(subm, plan::floor_plan(subm));
    check(sub_wr.valid && sub_wr.peak_bytes == sub_floor_wr.peak_bytes,
          "sub-8192 floor's peak equals floor_plan's at that sub-batch");
    check(sub_wr.steps.size() > wr.steps.size(), "sub-8192 has more steps than the one-batch ring-2");
    {  // The pageable variant on the same synthetic manifest: weights pageable, stages emitted ahead of pulls.
      plan::WalkPlan pwp;
      check(plan::build_hand_plan_walk(pageable, m, &pwp, &err), "pageable ring-2 builds (" + err + ")");
      bool weights_pageable = pwp.stage_ahead == 2;
      for (size_t i = 0; i < m.objects.size(); ++i) {
        const auto k = m.objects[i].kind;
        const bool w = k == ObjectKind::dense_weights || k == ObjectKind::expert_group ||
                       k == ObjectKind::embed_weights || k == ObjectKind::head_weights;
        weights_pageable &= !w || (pwp.host_pageable.size() == m.objects.size() && pwp.host_pageable[i] == 1);
      }
      check(weights_pageable, "pageable ring-2: every weight object's host tier is pageable");
      plan::WalkOptions popt;
      popt.stage_bw_bytes_per_ms = 27700000.0;
      const auto pwr = plan::walk(m, pwp, popt);
      check(pwr.valid && pwr.pageable_bytes > 0 && pwr.stage_ring_bytes > 0 && pwr.stage_ms_total > 0.0,
            "pageable ring-2 walk stages and prices its pulls");
      const auto pflat = plan::flatten_resource_plan(m, pwr, ring_req, 0, nullptr, &pwp);
      const uint64_t sim_peak =
          plan::simulate_flat_plan_held_peak(*pflat.c_plan(), ~0u, plan::kLegacyVmmGranuleBytes);
      check(pwr.held_peak_bytes == sim_peak,
            "synthetic ring-2-pageable walk held_peak_bytes equals backend publish sim byte-for-byte");
      std::string fit_err;
      check(plan::check_hand_plan_fit(pwr, m, pwr.held_peak_bytes, 0, &fit_err),
            "synthetic ring-2-pageable fits at exact held_peak_bytes (" + fit_err + ")");
      check(!plan::check_hand_plan_fit(pwr, m, pwr.held_peak_bytes - 1, 0, &fit_err),
            "synthetic ring-2-pageable refuses 1 byte under held_peak_bytes");
      std::printf("hand_plan_test inkling2(synthetic) ring-2-pageable: logical peak %llu B, held peak %llu B "
                  "(sim %llu B), pinned host peak %llu B (step %d, ring %llu B), pageable %llu B, stage %.3f ms\n",
                  (unsigned long long)pwr.peak_bytes, (unsigned long long)pwr.held_peak_bytes,
                  (unsigned long long)sim_peak, (unsigned long long)pwr.host_peak_bytes, pwr.host_peak_step,
                  (unsigned long long)pwr.stage_ring_bytes, (unsigned long long)pwr.pageable_bytes,
                  pwr.stage_ms_total);
    }
  }

  // The real model, when the caller names one: its own manifest at the ring-2 shape, priced by the same walk.
  if (const char* model_path = std::getenv("FLYX_HAND_PLAN_MODEL"); model_path && *model_path) {
    ModelFile file;
    check(file.open(model_path, &err), std::string("the real model file opens (") + err + ")");
    interfaces::ModelOptions mo;
    mo.speculative = false;
    mo.vision = false;
    auto opened = interfaces::open_model(file, mo, &err);
    check(opened != nullptr, "the real model opens (" + err + ")");
    if (opened) {
      const ResourceManifest m = opened->resource_manifest(ring_req);
      check(!m.objects.empty(), "the real Inkling manifest is declared");
      plan::WalkPlan wp;
      check(plan::build_hand_plan_walk(ring2, m, &wp, &err), "ring-2 builds on the real manifest (" + err + ")");
      plan::WalkOptions detail;
      detail.detail = true;
      const auto wr = plan::walk(m, wp, detail);
      const auto floor_wr = plan::walk(m, plan::floor_plan(m));
      check(wr.valid && floor_wr.valid, "the real-manifest walks are valid");
      check(wr.peak_bytes == floor_wr.peak_bytes && wr.peak_step == floor_wr.peak_step,
            "ring-2's peak on the real manifest equals the walk's own number for that placement");
      print_peak_breakdown("hand_plan_test inkling2(real model) ring-2", m, wr);
      {  // The pageable variant on the real manifest: report device peak, pinned host peak and pageable bytes.
        plan::WalkPlan pwp;
        check(plan::build_hand_plan_walk(pageable, m, &pwp, &err), "pageable ring-2 builds on the real manifest (" + err + ")");
        plan::WalkOptions popt;
        popt.detail = true;
        popt.stage_bw_bytes_per_ms = 27700000.0;  // measured one-thread pageable->pinned bandwidth (home)
        const auto pwr = plan::walk(m, pwp, popt);
        check(pwr.valid, "pageable ring-2 walk is valid on the real manifest");
        const auto pflat = plan::flatten_resource_plan(m, pwr, ring_req, 0, nullptr, &pwp);
        const uint64_t sim_peak =
            plan::simulate_flat_plan_held_peak(*pflat.c_plan(), ~0u, plan::kLegacyVmmGranuleBytes);
        check(pwr.held_peak_bytes == sim_peak,
              "real ring-2-pageable walk held_peak_bytes equals backend publish sim byte-for-byte");
        std::printf("hand_plan_test inkling2(real model) ring-2-pageable (all pageable): logical peak %llu B (step %d), "
                    "held peak %llu B (step %d, sim %llu B, arena %llu B, waste %llu B), pinned host peak %llu B "
                    "(step %d, ring %llu B), pageable %llu B, private_pageable %llu B, stage %.1f ms\n",
                    (unsigned long long)pwr.peak_bytes, pwr.peak_step, (unsigned long long)pwr.held_peak_bytes,
                    pwr.held_peak_step, (unsigned long long)sim_peak, (unsigned long long)pwr.stream_arena_bytes,
                    (unsigned long long)pwr.arena_packing_waste_bytes, (unsigned long long)pwr.host_peak_bytes,
                    pwr.host_peak_step, (unsigned long long)pwr.stage_ring_bytes,
                    (unsigned long long)pwr.pageable_bytes, (unsigned long long)pwr.private_pageable_bytes,
                    pwr.stage_ms_total);
        // Also simulate default decode host_read union (embed + L20-23 parts 3..15 pinned) to show session pinned peak.
        std::unordered_set<uint64_t> dec_pinned;
        for (const auto& o : m.objects) {
          if (o.kind == ObjectKind::embed_weights ||
              (o.kind == ObjectKind::expert_group && o.owner.index >= 20 && o.expert_first >= 24)) {
            dec_pinned.insert(o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part));
          }
        }
        plan::WalkPlan uwp = pwp;
        plan::apply_pinned_object_keys(m, dec_pinned, &uwp);
        const auto uwr = plan::walk(m, uwp, popt);
        check(uwr.valid, "pageable ring-2 session-union walk is valid on the real manifest");
        std::printf("hand_plan_test inkling2(real model) ring-2-pageable (session pinned union): device peak %llu B (step %d), "
                    "pinned host peak %llu B (step %d, ring %llu B), pageable %llu B, private_pageable %llu B, "
                    "stage %.1f ms\n",
                    (unsigned long long)uwr.peak_bytes, uwr.peak_step, (unsigned long long)uwr.host_peak_bytes,
                    uwr.host_peak_step, (unsigned long long)uwr.stage_ring_bytes,
                    (unsigned long long)uwr.pageable_bytes, (unsigned long long)uwr.private_pageable_bytes,
                    uwr.stage_ms_total);
        std::printf("hand_plan_test inkling2(real model) ring-2-pageable: pinned peak by kind dense=%llu experts=%llu "
                    "embed=%llu head=%llu kv=%llu rows=%llu staging=%llu\n",
                    (unsigned long long)pwr.host_peak_by_kind[size_t(ObjectKind::dense_weights)],
                    (unsigned long long)pwr.host_peak_by_kind[size_t(ObjectKind::expert_group)],
                    (unsigned long long)pwr.host_peak_by_kind[size_t(ObjectKind::embed_weights)],
                    (unsigned long long)pwr.host_peak_by_kind[size_t(ObjectKind::head_weights)],
                    (unsigned long long)pwr.host_peak_by_kind[size_t(ObjectKind::kv_exact)],
                    (unsigned long long)pwr.host_peak_by_kind[size_t(ObjectKind::row_result)],
                    (unsigned long long)pwr.host_peak_by_kind[size_t(ObjectKind::staging)]);
        // Composition test on the real Inkling-2-Mini manifest covering all three host-copy rules:
        // (1) Session-resident weights (L0-L3 resident in both prefill & decode) get zero host copy;
        // (2) A prefill-resident weight evicted by decode (L4 moves_off_device_in_other_phase=1) gets a host
        //     copy following its plan tier (pageable -> private_pageable_bytes);
        // (3) Decode host_read objects (embed + L20-23 cold experts) stay pinned via apply_pinned_object_keys,
        //     and check_hand_plan_fit charges only net private bytes (private - min(private, legacy_freed)).
        {
          plan::WalkPlan comp = pwp;
          comp.moves_off_device_in_other_phase.assign(m.objects.size(), 0);
          uint64_t stayed_res_bytes = 0;
          uint64_t evicted_res_bytes = 0;
          for (const auto& o : m.objects) {
            if (o.owner.kind == OwnerKind::layer && o.owner.index >= 0 && o.owner.index <= 3 &&
                (o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::expert_group)) {
              comp.keep[size_t(o.id)] = Keep::resident;
              stayed_res_bytes += o.bytes;
            } else if (o.owner.kind == OwnerKind::layer && o.owner.index == 4 &&
                       (o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::expert_group)) {
              comp.keep[size_t(o.id)] = Keep::resident;
              comp.moves_off_device_in_other_phase[size_t(o.id)] = 1;
              comp.host_pageable[size_t(o.id)] = 1;
              evicted_res_bytes += o.bytes;
            }
          }
          plan::apply_pinned_object_keys(m, dec_pinned, &comp);
          const auto cwr = plan::walk(m, comp, popt);
          check(cwr.valid, "real-manifest 3-rule host-copy composition walk is valid");
          check(stayed_res_bytes > 0 && evicted_res_bytes > 0 &&
                    cwr.other_phase_host_bytes == evicted_res_bytes,
                "real manifest: session-resident L0-3 get 0 host copy while other-phase-evicted L4 gets exact host copy");
          const uint64_t expected_priv = uwr.private_pageable_bytes - stayed_res_bytes;
          check(cwr.private_pageable_bytes == expected_priv,
                "real manifest: composition keeps L4 private-pageable, L0-3 host-free, and decode host_read pinned");
          const uint64_t dev_ok = cwr.held_peak_bytes;
          const uint64_t pin_ok = cwr.host_peak_bytes;
          const uint64_t legacy_freed = 8ull << 30;
          const uint64_t net_priv = cwr.private_pageable_bytes - std::min(cwr.private_pageable_bytes, legacy_freed);
          check(plan::check_hand_plan_fit(cwr, m, dev_ok, pin_ok, &err, net_priv, legacy_freed),
                "real manifest: net private RAM fit passes at exact net_priv with legacy_freed credit (" + err + ")");
          check(!plan::check_hand_plan_fit(cwr, m, dev_ok, pin_ok, &err, net_priv - 1, legacy_freed),
                "real manifest: net private RAM fit refuses at net_priv - 1");
        }
      }
    }
  } else {
    std::printf("hand_plan_test: FLYX_HAND_PLAN_MODEL unset; the real-model ring-2 walk is skipped (the "
                "synthetic-layout Inkling manifest above still ran)\n");
  }
}

void prefill_budgets_and_reserve_fit() {
  constexpr uint64_t kMiB = 1ull << 20;
  constexpr uint64_t kGiB = 1ull << 30;
  // On a VMM piece backend reporting its live WDDM/allocator reserve floor, paged_prefill_device_reserve
  // uses live_reserve_floor directly without adding un-derived total/40 or +64 MiB fixed margins.
  check(plan::paged_prefill_device_reserve(16 * kGiB, false, -1, 256 * kMiB, 2 * kMiB) == 256 * kMiB,
        "VMM backend with 256 MiB piece floor keeps 256 MiB (no un-derived total/40 margin)");
  check(plan::paged_prefill_device_reserve(16 * kGiB, true, -1, 672636928ull, 2 * kMiB) == 672636928ull,
        "VMM backend with 641.5 MiB DXGI WDDM reserve keeps 641.5 MiB (no +64 MiB margin)");
  check(plan::paged_prefill_device_reserve(16 * kGiB, false, int64_t(1024 * kMiB), 256 * kMiB, 2 * kMiB) ==
            1024 * kMiB,
        "explicit --vram-reserve above floor is honored");
  check(plan::paged_prefill_device_reserve(16 * kGiB, false, int64_t(128 * kMiB), 256 * kMiB, 2 * kMiB) ==
            256 * kMiB,
        "explicit --vram-reserve below floor clamps up to live_reserve_floor");

  // One source of truth: any plan whose held_peak_bytes <= budgets.device_bytes leaves at least carried_workspace
  // room above reserve at lower_prefill. Model Home WDDM numbers: NVML total 15994.5 MiB, free_with_pool =
  // 719822848 B (686.48 MiB) + 14818 MiB, unbudgeted WDDM reserve = 672636928 B (641.48 MiB -> 45.00 MiB DXGI room
  // left above 14818 MiB), carried workspace = 2 MiB, pending unpaged session = 128 MiB.
  plan::PrefillBudgetInputs home_in;
  home_in.device_total_bytes = 16302ull * kMiB;
  home_in.device_free_bytes = 719822848ull + (128 * kMiB) + (14818ull * kMiB);
  home_in.device_reserve_floor_bytes = 672636928ull;
  home_in.device_granularity_bytes = 2 * kMiB;
  home_in.pending_unpaged_session_device_bytes = 128 * kMiB;
  home_in.pending_prefill_carried_device_bytes = 2 * kMiB;
  home_in.pinned_cap_bytes = 15000ull * kMiB;
  home_in.pinned_usage_bytes = 100 * kMiB;
  home_in.reclaimable_pinned_bytes = 40 * kMiB;
  home_in.pending_session_pinned_host_bytes = 60 * kMiB;
  home_in.ram_available_bytes = 16 * kGiB;
  home_in.legacy_freed_host_bytes = 12 * kGiB;
  const plan::PrefillBudgets b = plan::compute_prefill_budgets(home_in);
  const uint64_t expected_dev = (14818ull * kMiB) + 47185920ull - (2 * kMiB);
  check(b.device_bytes == expected_dev, "compute_prefill_budgets leaves exact carried workspace above DXGI budget");
  check(b.pinned_bytes == (15000ull * kMiB) - (60 * kMiB + 60 * kMiB),
        "compute_prefill_budgets credits reclaimable pinned weights and deducts non-weight + pending session pinned");
  check(b.ram_bytes == 28 * kGiB - (60 * kMiB),
        "compute_prefill_budgets credits legacy freed host bytes and deducts pending session pinned");

  const ResourceManifest m = three_layers();
  plan::WalkPlan wp = plan::floor_plan(m);
  wp.keep = {Keep::streamed, Keep::streamed, Keep::streamed};
  plan::WalkResult wr = plan::walk(m, wp);
  wr.held_peak_bytes = b.device_bytes;
  wr.host_peak_bytes = 200;
  wr.private_pageable_bytes = 300;
  std::string err;
  check(plan::check_hand_plan_fit(wr, m, b, &err), "unified PrefillBudgets overload accepts exact fit (" + err + ")");
  plan::PrefillBudgets tight_ram = b;
  tight_ram.ram_bytes = 499;  // 200 pinned + 300 private pageable = 500 > 499
  check(!plan::check_hand_plan_fit(wr, m, tight_ram, &err) && contains(err, "shortfall 1 bytes"),
        "unified PrefillBudgets overload rejects joint pinned+private pageable RAM over 499 B: " + err);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string plans_dir = argc > 1 ? argv[1] : "tools/plans";
  parse_rules_and_precedence();
  parse_and_build_errors();
  shape_mismatch_refusals();
  pull_ahead_priced_by_hand();
  fit_refusals_name_the_peak();
  prefill_budgets_and_reserve_fit();
  ring2_on_inkling_manifest(plans_dir);
  return test::finish("hand_plan_test");
}
