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
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hand_plan_export.h"
#include "core/plan/residency_solver.h"
#include "core/plan/walk_projection.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "tests/common/check.h"
#include "tests/common/held_peak_sim.h"
#include "tests/common/keep_everything.h"
#include "tests/common/one_pass_prompt.h"
#include "tests/models/inkling2_test_layout.h"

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

  plan::WalkPlan p1 = test::keep_everything(m, Keep::streamed);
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
  const auto wr = plan::walk(m, test::keep_everything(m, Keep::streamed), detail);
  check(wr.valid && wr.peak_bytes == 220 && wr.host_bytes_ever_needed == 300 && wr.host_peak_bytes == 300,
        "the toy walk's peak and host bytes for the fit checks (weights live whole-pass, so peak == ever)");
  // Default held_granule_bytes is 2 MiB: the pre-mapped transient arena rounds up to 1 granule (2 MiB).
  const uint64_t gran = plan::kLegacyVmmGranuleBytes;
  check(wr.held_peak_bytes == gran, "held_peak_bytes rounds the unified transient arena to 2 MiB granules");

  std::string err;
  auto budgets = [](uint64_t dev, uint64_t pin, uint64_t ram = 0) {
    plan::PrefillBudgets b;
    b.device_bytes = dev;
    b.pinned_bytes = pin;
    b.ram_bytes = ram;
    return b;
  };
  check(plan::check_hand_plan_fit(wr, m, budgets(gran, 300), &err), "an exact held-VRAM budget fits (" + err + ")");
  check(!plan::check_hand_plan_fit(wr, m, budgets(220, 300), &err),
        "logical peak alone (220 B) refuses when held VRAM is 2 MiB");
  check(!plan::check_hand_plan_fit(wr, m, budgets(gran - 1, 300), &err), "one byte under the held-VRAM budget refuses");
  check(contains(err, "step ") && contains(err, "peak held") && contains(err, "220 bytes") &&
            contains(err, "shortfall 1 bytes"),
        "the device refusal names peak step, held peak, logical peak and shortfall: " + err);
  check(contains(err, "dense_weights") && contains(err, "workspace"),
        "and what is live at the peak step: " + err);
  check(!plan::check_hand_plan_fit(wr, m, budgets(gran, 299), &err), "one byte over the pinned budget refuses");
  check(contains(err, "pinned") && contains(err, "300 bytes") && contains(err, "299 bytes") &&
            contains(err, "shortfall 1 bytes"),
        "the pinned refusal names need, budget and shortfall: " + err);
  check(plan::check_hand_plan_fit(wr, m, budgets(0, 0), &err), "a 0 budget is unchecked");
  {  // Only private pageable copies plus live pinned peak count against RAM, not file-backed bytes or the pinned cap.
    plan::WalkResult pw = wr;
    pw.pageable_bytes = 500;
    pw.private_pageable_bytes = 500;
    check(plan::check_hand_plan_fit(pw, m, budgets(gran, 300, 800), &err),
          "pinned peak (300) + private pageable (500) exactly at the RAM budget fits");
    check(!plan::check_hand_plan_fit(pw, m, budgets(gran, 300, 799), &err), "one byte over the RAM budget refuses");
    check(contains(err, "private pageable") && contains(err, "500 bytes") && contains(err, "799 bytes") &&
              contains(err, "shortfall 1 bytes"),
          "the RAM refusal names private pageable bytes, budget and shortfall: " + err);
    check(plan::check_hand_plan_fit(pw, m, budgets(gran, 300, 0), &err), "a 0 RAM budget is unchecked");
    pw.private_pageable_bytes = 0;
    check(plan::check_hand_plan_fit(pw, m, budgets(gran, 300, 300), &err),
          "file-backed pageable bytes (private_pageable_bytes == 0) fit inside RAM budget equal to pinned peak");
  }
  {  // Pinned session union forces decode host_read keys pinned across prefill and refuses host_read+pageable rules.
    plan::HandPlan hp;
    hp.rules.push_back({ObjectKind::dense_weights, Keep::streamed, false, 0, true, plan::HostTier::pageable, true, {0}});
    plan::WalkPlan wp;
    check(plan::build_hand_plan_walk(hp, m, &wp, &err), "valid pageable rule builds (" + err + ")");
    const uint64_t l0_key = m.objects[0].key ? m.objects[0].key
                                             : interfaces::default_object_key(m.objects[0].kind, m.objects[0].owner, m.objects[0].part);
    flyx::plan::KeySet pinned_union{l0_key};
    plan::apply_pinned_object_keys(m, pinned_union, &wp);
    check(wp.host_pageable[0] == 0, "apply_pinned_object_keys forces decode host_read object to pinned");

    plan::HandPlan bad_hp;
    bad_hp.rules.push_back({ObjectKind::dense_weights, Keep::host_read, false, 0, true, plan::HostTier::pageable});
    plan::WalkPlan bad_wp;
    check(!plan::build_hand_plan_walk(bad_hp, m, &bad_wp, &err),
          "host_read paired with host=pageable refuses in build_hand_plan_walk");
  }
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
    // 2 prelude layers, 2 core layers run 3 times, 1 coda layer: 9 visits.
    const test::InklingLayout layout = test::small_inkling_layout(/*drafter=*/false, /*push_every_pass=*/false);
    const ResourceManifest m = test::inkling_manifest(layout, ring_req);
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
    const ResourceManifest subm = test::inkling_manifest(layout, sub_req);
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
          test::simulate_flat_plan_held_peak(*pflat.c_pass(), pflat.is_decode, ~0u, plan::kLegacyVmmGranuleBytes);
      check(pwr.held_peak_bytes == sim_peak,
            "synthetic ring-2-pageable walk held_peak_bytes equals backend publish sim byte-for-byte");
      std::string fit_err;
      check(plan::check_hand_plan_fit(pwr, m, plan::PrefillBudgets{pwr.held_peak_bytes, 0, 0}, &fit_err),
            "synthetic ring-2-pageable fits at exact held_peak_bytes (" + fit_err + ")");
      check(!plan::check_hand_plan_fit(pwr, m, plan::PrefillBudgets{pwr.held_peak_bytes - 1, 0, 0}, &fit_err),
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
            test::simulate_flat_plan_held_peak(*pflat.c_pass(), pflat.is_decode, ~0u, plan::kLegacyVmmGranuleBytes);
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
        flyx::plan::KeySet dec_pinned;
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
        //     and check_hand_plan_fit charges joint private RAM (host_peak_bytes + private_pageable_bytes).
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
          const uint64_t total_priv = cwr.host_peak_bytes + cwr.private_pageable_bytes;
          check(plan::check_hand_plan_fit(cwr, m, plan::PrefillBudgets{dev_ok, pin_ok, total_priv}, &err),
                "real manifest: joint private RAM fit passes at exact total_priv (" + err + ")");
          check(!plan::check_hand_plan_fit(cwr, m, plan::PrefillBudgets{dev_ok, pin_ok, total_priv - 1}, &err),
                "real manifest: joint private RAM fit refuses at total_priv - 1");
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
  home_in.live_paged_pinned_bytes = 40 * kMiB;
  home_in.pending_session_pinned_host_bytes = 60 * kMiB;
  home_in.ram_available_bytes = 16 * kGiB;
  home_in.live_paged_host_bytes = 12 * kGiB;
  const plan::PrefillBudgets b = plan::compute_prefill_budgets(home_in);
  const uint64_t expected_dev = (14818ull * kMiB) + 47185920ull - (2 * kMiB);
  check(b.device_bytes == expected_dev, "compute_prefill_budgets leaves exact carried workspace above DXGI budget");
  check(b.pinned_bytes == (15000ull * kMiB) - (60 * kMiB + 60 * kMiB),
        "compute_prefill_budgets credits live paged pinned weights and deducts non-weight + pending session pinned");
  check(b.ram_bytes == 28 * kGiB - (60 * kMiB),
        "compute_prefill_budgets credits live paged host bytes and deducts pending session pinned");

  // What the host keeps free (--ram-reserve, else host_keep) is no weight's: it comes off the RAM budget with the
  // pending sessions' pinned bytes, and off nothing else; a keep past the pool leaves the known no-room value.
  plan::PrefillBudgetInputs keep_in = home_in;
  keep_in.ram_keep_bytes = 4 * kGiB;
  const plan::PrefillBudgets kept = plan::compute_prefill_budgets(keep_in);
  check(kept.ram_bytes == 24 * kGiB - (60 * kMiB), "compute_prefill_budgets keeps --ram-reserve off the RAM budget");
  check(kept.device_bytes == b.device_bytes && kept.pinned_bytes == b.pinned_bytes,
        "the RAM keep leaves the device and pinned budgets alone");
  keep_in.ram_keep_bytes = 28 * kGiB;
  check(plan::compute_prefill_budgets(keep_in).ram_bytes == 1, "a keep of the whole pool leaves no RAM room (1)");
  keep_in.ram_keep_bytes = std::numeric_limits<uint64_t>::max();
  check(plan::compute_prefill_budgets(keep_in).ram_bytes == 1, "a saturated keep never wraps into room");

  // The pinned room a plan keeps past its own peak: the session's largest peak past it, within its pinned budget and,
  // beside its own pinned and private pageable bytes, its RAM budget; 0 is unchecked.
  plan::PrefillBudgets kb;
  check(plan::kept_pinned_bytes(100, 0, 160, kb) == 60, "unchecked budgets keep the session's room past the plan's");
  check(plan::kept_pinned_bytes(160, 0, 100, kb) == 0 && plan::kept_pinned_bytes(100, 0, 100, kb) == 0,
        "a plan at or past the session's largest peak keeps nothing past its own");
  kb.pinned_bytes = 130;
  check(plan::kept_pinned_bytes(100, 0, 160, kb) == 30, "the pinned budget bounds the kept room");
  kb.pinned_bytes = 90;
  check(plan::kept_pinned_bytes(100, 0, 160, kb) == 0, "a plan past its pinned budget keeps nothing");
  kb.pinned_bytes = 0;
  kb.ram_bytes = 150;
  check(plan::kept_pinned_bytes(100, 30, 160, kb) == 20,
        "the RAM budget bounds the kept room beside the plan's own pinned and private pageable bytes");
  kb.pinned_bytes = 115;
  check(plan::kept_pinned_bytes(100, 30, 160, kb) == 15, "the tighter of the two budgets bounds the kept room");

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

  // Saturating sums: a saturated need must never wrap past the reserve into apparent room, and a saturated
  // credit pool must not wrap small. Device reserve here is the 256 B live floor (granularity > 0).
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  plan::PrefillBudgetInputs dev_in;
  dev_in.device_total_bytes = 16 * kGiB;
  dev_in.device_reserve_floor_bytes = 256;
  dev_in.device_granularity_bytes = 2 * kMiB;
  dev_in.device_free_bytes = 4096;
  dev_in.pending_unpaged_session_device_bytes = kMax;
  check(plan::compute_prefill_budgets(dev_in).device_bytes == 1,
        "device budget: pending session at UINT64_MAX plus reserve saturates to no room (1), not a wrapped "
        "small need");
  dev_in.pending_unpaged_session_device_bytes = 0;
  dev_in.pending_prefill_carried_device_bytes = kMax;
  check(plan::compute_prefill_budgets(dev_in).device_bytes == 1,
        "device budget: carried workspace at UINT64_MAX plus reserve saturates to no room (1)");
  dev_in.pending_unpaged_session_device_bytes = kMax;
  check(plan::compute_prefill_budgets(dev_in).device_bytes == 1,
        "device budget: both pending device legs at UINT64_MAX saturate to no room (1)");
  dev_in.pending_unpaged_session_device_bytes = 0;
  dev_in.pending_prefill_carried_device_bytes = 0;
  dev_in.device_free_bytes = kMax;
  dev_in.live_paged_pool_device_bytes = kMax;
  dev_in.reclaimable_device_bytes = kMax;
  check(plan::compute_prefill_budgets(dev_in).device_bytes == kMax - 256,
        "device budget: credit pool saturates at UINT64_MAX instead of wrapping");
  dev_in.pending_unpaged_session_device_bytes = kMax;
  check(plan::compute_prefill_budgets(dev_in).device_bytes == 1,
        "device budget: saturated credit pool minus saturated pending need is no room (1)");
  dev_in = plan::PrefillBudgetInputs{};
  dev_in.device_total_bytes = 16 * kGiB;
  dev_in.device_reserve_floor_bytes = 256;
  dev_in.device_granularity_bytes = 2 * kMiB;
  dev_in.device_free_bytes = 1000;
  dev_in.pending_unpaged_session_device_bytes = 200;
  dev_in.pending_prefill_carried_device_bytes = 44;
  check(plan::compute_prefill_budgets(dev_in).device_bytes == 500,
        "device budget: ordinary inputs unchanged (1000 - 256 reserve - 200 pending - 44 carried)");
  dev_in.device_free_bytes = 502;
  check(plan::compute_prefill_budgets(dev_in).device_bytes == 2, "device budget: one byte above the need is 2");
  dev_in.device_free_bytes = 500;
  check(plan::compute_prefill_budgets(dev_in).device_bytes == 1, "device budget: free exactly covering the need is 1");
  dev_in.device_free_bytes = 499;
  check(plan::compute_prefill_budgets(dev_in).device_bytes == 1, "device budget: free below the need is 1");
  dev_in.device_total_bytes = 0;
  dev_in.device_free_bytes = kMax;
  dev_in.pending_unpaged_session_device_bytes = kMax;
  check(plan::compute_prefill_budgets(dev_in).device_bytes == 0,
        "device budget: total 0 stays unknown (0) whatever the other legs hold");

  plan::PrefillBudgetInputs pin_in;
  pin_in.pinned_cap_bytes = 4096;
  pin_in.pinned_usage_bytes = 100;
  pin_in.pending_session_pinned_host_bytes = kMax;
  check(plan::compute_prefill_budgets(pin_in).pinned_bytes == 1,
        "pinned budget: non-weight pinned plus pending session at UINT64_MAX saturates to no room (1), not a "
        "wrapped small need");
  pin_in.pending_session_pinned_host_bytes = 0;
  pin_in.live_paged_pinned_bytes = kMax;
  check(plan::compute_prefill_budgets(pin_in).pinned_bytes == 4096,
        "pinned budget: live paged credit clamps to usage so all 100 B of usage is reusable, leaving the whole cap");
  pin_in = plan::PrefillBudgetInputs{};
  pin_in.pinned_cap_bytes = 1002;
  pin_in.pinned_usage_bytes = 100;
  pin_in.pending_session_pinned_host_bytes = 900;
  check(plan::compute_prefill_budgets(pin_in).pinned_bytes == 2,
        "pinned budget: ordinary inputs unchanged (1002 - 100 non-weight - 900 pending)");
  pin_in.pinned_cap_bytes = 1000;
  check(plan::compute_prefill_budgets(pin_in).pinned_bytes == 1,
        "pinned budget: cap exactly covering the non-weight need is 1");
  pin_in.pinned_cap_bytes = 999;
  check(plan::compute_prefill_budgets(pin_in).pinned_bytes == 1, "pinned budget: cap below the need is 1");
  pin_in.pinned_cap_bytes = 0;
  pin_in.pending_session_pinned_host_bytes = kMax;
  check(plan::compute_prefill_budgets(pin_in).pinned_bytes == 0,
        "pinned budget: cap 0 stays unknown (0) whatever the pending session holds");

  plan::PrefillBudgetInputs ram_in;
  ram_in.ram_available_bytes = kMax;
  ram_in.live_paged_host_bytes = kMax;
  check(plan::compute_prefill_budgets(ram_in).ram_bytes == kMax,
        "RAM budget: pool saturates at UINT64_MAX instead of wrapping");
  ram_in.pending_session_pinned_host_bytes = 10;
  check(plan::compute_prefill_budgets(ram_in).ram_bytes == kMax - 10,
        "RAM budget: saturated pool minus a small pending need");
  ram_in.pending_session_pinned_host_bytes = kMax;
  check(plan::compute_prefill_budgets(ram_in).ram_bytes == 1,
        "RAM budget: saturated pool minus pending at UINT64_MAX is no room (1)");
  ram_in = plan::PrefillBudgetInputs{};
  ram_in.ram_available_bytes = 1000;
  ram_in.pending_session_pinned_host_bytes = 998;
  check(plan::compute_prefill_budgets(ram_in).ram_bytes == 2, "RAM budget: ordinary inputs unchanged (1000 - 998)");
  ram_in.pending_session_pinned_host_bytes = 1000;
  check(plan::compute_prefill_budgets(ram_in).ram_bytes == 1, "RAM budget: available exactly covering pending is 1");
  ram_in.pending_session_pinned_host_bytes = 1001;
  check(plan::compute_prefill_budgets(ram_in).ram_bytes == 1, "RAM budget: available below pending is 1");
  ram_in.ram_available_bytes = 0;
  ram_in.live_paged_host_bytes = kMax;
  ram_in.pending_session_pinned_host_bytes = 0;
  check(plan::compute_prefill_budgets(ram_in).ram_bytes == 0,
        "RAM budget: available 0 stays unknown (0) whatever the credits hold");

  // Post-publish steady sync: known 1 constrains a frozen budget, unknown 0 never overwrites one.
  check(plan::synced_steady_decode_device_bytes(16 * kGiB, 1) == 1,
        "steady sync: known no-room post budget 1 replaces a frozen huge budget");
  check(plan::synced_steady_decode_device_bytes(16 * kGiB, 0) == 16 * kGiB,
        "steady sync: unknown post budget 0 keeps a frozen nonzero budget");
  check(plan::synced_steady_decode_device_bytes(0, 1) == 1,
        "steady sync: known no-room post budget 1 replaces a frozen unknown (0) budget");
  check(plan::synced_steady_decode_device_bytes(0, 0) == 0, "steady sync: unknown over unknown stays unknown");
  check(plan::synced_steady_decode_device_bytes(0, 4096) == 4096,
        "steady sync: known post budget replaces a frozen unknown (0) budget");
  check(plan::synced_steady_decode_device_bytes(4096, 8192) == 8192, "steady sync: ordinary raise is kept");
  check(plan::synced_steady_decode_device_bytes(8192, 4096) == 4096, "steady sync: ordinary drop is kept");
  check(plan::synced_steady_decode_device_bytes(1, 0) == 1,
        "steady sync: unknown post budget 0 keeps a frozen no-room (1) budget");
  check(plan::synced_steady_decode_device_bytes(1, 1) == 1, "steady sync: no-room over no-room stays 1");
}

}  // namespace

// ---- The plan file of a solve states every decision it made: ownership, K/V and recurrent residency, host tiers ----

ResourceStep toy_step(const char* name, interfaces::StepKind kind, int visit, int layer, std::vector<StepUse> uses) {
  ResourceStep s;
  s.name = name;
  s.kind = kind;
  s.visit = visit;
  s.physical_layer = layer;
  s.rows = 16;
  s.uses = std::move(uses);
  s.workspace_ops = {{"op", 16}};
  return s;
}

// Embed, two dense layers, K and V (parts 0 and 1) of two visits, a recurrent state and a row result per visit, and
// a head step reading the last rows.
ResourceManifest kv_toy() {
  using interfaces::StepKind;
  ResourceManifest m;
  const int emb = add(m, "embed", ObjectKind::embed_weights, OwnerKind::model, 0, 100);
  const int d0 = add(m, "L0 dense", ObjectKind::dense_weights, OwnerKind::layer, 0, 100);
  const int d1 = add(m, "L1 dense", ObjectKind::dense_weights, OwnerKind::layer, 1, 100);
  static const char* const kKv[2][2] = {{"K v0", "V v0"}, {"K v1", "V v1"}};
  int kv[2][2];
  for (int v = 0; v < 2; ++v)
    for (int p = 0; p < 2; ++p) kv[v][p] = add(m, kKv[v][p], ObjectKind::kv_exact, OwnerKind::visit, v, 40, p, 1, true);
  const int rs0 = add(m, "state v0", ObjectKind::recurrent_state, OwnerKind::visit, 0, 20, 0, 1, true);
  const int rs1 = add(m, "state v1", ObjectKind::recurrent_state, OwnerKind::visit, 1, 20, 0, 1, true);
  const int rr0 = add(m, "rows v0", ObjectKind::row_result, OwnerKind::visit, 0, 30);
  const int rr1 = add(m, "rows v1", ObjectKind::row_result, OwnerKind::visit, 1, 30);
  m.steps.push_back(toy_step("embed", StepKind::embed, -1, -1, {{emb, 0, 100, Access::read}}));
  m.steps.push_back(toy_step("v0", StepKind::layer, 0, 0,
                             {{d0, 0, 100, Access::read},
                              {kv[0][0], 0, 40, Access::read_write, 40},
                              {kv[0][1], 0, 40, Access::read_write, 40},
                              {rs0, 0, 20, Access::read_write, 20},
                              {rr0, 0, 30, Access::write, 30}}));
  m.steps.push_back(toy_step("v1", StepKind::layer, 1, 1,
                             {{d1, 0, 100, Access::read},
                              {kv[1][0], 0, 40, Access::read_write, 40},
                              {kv[1][1], 0, 40, Access::read_write, 40},
                              {rs1, 0, 20, Access::read_write, 20},
                              {rr0, 0, 30, Access::read},
                              {rr1, 0, 30, Access::write, 30}}));
  m.steps.push_back(toy_step("head", StepKind::head, -1, -1, {{rr1, 0, 30, Access::read}}));
  return m;
}

int object_of(const ResourceManifest& m, ObjectKind kind, OwnerKind owner, int index, int part = 0) {
  for (const auto& o : m.objects)
    if (o.kind == kind && o.owner.kind == owner && o.owner.index == index && o.part == part) return o.id;
  return -1;
}

test::OnePassPrompt toy_input(const ResourceManifest& m) {
  test::OnePassPrompt in;
  in.manifest = &m;
  in.shape.rows = 16;
  in.budgets.device_bytes = 100000;
  in.budgets.pinned_bytes = 100000;
  in.budgets.ram_bytes = 100000;
  in.contract.held_granule_bytes = 1;
  in.speeds.step_compute_ms = {1.0, 10.0, 10.0, 1.0};
  in.speeds.pcie_h2d_bytes_per_ms = 10.0;
  in.speeds.pcie_d2h_bytes_per_ms = 10.0;
  in.speeds.stage_bytes_per_ms = 5.0;
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  return in;
}

bool single_copy(const plan::WalkPlan& wp, int id) {
  return id >= 0 && size_t(id) < wp.ownership.size() && wp.ownership[size_t(id)] == plan::OwnershipPolicy::single_copy;
}

bool pageable(const plan::WalkPlan& wp, int id) {
  return id >= 0 && size_t(id) < wp.host_pageable.size() && wp.host_pageable[size_t(id)] != 0;
}

std::string bytes3(const plan::WalkResult& wr) {
  return "held " + std::to_string(wr.held_peak_bytes) + ", pinned peak " + std::to_string(wr.host_peak_bytes) +
         ", private RAM " + std::to_string(wr.private_pageable_bytes);
}

// The solve's walk written as a plan file, as `flyx solve-plan` writes one; empty where it is refused (`err`).
std::string plan_file(const ResourceManifest& m, const plan::ResidencySolverResult& res, std::string* err) {
  HandPlan written;
  std::string json;
  if (!plan::export_hand_plan(m, res.walk_plan, res.hand_plan.shape, "toy", "", "", &written, &json, err)) return {};
  return json;
}

// A solve's plan file read back on its manifest: every decision a file states, the three budgets of its walk (held
// VRAM, pinned peak, private RAM) and its flattened objects (keep, residency, host tier, release_source_on_move,
// compute target) all equal the solve's.  moves_off is restored on the rebuilt plan as the runtime does: another
// phase's layout is the session's, never a file decision.
plan::WalkPlan check_solve_round_trip(const ResourceManifest& m, const test::OnePassPrompt& in,
                                      const plan::ResidencySolverResult& res, const std::string& label) {
  std::string err;
  plan::WalkPlan rebuilt;
  check(res.ok, label + ": solved (" + res.error + ")");
  if (!res.ok) return rebuilt;
  const std::string json = plan_file(m, res, &err);
  check(!json.empty(), label + ": the solve's walk is written as a plan file (" + err + ")");
  HandPlan back;
  const bool built =
      plan::parse_hand_plan_json(json, &back, &err) && plan::build_hand_plan_walk(back, m, &rebuilt, &err);
  check(built, label + ": the plan file parses and builds on the solved manifest (" + err + ")");
  if (rebuilt.keep.size() != m.objects.size()) return rebuilt;
  const bool same = plan::same_hand_plan_decisions(m, res.walk_plan, rebuilt, &err);
  check(same, label + ": the file reads back as the solve's plan (" + err + ")");
  plan::WalkPlan at_runtime = rebuilt;
  at_runtime.moves_off_device_in_other_phase = in.moves_off_device_in_other_phase;
  const plan::WalkOptions wo = plan::pass_walk_options(in.contract);
  const plan::WalkResult wr_s = plan::walk(m, res.walk_plan, wo);
  const plan::WalkResult wr_r = plan::walk(m, at_runtime, wo);
  check(wr_s.valid && wr_r.valid && wr_r.held_peak_bytes == wr_s.held_peak_bytes &&
            wr_r.host_peak_bytes == wr_s.host_peak_bytes && wr_r.private_pageable_bytes == wr_s.private_pageable_bytes &&
            wr_r.pageable_bytes == wr_s.pageable_bytes && wr_r.h2d_total == wr_s.h2d_total &&
            wr_r.d2h_total == wr_s.d2h_total,
        label + ": the read-back walk holds the same three budgets and traffic (solve " + bytes3(wr_s) +
            "; read back " + bytes3(wr_r) + ")");
  const bool fits = plan::check_hand_plan_fit(wr_r, m, in.budgets, &err);
  check(fits, label + ": the read-back plan fits the solve's budgets (" + err + ")");
  const ManifestRequest req;
  const auto fs = plan::flatten_resource_plan(m, wr_s, req, 0, nullptr, &res.walk_plan);
  const auto fr = plan::flatten_resource_plan(m, wr_r, req, 0, nullptr, &at_runtime);
  bool flat_same = fs.objects.size() == fr.objects.size() && fs.objects.size() == m.objects.size();
  std::string first_diff;
  for (size_t i = 0; flat_same && i < fs.objects.size(); ++i) {
    const auto& a = fs.objects[i];
    const auto& b = fr.objects[i];
    flat_same = a.keep == b.keep && a.resident == b.resident && a.host_tier == b.host_tier &&
                a.release_source_on_move == b.release_source_on_move && a.compute_target == b.compute_target;
    if (!flat_same) first_diff = " (first: '" + m.objects[i].name + "')";
  }
  check(flat_same, label + ": the flattened objects agree on keep, residency, host tier, release_source_on_move and "
                           "compute target" + first_diff);
  return rebuilt;
}

void solve_round_trip_keeps_kv_and_ownership() {
  const ResourceManifest m = kv_toy();
  const size_t n = m.objects.size();
  const int emb = object_of(m, ObjectKind::embed_weights, OwnerKind::model, 0);
  const int d0 = object_of(m, ObjectKind::dense_weights, OwnerKind::layer, 0);
  const int d1 = object_of(m, ObjectKind::dense_weights, OwnerKind::layer, 1);
  const int kv00 = object_of(m, ObjectKind::kv_exact, OwnerKind::visit, 0, 0);
  const int kv01 = object_of(m, ObjectKind::kv_exact, OwnerKind::visit, 0, 1);
  const int kv10 = object_of(m, ObjectKind::kv_exact, OwnerKind::visit, 1, 0);
  const int kv11 = object_of(m, ObjectKind::kv_exact, OwnerKind::visit, 1, 1);
  const int rs0 = object_of(m, ObjectKind::recurrent_state, OwnerKind::visit, 0);
  const int rs1 = object_of(m, ObjectKind::recurrent_state, OwnerKind::visit, 1);
  // Decode keeps K/V of visit 0 part 1 and visit 1 part 0 (visit and part interleaved) and visit 1's recurrent
  // state resident: the solve keeps them resident and single-copy in prefill too.
  std::vector<uint8_t> decode_resident(n, 0);
  decode_resident[size_t(kv01)] = decode_resident[size_t(kv10)] = decode_resident[size_t(rs1)] = 1;

  {
    test::OnePassPrompt in = toy_input(m);
    in.decode_resident_in_other_phase = decode_resident;
    const auto res = test::solve_one_pass(in);
    const auto& wp = res.walk_plan;
    check(res.ok && wp.keep[size_t(kv01)] == Keep::resident && single_copy(wp, kv01) &&
              wp.keep[size_t(kv10)] == Keep::resident && single_copy(wp, kv10) &&
              wp.keep[size_t(rs1)] == Keep::resident && single_copy(wp, rs1) && wp.keep[size_t(kv00)] == Keep::streamed &&
              wp.keep[size_t(kv11)] == Keep::streamed && wp.keep[size_t(rs0)] == Keep::streamed,
          "decode-resident K/V: the solve keeps the decode-resident K/V and state resident single-copy, the rest "
          "streamed (" + res.error + ")");
    const plan::WalkPlan back = check_solve_round_trip(m, in, res, "decode-resident K/V");
    if (back.keep.size() == n) {
      check(back.keep[size_t(kv01)] == Keep::resident && single_copy(back, kv01) &&
                back.keep[size_t(kv10)] == Keep::resident && single_copy(back, kv10) &&
                back.keep[size_t(rs1)] == Keep::resident && single_copy(back, rs1) &&
                back.keep[size_t(kv00)] == Keep::streamed && !single_copy(back, kv00) &&
                back.keep[size_t(kv11)] == Keep::streamed && !single_copy(back, kv11) &&
                back.keep[size_t(rs0)] == Keep::streamed,
            "decode-resident K/V: the plan file restores visit 0 part 1, visit 1 part 0 and visit 1's state "
            "resident single-copy, and their siblings streamed keep-host");
      check(single_copy(wp, d0) == single_copy(back, d0) && single_copy(wp, emb) == single_copy(back, emb),
            "decode-resident K/V: resident weights keep their single-copy ownership");
    }
    std::string err;
    const std::string json = plan_file(m, res, &err);
    check(contains(json, "\"ownership\": \"single_copy\"") && contains(json, "\"visits\""),
          "decode-resident K/V: the file states ownership and visits:\n" + json);
  }

  // Mixed: under a shared phase pool the weights the solve keeps resident keep their host copies (keep-host) while
  // the decode-resident K/V stay single-copy; decode moves L1's dense weights off the device, a session fact the
  // file does not carry: the runtime restores it, and without it the read-back walk would miss that host copy.
  {
    test::OnePassPrompt in = toy_input(m);
    in.decode_resident_in_other_phase = decode_resident;
    in.decode_held_peak_bytes = 1;
    in.moves_off_device_in_other_phase.assign(n, 0);
    in.moves_off_device_in_other_phase[size_t(d1)] = 1;
    const auto res = test::solve_one_pass(in);
    const auto& wp = res.walk_plan;
    bool keep_host_resident = false, single_copy_resident = false;
    for (size_t id = 0; res.ok && id < n; ++id) {
      if (wp.keep[id] != Keep::resident) continue;
      (single_copy(wp, int(id)) ? single_copy_resident : keep_host_resident) = true;
    }
    check(res.ok && keep_host_resident && single_copy_resident && wp.keep[size_t(d1)] == Keep::resident &&
              !single_copy(wp, d1),
          "mixed: the solve keeps keep-host residents (L1 dense among them) beside single-copy K/V (" + res.error + ")");
    const plan::WalkPlan back = check_solve_round_trip(m, in, res, "mixed single-copy and keep-host residents");
    if (back.keep.size() == n) {
      check(back.moves_off_device_in_other_phase.empty(), "mixed: the plan file carries no moves_off");
      const plan::WalkOptions wo = plan::pass_walk_options(in.contract);
      const auto without = plan::walk(m, back, wo);
      const auto solved = plan::walk(m, wp, wo);
      check(without.valid && solved.valid && without.host_peak_bytes + 100 == solved.host_peak_bytes,
            "mixed: without the runtime's moves_off the read-back walk misses L1's 100-byte host copy (solve " +
                bytes3(solved) + ", file alone " + bytes3(without) + ")");
    }
  }

  // A pinned budget under the all-pinned peak: the solve moves streamed K/V to pageable RAM (its own host-tier
  // decision, written as host=pageable on kv_exact rules) and stages it.
  {
    test::OnePassPrompt in = toy_input(m);
    const auto free_pinned = test::solve_one_pass(in);
    check(free_pinned.ok && free_pinned.pinned_peak_bytes > 0, "pageable K/V: the all-pinned solve");
    in.budgets.pinned_bytes = free_pinned.pinned_peak_bytes - 1;
    const auto res = test::solve_one_pass(in);
    bool kv_pageable = false;
    for (size_t id = 0; res.ok && id < n; ++id)
      kv_pageable |= m.objects[id].kind == ObjectKind::kv_exact && res.walk_plan.keep[id] == Keep::streamed &&
                     pageable(res.walk_plan, int(id));
    check(res.ok && kv_pageable, "pageable K/V: the solve under " + std::to_string(in.budgets.pinned_bytes) +
                                     " pinned bytes streams K/V from pageable RAM (" + res.error + ")");
    check_solve_round_trip(m, in, res, "pageable K/V");
    std::string err;
    check(contains(plan_file(m, res, &err), "\"host\": \"pageable\""),
          "pageable K/V: the file states the pageable tier");
  }

  // Several candidate shapes: each is built once, and the winner's file names its shape.
  {
    test::OnePassPrompt in = toy_input(m);
    in.manifest = nullptr;
    int builds = 0;
    in.build_manifest = [&](const plan::HandPlanShape&) {
      ++builds;
      return m;
    };
    in.build_speeds = [&](const ResourceManifest&, const plan::HandPlanShape&, plan::PrefillStepSpeeds* sp,
                          std::string*) {
      *sp = toy_input(m).speeds;
      return true;
    };
    in.build_decode_resident_mask = [&](const ResourceManifest&) { return decode_resident; };
    plan::HandPlanShape whole, halves;
    whole.rows = halves.rows = 16;
    halves.pass_rows = 8;
    in.candidate_shapes = {whole, halves};
    const auto res = test::solve_one_pass(in);
    check(res.ok && builds == 2, "several shapes: each manifest is built once (builds " + std::to_string(builds) +
                                     ", " + res.error + ")");
    HandPlan back;
    std::string err;
    const bool shaped =
        plan::parse_hand_plan_json(plan_file(m, res, &err), &back, &err) &&
        plan::check_hand_plan_shape(back, plan::hand_plan_request(res.hand_plan, ManifestRequest{}), &err);
    check(shaped, "several shapes: the file names the winner's shape (" + err + ")");
    in.decode_resident_in_other_phase = decode_resident;
    check_solve_round_trip(m, in, res, "several shapes");
  }
}

// Two model-owned dense objects of one part: no selector tells them apart, so a solve that keeps one resident and
// streams the other has no plan file.  Writing one is refused by name.
// A last step's 300-byte workspace, after both uses, makes the split: both resident hold 500 bytes there, one
// resident 400, none 300, and keeping one resident saves its copy.
void a_plan_no_file_can_state_is_refused() {
  using interfaces::StepKind;
  ResourceManifest m;
  const int a = add(m, "dense A", ObjectKind::dense_weights, OwnerKind::model, 0, 100);
  const int b = add(m, "dense B", ObjectKind::dense_weights, OwnerKind::model, 1, 100);
  m.steps.push_back(toy_step("a", StepKind::layer, 0, -1, {{a, 0, 100, Access::read}}));
  m.steps.push_back(toy_step("b", StepKind::layer, 1, -1, {{b, 0, 100, Access::read}}));
  m.steps.push_back(toy_step("tail", StepKind::head, -1, -1, {}));
  m.steps.back().workspace_ops = {{"op", 300}};
  test::OnePassPrompt in = toy_input(m);
  in.speeds.step_compute_ms = {10.0, 10.0, 10.0};
  plan::ResidencySolverResult r;
  bool split = false;
  for (uint64_t device = 100; device <= 4000 && !split; device += 10) {
    in.budgets.device_bytes = device;
    r = test::solve_one_pass(in);
    split = r.ok && (r.walk_plan.keep[size_t(a)] == Keep::resident) != (r.walk_plan.keep[size_t(b)] == Keep::resident);
  }
  check(split, "unwritable: a device budget keeps one of the two resident");
  if (!split) return;
  std::string err;
  check(plan_file(m, r, &err).empty() && contains(err, "tells them apart") && contains(err, "dense A") &&
            contains(err, "dense B"),
        "unwritable: the file is refused, naming both objects: " + err);
}

// hand_plan_rules_from_walk on hand-made walk plans: exact by kind, layer, visit and part (a parts rule over
// unowned objects restated for layer-owned siblings), compact, and refusing what no file can state.
void rules_from_walk_states_exactly_and_refuses() {
  ResourceManifest m;
  for (int l = 0; l < 4; ++l)
    for (int p = 0; p < 4; ++p) add(m, "experts", ObjectKind::expert_group, OwnerKind::layer, l, 10, p);
  const int dense_model = add(m, "final norm", ObjectKind::dense_weights, OwnerKind::model, 0, 10, 0);
  for (int l = 0; l < 4; ++l) add(m, "dense", ObjectKind::dense_weights, OwnerKind::layer, l, 10, 0);
  for (int v = 0; v < 3; ++v)
    for (int p = 0; p < 2; ++p) add(m, "K/V", ObjectKind::kv_exact, OwnerKind::visit, v, 10, p, 1, true);
  const int embed = add(m, "embed", ObjectKind::embed_weights, OwnerKind::model, 0, 10);
  const int graph = add(m, "graph", ObjectKind::graph, OwnerKind::model, 0, 10);
  add(m, "gather buffer", ObjectKind::staging, OwnerKind::mover, 0, 10);
  const size_t n = m.objects.size();

  plan::WalkPlan wp = plan::floor_plan(m);
  wp.hold_between_uses.assign(n, 0);
  wp.host_pageable.assign(n, 0);
  wp.ownership.assign(n, plan::OwnershipPolicy::keep_host_for_streaming);
  wp.stage_ahead = 2;
  auto set = [&](int id, Keep k, uint8_t pageable, plan::OwnershipPolicy own, uint8_t hold = 0) {
    wp.keep[size_t(id)] = k;
    wp.host_pageable[size_t(id)] = pageable;
    wp.ownership[size_t(id)] = own;
    wp.hold_between_uses[size_t(id)] = hold;
  };
  const auto sc = plan::OwnershipPolicy::single_copy, kh = plan::OwnershipPolicy::keep_host_for_streaming;
  for (const auto& o : m.objects) {
    if (o.kind == ObjectKind::expert_group) {
      if (o.owner.index == 2) set(o.id, Keep::streamed, 1, kh);  // layer 2: all streamed from pageable RAM
      else if (o.part < 2) set(o.id, Keep::resident, 1, sc);  // a live tier under a single copy: not stated
    }
    if (o.kind == ObjectKind::dense_weights && o.owner.kind == OwnerKind::layer) set(o.id, Keep::streamed, 1, kh, 1);
    if (o.kind == ObjectKind::kv_exact)
      set(o.id, (o.owner.index + o.part) % 2 == 1 ? Keep::resident : Keep::streamed,
          (o.owner.index + o.part) % 2 == 1 ? 0 : 1, (o.owner.index + o.part) % 2 == 1 ? sc : kh);
  }
  set(dense_model, Keep::resident, 0, kh);  // its part-0 layer siblings are streamed: restated after the parts rule
  set(embed, Keep::host_read, 0, sc);
  set(graph, Keep::resident, 0, sc);
  wp.moves_off_device_in_other_phase.assign(n, 1);  // the session's: neither written nor compared
  wp.host_file_backed.assign(n, 1);

  std::string err;
  HandPlan hp;
  const bool stated = plan::hand_plan_rules_from_walk(m, wp, &hp, &err);
  check(stated, "rules from walk: a plan file states it (" + err + ")");
  hp.shape.rows = 16;
  const std::string json = plan::format_hand_plan_json(hp);
  HandPlan back;
  plan::WalkPlan rebuilt;
  const bool read_back = plan::parse_hand_plan_json(json, &back, &err) &&
                         plan::build_hand_plan_walk(back, m, &rebuilt, &err) &&
                         plan::same_hand_plan_decisions(m, wp, rebuilt, &err);
  check(read_back, "rules from walk: the written file reads back as the plan (" + err + "):\n" + json);
  check(back.rules.size() <= 12, "rules from walk: " + std::to_string(back.rules.size()) +
                                     " rules for 4 layers x 4 expert parts, 5 dense, 6 K/V and 3 device objects");
  if (rebuilt.keep.size() == n) {
    check(rebuilt.keep[size_t(dense_model)] == Keep::resident && rebuilt.keep[size_t(embed)] == Keep::host_read &&
              single_copy(rebuilt, embed) && single_copy(rebuilt, graph),
          "rules from walk: the unowned dense object, the single-copy host_read embedding and the single-copy graph");
    check(rebuilt.moves_off_device_in_other_phase.empty() && rebuilt.host_file_backed.empty(),
          "rules from walk: moves_off and file-backed host copies are the session's, not the file's");
  }
  // A floor placement needs no rule beyond the device-only conventions, and no ownership.
  HandPlan floor_hp;
  const bool floor_stated = plan::hand_plan_rules_from_walk(m, plan::floor_plan(m), &floor_hp, &err);
  check(floor_stated && floor_hp.rules.size() == 2 && !floor_hp.rules[0].has_ownership &&
            !floor_hp.rules[1].has_ownership,
        "rules from walk: the floor is the staging and graph conventions alone (" + err + ")");

  auto refused = [&](plan::WalkPlan bad, const char* word, const std::string& what) {
    HandPlan out;
    std::string why;
    const bool refused_it = !plan::hand_plan_rules_from_walk(m, bad, &out, &why);
    check(refused_it && contains(why, word), "rules from walk refuses " + what + ": " + why);
  };
  const int streamed_expert = object_of(m, ObjectKind::expert_group, OwnerKind::layer, 2, 3);
  {
    plan::WalkPlan bad = wp;
    bad.ownership[size_t(streamed_expert)] = sc;
    refused(bad, "single_copy", "a streamed single copy");
  }
  {
    plan::WalkPlan bad = wp;
    bad.compute_target.assign(n, FLYX_RES_COMPUTE_GPU);
    bad.compute_target[size_t(embed)] = FLYX_RES_COMPUTE_GPU_HOST_READ;
    HandPlan out;
    const bool implied = plan::hand_plan_rules_from_walk(m, bad, &out, &err);
    check(implied, "rules from walk accepts the compute targets the keeps imply (" + err + ")");
    bad.compute_target[size_t(streamed_expert)] = FLYX_RES_COMPUTE_CPU;
    refused(bad, "compute target", "a CPU compute target");
  }
  {
    plan::WalkPlan bad = wp;
    bad.host_tier.assign(n, int8_t(FLYX_RES_HOST_UNSPECIFIED));
    refused(bad, "host_tier", "explicit host tiers");
  }
  {
    plan::WalkPlan bad = wp;
    bad.host_pageable[size_t(embed)] = 1;
    refused(bad, "host_read", "a pageable host_read object");
  }
  {
    plan::WalkPlan bad = wp;
    bad.keep[size_t(graph)] = Keep::streamed;
    bad.ownership[size_t(graph)] = kh;
    refused(bad, "graph", "a streamed graph");
  }
  {
    ResourceManifest twins;
    add(twins, "dense A", ObjectKind::dense_weights, OwnerKind::model, 0, 10, 0);
    add(twins, "dense B", ObjectKind::dense_weights, OwnerKind::model, 1, 10, 0);
    plan::WalkPlan p = plan::floor_plan(twins);
    p.keep[0] = Keep::resident;
    HandPlan out;
    std::string why;
    const bool refused_it = !plan::hand_plan_rules_from_walk(twins, p, &out, &why);
    check(refused_it && contains(why, "tells them apart"),
          "rules from walk refuses two unowned objects of one part placed apart: " + why);
  }
}

// The ownership field: absent, a file means what it always meant (no ownership vector); present, it is applied per
// object; contradictions are refused with the rule or the object named.
void ownership_field_in_plan_files(const std::string& plans_dir) {
  std::string err;
  for (const char* name : {"inkling2-32k-ring2.json", "inkling2-32k-ring2-pageable.json",
                           "inkling2-32k-sub8192-floor.json", "inkling2-32k-sub8192-runc.json"}) {
    HandPlan p;
    bool any = false;
    const bool loaded = plan::load_hand_plan_file(plans_dir + "/" + name, &p, &err);
    check(loaded, std::string(name) + " loads (" + err + ")");
    for (const auto& r : p.rules) any |= r.has_ownership;
    check(!any, std::string(name) + " states no ownership");
  }
  const ResourceManifest m = kv_toy();
  const int emb = object_of(m, ObjectKind::embed_weights, OwnerKind::model, 0);
  const int d0 = object_of(m, ObjectKind::dense_weights, OwnerKind::layer, 0);
  const int kv10 = object_of(m, ObjectKind::kv_exact, OwnerKind::visit, 1, 0);
  const int kv11 = object_of(m, ObjectKind::kv_exact, OwnerKind::visit, 1, 1);
  auto build = [&](const char* json, plan::WalkPlan* wp) {
    HandPlan p;
    return plan::parse_hand_plan_json(json, &p, &err) && plan::build_hand_plan_walk(p, m, wp, &err);
  };
  plan::WalkPlan wp;
  bool built = build(R"({"shape": {"rows": 16}, "rules": [{"kind": "kv_exact", "keep": "resident"},
                                                        {"kind": "dense_weights", "keep": "resident"}]})",
                     &wp);
  check(built && wp.ownership.empty() && wp.keep[size_t(kv10)] == Keep::resident,
        "a file without ownership leaves the walk plan's ownership empty (the legacy keep-host behavior) (" + err + ")");
  built = build(R"({"shape": {"rows": 16}, "rules": [
                   {"kind": "kv_exact", "visits": [1], "parts": [0], "keep": "resident", "ownership": "single_copy"},
                   {"kind": "embed_weights", "keep": "host_read", "host": "pinned", "ownership": "single_copy"},
                   {"kind": "dense_weights", "layers": [0], "keep": "resident", "host": "pageable",
                    "ownership": "keep_host_for_streaming"}]})",
                &wp);
  check(built && wp.ownership.size() == m.objects.size() && single_copy(wp, kv10) && !single_copy(wp, kv11) &&
            wp.keep[size_t(kv11)] == Keep::streamed && single_copy(wp, emb) && !single_copy(wp, d0) &&
            pageable(wp, d0),
        "ownership applies per kind, visit and part: K/V visit 1 part 0 and the host_read embedding single-copy, "
        "L0 dense keep-host in pageable RAM (" + err + ")");

  auto refused = [&](const char* json, const char* word, const std::string& what) {
    plan::WalkPlan out;
    const bool refused_it = !build(json, &out);
    check(refused_it && contains(err, word), what + " is refused: " + err);
  };
  refused(R"({"shape": {"rows": 16}, "rules": [{"kind": "kv_exact", "keep": "resident", "ownership": "both"}]})",
          "ownership", "an unknown ownership word");
  refused(R"({"shape": {"rows": 16}, "rules": [{"kind": "kv_exact", "keep": "resident", "ownership": 1}]})",
          "ownership", "a non-string ownership");
  refused(R"({"shape": {"rows": 16}, "rules": [{"kind": "kv_exact", "keep": "streamed", "ownership": "single_copy"}]})",
          "single_copy", "a streamed single copy");
  refused(R"({"shape": {"rows": 16}, "rules": [{"kind": "row_result", "keep": "lent", "ownership": "single_copy"}]})",
          "single_copy", "a lent single copy");
  refused(R"({"shape": {"rows": 16}, "rules": [{"kind": "kv_exact", "keep": "resident", "host": "pageable",
                                              "ownership": "single_copy"}]})",
          "'host'", "a host tier on a single-copy resident");
  refused(R"({"shape": {"rows": 16}, "rules": [{"kind": "kv_exact", "keep": "resident", "ownership": "single_copy"},
                                              {"kind": "kv_exact", "visits": [1], "keep": "streamed"}]})",
          "K v1", "a later keep that leaves a single copy streamed");
  refused(R"({"shape": {"rows": 16}, "rules": [{"kind": "kv_exact", "keep": "resident", "owner": "x"}]})",
          "unknown key", "an unknown rule key");
}

// A manual publish binds through project_pass_walk_plan with an explicit manual source (the shape
// PlanAllocator::prepare binds a manual plan with): the file's own decisions stand, and the session's
// host-tier facts complete exactly the tiers the file left to the session -- a streamed pageable weight another
// phase reads in place is pinned, a resident another phase moves off the device keeps its host copy, the tiers
// fixed at load are restored, and the file's stage depth is neither raised nor dropped while a streamed
// pageable piece remains to stage. A single_copy resident is the one exception: it moves its only copy, so no
// host copy is restored for it.
void manual_projection_restores_session_facts() {
  const ResourceManifest m = three_layers();
  const auto key_of = [](const ResourceObject& o) {
    return o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
  };
  std::string err;
  auto project = [&](const char* json, const plan::HostTierFacts& facts) {
    plan::HandPlan hp;
    plan::WalkPlan rules;
    check(plan::parse_hand_plan_json(json, &hp, &err) && plan::build_hand_plan_walk(hp, m, &rules, &err),
          "manual projection: the plan parses and builds (" + err + ")");
    plan::WalkSource src;
    src.phase = 0;
    src.walk_plan = &rules;
    src.manifest = &m;
    src.shape = hp.shape;
    src.hand_plan = &hp;  // the explicit manual origin, as the engine's manual publish sets it
    return plan::project_pass_walk_plan(src, m, /*target_kv_indexed=*/false, facts);
  };
  const char* json = R"({"shape": {"rows": 16}, "pull_ahead": 1, "stage_ahead": 1, "default_keep": "streamed",
    "rules": [
      {"kind": "dense_weights", "layers": [0], "keep": "resident"},
      {"kind": "dense_weights", "layers": [1], "keep": "streamed", "host": "pageable"},
      {"kind": "dense_weights", "layers": [2], "keep": "streamed", "host": "pageable"}]})";

  const plan::PassProjection bare = project(json, plan::HostTierFacts{});
  check(bare.ok && bare.wp.stage_ahead == 1 && bare.wp.host_pageable.size() == m.objects.size() &&
            bare.wp.host_pageable[1] == 1 && bare.wp.host_pageable[2] == 1 &&
            (bare.wp.moves_off_device_in_other_phase.empty() || bare.wp.moves_off_device_in_other_phase[0] == 0),
        "manual projection without session facts: the file stands (stage_ahead 1, layers 1-2 pageable, no "
        "moves_off): " +
            bare.error);

  const flyx::plan::KeySet pinned{key_of(m.objects[1])};
  const flyx::plan::KeySet off_gpu{key_of(m.objects[0])};
  const flyx::plan::KeySet fixed_pageable{key_of(m.objects[2])};
  plan::HostTierFacts facts;
  facts.session_pinned_keys = &pinned;
  facts.other_phase_off_gpu_keys = &off_gpu;
  facts.fixed = true;
  facts.fixed_pageable_keys = &fixed_pageable;
  const plan::PassProjection proj = project(json, facts);
  check(proj.ok && proj.retiered, "manual projection with session facts binds (" + proj.error + ")");
  check(proj.wp.host_pageable[1] == 0 && proj.wp.host_pageable[2] == 1,
        "manual projection: layer 1 (read in place by decode) is pinned against its pageable rule, layer 2 "
        "keeps its load-fixed pageable tier");
  check(proj.wp.moves_off_device_in_other_phase.size() == m.objects.size() &&
            proj.wp.moves_off_device_in_other_phase[0] == 1,
        "manual projection: resident layer 0, moved off the device by decode, keeps its host copy");
  check(proj.wp.stage_ahead == 1,
        "manual projection: stage_ahead stays the file's 1 while layer 2 still stages from pageable RAM "
        "(never forced to 2, never dropped to 0)");
  const plan::WalkResult wr = plan::walk(m, proj.wp);
  check(wr.valid && wr.other_phase_host_bytes == 100,
        "manual projection: the walk charges layer 0's restored host copy and nothing else");

  const char* sc_json = R"({"shape": {"rows": 16}, "pull_ahead": 1, "stage_ahead": 1, "default_keep": "streamed",
    "rules": [
      {"kind": "dense_weights", "layers": [0], "keep": "resident", "ownership": "single_copy"},
      {"kind": "dense_weights", "layers": [1, 2], "keep": "streamed", "host": "pageable"}]})";
  const plan::PassProjection sc = project(sc_json, facts);
  check(sc.ok && sc.wp.keep[0] == plan::Keep::resident && single_copy(sc.wp, 0),
        "manual projection: a single_copy resident stays single_copy (" + sc.error + ")");
  check(sc.wp.moves_off_device_in_other_phase.empty() || sc.wp.moves_off_device_in_other_phase[0] == 0,
        "manual projection: no host copy is restored for the single_copy resident decode moves off");
  const plan::WalkResult sc_wr = plan::walk(m, sc.wp);
  check(sc_wr.valid && sc_wr.other_phase_host_bytes == 0,
        "manual projection: the single_copy walk charges no other-phase host copy");
}

void expert_group_size_round_trip() {
  using interfaces::StepKind;
  // 1. MoE manifest with expert_group_size = 1 exports and round-trips expert_group_size = 1.
  ResourceManifest moe;
  for (int e = 0; e < 4; ++e) {
    ResourceObject o;
    o.id = e;
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, 0};
    o.part = e;
    o.bytes = 1024;
    o.expert_first = uint32_t(e);
    o.expert_count = 1;
    moe.add_object(o);
  }
  ResourceStep s;
  s.kind = StepKind::layer;
  s.name = "L0";
  s.visit = 0;
  s.physical_layer = 0;
  for (int e = 0; e < 4; ++e) s.uses.push_back({e, 0, 1024, Access::read, 0, 0, 0, 0});
  moe.steps.push_back(s);
  plan::WalkPlan wp = plan::floor_plan(moe);
  wp.keep[0] = Keep::resident;
  plan::HandPlanShape sh{64, ManifestOrder::pass_by_pass, 0, 64};
  HandPlan exported;
  std::string json, err;
  check(plan::export_hand_plan(moe, wp, sh, "g1", "test_moe", "g1 test", &exported, &json, &err),
        "export_hand_plan G=1 succeeds: " + err);
  check(exported.expert_group_size == 1, "exported expert_group_size == 1");
  check(json.find("\"expert_group_size\": 1") != std::string::npos, "JSON writes expert_group_size: 1");
  HandPlan parsed;
  check(plan::parse_hand_plan_json(json, &parsed, &err) && parsed.expert_group_size == 1,
        "parsed expert_group_size == 1: " + err);

  // 2. Dense manifest (no expert_group objects) omits expert_group_size (0).
  ResourceManifest dense;
  const int d0 = add(dense, "dense0", ObjectKind::dense_weights, OwnerKind::layer, 0, 1024);
  ResourceStep ds;
  ds.kind = StepKind::layer;
  ds.name = "L0";
  ds.visit = 0;
  ds.physical_layer = 0;
  ds.uses.push_back({d0, 0, 1024, Access::read, 0, 0, 0, 0});
  dense.steps.push_back(ds);
  plan::WalkPlan dwp = plan::floor_plan(dense);
  HandPlan dexp;
  std::string djson;
  check(plan::export_hand_plan(dense, dwp, sh, "dense", "test_dense", "dense test", &dexp, &djson, &err),
        "export_hand_plan dense succeeds: " + err);
  check(dexp.expert_group_size == 0 && djson.find("expert_group_size") == std::string::npos,
        "dense plan omits expert_group_size");

  // 3. Invalid expert_group_size (0 or negative) is refused cleanly.
  HandPlan bad;
  check(!plan::parse_hand_plan_json(R"({"shape":{"rows":16},"expert_group_size":0,"rules":[]})", &bad, &err),
        "expert_group_size=0 refused");
}

int main(int argc, char** argv) {
  const std::string plans_dir = argc > 1 ? argv[1] : "tools/plans";
  parse_rules_and_precedence();
  parse_and_build_errors();
  shape_mismatch_refusals();
  pull_ahead_priced_by_hand();
  fit_refusals_name_the_peak();
  prefill_budgets_and_reserve_fit();
  ring2_on_inkling_manifest(plans_dir);
  ownership_field_in_plan_files(plans_dir);
  manual_projection_restores_session_facts();
  rules_from_walk_states_exactly_and_refuses();
  solve_round_trip_keeps_kv_and_ownership();
  a_plan_no_file_can_state_is_refused();
  expert_group_size_round_trip();
  return test::finish("hand_plan_test");
}
