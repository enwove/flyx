// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::walk (core/plan/resource_walk.h) on small synthetic manifests: the live set of each step by placement, the
// pull, release and write-back lists, the peak step, and the gaps between uses.
#include <vector>

#include "core/plan/resource_plan_file.h"
#include "core/plan/resource_walk.h"
#include "tests/common/check.h"

using namespace flyx;
using interfaces::Access;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepUse;
using test::check;

namespace {

int add(ResourceManifest& m, const char* name, ObjectKind kind, OwnerKind owner, int index, uint64_t bytes,
        int slices = 1, bool persistent = false) {
  ResourceObject o;
  o.name = name;
  o.kind = kind;
  o.owner = {owner, index};
  o.bytes = bytes;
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

// Three layers, one weight object each, steps 0..2, workspaces 10, 20, 30.
ResourceManifest three_layers() {
  ResourceManifest m;
  int w[3];
  for (int i = 0; i < 3; ++i) w[i] = add(m, "w", ObjectKind::dense_weights, OwnerKind::layer, i, 100);
  m.steps.push_back(step("l0", 10, {{w[0], 0, 100, Access::read}}));
  m.steps.push_back(step("l1", 20, {{w[1], 0, 100, Access::read}}));
  m.steps.push_back(step("l2", 30, {{w[2], 0, 100, Access::read}}));
  return m;
}

void resident_is_the_sum() {
  const auto m = three_layers();
  const auto r = plan::walk(m, plan::keep_everything(m, plan::Keep::resident));
  check(r.valid, "a valid walk");
  check(r.resident_bytes == 300, "resident objects add up");
  check(r.steps[0].live_bytes == 310 && r.steps[1].live_bytes == 320 && r.steps[2].live_bytes == 330,
        "resident: all weights and the step's workspace");
  check(r.peak_step == 2 && r.peak_bytes == 330, "peak is the largest step");
  check(r.h2d_total == 0, "nothing crosses PCIe");
}

void streamed_holds_this_and_the_next() {
  const auto m = three_layers();
  const auto r = plan::walk(m, plan::keep_everything(m, plan::Keep::streamed));
  // step 0: its weights, the next layer's prefetch, its workspace
  check(r.steps[0].live_bytes == 100 + 100 + 10, "step 0: own weights + next layer's prefetch + workspace");
  check(r.steps[1].live_bytes == 100 + 100 + 20, "step 1: own + next prefetch + workspace");
  check(r.steps[2].live_bytes == 100 + 30, "last step: own weights + workspace");
  check(r.peak_step == 1 && r.peak_bytes == 220, "peak 220 at step 1, not the sum 360");
  check(r.pull_before_first.size() == 1 && r.pull_before_first[0].object == 0, "layer 0 is pulled before the first step");
  check(r.steps[0].pull_for_next.size() == 1 && r.steps[0].pull_for_next[0].object == 1,
        "step 0 copies layer 1 in");
  check(r.steps[1].h2d_before == 100 && r.steps[2].h2d_before == 100, "each later step's weights cross before it");
  check(r.h2d_total == 300, "three layers cross once");
  check(r.steps[0].release.size() == 1 && r.steps[0].release[0].object == 0, "layer 0 is released after step 0");
  check(r.steps[1].release.size() == 1 && r.steps[2].release.size() == 1, "every layer is released after its step");
  check(r.steps[0].d2h_after == 0 && r.d2h_total == 0, "read-only weights are never written back");
}

void sub_batches_share_the_weights() {
  // layer-by-layer: layer 0 over two sub-batches, then layer 1 over two: the weights are one copy for both steps
  ResourceManifest m;
  const int w0 = add(m, "w0", ObjectKind::dense_weights, OwnerKind::layer, 0, 100);
  const int w1 = add(m, "w1", ObjectKind::dense_weights, OwnerKind::layer, 1, 100);
  for (int k = 0; k < 2; ++k) m.steps.push_back(step("l0", 5, {{w0, 0, 100, Access::read}}));
  for (int k = 0; k < 2; ++k) m.steps.push_back(step("l1", 5, {{w1, 0, 100, Access::read}}));
  const auto r = plan::walk(m, plan::keep_everything(m, plan::Keep::streamed));
  check(r.steps[0].live_bytes == 105 && r.steps[1].live_bytes == 100 + 100 + 5,
        "layer 1's weights arrive during layer 0's last sub-batch");
  check(r.h2d_total == 200, "each layer's weights cross once for all its sub-batches");
  check(r.steps[1].release.size() == 1 && r.steps[0].release.empty(), "released after the last sub-batch only");
}

void lent_rows_live_between_producer_and_last_reader() {
  // rows produced by step 0, read by steps 1 and 3 (an earlier layer's output a later layer reads)
  ResourceManifest m;
  const int rows = add(m, "rows", ObjectKind::row_result, OwnerKind::visit, 0, 40);
  m.steps.push_back(step("s0", 0, {{rows, 0, 40, Access::write}}));
  m.steps.push_back(step("s1", 0, {{rows, 0, 40, Access::read}}));
  m.steps.push_back(step("s2", 0, {}));
  m.steps.push_back(step("s3", 0, {{rows, 0, 40, Access::read}}));
  m.steps.push_back(step("s4", 0, {}));
  auto p = plan::keep_everything(m, plan::Keep::lent);
  auto r = plan::walk(m, p);
  check(r.steps[0].live_bytes == 40 && r.steps[2].live_bytes == 40 && r.steps[3].live_bytes == 40 &&
            r.steps[4].live_bytes == 0,
        "lent: on the card from the write to the last read");
  check(r.steps[3].release.size() == 1, "released after the last reader");
  check(r.h2d_total == 0 && r.d2h_total == 0, "lent rows cost no PCIe");

  // streamed, released between uses: steps 0 and 1 are one run (written, then read in place), released after step 1
  // and written back for the reader at step 3, which pulls it again
  p = plan::keep_everything(m, plan::Keep::streamed);
  r = plan::walk(m, p);
  check(r.steps[0].h2d_before == 0 && r.steps[1].h2d_before == 0, "an output step 0 produces is not pulled for step 1");
  check(r.steps[1].d2h_after == 40 && r.steps[1].write_back.size() == 1,
        "the rows go back to host before they are released, since step 3 needs them");
  check(r.steps[3].h2d_before == 40, "pulled again for the later reader");
  check(r.steps[2].live_bytes == 40, "step 2 holds the prefetch for step 3");
  check(r.gaps.size() == 1 && r.gaps[0].from == 1 && r.gaps[0].to == 3, "one gap between the readers");
  check(r.gaps[0].hold_byte_steps == 40 && r.gaps[0].repull_h2d == 40, "gap: hold 40 B one step or pull 40 B again");

  // hold: one run from the write to the last read, no pull and no write-back
  p.hold_between_uses.assign(m.objects.size(), 1);
  r = plan::walk(m, p);
  check(r.steps[2].live_bytes == 40 && r.h2d_total == 0, "hold: kept over the gap, never pulled");
  check(r.d2h_total == 0, "hold: it never left the card, so nothing is written back");
}

void persistent_kv_is_written_back() {
  ResourceManifest m;
  const int kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 1000, 1, true);
  StepUse u{kv, 0, 600, Access::read_write, 200};
  m.steps.push_back(step("s0", 0, {u}));
  const auto r = plan::walk(m, plan::keep_everything(m, plan::Keep::streamed));
  check(r.steps[0].h2d_before == 600, "the pages the step reads are pulled");
  check(r.steps[0].d2h_after == 200, "the pages it wrote are written back: persistent, even with no later use");
}

void write_only_row_results_need_no_pull() {
  ResourceManifest m;
  const int out = add(m, "out", ObjectKind::row_result, OwnerKind::visit, 0, 50);
  m.steps.push_back(step("s0", 0, {{out, 0, 50, Access::write}}));
  const auto r = plan::walk(m, plan::keep_everything(m, plan::Keep::streamed));
  check(r.h2d_total == 0 && r.pull_before_first.empty(), "an output nothing has produced yet is not pulled");
  check(r.d2h_total == 0, "and with no later reader it is not written back either");
}

void host_read_never_lives_on_the_card() {
  ResourceManifest m;
  const int e = add(m, "experts", ObjectKind::expert_group, OwnerKind::layer, 0, 1000);
  StepUse u{e, 0, 1000, Access::read, 0, 300};
  m.steps.push_back(step("s0", 7, {u}));
  m.steps.push_back(step("s1", 7, {u}));
  const auto r = plan::walk(m, plan::keep_everything(m, plan::Keep::host_read));
  check(r.steps[0].live_bytes == 7, "only the workspace is on the card");
  check(r.steps[0].host_read_bytes == 300 && r.host_read_total == 600, "each step reads its routed bytes in place");
}

void slices_are_separate_pieces() {
  ResourceManifest m;
  const int rows = add(m, "rows", ObjectKind::row_result, OwnerKind::visit, 0, 80, 2);
  m.steps.push_back(step("sb0", 0, {{rows, 0, 40, Access::write}}));
  m.steps.push_back(step("sb1", 0, {{rows, 1, 40, Access::write}}));
  m.steps.push_back(step("sb0", 0, {{rows, 0, 40, Access::read}}));
  m.steps.push_back(step("sb1", 0, {{rows, 1, 40, Access::read}}));
  const auto r = plan::walk(m, plan::keep_everything(m, plan::Keep::lent));
  check(r.steps[1].live_bytes == 80, "both sub-batches' rows are live while the second is produced");
  check(r.steps[3].live_bytes == 40, "slice 0 is gone after its last reader");
  const auto res = plan::walk(m, plan::keep_everything(m, plan::Keep::resident));
  check(res.steps[0].live_bytes == 80, "resident: the whole object once, not per slice");
}

void peak_detail_names_owners() {
  const auto m = three_layers();
  plan::WalkOptions o;
  o.detail = true;
  const auto r = plan::walk(m, plan::keep_everything(m, plan::Keep::streamed), o);
  const auto& live = r.steps[1].live;
  uint64_t sum = 0;
  int prefetch = 0, workspace = 0;
  for (const auto& l : live) {
    sum += l.bytes;
    prefetch += l.prefetch;
    workspace += l.object < 0;
  }
  check(sum == r.steps[1].live_bytes, "the detail adds up to the step's live bytes");
  check(prefetch == 1 && workspace == 1 && live.size() == 3, "own weights, one prefetch, one workspace");
  bool owned = false;
  for (const auto& l : live) owned |= l.object == 1 && l.owner.kind == OwnerKind::layer && l.owner.index == 1;
  check(owned, "each item names its object and owner");
}

void workspace_is_the_largest_op_not_the_sum() {
  ResourceStep s;
  s.workspace_carry_bytes = 5;
  s.workspace_ops = {{"attention", 70}, {"moe", 100}, {"bank mix", 20}};
  check(s.workspace_bytes() == 105, "carry plus the largest op");
}

void invalid_manifests_are_refused() {
  ResourceManifest m = three_layers();
  plan::WalkPlan p;
  check(!plan::walk(m, p).valid, "a plan without placements is refused");
  m.steps[0].uses.push_back({99, 0, 1, Access::read});
  check(!plan::walk(m, plan::keep_everything(m)).valid, "a use of a missing object is refused");
  m = three_layers();
  m.steps[0].uses.push_back({0, 3, 1, Access::read});
  check(!plan::walk(m, plan::keep_everything(m)).valid, "a use of a slice the object lacks is refused");
}

}  // namespace

int main() {
  resident_is_the_sum();
  streamed_holds_this_and_the_next();
  sub_batches_share_the_weights();
  lent_rows_live_between_producer_and_last_reader();
  persistent_kv_is_written_back();
  write_only_row_results_need_no_pull();
  host_read_never_lives_on_the_card();
  slices_are_separate_pieces();
  peak_detail_names_owners();
  workspace_is_the_largest_op_not_the_sum();
  invalid_manifests_are_refused();
  {
    ResourceManifest m = three_layers();
    plan::WalkOptions o;
    plan::VmmCostModel vm;
    vm.granule_bytes = 20;
    vm.map_ms_per_granule = 0.001;
    vm.unmap_ms_per_granule = 0.10;
    vm.access_ms_per_granule = 0.12;
    o.vmm = vm;
    const auto r = plan::walk(m, plan::floor_plan(m), o);
    check(r.valid, "floor_plan walk is valid");
    check(r.vmm_map_calls_total > 0 && r.vmm_unmap_calls_total >= 3 && r.vmm_overhead_total_ms > 0.0,
          "vmm mapping overhead is counted per step");
    check(r.vmm_mapped_granules_total == r.vmm_unmapped_granules_total,
          "every mapped granule is unmapped by the end of the walk");
    interfaces::ManifestRequest req;
    req.rows = 128;
    req.pass_rows = 128;
    const auto flat = plan::flatten_resource_plan(m, r, req);
    const flyx_resource_plan* cp = flat.c_plan();
    check(cp->struct_size == sizeof(flyx_resource_plan), "flat resource plan struct_size matches");
    check(cp->n_objects == m.objects.size(), "flat resource plan carries all objects");
    check(cp->n_steps == m.steps.size(), "flat resource plan carries all steps");
    check(cp->n_pull_before_first == r.pull_before_first.size(), "flat resource plan carries pull_before_first");
    check(cp->peak_bytes == r.peak_bytes, "flat resource plan carries peak_bytes");

    // Zero-timed VMM cost model is rejected (no silent 0.0 production pricing, F-08).
    plan::WalkOptions bad_vmm;
    bad_vmm.vmm = plan::VmmCostModel{20, 0.0, 0.1, 0.1};
    check(!plan::walk(m, plan::floor_plan(m), bad_vmm).valid, "zero VMM cost is refused");
  }
  {
    // Offsets and separate write offsets survive walk -> flatten (F-01), and floor_plan keeps graph/staging off PCIe.
    ResourceManifest m;
    const int kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 1000, 1, true);
    const int rows = add(m, "rows", ObjectKind::row_result, OwnerKind::visit, 0, 200, 2, false);
    const int graph = add(m, "graph", ObjectKind::graph, OwnerKind::region, 0, 50, 1, false);
    (void)graph;
    m.steps.push_back(step("s0", 0,
                           {
                               {kv, 0, 600, Access::read_write, 200, 0, 0, 400},
                               {rows, 0, 100, Access::write, 100, 0, 0, 0},
                               {rows, 1, 100, Access::write, 100, 0, 100, 100},
                           }));
    m.steps.push_back(step("s1", 0, {{rows, 1, 100, Access::read, 0, 0, 100, 0}}));
    const auto fp = plan::floor_plan(m);
    check(fp.keep[size_t(graph)] == plan::Keep::resident, "floor_plan keeps graph resident (not streamed)");
    const auto r = plan::walk(m, fp);
    check(r.valid, "offset walk is valid");
    check(r.steps[0].write_back.size() == 1 && r.steps[0].write_back[0].offset == 400 &&
              r.steps[0].write_back[0].bytes == 200,
          "KV write-back preserves tail write_offset=400, bytes=200");
    check(r.steps[0].allocate.size() == 2 && r.steps[0].allocate[1].offset == 100 &&
              r.steps[0].allocate[1].bytes == 100,
          "write-only row_result slices emit allocate pieces with real slice offsets");
    check(r.steps[1].release.size() == 1 && r.steps[1].release[0].offset == 100 &&
              r.steps[1].release[0].bytes == 100,
          "slice 1 release carries offset=100");
    interfaces::ManifestRequest req;
    const auto flat = plan::flatten_resource_plan(m, r, req);
    const auto& fs0 = flat.steps[0];
    check(fs0.write_back_count == 1 && flat.pieces[fs0.write_back_offset].offset == 400,
          "flatten carries write_back offset");
    check(fs0.alloc_count == 2 && flat.pieces[fs0.alloc_offset + 1].offset == 100,
          "flatten carries allocate offset");

    // Duplicate object keys and out-of-bounds offsets are refused.
    ResourceManifest dup = three_layers();
    dup.objects[1].key = dup.objects[0].key;
    check(!plan::walk(dup, plan::floor_plan(dup)).valid, "duplicate object keys are refused");
    ResourceManifest oob = three_layers();
    oob.steps[0].uses[0].offset = 50;
    oob.steps[0].uses[0].bytes = 60;
    check(!plan::walk(oob, plan::floor_plan(oob)).valid, "out-of-bounds use offset is refused");
  }
  {
    // Hand-written resource plan file + pull_ahead + VRAM/pinned fit validation.
    ResourceManifest m = three_layers();
    // Add 2 expert groups to layer 0.
    ResourceObject g0, g1;
    g0.name = "L0 e0";
    g0.kind = ObjectKind::expert_group;
    g0.owner = {OwnerKind::layer, 0};
    g0.bytes = 50;
    g0.part = 0;
    g1 = g0;
    g1.name = "L0 e1";
    g1.part = 1;
    const int eg0 = m.add_object(g0);
    const int eg1 = m.add_object(g1);
    m.steps[0].uses.push_back({eg0, 0, 50, Access::read});
    m.steps[0].uses.push_back({eg1, 0, 50, Access::read});

    plan::ResourcePlanFile pf;
    std::string err;
    const char* valid_json = R"({
      "shape": {"width": 32768, "order": "layer_by_layer", "sub_rows": 8192},
      "pull_ahead": 2,
      "default": "streamed",
      "dense": {"default": "streamed", "resident_layers": [0]},
      "experts": {"default": "streamed", "resident_groups": {"0": [0]}}
    })";
    check(plan::parse_resource_plan_json(valid_json, &pf, &err), "valid hand-written plan JSON parses");
    check(pf.pull_ahead == 2 && pf.width == 32768 && pf.sub_rows == 8192, "plan file shape & pull_ahead parsed");

    plan::WalkPlan wp;
    check(plan::build_walk_plan_from_file(pf, m, &wp, &err), "build_walk_plan_from_file succeeds");
    check(wp.pull_ahead == 2, "WalkPlan carries pull_ahead=2");
    check(wp.keep[0] == plan::Keep::resident && wp.keep[1] == plan::Keep::streamed, "dense layer 0 resident, layer 1 streamed");
    check(wp.keep[size_t(eg0)] == plan::Keep::resident && wp.keep[size_t(eg1)] == plan::Keep::streamed,
          "expert group 0 resident, group 1 streamed");

    const auto wr = plan::walk(m, wp);
    check(wr.valid, "walk with pull_ahead=2 succeeds");
    // Layer 2 (step 2) pulled 2 steps ahead -> pulled at step 0!
    check(wr.steps[0].pull_for_next.size() == 1 && wr.steps[0].pull_for_next[0].object == 2,
          "pull_ahead=2 issues layer 2 pull at step 0");
    // Layer 1 (step 1) pulled 2 steps ahead -> pull_before_first!
    bool l1_before_first = false;
    for (const auto& p : wr.pull_before_first) l1_before_first |= (p.object == 1);
    check(l1_before_first, "pull_ahead=2 puts step 1 pull into pull_before_first");

    // Fit checks: refuse VRAM overflow and pinned overflow with clear messages.
    check(plan::check_resource_plan_fit(wr, wr.peak_bytes, wr.host_bytes_needed, &err), "exact budget fits");
    check(!plan::check_resource_plan_fit(wr, wr.peak_bytes - 1, wr.host_bytes_needed, &err), "VRAM over-budget refused");
    check(!plan::check_resource_plan_fit(wr, wr.peak_bytes, wr.host_bytes_needed - 1, &err), "pinned over-budget refused");

    // Unknown keys and out-of-range layers/groups are refused.
    check(!plan::parse_resource_plan_json(R"({"bogus": 1})", &pf, &err), "unknown top-level key refused");
    check(!plan::parse_resource_plan_json(R"({"pull_ahead": 0})", &pf, &err), "pull_ahead=0 refused");
    check(plan::parse_resource_plan_json(R"({"dense": {"resident_layers": [99]}})", &pf, &err), "parses layer 99");
    check(!plan::build_walk_plan_from_file(pf, m, &wp, &err), "out-of-range dense layer refused against manifest");
    check(plan::parse_resource_plan_json(R"({"experts": {"resident_groups": {"0": [7]}}})", &pf, &err), "parses group 7");
    check(!plan::build_walk_plan_from_file(pf, m, &wp, &err), "out-of-range expert group refused against manifest");
    // ring_visits = 3 sets pull_ahead = 2; ring_visits < 2 is refused.
    check(plan::parse_resource_plan_json(R"({"ring_visits": 3})", &pf, &err) && pf.ring_visits == 3 &&
              pf.pull_ahead == 2,
          "ring_visits=3 sets pull_ahead=2");
    check(!plan::parse_resource_plan_json(R"({"ring_visits": 1})", &pf, &err), "ring_visits=1 refused");
  }
  return test::finish("resource_walk_test");
}
