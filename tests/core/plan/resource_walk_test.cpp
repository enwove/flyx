// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::walk (core/plan/resource_walk.h) on small synthetic manifests: the live set of each step by placement, the
// pull, release and write-back lists, the peak step, and the gaps between uses.
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <cstring>
#include <string>
#include <vector>

#include "core/plan/hand_plan.h"
#include "core/plan/piece_fifo.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "core/plan/use_timeline.h"
#include "core/plan/walk_index.h"
#include "tests/common/check.h"
#include "tests/common/held_peak_sim.h"
#include "tests/common/keep_everything.h"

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

// Detailed walks retain all intervals. Compare their exact transfer ordering,
// including the startup job and stage-ring wrap, to the compact whole-weight path.
void whole_weight_runs_match_intervals() {
  ResourceManifest m;
  for (int i = 0; i < 8; ++i) add(m, "w", ObjectKind::dense_weights, OwnerKind::layer, i, 512);
  for (int i = 0; i < 6; ++i) {
    auto st = step("visit", 32, {{0, 0, 512}, {1, 0, 512}, {2, 0, 512}, {3, 0, 512}});
    st.uses[1].read_in_place_bytes = 7 + i;
    if (i >= 2 && i < 5) st.uses.push_back({4, 0, 512});
    if (i == 0 || i == 5) st.uses.push_back({5, 0, 512});
    if (i == 3) st.uses.push_back({6, 0, 512, Access::write});
    if (i == 5) {
      st.uses.push_back({6, 0, 512});
      st.uses.push_back({7, 0, 64});
      st.uses.push_back({7, 0, 64});
      st.uses.back().offset = 256;
    }
    m.steps.push_back(std::move(st));
  }
  auto same = [](const std::vector<plan::Piece>& a, const std::vector<plan::Piece>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const auto& x, const auto& y) {
      return x.object == y.object && x.slice == y.slice && x.offset == y.offset && x.bytes == y.bytes;
    });
  };
  for (int depth : {1, 2, 4, 5}) {
    auto wp = plan::floor_plan(m);
    wp.pull_ahead = depth;
    wp.keep[0] = plan::Keep::resident;
    wp.keep[1] = plan::Keep::host_read;
    wp.hold_between_uses.assign(m.objects.size(), 0);
    wp.hold_between_uses[5] = depth == 2;
    wp.host_pageable = {0, 0, 0, 1, 1, 1, 0, 0};
    plan::WalkOptions opt;
    opt.vmm = plan::VmmCostModel{128, 0.01, 0.02, 0.03};
    opt.stage_bw_bytes_per_ms = 512.0;
    const auto a = plan::walk(m, wp, opt);
    opt.detail = true;
    const auto b = plan::walk(m, wp, opt);
    check(a.valid && b.valid && a.host_read_total == 57 && a.steps.size() == m.steps.size() &&
              a.steps.size() == b.steps.size(), "whole weights keep each step's mapped read and valid schedule");
    if (!a.valid || !b.valid || a.steps.size() != b.steps.size()) continue;
    check(a.held_peak_bytes == b.held_peak_bytes && a.host_peak_bytes == b.host_peak_bytes &&
              a.pageable_bytes == b.pageable_bytes && a.stage_ring_bytes == b.stage_ring_bytes &&
              a.h2d_total == b.h2d_total && a.d2h_total == b.d2h_total && a.gaps.size() == b.gaps.size() &&
              same(a.pull_before_first, b.pull_before_first) && same(a.stage_before_first, b.stage_before_first),
          "whole weight peaks, host copies and startup match interval accounting");
    for (size_t i = 0; i < a.steps.size(); ++i) {
      const auto& x = a.steps[i];
      const auto& y = b.steps[i];
      check(x.live_bytes == y.live_bytes && x.held_bytes == y.held_bytes &&
                x.host_read_bytes == y.host_read_bytes && x.stage_ms == y.stage_ms &&
                x.vmm_overhead_ms == y.vmm_overhead_ms && same(x.stage, y.stage) &&
                same(x.pull_for_next, y.pull_for_next) && same(x.allocate, y.allocate) &&
                same(x.release, y.release) && same(x.write_back, y.write_back),
            "whole weight events match interval accounting in object order");
    }
  }
}

void resident_is_the_sum() {
  const auto m = three_layers();
  const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::resident));
  check(r.valid, "a valid walk");
  check(r.resident_bytes == 300, "resident objects add up");
  check(r.steps[0].live_bytes == 310 && r.steps[1].live_bytes == 320 && r.steps[2].live_bytes == 330,
        "resident: all weights and the step's workspace");
  check(r.peak_step == 2 && r.peak_bytes == 330, "peak is the largest step");
  check(r.h2d_total == 0, "nothing crosses PCIe");
}

void streamed_holds_this_and_the_next() {
  const auto m = three_layers();
  const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::streamed));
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
  const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::streamed));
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
  auto p = test::keep_everything(m, plan::Keep::lent);
  auto r = plan::walk(m, p);
  check(r.steps[0].live_bytes == 40 && r.steps[2].live_bytes == 40 && r.steps[3].live_bytes == 40 &&
            r.steps[4].live_bytes == 0,
        "lent: on the card from the write to the last read");
  check(r.steps[3].release.size() == 1, "released after the last reader");
  check(r.h2d_total == 0 && r.d2h_total == 0, "lent rows cost no PCIe");

  // streamed, released between uses: steps 0 and 1 are one run (written, then read in place), released after step 1
  // and written back for the reader at step 3, which pulls it again
  p = test::keep_everything(m, plan::Keep::streamed);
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
  // read [0,600), writes [0,200) (write_offset 0): the first write is at 0, so nothing of the read union was
  // host-valid before the run — it is allocated whole, and only the written pages are written back.
  StepUse u{kv, 0, 600, Access::read_write, 200};
  m.steps.push_back(step("s0", 0, {u}));
  const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::streamed));
  check(r.steps[0].h2d_before == 0 && r.h2d_total == 0,
        "a read-after-write run pulls nothing it writes itself from byte 0");
  check(r.steps[0].allocate.size() == 1 && r.steps[0].allocate[0].bytes == 600 &&
            r.steps[0].allocate[0].offset == 0,
        "the whole read union is allocated at the run's first step");
  check(r.steps[0].d2h_after == 200, "the pages it wrote are written back: persistent, even with no later use");
}

void write_only_row_results_need_no_pull() {
  ResourceManifest m;
  const int out = add(m, "out", ObjectKind::row_result, OwnerKind::visit, 0, 50);
  m.steps.push_back(step("s0", 0, {{out, 0, 50, Access::write}}));
  const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::streamed));
  check(r.h2d_total == 0 && r.pull_before_first.empty(), "an output nothing has produced yet is not pulled");
  check(r.d2h_total == 0, "and with no later reader it is not written back either");
}

void host_read_never_lives_on_the_card() {
  ResourceManifest m;
  const int e = add(m, "experts", ObjectKind::expert_group, OwnerKind::layer, 0, 1000);
  StepUse u{e, 0, 1000, Access::read, 0, 300};
  m.steps.push_back(step("s0", 7, {u}));
  m.steps.push_back(step("s1", 7, {u}));
  const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::host_read));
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
  const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::lent));
  check(r.steps[1].live_bytes == 80, "both sub-batches' rows are live while the second is produced");
  check(r.steps[3].live_bytes == 40, "slice 0 is gone after its last reader");
  const auto res = plan::walk(m, test::keep_everything(m, plan::Keep::resident));
  check(res.steps[0].live_bytes == 80, "resident: the whole object once, not per slice");
}

void peak_detail_names_owners() {
  const auto m = three_layers();
  plan::WalkOptions o;
  o.detail = true;
  const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::streamed), o);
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

// Read-after-write pieces (F-01 residue): a run pulls only what was host-valid before it started and
// allocates the rest of its read union at its first step.  Growing KV / ShortConv state is produced during
// the run, so asking the host for the whole union would ask for rows that do not exist there yet.

// Layer-by-layer KV over 4 slices of one visit: reads grow [0,seen), writes append each slice's tail.
void read_after_write_kv_layer_by_layer_slices() {
  ResourceManifest m;
  const int kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 4000, 1, true);
  for (int slice = 0; slice < 4; ++slice) {
    const uint64_t seen = uint64_t(slice + 1) * 1000;  // 10 bytes/row x 100 rows a slice
    StepUse u{kv, 0, seen, Access::read_write, 1000, 0, 0, seen - 1000};
    m.steps.push_back(step("slice", 0, {u}));
  }
  const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::streamed));
  check(r.valid, "the 4-slice KV walk is valid");
  check(r.h2d_total == 0 && r.pull_before_first.empty(),
        "fresh KV over 4 slices: nothing is pulled, every slice's rows are produced during the run");
  bool no_pulls_in_steps = true;
  for (const auto& st : r.steps) no_pulls_in_steps &= st.pull_for_next.empty() && st.h2d_before == 0;
  check(no_pulls_in_steps, "no step pulls KV");
  check(r.steps[0].allocate.size() == 1 && r.steps[0].allocate[0].bytes == 4000 &&
            r.steps[0].allocate[0].offset == 0,
        "the run's whole union [0,4000) is allocated at its first step");
  check(r.steps[1].allocate.empty() && r.steps[2].allocate.empty() && r.steps[3].allocate.empty(),
        "later slices allocate nothing (already mapped by the run)");
  check(r.steps[3].release.size() == 1 && r.steps[3].release[0].bytes == 4000,
        "the run releases the union once, after its last slice");
  check(r.steps[3].write_back.size() == 1 && r.steps[3].write_back[0].bytes == 4000 &&
            r.steps[3].d2h_after == 4000,
        "persistent KV is written back whole after the run");
  check(r.steps[0].live_bytes == 4000 && r.steps[3].live_bytes == 4000,
        "the run's union is live throughout its steps");
}

// The owner's 32768-row single-step visit (no sub-batching): attention reads the KV it writes in the same step.
void read_after_write_kv_single_step_32768() {
  ResourceManifest m;
  constexpr uint64_t kBytes = 32768 * 8;  // 32768 rows at 8 bytes a row, one visit, one step
  const int kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, kBytes, 1, true);
  StepUse u{kv, 0, kBytes, Access::read_write, kBytes, 0, 0, 0};
  m.steps.push_back(step("visit", 0, {u}));
  const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::streamed));
  check(r.valid && r.h2d_total == 0 && r.pull_before_first.empty(),
        "one 32768-row step: the KV it reads is the KV it writes, so nothing is pulled");
  check(r.steps[0].allocate.size() == 1 && r.steps[0].allocate[0].bytes == kBytes &&
            r.steps[0].allocate[0].offset == 0,
        "the full 32768-row KV range is allocated at the step");
}

// A second prefill pass with existing context: the earlier prefix is pulled, the new tail allocated.  Both as
// one run starting mid-context, and as two chunks of one manifest separated by a gap.
void read_after_write_kv_existing_context() {
  {
    ResourceManifest m;
    const int kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 1500, 1, true);
    StepUse u{kv, 0, 1500, Access::read_write, 500, 0, 0, 1000};  // context 1000, then 500 new rows
    m.steps.push_back(step("second pass", 0, {u}));
    const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::streamed));
    check(r.pull_before_first.size() == 1 && r.pull_before_first[0].bytes == 1000 &&
              r.pull_before_first[0].offset == 0,
        "existing context: the 1000-byte prefix is pulled before the step");
    check(r.steps[0].allocate.size() == 1 && r.steps[0].allocate[0].bytes == 500 &&
              r.steps[0].allocate[0].offset == 1000,
        "and the new 500-byte tail is allocated, not pulled");
    check(r.steps[0].h2d_before == 1000 && r.steps[0].release.size() == 2,
        "h2d_before counts only the prefix; both intervals release at the run's end");
  }
  {
    ResourceManifest m;
    const int kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 1500, 1, true);
    m.steps.push_back(step("chunk 0", 0, {StepUse{kv, 0, 1000, Access::read_write, 1000, 0, 0, 0}}));
    m.steps.push_back(step("gap", 0, {}));
    m.steps.push_back(step("chunk 1", 0, {StepUse{kv, 0, 1500, Access::read_write, 500, 0, 0, 1000}}));
    const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::streamed));
    check(r.steps[0].allocate.size() == 1 && r.steps[0].allocate[0].bytes == 1000 &&
              r.steps[0].h2d_before == 0,
        "chunk 0 (fresh) allocates its KV whole, pulls nothing");
    check(r.steps[0].write_back.size() == 1 && r.steps[0].write_back[0].bytes == 1000,
        "chunk 0 writes its KV back (a later chunk reads it)");
    check(r.steps[1].pull_for_next.size() == 1 && r.steps[1].pull_for_next[0].bytes == 1000 &&
              r.steps[1].live_bytes == 1000,
        "the written-back prefix is pulled during the gap step and live there");
    check(r.steps[2].h2d_before == 1000 && r.steps[2].allocate.size() == 1 &&
              r.steps[2].allocate[0].bytes == 500 && r.steps[2].allocate[0].offset == 1000,
        "chunk 1 pulls the prefix and allocates only its new tail");
  }
}

// ShortConv state: read-write whole every step.  First run allocates (state is produced in-run); a later run
// after write-back pulls the whole state again.
void read_after_write_shortconv_state() {
  ResourceManifest m;
  const int conv = add(m, "conv", ObjectKind::recurrent_state, OwnerKind::visit, 0, 400, 1, true);
  const StepUse u{conv, 0, 400, Access::read_write, 400, 0, 0, 0};
  m.steps.push_back(step("s0", 0, {u}));
  m.steps.push_back(step("s1", 0, {u}));
  m.steps.push_back(step("gap", 0, {}));
  m.steps.push_back(step("s3", 0, {u}));
  const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::streamed));
  check(r.valid, "the ShortConv walk is valid");
  check(r.steps[0].allocate.size() == 1 && r.steps[0].allocate[0].bytes == 400 && r.steps[0].h2d_before == 0,
        "first run: state allocated whole at s0, nothing pulled");
  check(r.steps[1].write_back.size() == 1 && r.steps[1].write_back[0].bytes == 400,
        "state written back after the first run (persistent)");
  check(r.steps[2].pull_for_next.size() == 1 && r.steps[2].pull_for_next[0].bytes == 400 &&
            r.steps[3].h2d_before == 400 && r.steps[3].allocate.empty(),
        "later run: the written-back state is pulled whole, nothing allocated");
}

void invalid_manifests_are_refused() {
  ResourceManifest m = three_layers();
  plan::WalkPlan p;
  check(!plan::walk(m, p).valid, "a plan without placements is refused");
  m.steps[0].uses.push_back({99, 0, 1, Access::read});
  check(!plan::walk(m, test::keep_everything(m)).valid, "a use of a missing object is refused");
  m = three_layers();
  m.steps[0].uses.push_back({0, 3, 1, Access::read});
  check(!plan::walk(m, test::keep_everything(m)).valid, "a use of a slice the object lacks is refused");

  // The index finds the fault once, and every walk of it, detailed or not, is refused with the same reason.
  const auto refused_with = [](const ResourceManifest& bad, const char* why, const char* msg) {
    const plan::WalkIndex index(bad);
    check(index.error() && !std::strcmp(index.error(), why), msg);
    for (const bool detail : {false, true}) {
      plan::WalkOptions o;
      o.detail = detail;
      const auto r = plan::walk(index, test::keep_everything(bad), o);
      check(!r.valid && r.error && !std::strcmp(r.error, why), msg);
    }
  };
  refused_with(m, "a use names a slice the object lacks", "the reason: a missing slice");
  m.steps[2].uses.push_back({99, 0, 1, Access::read});
  refused_with(m, "a use names no object", "a missing object is named before an earlier use's bad slice");
  m.objects[1].key = m.objects[0].key;
  refused_with(m, "two objects share the same identity key", "a shared key is named before any use");
  m = three_layers();
  m.steps[1].uses.push_back({1, 0, 60, Access::read, 0, 0, 50});
  refused_with(m, "a use range exceeds the object's bytes", "the reason: a read past the end");
  m = three_layers();
  m.steps[1].uses.push_back({1, 0, 10, Access::write, 60, 0, 0, 50});
  refused_with(m, "a use write range exceeds the object's bytes", "the reason: a write past the end");
}

// walk() sizes the transient arena with plan_stream_arena and refuses the walk when that fails, instead of going on
// with a 0-byte arena that every device budget would accept.  plan_stream_arena fails only when an opened piece is
// never released or a release has no open; walk() emits both for every run of every streamed or lent piece, so no
// manifest or plan reaches that refusal, and no production switch forces it.  Checked here instead: empty and
// filtered arenas stay valid 0-byte plans, the hardest pairing walk() emits stays valid, the two pairing breaks are
// real plan_stream_arena failures, and the fit checks refuse an invalid walk, whose byte totals are all 0.
void arena_failures_refuse_the_walk() {
  {
    ResourceManifest empty;
    const auto r = plan::walk(empty, test::keep_everything(empty));
    check(r.valid && r.stream_arena_bytes == 0 && r.held_peak_bytes == 0, "an empty manifest walks with a 0-byte arena");
  }
  {
    const auto m = three_layers();
    plan::WalkOptions o;
    o.include_workspace_in_arena = false;
    const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::resident), o);
    check(r.valid && r.stream_arena_bytes == 0 && r.resident_bytes == 300,
          "an all-resident walk without workspace packing has a 0-byte arena");
    o.stream_arena_kind_mask = 0;
    const auto f = plan::walk(m, test::keep_everything(m, plan::Keep::streamed), o);
    check(f.valid && f.stream_arena_bytes == 0 && f.peak_streamed_bytes == 0 && f.peak_bytes == 220,
          "streamed kinds filtered out of the arena leave a 0-byte arena and the logical peak");
  }
  {
    ResourceManifest m;
    const int z = add(m, "z", ObjectKind::dense_weights, OwnerKind::layer, 0, 0);
    m.steps.push_back(step("s0", 0, {{z, 0, 0, Access::read}}));
    const auto r = plan::walk(m, test::keep_everything(m, plan::Keep::streamed));
    check(r.valid && r.stream_arena_bytes == 0, "a 0-byte streamed piece opens no arena lifetime");
  }
  {
    ResourceManifest m;
    const int rows = add(m, "rows", ObjectKind::row_result, OwnerKind::visit, 0, 40);
    m.steps.push_back(step("s0", 0, {{rows, 0, 40, Access::write}}));
    m.steps.push_back(step("s1", 0, {{rows, 0, 40, Access::read}}));
    plan::WalkOptions o;
    o.include_workspace_in_arena = false;
    const auto outside = plan::walk(m, test::keep_everything(m, plan::Keep::lent), o);
    check(outside.valid && outside.stream_arena_bytes == 0, "lent rows outside the arena leave it 0 bytes");
    o.include_lent_in_arena = true;
    const auto packed = plan::walk(m, test::keep_everything(m, plan::Keep::lent), o);
    check(packed.valid && packed.stream_arena_bytes >= 40,
          "lent rows packed into the arena pair their allocate and release");
  }
  {
    // One state used at steps 1, 3 and 5 with pull_ahead 3: each later run's pull would be issued at or before
    // the previous run's last step (steps 0 and 2), double-binding the piece while its write-back/release are
    // only enqueued at that step's end and reading host bytes not yet written back.  The runs therefore merge
    // into one device-resident run (steps 1..5): one allocate, one release, no re-pull, live across both gaps.
    // The arena pairing stays valid, and the peak is the single 512 B binding merged across the gaps (the
    // unsafe schedule priced a second coexisting binding on top of it).
    ResourceManifest m;
    const int st = add(m, "state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 512);
    m.steps.push_back(step("s0", 0, {}));
    m.steps.push_back(step("s1", 0, {{st, 0, 512, Access::write}}));
    m.steps.push_back(step("s2", 0, {}));
    m.steps.push_back(step("s3", 0, {{st, 0, 512, Access::read}}));
    m.steps.push_back(step("s4", 0, {}));
    m.steps.push_back(step("s5", 0, {{st, 0, 512, Access::read_write}}));
    auto wp = test::keep_everything(m, plan::Keep::streamed);
    wp.pull_ahead = 3;
    const auto r = plan::walk(m, wp);
    check(r.valid && r.steps[0].pull_for_next.empty() && r.pull_before_first.empty(),
          "no pull is issued at or before the merged run's first step");
    check(r.steps[1].allocate.size() == 1 && r.steps[5].release.size() == 1 && r.stream_arena_bytes == 512,
          "merged run allocates once at step 1 and releases once after step 5 in the arena");
    check(r.steps[2].live_bytes == 512 && r.steps[4].live_bytes == 512 && r.h2d_total == 0,
          "the state is held on the device across both gaps, never re-pulled");
    check(r.peak_bytes == 512 && r.d2h_total == 0,
          "one binding is priced in the peak, and a device-only last run writes nothing back");
  }
  {
    const auto m = three_layers();
    const auto wp = test::keep_everything(m, plan::Keep::streamed);
    const auto r = plan::walk(m, wp);
    check(r.valid && plan::plan_stream_arena(m, wp, r).valid, "the walk's own pieces pair into the arena");
    plan::WalkResult unreleased = r;
    unreleased.steps[2].release.clear();  // layer 2, pulled at step 1, never leaves
    check(!plan::plan_stream_arena(m, wp, unreleased).valid, "a pulled piece with no release has no arena");
    plan::WalkResult unopened = r;
    unopened.steps[0].pull_for_next.clear();  // layer 1 released at step 1 with no pull
    check(!plan::plan_stream_arena(m, wp, unopened).valid, "a release with no pull has no arena");

    const uint64_t huge = 1ull << 40;
    std::string err;
    plan::PrefillBudgets b;
    b.device_bytes = huge;
    b.pinned_bytes = huge;
    check(plan::check_hand_plan_fit(r, m, b, &err), "the valid walk fits generous budgets (" + err + ")");
    const auto bad = plan::walk(m, plan::WalkPlan{});
    check(!bad.valid && bad.error != nullptr && bad.held_peak_bytes == 0 && bad.arena_peak_bytes == 0 &&
              bad.peak_bytes == 0 && bad.host_peak_bytes == 0,
          "an invalid walk carries a reason and no bytes");
    err.clear();
    check(!plan::check_hand_plan_fit(bad, m, b, &err) && err.find(bad.error) != std::string::npos,
          "the device and pinned fit refuses an invalid walk and names its reason");
    b.ram_bytes = huge;
    check(!plan::check_hand_plan_fit(bad, m, b, nullptr), "the prefill budget fit refuses an invalid walk");
  }
}

// Reload order: a streamed piece's pull for a later run is issued pull_ahead steps before that run, but the
// previous run's write-back and release happen at its last step's end.  Issuing the pull at or before that step
// double-binds the piece (two arena spans for one (object, slice)) and can read stale host bytes, so walk()
// merges the later run into the previous one whenever its pull would cross that boundary; delaying just the
// pull is not possible because the executor waits positionally at the fixed pull_ahead.  A merged piece stays
// on the device across the gap: gap steps hold its bytes (peak includes them, but only one binding exists, so
// the peak drops the unsafe schedule's second coexisting binding), and no intermediate write-back or re-pull
// is priced.  Runs whose pull candidate is empty (pure writes / in-run-produced ranges) are never merged.
void reload_pull_never_crosses_previous_run() {
  const auto count_in = [](const std::vector<plan::Piece>& ps, int obj, int slice) {
    int n = 0;
    for (const auto& p : ps) n += p.object == obj && (slice < 0 || p.slice == slice);
    return n;
  };
  const auto total_pulls = [&](const plan::WalkResult& r, int obj, int slice = -1) {
    int n = count_in(r.pull_before_first, obj, slice);
    for (const auto& s : r.steps) n += count_in(s.pull_for_next, obj, slice);
    return n;
  };
  const auto total_wb = [&](const plan::WalkResult& r, int obj, int slice = -1) {
    int n = 0;
    for (const auto& s : r.steps) n += count_in(s.write_back, obj, slice);
    return n;
  };
  const auto total_allocs = [&](const plan::WalkResult& r, int obj, int slice = -1) {
    int n = 0;
    for (const auto& s : r.steps) n += count_in(s.allocate, obj, slice);
    return n;
  };
  const auto total_releases = [&](const plan::WalkResult& r, int obj, int slice = -1) {
    int n = 0;
    for (const auto& s : r.steps) n += count_in(s.release, obj, slice);
    return n;
  };
  const auto rw512 = [](int o) { return StepUse{o, 0, 512, Access::read_write, 512, 0, 0, 0}; };

  // Recurrent state, host-valid from an earlier pass, rewritten whole at steps 0 and 2 (gap 2).
  for (int pa : {2, 3}) {  // pull_ahead == gap and > gap both cross the previous run's last step (0)
    ResourceManifest m;
    const int o = add(m, "state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 512, 1, true);
    m.objects[size_t(o)].prior_host_valid = {{0, 512}};
    m.steps.push_back(step("s0", 0, {rw512(o)}));
    m.steps.push_back(step("gap", 0, {}));
    m.steps.push_back(step("s2", 0, {rw512(o)}));
    m.steps.push_back(step("end", 0, {}));
    auto wp = test::keep_everything(m, plan::Keep::streamed);
    wp.pull_ahead = pa;
    const auto r = plan::walk(m, wp);
    const std::string tag = "recurrent pull_ahead=" + std::to_string(pa) + " (gap 2): ";
    check(r.valid && total_pulls(r, o) == 1 && r.pull_before_first.size() == 1,
          tag + "one prior pull only, no re-pull issued at or before step 0");
    check(count_in(r.steps[0].write_back, o, -1) == 0 && count_in(r.steps[2].write_back, o, -1) == 1 &&
              total_releases(r, o) == 1,
          tag + "no intermediate write-back; the persistent state writes back once after the merged run");
    check(r.steps[1].live_bytes == 512 && r.peak_bytes == 512 && r.stream_arena_bytes == 512 &&
              r.h2d_total == 512 && r.d2h_total == 512,
          tag + "held across the gap with a single 512 B binding in peak and arena");
  }
  {  // pull_ahead 1 < gap 2: the re-pull at step 1 is after the write-back at step 0, so runs stay separate
    ResourceManifest m;
    const int o = add(m, "state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 512, 1, true);
    m.objects[size_t(o)].prior_host_valid = {{0, 512}};
    m.steps.push_back(step("s0", 0, {rw512(o)}));
    m.steps.push_back(step("gap", 0, {}));
    m.steps.push_back(step("s2", 0, {rw512(o)}));
    m.steps.push_back(step("end", 0, {}));
    auto wp = test::keep_everything(m, plan::Keep::streamed);
    wp.pull_ahead = 1;
    const auto r = plan::walk(m, wp);
    check(r.valid && total_pulls(r, o) == 2 && count_in(r.steps[1].pull_for_next, o, -1) == 1 &&
              count_in(r.steps[0].write_back, o, -1) == 1 && r.h2d_total == 1024,
          "recurrent pull_ahead=1: legal re-pull at step 1, write-back at step 0, two pulls priced");
  }
  // Pageable recurrent state, pull_ahead 1: the re-pull at step 1 is legal, but staging it stage_ahead steps
  // earlier would snapshot pageable host bytes before the step-0 write-back lands.  The stage clamps to
  // step 1 (the step after the write-back, coinciding with the pull), for explicit stage_ahead=2 and for the
  // default stage_ahead=0 (= pull_ahead) alike; only the first pull stages before the pass.
  for (int sa : {0, 2}) {
    ResourceManifest m;
    const int o = add(m, "state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 512, 1, true);
    m.objects[size_t(o)].prior_host_valid = {{0, 512}};
    m.steps.push_back(step("s0", 0, {rw512(o)}));
    m.steps.push_back(step("gap", 0, {}));
    m.steps.push_back(step("s2", 0, {rw512(o)}));
    m.steps.push_back(step("end", 0, {}));
    auto wp = test::keep_everything(m, plan::Keep::streamed);
    wp.pull_ahead = 1;
    wp.stage_ahead = sa;
    wp.host_pageable.assign(m.objects.size(), 0);
    wp.host_pageable[size_t(o)] = 1;
    const auto r = plan::walk(m, wp);
    const std::string tag = "pageable stage_ahead=" + std::to_string(sa) + ": ";
    check(r.valid && total_pulls(r, o) == 2 && count_in(r.steps[1].pull_for_next, o, -1) == 1,
          tag + "the re-pull still issues at step 1");
    check(count_in(r.stage_before_first, o, -1) == 1 && count_in(r.steps[0].stage, o, -1) == 0 &&
              count_in(r.steps[1].stage, o, -1) == 1,
          tag + "re-pull stages at step 1 (after the step-0 write-back), never before it");
    check(r.stage_ring_bytes == 1024, tag + "the clamped stage is priced in the staging ring");
  }
  {  // row_result written at step 0, read at step 2: pull_ahead 2 would pull at step 0, before the write-back
    ResourceManifest m;
    const int o = add(m, "rows", ObjectKind::row_result, OwnerKind::visit, 0, 256);
    m.steps.push_back(step("s0", 0, {{o, 0, 256, Access::write}}));
    m.steps.push_back(step("gap", 0, {}));
    m.steps.push_back(step("s2", 0, {{o, 0, 256, Access::read}}));
    m.steps.push_back(step("end", 0, {}));
    auto wp = test::keep_everything(m, plan::Keep::streamed);
    wp.pull_ahead = 2;
    const auto r = plan::walk(m, wp);
    check(r.valid && total_pulls(r, o) == 0 && total_wb(r, o) == 0 && total_allocs(r, o) == 1 &&
              count_in(r.steps[2].release, o, -1) == 1 && r.steps[1].live_bytes == 256 && r.peak_bytes == 256,
          "rows pull_ahead=2: written rows stay on the device to their reader, no pull or write-back");
  }
  {  // read-only weights looped at steps 0 and 2: no write-back is involved, but a re-pull at step 0 would
     // still bind a second span while the first is bound, so pull_ahead >= gap merges the loop iterations
    for (int pa : {2, 3}) {
      ResourceManifest m;
      const int o = add(m, "loopw", ObjectKind::dense_weights, OwnerKind::layer, 0, 512);
      m.steps.push_back(step("s0", 0, {{o, 0, 512, Access::read}}));
      m.steps.push_back(step("gap", 0, {}));
      m.steps.push_back(step("s2", 0, {{o, 0, 512, Access::read}}));
      m.steps.push_back(step("end", 0, {}));
      auto wp = test::keep_everything(m, plan::Keep::streamed);
      wp.pull_ahead = pa;
      const auto r = plan::walk(m, wp);
      check(r.valid && total_pulls(r, o) == 1 && r.h2d_total == 512 && r.steps[1].live_bytes == 512 &&
                count_in(r.steps[2].release, o, -1) == 1,
          "looped weights pull_ahead=" + std::to_string(pa) + ": pulled once, held across the gap");
    }
  }
  {  // Write-then-read: the later run first writes only the tail [256,512) at step 2 and reads the whole
     // [0,512) at step 3, so it pulls even though its first use reads nothing.  Checking only the first use
     // would miss it; pull_ahead 2 merges the whole run, pull_ahead 1 keeps the legal scheduled re-pull.
    const auto build = [](int pa) {
      ResourceManifest m;
      const int o = add(m, "state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 512, 1, true);
      m.steps.push_back(step("s0", 0, {{o, 0, 512, Access::read_write, 512, 0, 0, 0}}));
      m.steps.push_back(step("gap", 0, {}));
      m.steps.push_back(step("s2", 0, {{o, 0, 256, Access::write, 256, 0, 256, 256}}));
      m.steps.push_back(step("s3", 0, {{o, 0, 512, Access::read}}));
      m.steps.push_back(step("end", 0, {}));
      auto wp = test::keep_everything(m, plan::Keep::streamed);
      wp.pull_ahead = pa;
      return std::pair<ResourceManifest, int>{std::move(m), o};
    };
    {
      auto [m, o] = build(2);
      auto wp = test::keep_everything(m, plan::Keep::streamed);
      wp.pull_ahead = 2;
      const auto r = plan::walk(m, wp);
      check(r.valid && total_pulls(r, o) == 0 && count_in(r.steps[0].write_back, o, -1) == 0 &&
                count_in(r.steps[3].write_back, o, -1) == 1 && count_in(r.steps[3].release, o, -1) == 1 &&
                r.steps[1].live_bytes == 512,
          "write-then-read pull_ahead=2: tail write and whole read share the held device copy");
    }
    {
      auto [m, o] = build(1);
      auto wp = test::keep_everything(m, plan::Keep::streamed);
      wp.pull_ahead = 1;
      const auto r = plan::walk(m, wp);
      check(r.valid && total_pulls(r, o) == 1 && count_in(r.steps[1].pull_for_next, o, -1) == 1 &&
                count_in(r.steps[0].write_back, o, -1) == 1,
          "write-then-read pull_ahead=1: the scheduled re-pull at step 1 stays");
    }
  }
  {  // Three recurrent runs at steps 0, 2, 4 with pull_ahead 3: both re-pulls cross, so all merge into one
    ResourceManifest m;
    const int o = add(m, "state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 512, 1, true);
    m.objects[size_t(o)].prior_host_valid = {{0, 512}};
    m.steps.push_back(step("s0", 0, {rw512(o)}));
    m.steps.push_back(step("gap", 0, {}));
    m.steps.push_back(step("s2", 0, {rw512(o)}));
    m.steps.push_back(step("gap", 0, {}));
    m.steps.push_back(step("s4", 0, {rw512(o)}));
    m.steps.push_back(step("end", 0, {}));
    auto wp = test::keep_everything(m, plan::Keep::streamed);
    wp.pull_ahead = 3;
    const auto r = plan::walk(m, wp);
    check(r.valid && total_pulls(r, o) == 1 && total_wb(r, o) == 1 &&
              count_in(r.steps[4].write_back, o, -1) == 1 && total_releases(r, o) == 1 &&
              r.steps[1].live_bytes == 512 && r.steps[3].live_bytes == 512 && r.peak_bytes == 512,
          "three runs pull_ahead=3: one pull, one write-back, one release, held across both gaps");
  }
  {  // Multi-plane KV: data plane [0,256) and scale plane [512,768) in the same steps.  pull_ahead 2 merges
     // both planes together (no plane pull crosses); pull_ahead 1 re-pulls both planes at step 1.
    const auto build = [](int pa) {
      ResourceManifest m;
      const int o = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 768, 1, true);
      const std::vector<StepUse> rw = {{o, 0, 256, Access::read_write, 256, 0, 0, 0},
                                       {o, 0, 256, Access::read_write, 256, 0, 512, 512}};
      m.steps.push_back(step("s0", 0, rw));
      m.steps.push_back(step("gap", 0, {}));
      m.steps.push_back(step("s2", 0, rw));
      m.steps.push_back(step("end", 0, {}));
      auto wp = test::keep_everything(m, plan::Keep::streamed);
      wp.pull_ahead = pa;
      const auto r = plan::walk(m, wp);
      return std::pair<plan::WalkResult, int>{r, o};
    };
    {
      auto [r, o] = build(2);
      check(r.valid && total_pulls(r, o) == 0 && count_in(r.steps[0].write_back, o, -1) == 0 &&
                count_in(r.steps[2].write_back, o, -1) == 2 && r.steps[1].live_bytes == 768 &&
                count_in(r.steps[2].release, o, -1) == 2 && r.steps[1].streamed_padding_bytes == 256,
          "multi-plane pull_ahead=2: both planes held together, sparse write-backs only at the merged end");
    }
    {
      auto [r, o] = build(1);
      check(r.valid && total_pulls(r, o) == 2 && count_in(r.steps[1].pull_for_next, o, -1) == 2 &&
                count_in(r.steps[0].write_back, o, -1) == 2,
          "multi-plane pull_ahead=1: both planes legally re-pulled at step 1");
    }
  }
  {  // Slices are independent pieces: slice 0 merges across its gap at pull_ahead 2 while slice 1's single
     // pull and release keep their schedule; an unrelated object's pull is likewise untouched by the merge.
    ResourceManifest m;
    const int o = add(m, "state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 1024, 2, true);
    m.objects[size_t(o)].prior_host_valid = {{0, 512}};
    const int w = add(m, "other", ObjectKind::dense_weights, OwnerKind::layer, 7, 256);
    m.steps.push_back(step("s0", 0, {{o, 0, 512, Access::read_write, 512, 0, 0, 0}}));
    m.steps.push_back(step("s1", 0, {{o, 1, 512, Access::read, 0, 0, 512, 0}}));
    m.steps.push_back(step("s2", 0, {{o, 0, 512, Access::read_write, 512, 0, 0, 0}, {w, 0, 256, Access::read}}));
    m.steps.push_back(step("end", 0, {}));
    auto wp = test::keep_everything(m, plan::Keep::streamed);
    wp.pull_ahead = 2;
    const auto r = plan::walk(m, wp);
    check(r.valid && total_pulls(r, o, 0) == 1 && total_wb(r, o, 0) == 1 &&
              count_in(r.steps[2].write_back, o, 0) == 1 && count_in(r.steps[0].write_back, o, 0) == 0,
          "slice 0: merged across the gap, single write-back at its last use");
    check(total_pulls(r, o, 1) == 1 && count_in(r.pull_before_first, o, 1) == 1 &&
              count_in(r.steps[1].release, o, 1) == 1,
          "slice 1: its only pull still lands before step 0 and releases at step 1");
    check(count_in(r.steps[0].pull_for_next, w, -1) == 1,
          "unrelated weight: its step-2 pull still issues at step 0 under pull_ahead=2");
  }
  const auto total_stages = [&](const plan::WalkResult& r, int obj) {
    int n = count_in(r.stage_before_first, obj, -1);
    for (const auto& s : r.steps) n += count_in(s.stage, obj, -1);
    return n;
  };
  {  // Cascade: s0 writes [0,256), s2 writes only [256,512), s4 reads [0,512).  s2's run pulls nothing, so it stays
     // apart from s0; s4's pull crosses it, so s4 merges into s2, and the merged run then pulls [0,256) (the bytes s0
     // writes back) at step 0, s0's own last step.  The merge must cascade into s0: one run 0..4 that pulls nothing
     // and writes [0,512) back once after step 4.  Pageable, it stages nothing (a merge stopping at s2 pulled at step
     // 0 and staged that pull at step 1, after it).  Reading only the tail [256,512) at s4 crosses nothing below s2,
     // so s0 keeps its own run and write-back; pull_ahead 1 keeps three runs and the legal re-pull at step 3, staged
     // no earlier than that step (the one after s2's write-back).
    const auto build = [](uint64_t s4_offset) {
      ResourceManifest m;
      const int o = add(m, "state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 512, 1, true);
      m.steps.push_back(step("s0", 0, {{o, 0, 256, Access::write, 256, 0, 0, 0}}));
      m.steps.push_back(step("gap", 0, {}));
      m.steps.push_back(step("s2", 0, {{o, 0, 256, Access::write, 256, 0, 256, 256}}));
      m.steps.push_back(step("gap", 0, {}));
      m.steps.push_back(step("s4", 0, {{o, 0, 512 - s4_offset, Access::read, 0, 0, s4_offset, 0}}));
      m.steps.push_back(step("end", 0, {}));
      return std::pair<ResourceManifest, int>{std::move(m), o};
    };
    for (int sa : {-1, 0, 2}) {  // -1: pinned host copy; 0 and 2: pageable
      auto [m, o] = build(0);
      auto wp = test::keep_everything(m, plan::Keep::streamed);
      wp.pull_ahead = 2;
      if (sa >= 0) {
        wp.stage_ahead = sa;
        wp.host_pageable.assign(m.objects.size(), 0);
        wp.host_pageable[size_t(o)] = 1;
      }
      const auto r = plan::walk(m, wp);
      const std::string tag = sa < 0 ? std::string("cascade pull_ahead=2 pinned: ")
                                     : "cascade pull_ahead=2 pageable stage_ahead=" + std::to_string(sa) + ": ";
      check(r.valid && total_pulls(r, o) == 0 && r.h2d_total == 0, tag + "the merged run pulls nothing");
      check(total_wb(r, o) == 1 && count_in(r.steps[4].write_back, o, -1) == 1 && r.d2h_total == 512,
            tag + "no write-back at step 0: [0,512) is written back once after step 4");
      check(total_allocs(r, o) == 1 && count_in(r.steps[0].allocate, o, -1) == 1 && total_releases(r, o) == 1 &&
                count_in(r.steps[4].release, o, -1) == 1,
            tag + "one run 0..4: allocated at step 0, released after step 4");
      check(r.steps[1].live_bytes == 512 && r.steps[3].live_bytes == 512 && r.peak_bytes == 512 &&
                r.stream_arena_bytes == 512,
            tag + "held across both gaps in one 512 B binding");
      check(total_stages(r, o) == 0 && r.stage_ring_bytes == 0, tag + "nothing pulled, nothing staged");
    }
    {
      auto [m, o] = build(256);
      auto wp = test::keep_everything(m, plan::Keep::streamed);
      wp.pull_ahead = 2;
      const auto r = plan::walk(m, wp);
      check(r.valid && total_pulls(r, o) == 0 && count_in(r.steps[0].write_back, o, -1) == 1 &&
                count_in(r.steps[0].release, o, -1) == 1 && count_in(r.steps[4].write_back, o, -1) == 1 &&
                total_releases(r, o) == 2 && r.steps[1].live_bytes == 0 && r.steps[3].live_bytes == 256,
            "cascade tail read pull_ahead=2: s4 merges into s2 only; s0 keeps its own run and write-back");
    }
    for (int sa : {0, 2}) {
      auto [m, o] = build(0);
      auto wp = test::keep_everything(m, plan::Keep::streamed);
      wp.pull_ahead = 1;
      wp.stage_ahead = sa;
      wp.host_pageable.assign(m.objects.size(), 0);
      wp.host_pageable[size_t(o)] = 1;
      const auto r = plan::walk(m, wp);
      const std::string tag = "cascade pull_ahead=1 stage_ahead=" + std::to_string(sa) + ": ";
      check(r.valid && total_pulls(r, o) == 1 && count_in(r.steps[3].pull_for_next, o, -1) == 1 &&
                r.h2d_total == 512,
            tag + "three runs; s4's legal re-pull of [0,512) issues at step 3");
      check(count_in(r.steps[0].write_back, o, -1) == 1 && count_in(r.steps[2].write_back, o, -1) == 1 &&
                total_wb(r, o) == 2,
            tag + "s0 and s2 write back their own halves");
      check(total_stages(r, o) == 1 && count_in(r.steps[3].stage, o, -1) == 1,
            tag + "the re-pull stages at step 3 (after s2's write-back), never before it");
    }
  }
  {  // Multi-plane cascade (pull_ahead 2): KV data plane [0,256) and scale plane [512,768), each written in halves at
     // s0 and s2 (s2's run pulls nothing), then read whole at s4.  The merged s2..s4 run would pull both s0 halves at
     // step 0, so it cascades into s0: no pull, both planes written back only after step 4.
    ResourceManifest m;
    const int o = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 1024, 1, true);
    const auto half = [o](uint64_t off) { return StepUse{o, 0, 128, Access::write, 128, 0, off, off}; };
    const auto whole = [o](uint64_t off) { return StepUse{o, 0, 256, Access::read, 0, 0, off, 0}; };
    m.steps.push_back(step("s0", 0, {half(0), half(512)}));
    m.steps.push_back(step("gap", 0, {}));
    m.steps.push_back(step("s2", 0, {half(128), half(640)}));
    m.steps.push_back(step("gap", 0, {}));
    m.steps.push_back(step("s4", 0, {whole(0), whole(512)}));
    m.steps.push_back(step("end", 0, {}));
    auto wp = test::keep_everything(m, plan::Keep::streamed);
    wp.pull_ahead = 2;
    const auto r = plan::walk(m, wp);
    check(r.valid && total_pulls(r, o) == 0 && r.h2d_total == 0 && count_in(r.steps[0].write_back, o, -1) == 0 &&
              count_in(r.steps[2].write_back, o, -1) == 0 && count_in(r.steps[4].write_back, o, -1) == 2 &&
              r.d2h_total == 512,
          "multi-plane cascade: one run 0..4, no pull, both planes written back once after step 4");
    check(r.steps[1].live_bytes == 768 && r.steps[3].live_bytes == 768 && total_releases(r, o) == 2 &&
              r.steps[1].streamed_padding_bytes == 256 && r.steps[3].streamed_padding_bytes == 256,
          "multi-plane cascade: the planes' span stays bound across both gaps");
  }
  {  // Prior cascade (pull_ahead 2): [0,256) host-valid before the pass; s0 writes [256,512), s2 writes [512,768), s4
     // reads [0,768).  Neither write run pulls; the merged s2..s4 run would pull [0,512) at step 0 (s0's write-back
     // included), so it cascades into s0, whose merged run pulls only the prior [0,256), before the pass, and writes
     // [256,768) back once after step 4.
    ResourceManifest m;
    const int o = add(m, "state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 768, 1, true);
    m.objects[size_t(o)].prior_host_valid = {{0, 256}};
    m.steps.push_back(step("s0", 0, {{o, 0, 256, Access::write, 256, 0, 256, 256}}));
    m.steps.push_back(step("gap", 0, {}));
    m.steps.push_back(step("s2", 0, {{o, 0, 256, Access::write, 256, 0, 512, 512}}));
    m.steps.push_back(step("gap", 0, {}));
    m.steps.push_back(step("s4", 0, {{o, 0, 768, Access::read}}));
    m.steps.push_back(step("end", 0, {}));
    auto wp = test::keep_everything(m, plan::Keep::streamed);
    wp.pull_ahead = 2;
    const auto r = plan::walk(m, wp);
    check(r.valid && total_pulls(r, o) == 1 && count_in(r.pull_before_first, o, -1) == 1 &&
              r.pull_before_first[0].offset == 0 && r.pull_before_first[0].bytes == 256 && r.h2d_total == 256,
          "prior cascade: only the prior [0,256) is pulled, before the pass");
    check(total_wb(r, o) == 1 && count_in(r.steps[4].write_back, o, -1) == 1 && r.d2h_total == 512,
          "prior cascade: no write-back at step 0; [256,768) written back once after step 4");
  }
}

// Depth arithmetic at INT_MAX.  A stage at or before step 0 stages before the pass, so a stage depth reaching past the
// pass (at INT_MAX, pull_step - stage_ahead overflowed int) emits exactly the walk of a finite depth past every use,
// and an earlier run's write-back still holds the re-pull's stage to the step after it.  A pull depth at or past the
// step count emits the lists of the step-count depth, and its staging ring is sized as that depth's (pull_ahead + 1
// overflowed int at INT_MAX).
void deep_depths_stay_defined() {
  const int imax = std::numeric_limits<int>::max();
  ResourceManifest m;
  const int w0 = add(m, "w0", ObjectKind::dense_weights, OwnerKind::layer, 0, 200);
  const int w1 = add(m, "w1", ObjectKind::dense_weights, OwnerKind::layer, 3, 200);
  const int st = add(m, "state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 512, 1, true);
  m.objects[size_t(st)].prior_host_valid = {{0, 512}};
  const StepUse rw{st, 0, 512, Access::read_write, 512, 0, 0, 0};
  m.steps.push_back(step("s0", 0, {{w0, 0, 200, Access::read}, rw}));
  m.steps.push_back(step("s1", 0, {}));
  m.steps.push_back(step("s2", 0, {}));
  m.steps.push_back(step("s3", 0, {{w1, 0, 200, Access::read}, rw}));
  m.steps.push_back(step("s4", 0, {}));
  m.steps.push_back(step("s5", 0, {}));
  const int n = int(m.steps.size());
  const auto walk_at = [&](int pull, int stage) {
    auto wp = test::keep_everything(m, plan::Keep::streamed);
    wp.pull_ahead = pull;
    wp.stage_ahead = stage;
    wp.host_pageable.assign(m.objects.size(), 1);
    return plan::walk(m, wp);
  };
  const auto count_in = [](const std::vector<plan::Piece>& ps, int obj) {
    int k = 0;
    for (const auto& p : ps) k += p.object == obj;
    return k;
  };
  const auto same_pieces = [](const std::vector<plan::Piece>& a, const std::vector<plan::Piece>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i].object != b[i].object || a[i].slice != b[i].slice || a[i].offset != b[i].offset ||
          a[i].bytes != b[i].bytes)
        return false;
    }
    return true;
  };
  const auto same_walk = [&](const plan::WalkResult& a, const plan::WalkResult& b) {
    if (!a.valid || !b.valid || a.steps.size() != b.steps.size()) return false;
    if (!same_pieces(a.stage_before_first, b.stage_before_first) ||
        !same_pieces(a.pull_before_first, b.pull_before_first))
      return false;
    for (size_t s = 0; s < a.steps.size(); ++s) {
      const plan::StepWalk& x = a.steps[s];
      const plan::StepWalk& y = b.steps[s];
      if (!same_pieces(x.stage, y.stage) || !same_pieces(x.pull_for_next, y.pull_for_next) ||
          !same_pieces(x.write_back, y.write_back) || !same_pieces(x.allocate, y.allocate) ||
          !same_pieces(x.release, y.release) || x.live_bytes != y.live_bytes)
        return false;
    }
    return a.stage_ring_bytes == b.stage_ring_bytes && a.host_peak_bytes == b.host_peak_bytes &&
           a.peak_bytes == b.peak_bytes && a.h2d_total == b.h2d_total && a.d2h_total == b.d2h_total;
  };

  // pull_ahead 2: w0 and the state's first run are pulled before the pass, w1 and the state's re-pull at step 1
  // (the state's runs at steps 0 and 3 do not cross: 3 - 2 > 0).
  const auto deep = walk_at(2, imax);
  check(deep.valid && count_in(deep.pull_before_first, w0) == 1 && count_in(deep.pull_before_first, st) == 1 &&
            count_in(deep.steps[1].pull_for_next, w1) == 1 && count_in(deep.steps[1].pull_for_next, st) == 1 &&
            count_in(deep.steps[0].write_back, st) == 1,
        "stage INT_MAX, pull 2: the walk is valid, with the state's write-back at step 0 and its re-pull at step 1");
  check(count_in(deep.stage_before_first, w0) == 1 && count_in(deep.stage_before_first, w1) == 1 &&
            count_in(deep.stage_before_first, st) == 1,
        "stage INT_MAX, pull 2: w0, w1 and the state's first pull stage before the pass");
  check(count_in(deep.steps[1].stage, st) == 1 && deep.steps[1].stage.size() == 1 && deep.steps[0].stage.empty(),
        "stage INT_MAX, pull 2: the state's re-pull stages at step 1, the step after its write-back, not before");
  check(same_walk(deep, walk_at(2, n)), "stage INT_MAX emits the walk of stage n (a depth past every use)");

  // pull_ahead at or past the step count: every pull before the pass, the state's runs merged into one.
  const auto at_n = walk_at(n, 0);
  check(at_n.valid && at_n.steps[1].pull_for_next.empty() && count_in(at_n.pull_before_first, w1) == 1 &&
            count_in(at_n.pull_before_first, st) == 1 && count_in(at_n.steps[3].write_back, st) == 1 &&
            count_in(at_n.steps[0].write_back, st) == 0 && at_n.stage_ring_bytes > 0,
        "pull n: every pull and stage before the pass, the state held from step 0 to its write-back after step 3");
  check(same_walk(walk_at(imax, 0), at_n), "pull INT_MAX (stage = pull) emits and sizes the walk of pull n");
  check(same_walk(walk_at(imax, imax), at_n), "pull and stage INT_MAX emit and size the walk of pull n");
  check(same_walk(walk_at(n + 1, 0), at_n), "pull n + 1 emits and sizes the walk of pull n");
}


// Inkling-like reuse: weight W shared by two visits (steps 0 and 3), K/V written once and read by two consumers, two
// sessions' private K/V of one layer apart by key, a row result whose two slices meet in one step.
void use_timeline_follows_repeated_and_shared_uses() {
  ResourceManifest m;
  const int w = add(m, "w", ObjectKind::dense_weights, OwnerKind::layer, 0, 100);
  ResourceObject kv;
  kv.name = "kv";
  kv.kind = ObjectKind::kv_exact;
  kv.owner = {OwnerKind::visit, 0};
  kv.bytes = 64;
  kv.persistent = true;
  kv.session_id = 1;
  const int kv1 = m.add_object(kv);
  kv.session_id = 2;
  const int kv2 = m.add_object(kv);
  const int rows = add(m, "rows", ObjectKind::row_result, OwnerKind::visit, 0, 40, 2);
  m.steps.push_back(step("v0", 8, {{w, 0, 100}, {w, 0, 100}, {kv1, 0, 64, Access::read_write, 64}}));
  m.steps.push_back(step("v1", 8, {{kv1, 0, 64}, {rows, 0, 20, Access::write, 20}}));
  m.steps.push_back(step("v2", 8, {{kv1, 0, 64}, {rows, 1, 20, Access::write, 20, 0, 20, 20}}));
  m.steps.push_back(step("v3", 8, {{w, 0, 100}, {rows, 0, 20}, {rows, 1, 20, Access::read, 0, 0, 20}}));
  m.steps.push_back(step("head", 8, {}));
  const plan::UseTimeline t(m);
  ResourceManifest bad = m;
  bad.steps[3].uses.push_back({99, 0, 1});
  bad.steps[3].uses.push_back({-1, 0, 1});
  const plan::UseTimeline tb(bad);
  check(!tb.valid_references() && t.valid_references(), "index preserves invalid object references for validation");
  check(!t[size_t(w)].whole_reads && !t[size_t(kv1)].whole_reads && !t[size_t(rows)].whole_reads,
        "duplicate, mutable and sliced uses retain their exact intervals");
  auto steps_of = [&](int id) { const auto u = t.uses(id); return std::vector<int>(u.begin(), u.end()); };
  check(m.objects[size_t(kv1)].key != m.objects[size_t(kv2)].key && steps_of(kv2).empty(),
        "two sessions' K/V of one visit are two objects: one session's uses never stand for the other's");
  check(steps_of(w) == std::vector<int>{0, 3}, "a shared weight has one use per visit step, repeated uses merged");
  check(steps_of(kv1) == std::vector<int>{0, 1, 2}, "K/V read by several consumers is one object, one use per step");
  check(steps_of(rows) == std::vector<int>{1, 2, 3}, "a row result's slices are uses of one object");
  check(tb.uses(99).empty() && tb.uses(-1).empty() && tb.objects() == int(m.objects.size()) &&
            std::vector<int>(tb.uses(w).begin(), tb.uses(w).end()) == steps_of(w),
        "a use naming no object is skipped");
  check(t.next_use(w, 0) == 0 && t.next_use(w, 1) == 3 && t.next_use(w, 4) == plan::UseTimeline::kNever,
        "next_use: the first use at or after the step");
  check(t.cyclic_distance(w, 4) == 1 && t.cyclic_distance(w, 1) == 2 && t.cyclic_distance(w, 3) == 0 &&
            t.cyclic_distance(kv2, 0) == plan::UseTimeline::kNever,
        "cyclic_distance wraps past the last step when the steps run again");
  check(t[size_t(kv1)].written && t[size_t(rows)].written && !t[size_t(w)].written && !t[size_t(kv2)].written, "written: any use that writes");
  // The walk's reuse gap for the streamed shared weight is the pair of consecutive uses the timeline gives.
  const auto r = plan::walk(m, plan::floor_plan(m));
  bool gap = false;
  for (const auto& g : r.gaps) gap |= g.piece.object == w && g.from == 0 && g.to == 3;
  check(r.valid && gap, "the walk's gap for the shared weight spans its consecutive uses 0 -> 3");
}

// The residency solver's peak test: a streamed weight is on the card at step p exactly when its next use is within
// pull_ahead steps (or, held, from its first pull to its last use), whatever the gaps between its uses.
void next_use_predicts_streamed_weight_liveness() {
  ResourceManifest m;
  const int w = add(m, "w", ObjectKind::dense_weights, OwnerKind::layer, 0, 100);
  const int other = add(m, "o", ObjectKind::dense_weights, OwnerKind::layer, 1, 7);
  const std::vector<int> used = {0, 4, 5, 9};
  for (int s = 0; s < 12; ++s) {
    auto st = step("l", 4, {{other, 0, 7}});
    if (std::find(used.begin(), used.end(), s) != used.end()) st.uses.push_back({w, 0, 100});
    m.steps.push_back(std::move(st));
  }
  const plan::WalkIndex index(m);
  const plan::UseTimeline& t = index.timeline();
  for (int hold = 0; hold < 2; ++hold) {
    for (int ahead = 1; ahead <= 4; ++ahead) {
      auto wp = plan::floor_plan(m);
      wp.keep[size_t(other)] = plan::Keep::resident;
      wp.pull_ahead = ahead;
      wp.hold_between_uses.assign(m.objects.size(), uint8_t(hold));
      const auto r = plan::walk(m, wp);
      check(r.valid, "the liveness walk is valid");
      const auto reused = plan::walk(index, wp);
      check(reused.valid && r.held_peak_bytes == reused.held_peak_bytes && r.h2d_total == reused.h2d_total,
            "an index shared by every placement and one built for this walk emit the same transfers and peak");
      for (size_t i = 0; i < m.steps.size(); ++i) {
        const bool ends = i == 9 || (!hold && ((i == 0 || i == 5) && ahead < 4));
        const auto& release = reused.steps[i].release;
        check(ends ? release.size() == 1 && release.front().object == w : release.empty(),
              "release after the last consumer only when the next pull does not overlap");
      }
      bool agree = true;
      for (int p = 0; p < int(m.steps.size()); ++p) {
        const bool on_card = r.steps[size_t(p)].streamed_bytes + r.steps[size_t(p)].prefetch_bytes == 100;
        agree &= on_card == t.live(w, p, ahead, hold != 0);
      }
      check(agree, "next use within pull_ahead (held: first pull to last use) is the walk's on-card set");
    }
  }
}

// A held ring that covers a pass's need is kept while it is at most twice the need; a pass that outgrows it, or needs
// far less, takes a new ring with an eighth of slack.  The walk counts the ring in the pinned peak, and only a new ring
// is page-locked (walk_stage_ring_alloc_bytes).
void a_held_stage_ring_is_kept() {
  check(plan::kept_stage_ring_bytes(3072, 0) == 3072, "no ring held: the pass's own need");
  check(plan::kept_stage_ring_bytes(0, 3072) == 0, "a pass that stages nothing takes no ring");
  check(plan::kept_stage_ring_bytes(3072, 3072) == 3072, "the held ring of the need's size is kept");
  check(plan::kept_stage_ring_bytes(2560, 3072) == 3072, "a held ring that covers the need is kept");
  check(plan::kept_stage_ring_bytes(1536, 3072) == 3072, "a held ring of twice the need is kept");
  check(plan::kept_stage_ring_bytes(1535, 3072) == 1792, "past twice the need: a new ring, an eighth of slack, 256 B");
  check(plan::kept_stage_ring_bytes(3584, 3072) == 4096, "a need past the held ring grows it with an eighth of slack");

  ResourceManifest m;
  const uint64_t piece_bytes = 512;
  std::vector<int> w_ids;
  for (int s = 0; s < 5; ++s) {
    w_ids.push_back(add(m, ("w" + std::to_string(s) + "_a").c_str(), ObjectKind::dense_weights, OwnerKind::layer, s,
                        piece_bytes));
    w_ids.push_back(add(m, ("w" + std::to_string(s) + "_b").c_str(), ObjectKind::expert_group, OwnerKind::layer, s,
                        piece_bytes));
  }
  const auto rd = [](int o, uint64_t b) { return StepUse{o, 0, b, Access::read, 0, 0, 0, 0}; };
  for (int s = 0; s < 5; ++s)
    m.steps.push_back(step("s", s, {rd(w_ids[size_t(s * 2)], piece_bytes), rd(w_ids[size_t(s * 2 + 1)], piece_bytes)}));
  plan::WalkPlan all_pageable = plan::floor_plan(m);
  all_pageable.host_pageable.assign(m.objects.size(), 1);
  all_pageable.pull_ahead = 1;
  all_pageable.stage_ahead = 2;
  // Every layer's experts pinned: a pass that stages half as much (a prompt whose experts moved).
  plan::WalkPlan fewer = all_pageable;
  for (int s = 0; s < 5; ++s) fewer.host_pageable[size_t(w_ids[size_t(s * 2 + 1)])] = 0;

  const auto big = plan::walk(m, all_pageable);
  const auto small = plan::walk(m, fewer);
  check(big.valid && small.valid && small.stage_ring_bytes < big.stage_ring_bytes &&
            2 * small.stage_ring_bytes >= big.stage_ring_bytes,
        "the two placements need rings within twice of each other (" + std::to_string(small.stage_ring_bytes) + ", " +
            std::to_string(big.stage_ring_bytes) + ")");
  check(plan::walk_stage_ring_alloc_bytes(big) == big.stage_ring_bytes, "with no ring held the pass page-locks its own");

  plan::WalkOptions held;
  held.stage_ring_floor_bytes = big.stage_ring_bytes;
  const auto kept = plan::walk(m, fewer, held);
  check(kept.valid && kept.stage_ring_bytes == big.stage_ring_bytes && kept.stage_ring_floor_bytes == big.stage_ring_bytes,
        "the smaller need keeps the held ring");
  check(kept.host_peak_by_kind[size_t(ObjectKind::staging)] == kept.stage_ring_bytes &&
            kept.host_peak_bytes == small.host_peak_bytes + (big.stage_ring_bytes - small.stage_ring_bytes),
        "the kept ring counts whole in the pinned peak");
  check(plan::walk_stage_ring_alloc_bytes(kept) == 0, "a kept ring is not page-locked again");

  held.stage_ring_floor_bytes = small.stage_ring_bytes;
  const auto grown = plan::walk(m, all_pageable, held);
  check(grown.valid && grown.stage_ring_bytes == plan::kept_stage_ring_bytes(big.stage_ring_bytes, small.stage_ring_bytes) &&
            grown.stage_ring_bytes > big.stage_ring_bytes,
        "the larger need grows the held ring with slack");
  check(plan::walk_stage_ring_alloc_bytes(grown) == grown.stage_ring_bytes, "a grown ring is page-locked");
  check(grown.steps.size() == big.steps.size() && grown.stage_before_first == big.stage_before_first,
        "the ring's size moves no stage or pull");
}

void piece_fifo_matches_exact_ranges() {
  const auto m = three_layers();
  plan::PieceFifo pending(m);
  const plan::Piece full{0, 0, m.objects.at(0).bytes, 0};
  const plan::Piece prefix{0, 0, full.bytes / 2, 0};
  const plan::Piece tail{0, 0, prefix.bytes, prefix.bytes};
  const plan::Piece slice{0, 1, full.bytes, 0};
  const plan::Piece other{-1, 0, full.bytes, 0};
  check(pending.empty() && pending.pop(full) < 0, "an unstaged pull has no dependency");
  pending.push(prefix, 0);
  check(pending.pop(full) < 0 && pending.pop(tail) < 0, "offset and length are part of a transfer key");
  pending.push(full, 1);
  pending.push(other, 4);
  pending.push(slice, 5);
  pending.push(full, 7);
  pending.push(prefix, 8);
  pending.push(other, 10);
  check(pending.pop(full) == 1 && pending.pop(slice) == 5 && pending.pop(full) == 7 &&
            pending.pop(full) < 0 && !pending.empty(),
        "overlapping whole pieces and slices consume independent FIFO jobs");
  pending.push(full, 14);
  check(pending.pop(other) == 4 && pending.pop(prefix) == 0 && pending.pop(other) == 10 &&
            pending.pop(prefix) == 8 && pending.pop(full) == 14 && pending.empty(),
        "interleaved pieces and keys outside the manifest retain their oldest open job");
  pending.push(other, 15);
  check(pending.pop(full) < 0 && pending.pop(other) == 15, "an unrelated synthetic key cannot satisfy a pull");
  pending.push(prefix, 16);
  pending.push(tail, 17);
  check(pending.pop(tail) == 17, "a later slice can close first");
  pending.push(tail, 18);
  check(pending.pop(prefix) == 16 && pending.pop(tail) == 18 && pending.empty(), "a closed tail can be reused");
}

}  // namespace

int main() {
  piece_fifo_matches_exact_ranges();
  whole_weight_runs_match_intervals();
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
  read_after_write_kv_layer_by_layer_slices();
  read_after_write_kv_single_step_32768();
  read_after_write_kv_existing_context();
  read_after_write_shortconv_state();
  invalid_manifests_are_refused();
  arena_failures_refuse_the_walk();
  reload_pull_never_crosses_previous_run();
  deep_depths_stay_defined();
  use_timeline_follows_repeated_and_shared_uses();
  next_use_predicts_streamed_weight_liveness();
  a_held_stage_ring_is_kept();
  {
    ResourceManifest m = three_layers();
    plan::WalkOptions o;
    plan::VmmCostModel vm;
    vm.granule_bytes = 20;
    vm.map_ms_per_granule = 0.001;
    vm.unmap_ms_per_granule = 0.10;
    vm.access_ms_per_granule = 0.12;
    o.vmm = vm;
    o.held_granule_bytes = vm.granule_bytes;
    const auto r = plan::walk(m, plan::floor_plan(m), o);
    check(r.valid, "floor_plan walk is valid");
    check(r.stream_arena_bytes > 0 && r.arena_peak_bytes >= r.peak_bytes &&
              r.arena_peak_bytes == r.stream_arena_bytes,
          "unified transient arena packs workspace inside the arena so arena_peak_bytes == stream_arena_bytes");
    // Under the unified transient arena, streamed objects AND per-step workspace map once at step 0 (as one arena)
    // and emit ZERO map/unmap VMM calls during or after the pass.
    const uint64_t arena_g = (r.stream_arena_bytes + vm.granule_bytes - 1) / vm.granule_bytes;
    check(r.vmm_map_calls_total == arena_g && r.vmm_unmap_calls_total == 0 &&
              r.vmm_unmapped_granules_total == 0 && r.vmm_overhead_total_ms > 0.0,
          "unified transient arena maps once at step 0 with zero workspace or streamed unmaps");
    interfaces::ManifestRequest req;
    req.rows = 128;
    req.pass_rows = 128;
    const auto flat = plan::flatten_resource_plan(m, r, req);
    const flyx_res_pass_plan* cp = flat.c_pass();
    check(cp->struct_size == sizeof(flyx_res_pass_plan), "flat resource plan struct_size matches");
    check(cp->n_objects == m.objects.size(), "flat resource plan carries all objects");
    check(cp->n_steps == m.steps.size(), "flat resource plan carries all steps");
    check(cp->n_pull_before_first == r.pull_before_first.size(), "flat resource plan carries pull_before_first");
    check(cp->held_peak_bytes == r.held_peak_bytes, "flat resource plan carries held_peak_bytes");
    check(cp->stream_arena_bytes == r.stream_arena_bytes && cp->stream_arena_bytes > 0,
          "flat resource plan carries stream_arena_bytes");
    check(cp->pull_before_first[0].arena_offset != FLYX_RES_NO_ARENA_OFFSET,
          "flat resource plan stamps streaming-arena offsets onto pull pieces");
    check(cp->steps[0].workspace_arena_offset != FLYX_RES_NO_ARENA_OFFSET &&
              cp->steps[1].workspace_arena_offset != FLYX_RES_NO_ARENA_OFFSET &&
              cp->steps[2].workspace_arena_offset != FLYX_RES_NO_ARENA_OFFSET,
          "flat resource plan stamps workspace_arena_offset onto every workspace step");
    check(r.held_peak_bytes == test::simulate_flat_plan_held_peak(*cp, flat.is_decode, ~0u, vm.granule_bytes),
          "walk held_peak_bytes matches backend publish sim byte-for-byte");

    // Decode / non-arena workspace mode: workspace stays outside the arena and delta-resizes (10->20->30->0 = 2g).
    plan::WalkOptions o_sep = o;
    o_sep.include_workspace_in_arena = false;
    const auto r_sep = plan::walk(m, plan::floor_plan(m), o_sep);
    const uint64_t sep_arena_g = (r_sep.stream_arena_bytes + vm.granule_bytes - 1) / vm.granule_bytes;
    check(r_sep.valid && r_sep.vmm_map_calls_total == sep_arena_g + 2 && r_sep.vmm_unmap_calls_total == 1 &&
              r_sep.vmm_unmapped_granules_total == 2,
          "include_workspace_in_arena=false preserves fixed-VA workspace delta-resize accounting");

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
    // KV reads [0,600) and first writes at 400: only [0,400) was host-valid before the run (pulled before
    // step 0), the tail [400,600) is allocated.  Row slices are write-only here: allocated whole, at their
    // real slice offsets.
    check(r.pull_before_first.size() == 1 && r.pull_before_first[0].object == kv &&
              r.pull_before_first[0].offset == 0 && r.pull_before_first[0].bytes == 400,
          "KV pull is only the range before the run's first write");
    check(r.steps[0].allocate.size() == 3 && r.steps[0].allocate[0].object == kv &&
              r.steps[0].allocate[0].offset == 400 && r.steps[0].allocate[0].bytes == 200 &&
              r.steps[0].allocate[2].offset == 100 && r.steps[0].allocate[2].bytes == 100,
          "KV remainder and write-only row slices emit allocate pieces with real offsets");
    check(r.steps[1].release.size() == 1 && r.steps[1].release[0].offset == 100 &&
              r.steps[1].release[0].bytes == 100,
          "slice 1 release carries offset=100");
    interfaces::ManifestRequest req;
    const auto flat = plan::flatten_resource_plan(m, r, req);
    const auto& fs0 = flat.steps[0];
    check(fs0.write_back_count == 1 && flat.pieces[fs0.write_back_offset].offset == 400,
          "flatten carries write_back offset");
    check(fs0.alloc_count == 3 && flat.pieces[fs0.alloc_offset].offset == 400 &&
              flat.pieces[fs0.alloc_offset + 2].offset == 100,
          "flatten carries allocate offsets");
    check(flat.pull_before_first.size() == 1 && flat.pull_before_first[0].bytes == 400,
          "flatten carries the KV prefix pull");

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
    // pull_ahead > 1: the earlier pull stays live for the extra steps (the executor event ring serves it).
    ResourceManifest m = three_layers();
    plan::WalkPlan wp = test::keep_everything(m, plan::Keep::streamed);
    wp.pull_ahead = 2;
    const auto wr = plan::walk(m, wp);
    check(wr.valid, "walk with pull_ahead=2 succeeds");
    check(wr.steps[0].pull_for_next.size() == 1 && wr.steps[0].pull_for_next[0].object == 2,
          "pull_ahead=2 issues layer 2 pull at step 0");
    bool l1_before_first = false;
    for (const auto& piece : wr.pull_before_first) l1_before_first |= (piece.object == 1);
    check(l1_before_first, "pull_ahead=2 puts step 1 pull into pull_before_first");
    check(wr.steps[0].live_bytes == 310 && wr.peak_bytes == 310 && wr.peak_step == 0,
          "pull_ahead=2 keeps the earlier pull live at step 0 (peak 310 there)");
    check(wr.host_bytes_ever_needed == 300, "pull_ahead=2 host bytes are the three streamed layers");
    wp.pull_ahead = 0;
    check(!plan::walk(m, wp).valid, "pull_ahead=0 is refused");
  }
  {
    // flatten carries placements (M-1): Keep::resident -> fo.resident, WalkPlan::pull_ahead -> the header (the
    // backend pins residents at load and sizes its event ring from pull_ahead). The walk prices each resident
    // object's map once at step 0 and never unmaps it.
    ResourceManifest m;
    const int resident_obj = add(m, "res", ObjectKind::dense_weights, OwnerKind::layer, 0, 100);
    const int streamed_obj = add(m, "str", ObjectKind::dense_weights, OwnerKind::layer, 1, 200);
    m.steps.push_back(step("s0", 0,
                           {{resident_obj, 0, 100, Access::read, 0, 0, 0, 0},
                            {streamed_obj, 0, 200, Access::read, 0, 0, 0, 0}}));
    m.steps.push_back(step("s1", 0, {{resident_obj, 0, 100, Access::read, 0, 0, 0, 0}}));
    plan::WalkPlan wp = test::keep_everything(m, plan::Keep::streamed);
    wp.keep[size_t(resident_obj)] = plan::Keep::resident;
    wp.pull_ahead = 2;
    plan::WalkOptions o;
    plan::VmmCostModel vm;
    vm.granule_bytes = 20;
    vm.map_ms_per_granule = 0.001;
    vm.unmap_ms_per_granule = 0.10;
    vm.access_ms_per_granule = 0.12;
    o.vmm = vm;
    const auto wr = plan::walk(m, wp, o);
    check(wr.valid, "resident+streamed walk is valid");
    const uint64_t arena_g = (wr.stream_arena_bytes + vm.granule_bytes - 1) / vm.granule_bytes;
    check(wr.vmm_mapped_granules_total == 5 + arena_g && wr.vmm_unmapped_granules_total == 0,
          "resident 100B (5 granules) and streaming arena map once at step 0 with zero unmaps");
    interfaces::ManifestRequest req;
    req.rows = 8;
    req.pass_rows = 8;
    const auto flat = plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp);
    check(flat.header.pull_ahead == 2, "flatten carries WalkPlan pull_ahead into the header");
    check(flat.objects[size_t(resident_obj)].resident == 1 && flat.objects[size_t(streamed_obj)].resident == 0 &&
              flat.objects[size_t(resident_obj)].keep == FLYX_RES_KEEP_RESIDENT &&
              flat.objects[size_t(streamed_obj)].keep == FLYX_RES_KEEP_STREAMED,
          "flatten carries Keep placements into fo.resident and fo.keep");
  }
  {
    // Live host peak, not the ever-touched sum: persistent KV and streamed weights count whole for the pass,
    // transient row results count from first write-back to last pull, and the walk frees their host backing
    // (release_host) at that last step — two disjoint transients never overlap, so peak < ever-needed sum.
    ResourceManifest m;
    const int w = add(m, "w", ObjectKind::dense_weights, OwnerKind::layer, 0, 200);
    const int kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 100, 1, true);
    const int ta = add(m, "tmpA", ObjectKind::row_result, OwnerKind::visit, 0, 50);
    const int tb = add(m, "tmpB", ObjectKind::row_result, OwnerKind::visit, 1, 50);
    const auto rd = [](int o, uint64_t b) { return StepUse{o, 0, b, Access::read, 0, 0, 0, 0}; };
    const auto wr = [](int o, uint64_t b) { return StepUse{o, 0, b, Access::write, b, 0, 0, 0}; };
    const auto rw = [](int o, uint64_t b) { return StepUse{o, 0, b, Access::read_write, b, 0, 0, 0}; };
    m.steps.push_back(step("s0", 0, {rd(w, 200), rw(kv, 100), wr(ta, 50)}));
    m.steps.push_back(step("s1", 0, {rd(w, 200), rd(kv, 100)}));
    m.steps.push_back(step("s2", 0, {rd(w, 200), rd(kv, 100), rd(ta, 50)}));
    m.steps.push_back(step("s3", 0, {rd(w, 200), rd(kv, 100), wr(tb, 50)}));
    m.steps.push_back(step("s4", 0, {rd(w, 200), rd(kv, 100)}));
    m.steps.push_back(step("s5", 0, {rd(w, 200), rd(kv, 100), rd(tb, 50)}));
    const auto r = plan::walk(m, plan::floor_plan(m));
    check(r.valid, "host-peak walk is valid");
    check(r.host_bytes_ever_needed == 400, "host ever-needed sums all four objects (200+100+50+50)");
    check(r.host_peak_bytes == 350 && r.host_peak_step == 0,
          "host peak is the live maximum (weights+KV+one transient), not the sum");
    check(r.host_peak_by_kind[size_t(ObjectKind::dense_weights)] == 200 &&
              r.host_peak_by_kind[size_t(ObjectKind::kv_exact)] == 100 &&
              r.host_peak_by_kind[size_t(ObjectKind::row_result)] == 50,
          "host peak breaks down by kind at the peak step");
    const auto has_hrel = [&](size_t s, int obj) {
      for (const auto& p : r.steps[s].release_host)
        if (p.object == obj) return true;
      return false;
    };
    check(has_hrel(2, ta) && has_hrel(5, tb) && !has_hrel(2, tb) && !has_hrel(5, ta),
          "release_host frees each transient after its last pull");
    bool kv_or_w_released = false;
    for (const auto& st : r.steps)
      for (const auto& p : st.release_host) kv_or_w_released = kv_or_w_released || p.object == kv || p.object == w;
    check(!kv_or_w_released, "persistent objects and weights never release host backing mid-pass");
  }
  {
    // Pageable tier: a pageable object's pulls are staged stage_ahead steps before the pull issue, its bytes
    // leave the pinned peak, and the pinned staging ring ((pull_ahead+1) slots of the largest piece) joins it.
    ResourceManifest m;
    const int w = add(m, "w", ObjectKind::dense_weights, OwnerKind::layer, 0, 200);
    const int kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 100, 1, true);
    const auto rd = [](int o, uint64_t b) { return StepUse{o, 0, b, Access::read, 0, 0, 0, 0}; };
    for (int s = 0; s < 6; ++s) {
      std::vector<StepUse> uses = {rd(kv, 100)};
      if (s == 2 || s == 5) uses.push_back(rd(w, 200));
      m.steps.push_back(step("s", 0, uses));
    }
    plan::WalkPlan wp = plan::floor_plan(m);
    wp.host_pageable.assign(m.objects.size(), 0);
    wp.host_pageable[size_t(w)] = 1;
    wp.pull_ahead = 2;
    wp.stage_ahead = 3;
    plan::WalkOptions o;
    o.stage_bw_bytes_per_ms = 1000.0;  // 200 B pieces price at 0.2 ms
    const auto r = plan::walk(m, wp, o);
    check(r.valid, "pageable walk is valid");
    // w used at steps 2 and 5: pulls issue at steps 0 and 3; stages issue 3 steps earlier: before-first and step 0.
    check(r.stage_before_first.size() == 1 && r.stage_before_first[0].object == w &&
              r.stage_before_first[0].bytes == 200,
          "first pageable pull is staged before the pass");
    check(r.steps[0].stage.size() == 1 && r.steps[0].stage[0].object == w,
          "second pageable pull is staged at step 0 (pull_step 3 - stage_ahead 3)");
    check(r.stage_ms_total > 0.39 && r.stage_ms_total < 0.41, "stage time priced at the measured bandwidth");
    check(r.pageable_bytes == 200, "pageable whole-object bytes counted against RAM");
    check(r.private_pageable_bytes == 200, "private pageable bytes match pageable_bytes by default");
    check(r.stage_ring_bytes == 3 * 200, "staging ring is 3 batches (2 unpulled + 1 in-flight = 600)");
    check(r.host_peak_bytes == 100 + 600, "pinned peak is persistent KV plus the staging ring, not the pageable object");
    check(r.host_peak_by_kind[size_t(ObjectKind::dense_weights)] == 0 &&
              r.host_peak_by_kind[size_t(ObjectKind::staging)] == 600,
          "pinned peak by kind: ring under staging, pageable weights excluded");
    wp.host_file_backed.assign(m.objects.size(), 0);
    wp.host_file_backed[size_t(w)] = 1;
    const auto r_fb = plan::walk(m, wp, o);
    check(r_fb.valid && r_fb.pageable_bytes == 200 && r_fb.private_pageable_bytes == 0,
          "file-backed pageable object counts 0 private pageable bytes while retaining logical pageable_bytes");
  }
  {
    // Multi-piece stage_ahead=2 walk: 3 consecutive steps share stage_ahead=2, pull_ahead=1, multiple pieces/step;
    // compute_stage_ring_bytes sizes stage_ring_bytes for all simultaneously live pieces across steps (not just (pull_ahead+1)*max_piece).
    ResourceManifest m;
    const size_t piece_bytes = 512;
    std::vector<int> w_ids;
    for (int s = 0; s < 5; ++s) {
      w_ids.push_back(add(m, ("w" + std::to_string(s) + "_a").c_str(), ObjectKind::dense_weights, OwnerKind::layer, s, piece_bytes));
      w_ids.push_back(add(m, ("w" + std::to_string(s) + "_b").c_str(), ObjectKind::expert_group, OwnerKind::layer, s, piece_bytes));
    }
    const auto rd = [](int o, uint64_t b) { return StepUse{o, 0, b, Access::read, 0, 0, 0, 0}; };
    for (int s = 0; s < 5; ++s) {
      m.steps.push_back(step("s", s, {rd(w_ids[size_t(s * 2)], piece_bytes), rd(w_ids[size_t(s * 2 + 1)], piece_bytes)}));
    }
    plan::WalkPlan wp = plan::floor_plan(m);
    wp.host_pageable.assign(m.objects.size(), 1);
    wp.pull_ahead = 1;
    wp.stage_ahead = 2;
    const auto r = plan::walk(m, wp);
    check(r.valid, "multi-piece stage_ahead=2 walk is valid");
    // L0+L1+L2 staged before first (6 pieces = 3072 B). At step 0 L0 pull completes (issuer=-1), freeing 2 pieces before L3 stages -> 3 batches = 6 pieces peak (3072 B).
    check(r.stage_ring_bytes == 6 * piece_bytes,
          "multi-piece stage_ahead=2 staging ring holds 3-batch physical bound (6 * 512 = 3072 B, got " +
              std::to_string(r.stage_ring_bytes) + ")");
  }
  {
    // Unified host-copy rule: un-evicted resident weights need 0 host copy; resident weights moved off GPU
    // in another session phase (`moves_off_device_in_other_phase=1`) allocate at their recorded tier and
    // count in private_pageable_bytes (host=pageable) or host_peak_bytes (host=pinned).
    ResourceManifest m;
    const int w = add(m, "w_res", ObjectKind::dense_weights, OwnerKind::layer, 0, 4096);
    const auto rd = [](int o, uint64_t b) { return StepUse{o, 0, b, Access::read, 0, 0, 0, 0}; };
    m.steps.push_back(step("s0", 0, {rd(w, 4096)}));
    plan::WalkPlan wp = plan::floor_plan(m);
    wp.keep[size_t(w)] = plan::Keep::resident;
    wp.host_pageable.assign(m.objects.size(), 1);
    const auto r_unmoved = plan::walk(m, wp);
    check(r_unmoved.valid && r_unmoved.resident_bytes == 4096 && r_unmoved.pageable_bytes == 0 &&
              r_unmoved.private_pageable_bytes == 0 && r_unmoved.host_peak_bytes == 0,
          "session-resident weight with no other-phase eviction counts 0 host bytes");

    wp.moves_off_device_in_other_phase = {1};
    const auto r_pg = plan::walk(m, wp);
    check(r_pg.valid && r_pg.resident_bytes == 4096 && r_pg.pageable_bytes == 4096 &&
              r_pg.private_pageable_bytes == 4096 && r_pg.host_peak_bytes == 0,
          "S1+solver: other-phase-evicted resident pageable weight counts in pageable_bytes and private_pageable_bytes");

    wp.host_pageable[size_t(w)] = 0;
    const auto r_pin = plan::walk(m, wp);
    check(r_pin.valid && r_pin.resident_bytes == 4096 && r_pin.pageable_bytes == 0 &&
              r_pin.host_peak_bytes == 4096 &&
              r_pin.host_peak_by_kind[size_t(ObjectKind::dense_weights)] == 4096,
          "S1+solver: other-phase-evicted resident pinned weight counts in host_peak_bytes and host_peak_by_kind");
  }
  {
    // S4/S5: variable-size multi-piece ring sizing (mixed alignment & wrap gaps across pull_ahead=1/2, stage_ahead=2/3)
    // must strictly fit the runtime FIFO wrap simulator and never be smaller than the physical minimum.
    const size_t sizes[] = {300, 4096, 65536, 512, 12288, 1024, 32768, 768};
    for (int pa = 1; pa <= 2; ++pa) {
      const int sa = pa + 1;
      ResourceManifest m;
      const int n_steps = 12;
      const auto rd = [](int o, uint64_t b) { return StepUse{o, 0, b, Access::read, 0, 0, 0, 0}; };
      uint32_t rng = uint32_t(0x9E3779B9u + uint32_t(pa));
      for (int s = 0; s < n_steps; ++s) {
        rng = rng * 1664525u + 1013904223u;
        const int n_pieces = 2 + int((rng >> 16) % 3u);
        std::vector<StepUse> uses;
        for (int p = 0; p < n_pieces; ++p) {
          rng = rng * 1664525u + 1013904223u;
          const uint64_t sz = sizes[(rng >> 12) % (sizeof(sizes) / sizeof(sizes[0]))];
          const int oid = add(m, ("w_" + std::to_string(s) + "_" + std::to_string(p)).c_str(),
                              ObjectKind::expert_group, OwnerKind::layer, s * 4 + p, sz);
          uses.push_back(rd(oid, sz));
        }
        m.steps.push_back(step("s", s, uses));
      }
      plan::WalkPlan wp = plan::floor_plan(m);
      wp.host_pageable.assign(m.objects.size(), 1);
      wp.pull_ahead = pa;
      wp.stage_ahead = sa;
      const auto r = plan::walk(m, wp);
      check(r.valid && r.stage_ring_bytes > 0, "S5 variable-size walk is valid");

      // Re-run an independent FIFO ring simulator over r's ops: r.stage_ring_bytes must fit, and 256 B less must fail
      // (unless already at peak_live / (pull_ahead+1)*max_piece floor).
      auto sim_fits = [&](uint64_t cap) -> bool {
        struct Span {
          uint64_t off = 0, len = 0;
          int slot = -1;
          bool rel = false;
        };
        std::vector<Span> spans;
        struct Pending {
          int obj, slice;
          uint64_t off, bytes;
          size_t id;
        };
        std::vector<Pending> pend;
        const int ring_slots = pa + 1;
        auto slot_for = [&](int64_t issuer) -> int {
          int64_t v = issuer % ring_slots;
          return int(v < 0 ? v + ring_slots : v);
        };
        size_t f = 0;
        uint64_t head = 0, tail = 0;
        auto stage = [&](const std::vector<plan::Piece>& pcs) -> bool {
          for (const auto& p : pcs) {
            if (p.bytes == 0) continue;
            const uint64_t len = (p.bytes + 255) & ~uint64_t(255);
            if (f == spans.size()) {
              head = 0;
              tail = 0;
            }
            uint64_t off = 0;
            if (tail >= head) {
              if (cap - tail >= len) {
                off = tail;
                tail += len;
              } else if (head >= len) {
                off = 0;
                tail = len;
              } else {
                return false;
              }
            } else {
              if (head - tail >= len) {
                off = tail;
                tail += len;
              } else {
                return false;
              }
            }
            pend.push_back({p.object, p.slice, p.offset, p.bytes, spans.size()});
            spans.push_back({off, len, -1, false});
          }
          return true;
        };
        auto pull = [&](const std::vector<plan::Piece>& pcs, int slot) {
          for (const auto& p : pcs) {
            if (p.bytes == 0) continue;
            for (auto it = pend.begin(); it != pend.end(); ++it) {
              if (it->obj == p.object && it->slice == p.slice && it->off == p.offset && it->bytes == p.bytes) {
                spans[it->id].slot = slot;
                pend.erase(it);
                break;
              }
            }
          }
        };
        auto reclaim = [&](int slot) {
          for (size_t i = f; i < spans.size(); ++i)
            if (spans[i].slot == slot) spans[i].rel = true;
          while (f < spans.size() && spans[f].rel) ++f;
          if (f == spans.size()) {
            head = 0;
            tail = 0;
          } else {
            head = spans[f].off;
          }
        };
        if (!stage(r.stage_before_first)) return false;
        pull(r.pull_before_first, slot_for(-1));
        for (int s = 0; s < int(r.steps.size()); ++s) {
          if (s - pa >= -1) reclaim(slot_for(int64_t(s) - int64_t(pa)));
          if (!stage(r.steps[size_t(s)].stage)) return false;
          pull(r.steps[size_t(s)].pull_for_next, slot_for(s));
        }
        return true;
      };
      check(sim_fits(r.stage_ring_bytes), "S5: variable-size walk ring size fits FIFO ring");
      // Also check that flatten_resource_plan emits host_tier == FLYX_RES_HOST_UNSPECIFIED when walk_plan is omitted.
      interfaces::ManifestRequest req;
      req.rows = 8;
      req.pass_rows = 8;
      const auto flat_unstated = plan::flatten_resource_plan(m, r, req);
      check(!flat_unstated.objects.empty() && flat_unstated.objects[0].host_tier == FLYX_RES_HOST_UNSPECIFIED,
            "ABI 110: flatten_resource_plan emits FLYX_RES_HOST_UNSPECIFIED when plan states no tier");
    }
    {
      // M3: Single-copy 3-tier accounting: Keep::resident + OwnershipPolicy::single_copy consumes 0 bytes in
      // Pinned and Pageable RAM even if moves_off_device_in_other_phase is set; streamed/host_read objects split
      // cleanly between host_peak_bytes (Pinned) and host_pageable_peak_bytes (Pageable).
      ResourceManifest m;
      ResourceObject w_res, w_pin, w_pg;
      w_res.name = "w_res";
      w_res.kind = ObjectKind::expert_group;
      w_res.owner = {OwnerKind::layer, 0};
      w_res.part = 0;
      w_res.bytes = 1000;
      w_pin.name = "w_pin";
      w_pin.kind = ObjectKind::expert_group;
      w_pin.owner = {OwnerKind::layer, 0};
      w_pin.part = 1;
      w_pin.bytes = 600;
      w_pg.name = "w_pg";
      w_pg.kind = ObjectKind::expert_group;
      w_pg.owner = {OwnerKind::layer, 0};
      w_pg.part = 2;
      w_pg.bytes = 800;
      const int id_res = m.add_object(w_res);
      const int id_pin = m.add_object(w_pin);
      const int id_pg = m.add_object(w_pg);
      ResourceStep s0;
      s0.name = "L0";
      s0.uses.push_back({id_res, 0, 1000, Access::read, 0, 0, 0, 0});
      s0.uses.push_back({id_pin, 0, 600, Access::read, 0, 0, 0, 0});
      s0.uses.push_back({id_pg, 0, 800, Access::read, 0, 0, 0, 0});
      m.steps.push_back(s0);

      plan::WalkPlan wp;
      wp.keep = {plan::Keep::resident, plan::Keep::host_read, plan::Keep::host_read};
      wp.ownership = {plan::OwnershipPolicy::single_copy, plan::OwnershipPolicy::single_copy,
                      plan::OwnershipPolicy::single_copy};
      wp.host_tier = {int8_t(FLYX_RES_HOST_NONE), int8_t(FLYX_RES_HOST_PINNED), int8_t(FLYX_RES_HOST_PAGEABLE)};
      wp.moves_off_device_in_other_phase = {1, 1, 1};
      const plan::WalkResult wr = plan::walk(m, wp);
      check(wr.valid, "M3 single-copy 3-tier walk is valid");
      check(wr.resident_bytes == 1000, "M3 single-copy resident VRAM = 1000 B");
      check(wr.host_peak_bytes == 600, "M3 single-copy pinned peak = 600 B (0 for resident, 0 for pageable)");
      check(wr.host_pageable_peak_bytes == 800, "M3 single-copy pageable peak = 800 B");
      check(wr.other_phase_host_bytes == 0, "M3 single-copy eliminates forced other_phase double-copy charge");

      interfaces::ManifestRequest req;
      req.phase = interfaces::ManifestPhase::decode;
      req.rows = 1;
      req.pass_rows = 1;
      const auto flat = plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp);
      check(flat.objects[0].host_tier == FLYX_RES_HOST_NONE && flat.objects[0].release_source_on_move == 1,
            "M3 ABI 110: single-copy resident emits FLYX_RES_HOST_NONE + release_source_on_move=1");
      check(flat.objects[1].host_tier == FLYX_RES_HOST_PINNED && flat.objects[2].host_tier == FLYX_RES_HOST_PAGEABLE,
            "M3 ABI 110: host_tier round-trips pinned and pageable");
      check(flat.header.pageable_peak_bytes == 800, "M3 ABI 124: header carries pageable_peak_bytes");
    }
  }
  {
    // Multi-piece pageable stage batch: when one step stages 4 expert groups (4 x 200 = 800 B) for the next layer,
    // the FIFO staging ring must hold all simultaneously in-flight batches plus wrap slack, never just
    // (pull_ahead + 1) * single_piece (which would corrupt pieces 0..2 before issue_pull runs).
    ResourceManifest m;
    std::vector<int> g;
    for (int i = 0; i < 4; ++i) {
      ResourceObject o;
      o.name = "L0 g" + std::to_string(i);
      o.kind = ObjectKind::expert_group;
      o.owner = {OwnerKind::layer, 0};
      o.part = i;
      o.bytes = 200;
      g.push_back(m.add_object(o));
    }
    const auto rd = [](int o, uint64_t b) { return StepUse{o, 0, b, Access::read, 0, 0, 0, 0}; };
    m.steps.push_back(step("s0", 0, {}));
    m.steps.push_back(step("s1", 0, {rd(g[0], 200), rd(g[1], 200), rd(g[2], 200), rd(g[3], 200)}));
    plan::WalkPlan wp = plan::floor_plan(m);
    wp.host_pageable.assign(m.objects.size(), 1);
    wp.pull_ahead = 1;
    wp.stage_ahead = 1;
    const auto r = plan::walk(m, wp);
    check(r.valid, "multi-piece pageable walk is valid");
    check(r.stage_before_first.size() == 4, "all 4 expert groups staged together before first step");
    // 4 x 200 = 800 B staged consecutively before step 0 without wrapping (strictly > (pull_ahead+1)*200 = 400 B).
    check(r.stage_ring_bytes == 4 * 200,
          "multi-piece staging ring holds full in-flight batch (800 B)");
  }
  {
    // S2: decode Keep::lent row_result pieces live in the seq round arena (never ObjectTable), so decode walk +
    // publish sim must add 0 phantom row granules when exclude_decode_lent_rows is enabled.
    ResourceManifest m;
    const int res_w = add(m, "L0 dense", ObjectKind::dense_weights, OwnerKind::layer, 0, 100000);
    const int r0 = add(m, "h0", ObjectKind::row_result, OwnerKind::model, 0, 9216);
    const int r1 = add(m, "h1", ObjectKind::row_result, OwnerKind::visit, 0, 9216);
    const int r2 = add(m, "h2", ObjectKind::row_result, OwnerKind::visit, 1, 9216);
    m.steps.push_back(step("s0", 0, {{res_w, 0, 100000, Access::read, 0, 0, 0, 0},
                                     {r0, 0, 9216, Access::write, 9216, 0, 0, 0},
                                     {r1, 0, 9216, Access::write, 9216, 0, 0, 0}}));
    m.steps.push_back(step("s1", 0, {{res_w, 0, 100000, Access::read, 0, 0, 0, 0},
                                     {r0, 0, 9216, Access::read, 0, 0, 0, 0},
                                     {r1, 0, 9216, Access::read, 0, 0, 0, 0},
                                     {r2, 0, 9216, Access::write, 9216, 0, 0, 0}}));
    plan::WalkPlan wp = test::keep_everything(m, plan::Keep::resident);
    wp.keep[size_t(r0)] = plan::Keep::lent;
    wp.keep[size_t(r1)] = plan::Keep::lent;
    wp.keep[size_t(r2)] = plan::Keep::lent;
    plan::WalkOptions wo;
    wo.include_workspace_in_arena = false;
    wo.exclude_decode_lent_rows = true;
    wo.held_granule_bytes = plan::kLegacyVmmGranuleBytes;
    const auto wr = plan::walk(m, wp, wo);
    interfaces::ManifestRequest dreq;
    dreq.phase = interfaces::ManifestPhase::decode;
    dreq.round_rows = 1;
    plan::StreamArenaOptions aopt;
    aopt.include_workspace = false;
    const auto ap = plan::plan_stream_arena(m, wp, wr, aopt);
    const auto flat = plan::flatten_resource_plan(m, wr, dreq, 0, nullptr, &wp, &ap);
    const uint64_t sim_peak =
        test::simulate_flat_plan_held_peak(*flat.c_pass(), flat.is_decode, ~0u, plan::kLegacyVmmGranuleBytes);
    check(wr.valid && wr.held_peak_bytes == plan::kLegacyVmmGranuleBytes && sim_peak == wr.held_peak_bytes,
          "S2: decode held_peak_bytes and publish sim count only resident weights (0 phantom lent row granules)");
  }
  {
    // B1: unaligned follow-up turn (pos0 = 1000 cached prefix + 32768 new rows, sub_rows = 8192, alignment = 1024).
    // Slices cut by layer_major_boundaries are [24, 8192, 8192, 8192, 8168] (total 32768 rows, H = 2304 -> 288 MiB
    // per hidden object). Whole-segment direct mapping of all 49 hidden objects would map 49 * 288 MiB = 14,112 MiB
    // (13.78 GiB). Verify the per-step live-root direct acquire/release policy bounds mapped row bytes by the live
    // root set across all 48 Inkling-2 visits (6 prelude + 3x12 core + 6 coda, attn_res_block = 4) and releases to 0.
    constexpr int kHidden = 2304;
    constexpr uint64_t kRowBytes = uint64_t(kHidden) * sizeof(float);
    constexpr int kTotalRows = 32768;
    constexpr int kPos0 = 1000;
    constexpr int kAlign = 1024;
    constexpr int kSubRows = 8192;
    std::vector<int> slice_rows;
    {
      int cur = 0;
      const int rem_align = (kAlign - (kPos0 % kAlign)) % kAlign;
      if (rem_align > 0 && rem_align < kTotalRows) {
        slice_rows.push_back(rem_align);
        cur += rem_align;
      }
      while (cur < kTotalRows) {
        const int take = std::min(kSubRows, kTotalRows - cur);
        slice_rows.push_back(take);
        cur += take;
      }
    }
    check(slice_rows.size() == 5 && slice_rows[0] == 24 && slice_rows[1] == 8192 && slice_rows[4] == 8168,
          "unaligned follow-up turn (pos0=1000, 32768 rows, sub=8192) cuts into 5 slices [24, 8192, 8192, 8192, 8168]");

    struct SliceSim {
      int x_cur = -1, prelude_cur = -1, loop_bank_out = -1;
      std::vector<int> res, prelude, loop;
      std::vector<int> mapped;
    };
    std::vector<SliceSim> ss(slice_rows.size());
    uint64_t live_bytes = 0, peak_bytes = 0;
    size_t peak_live_objs = 0;
    auto has_id = [](const std::vector<int>& v, int id) {
      return std::find(v.begin(), v.end(), id) != v.end();
    };
    auto acquire = [&](size_t j, int id) {
      if (id < 0 || has_id(ss[j].mapped, id)) return;
      ss[j].mapped.push_back(id);
      live_bytes += uint64_t(slice_rows[j]) * kRowBytes;
      if (live_bytes > peak_bytes) peak_bytes = live_bytes;
      if (ss[j].mapped.size() > peak_live_objs) peak_live_objs = ss[j].mapped.size();
    };
    auto gc = [&](size_t j) {
      std::vector<int> roots;
      auto add_r = [&](int id) {
        if (id >= 0 && !has_id(roots, id)) roots.push_back(id);
      };
      add_r(ss[j].x_cur);
      add_r(ss[j].prelude_cur);
      add_r(ss[j].loop_bank_out);
      for (int id : ss[j].res) add_r(id);
      for (int id : ss[j].prelude) add_r(id);
      for (int id : ss[j].loop) add_r(id);
      std::vector<int> kept;
      for (int id : ss[j].mapped) {
        if (has_id(roots, id))
          kept.push_back(id);
        else
          live_bytes -= uint64_t(slice_rows[j]) * kRowBytes;
      }
      ss[j].mapped.swap(kept);
    };

    // Embed writes h0 across all slices.
    for (size_t j = 0; j < ss.size(); ++j) {
      acquire(j, 0);
      ss[j].x_cur = 0;
      gc(j);
    }
    // 48 Inkling visits: prelude L0..L5 (v=0..5), 3x loop L6..L17 (v=6..41), coda L18..L23 (v=42..47).
    int v = 0;
    auto run_visit = [&](int phys, bool need_loop) {
      const bool res_push = (phys % 4 == 0);
      for (size_t j = 0; j < ss.size(); ++j) {
        acquire(j, ss[j].x_cur);
        acquire(j, v + 1);
        for (int id : ss[j].res) acquire(j, id);
        if (need_loop) {
          acquire(j, ss[j].loop_bank_out);
          for (int id : ss[j].loop) acquire(j, id);
        }
        if (res_push) ss[j].res.push_back(ss[j].x_cur);
        ss[j].x_cur = v + 1;
        gc(j);
      }
      ++v;
    };
    for (int p = 0; p < 6; ++p) run_visit(p, false);
    for (size_t j = 0; j < ss.size(); ++j) {  // LOOP_PRELUDE
      ss[j].prelude_cur = ss[j].x_cur;
      ss[j].prelude = ss[j].res;
    }
    for (int pass = 0; pass < 3; ++pass) {
      if (pass > 0) {
        for (size_t j = 0; j < ss.size(); ++j) {  // LOOP_NEXT
          const size_t skip = ss[j].prelude.size() + 1;
          ss[j].loop_bank_out = ss[j].x_cur;
          ss[j].loop.clear();
          for (size_t k = skip; k < ss[j].res.size(); ++k) ss[j].loop.push_back(ss[j].res[k]);
          ss[j].x_cur = ss[j].prelude_cur;
          ss[j].res = ss[j].prelude;
          gc(j);
        }
      }
      for (int p = 6; p < 18; ++p) run_visit(p, pass > 0);
    }
    for (int p = 18; p < 24; ++p) run_visit(p, false);
    for (size_t j = 0; j < ss.size(); ++j) {  // HEAD + pass exit release
      acquire(j, ss[j].x_cur);
      for (int id : ss[j].res) acquire(j, id);
      live_bytes -= uint64_t(ss[j].mapped.size()) * uint64_t(slice_rows[j]) * kRowBytes;
      ss[j].mapped.clear();
    }
    const uint64_t one_hidden_bytes = uint64_t(kTotalRows) * kRowBytes;  // 288 MiB
    const uint64_t whole_segment_bytes = 49ull * one_hidden_bytes;       // 14,112 MiB
    check(v == 48 && live_bytes == 0, "unaligned 48-visit follow-up pass completes and releases all direct row bytes");
    // Worst-case live root set across Inkling's 48 visits: res_depth(6) + loop_depth(2) + prelude_cur(1) +
    // loop_bank_out(1) + x_cur(1) + visit_out(1) = 12 objects (12*288 = 3,456 MiB, < 25% of 49*288 = 14,112 MiB).
    check(peak_live_objs <= 12 && peak_bytes <= 12ull * one_hidden_bytes && peak_bytes < whole_segment_bytes / 4,
          "B1: live-root direct row GC bounds peak mapped bytes to live-slice need (<= 12x288 MiB vs 49x288 MiB)");
  }
  {
    // Part 1 physics: a weight kept resident for the whole pass needs a host copy ONLY if another phase in the
    // session (e.g. decode layout) moves it off the GPU.
    ResourceManifest m;
    const int w0 = add(m, "w0", ObjectKind::dense_weights, OwnerKind::layer, 0, 300);
    const int w1 = add(m, "w1", ObjectKind::dense_weights, OwnerKind::layer, 1, 500);
    const auto rd = [](int o, uint64_t b) { return StepUse{o, 0, b, Access::read, 0, 0, 0, 0}; };
    m.steps.push_back(step("s0", 0, {rd(w0, 300)}));
    m.steps.push_back(step("s1", 0, {rd(w1, 500)}));

    plan::WalkPlan wp = test::keep_everything(m, plan::Keep::resident);
    const auto single = plan::walk(m, wp);
    check(single.valid && single.resident_bytes == 800 && single.host_bytes_ever_needed == 0 &&
              single.host_peak_bytes == 0 && single.pageable_bytes == 0 && single.other_phase_host_bytes == 0,
          "resident weights need zero host copy when no other phase moves them off GPU");

    wp.moves_off_device_in_other_phase = {0, 1};  // w1 moves off GPU in decode; w0 stays resident in both phases
    const auto two_phase = plan::walk(m, wp);
    check(two_phase.valid && two_phase.resident_bytes == 800 && two_phase.host_bytes_ever_needed == 500 &&
              two_phase.host_peak_bytes == 500 && two_phase.pageable_bytes == 0 &&
              two_phase.other_phase_host_bytes == 500,
          "only the resident weight evicted by another phase counts a host copy");

    wp.moves_off_device_in_other_phase = {0};
    check(!plan::walk(m, wp).valid, "mismatched moves_off_device_in_other_phase length is refused");
  }
  {
    // A weight the pass keeps off the device lives in its host copy for the whole pass even when no step reads it
    // (a drafter part a prompt never reads): pinned, it is in the pinned peak; pageable, in the private pageable bytes.
    ResourceManifest m;
    const int w0 = add(m, "w0", ObjectKind::dense_weights, OwnerKind::layer, 0, 300);
    const int dr = add(m, "drafter layer", ObjectKind::drafter_weights, OwnerKind::model, 0, 700);
    const auto rd = [](int o, uint64_t b) { return StepUse{o, 0, b, Access::read, 0, 0, 0, 0}; };
    m.steps.push_back(step("s0", 0, {rd(w0, 300)}));
    m.steps.push_back(step("s1", 0, {rd(w0, 300)}));

    plan::WalkPlan wp = test::keep_everything(m, plan::Keep::resident);
    wp.keep[size_t(dr)] = plan::Keep::streamed;
    const auto pinned = plan::walk(m, wp);
    check(pinned.valid && pinned.resident_bytes == 300 && pinned.h2d_total == 0 && pinned.host_peak_bytes == 700 &&
              pinned.host_bytes_ever_needed == 700 && pinned.pageable_bytes == 0,
          "an unread weight kept off the device counts its pinned host copy in the pass's pinned peak");

    wp.host_pageable.assign(m.objects.size(), 0);
    wp.host_pageable[size_t(dr)] = 1;
    const auto pageable = plan::walk(m, wp);
    check(pageable.valid && pageable.host_peak_bytes == 0 && pageable.pageable_bytes == 700 &&
              pageable.private_pageable_bytes == 700,
          "an unread weight kept off the device in pageable RAM counts in the private pageable bytes");

    wp = test::keep_everything(m, plan::Keep::resident);
    const auto resident = plan::walk(m, wp);
    check(resident.valid && resident.resident_bytes == 1000 && resident.host_peak_bytes == 0,
          "an unread weight kept on the device needs no host copy");
  }
  {
    // Multi-plane FP8 KV sparse write-back + non-visit drafter K/V decode exclusion:
    // 1) A 1M-capacity FP8 KV plane writing 16 MiB data + 0.5 MiB scales emits two sparse write_back pieces
    //    and bills only the touched sparse host granules (20 MiB), not full 1,058 MiB capacity.
    // 2) In decode (exclude_decode_lent_rows=true), non-visit Keep::lent drafter K/V (OwnerKind::model) is
    //    excluded from held_peak_bytes (already allocated unpaged in flyx_seq).
    ResourceManifest m;
    const uint64_t g = 2ull << 20;
    const uint64_t scale_base = 512ull * g;  // 1024 MiB
    const uint64_t kv_cap = scale_base + 17ull * g;
    const int kv = add(m, "kv_fp8", ObjectKind::kv_exact, OwnerKind::visit, 0, kv_cap, 1, true);
    const int dkv = add(m, "drafter K/V 0", ObjectKind::kv_exact, OwnerKind::model, 0, 256ull * g, 1, true);
    const uint64_t data_wb = 16ull << 20;
    const uint64_t scale_wb = 512ull << 10;
    m.steps.push_back(step("prefill_v0", 0,
                           {StepUse{kv, 0, data_wb, Access::read_write, data_wb, 0, 0, 0},
                            StepUse{kv, 0, scale_wb, Access::read_write, scale_wb, 0, scale_base, scale_base}}));
    plan::WalkPlan wp = plan::floor_plan(m);
    wp.keep[size_t(dkv)] = plan::Keep::lent;
    wp.host_pageable.assign(m.objects.size(), 0);
    wp.host_pageable[size_t(kv)] = 1;
    plan::WalkOptions opt;
    opt.held_granule_bytes = g;
    const auto wr = plan::walk(m, wp, opt);
    check(wr.valid && wr.steps[0].write_back.size() == 2 && wr.d2h_total == data_wb + scale_wb,
          "multi-plane FP8 KV emits two disjoint sparse write_back pieces without bridging the empty gap");
    check(wr.private_pageable_bytes == 18ull << 20 && wr.host_pageable_peak_bytes == 18ull << 20,
          "multi-plane FP8 KV bills only sparse touched host granules (16 MiB data + 2 MiB scale granule)");

    ResourceManifest dm;
    const int dec_dkv = add(dm, "drafter K/V 0", ObjectKind::kv_exact, OwnerKind::model, 0, 64ull * g, 1, true);
    dm.steps.push_back(step("drafter_round", 0,
                            {StepUse{dec_dkv, 0, 64ull * g, Access::read_write, g, 0, 0, 63ull * g}}));
    plan::WalkPlan dwp = test::keep_everything(dm, plan::Keep::lent);
    plan::WalkOptions dopt;
    dopt.held_granule_bytes = g;
    dopt.exclude_decode_lent_rows = true;
    const auto dwr = plan::walk(dm, dwp, dopt);
    check(dwr.valid && dwr.held_peak_bytes == 0,
          "decode walk excludes non-visit Keep::lent drafter K/V from held_peak_bytes");
  }
  {
    // A continuation at position 256 on a 128-slot FP8 ring needs the preceding seven
    // slots and writes slots 0..43. Neither plane's untouched middle is a write.
    ResourceManifest m;
    const int kv = add(m, "ring", ObjectKind::kv_exact, OwnerKind::visit, 0, 9216, 1, true);
    m.objects[size_t(kv)].prior_host_valid = {{0, 9216}};
    m.steps.push_back(step("wrap", 0,
                           {{kv, 0, 448, Access::read, 0, 0, 7744, 0},
                            {kv, 0, 2816, Access::read_write, 2816, 0, 0, 0},
                            {kv, 0, 56, Access::read, 0, 0, 9160, 0},
                            {kv, 0, 352, Access::read_write, 352, 0, 8192, 8192}}));
    const auto wp = test::keep_everything(m, plan::Keep::streamed);
    const auto wr = plan::walk(m, wp);
    check(wr.valid && wr.h2d_total == 504 && wr.d2h_total == 3168, "wrap transfers only prior and new slots");
    if (wr.valid) {
      const auto& a = wr.steps[0].allocate;
      check(a.size() == 2 && a[0].offset == 0 && a[0].bytes == 2816 && a[1].offset == 8192 && a[1].bytes == 352 &&
                wr.steps[0].release.size() == 4,
            "wrap acquires no dirty gap in either plane and releases just the four acquired pieces");
      const auto arena = plan::plan_stream_arena(m, wp, wr);
      bool linear = arena.valid && arena.lifetimes.size() == 4;
      for (const auto& lt : arena.lifetimes)
        linear = linear && lt.arena_offset == lt.piece_offset;
      check(linear && wr.steps[0].streamed_padding_bytes == 5544 && arena.peak_streamed_bytes == 9216 &&
                plan::validate_stream_arena(m, wp, wr, arena),
            "wrap keeps a single linear base across both gaps and accounts for all padding");
      auto shifted = arena;
      for (auto& lt : shifted.lifetimes)
        if (lt.piece_offset == 8192) lt.arena_offset += 256;
      check(!plan::validate_stream_arena(m, wp, wr, shifted), "a misaligned scale plane inside a gap is rejected");
    }
  }
  {
    // ABI 115 demand-paged persistent state: a 1M-capacity FP8 kv_exact object (512 MiB data + 16 MiB scale)
    // whose active step uses touch only [0, 16 MiB) data and [512 MiB, 512.5 MiB) scale bills ONLY the active
    // granules (18 MiB) under BOTH Keep::resident and Keep::host_read, emits 2 disjoint resident_spans, and
    // matches simulate_flat_plan_held_peak byte-for-byte.
    ResourceManifest m;
    const uint64_t g = 2ull << 20;
    const uint64_t scale_base = 256ull * g;  // 512 MiB
    const uint64_t kv_cap = scale_base + 8ull * g;  // 528 MiB
    const int kv = add(m, "kv_demand", ObjectKind::kv_exact, OwnerKind::visit, 0, kv_cap, 1, true);
    const uint64_t data_act = 16ull << 20;
    const uint64_t scale_act = 512ull << 10;
    m.steps.push_back(step("decode_v0", 0,
                           {StepUse{kv, 0, data_act, Access::read_write, 4096, 0, 0, data_act - 4096},
                            StepUse{kv, 0, scale_act, Access::read_write, 16, 0, scale_base, scale_base + scale_act - 16}}));
    plan::WalkOptions opt;
    opt.held_granule_bytes = g;

    plan::WalkPlan wp_res = test::keep_everything(m, plan::Keep::resident);
    const auto wr_res = plan::walk(m, wp_res, opt);
    check(wr_res.valid && wr_res.resident_bytes == data_act + scale_act && wr_res.held_peak_bytes == 18ull << 20 &&
              wr_res.resident_spans.size() == 2 && wr_res.resident_spans[0].offset == 0 &&
              wr_res.resident_spans[0].bytes == data_act && wr_res.resident_spans[1].offset == scale_base &&
              wr_res.resident_spans[1].bytes == scale_act,
          "demand-paged Keep::resident FP8 kv_exact bills only active granules (18 MiB) and emits 2 resident_spans");
    interfaces::ManifestRequest req;
    req.rows = 1;
    req.phase = interfaces::ManifestPhase::decode;
    const auto flat = plan::flatten_resource_plan(m, wr_res, req, 1, nullptr, &wp_res);
    const uint64_t sim_peak = test::simulate_flat_plan_held_peak(*flat.c_pass(), flat.is_decode, ~0u, g);
    check(flat.header.n_resident_spans == 2 && sim_peak == 18ull << 20,
          "flattened ABI 115 plan carries 2 resident_spans and simulates exact 18 MiB held peak");

    plan::WalkPlan wp_hr = test::keep_everything(m, plan::Keep::host_read);
    const auto wr_hr = plan::walk(m, wp_hr, opt);
    check(wr_hr.valid && wr_hr.resident_bytes == 0 && wr_hr.host_peak_bytes == 18ull << 20 &&
              wr_hr.resident_spans.size() == 2,
          "demand-paged Keep::host_read FP8 kv_exact bills only active pinned host granules (18 MiB)");
  }
  {
    // Decode held-peak parity: a decode plan's row_result, feature_tap and non-visit kv_exact / recurrent_state sit in
    // the sequence's unpaged allocation whatever their Keep, so walk() and simulate_flat_plan_held_peak leave out the
    // resident drafter K/V and feature tap as well as the lent model-owned state and rows, and agree byte for byte.
    // Visit-owned (session) K/V and state stay in the paged pool.
    ResourceManifest m;
    const uint64_t g = 2ull << 20;
    const int w0 = add(m, "w0", ObjectKind::dense_weights, OwnerKind::layer, 0, 3ull << 20);
    const int kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, 5ull << 20, 1, true);
    const int dkv = add(m, "drafter K/V", ObjectKind::kv_exact, OwnerKind::model, 0, 4ull << 20, 1, true);
    const int vst = add(m, "visit state", ObjectKind::recurrent_state, OwnerKind::visit, 0, 1ull << 20, 1, true);
    const int mst = add(m, "drafter state", ObjectKind::recurrent_state, OwnerKind::model, 0, 1ull << 20, 1, true);
    const int row = add(m, "rows", ObjectKind::row_result, OwnerKind::visit, 1, 1ull << 20);
    const int tap = add(m, "tap", ObjectKind::feature_tap, OwnerKind::model, 0, 1ull << 20);
    auto rw = [](int o, uint64_t b) { return StepUse{o, 0, b, Access::read_write, b, 0, 0, 0}; };
    m.steps.push_back(step("layer0", 1ull << 20,
                           {{w0, 0, 3ull << 20, Access::read}, rw(kv, 5ull << 20), rw(dkv, 4ull << 20),
                            rw(vst, 1ull << 20), {tap, 0, 1ull << 20, Access::write, 1ull << 20}}));
    m.steps.push_back(step("drafter", 1ull << 20,
                           {{w0, 0, 3ull << 20, Access::read}, rw(kv, 5ull << 20), rw(mst, 1ull << 20),
                            {row, 0, 1ull << 20, Access::write, 1ull << 20}, {tap, 0, 1ull << 20, Access::read}}));
    plan::WalkPlan wp = test::keep_everything(m, plan::Keep::resident);
    wp.keep[size_t(vst)] = plan::Keep::lent;
    wp.keep[size_t(mst)] = plan::Keep::lent;
    wp.keep[size_t(row)] = plan::Keep::lent;
    plan::WalkOptions opt;
    opt.held_granule_bytes = g;
    opt.include_workspace_in_arena = false;
    opt.exclude_decode_lent_rows = true;
    const auto wr = plan::walk(m, wp, opt);
    // w0 2 granules + kv 3 + the visit state 1 (step 0 only) + workspace 1 outside the arena.
    check(wr.valid && wr.held_peak_bytes == 7 * g && wr.held_peak_step == 0 && wr.steps[1].held_bytes == 6 * g,
          "decode walk holds only the paged objects: weights, visit K/V and visit state");
    interfaces::ManifestRequest req;
    req.rows = 1;
    req.phase = interfaces::ManifestPhase::decode;
    const auto flat = plan::flatten_resource_plan(m, wr, req, 1ull << 20, nullptr, &wp);
    int sim_step = -1;
    const uint64_t sim = test::simulate_flat_plan_held_peak(*flat.c_pass(), flat.is_decode, ~0u, g, 0, &sim_step);
    check(sim == wr.held_peak_bytes && sim_step == wr.held_peak_step,
          "decode publish sim leaves out resident drafter K/V and taps too, matching walk byte for byte");

    // The same manifest as a prefill: the rows and the tap are paged, in both the walk and the sim; the state the
    // session holds (the model's drafter K/V and state) is no piece of it whatever its Keep, and its flat plan lends it
    // with nothing to lend.
    plan::WalkOptions popt = opt;
    popt.exclude_decode_lent_rows = false;
    popt.include_workspace_in_arena = true;  // as flatten packs a prefill's workspace
    const auto pwr = plan::walk(m, wp, popt);
    req.phase = interfaces::ManifestPhase::prefill;
    const auto pflat = plan::flatten_resource_plan(m, pwr, req, 1ull << 20, nullptr, &wp);
    check(pwr.valid && pwr.held_peak_bytes > wr.held_peak_bytes &&
              test::simulate_flat_plan_held_peak(*pflat.c_pass(), pflat.is_decode, ~0u, g) == pwr.held_peak_bytes,
          "a prefill plan holds the rows and tap and still matches its sim");
    plan::WalkPlan wp_streamed = wp;
    wp_streamed.keep[size_t(dkv)] = plan::Keep::streamed;
    wp_streamed.keep[size_t(mst)] = plan::Keep::streamed;
    const auto swr = plan::walk(m, wp_streamed, popt);
    const auto sflat = plan::flatten_resource_plan(m, swr, req, 1ull << 20, nullptr, &wp_streamed);
    const auto no_piece = [&](const plan::WalkResult& w) {
      bool none = true;
      const auto scan = [&](const std::vector<plan::Piece>& ps) {
        for (const auto& p : ps) none = none && p.object != dkv && p.object != mst;
      };
      scan(w.pull_before_first);
      for (const auto& sw : w.steps) {
        scan(sw.pull_for_next);
        scan(sw.allocate);
        scan(sw.release);
        scan(sw.write_back);
      }
      for (const auto& p : w.resident_spans) none = none && p.object != dkv && p.object != mst;
      return none;
    };
    check(swr.valid && no_piece(pwr) && no_piece(swr) && swr.held_peak_bytes == pwr.held_peak_bytes &&
              swr.stream_arena_bytes == pwr.stream_arena_bytes && swr.h2d_total == pwr.h2d_total &&
              swr.d2h_total == pwr.d2h_total,
          "the session's drafter K/V and state, resident or streamed: no piece, arena, link bytes or held bytes");
    check(sflat.objects[size_t(dkv)].keep == FLYX_RES_KEEP_LENT && sflat.objects[size_t(dkv)].resident == 0 &&
              pflat.objects[size_t(dkv)].keep == FLYX_RES_KEEP_LENT && pflat.objects[size_t(dkv)].resident == 0 &&
              sflat.objects[size_t(mst)].keep == FLYX_RES_KEEP_LENT,
          "the flat plan lends the session's state with nothing to lend, never a resident slot");
    check(plan::lives_in_decode_seq_allocation(ObjectKind::kv_exact, OwnerKind::model) &&
              plan::lives_in_decode_seq_allocation(ObjectKind::recurrent_state, OwnerKind::layer) &&
              !plan::lives_in_decode_seq_allocation(ObjectKind::kv_exact, OwnerKind::visit) &&
              !plan::lives_in_decode_seq_allocation(ObjectKind::kv_draft, OwnerKind::model) &&
              !plan::lives_in_decode_seq_allocation(ObjectKind::dense_weights, OwnerKind::model),
          "the decode sequence allocation holds rows, taps and non-visit K/V and state only");
    check(!plan::lives_in_decode_seq_allocation(ObjectKind::kv_exact, OwnerKind::drafter) &&
              !plan::held_by_session(ObjectKind::kv_exact, OwnerKind::drafter) &&
              plan::held_by_session(ObjectKind::kv_exact, OwnerKind::model) &&
              plan::held_by_session(ObjectKind::recurrent_state, OwnerKind::layer) &&
              !plan::held_by_session(ObjectKind::kv_exact, OwnerKind::visit) &&
              !plan::held_by_session(ObjectKind::row_result, OwnerKind::model),
          "a drafter's paged K/V planes are the plan's, like a visit's; the session holds the rest of K/V and state");
  }
  {
    // stage_ring_bytes rides on WalkResult and is charged in the pinned host peak under staging.
    const auto m = three_layers();
    auto wp = plan::floor_plan(m);
    wp.host_pageable.assign(m.objects.size(), 1);
    const auto wr = plan::walk(m, wp);
    check(wr.valid && wr.stage_ring_bytes >= 100 &&
              wr.host_peak_by_kind[size_t(ObjectKind::staging)] == wr.stage_ring_bytes,
          "the walk exposes its staging ring and counts it in the pinned peak");
  }
  return test::finish("resource_walk_test");
}
