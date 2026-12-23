// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PrefillPricing (core/plan/prefill_pricing.h): one candidate priced over the passes its work runs (OFFLOAD_REFACTOR
// R5).  Pure CPU, synthetic manifests:
//   * 10000 rows with a checkpoint cut at 3000 under a 4096-row plan run 3000/4096/2904 (the tail narrowed), fresh and
//     after 65536 rows; each pass manifest is built once at its absolute position, never while quoting, and budgets
//     are asked once a distinct pass shape;
//   * hand-computed references: compute-only passes add up at their positions, streamed experts pay each pass's own
//     startup stall (the fence), the move-in is paid once into the first pass and the return home once after the last;
//   * each pass equals an independent walk + price_walk_pass of it; peaks are the largest pass's, traffic adds up;
//   * a later pass pays its publish: the K/V granules its rows add, and the fixed part unless it shares its prompt's
//     bind (one of the split's width after another, every K/V on the device);
//   * one pass is the one-walk pricing (walk, price_walk_pass with the decode transition, count_move_in,
//     check_hand_plan_fit) to the bit, all five keys (publish costs set), with the caller's walk reused under the same
//     options only;
//   * the same decisions from a streaming plan (by key), a manual plan (rules) and stay key sets: same plan, same price;
//   * a pass over its own budget refuses the quote (which pass, which budget, need, budget) with every pass's peaks
//     kept; a shape without a budget and a throwing input are refusals; without a budget callback the static budgets
//     serve;
//   * pull_ahead depth is bounded per segment ([1, max(1, steps)] of the source and of each actual pass): a
//     2-step source and a 2-step tail against 4-step long passes refuse depths over their bound naming the
//     segment, a depth at the bound prices, max_pull_ahead() is the passes' minimum, and every quote carries
//     the common bound (source and passes) as pull_ahead_limit;
//   * a refused manifest prices nothing, data or none (a pass manifest carrying objects/steps under a refusal,
//     an only-refusal empty pass, a refused narrowed tail, and a refused source manifest): the pricing/quote
//     refuses naming the pass/segment and the reason verbatim, walks nothing, and publishes no feasible quote;
//   * concurrent quote() calls from multiple threads on the same const PrefillPricing (and across copies made before
//     the first quote) lazily build each pass's WalkIndex safely and return identical feasible quotes;
//   * a pricing that computes its passes on 2, 3 or 8 threads quotes every candidate as on one, to the bit: feasible,
//     over a pass's budget, refused at a pass's depth, and stopped by a walk budget at every size, the budget left
//     alike.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/prefill_passes.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/walk_projection.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::plan;
using interfaces::Access;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepKind;
using interfaces::StepUse;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kKvRow = 1024;       // K/V bytes a position takes, per visit
constexpr int64_t kCtxCap = 131072;     // the session's K/V capacity
constexpr uint64_t kWsPerRow = 4096;    // a layer step's workspace per row
constexpr double kH2d = double(10 * kMiB);  // B/ms
constexpr double kFlopsPerMs = 1e6;

bool near(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(1.0, std::abs(b)); }

// Object ids, the same in every pass manifest (an `extra` object first shifts them by one).
struct Ids {
  int embed = -1, head = -1, drafter = -1, rows = -1;
  int dense[2] = {-1, -1};
  int exp[2][2] = {{-1, -1}, {-1, -1}};
  int kv[2] = {-1, -1};
};

// Two layers (dense 4 MiB + two 8 MiB experts), embed and head 4 MiB, an unused 6 MiB drafter, a K/V per visit and the
// pass's rows; every step states the pass's absolute position.
// keep_steps >= 0 keeps only that many leading steps (a fixture pass with fewer steps, e.g. a narrowed tail).
ResourceManifest pass_manifest(int64_t pos, int rows, bool extra = false, Ids* ids_out = nullptr, int keep_steps = -1) {
  ResourceManifest m;
  m.visits = 2;
  Ids ids;
  auto add = [&](const char* name, ObjectKind kind, interfaces::ObjectOwner owner, uint64_t bytes, int part = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.part = part;
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact;
    if (kind == ObjectKind::expert_group) {
      o.expert_first = uint32_t(part);
      o.expert_count = 1;
    }
    if (kind == ObjectKind::kv_exact && pos > 0) o.prior_host_valid = {{0, uint64_t(pos) * kKvRow}};
    return m.add_object(std::move(o));
  };
  if (extra) add("tap", ObjectKind::feature_tap, {OwnerKind::region, 9}, kMiB);
  ids.embed = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 4 * kMiB);
  for (int l = 0; l < 2; ++l) {
    ids.dense[l] = add("dense", ObjectKind::dense_weights, {OwnerKind::layer, l}, 4 * kMiB);
    for (int e = 0; e < 2; ++e) ids.exp[l][e] = add("exp", ObjectKind::expert_group, {OwnerKind::layer, l}, 8 * kMiB, e);
  }
  ids.head = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 4 * kMiB);
  ids.drafter = add("drafter", ObjectKind::drafter_weights, {OwnerKind::model, 0}, 6 * kMiB);
  for (int v = 0; v < 2; ++v) ids.kv[v] = add("kv", ObjectKind::kv_exact, {OwnerKind::visit, v}, uint64_t(kCtxCap) * kKvRow);
  ids.rows = add("rows", ObjectKind::row_result, {OwnerKind::region, 0}, uint64_t(rows) * 8192);
  const uint64_t rb = m.objects[size_t(ids.rows)].bytes;

  auto step = [&](StepKind kind, int visit, int step_rows) {
    ResourceStep s;
    s.kind = kind;
    s.name = "step";
    s.visit = visit;
    s.physical_layer = visit;
    s.rows = step_rows;
    s.pos_begin = pos;
    s.phase = ManifestPhase::prefill;
    return s;
  };
  ResourceStep e = step(StepKind::embed, -1, rows);
  e.uses.push_back(StepUse{ids.embed, 0, 4 * kMiB, Access::read});
  e.uses.push_back(StepUse{ids.rows, 0, rb, Access::write, rb});
  m.steps.push_back(std::move(e));
  for (int v = 0; v < 2; ++v) {
    ResourceStep s = step(StepKind::layer, v, rows);
    s.uses.push_back(StepUse{ids.rows, 0, rb, Access::read_write, rb});
    s.uses.push_back(StepUse{ids.dense[v], 0, 4 * kMiB, Access::read});
    for (int x = 0; x < 2; ++x) s.uses.push_back(StepUse{ids.exp[v][x], 0, 8 * kMiB, Access::read});
    StepUse kv{ids.kv[v], 0, uint64_t(pos + rows) * kKvRow, pos > 0 ? Access::read_write : Access::write,
               uint64_t(rows) * kKvRow};
    kv.write_offset = uint64_t(pos) * kKvRow;
    s.uses.push_back(kv);
    s.workspace_carry_bytes = uint64_t(rows) * kWsPerRow;
    m.steps.push_back(std::move(s));
  }
  ResourceStep h = step(StepKind::head, -1, 1);
  h.uses.push_back(StepUse{ids.rows, 0, rb, Access::read});
  h.uses.push_back(StepUse{ids.head, 0, 4 * kMiB, Access::read});
  m.steps.push_back(std::move(h));
  if (keep_steps >= 0 && keep_steps < int(m.steps.size())) m.steps.resize(size_t(keep_steps));
  if (ids_out) *ids_out = ids;
  return m;
}

uint64_t key(const ResourceManifest& m, int id) { return m.objects[size_t(id)].key; }

HardwareSpeeds speeds() {
  HardwareSpeeds s;
  s.pcie_h2d_bytes_per_ms = kH2d;
  s.pcie_d2h_bytes_per_ms = kH2d;
  s.stage_bytes_per_ms = double(5 * kMiB);
  s.decode_copy_bytes_per_ms = double(5 * kMiB);
  s.gpu_hbm_bytes_per_ms = 1e15;
  s.gpu_compute_flops_per_ms = kFlopsPerMs;
  s.gemm_anchors = {ComputeAnchor{1, kFlopsPerMs}};
  s.gpu_launch_overhead_ms = 0.0;
  // The later passes' publishes are priced in test_later_pass_publishes alone.
  s.prefill_publish_ms = 0.0;
  s.prefill_publish_ms_per_granule = 0.0;
  return s;
}

// Embed: rows x 100 FLOPs; a layer: rows x (1000 + position); the head: 1e5.  So a step's ms is plain arithmetic.
StepWorkEstimate work(const ResourceManifest& m, int s, int rows, int64_t ctx) {
  StepWorkEstimate w;
  w.launch_count = 1;
  switch (m.steps[size_t(s)].kind) {
    case StepKind::embed: w.compute_flops = double(rows) * 100.0; break;
    case StepKind::layer: w.compute_flops = double(rows) * (1000.0 + double(ctx)); break;
    default: w.compute_flops = 1e5; break;
  }
  return w;
}

// The hand reference: one pass's compute alone (embed, two layers, head), in ms.
double hand_compute_ms(int rows, int64_t pos) {
  return double(rows) * 100.0 / kFlopsPerMs + 2.0 * double(rows) * (1000.0 + double(pos)) / kFlopsPerMs + 0.1;
}

PrefillPassSplit split_of(int64_t begin, int64_t end, std::vector<int64_t> cuts, HandPlanShape planned) {
  PrefillPassInputs in;
  in.begin = begin;
  in.end = end;
  for (int64_t c : cuts) check(in.add_cut(c), "the cut is accepted");
  PrefillPassSplit s;
  std::string err;
  check(PrefillPassSplit::make(in, planned, PrefillPassLimitsReader{}, &s, &err) == PrefillSplitStatus::ok,
        "the split is made");
  return s;
}

HandPlanShape plan_4096(int rows) { return HandPlanShape{rows, ManifestOrder::pass_by_pass, 0, 4096}; }

struct Built {
  int pos = 0;
  int64_t at = 0;
  int rows = 0;
  ManifestOrder order = ManifestOrder::pass_by_pass;
  int sub = 0;
};

// A pricing context over a split, recording every manifest it builds and every budget it asks.
struct Harness {
  HardwareSpeeds hw = speeds();
  std::vector<Built> built;
  int budget_calls = 0;
  flyx::plan::KeySet decode_keys;
  PrefillPricingInputs in;

  explicit Harness(const PrefillPassSplit& split) {
    in.split = &split;
    in.pass_manifest = [this](const PrefillPass& p) {
      built.push_back(Built{p.index, p.pos, p.rows, p.order, p.sub_rows});
      return std::make_shared<const ResourceManifest>(pass_manifest(p.pos, p.rows));
    };
    in.speeds = &hw;
    in.estimate_step_work = work;
    in.contract.phase = 0;
  }
  // Decode resumes with every weight and K/V resident (decode layout), with no headroom to overlap.
  void resume_decode() {
    Ids ids;
    const ResourceManifest m = pass_manifest(0, 1, false, &ids);
    for (const ResourceObject& o : m.objects) {
      if (o.kind != ObjectKind::row_result) decode_keys.insert(o.key);
    }
    in.decode_resident_keys = &decode_keys;
    in.decode_held_peak_bytes = 0;
  }
  // Every weight starts with no device copy.
  void move_in_from_nothing() {
    in.move_in_source = [](const ResourceManifest& m) {
      return std::vector<uint8_t>(m.objects.size(), kMoveInNoDeviceCopy);
    };
  }
};

// The candidate: `resident_experts` experts per layer resident (the rest streamed, pinned), every other weight and
// K/V resident, the drafter streamed, the rows lent or streamed.
WalkPlan candidate(const ResourceManifest& m, const Ids& ids, int resident_experts, Keep rows) {
  WalkPlan wp = floor_plan(m);
  wp.keep[size_t(ids.embed)] = Keep::resident;
  wp.keep[size_t(ids.head)] = Keep::resident;
  for (int l = 0; l < 2; ++l) {
    wp.keep[size_t(ids.dense[l])] = Keep::resident;
    for (int e = 0; e < resident_experts; ++e) wp.keep[size_t(ids.exp[l][e])] = Keep::resident;
    wp.keep[size_t(ids.kv[l])] = Keep::resident;
  }
  wp.keep[size_t(ids.rows)] = rows;
  return wp;
}

WalkSource source_of(const ResourceManifest& m, const WalkPlan& wp) {
  WalkSource s;
  s.phase = 0;
  s.walk_plan = &wp;
  s.manifest = &m;
  return s;
}

// 10000 rows, a cut at 3000, a 4096-row plan: 3000/4096/2904 at absolute positions; built once, never while quoting.
void test_split_and_positions() {
  for (int64_t base : {int64_t(0), int64_t(65536)}) {
    const PrefillPassSplit split = split_of(base, base + 10000, {base + 3000}, plan_4096(10000));
    Harness h(split);
    PrefillPricing pricing(h.in);
    check(pricing.ok(), "the pricing is built");
    check(pricing.passes() == 3, "three passes");
    const int64_t want_pos[3] = {base, base + 3000, base + 7096};
    const int want_rows[3] = {3000, 4096, 2904};
    check(h.built.size() == 3, "one manifest a pass");
    for (int k = 0; k < 3 && k < int(h.built.size()); ++k) {
      check(h.built[size_t(k)].at == want_pos[k] && h.built[size_t(k)].rows == want_rows[k],
            "each pass manifest is asked at its absolute position and rows");
      check(pricing.manifest(k)->steps.front().pos_begin == want_pos[k], "the manifest states that position");
    }
    check(!pricing.pass(0).last && !pricing.pass(1).last && pricing.pass(2).last, "only the tail is the last pass");
    check(pricing.pass(2).narrowed && !pricing.pass(1).narrowed, "the 2904-row tail is narrowed");

    Ids ids;
    const ResourceManifest m = pass_manifest(base, 3000, false, &ids);
    const WalkPlan wp = candidate(m, ids, 2, Keep::lent);
    for (int i = 0; i < 3; ++i) (void)pricing.quote(source_of(m, wp));
    check(h.built.size() == 3, "quotes build no manifest");
  }
  // Layer-major sub-batches follow the plan; a pass no wider than the sub-batch runs pass-major.
  {
    const PrefillPassSplit split =
        split_of(0, 10000, {3000, 9500}, HandPlanShape{10000, ManifestOrder::layer_by_layer, 1024, 4096});
    Harness h(split);
    PrefillPricing pricing(h.in);
    check(pricing.ok() && h.built.size() == 4, "four passes built");
    if (h.built.size() == 4) {
      check(h.built[2].at == 7096 && h.built[2].rows == 2404 && h.built[2].order == ManifestOrder::layer_by_layer &&
                h.built[2].sub == 1024,
            "the pass before the second cut keeps the plan's sub-batch");
      check(h.built[3].at == 9500 && h.built[3].rows == 500 && h.built[3].order == ManifestOrder::pass_by_pass &&
                h.built[3].sub == 0,
            "a 500-row tail runs pass-major");
    }
  }
}

// Compute-only passes: the hand sum at each pass's position, the move-in once (48 MiB at 10 MiB/ms) and the return
// home once (the unused 6 MiB drafter decode keeps).
void test_hand_reference_compute_only() {
  for (int64_t base : {int64_t(0), int64_t(65536)}) {
    const PrefillPassSplit split = split_of(base, base + 10000, {base + 3000}, plan_4096(10000));
    Harness h(split);
    h.resume_decode();
    h.move_in_from_nothing();
    PrefillPricing pricing(h.in);
    Ids ids;
    const ResourceManifest m = pass_manifest(base, 3000, false, &ids);
    const WalkPlan wp = candidate(m, ids, 2, Keep::lent);
    const PrefillQuote q = pricing.quote(source_of(m, wp));
    check(q.valid && q.feasible, "the compute-only candidate is priced");
    const double p0 = hand_compute_ms(3000, base), p1 = hand_compute_ms(4096, base + 3000),
                 p2 = hand_compute_ms(2904, base + 7096);
    if (base == 0) check(near(p0 + p1 + p2, 87.089568), "the hand passes: 6.4 + 33.2776 + 47.411968 ms");
    check(q.passes.size() == 3 && near(q.passes[0].pass_ms, p0) && near(q.passes[1].pass_ms, p1) &&
              near(q.passes[2].pass_ms, p2),
          "each pass is its compute at its own position");
    check(near(q.pass_ms, p0 + p1 + p2), "the passes add up");
    check(q.move_in.h2d_pinned_bytes == 48 * kMiB && q.move_in.entered_objects == 8 && near(q.move_in.ms, 4.8),
          "the move-in is the first pass's residents once: 48 MiB, 4.8 ms");
    check(near(q.decode_copy_back_ms, 0.6) && q.kv_reload_ms == 0.0 && near(q.home_ms(), 0.6),
          "the return home is the drafter once: 6 MiB, 0.6 ms");
    check(near(q.keys.total_ms, p0 + p1 + p2 + 4.8 + 0.6), "total = passes + move-in + home");
    check(q.h2d_bytes == 0 && q.d2h_bytes == 0 && q.stage_bytes == 0 && q.keys.traffic_bytes == 48 * kMiB,
          "no pass traffic; the move-in's H2D is the traffic key");
  }
}

// Streamed experts: each pass pulls its own (16 MiB) and stalls at its own start (the fence), by hand and against an
// independent walk + price_walk_pass of each pass; peaks are the largest pass's.
void test_fence_against_hand_and_independent_passes() {
  const PrefillPassSplit split = split_of(0, 10000, {3000}, plan_4096(10000));
  Harness h(split);
  h.resume_decode();
  h.move_in_from_nothing();
  PrefillPricing pricing(h.in);
  Ids ids;
  const ResourceManifest m = pass_manifest(0, 3000, false, &ids);
  const WalkPlan wp = candidate(m, ids, 1, Keep::lent);
  const PrefillQuote q = pricing.quote(source_of(m, wp));
  check(q.valid && q.feasible, "the streaming candidate is priced");

  // By hand: an 8 MiB pull (0.8 ms) issued at each pass's first step, the next at the first layer's start.
  //   pass 0: embed 0.3, layers 3.0 each from 0.8: 0.8 + 3.0 + 3.0 + 0.1 = 6.9
  //   pass 1: embed 0.4096, layers 16.384 from 0.8: 0.8 + 32.768 + 0.1 = 33.668
  //   pass 2: embed 0.2904, layers 23.510784 from 0.8: 0.8 + 47.021568 + 0.1 = 47.921568
  check(q.passes.size() == 3 && near(q.passes[0].pass_ms, 6.9) && near(q.passes[1].pass_ms, 33.668) &&
            near(q.passes[2].pass_ms, 47.921568),
        "each pass stalls 0.8 ms minus its embed at its own start");
  check(q.h2d_bytes == 3 * 16 * kMiB && q.d2h_bytes == 0, "each pass pulls its own two streamed experts");
  // Move-in: embed, head, two dense, two resident experts = 32 MiB (3.2 ms).  Home: the two streamed experts and the
  // drafter decode keeps, 22 MiB (2.2 ms), once.
  check(q.move_in.h2d_pinned_bytes == 32 * kMiB && near(q.move_in.ms, 3.2), "move-in 32 MiB once");
  check(near(q.decode_copy_back_ms, 2.2), "home 22 MiB once");
  check(near(q.keys.total_ms, 6.9 + 33.668 + 47.921568 + 3.2 + 2.2), "total by hand: 93.889568 ms");
  check(q.keys.traffic_bytes == 48 * kMiB + 32 * kMiB, "traffic: passes' pulls + the move-in");

  // Independently: each pass walked and priced alone with the landed functions.
  double before_last = 0.0, last_total = 0.0;
  uint64_t held = 0, pinned = 0, ram = 0;
  MoveInCost mi;
  for (int k = 0; k < 3; ++k) {
    const ResourceManifest& pm = *pricing.manifest(k);
    const WalkResult wr = walk(pm, wp, pricing.walk_options());
    PrefillStepSpeeds sp;
    check(build_step_speeds_from_hardware(
              pm, h.hw, [&](int s, int r, int64_t c) { return work(pm, s, r, c); }, &sp, nullptr),
          "speeds built");
    std::vector<uint8_t> dec(pm.objects.size(), 0);
    for (size_t i = 0; i < pm.objects.size(); ++i) dec[i] = h.decode_keys.count(pm.objects[i].key) ? 1 : 0;
    DecodeTransitionContext home;
    home.decode_resident_in_other_phase = dec;
    home.held_granule_bytes = pricing.walk_options().held_granule_bytes;
    home.pack_resident_weights_in_pool = pricing.walk_options().pack_resident_weights_in_pool;
    const PassTiming t = price_walk_pass(pm, wp, wr, sp, k == 2 ? &home : nullptr);
    check(t.valid, "the pass prices alone");
    check(near(q.passes[size_t(k)].pass_ms, t.pass_ms), "the quote's pass is that pass alone");
    if (k < 2) before_last += t.pass_ms;
    else last_total = t.total_ms;
    if (k == 0) {
      mi = count_move_in(pm, wp, std::vector<uint8_t>(pm.objects.size(), kMoveInNoDeviceCopy), {}, {},
                         move_in_granule_bytes(sp.vmm, pricing.walk_options().held_granule_bytes), true);
      mi.ms = price_move_in_ms(mi, sp);
    }
    held = std::max(held, wr.held_peak_bytes > 0 ? wr.held_peak_bytes : wr.arena_peak_bytes);
    pinned = std::max(pinned, wr.host_peak_bytes);
    ram = std::max(ram, wr.host_peak_bytes + wr.private_pageable_bytes);
  }
  check(q.keys.total_ms == before_last + last_total + mi.ms, "total = independent passes + one move-in, to the bit");
  check(q.held_vram_bytes == held && q.pinned_peak_bytes == pinned && q.private_ram_bytes == ram,
        "peaks are the largest pass's (max, not a sum)");
  check(q.passes[1].held_vram_bytes == held, "the 4096-row pass holds the most");

  // The first pass's binding data is that pass's own projection and walk.
  check(q.first.pass.rows == 3000 && q.first.manifest == pricing.manifest(0), "the first pass is bound on its own manifest");
  check(q.first.projection.ok && same_walk_plan(q.first.projection.wp, wp) && !q.first.reused_walk,
        "its walk plan is the candidate's");
  const WalkResult w0 = walk(*pricing.manifest(0), wp, pricing.walk_options());
  check(q.first.walk.valid && q.first.walk.held_peak_bytes == w0.held_peak_bytes &&
            q.first.walk.h2d_total == w0.h2d_total && q.first.walk.steps.size() == w0.steps.size(),
        "its walk is the walk the bind makes");
}

// A pass's publish (2 ms fixed, 0.25 ms a 2 MiB K/V granule here): the K/V granules its rows add to its walk plan's
// resident K/V (the first pass's, all of its own), and for a later pass the fixed part unless it shares its prompt's
// bind (one of the split's width after another, every K/V on the device).  Each quote is the same candidate's without
// publishes plus them, pass by pass.
void test_later_pass_publishes() {
  struct Case {
    const char* name;
    int64_t end;
    std::vector<int64_t> cuts;
    int source_rows;
    bool kv1_resident;
    uint64_t granules[3];
    bool shares[3];
  };
  // The fixture's K/V is 1 KiB a position in each of two objects, its spans from position 0 to the pass's end:
  //   3000/4096/2904 rows: 2 x {2, 4, 5} granules, the first pass's 4, then 4 and 2 added; the 4096-row pass follows
  //   a narrower one;
  //   4096 x 3: 2 x {2, 4, 6}, 4, 4 and 4, the third pass shares (the second binds again, the first bound under the
  //   plan's own shape); with one K/V streamed none does, 2, 2 and 2.
  const Case cases[] = {
      {"a cut and a narrowed tail", 10000, {3000}, 3000, true, {4, 4, 2}, {false, false, false}},
      {"three passes of the width", 12288, {}, 4096, true, {4, 4, 4}, {false, false, true}},
      {"one K/V off the device", 12288, {}, 4096, false, {2, 2, 2}, {false, false, false}},
  };
  HardwareSpeeds priced = speeds();
  priced.prefill_publish_ms = 2.0;
  priced.prefill_publish_ms_per_granule = 0.25;
  for (const Case& c : cases) {
    const PrefillPassSplit split = split_of(0, c.end, c.cuts, plan_4096(int(c.end)));
    Ids ids;
    const ResourceManifest m = pass_manifest(0, c.source_rows, false, &ids);
    WalkPlan wp = candidate(m, ids, 2, Keep::lent);
    if (!c.kv1_resident) wp.keep[size_t(ids.kv[1])] = Keep::streamed;
    const auto quote_with = [&](const HardwareSpeeds& hw) {
      Harness h(split);
      h.hw = hw;
      h.resume_decode();
      h.move_in_from_nothing();
      return PrefillPricing(h.in).quote(source_of(m, wp));
    };
    const PrefillQuote none = quote_with(speeds());
    const PrefillQuote q = quote_with(priced);
    check(none.feasible && q.feasible && q.passes.size() == 3 && none.passes.size() == 3, c.name);
    if (q.passes.size() != 3 || none.passes.size() != 3) continue;
    double sum = 0.0;
    for (size_t k = 0; k < 3; ++k) {
      const PrefillPassPrice& p = q.passes[k];
      const double want = (k == 0 || c.shares[k] ? 0.0 : 2.0) + 0.25 * double(c.granules[k]);
      check(p.publish_granules == c.granules[k] && p.shares_bind == c.shares[k], "the granules and the shared bind");
      check(near(p.publish_ms, want) &&
                p.publish_ms == priced.pass_publish_price().ms(c.granules[k], k == 0 || c.shares[k]),
            "the publish: the granules, and a later pass's fixed part unless shared");
      check(near(p.pass_ms, none.passes[k].pass_ms + want), "the pass is its walk price and its publish");
      sum += want;
    }
    check(near(q.publish_ms, sum) && near(q.pass_ms, none.pass_ms + sum), "the passes add their publishes");
    check(near(q.keys.total_ms, none.keys.total_ms + sum), "the total, the last pass's publish too");
  }
}

// One pass: the one-walk pricing (as residency_solver's eval_wp prices a candidate) to the bit, all five keys, with
// publish costs set; the total is that and then its publish, the K/V granules the plan's own bind maps (no fixed
// part: the bind is the plan's allocation).
void test_single_pass_equals_one_walk() {
  const PrefillPassSplit split = split_of(0, 2000, {}, plan_4096(2000));
  Harness h(split);
  h.hw.prefill_publish_ms = 2.0;
  h.hw.prefill_publish_ms_per_granule = 0.25;
  h.resume_decode();
  h.move_in_from_nothing();
  PrefillPricing pricing(h.in);
  check(pricing.ok() && pricing.passes() == 1, "one pass");
  const ResourceManifest& m = *pricing.manifest(0);
  Ids ids;
  (void)pass_manifest(0, 2000, false, &ids);
  const WalkPlan wp = candidate(m, ids, 1, Keep::lent);

  const WalkOptions& opt = pricing.walk_options();
  const WalkResult wr = walk(m, wp, opt);
  PrefillStepSpeeds sp;
  build_step_speeds_from_hardware(m, h.hw, [&](int s, int r, int64_t c) { return work(m, s, r, c); }, &sp, nullptr);
  std::vector<uint8_t> dec(m.objects.size(), 0);
  for (size_t i = 0; i < m.objects.size(); ++i) dec[i] = h.decode_keys.count(m.objects[i].key) ? 1 : 0;
  DecodeTransitionContext home;
  home.decode_resident_in_other_phase = dec;
  home.held_granule_bytes = opt.held_granule_bytes;
  home.pack_resident_weights_in_pool = opt.pack_resident_weights_in_pool;
  PassTiming t = price_walk_pass(m, wp, wr, sp, &home);
  t.move_in = count_move_in(m, wp, std::vector<uint8_t>(m.objects.size(), kMoveInNoDeviceCopy), {}, {},
                            move_in_granule_bytes(sp.vmm, opt.held_granule_bytes), opt.pack_resident_weights_in_pool);
  t.move_in.ms = price_move_in_ms(t.move_in, sp);
  t.total_ms += t.move_in.ms;
  const bool fits = check_hand_plan_fit(wr, m, PrefillBudgets{}, nullptr);
  const PrefillQuoteKeys old = keys_of(t, wr);

  for (int reuse = 0; reuse < 3; ++reuse) {
    WalkOptions other = opt;
    other.stage_bw_bytes_per_ms = 5.0 * double(kMiB);  // the solver's own walk options set it
    const PrefillQuote q = reuse == 0   ? pricing.quote(source_of(m, wp))
                           : reuse == 1 ? pricing.quote(source_of(m, wp), &wr, &opt)
                                        : pricing.quote(source_of(m, wp), &wr, &other);
    check(q.feasible == fits && q.feasible, "the same verdict");
    check(q.passes.size() == 1 && q.passes[0].publish_granules > 0 && !q.passes[0].shares_bind &&
              q.publish_ms == h.hw.pass_publish_price().ms(q.passes[0].publish_granules, true),
          "its publish: the granules of the K/V it keeps, no fixed part");
    check(q.keys.total_ms == t.total_ms + q.publish_ms, "the same total to the bit, and then its publish");
    check(q.keys.traffic_bytes == old.traffic_bytes && q.keys.private_ram_bytes == old.private_ram_bytes &&
              q.keys.held_vram_bytes == old.held_vram_bytes && q.keys.pinned_peak_bytes == old.pinned_peak_bytes,
          "the same five keys");
    check(q.pass_ms == t.pass_ms + q.publish_ms && q.decode_copy_back_ms == t.decode_copy_back_ms &&
              q.kv_reload_ms == t.kv_reload_ms && q.transition_vmm_ms == t.transition_vmm_ms &&
              q.move_in.ms == t.move_in.ms,
          "the same parts: the pass, the return home and the move-in once each");
    check(q.first.reused_walk == (reuse == 1), "the caller's walk is reused only under the same options");
    PrefillQuoteKeys published = old;
    published.total_ms += q.publish_ms;
    check(!better_keys(q.keys, published) && !better_keys(published, q.keys),
          "neither key set is better, the one walk's with its publish");
  }
}

// The same decisions from a streaming plan (another manifest, by key), a manual plan (rules) and stay key sets.
void test_three_sources_same_decision_same_price() {
  const PrefillPassSplit split = split_of(0, 10000, {3000}, plan_4096(10000));
  Harness h(split);
  h.resume_decode();
  h.move_in_from_nothing();
  PrefillPricing pricing(h.in);

  Ids sids;
  const ResourceManifest solve = pass_manifest(0, 4096, /*extra=*/true, &sids);  // ids shifted by one
  const WalkPlan swp = candidate(solve, sids, 1, Keep::streamed);
  const WalkSource streaming = source_of(solve, swp);

  HandPlan hp;
  hp.default_keep = Keep::streamed;
  for (ObjectKind k : {ObjectKind::embed_weights, ObjectKind::head_weights, ObjectKind::dense_weights,
                       ObjectKind::kv_exact}) {
    HandPlanRule r;
    r.kind = k;
    r.keep = Keep::resident;
    hp.rules.push_back(r);
  }
  HandPlanRule ex;
  ex.kind = ObjectKind::expert_group;
  ex.keep = Keep::resident;
  ex.has_parts = true;
  ex.parts = {0};
  hp.rules.push_back(ex);
  const WalkPlan none;
  WalkSource manual;
  manual.phase = 0;
  manual.walk_plan = &none;
  manual.hand_plan = &hp;

  flyx::plan::KeySet resident;
  for (int id : {sids.embed, sids.head, sids.dense[0], sids.dense[1], sids.exp[0][0], sids.exp[1][0], sids.kv[0],
                 sids.kv[1]}) {
    resident.insert(key(solve, id));
  }
  WalkSource stay;
  stay.phase = 0;
  stay.walk_plan = &none;
  stay.resident_keys = &resident;

  const PrefillQuote a = pricing.quote(streaming);
  const PrefillQuote b = pricing.quote(manual);
  const PrefillQuote c = pricing.quote(stay);
  check(a.feasible && b.feasible && c.feasible, "all three are priced");
  check(a.pull_ahead_limit == 4 && b.pull_ahead_limit == 4 && c.pull_ahead_limit == 4,
        "every source's quote carries the common bound (4-step source and passes)");
  check(a.first.projection.source == ProjectionSource::by_key && b.first.projection.source == ProjectionSource::hand_rules &&
            c.first.projection.source == ProjectionSource::key_sets,
        "three sources");
  check(a.first.projection.wp.keep == b.first.projection.wp.keep && a.first.projection.wp.keep == c.first.projection.wp.keep,
        "the same decision");
  check(a.keys.total_ms == b.keys.total_ms && a.keys.total_ms == c.keys.total_ms, "the same total");
  check(a.keys.traffic_bytes == b.keys.traffic_bytes && a.keys.traffic_bytes == c.keys.traffic_bytes &&
            a.keys.private_ram_bytes == c.keys.private_ram_bytes && a.keys.held_vram_bytes == c.keys.held_vram_bytes &&
            a.keys.pinned_peak_bytes == c.keys.pinned_peak_bytes && a.keys.private_ram_bytes == b.keys.private_ram_bytes &&
            a.keys.held_vram_bytes == b.keys.held_vram_bytes && a.keys.pinned_peak_bytes == b.keys.pinned_peak_bytes,
        "the same keys");
  bool same_passes = a.passes.size() == 3 && b.passes.size() == 3 && c.passes.size() == 3;
  for (size_t k = 0; same_passes && k < 3; ++k) {
    same_passes = a.passes[k].pass_ms == b.passes[k].pass_ms && a.passes[k].pass_ms == c.passes[k].pass_ms &&
                  a.passes[k].held_vram_bytes == c.passes[k].held_vram_bytes;
  }
  check(same_passes, "the same pass by pass");
  check(a.move_in.ms == c.move_in.ms && a.home_ms() == b.home_ms(), "the same move-in and return home");
}

// A pass over its own budget refuses the quote, every pass's peaks kept; refusals of the inputs and the callback.
void test_budgets_and_refusals() {
  const PrefillPassSplit split = split_of(0, 10000, {3000}, plan_4096(10000));
  Ids ids;
  const ResourceManifest m = pass_manifest(0, 3000, false, &ids);
  const WalkPlan wp = candidate(m, ids, 1, Keep::lent);
  const WalkSource src = source_of(m, wp);

  PrefillQuote loose;
  {
    Harness h(split);
    h.in.budget_for_shape = [&](const HandPlanShape&) {
      ++h.budget_calls;
      return std::optional<PrefillBudgets>(PrefillBudgets{});
    };
    PrefillPricing pricing(h.in);
    loose = pricing.quote(src);
    check(loose.feasible && h.budget_calls == 3, "three pass shapes, one budget question each");
    (void)pricing.quote(src);
    check(h.budget_calls == 3, "never asked while quoting");
  }
  {
    const PrefillPassSplit even = split_of(0, 10000, {}, plan_4096(10000));  // 4096/4096/1808
    Harness h(even);
    h.in.budget_for_shape = [&](const HandPlanShape&) {
      ++h.budget_calls;
      return std::optional<PrefillBudgets>(PrefillBudgets{});
    };
    PrefillPricing pricing(h.in);
    check(pricing.passes() == 3 && h.budget_calls == 2, "two distinct pass shapes, two questions");
  }
  const uint64_t need1 = loose.passes[1].device_need_bytes;
  check(need1 > loose.passes[0].device_need_bytes && need1 > loose.passes[2].device_need_bytes,
        "the 4096-row pass needs the most device memory");

  // Each pass against its own shape's budget: only the 4096-row shape is one byte short.
  {
    Harness h(split);
    h.in.budget_for_shape = [&](const HandPlanShape& s) {
      PrefillBudgets b;
      b.device_bytes = s.rows == 4096 ? need1 - 1 : need1;
      return std::optional<PrefillBudgets>(b);
    };
    PrefillPricing pricing(h.in);
    const PrefillQuote q = pricing.quote(src);
    check(q.valid && !q.feasible, "the quote is refused");
    check(q.fail_kind == ResidencyFailKind::vram && q.fail_pass == 1 && q.fail_need_bytes == need1 &&
              q.fail_budget_bytes == need1 - 1,
          "the second pass, over its device budget by one byte");
    check(!q.device_fits && q.pinned_fits && q.ram_fits, "only the device budget fails");
    check(q.passes.size() == 3 && q.passes[0].fits && !q.passes[1].fits && q.passes[2].fits && !q.passes[2].priced,
          "every pass walked for its peaks; none priced past the refusal");
    check(q.device_need_bytes == need1 && q.keys.total_ms == 0.0 && q.move_in.ms == 0.0,
          "the peaks are whole, no price is published");
    check(q.error.find("pass 1") != std::string::npos, "the error names the pass");
  }
  // Fenced peaks: a device budget equal to the largest pass's need fits (the passes are never summed).
  {
    Harness h(split);
    h.in.budgets.device_bytes = need1;
    PrefillPricing pricing(h.in);
    check(pricing.quote(src).feasible, "static budgets serve without a callback; the largest pass alone counts");
    h.in.budgets.device_bytes = need1 - 1;
    PrefillPricing tight(h.in);
    const PrefillQuote q = tight.quote(src);
    check(!q.feasible && q.fail_kind == ResidencyFailKind::vram && q.fail_pass == 1, "static budgets refuse too");
    h.in.budgets = PrefillBudgets{};
    h.in.budgets.pinned_bytes = loose.pinned_peak_bytes - 1;
    PrefillPricing pinned(h.in);
    check(pinned.quote(src).fail_kind == ResidencyFailKind::pinned, "a pinned shortfall is named pinned");
  }
  // Refusals.
  {
    Harness h(split);
    h.in.budget_for_shape = [](const HandPlanShape& s) {
      return s.rows == 2904 ? std::nullopt : std::optional<PrefillBudgets>(PrefillBudgets{});
    };
    PrefillPricing pricing(h.in);
    const PrefillQuote q = pricing.quote(src);
    check(!pricing.ok() && !q.valid && q.fail_kind == ResidencyFailKind::other &&
              q.error.find("no budget") != std::string::npos,
          "a pass shape without a budget refuses every quote");
  }
  {
    Harness h(split);
    h.in.budget_for_shape = [](const HandPlanShape&) -> std::optional<PrefillBudgets> {
      throw std::runtime_error("budget probe failed");
    };
    PrefillPricing pricing(h.in);
    check(!pricing.ok() && pricing.error().find("budget probe failed") != std::string::npos &&
              !pricing.quote(src).valid,
          "a throwing budget callback refuses");
  }
  {
    Harness h(split);
    h.in.pass_manifest = [](const PrefillPass&) { return std::shared_ptr<const ResourceManifest>(); };
    PrefillPricing pricing(h.in);
    check(!pricing.ok() && !pricing.quote(src).valid, "a pass without a manifest refuses");
  }
  {
    Harness h(split);
    h.in.move_in_source = [](const ResourceManifest&) { return std::vector<uint8_t>(3, 0); };
    PrefillPricing pricing(h.in);
    check(!pricing.ok(), "move-in codes sized for another manifest refuse");
  }
}

// The five keys in better_plan's order: time (1e-9 ms ties), traffic, private RAM, held VRAM, pinned peak.
void test_key_order() {
  const PrefillQuoteKeys base{10.0, 100, 100, 100, 100};
  PrefillQuoteKeys faster = base, busier = base;
  faster.total_ms = 9.0;
  faster.traffic_bytes = 1000;  // time wins over traffic
  check(better_keys(faster, base) && !better_keys(base, faster), "less time first");
  busier.total_ms = 10.0 + 1e-10;  // inside the tie band
  busier.traffic_bytes = 99;
  check(better_keys(busier, base), "within 1e-9 ms, less traffic");
  PrefillQuoteKeys k = base;
  k.private_ram_bytes = 99;
  k.held_vram_bytes = 1000;
  check(better_keys(k, base), "then less private RAM");
  k = base;
  k.held_vram_bytes = 99;
  k.pinned_peak_bytes = 1000;
  check(better_keys(k, base), "then less held VRAM");
  k = base;
  k.pinned_peak_bytes = 99;
  check(better_keys(k, base) && !better_keys(base, base), "then less pinned peak; equal keys tie");
}

// Pull-ahead depth against each segment's steps (the [1, max(1, steps)] bound load_plan/start_pass enforce per
// actual pass): a depth the source (2 steps here) or a short tail (2 steps against 4-step long passes) cannot
// run refuses the quote naming that segment; a depth exactly at the bound prices.
void test_pull_ahead_limits() {
  const PrefillPassSplit split = split_of(0, 10000, {3000}, plan_4096(10000));  // rows 3000/4096/2904

  // Every pass has 4 steps, so the pricing admits depth 4...
  {
    Harness h(split);
    PrefillPricing pricing(h.in);
    check(pricing.ok() && pricing.max_pull_ahead() == 4, "four steps a pass: the deepest legal pull_ahead is 4");

    // ...but the source manifest here has only 2 steps: depth 2 (its bound) prices, depth 3 is refused at the
    // source segment although every pass admits it, and depth 0 is refused there too.
    Ids ids;
    const ResourceManifest src_m = pass_manifest(0, 3000, false, &ids, /*keep_steps=*/2);
    WalkPlan wp = candidate(src_m, ids, 1, Keep::lent);
    wp.pull_ahead = 2;
    const PrefillQuote at = pricing.quote(source_of(src_m, wp));
    check(at.valid && at.feasible, "depth at the source manifest's bound (2 of 2 steps) prices");
    check(at.pull_ahead_limit == 2, "the feasible quote carries the common bound: source 2 under 4-step passes");
    wp.pull_ahead = 3;
    const PrefillQuote over = pricing.quote(source_of(src_m, wp));
    check(!over.valid && !over.feasible && over.fail_kind == ResidencyFailKind::other && over.fail_pass == -1,
          "depth 3 over the source's 2 steps refuses the quote");
    check(over.error.find("source:") != std::string::npos && over.error.find("pull_ahead 3") != std::string::npos &&
              over.error.find("[1, 2]") != std::string::npos && over.error.find("2 steps") != std::string::npos,
          "the refusal names the source segment, the depth and its bound");
    check(over.pull_ahead_limit == 2, "the source-refused quote carries the source bound");
    wp.pull_ahead = 0;
    const PrefillQuote under = pricing.quote(source_of(src_m, wp));
    check(!under.valid && under.fail_pass == -1 && under.error.find("source:") != std::string::npos &&
              under.error.find("pull_ahead 0") != std::string::npos,
          "depth 0 refuses at the source segment too");
  }

  // A long 4-step pass run, then a short 2-step tail: the tail lowers the bound to 2, and a depth only the
  // tail cannot run is refused naming that pass (the source and the long passes admit it).
  {
    Harness h(split);
    h.in.pass_manifest = [](const PrefillPass& p) {
      return std::make_shared<const ResourceManifest>(pass_manifest(p.pos, p.rows, false, nullptr, p.last ? 2 : -1));
    };
    PrefillPricing pricing(h.in);
    check(pricing.ok() && pricing.max_pull_ahead() == 2, "a 2-step tail: the deepest legal pull_ahead is 2");
    check(pricing.manifest(0)->steps.size() == 4 && pricing.manifest(2)->steps.size() == 2,
          "long passes have 4 steps, the tail 2");

    Ids ids;
    const ResourceManifest src_m = pass_manifest(0, 3000, false, &ids);  // 4 steps: admits depths 3 and 4
    WalkPlan wp = candidate(src_m, ids, 1, Keep::lent);
    wp.pull_ahead = 2;
    const PrefillQuote at = pricing.quote(source_of(src_m, wp));
    check(at.valid && at.feasible, "depth at the tail's bound (2 of 2 steps) prices over every pass");
    check(at.pull_ahead_limit == 2, "the feasible quote carries the tail's bound: 4-step source/passes over the tail");
    wp.pull_ahead = 3;
    const PrefillQuote over = pricing.quote(source_of(src_m, wp));
    check(!over.valid && !over.feasible && over.fail_kind == ResidencyFailKind::other && over.fail_pass == 2,
          "depth 3 over the tail's 2 steps refuses the quote at the tail");
    check(over.error.find("pass 2 [7096, 10000)") != std::string::npos &&
              over.error.find("pull_ahead 3") != std::string::npos && over.error.find("[1, 2]") != std::string::npos &&
              over.error.find("2 steps") != std::string::npos,
          "the refusal names the tail pass, the depth and its bound");
    check(over.pull_ahead_limit == 2, "the tail-refused quote carries the tail bound");
    wp.pull_ahead = 4;  // at the source's and long passes' bound, still over the tail
    const PrefillQuote over4 = pricing.quote(source_of(src_m, wp));
    check(!over4.valid && over4.fail_pass == 2, "depth 4 is legal for the source and long passes, not the tail");
  }

  // A refused pricing has no passes: its bound is the floor, 1, and every quote is refused anyway.
  {
    Harness h(split);
    h.in.pass_manifest = [](const PrefillPass&) { return std::shared_ptr<const ResourceManifest>(); };
    PrefillPricing pricing(h.in);
    check(!pricing.ok() && pricing.max_pull_ahead() == 1, "no passes: the bound floors at 1");
  }
}

// A refused manifest states no objects or steps and nothing is priced from one -- including one that unexpectedly
// carries its objects/steps. Every entry (pass build, quote source) refuses naming the pass/segment and the
// reason, walks nothing, and publishes no feasible (0-byte) quote; a clean source still prices over a live pricing.
void test_manifest_refusals() {
  const PrefillPassSplit split = split_of(0, 10000, {3000}, plan_4096(10000));  // passes 3000/4096/2904

  // A pass manifest carrying data under a refusal, and the narrowed tail under a refusal.
  for (const int refused_index : {0, 2}) {
    const std::string why = refused_index == 0 ? "backend refused rows=3000: boom" : "backend refused the narrow tail rows=2904";
    const std::string pass_at = refused_index == 0 ? "pass 0 [0, 3000)" : "pass 2 [7096, 10000)";
    Harness h(split);
    h.in.pass_manifest = [refused_index, why](const PrefillPass& p) {
      ResourceManifest m = pass_manifest(p.pos, p.rows);
      if (p.index == refused_index) m.refusal = why;
      return std::make_shared<const ResourceManifest>(std::move(m));
    };
    PrefillPricing pricing(h.in);
    check(!pricing.ok() && pricing.passes() == 0 && pricing.error().find(pass_at) != std::string::npos &&
              pricing.error().find("manifest refused: " + why) != std::string::npos,
          "a pass manifest refused with data refuses the pricing naming " + pass_at + " and its reason");
    Ids ids;
    const ResourceManifest src_m = pass_manifest(0, 3000, false, &ids);
    const WalkPlan wp = candidate(src_m, ids, 1, Keep::lent);
    PrefillWalkBudget budget;
    budget.max_walks = 10;
    const PrefillQuote q = pricing.quote(source_of(src_m, wp), nullptr, nullptr, &budget);
    check(!q.valid && !q.feasible && q.fail_kind == ResidencyFailKind::other && q.passes.empty() &&
              q.walks_evaluated == 0 && budget.walks_used == 0 && !budget.exhausted,
          "a refused pricing walks nothing and publishes no feasible quote");
    check(q.error.find("manifest refused: " + why) != std::string::npos &&
              q.held_vram_bytes == 0 && q.keys.total_ms == 0.0,
          "the refused quote keeps the reason and falls back to no price, never a feasible 0-byte quote");
  }

  // An only-refusal empty pass manifest: the refusal, not a generic missing manifest.
  {
    Harness h(split);
    h.in.pass_manifest = [](const PrefillPass& p) {
      if (p.index != 0) return std::make_shared<const ResourceManifest>(pass_manifest(p.pos, p.rows));
      ResourceManifest m;
      m.refusal = "backend refused rows=3000: boom";
      return std::make_shared<const ResourceManifest>(std::move(m));
    };
    PrefillPricing pricing(h.in);
    check(!pricing.ok() && pricing.error().find("pass 0 [0, 3000)") != std::string::npos &&
              pricing.error().find("manifest refused: backend refused rows=3000: boom") != std::string::npos &&
              pricing.error().find("has no manifest") == std::string::npos,
          "an only-refusal empty pass refuses with its reason, not a generic missing manifest");
  }

  // A refused source manifest carrying data: the quote refuses at the source segment before any walk, and a clean
  // source over the same pricing still prices (other candidates continue).
  {
    Harness h(split);
    PrefillPricing pricing(h.in);
    check(pricing.ok(), "the pricing itself builds over clean passes");
    Ids ids;
    ResourceManifest refused_src = pass_manifest(0, 3000, false, &ids);
    refused_src.refusal = "source shape refused: rows=3000";
    const WalkPlan wp = candidate(refused_src, ids, 1, Keep::lent);
    PrefillWalkBudget budget;
    budget.max_walks = 10;
    const PrefillQuote q = pricing.quote(source_of(refused_src, wp), nullptr, nullptr, &budget);
    check(!q.valid && !q.feasible && q.fail_kind == ResidencyFailKind::other && q.fail_pass == -1 &&
              q.walks_evaluated == 0 && budget.walks_used == 0 && q.passes.empty(),
          "a refused source refuses the quote before any pass walk");
    check(q.error.find("source: manifest refused: source shape refused: rows=3000") != std::string::npos,
          "the quote keeps the source segment and its reason verbatim");

    const ResourceManifest clean_src = pass_manifest(0, 3000, false, &ids);
    const WalkPlan clean_wp = candidate(clean_src, ids, 1, Keep::lent);
    check(pricing.quote(source_of(clean_src, clean_wp)).feasible,
          "a clean source over the same pricing still prices");
  }
}

// Concurrent quote() calls on the same const PrefillPricing (and copies made before the first quote) lazily build each
// pass's WalkIndex under std::call_once and produce identical feasible quotes.
void test_concurrent_quote() {
  const PrefillPassSplit split = split_of(0, 10000, {3000}, plan_4096(10000));
  Ids ids;
  const ResourceManifest src_m = pass_manifest(0, 3000, false, &ids);
  const WalkPlan wp_stream = candidate(src_m, ids, 1, Keep::lent);
  const WalkPlan wp_res = candidate(src_m, ids, 2, Keep::lent);
  const WalkSource s_stream = source_of(src_m, wp_stream);
  const WalkSource s_res = source_of(src_m, wp_res);

  Harness ref_h(split);
  ref_h.resume_decode();
  ref_h.move_in_from_nothing();
  const PrefillPricing ref_pricing(ref_h.in);
  const PrefillQuote ref_stream = ref_pricing.quote(s_stream);
  const PrefillQuote ref_res = ref_pricing.quote(s_res);
  check(ref_stream.valid && ref_stream.feasible && ref_res.valid && ref_res.feasible,
        "concurrent quote reference quotes are feasible");

  const auto same_quote = [](const PrefillQuote& a, const PrefillQuote& b) {
    if (!a.valid || !a.feasible || a.passes.size() != b.passes.size()) return false;
    if (a.keys.total_ms != b.keys.total_ms || a.keys.traffic_bytes != b.keys.traffic_bytes ||
        a.keys.private_ram_bytes != b.keys.private_ram_bytes || a.keys.held_vram_bytes != b.keys.held_vram_bytes ||
        a.keys.pinned_peak_bytes != b.keys.pinned_peak_bytes) {
      return false;
    }
    for (size_t k = 0; k < a.passes.size(); ++k) {
      if (a.passes[k].pass_ms != b.passes[k].pass_ms ||
          a.passes[k].held_vram_bytes != b.passes[k].held_vram_bytes) {
        return false;
      }
    }
    return true;
  };

  constexpr int kThreads = 4;
  constexpr int kRounds = 16;
  bool all_ok = true;
  for (int round = 0; round < kRounds; ++round) {
    Harness h(split);
    h.resume_decode();
    h.move_in_from_nothing();
    const PrefillPricing pricing(h.in);
    check(pricing.ok(), "fresh pricing builds for concurrent quote round");

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<uint8_t> ok(size_t(kThreads), 0);
    std::vector<std::thread> workers;
    workers.reserve(size_t(kThreads));
    for (int t = 0; t < kThreads; ++t) {
      workers.emplace_back([&, t] {
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        const PrefillQuote q1 = pricing.quote((t & 1) ? s_res : s_stream);
        const PrefillQuote q2 = pricing.quote((t & 1) ? s_stream : s_res);
        ok[size_t(t)] = uint8_t(same_quote(q1, (t & 1) ? ref_res : ref_stream) &&
                                same_quote(q2, (t & 1) ? ref_stream : ref_res));
      });
    }
    while (ready.load(std::memory_order_acquire) < kThreads) std::this_thread::yield();
    go.store(true, std::memory_order_release);
    for (std::thread& w : workers) w.join();
    for (uint8_t b : ok) all_ok = all_ok && (b != 0);
  }
  check(all_ok, "4 concurrent threads quoting a fresh const PrefillPricing match the reference across 16 rounds");

  // Copying a PrefillPricing before its first quote shares the lazy-init cell safely across both instances.
  {
    Harness h(split);
    h.resume_decode();
    h.move_in_from_nothing();
    const PrefillPricing orig(h.in);
    const PrefillPricing copy = orig;
    check(same_quote(orig.quote(s_stream), ref_stream) && same_quote(copy.quote(s_stream), ref_stream),
          "copying a fresh PrefillPricing before first quote keeps both instances valid");
  }
}

// Every field of a quote a reader sees, to the bit (the same operations in the same order give the same doubles).
bool same_quote_bits(const PrefillQuote& a, const PrefillQuote& b) {
  const auto same_move_in = [](const MoveInCost& x, const MoveInCost& y) {
    return x.h2d_pinned_bytes == y.h2d_pinned_bytes && x.h2d_pageable_bytes == y.h2d_pageable_bytes &&
           x.d2h_bytes == y.d2h_bytes && x.d2h_pageable_bytes == y.d2h_pageable_bytes &&
           x.stage_ring_alloc_bytes == y.stage_ring_alloc_bytes && x.leave_bytes == y.leave_bytes &&
           x.map_granules == y.map_granules && x.unmap_granules == y.unmap_granules &&
           x.unknown_bytes == y.unknown_bytes && x.entered_objects == y.entered_objects &&
           x.left_objects == y.left_objects && x.estimated == y.estimated && x.ms == y.ms;
  };
  const auto same_pass = [](const PrefillPassPrice& x, const PrefillPassPrice& y) {
    return x.pass.index == y.pass.index && x.pass.pos == y.pass.pos && x.pass.rows == y.pass.rows &&
           x.fits == y.fits && x.priced == y.priced && x.pass_ms == y.pass_ms && x.hosted_kv_ms == y.hosted_kv_ms &&
           x.hosted_bytes == y.hosted_bytes && x.hosted_placement == y.hosted_placement &&
           x.device_need_bytes == y.device_need_bytes && x.held_vram_bytes == y.held_vram_bytes &&
           x.pinned_peak_bytes == y.pinned_peak_bytes && x.private_ram_bytes == y.private_ram_bytes &&
           x.traffic_bytes == y.traffic_bytes && x.publish_ms == y.publish_ms &&
           x.publish_granules == y.publish_granules && x.shares_bind == y.shares_bind;
  };
  if (a.passes.size() != b.passes.size()) return false;
  for (size_t k = 0; k < a.passes.size(); ++k) {
    if (!same_pass(a.passes[k], b.passes[k])) return false;
  }
  const PrefillFirstPass& fa = a.first;
  const PrefillFirstPass& fb = b.first;
  const bool same_first =
      fa.pass.index == fb.pass.index && !fa.manifest == !fb.manifest &&
      (!fa.manifest || fa.manifest->objects.size() == fb.manifest->objects.size()) &&
      fa.reused_walk == fb.reused_walk && fa.projection.ok == fb.projection.ok &&
      fa.projection.error == fb.projection.error &&
      fa.projection.same_as_source == fb.projection.same_as_source && fa.projection.wp.keep == fb.projection.wp.keep &&
      fa.projection.wp.pull_ahead == fb.projection.wp.pull_ahead &&
      fa.projection.wp.stage_ahead == fb.projection.wp.stage_ahead && fa.walk.valid == fb.walk.valid &&
      fa.walk.held_peak_bytes == fb.walk.held_peak_bytes && fa.walk.arena_peak_bytes == fb.walk.arena_peak_bytes &&
      fa.walk.h2d_total == fb.walk.h2d_total && fa.walk.d2h_total == fb.walk.d2h_total &&
      fa.walk.steps.size() == fb.walk.steps.size();
  return same_first && a.valid == b.valid && a.feasible == b.feasible && a.error == b.error &&
         a.fail_kind == b.fail_kind && a.walks_evaluated == b.walks_evaluated &&
         a.budget_exhausted == b.budget_exhausted && a.fail_pass == b.fail_pass &&
         a.fail_need_bytes == b.fail_need_bytes && a.fail_budget_bytes == b.fail_budget_bytes &&
         a.device_fits == b.device_fits && a.pinned_fits == b.pinned_fits && a.ram_fits == b.ram_fits &&
         a.device_need_bytes == b.device_need_bytes && a.held_vram_bytes == b.held_vram_bytes &&
         a.pinned_peak_bytes == b.pinned_peak_bytes && a.private_ram_bytes == b.private_ram_bytes &&
         a.pageable_bytes == b.pageable_bytes && a.stage_ring_bytes == b.stage_ring_bytes &&
         a.h2d_bytes == b.h2d_bytes && a.d2h_bytes == b.d2h_bytes && a.stage_bytes == b.stage_bytes &&
         a.host_read_bytes == b.host_read_bytes && a.pass_ms == b.pass_ms && a.hosted_kv_ms == b.hosted_kv_ms &&
         a.hosted_bytes == b.hosted_bytes && a.hosted_serial_ms == b.hosted_serial_ms &&
         a.compute_ms == b.compute_ms && a.exposed_transfer_ms == b.exposed_transfer_ms &&
         a.vmm_pass_ms == b.vmm_pass_ms && a.publish_ms == b.publish_ms && same_move_in(a.move_in, b.move_in) &&
         a.decode_copy_back_ms == b.decode_copy_back_ms && a.kv_reload_ms == b.kv_reload_ms &&
         a.transition_vmm_ms == b.transition_vmm_ms && a.keys.total_ms == b.keys.total_ms &&
         a.keys.traffic_bytes == b.keys.traffic_bytes && a.keys.private_ram_bytes == b.keys.private_ram_bytes &&
         a.keys.held_vram_bytes == b.keys.held_vram_bytes && a.keys.pinned_peak_bytes == b.keys.pinned_peak_bytes &&
         a.pull_ahead_limit == b.pull_ahead_limit;
}

// The passes computed on several threads are read in pass order as one thread reads them: every candidate's quote,
// and the walk budget it leaves, are the same to the bit whatever the thread count.
void test_threads_quote_alike() {
  // Three passes (3000/4096/2904), ten passes (4096 x 9 + 3136), and three whose tail has 2 steps (a depth refusal).
  const PrefillPassSplit three = split_of(0, 10000, {3000}, plan_4096(10000));
  const PrefillPassSplit ten = split_of(0, 40000, {}, plan_4096(40000));
  Ids ids;
  const ResourceManifest src_m = pass_manifest(0, 3000, false, &ids);
  std::vector<WalkPlan> plans;
  for (int resident : {0, 1, 2}) {
    for (Keep rows : {Keep::lent, Keep::streamed}) plans.push_back(candidate(src_m, ids, resident, rows));
  }
  WalkPlan deep = candidate(src_m, ids, 1, Keep::lent);
  deep.pull_ahead = 3;  // over the 2-step tail below
  plans.push_back(deep);
  const auto short_tail = [](const PrefillPass& p) {
    return std::make_shared<const ResourceManifest>(pass_manifest(p.pos, p.rows, false, nullptr, p.last ? 2 : -1));
  };

  uint64_t need_4096 = 0;
  {
    Harness h(three);
    const PrefillQuote q = PrefillPricing(h.in).quote(source_of(src_m, plans[2]));
    need_4096 = q.passes.size() == 3 ? q.passes[1].device_need_bytes : 0;
  }
  check(need_4096 > 0, "threads: the 4096-row pass's need is known");

  struct Setup {
    const char* name;
    const PrefillPassSplit* split;
    bool short_tail = false;    // the last pass's manifest has 2 steps
    bool tight_middle = false;  // the 4096-row shape one byte short of a resident expert's need
  };
  int compared = 0;
  bool all_same = true;
  for (const Setup& setup : {Setup{"three", &three}, Setup{"ten", &ten}, Setup{"short tail", &three, true},
                             Setup{"tight middle", &three, false, true}}) {
    std::vector<std::unique_ptr<Harness>> harness;
    std::vector<std::unique_ptr<PrefillPricing>> pricing;
    for (int threads : {1, 2, 3, 8}) {
      auto h = std::make_unique<Harness>(*setup.split);
      h->hw.prefill_publish_ms = 2.0;  // each pass's publish takes the granules of the pass before
      h->hw.prefill_publish_ms_per_granule = 0.25;
      h->resume_decode();
      h->move_in_from_nothing();
      if (setup.short_tail) h->in.pass_manifest = short_tail;
      if (setup.tight_middle) {
        h->in.budget_for_shape = [need_4096](const HandPlanShape& s) {
          PrefillBudgets b;
          if (s.rows == 4096) b.device_bytes = need_4096 - 1;
          return std::optional<PrefillBudgets>(b);
        };
      }
      h->in.threads = threads;
      pricing.push_back(std::make_unique<PrefillPricing>(h->in));
      harness.push_back(std::move(h));
    }
    check(pricing[0]->ok(), std::string("threads: the ") + setup.name + " pricing builds");
    const size_t passes = size_t(pricing[0]->passes());
    for (const WalkPlan& wp : plans) {
      const WalkSource src = source_of(src_m, wp);
      const PrefillQuote one = pricing[0]->quote(src);
      for (size_t t = 1; t < pricing.size(); ++t) {
        const bool same = same_quote_bits(one, pricing[t]->quote(src));
        all_same = all_same && same;
        ++compared;
      }
      // Under a walk budget of every size from one to one past the passes, fresh or all but one walk spent: the same
      // stop, the same budget left.
      for (size_t cap = 1; cap <= passes + 1; ++cap) {
        for (size_t used : {size_t(0), cap - 1}) {
          PrefillWalkBudget b1{cap, used, false};
          const PrefillQuote q1 = pricing[0]->quote(src, nullptr, nullptr, &b1);
          for (size_t t = 1; t < pricing.size(); ++t) {
            PrefillWalkBudget bt{cap, used, false};
            const bool same = same_quote_bits(q1, pricing[t]->quote(src, nullptr, nullptr, &bt)) &&
                              b1.walks_used == bt.walks_used && b1.exhausted == bt.exhausted;
            all_same = all_same && same;
            ++compared;
          }
        }
      }
    }
  }
  check(all_same, "threads: 2, 3 and 8 threads quote every candidate as one thread does, budgets and refusals too (" +
                      std::to_string(compared) + " quotes)");

  // Those cases reach every end of a quote: feasible, a pass over its budget, a depth refused at a pass, a walk
  // budget stopping it.
  {
    Harness h(three);
    h.in.threads = 3;
    h.in.pass_manifest = short_tail;
    const PrefillPricing pricing(h.in);
    const PrefillQuote q = pricing.quote(source_of(src_m, deep));
    check(!q.valid && q.fail_pass == 2 && q.walks_evaluated == 2 && q.passes.size() == 2,
          "threads: a depth refused at the tail stops the quote there, the passes before it walked and kept");
    PrefillWalkBudget budget{1, 0, false};
    const PrefillQuote stopped = pricing.quote(source_of(src_m, plans[2]), nullptr, nullptr, &budget);
    check(stopped.budget_exhausted && stopped.fail_pass == 1 && stopped.walks_evaluated == 1 &&
              budget.walks_used == 1 && budget.exhausted,
          "threads: a one-walk budget stops the quote at the second pass, one walk charged");
  }
  {
    Harness h(three);
    h.in.threads = 3;
    h.in.budget_for_shape = [need_4096](const HandPlanShape& s) {
      PrefillBudgets b;
      if (s.rows == 4096) b.device_bytes = need_4096 - 1;
      return std::optional<PrefillBudgets>(b);
    };
    const PrefillQuote q = PrefillPricing(h.in).quote(source_of(src_m, plans[2]));
    check(q.valid && !q.feasible && q.fail_kind == ResidencyFailKind::vram && q.fail_pass == 1 &&
              q.passes.size() == 3 && !q.passes[2].priced,
          "threads: a pass over its budget is named, the passes after it walked, none priced");
  }
}

}  // namespace

int main() {
  test_key_order();
  test_split_and_positions();
  test_hand_reference_compute_only();
  test_fence_against_hand_and_independent_passes();
  test_later_pass_publishes();
  test_single_pass_equals_one_walk();
  test_three_sources_same_decision_same_price();
  test_budgets_and_refusals();
  test_pull_ahead_limits();
  test_manifest_refusals();
  test_concurrent_quote();
  test_threads_quote_alike();
  return flyx::test::finish("prefill_pricing_test");
}
