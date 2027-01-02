// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::price_decode_round (core/plan/decode_round_cost.h): a decode round's price over a decode placement.  Pure CPU,
// a synthetic manifest of one MoE layer (128 experts in two groups of 64, top-8) beside an embed and a head:
//   * routed experts by their share: a skewed router (measured heat, or the model's prior) reads fewer distinct
//     expert bytes in a round of several rows than a uniform one, and the round costs less; a single row reads top_k
//     experts' bytes either way;
//   * cold experts on the CPU cost what the CPU/GPU split adds past the hot GPU work:
//     more than every expert resident, less than the hot work plus the cold experts read serially on the CPU;
//     pinned host reads cost more than resident ones, a copy of a whole pageable group more again;
//   * a layer whose rounds bring in the experts they route to (an expert cache) misses part of its cold ones;
//   * dense layers whose MLP the CPU runs cost what the CPU takes for the round's rows (flat while its memory rate
//     bounds it, then a step up a row), streamed ones what their copies add past the round's other work;
//   * the K/V the round reads is the step work model's (a native indexer's sparse read flat past its selection while
//     a dense read grows); K/V read in place from host memory costs more;
//   * plan::price_drafter_reads: a drafter's weights by where they live (device, pinned in place, pageable copied),
//     a sparse codebook by what a round reads of it, the context step's parts apart; a drafter's own routed experts
//     (an expert layer only its draft round reads, an MTP's) by what one draft step, a MoE call of its own, touches of
//     them, apart from its parts, priced as a layer's groups (pinned ones in place, a pageable group copied whole);
//   * of a round with its drafter's steps, what each further draft step reads again;
//   * plan::decode_round_reads: what the round reads by where the placement keeps it, in all what it reads with every
//     weight on the device; none where copies overlap, a low-bit K/V copy is scanned or cache misses are estimated;
//   * nothing priced without a manifest, an estimate or valid speeds.
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/expert_heat.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/resource_walk.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::plan;
using flyx::test::check;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepKind;
using interfaces::StepUse;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr int kExperts = 128, kTopK = 8, kLayer = 0;
constexpr uint64_t kGroupBytes = 64 * 8 * kMiB;  // 64 experts of 8 MiB
constexpr uint64_t kDenseBytes = 32 * kMiB;
constexpr uint64_t kKvPerToken = 4096;
constexpr double kRouteFlops = 6.0 * 2048 * 768;

struct Model {
  ResourceManifest m;
  int dense = -1, g0 = -1, g1 = -1, kv = -1;
};

int add(ResourceManifest* m, ObjectKind kind, OwnerKind owner, int index, uint64_t bytes, int part = 0) {
  ResourceObject o;
  o.kind = kind;
  o.owner = {owner, index};
  o.bytes = bytes;
  o.part = part;
  return m->add_object(o);
}

Model make(double prior0 = 0.0, double prior1 = 0.0) {
  Model x;
  ResourceManifest& m = x.m;
  const int embed = add(&m, ObjectKind::embed_weights, OwnerKind::model, 0, 64 * kMiB);
  const int head = add(&m, ObjectKind::head_weights, OwnerKind::model, 0, 64 * kMiB);
  x.dense = add(&m, ObjectKind::dense_weights, OwnerKind::layer, kLayer, kDenseBytes);
  x.g0 = add(&m, ObjectKind::expert_group, OwnerKind::layer, kLayer, kGroupBytes, 0);
  x.g1 = add(&m, ObjectKind::expert_group, OwnerKind::layer, kLayer, kGroupBytes, 1);
  m.objects[size_t(x.g0)].expert_first = 0;
  m.objects[size_t(x.g0)].expert_count = 64;
  m.objects[size_t(x.g0)].prior_heat = prior0;
  m.objects[size_t(x.g1)].expert_first = 64;
  m.objects[size_t(x.g1)].expert_count = 64;
  m.objects[size_t(x.g1)].prior_heat = prior1;
  x.kv = add(&m, ObjectKind::kv_exact, OwnerKind::visit, 0, 32768 * kKvPerToken);
  ResourceStep e;
  e.kind = StepKind::embed;
  e.rows = 1;
  e.uses = {StepUse{embed, 0, 64 * kMiB}};
  ResourceStep l;
  l.kind = StepKind::layer;
  l.visit = 0;
  l.physical_layer = kLayer;
  l.rows = 1;
  l.uses = {StepUse{x.dense, 0, kDenseBytes}, StepUse{x.g0, 0, kGroupBytes}, StepUse{x.g1, 0, kGroupBytes},
            StepUse{x.kv, 0, 32768 * kKvPerToken}};
  ResourceStep h;
  h.kind = StepKind::head;
  h.rows = 1;
  h.uses = {StepUse{head, 0, 64 * kMiB}};
  m.steps = {e, l, h};
  m.visits = 1;
  return x;
}

// The step work model's terms for this manifest (ExactStepWorkModel's shape): routed experts at the uniform touch
// share, K/V by the context (a native indexer: at most `sparse_tokens` past it, 0 = dense).
EstimateWorkForStepFn estimate(int64_t sparse_tokens = 0) {
  return [sparse_tokens](const ResourceManifest& m, int s, int rows, int64_t ctx) {
    StepWorkEstimate w;
    const ResourceStep& st = m.steps[size_t(s)];
    const int r = std::max(rows, 1);
    if (st.kind != StepKind::layer) {
      w.weight_read_bytes = 64.0 * double(kMiB);
      w.compute_flops = 2.0 * r * 2048 * 32000;
      return w;
    }
    const double touch = interfaces::op_sizing::expert_touch(1.0, kExperts, kTopK, r);
    const int64_t tokens = sparse_tokens > 0 ? std::min(ctx, sparse_tokens) : ctx;
    w.weight_read_bytes = double(kDenseBytes) + 2.0 * double(kGroupBytes) * touch;
    w.kv_read_bytes = double(tokens) * double(kKvPerToken);
    w.attn_flops = 4.0 * r * 16 * 128 * double(tokens);
    w.compute_flops = r * (2.0 * double(kDenseBytes) + kTopK * kRouteFlops) + w.attn_flops;
    w.moe_flops_per_route = kRouteFlops;
    w.moe_expert_bytes_one = double(kGroupBytes) / 64.0;
    w.moe_hidden = 2048;
    w.moe_top_k = kTopK;
    w.moe_n_experts = kExperts;
    w.launch_count = 8;
    return w;
  };
}

HardwareSpeeds speeds() {
  HardwareSpeeds sp = HardwareSpeeds::conservative_defaults();
  sp.cpu_cold_bytes_per_ms = 20.0e6;
  sp.cpu_cold_flops_per_ms = 1.0e9;
  return sp;
}

WalkPlan resident(const Model& x) {
  WalkPlan wp;
  wp.keep.assign(x.m.objects.size(), Keep::resident);
  return wp;
}

// The price of a round of `rows` rows at `ctx` tokens with `m` placed by `wp`, by any measured heat.
double price(const ResourceManifest& m, const WalkPlan* wp, const EstimateWorkForStepFn& work, const HardwareSpeeds& sp,
             int rows, int64_t ctx, const ExpertHeatTable* heat = nullptr,
             const std::vector<DenseCpuFit>* fits = nullptr, const std::vector<int>* cached = nullptr) {
  const ExpertGroupShares shares(m, heat);
  return price_decode_round({.manifest = &m, .walk = wp, .estimate = work, .shares = &shares, .speeds = &sp,
                             .dense_cpu = fits, .cache_layers = cached},
                            rows, ctx);
}

// Hands object `id` to the CPU, read where its host copy lies.
void to_cpu(WalkPlan* wp, int id) {
  wp->keep[size_t(id)] = Keep::host_read;
  wp->compute_target.resize(wp->keep.size(), FLYX_RES_COMPUTE_GPU);
  wp->compute_target[size_t(id)] = FLYX_RES_COMPUTE_CPU;
}

std::string ms(double v) { return std::to_string(v) + " ms"; }
std::string mib(double v) { return std::to_string(v / double(kMiB)) + " MiB"; }

void skewed_experts_read_less() {
  HardwareSpeeds sp = speeds();
  const Model uniform = make(), prior = make(95.0, 5.0);
  const WalkPlan wp = resident(uniform);
  const auto at = [&](const Model& x, int rows, const ExpertHeatTable* heat = nullptr) {
    return price(x.m, &wp, estimate(), sp, rows, 64, heat);
  };
  const double u1 = at(uniform, 1), p1 = at(prior, 1), u16 = at(uniform, 16), p16 = at(prior, 16);
  check(u1 > 0.0 && std::fabs(p1 - u1) < 0.05 * u1,
        "one row: top_k experts' bytes, uniform or skewed (" + ms(u1) + ", " + ms(p1) + ")");
  check(p16 < u16, "16 rows: the model's skewed prior reads fewer distinct expert bytes than uniform (" + ms(p16) +
                       " against " + ms(u16) + ")");
  ExpertHeatTable heat;
  std::vector<uint64_t> counts(kExperts, 1);
  for (int e = 0; e < 64; ++e) counts[size_t(e)] = 200;
  heat.observe_decode(kLayer, counts);
  const double h16 = at(uniform, 16, &heat);
  check(heat.has_signal(kLayer) && h16 < u16, "16 rows: measured heat takes the place of uniform (" + ms(h16) + ")");
}

void cold_experts_where_they_live() {
  const HardwareSpeeds sp = speeds();
  const Model x = make();
  const WalkPlan res = resident(x);
  const auto at = [&](const WalkPlan& wp) { return price(x.m, &wp, estimate(), sp, 4, 64); };
  WalkPlan cold = res, cpu = res, staged = res;
  cold.keep[size_t(x.g1)] = staged.keep[size_t(x.g1)] = Keep::host_read;
  staged.host_tier.assign(x.m.objects.size(), int8_t(FLYX_RES_HOST_PAGEABLE));
  to_cpu(&cpu, x.g1);
  const double all = at(res), on_cpu = at(cpu), pinned = at(cold);
  const double touched = double(kGroupBytes) * interfaces::op_sizing::expert_touch(1.0, kExperts, kTopK, 4);
  const double serial = all + touched / sp.cpu_cold_bytes_per_ms;
  check(on_cpu > all && on_cpu < serial, "cold experts on the CPU: dearer than resident (" + ms(on_cpu) + " against " +
                                             ms(all) + "), cheaper than beside the GPU's work in series (" +
                                             ms(serial) + ")");
  check(pinned > all && at(staged) > pinned,
        "read in place from pinned memory: dearer than resident (" + ms(pinned) +
            "), and dearer again where the whole group is copied from pageable memory (" + ms(at(staged)) + ")");
}

// A layer whose rounds bring in the experts they route to (an expert cache) finds part of its cold experts on the
// device: more of them where neither heat nor a prior says which are routed to.
void cache_layers_find_experts_on_the_device() {
  const HardwareSpeeds sp = speeds();
  const Model x = make(), prior = make(95.0, 5.0);
  const std::vector<int> cached = {kLayer}, other = {kLayer + 1};
  ExpertHeatTable heat;
  heat.observe_decode(kLayer, std::vector<uint64_t>(kExperts, 50));
  // What the cold experts add to a round, in parts of what they add without a cache.
  const auto missed = [&](const Model& m, const ExpertHeatTable* h, const std::vector<int>& layers) {
    const WalkPlan res = resident(m);
    WalkPlan cold = res;
    cold.keep[size_t(m.g1)] = Keep::host_read;
    const double all = price(m.m, &res, estimate(), sp, 4, 64, h);
    const double without = price(m.m, &cold, estimate(), sp, 4, 64, h);
    return (price(m.m, &cold, estimate(), sp, 4, 64, h, nullptr, &layers) - all) / (without - all);
  };
  const double uniform = missed(x, nullptr, cached), known = missed(x, &heat, cached);
  check(uniform > 0.0 && uniform < known && known < 1.0,
        "a cached layer misses part of its cold experts (" + std::to_string(known) + "), and less than uniform shares "
            "say (" + std::to_string(uniform) + ")");
  check(std::fabs(missed(prior, nullptr, cached) - known) < 1e-6, "a prior says which are routed to, as heat does");
  check(missed(x, nullptr, other) == 1.0, "another layer's cache: priced as without it");
}

// Eight dense layers of 64 MiB, `off` of them off the device.
void dense_layers_where_they_run() {
  constexpr int kLayers = 8;
  constexpr uint64_t kLayerBytes = 64 * kMiB, kMlpBytes = 48 * kMiB;
  ResourceManifest m;
  std::vector<int> ids;
  std::vector<DenseCpuFit> fits;
  for (int i = 0; i < kLayers; ++i) {
    ids.push_back(add(&m, ObjectKind::dense_weights, OwnerKind::layer, i, kLayerBytes));
    ResourceStep st;
    st.kind = StepKind::layer;
    st.visit = st.physical_layer = i;
    st.rows = 1;
    st.uses = {StepUse{ids.back(), 0, kLayerBytes}};
    m.steps.push_back(st);
    DenseCpuFit f;
    f.physical_layer = i;
    f.mlp_bytes = kMlpBytes;
    f.mlp_flops_per_row = 4.0 * double(kMlpBytes);
    f.hidden = 2048;
    f.executable = f.bit_exact = true;
    fits.push_back(f);
  }
  m.visits = kLayers;
  const EstimateWorkForStepFn work = [](const ResourceManifest&, int, int rows, int64_t) {
    StepWorkEstimate w;
    w.weight_read_bytes = double(kLayerBytes);
    w.compute_flops = 4.0 * std::max(rows, 1) * double(kLayerBytes);
    return w;
  };
  HardwareSpeeds sp = speeds();
  sp.cpu_cold_flops_per_ms = 4.0 * sp.cpu_cold_bytes_per_ms * 6.0;  // the CPU's FLOPs bound it past 6 rows
  WalkPlan wp;
  wp.keep.assign(m.objects.size(), Keep::resident);
  const auto at = [&](int rows) { return price(m, &wp, work, sp, rows, 64, nullptr, &fits); };
  const double res4 = at(4), res16 = at(16);
  for (int i = 0; i < 4; ++i) to_cpu(&wp, ids[size_t(i)]);
  const double cpu1 = at(1), cpu4 = at(4), cpu8 = at(8), cpu16 = at(16);
  const double mlp = double(kMlpBytes) / sp.cpu_cold_bytes_per_ms;
  check(cpu4 - res4 > 3.5 * mlp && cpu4 - res4 < 6.0 * mlp,
        "four MLPs on the CPU: the round waits for each (" + ms(cpu4) + " against " + ms(res4) + ", " + ms(mlp) +
            " an MLP)");
  check(cpu4 - cpu1 < 0.1 * cpu1 && cpu16 - cpu8 > 4.0 * mlp && cpu16 - cpu8 > 4.0 * (cpu8 - cpu4) / 4.0,
        "flat in the rows while the CPU's memory bounds it, then a step up a row (" + ms(cpu1) + ", " + ms(cpu4) +
            ", " + ms(cpu8) + ", " + ms(cpu16) + " at 1, 4, 8, 16 rows)");
  const WalkPlan on_cpu = wp;
  for (int i = 0; i < 4; ++i) wp.keep[size_t(ids[size_t(i)])] = Keep::streamed;
  const double st4 = at(4), st16 = at(16);
  check(st4 > res4 && std::fabs((st16 - st4) - (res16 - res4)) < 0.25 * st4,
        "streamed layers: their copies, whatever the rows (" + ms(st4) + ", " + ms(st16) + " at 4, 16 rows)");

  // A round under segmented CUDA graphs pays 2 * gpu_launch_overhead_ms for each cut of its graph, not for every step
  // of the model.  Layers 0 to 3 are off the device: streamed, the round is cut where each but the first begins; with
  // their MLPs on the CPU, where the GPU goes on after each.
  // Use fast link rates and keep 3 * gpu_launch_overhead_ms <= 0.045 (so host_handoff_ms stays at its 0.045 ms floor
  // while step floor_ms >= 0.005 > 1e-4) to isolate step floors + segmented launch_ms cleanly.
  {
    HardwareSpeeds fast = sp;
    fast.pcie_h2d_bytes_per_ms = 1e12;
    fast.decode_copy_bytes_per_ms = 1e12;
    fast.gpu_launch_overhead_ms = 0.005;
    const double delta = 0.005;
    // What `delta` more a launch adds to a round of `p`.
    const auto grows = [&](const WalkPlan& p) {
      HardwareSpeeds slow = fast;
      slow.gpu_launch_overhead_ms += delta;
      return price(m, &p, work, slow, 4, 64, nullptr, &fits) - price(m, &p, work, fast, 4, 64, nullptr, &fits);
    };
    WalkPlan all;
    all.keep.assign(m.objects.size(), Keep::resident);
    const double res_d = grows(all);
    check(std::fabs((grows(wp) - res_d) - 3.0 * 2.0 * delta) < 1e-9,
          "segmented launch cost: 4 streamed layers cut the round 3 times (" + ms(grows(wp) - res_d) + ")");
    check(std::fabs((grows(on_cpu) - res_d) - 4.0 * 2.0 * delta) < 1e-9,
          "segmented launch cost: 4 MLPs on the CPU cut the round 4 times (" + ms(grows(on_cpu) - res_d) + ")");

    // Without graphs of its own (the planner lent their room to weights) a round launches every kernel by itself,
    // whether layers are off the device or not.
    const double ungraphed = delta * double(2 * kLayers + 12 * 4);
    for (WalkPlan p : {on_cpu, all}) {
      p.disable_own_graphs = true;
      check(std::fabs((grows(p) - res_d) - ungraphed) < 1e-9, "disable_own_graphs: a launch for every kernel");
    }
  }
}

void kv_follows_the_step_work() {
  const HardwareSpeeds sp = speeds();
  const Model x = make();
  const WalkPlan wp = resident(x);
  const auto at = [&](const WalkPlan& p, int64_t sparse_tokens, int64_t ctx) {
    return price(x.m, &p, estimate(sparse_tokens), sp, 1, ctx);
  };
  const double d4 = at(wp, 0, 4096), d32 = at(wp, 0, 32768), n4 = at(wp, 2048, 4096), n32 = at(wp, 2048, 32768);
  check(d32 > d4 && std::fabs(n32 - n4) < 1e-9 && n32 < d32,
        "a native indexer's sparse K/V read: flat past its selection (" + ms(n4) + ", " + ms(n32) +
            "), a dense read grows (" + ms(d4) + ", " + ms(d32) + ")");
  WalkPlan host = wp;
  host.keep[size_t(x.kv)] = Keep::host_read;
  check(at(host, 0, 32768) > d32,
        "K/V read in place from host memory: dearer (" + ms(at(host, 0, 32768)) + " against " + ms(d32) + ")");
}

// A drafter of a context part (64 MiB, its context step may wait), a draft part (256 MiB) and a sparse codebook
// (128 MiB, 1 MiB a round).
void drafter_reads_where_they_live() {
  const HardwareSpeeds sp = speeds();
  Model x = make();
  ResourceManifest& m = x.m;
  const int ctx = add(&m, ObjectKind::drafter_weights, OwnerKind::model, 0, 64 * kMiB, 0);
  const int draft = add(&m, ObjectKind::drafter_weights, OwnerKind::model, 0, 256 * kMiB, 1);
  const int book = add(&m, ObjectKind::drafter_weights, OwnerKind::model, 0, 128 * kMiB, 2);
  m.objects[size_t(ctx)].read_by_context = true;
  m.objects[size_t(ctx)].context_may_wait = true;
  ResourceStep d;
  d.kind = StepKind::drafter_round;
  d.rows = 1;
  StepUse sparse{book, 0, 128 * kMiB};
  sparse.read_in_place_bytes = kMiB;
  d.uses = {StepUse{ctx, 0, 64 * kMiB}, StepUse{draft, 0, 256 * kMiB}, sparse};
  m.steps.push_back(d);
  WalkPlan wp = resident(x);
  const ExpertGroupShares shares(m, nullptr);
  const auto price = [&] {
    return price_drafter_reads({.manifest = &m, .walk = &wp, .shares = &shares, .speeds = &sp});
  };
  const DrafterReadPrice held = price();
  const double hbm = sp.gpu_hbm_bytes_per_ms;
  check(std::fabs(held.bytes - 448.0 * double(kMiB)) < 1.0 &&
            std::fabs(held.draft_ms - 321.0 * double(kMiB) / hbm) < 1e-9 &&
            std::fabs(held.context_ms - 64.0 * double(kMiB) / hbm) < 1e-9 && held.waiting_ms == held.context_ms &&
            held.draft_hbm_ms == held.draft_ms,
        "held on the device: every part at its rate, the codebook by what a round reads of it (" + ms(held.draft_ms) +
            ", context " + ms(held.context_ms) + ")");
  wp.keep[size_t(draft)] = Keep::host_read;
  wp.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_PINNED));
  const DrafterReadPrice pinned = price();
  check(pinned.draft_ms > held.draft_ms && pinned.context_ms == held.context_ms &&
            pinned.draft_hbm_ms == held.draft_hbm_ms,
        "the draft part read in place from pinned memory: dearer draft step (" + ms(pinned.draft_ms) +
            "), the context step as dear as held");
  wp.host_tier[size_t(draft)] = int8_t(FLYX_RES_HOST_PAGEABLE);
  const DrafterReadPrice pageable = price();
  check(std::fabs(pageable.draft_ms - pinned.draft_ms + 256.0 * double(kMiB) / DenseRates::of(sp).mapped_bytes_per_ms -
                  sp.pcie_transfer_ms(256 * kMiB, true, false)) < 1e-6,
        "from pageable memory: copied over the link (" + ms(pageable.draft_ms) + ")");
  wp.keep[size_t(ctx)] = Keep::host_read;
  const DrafterReadPrice ctx_off = price();
  check(ctx_off.context_ms > held.context_ms && ctx_off.waiting_ms == ctx_off.context_ms,
        "the context part off the device: its step pays more (" + ms(ctx_off.context_ms) + ")");
}

// An MTP's dense part (64 MiB) and its own routed experts: an expert layer past the target's (128 experts of 1 MiB in
// two groups of 64, top-4 by its MoE node), which only its draft round reads.  The round states what its four rows
// routed at once touch; a draft step is one row, a MoE call of its own.
void drafter_experts_apart() {
  const HardwareSpeeds sp = speeds();
  constexpr int kOwn = kLayer + 1, kOwnTopK = 4, kOwnExperts = 128, kRoundRows = 4;
  Model x = make();
  ResourceManifest& m = x.m;
  const int part = add(&m, ObjectKind::drafter_weights, OwnerKind::model, 0, 64 * kMiB, 0);
  const int e0 = add(&m, ObjectKind::expert_group, OwnerKind::layer, kOwn, 64 * kMiB, 0);
  const int e1 = add(&m, ObjectKind::expert_group, OwnerKind::layer, kOwn, 64 * kMiB, 1);
  m.objects[size_t(e0)].expert_count = m.objects[size_t(e1)].expert_count = 64;
  m.objects[size_t(e1)].expert_first = 64;
  const double round_touch = interfaces::op_sizing::expert_touch(1.0, kOwnExperts, kOwnTopK, kRoundRows);
  ResourceStep d;
  d.kind = StepKind::drafter_round;
  d.rows = 1;
  StepUse u0{e0, 0, 64 * kMiB}, u1{e1, 0, 64 * kMiB};
  u0.read_in_place_bytes = u1.read_in_place_bytes = uint64_t(std::ceil(64.0 * double(kMiB) * round_touch));
  d.uses = {StepUse{part, 0, 64 * kMiB}, u0, u1};
  m.steps.push_back(d);
  interfaces::ModuleNode tree, moe;
  moe.kind = interfaces::ModuleKind::moe;
  moe.physical_layer = kOwn;
  moe.dims.n_experts = kOwnExperts;
  moe.dims.top_k = kOwnTopK;
  tree.children.push_back(moe);
  check(tree_routed_top_k(&tree, kOwn) == kOwnTopK && tree_routed_top_k(&tree, kLayer) == 0 &&
            tree_routed_top_k(nullptr, kOwn) == 0,
        "the top_k of a layer's MoE node; none without a node");

  WalkPlan wp = resident(x);
  const interfaces::ModuleNode* node = &tree;
  const ExpertGroupShares routed(m, nullptr);
  const std::vector<int> cached = {kOwn};
  DecodeRoundModel round{.manifest = &m, .walk = &wp, .estimate = estimate(), .shares = &routed, .speeds = &sp,
                         .cache_layers = &cached};
  check(decode_round_reads(round, kRoundRows, 64).has_value(), "an idle drafter leaves the target's reads alone");
  round.draft_steps = 3;
  check(!decode_round_reads(round, kRoundRows, 64), "a drafter's own cache changes the measured round");
  round.cache_layers = nullptr;
  round.cache_misses = {{kOwn, 0.5}};
  check(!decode_round_reads(round, kRoundRows, 64), "the drafter's predicted misses cannot measure bandwidth");
  const auto price = [&] {
    const ExpertGroupShares shares(m, nullptr);
    return price_drafter_reads({.manifest = &m, .walk = &wp, .shares = &shares, .speeds = &sp, .tree = node});
  };
  const double hbm = sp.gpu_hbm_bytes_per_ms;
  // One step's row touches a given expert with top_k / experts: 2 MiB of each group.
  const double step_b = 64.0 * double(kMiB) * double(kOwnTopK) / double(kOwnExperts);
  const DrafterReadPrice held = price();
  check(std::fabs(held.bytes - 192.0 * double(kMiB)) < 1.0 &&
            std::fabs(held.draft_ms - 64.0 * double(kMiB) / hbm) < 1e-9 &&
            std::fabs(held.experts_ms - 2.0 * step_b / hbm) < 1e-9 && held.context_ms == 0.0 && held.own_experts,
        "held: the part whole a step, the experts by what one draft step touches (" + ms(held.experts_ms) +
            "), none in the context step");
  check(held.experts_ms < 2.0 * 64.0 * double(kMiB) * round_touch / hbm,
        "a step: less than the round's four rows routed at once touch (" + ms(held.experts_ms) + ")");
  m.steps.back().rows = 2;
  const double two_rows = 64.0 * double(kMiB) * (1.0 - std::pow(1.0 - double(kOwnTopK) / kOwnExperts, 2.0));
  check(std::fabs(price().experts_ms - 2.0 * two_rows / hbm) < 1e-9, "a step of two rows: what two rows touch");
  m.steps.back().rows = 1;

  // Without a tree no MoE node states the layer's routes: its experts are not priced.
  node = nullptr;
  const DrafterReadPrice no_node = price();
  check(no_node.experts_ms == 0.0 && no_node.draft_ms == held.draft_ms && no_node.own_experts,
        "no MoE node: the drafter's own experts are not priced");
  node = &tree;

  wp.keep[size_t(e1)] = Keep::host_read;
  wp.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_PINNED));
  const DrafterReadPrice cold = price();
  check(std::fabs(cold.experts_ms - step_b / hbm - sp.price_cold_read_ms(0.0, step_b, 2.0)) < 1e-9 &&
            cold.experts_ms > held.experts_ms && cold.draft_ms == held.draft_ms,
        "a group in pinned host memory: what a step touches of it read in place, as a layer's cold experts (" +
            ms(cold.experts_ms) + ")");

  wp.host_tier[size_t(e1)] = int8_t(FLYX_RES_HOST_PAGEABLE);
  const DrafterReadPrice pageable = price();
  // A step's row misses a group where its four different experts are all others.
  const auto hit_of = [](double all) {  // a group of 64 of `all` experts alike
    double miss = 1.0;
    for (int i = 0; i < kOwnTopK; ++i) miss *= (all - 64.0 - i) / (all - i);
    return 1.0 - miss;
  };
  const double hit = hit_of(kOwnExperts);
  check(std::fabs(pageable.experts_ms - 2.0 * step_b / hbm -
                  hit * (sp.pcie_transfer_ms(64 * kMiB, true, false) + kExpertPageableLaunchMs)) < 1e-9 &&
            pageable.experts_ms > cold.experts_ms,
        "a pageable group: copied whole with its launch in a step that hits it, then read from the device (" +
            ms(pageable.experts_ms) + ")");
  m.objects[size_t(e0)].prior_heat = 15.0;
  m.objects[size_t(e1)].prior_heat = 1.0;
  const DrafterReadPrice skewed = price();
  // A row touches an expert of the hot group with 4 x 15/16 / 64, of the cold one with 4 x 1/16 / 64: between them
  // the same 4 MiB; the cold group is hit as 64 experts of 1,024 alike are.
  const double cold_hit = hit_of(1024.0);
  check(std::fabs(skewed.experts_ms - 2.0 * step_b / hbm -
                  cold_hit * (sp.pcie_transfer_ms(64 * kMiB, true, false) + kExpertPageableLaunchMs)) < 1e-9 &&
            skewed.experts_ms < pageable.experts_ms,
        "the prior names the pageable group cold: it is hit, and copied, less (" + ms(skewed.experts_ms) + ")");

  m.steps.back().uses.resize(1);
  const DrafterReadPrice unread = price();
  check(unread.experts_ms == 0.0 && unread.own_experts, "experts no draft round reads: nothing, still their own");
}

void nothing_without_inputs() {
  const HardwareSpeeds sp = speeds();
  const Model x = make();
  const ExpertGroupShares shares(x.m, nullptr);
  check(price_decode_round({.estimate = estimate(), .shares = &shares, .speeds = &sp}, 1, 64) == 0.0 &&
            price(x.m, nullptr, {}, sp, 1, 64) == 0.0 &&
            price(x.m, nullptr, estimate(), HardwareSpeeds{}, 1, 64) == 0.0,
        "no manifest, estimate or valid speeds: nothing priced");
  const WalkPlan wp = resident(x);
  const double held = price(x.m, &wp, estimate(), sp, 2, 64);
  check(held > 0.0 && price(x.m, nullptr, estimate(), sp, 2, 64) == held, "no placement: every object on the device");
}

// Of a round with a drafter's steps, what each further draft step reads again.
void drafters_steps_of_a_round() {
  const HardwareSpeeds sp = speeds();
  Model x = make();
  const int part = add(&x.m, ObjectKind::drafter_weights, OwnerKind::model, 0, 64 * kMiB, 0);
  x.m.objects[size_t(part)].draft_step_bytes = 32 * kMiB;
  ResourceStep d;
  d.kind = StepKind::drafter_round;
  d.rows = 1;
  d.uses = {StepUse{part, 0, 64 * kMiB}};
  x.m.steps.push_back(d);
  const ExpertGroupShares shares(x.m, nullptr);
  const auto at = [&](const WalkPlan& wp, std::optional<double> steps) {
    return price_decode_round({.manifest = &x.m, .walk = &wp, .estimate = estimate(), .shares = &shares, .speeds = &sp,
                               .draft_steps = steps},
                              4, 64);
  };
  WalkPlan wp = resident(x);
  const double target = at(wp, std::nullopt), one = at(wp, 1.0), three = at(wp, 3.0);
  const double again = 2.0 * 32.0 * double(kMiB);  // two further steps read the part's 32 MiB
  check(at(wp, 0.5) == one && target < one && std::fabs(three - one - again / sp.gpu_hbm_bytes_per_ms) < 1e-9,
        "the first step beside the target's, each further one what it reads again (" + ms(target) + ", " + ms(one) +
            ", " + ms(three) + ")");
  wp.keep[size_t(part)] = Keep::host_read;
  check(std::fabs(at(wp, 3.0) - at(wp, 1.0) - again / DenseRates::of(sp).mapped_bytes_per_ms) < 1e-9,
        "over the link where the part is off the device");
}

void reads_by_where_they_are() {
  const HardwareSpeeds sp = speeds();
  const Model x = make();
  const auto at = [&](const WalkPlan& wp, int rows, const std::vector<int>* cached = nullptr) {
    const ExpertGroupShares shares(x.m, nullptr);
    return decode_round_reads({.manifest = &x.m, .walk = &wp, .estimate = estimate(), .shares = &shares, .speeds = &sp,
                               .cache_layers = cached},
                              rows, 64);
  };
  const auto near = [](double a, double b) { return std::fabs(a - b) < 1e-6 * std::max(a, b); };
  const WalkPlan res = resident(x);
  const double touch = interfaces::op_sizing::expert_touch(1.0, kExperts, kTopK, 4), group = double(kGroupBytes);
  const double kv = 64.0 * double(kKvPerToken), fixed = double(kDenseBytes) + 2.0 * 64.0 * double(kMiB) + kv;
  const double all = fixed + 2.0 * group * touch;
  const auto held = at(res, 4);
  check(held && near(held->device_bytes, all) && held->host_bytes == 0.0 && held->cpu_bytes == 0.0,
        "every weight and the K/V on the device: all of it read there (" + mib(all) + ")");
  check(at(res, 8)->device_bytes > held->device_bytes, "more rows read more experts");

  WalkPlan cold = res, cpu = res, dense = res, hosted = res;
  cold.keep[size_t(x.g1)] = Keep::host_read;
  to_cpu(&cpu, x.g1);
  dense.keep[size_t(x.dense)] = Keep::host_read;
  hosted.keep[size_t(x.kv)] = Keep::host_read;
  const auto in_place = at(cold, 4), on_cpu = at(cpu, 1);
  check(in_place && near(in_place->host_bytes, group * touch) && near(in_place->device_bytes, all - group * touch),
        "half the experts in host memory: half the experts' bytes over the link");
  check(on_cpu && near(on_cpu->cpu_bytes, group * kTopK / kExperts) && on_cpu->host_bytes == 0.0,
        "the forced CPU split fits, so none of its bytes cross the link");
  check(!at(cpu, 4), "more routes than the mailbox holds can leave cold experts on the GPU");
  Model few = x;
  few.m.objects[size_t(x.g1)].expert_count = 8;
  const ExpertGroupShares few_shares(few.m, nullptr);
  DecodeRoundModel small{.manifest = &few.m, .walk = &cpu, .estimate = estimate(), .shares = &few_shares,
                         .speeds = &sp};
  check(decode_round_reads(small, 4, 64).has_value(), "all eight CPU candidates fit despite repeated routes");
  check(!decode_round_reads(small, 32, 64), "a wide lookup can exceed the mailbox even with few CPU candidates");
  cpu.cold_splits.resize(kLayer + 1);
  cpu.cold_splits[kLayer].gpu_read_ns = 100;
  check(!at(cpu, 1), "an automatic split decides how many CPU jobs to publish after routing");
  const std::vector<int> cached = {kLayer}, other = {kLayer + 1};
  check(!at(cold, 4, &cached), "a cache's estimated misses cannot measure the GPU's host read rate");
  check(!at(res, 4, &cached), "a shared cache can evict experts that start on the device");
  const ExpertGroupShares shares(x.m, nullptr);
  check(!decode_round_reads({.manifest = &x.m, .walk = &res, .estimate = estimate(), .shares = &shares, .speeds = &sp,
                             .cache_misses = {{kLayer, 0.5}}},
                            4, 64),
        "a predicted miss share cannot stand in for measured reads");
  const auto unrelated = at(cold, 4, &other);
  check(unrelated && near(unrelated->host_bytes, in_place->host_bytes),
        "a cache on another layer leaves the measured reads alone");
  check(near(at(dense, 4)->host_bytes, double(kDenseBytes)) && near(at(hosted, 4)->host_bytes, kv),
        "dense weights and K/V in host memory are read from it");

  WalkPlan staged = cold, streamed = res;
  staged.host_tier.assign(x.m.objects.size(), int8_t(FLYX_RES_HOST_PAGEABLE));
  streamed.keep[size_t(x.dense)] = Keep::streamed;
  check(!at(staged, 4) && !at(streamed, 4), "none where experts are staged or a layer is streamed");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  skewed_experts_read_less();
  cold_experts_where_they_live();
  cache_layers_find_experts_on_the_device();
  dense_layers_where_they_run();
  kv_follows_the_step_work();
  drafter_reads_where_they_live();
  drafter_experts_apart();
  reads_by_where_they_are();
  nothing_without_inputs();
  drafters_steps_of_a_round();
  return flyx::test::finish("decode_round_cost_test");
}
