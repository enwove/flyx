// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::price_decode_round (core/plan/decode_round_cost.h): a decode round's price over a decode placement, the
// physics the planner's steady decode pricing uses.  Pure CPU, a synthetic manifest of one MoE layer (128 experts in
// two groups of 64, top-8) beside an embed and a head:
//   * routed experts by their share: a skewed router (measured heat, or the model's prior) reads fewer distinct
//     expert bytes in a round of several rows than a uniform one, and the round costs less; a single row reads top_k
//     experts' bytes either way;
//   * cold experts on the CPU (ObjectLocation::host_compute) cost what the CPU/GPU split adds past the hot GPU work:
//     more than every expert resident, less than the hot work plus the cold experts read serially on the CPU;
//     pinned host reads cost more than resident ones;
//   * a layer whose rounds bring in the experts they route to (an expert cache) reads them from the device where
//     neither heat nor a prior names them, else as the placement keeps them;
//   * dense layers whose MLP the CPU runs cost what the CPU takes for the round's rows (flat while its memory rate
//     bounds it, then a step up a row), streamed ones what their copies add past the round's other work;
//   * the K/V the round reads is the step work model's (a native indexer's sparse read flat past its selection while
//     a dense read grows); K/V read in place from host memory costs more;
//   * plan::price_drafter_reads: a drafter's weights by where they live (device, pinned in place, pageable copied),
//     a sparse codebook by what a round reads of it, the context step's parts apart; a drafter's own routed experts
//     (an expert layer only its draft round reads, an MTP's) by what one draft step, a MoE call of its own, touches of
//     them, apart from its parts, priced as a layer's groups (pinned ones in place, a pageable group copied whole);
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
using interfaces::ObjectLocation;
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
    const double touch = interfaces::op_sizing::expected_expert_touch_share(r, kTopK, kExperts);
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

std::string ms(double v) { return std::to_string(v) + " ms"; }
std::string mib(double v) { return std::to_string(v / double(kMiB)) + " MiB"; }

void skewed_experts_read_less() {
  const HardwareSpeeds sp = speeds();
  const Model uniform = make(), prior = make(95.0, 5.0);
  const WalkPlan wp = resident(uniform);
  DecodeRoundModel mu{&uniform.m, &wp, nullptr, estimate(), nullptr, &sp};
  DecodeRoundModel mp{&prior.m, &wp, nullptr, estimate(), nullptr, &sp};
  const DecodeRoundPrice u1 = price_decode_round(mu, 1, 64), p1 = price_decode_round(mp, 1, 64);
  check(u1.ok && std::fabs(u1.expert_bytes - kTopK * 8.0 * double(kMiB)) < 1.0 &&
            std::fabs(p1.expert_bytes - u1.expert_bytes) < 0.05 * u1.expert_bytes,
        "one row: top_k experts' bytes, uniform or skewed (" + mib(u1.expert_bytes) + ", " + mib(p1.expert_bytes) +
            ")");
  const DecodeRoundPrice u16 = price_decode_round(mu, 16, 64), p16 = price_decode_round(mp, 16, 64);
  check(p16.expert_bytes < 0.8 * u16.expert_bytes && p16.ms < u16.ms,
        "16 rows: the model's skewed prior reads fewer distinct expert bytes than uniform (" +
            mib(p16.expert_bytes) + " against " + mib(u16.expert_bytes) + "), the round cheaper (" + ms(p16.ms) +
            " against " + ms(u16.ms) + ")");
  ExpertHeatTable heat;
  std::vector<uint64_t> counts(kExperts, 1);
  for (int e = 0; e < 64; ++e) counts[size_t(e)] = 200;
  heat.observe_decode(kLayer, counts);
  DecodeRoundModel mh{&uniform.m, &wp, nullptr, estimate(), &heat, &sp};
  const DecodeRoundPrice h16 = price_decode_round(mh, 16, 64);
  check(heat.has_signal(kLayer) && h16.expert_bytes < 0.8 * u16.expert_bytes,
        "16 rows: measured heat takes the place of uniform (" + mib(h16.expert_bytes) + ")");
}

void cold_experts_where_they_live() {
  const HardwareSpeeds sp = speeds();
  const Model x = make();
  const WalkPlan res = resident(x);
  const DecodeRoundPrice all = price_decode_round({&x.m, &res, nullptr, estimate(), nullptr, &sp}, 4, 64);
  WalkPlan cold = res;
  cold.keep[size_t(x.g1)] = Keep::host_read;
  std::vector<ObjectLocation> cpu(x.m.objects.size(), ObjectLocation::resident);
  cpu[size_t(x.g1)] = ObjectLocation::host_compute;
  const DecodeRoundPrice on_cpu = price_decode_round({&x.m, &cold, &cpu, estimate(), nullptr, &sp}, 4, 64);
  const double serial = all.ms + on_cpu.cold_expert_bytes / sp.cpu_cold_bytes_per_ms;
  check(on_cpu.ok && on_cpu.cold_expert_bytes > 0 && on_cpu.ms > all.ms && on_cpu.ms < serial,
        "cold experts on the CPU: dearer than resident (" + ms(on_cpu.ms) + " against " + ms(all.ms) +
            "), cheaper than read serially beside the GPU's work (" + ms(serial) + ")");
  const DecodeRoundPrice pinned = price_decode_round({&x.m, &cold, nullptr, estimate(), nullptr, &sp}, 4, 64);
  check(pinned.ms > all.ms && pinned.cold_ms > 0, "cold experts read in place from pinned memory: dearer than resident (" +
                                                      ms(pinned.ms) + ")");
}

// A layer whose rounds bring in the experts they route to (an expert cache): with neither heat nor a prior, its cold
// experts priced as the device's; with either, as the placement keeps them.
void cache_layers_read_the_device() {
  const HardwareSpeeds sp = speeds();
  const Model x = make(), prior = make(95.0, 5.0);
  const WalkPlan res = resident(x);
  WalkPlan cold = res;
  cold.keep[size_t(x.g1)] = Keep::host_read;
  const std::vector<int> cached = {kLayer}, other = {kLayer + 1};
  const auto price = [&](const Model& m, const WalkPlan& wp, const ExpertHeatTable* heat, const std::vector<int>* c) {
    DecodeRoundModel model{&m.m, &wp, nullptr, estimate(), heat, &sp};
    model.cache_layers = c;
    return price_decode_round(model, 4, 64);
  };
  const DecodeRoundPrice all = price(x, res, nullptr, nullptr), pinned = price(x, cold, nullptr, nullptr);
  const DecodeRoundPrice served = price(x, cold, nullptr, &cached);
  check(served.ok && served.ms == all.ms && served.cold_expert_bytes == 0 && pinned.ms > served.ms,
        "uniform shares on a cached layer: its experts read from the device (" + ms(served.ms) + ", every expert "
            "resident " + ms(all.ms) + ", without the cache " + ms(pinned.ms) + ")");
  check(price(x, cold, nullptr, &other).ms == pinned.ms, "another layer's cache: priced as without it");
  ExpertHeatTable heat;
  heat.observe_decode(kLayer, std::vector<uint64_t>(kExperts, 50));
  const DecodeRoundPrice hot = price(x, cold, &heat, &cached);
  check(heat.has_signal(kLayer) && hot.ms == price(x, cold, &heat, nullptr).ms && hot.cold_expert_bytes > 0,
        "measured heat on a cached layer: priced as the placement keeps its experts (" + ms(hot.ms) + ")");
  const WalkPlan prior_res = resident(prior);
  WalkPlan prior_cold = prior_res;
  prior_cold.keep[size_t(prior.g1)] = Keep::host_read;
  check(price(prior, prior_cold, nullptr, &cached).ms == price(prior, prior_cold, nullptr, nullptr).ms,
        "the model's prior on a cached layer: priced as the placement keeps its experts");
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
  std::vector<ObjectLocation> locs(m.objects.size(), ObjectLocation::resident);
  const auto price = [&](int rows) {
    return price_decode_round({&m, &wp, &locs, work, nullptr, &sp, &fits}, rows, 64).ms;
  };
  const double res4 = price(4), res16 = price(16);
  for (int i = 0; i < 4; ++i) {
    wp.keep[size_t(ids[size_t(i)])] = Keep::host_read;
    locs[size_t(ids[size_t(i)])] = ObjectLocation::host_compute;
  }
  const double cpu1 = price(1), cpu4 = price(4), cpu8 = price(8), cpu16 = price(16);
  const double mlp = double(kMlpBytes) / sp.cpu_cold_bytes_per_ms;
  check(cpu4 - res4 > 3.5 * mlp && cpu4 - res4 < 6.0 * mlp,
        "four MLPs on the CPU: the round waits for each (" + ms(cpu4) + " against " + ms(res4) + ", " + ms(mlp) +
            " an MLP)");
  check(cpu4 - cpu1 < 0.1 * cpu1 && cpu16 - cpu8 > 4.0 * mlp && cpu16 - cpu8 > 4.0 * (cpu8 - cpu4) / 4.0,
        "flat in the rows while the CPU's memory bounds it, then a step up a row (" + ms(cpu1) + ", " + ms(cpu4) +
            ", " + ms(cpu8) + ", " + ms(cpu16) + " at 1, 4, 8, 16 rows)");
  for (int i = 0; i < 4; ++i) {
    wp.keep[size_t(ids[size_t(i)])] = Keep::streamed;
    locs[size_t(ids[size_t(i)])] = ObjectLocation::streamed;
  }
  const double st4 = price(4), st16 = price(16);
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
    auto price_fast = [&](const WalkPlan& p, const std::vector<ObjectLocation>& l, double extra_launch) {
      HardwareSpeeds s = fast;
      s.gpu_launch_overhead_ms += extra_launch;
      return price_decode_round({&m, &p, &l, work, nullptr, &s, &fits}, 4, 64).ms;
    };
    WalkPlan wp_res;
    wp_res.keep.assign(m.objects.size(), Keep::resident);
    std::vector<ObjectLocation> loc_res(m.objects.size(), ObjectLocation::resident);
    const double res_d = price_fast(wp_res, loc_res, delta) - price_fast(wp_res, loc_res, 0.0);

    const double st_d = price_fast(wp, locs, delta) - price_fast(wp, locs, 0.0);
    check(std::fabs((st_d - res_d) - 3.0 * 2.0 * delta) < 1e-9,
          "segmented launch cost: 4 streamed layers cut the round 3 times (" + ms(st_d - res_d) + ")");

    for (int i = 0; i < 4; ++i) {
      wp.keep[size_t(ids[size_t(i)])] = Keep::host_read;
      locs[size_t(ids[size_t(i)])] = ObjectLocation::host_compute;
    }
    const double cpu_d = price_fast(wp, locs, delta) - price_fast(wp, locs, 0.0);
    check(std::fabs((cpu_d - res_d) - 4.0 * 2.0 * delta) < 1e-9,
          "segmented launch cost: 4 MLPs on the CPU cut the round 4 times (" + ms(cpu_d - res_d) + ")");

    // When disable_own_graphs is set (planner lent graph_room.own to weights), launch overhead switches from
    // per-segment to per-step ungraphed launch cost (kLayers * delta) for both offloaded and all-resident layouts.
    WalkPlan wp_cpu_dis = wp;
    wp_cpu_dis.disable_own_graphs = true;
    const double cpu_dis_d = price_fast(wp_cpu_dis, locs, delta) - price_fast(wp_cpu_dis, locs, 0.0);
    check(std::fabs((cpu_dis_d - res_d) - double(kLayers) * delta) < 1e-9,
          "disable_own_graphs: CPU-MLP layout pays per-step ungraphed launch overhead (kLayers * delta)");

    WalkPlan wp_res_dis = wp_res;
    wp_res_dis.disable_own_graphs = true;
    const double res_dis_d = price_fast(wp_res_dis, loc_res, delta) - price_fast(wp_res_dis, loc_res, 0.0);
    check(std::fabs((res_dis_d - res_d) - double(kLayers) * delta) < 1e-9,
          "disable_own_graphs: all-resident layout still pays per-step ungraphed launch overhead (kLayers * delta)");
  }
}

void kv_follows_the_step_work() {
  const HardwareSpeeds sp = speeds();
  const Model x = make();
  const WalkPlan wp = resident(x);
  const DecodeRoundModel dense{&x.m, &wp, nullptr, estimate(), nullptr, &sp};
  const DecodeRoundModel native{&x.m, &wp, nullptr, estimate(2048), nullptr, &sp};
  const double d4 = price_decode_round(dense, 1, 4096).ms, d32 = price_decode_round(dense, 1, 32768).ms;
  const double n4 = price_decode_round(native, 1, 4096).ms, n32 = price_decode_round(native, 1, 32768).ms;
  check(d32 > d4 && std::fabs(n32 - n4) < 1e-9 && n32 < d32,
        "a native indexer's sparse K/V read: flat past its selection (" + ms(n4) + ", " + ms(n32) +
            "), a dense read grows (" + ms(d4) + ", " + ms(d32) + ")");
  WalkPlan host = wp;
  host.keep[size_t(x.kv)] = Keep::host_read;
  const DecodeRoundPrice hosted = price_decode_round({&x.m, &host, nullptr, estimate(), nullptr, &sp}, 1, 32768);
  check(hosted.ms > d32 && std::fabs(hosted.kv_read_bytes - 32768.0 * kKvPerToken) < 1.0,
        "K/V read in place from host memory: dearer (" + ms(hosted.ms) + " against " + ms(d32) + ")");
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
  const auto price = [&] { return price_drafter_reads({&m, &wp, nullptr, estimate(), nullptr, &sp}); };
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
  const double round_touch = interfaces::op_sizing::expected_expert_touch_share(kRoundRows, kOwnTopK, kOwnExperts);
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
  const auto price = [&] {
    DecodeRoundModel model{&m, &wp, nullptr, estimate(), nullptr, &sp};
    model.tree = node;
    return price_drafter_reads(model);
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
  const ColdMoeCost gc = sp.price_cold_moe_ms(1, 0.0, step_b, 0.0, 2.0, 0, false);
  check(std::fabs(cold.experts_ms - step_b / hbm - std::min(gc.gpu_mapped_ms, gc.gpu_gather_ms)) < 1e-9 &&
            cold.experts_ms > held.experts_ms && cold.draft_ms == held.draft_ms,
        "a group in pinned host memory: what a step touches of it read in place, as a layer's cold experts (" +
            ms(cold.experts_ms) + ")");

  wp.host_tier[size_t(e1)] = int8_t(FLYX_RES_HOST_PAGEABLE);
  const DrafterReadPrice pageable = price();
  const double hit = 1.0 - std::pow(0.5, double(kOwnTopK));
  check(std::fabs(pageable.experts_ms - 2.0 * step_b / hbm -
                  hit * (sp.pcie_transfer_ms(64 * kMiB, true, false) + kExpertPageableLaunchMs)) < 1e-9 &&
            pageable.experts_ms > cold.experts_ms,
        "a pageable group: copied whole with its launch in a step that hits it, then read from the device (" +
            ms(pageable.experts_ms) + ")");
  m.objects[size_t(e0)].prior_heat = 15.0;
  m.objects[size_t(e1)].prior_heat = 1.0;
  const DrafterReadPrice skewed = price();
  // A row touches an expert of the hot group with 4 x 15/16 / 64, of the cold one with 4 x 1/16 / 64: between them
  // the same 4 MiB; the cold group is hit by a step's four routes with 1 - (15/16)^4.
  const double cold_hit = 1.0 - std::pow(1.0 - 1.0 / 16.0, double(kOwnTopK));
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
  HardwareSpeeds none;
  const Model x = make();
  check(!price_decode_round({nullptr, nullptr, nullptr, estimate(), nullptr, &sp}, 1, 64).ok &&
            !price_decode_round({&x.m, nullptr, nullptr, {}, nullptr, &sp}, 1, 64).ok &&
            !price_decode_round({&x.m, nullptr, nullptr, estimate(), nullptr, &none}, 1, 64).ok,
        "no manifest, estimate or valid speeds: nothing priced");
  const DecodeRoundPrice no_walk = price_decode_round({&x.m, nullptr, nullptr, estimate(), nullptr, &sp}, 2, 64);
  const WalkPlan wp = resident(x);
  const DecodeRoundPrice res = price_decode_round({&x.m, &wp, nullptr, estimate(), nullptr, &sp}, 2, 64);
  check(no_walk.ok && no_walk.ms == res.ms, "no placement: every object on the device");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  skewed_experts_read_less();
  cold_experts_where_they_live();
  cache_layers_read_the_device();
  dense_layers_where_they_run();
  kv_follows_the_step_work();
  drafter_reads_where_they_live();
  drafter_experts_apart();
  nothing_without_inputs();
  return flyx::test::finish("decode_round_cost_test");
}
