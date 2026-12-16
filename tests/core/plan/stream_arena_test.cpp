// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Tests for the static streaming-arena memory planner (core/plan/stream_arena.{h,cpp}):
//   * lifetime extraction (pull_before_first, pull_for_next with pull_ahead, allocate, release, looped re-pulls);
//   * zero address overlap among simultaneously live lifetimes, 256-byte alignment, arena_bytes >= peak lower bound;
//   * coalescing of adjacent same-layer experts in ascending model order at group sizes 1, 8, and scattered subsets;
//   * negative validation checks;
//   * real Inkling-2-Mini-NVFP4.gguf suite (when argv[2] is passed): 32K ring-2 Mode A & Mode B, 32K sub-8192 floor,
//     and decode g=1 with scattered hot experts (CPU only).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/hand_plan.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "models/inkling2/manifest.h"
#include "models/inkling2/model_tree.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::Access;
using interfaces::ManifestGenOptions;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepGranularity;
using interfaces::StepKind;
using interfaces::TreePlacementRule;
using interfaces::TreePlacementSpec;
namespace inkling2 = flyx::models::inkling2;

namespace {

inkling2::Layout small_layout() {
  inkling2::Layout L;
  L.hidden = 64;
  L.vocab = 100;
  L.core_start = 2;
  L.core_end = 4;
  L.n_passes = 3;
  const int physical = 5;
  L.dense_bytes.assign(size_t(physical), 4096);
  L.expert_bytes.assign(size_t(physical), 16 * 8192);  // 16 experts x 8 KiB each
  L.embed_bytes = 16384;
  L.head_bytes = 16384;
  auto visit = [&](int layer, int pass, bool push, int window, int loop) {
    inkling2::VisitShape v;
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
    visit(2, pass, true, 8, pass > 0 ? 2 : 0);
    visit(3, pass, false, 0, pass > 0 ? 2 : 0);
  }
  visit(4, 0, true, 0, 0);
  return L;
}

plan::WalkPlan to_walk_plan(const interfaces::ResolvedTreePlacement& rp) {
  plan::WalkPlan wp;
  wp.pull_ahead = rp.pull_ahead;
  wp.hold_between_uses = rp.hold_between_uses;
  wp.keep.resize(rp.locations.size(), plan::Keep::streamed);
  for (size_t i = 0; i < rp.locations.size(); ++i) {
    switch (rp.locations[i]) {
      case ObjectLocation::resident: wp.keep[i] = plan::Keep::resident; break;
      case ObjectLocation::streamed: wp.keep[i] = plan::Keep::streamed; break;
      case ObjectLocation::lent: wp.keep[i] = plan::Keep::lent; break;
      case ObjectLocation::host_read:
      case ObjectLocation::host_compute: wp.keep[i] = plan::Keep::host_read; break;
    }
  }
  return wp;
}

void test_looped_lifetimes_and_alignment() {
  const auto spec = inkling2::spec_from_layout(small_layout());
  const ModuleNode tree = inkling2::build_inkling_model_tree(spec);

  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.order = ManifestOrder::layer_by_layer;
  req.rows = 1024;
  req.pass_rows = 1024;
  req.sub_rows = 1024;
  req.context = 1200;

  for (int g : {1, 8}) {
    ManifestGenOptions opt;
    opt.granularity = StepGranularity::layer_visit;
    opt.expert_group_size = g;
    const auto gen = inkling2::generate_manifest(tree, req, opt);
    const plan::WalkPlan wp = plan::floor_plan(gen.manifest);
    const plan::WalkResult wr = plan::walk(gen.manifest, wp);
    check(wr.valid, "synthetic walk valid for g=" + std::to_string(g));

    for (auto strat : {plan::StreamArenaStrategy::step_order_first_fit, plan::StreamArenaStrategy::largest_first}) {
      plan::StreamArenaOptions aopt;
      aopt.strategy = strat;
      const plan::StreamArenaPlan ap = plan::plan_stream_arena(gen.manifest, wp, wr, aopt);
      auto pricing = aopt;
      pricing.optimize_wb_overlap = false;
      const auto sized_plan = plan::plan_stream_arena(gen.manifest, wp, wr, pricing);
      const auto size = plan::measure_stream_arena(gen.manifest, wp, wr, pricing);
      check(size.valid == sized_plan.valid && size.arena_bytes == sized_plan.arena_bytes &&
                size.peak_streamed_bytes == sized_plan.peak_streamed_bytes &&
                size.peak_transient_bytes == sized_plan.peak_transient_bytes,
            "pricing and executable arena have identical capacity");
      std::string err;
      const bool valid = ap.valid && plan::validate_stream_arena(gen.manifest, wp, wr, ap, &err);
      check(valid,
            "validate_stream_arena passes for g=" + std::to_string(g) + " (" + err + ")");
      check(ap.arena_bytes >= ap.peak_streamed_bytes, "arena_bytes >= walk lower bound");

      // Physical layer L2 is inside the 3x loop: each of its expert objects must produce 3 separate lifetimes.
      std::map<int, int> l2_expert_lifetimes;
      for (const auto& lt : ap.lifetimes) {
        const auto& o = gen.manifest.objects[size_t(lt.object)];
        if (o.kind == ObjectKind::expert_group && o.owner.index == 2) ++l2_expert_lifetimes[lt.object];
      }
      const int expected_objs = 16 / g;
      bool all_three = int(l2_expert_lifetimes.size()) == expected_objs;
      for (const auto& [oid, cnt] : l2_expert_lifetimes) all_three = all_three && (cnt == 3);
      check(all_three, "looped L2 experts produce 3 independent lifetimes per pass at g=" + std::to_string(g));

      // All experts of a layer pulled in one step must coalesce into a single CoalescedCopy!
      int coalesced_expert_copies = 0;
      auto count_exp_copies = [&](const std::vector<plan::CoalescedCopy>& cs) {
        for (const auto& c : cs) {
          const auto& first_o = gen.manifest.objects[size_t(c.first_object)];
          if (first_o.kind == ObjectKind::expert_group) {
            check(c.object_count == expected_objs,
                  "all " + std::to_string(expected_objs) + " expert objects coalesce into 1 copy per layer visit");
            ++coalesced_expert_copies;
          }
        }
      };
      count_exp_copies(ap.pull_before_first_copies);
      for (const auto& cs : ap.step_pull_copies) count_exp_copies(cs);
      check(coalesced_expert_copies == 9, "9 visits -> exactly 9 coalesced expert copies at g=" + std::to_string(g));
    }
  }
}

void test_scattered_hot_coalescing_and_non_streamed_exclusion() {
  const auto spec = inkling2::spec_from_layout(small_layout());
  const ModuleNode tree = inkling2::build_inkling_model_tree(spec);

  ManifestRequest dec;
  dec.phase = ManifestPhase::decode;
  dec.round_rows = 1;
  dec.context = 1200;

  // Keep dense, KV, ShortConv, head, graph resident; embed host_read; experts {0, 5, 10, 15} resident, rest streamed.
  // Contiguous cold runs per layer: [1..4] (4), [6..9] (4), [11..14] (4) -> 3 coalesced copies per layer visit!
  TreePlacementSpec tp;
  tp.default_location = ObjectLocation::resident;
  TreePlacementRule cold_exp;
  cold_exp.object_kind = ObjectKind::expert_group;
  cold_exp.location = ObjectLocation::streamed;
  tp.rules.push_back(cold_exp);
  TreePlacementRule hot_exp;
  hot_exp.object_kind = ObjectKind::expert_group;
  hot_exp.experts = {0, 5, 10, 15};
  hot_exp.location = ObjectLocation::resident;
  tp.rules.push_back(hot_exp);
  TreePlacementRule emb_r;
  emb_r.object_kind = ObjectKind::embed_weights;
  emb_r.location = ObjectLocation::host_read;
  tp.rules.push_back(emb_r);

  ManifestGenOptions opt;
  opt.granularity = StepGranularity::layer_visit;
  opt.expert_group_size = 1;
  const auto gen = inkling2::generate_manifest(tree, dec, opt, &tp);
  const plan::WalkPlan wp = to_walk_plan(gen.placement);
  const plan::WalkResult wr = plan::walk(gen.manifest, wp);
  check(wr.valid, "scattered decode walk valid");

  const plan::StreamArenaPlan ap = plan::plan_stream_arena(gen.manifest, wp, wr);
  std::string err;
  check(ap.valid && plan::validate_stream_arena(gen.manifest, wp, wr, ap, &err),
        "scattered decode arena validates (" + err + ")");
  // 9 visits * 12 cold experts = 108 raw pulls, coalescing into 9 visits * 3 contiguous runs of 4 = 27 copies!
  check(ap.raw_pull_pieces == 9 * 12, "9 visits x 12 cold experts = 108 raw pull pieces");
  check(ap.coalesced_pull_copies == 9 * 3, "scattered cold runs [1-4],[6-9],[11-14] coalesce into 27 copies");

  // Confirm zero resident/host_read objects appear in arena lifetimes.
  bool only_streamed = true;
  for (const auto& lt : ap.lifetimes) {
    if (wp.keep[size_t(lt.object)] != plan::Keep::streamed) only_streamed = false;
  }
  check(only_streamed, "only Keep::streamed objects enter the streaming arena");
}

void test_pull_ahead_2_and_negative_validation() {
  // Hand-built 4-step manifest with pull_ahead = 2 and 3 streamed objects to test validator catches injected faults.
  ResourceManifest m;
  m.visits = 4;
  for (int i = 0; i < 4; ++i) {
    ResourceObject o;
    o.name = "L" + std::to_string(i) + " dense";
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, i};
    o.bytes = 1024 * uint64_t(i + 1);
    m.add_object(o);
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "step " + std::to_string(i);
    st.visit = i;
    st.physical_layer = i;
    st.rows = 16;
    st.uses.push_back({i, 0, o.bytes, Access::read, 0, 0, 0, 0});
    m.steps.push_back(st);
  }
  plan::WalkPlan wp = plan::floor_plan(m);
  wp.pull_ahead = 2;
  const plan::WalkResult wr = plan::walk(m, wp);
  check(wr.valid, "pull_ahead=2 walk valid");

  const plan::StreamArenaPlan ap = plan::plan_stream_arena(m, wp, wr);
  std::string err;
  check(ap.valid && plan::validate_stream_arena(m, wp, wr, ap, &err), "pull_ahead=2 arena validates (" + err + ")");

  // Fault 1: inject address overlap between two simultaneously live lifetimes (objects 0 and 1 both live at step 0).
  {
    plan::StreamArenaPlan bad = ap;
    bad.lifetimes[0].arena_offset = 0;
    bad.lifetimes[1].arena_offset = 0;
    check(!plan::validate_stream_arena(m, wp, wr, bad, &err), "validator catches overlapping live lifetimes");
  }
  // Fault 2: inject misaligned offset.
  {
    plan::StreamArenaPlan bad = ap;
    bad.lifetimes[0].arena_offset = 128;
    bad.pull_before_first_copies[0].arena_offset = 128;
    check(!plan::validate_stream_arena(m, wp, wr, bad, &err), "validator catches unaligned arena offset");
  }
  // Fault 3: arena_bytes below peak_streamed_bytes.
  {
    plan::StreamArenaPlan bad = ap;
    bad.arena_bytes = ap.peak_streamed_bytes - 256;
    check(!plan::validate_stream_arena(m, wp, wr, bad, &err), "validator catches arena_bytes < peak_streamed_bytes");
  }
}

void run_real_model_suite(const std::string& plans_dir, const std::string& model_path) {
  std::printf("\n================ REAL MODEL STREAMING ARENA SUITE: %s ================\n", model_path.c_str());
  ModelFile file;
  std::string err;
  check(file.open(model_path, &err), "open GGUF (" + err + ")");
  inkling2::InklingTreeSpec spec;
  check(inkling2::read_inkling_tree_spec(file, &spec, &err), "read_inkling_tree_spec (" + err + ")");
  const ModuleNode tree = inkling2::build_inkling_model_tree(spec);

  plan::HandPlan ring2;
  check(plan::load_hand_plan_file(plans_dir + "/inkling2-32k-ring2.json", &ring2, &err), "load ring2 plan");
  ManifestRequest base;
  base.context = 33280;
  const ManifestRequest ring_req = plan::hand_plan_request(ring2, base);

  plan::VmmCostModel vmm_model;
  vmm_model.granule_bytes = plan::kLegacyVmmGranuleBytes;
  vmm_model.map_ms_per_granule = 0.001;
  vmm_model.unmap_ms_per_granule = 0.064;
  vmm_model.access_ms_per_granule = 0.017;
  plan::WalkOptions wo;
  wo.vmm = vmm_model;

  auto run_case = [&](const char* label, const ResourceManifest& m, const plan::WalkPlan& wp) {
    const plan::WalkResult wr = plan::walk(m, wp, wo);
    check(wr.valid, std::string("walk valid: ") + label);

    for (auto strat : {plan::StreamArenaStrategy::step_order_first_fit, plan::StreamArenaStrategy::largest_first}) {
      plan::StreamArenaOptions opt;
      opt.strategy = strat;
      const plan::StreamArenaPlan ap = plan::plan_stream_arena(m, wp, wr, opt);
      std::string verr;
      check(ap.valid && plan::validate_stream_arena(m, wp, wr, ap, &verr),
            std::string("arena valid (") + label + "): " + verr);
      // Verify streamed + workspace VMM granule counts reconcile with walk() (0 streamed/workspace unmaps).
      bool has_lent = false;
      uint64_t res_g = 0;
      const uint64_t gran = plan::kLegacyVmmGranuleBytes;
      for (size_t i = 0; i < wp.keep.size(); ++i) {
        if (wp.keep[i] == plan::Keep::lent) has_lent = true;
        if (wp.keep[i] == plan::Keep::resident && m.objects[i].bytes > 0)
          res_g += (m.objects[i].bytes + gran - 1) / gran;
      }
      if (!has_lent) {
        const uint64_t arena_g = wr.stream_arena_bytes > 0 ? (wr.stream_arena_bytes + gran - 1) / gran : 0;
        check(ap.legacy_vmm_mapped_granules == ap.legacy_vmm_unmapped_granules &&
                  arena_g + res_g == wr.vmm_mapped_granules_total &&
                  wr.vmm_unmapped_granules_total == 0,
              std::string("unified transient-arena VMM granules reconcile with walk() (0 unmaps) on ") + label);
      }
      if (strat == plan::StreamArenaStrategy::largest_first) {
        const auto flat = plan::flatten_resource_plan(m, wr, ring_req, 0, nullptr, &wp, &ap);
        const uint64_t sim_peak = plan::simulate_flat_plan_held_peak(*flat.c_pass(), flat.is_decode, ~0u, gran);
        check(wr.held_peak_bytes == sim_peak,
              std::string("walk held_peak_bytes matches backend publish sim byte-for-byte on ") + label);
      }

      const double peak_mib = double(ap.peak_transient_bytes) / double(1ull << 20);
      const double arena_mib = double(ap.arena_bytes) / double(1ull << 20);
      const double held_mib = double(wr.held_peak_bytes) / double(1ull << 20);
      const double gap_mib = arena_mib - peak_mib;
      const double gap_pct = ap.peak_transient_bytes > 0 ? (100.0 * gap_mib / peak_mib) : 0.0;
      const char* sname = strat == plan::StreamArenaStrategy::step_order_first_fit ? "step_first_fit" : "largest_first ";
      std::printf("  %-44s | %s | trans=%8.2f MiB | arena=%8.2f MiB | waste=%+6.2f MiB (%4.2f%%) | "
                  "held=%8.2f MiB | copies=%5llu -> %4llu | vmm_gran=%5llu/%5llu\n",
                  label, sname, peak_mib, arena_mib, gap_mib, gap_pct, held_mib, (unsigned long long)ap.raw_pull_pieces,
                  (unsigned long long)ap.coalesced_pull_copies, (unsigned long long)ap.legacy_vmm_mapped_granules,
                  (unsigned long long)ap.legacy_vmm_unmapped_granules);
    }
  };

  // 1. 32K ring-2 Mode A (g=8, global moe_stage)
  {
    ManifestGenOptions opt;
    opt.granularity = StepGranularity::layer_visit;
    opt.expert_group_size = 8;
    opt.per_layer_moe_stage_dtype = false;
    const auto g = inkling2::generate_manifest(tree, ring_req, opt);
    plan::WalkPlan wp;
    check(plan::build_hand_plan_walk(ring2, g.manifest, &wp, &err), "ring2 Mode A g8");
    run_case("32K ring-2 Mode A (g=8)", g.manifest, wp);
  }
  // 1b. 32K ring-2 pageable (Mode A g=8): compare active-class mask before Class 5 (Classes 1-4) vs after (Classes 1-5)
  {
    plan::HandPlan ring2_pg;
    check(plan::load_hand_plan_file(plans_dir + "/inkling2-32k-ring2-pageable.json", &ring2_pg, &err),
          "load ring2 pageable plan");
    const ManifestRequest pg_req = plan::hand_plan_request(ring2_pg, base);
    ManifestGenOptions opt;
    opt.granularity = StepGranularity::layer_visit;
    opt.expert_group_size = 8;
    opt.per_layer_moe_stage_dtype = false;
    const auto g = inkling2::generate_manifest(tree, pg_req, opt);
    plan::WalkPlan wp;
    check(plan::build_hand_plan_walk(ring2_pg, g.manifest, &wp, &err), "ring2 pageable Mode A g8");
    run_case("32K ring-2 pageable Mode A (g=8)", g.manifest, wp);

    const uint32_t mask_c14 = (1u << uint32_t(ObjectKind::kv_exact)) | (1u << uint32_t(ObjectKind::recurrent_state)) |
                              (1u << uint32_t(ObjectKind::dense_weights)) | (1u << uint32_t(ObjectKind::expert_group)) |
                              (1u << uint32_t(ObjectKind::embed_weights)) | (1u << uint32_t(ObjectKind::head_weights)) |
                              plan::kWorkspaceClassBit;
    const uint32_t mask_c15 = mask_c14 | (1u << uint32_t(ObjectKind::row_result));
    auto dump_mask = [&](const char* tag, uint32_t mask) {
      plan::WalkOptions wmo = wo;
      wmo.stream_arena_kind_mask = mask;
      const plan::WalkResult wrm = plan::walk(g.manifest, wp, wmo);
      check(wrm.valid, std::string("ring2 pageable walk valid (") + tag + ")");
      const double mib = double(1ull << 20);
      std::printf("  %-44s | vram_peak=%8.2f MiB (s%d) | held_peak=%8.2f MiB (s%d) | arena=%8.2f MiB (waste %5.2f) | "
                  "pinned_peak=%8.2f MiB (s%d) | pageable=%8.2f MiB\n",
                  tag, double(wrm.peak_bytes) / mib, wrm.peak_step, double(wrm.held_peak_bytes) / mib,
                  wrm.held_peak_step, double(wrm.stream_arena_bytes) / mib,
                  double(wrm.arena_packing_waste_bytes) / mib, double(wrm.host_peak_bytes) / mib,
                  wrm.host_peak_step, double(wrm.pageable_bytes) / mib);
    };
    dump_mask("ring2-pageable [before: Classes 1-4 mask]", mask_c14);
    dump_mask("ring2-pageable [after:  Classes 1-5 mask]", mask_c15);
    dump_mask("ring2-pageable [unmasked full manifest]", ~0u);
  }
  // 2. 32K ring-2 Mode B (g=8 and g=1, default and hold_between_uses=1 on row_result)
  for (int eg : {8, 1}) {
    ManifestGenOptions opt;
    opt.granularity = StepGranularity::leaf;
    opt.expert_group_size = eg;
    opt.per_layer_moe_stage_dtype = false;
    const auto g = inkling2::generate_manifest(tree, ring_req, opt);
    plan::WalkPlan wp;
    check(plan::build_hand_plan_walk(ring2, g.manifest, &wp, &err), "ring2 Mode B g=" + std::to_string(eg));
    const std::string lbl = "32K ring-2 Mode B (g=" + std::to_string(eg) + ")";
    run_case(lbl.c_str(), g.manifest, wp);

    plan::WalkPlan wp_hold = wp;
    wp_hold.hold_between_uses.assign(g.manifest.objects.size(), 0);
    for (size_t i = 0; i < g.manifest.objects.size(); ++i)
      if (g.manifest.objects[i].kind == ObjectKind::row_result) wp_hold.hold_between_uses[i] = 1;
    const std::string lbl_h = "32K ring-2 Mode B (g=" + std::to_string(eg) + ", hold row_res)";
    run_case(lbl_h.c_str(), g.manifest, wp_hold);
  }
  // 3. 32K sub-8192 floor (Mode A g=8)
  {
    ManifestRequest sub8192 = ring_req;
    sub8192.sub_rows = 8192;
    ManifestGenOptions opt;
    opt.granularity = StepGranularity::layer_visit;
    opt.expert_group_size = 8;
    opt.per_layer_moe_stage_dtype = false;
    const auto g = inkling2::generate_manifest(tree, sub8192, opt);
    run_case("32K sub-8192 floor Mode A (g=8)", g.manifest, plan::floor_plan(g.manifest));
  }
  // 4. Decode g=1 with scattered hot experts (24 hot experts/layer at stride 5 resident; 104 cold experts/layer
  //    streamed into the arena, verifying coalescing of 4-expert contiguous cold runs; dense/KV/head resident)
  {
    ManifestRequest dec1;
    dec1.phase = ManifestPhase::decode;
    dec1.round_rows = 1;
    dec1.context = 33280;
    std::vector<int> hot_ids;
    for (int e = 0; e < 24; ++e) hot_ids.push_back(e * 5);

    TreePlacementSpec dp;
    dp.default_location = ObjectLocation::resident;
    TreePlacementRule cold_r;
    cold_r.object_kind = ObjectKind::expert_group;
    cold_r.location = ObjectLocation::streamed;
    dp.rules.push_back(cold_r);
    TreePlacementRule hot_r;
    hot_r.object_kind = ObjectKind::expert_group;
    hot_r.experts = hot_ids;
    hot_r.location = ObjectLocation::resident;
    dp.rules.push_back(hot_r);
    TreePlacementRule emb_r;
    emb_r.object_kind = ObjectKind::embed_weights;
    emb_r.location = ObjectLocation::host_read;
    dp.rules.push_back(emb_r);

    ManifestGenOptions opt;
    opt.granularity = StepGranularity::leaf;
    opt.expert_group_size = 1;
    const auto g = inkling2::generate_manifest(tree, dec1, opt, &dp);
    run_case("Decode g=1 scattered 24 hot (104 streamed)", g.manifest, to_walk_plan(g.placement));
  }
}

void test_contiguous_raw_split_and_kind_mask() {
  ResourceManifest m;
  auto add = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx, uint64_t bytes, bool persistent = false) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {ok, idx};
    o.bytes = bytes;
    o.persistent = persistent;
    return m.add_object(o);
  };
  const int kv = add("KV v0 K", ObjectKind::kv_exact, OwnerKind::visit, 0, 8192, true);
  const int w = add("L0 dense", ObjectKind::dense_weights, OwnerKind::layer, 0, 16384);
  ResourceStep s0;
  s0.name = "s0";
  // KV reads [0, 8192) and writes tail [4096, 8192): walk pulls [0, 4096) and allocates [4096, 8192).
  s0.uses = {{w, 0, 16384, Access::read, 0, 0, 0, 0}, {kv, 0, 8192, Access::read_write, 4096, 0, 0, 4096}};
  m.steps.push_back(s0);
  const auto wp = plan::floor_plan(m);
  const auto wr = plan::walk(m, wp);
  check(wr.valid && wr.pull_before_first.size() == 2 && wr.steps[0].allocate.size() == 1,
        "read-after-write KV splits into pull prefix + allocate tail");
  const auto ap = plan::plan_stream_arena(m, wp, wr);
  std::string verr;
  check(ap.valid && plan::validate_stream_arena(m, wp, wr, ap, &verr),
        "contiguous pull+allocate arena valid: " + verr);
  uint64_t kv_pull_off = UINT64_MAX, kv_alloc_off = UINT64_MAX;
  for (const auto& lt : ap.lifetimes) {
    if (lt.object == kv && lt.from_pull) kv_pull_off = lt.arena_offset;
    if (lt.object == kv && !lt.from_pull) kv_alloc_off = lt.arena_offset;
  }
  check(kv_pull_off != UINT64_MAX && kv_alloc_off == kv_pull_off + 4096,
        "read-after-write KV pull [0,4096) and allocate [4096,8192) sit strictly back-to-back in arena");

  // Mask to kv_exact only: dense_weights is excluded, arena shrinks from 24 KiB to 8 KiB.
  plan::StreamArenaOptions masked_opt;
  masked_opt.object_kind_mask = 1u << uint32_t(ObjectKind::kv_exact);
  const auto ap_kv = plan::plan_stream_arena(m, wp, wr, masked_opt);
  check(ap_kv.valid && plan::validate_stream_arena(m, wp, wr, ap_kv, &verr),
        "masked arena (kv_exact only) valid: " + verr);
  check(ap_kv.arena_bytes == 8192, "masked arena sizes strictly to active class (8192 B, not 24576 B)");
}

// B3 regression: walk() with WalkOptions::stream_arena_kind_mask must size the exact same arena as the flattened
// plan header built with that mask (so walk reports and hand-plan fit checks match the VRAM the backend maps).
void test_walk_masked_arena_parity() {
  ResourceManifest m;
  auto add = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx, uint64_t bytes, bool persistent = false) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {ok, idx};
    o.bytes = bytes;
    o.persistent = persistent;
    return m.add_object(o);
  };
  const int w0 = add("L0 dense", ObjectKind::dense_weights, OwnerKind::layer, 0, 16384);
  const int kv0 = add("KV v0 K", ObjectKind::kv_exact, OwnerKind::visit, 0, 8192, true);
  const int rr0 = add("Row bank 0", ObjectKind::row_result, OwnerKind::visit, 0, 65536);

  ResourceStep s0;
  s0.name = "L0";
  s0.kind = StepKind::layer;
  s0.visit = 0;
  s0.physical_layer = 0;
  s0.workspace_carry_bytes = 4096;
  s0.uses = {{w0, 0, 16384, Access::read, 0, 0, 0, 0},
             {kv0, 0, 8192, Access::write, 0, 0, 0, 0},
             {rr0, 0, 65536, Access::write, 0, 0, 0, 0}};
  m.steps.push_back(s0);

  const auto wp = plan::floor_plan(m);
  const auto wr_unmasked = plan::walk(m, wp);
  check(wr_unmasked.valid, "unmasked mixed-kind walk valid");
  check(wr_unmasked.stream_arena_bytes == 16384 + 8192 + 65536 + 4096,
        "unmasked unified transient arena sizes for dense + kv + row_result + workspace");

  // Restrictive mask matching backend classes 1-4 (excludes row_result; includes workspace).
  const uint32_t mask = (1u << uint32_t(ObjectKind::dense_weights)) | (1u << uint32_t(ObjectKind::kv_exact)) |
                        plan::kWorkspaceClassBit;
  plan::WalkOptions wopt;
  wopt.stream_arena_kind_mask = mask;
  const auto wr_masked = plan::walk(m, wp, wopt);
  check(wr_masked.valid, "masked mixed-kind walk valid");
  check(wr_masked.stream_arena_bytes == 16384 + 8192 + 4096,
        "masked walk excludes row_result and includes workspace in stream_arena_bytes");
  check(wr_masked.stream_arena_bytes < wr_unmasked.stream_arena_bytes,
        "masked walk stream_arena_bytes strictly smaller than unmasked");
  check(wr_masked.arena_peak_bytes == wr_masked.stream_arena_bytes,
        "masked walk arena_peak_bytes equals unified arena size (no double-counted workspace)");

  plan::StreamArenaOptions aopt;
  aopt.object_kind_mask = mask;
  const auto ap_masked = plan::plan_stream_arena(m, wp, wr_masked, aopt);
  std::string verr;
  check(ap_masked.valid && plan::validate_stream_arena(m, wp, wr_masked, ap_masked, &verr),
        "masked arena valid: " + verr);
  ManifestRequest req;
  req.rows = 8;
  req.pass_rows = 8;
  const auto flat = plan::flatten_resource_plan(m, wr_masked, req, 0, nullptr, &wp, &ap_masked);
  check(wr_masked.stream_arena_bytes == flat.header.stream_arena_bytes,
        "walk stream_arena_bytes equals flattened plan header stream_arena_bytes under restrictive mask");
  check(wr_masked.held_peak_bytes ==
            plan::simulate_flat_plan_held_peak(*flat.c_pass(), flat.is_decode, mask, plan::kLegacyVmmGranuleBytes),
        "walk held_peak_bytes equals backend publish sim under restrictive mask");
}

// B2: packing per-step workspace [s, s] into the same transient arena eliminates temporal slack when the streamed
// peak and the workspace peak occur on different steps.
void test_workspace_in_arena_reclaims_temporal_slack() {
  ResourceManifest m;
  auto add = [&](const char* name, int layer, uint64_t bytes) {
    ResourceObject o;
    o.name = name;
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, layer};
    o.bytes = bytes;
    return m.add_object(o);
  };
  const uint64_t KiB = 1024;
  // Steps 0..3: streamed peak is at step 0 (w0=200 + prefetch w1=200 = 400 KiB, ws=4 KiB), while workspace peak
  // is at step 2 (w2=20 + prefetch w3=20 = 40 KiB, ws=160 KiB). Separate arenas hold max(streamed)+ws_max =
  // 400 + 160 = 560 KiB; unified transient arena holds max_s(streamed_s + prefetch_s + ws_s) = 404 KiB.
  const int w0 = add("L0", 0, 200 * KiB);
  const int w1 = add("L1", 1, 200 * KiB);
  const int w2 = add("L2", 2, 20 * KiB);
  const int w3 = add("L3", 3, 20 * KiB);
  auto mk = [&](const char* name, int layer, int obj, uint64_t bytes, uint64_t ws) {
    ResourceStep st;
    st.name = name;
    st.kind = StepKind::layer;
    st.visit = layer;
    st.physical_layer = layer;
    st.workspace_carry_bytes = ws;
    st.uses = {{obj, 0, bytes, Access::read, 0, 0, 0, 0}};
    return st;
  };
  m.steps = {mk("s0", 0, w0, 200 * KiB, 4 * KiB), mk("s1", 1, w1, 200 * KiB, 4 * KiB),
             mk("s2", 2, w2, 20 * KiB, 160 * KiB), mk("s3", 3, w3, 20 * KiB, 4 * KiB)};
  const auto wp = plan::floor_plan(m);

  plan::WalkOptions wo_sep;
  wo_sep.include_workspace_in_arena = false;
  const auto wr_sep = plan::walk(m, wp, wo_sep);

  plan::WalkOptions wo_uni;
  wo_uni.include_workspace_in_arena = true;
  const auto wr_uni = plan::walk(m, wp, wo_uni);
  check(wr_sep.valid && wr_uni.valid, "temporal-slack walks valid");
  check(wr_uni.arena_peak_bytes < wr_sep.arena_peak_bytes,
        "unified transient arena strictly beats separate streaming-arena + workspace peak");
  check(wr_uni.arena_peak_bytes == wr_uni.stream_arena_bytes,
        "unified arena_peak_bytes equals stream_arena_bytes (all objects streamed + workspace inside arena)");
  const auto ap_uni = plan::plan_stream_arena(m, wp, wr_uni);
  std::string verr;
  check(ap_uni.valid && plan::validate_stream_arena(m, wp, wr_uni, ap_uni, &verr),
        "unified temporal-slack arena validates: " + verr);
  ManifestRequest req;
  req.rows = 16;
  req.pass_rows = 16;
  const auto flat = plan::flatten_resource_plan(m, wr_uni, req, 0, nullptr, &wp, &ap_uni);
  check(wr_uni.held_peak_bytes ==
            plan::simulate_flat_plan_held_peak(*flat.c_pass(), flat.is_decode, ~0u, plan::kLegacyVmmGranuleBytes),
        "unified temporal-slack held_peak_bytes matches backend publish sim byte-for-byte");
}

// Prefill Keep::lent row_result slices pack into the unified transient arena (zero per-step VMM map/unmap,
// walk held_peak_bytes matches backend publish sim byte-for-byte).
void test_lent_rows_packed_in_prefill_arena() {
  ResourceManifest m;
  const uint64_t MiB = 1ull << 20;
  auto add_obj = [&](const char* name, ObjectKind k, OwnerKind ok, int idx, uint64_t bytes) {
    ResourceObject o;
    o.name = name;
    o.kind = k;
    o.owner = {ok, idx};
    o.bytes = bytes;
    return m.add_object(o);
  };
  const int w0 = add_obj("L0", ObjectKind::dense_weights, OwnerKind::layer, 0, 4 * MiB);
  const int w1 = add_obj("L1", ObjectKind::dense_weights, OwnerKind::layer, 1, 4 * MiB);
  const int r0 = add_obj("row0", ObjectKind::row_result, OwnerKind::visit, 0, 12 * MiB);
  const int r1 = add_obj("row1", ObjectKind::row_result, OwnerKind::visit, 1, 12 * MiB);

  ResourceStep s0, s1, s2;
  s0.kind = StepKind::layer;
  s0.visit = 0;
  s0.physical_layer = 0;
  s0.workspace_carry_bytes = 2 * MiB;
  s0.uses = {{w0, 0, 4 * MiB, Access::read, 0, 0, 0, 0}, {r0, 0, 12 * MiB, Access::write, 12 * MiB, 0, 0, 0}};
  s1.kind = StepKind::layer;
  s1.visit = 1;
  s1.physical_layer = 1;
  s1.workspace_carry_bytes = 2 * MiB;
  s1.uses = {{w1, 0, 4 * MiB, Access::read, 0, 0, 0, 0},
             {r0, 0, 12 * MiB, Access::read, 0, 0, 0, 0},
             {r1, 0, 12 * MiB, Access::write, 12 * MiB, 0, 0, 0}};
  s2.kind = StepKind::head;
  s2.visit = -1;
  s2.physical_layer = -1;
  s2.uses = {{r1, 0, 12 * MiB, Access::read, 0, 0, 0, 0}};
  m.steps = {s0, s1, s2};

  plan::WalkPlan wp = plan::floor_plan(m);
  wp.keep[size_t(r0)] = plan::Keep::lent;
  wp.keep[size_t(r1)] = plan::Keep::lent;

  plan::VmmCostModel vm;
  vm.granule_bytes = 2 * MiB;
  vm.map_ms_per_granule = 0.05;
  vm.unmap_ms_per_granule = 0.05;
  vm.access_ms_per_granule = 0.01;

  plan::WalkOptions wo_sep;
  wo_sep.vmm = vm;
  wo_sep.include_workspace_in_arena = true;
  wo_sep.include_lent_in_arena = false;
  const auto wr_sep = plan::walk(m, wp, wo_sep);

  plan::WalkOptions wo_lent;
  wo_lent.vmm = vm;
  wo_lent.include_workspace_in_arena = true;
  wo_lent.include_lent_in_arena = true;
  const auto wr_lent = plan::walk(m, wp, wo_lent);
  check(wr_sep.valid && wr_lent.valid, "lent-in-arena walks valid");
  check(wr_sep.vmm_unmap_calls_total > 0, "unarena'd lent rows issue per-step unmaps");
  check(wr_lent.vmm_unmap_calls_total == 0, "arena-packed lent rows issue zero per-step unmaps");

  plan::StreamArenaOptions ao;
  ao.include_workspace = true;
  ao.include_lent = true;
  const auto ap = plan::plan_stream_arena(m, wp, wr_lent, ao);
  std::string verr;
  check(ap.valid && plan::validate_stream_arena(m, wp, wr_lent, ap, &verr),
        "lent-in-arena validates: " + verr);
  ManifestRequest req;
  req.rows = 16;
  req.pass_rows = 16;
  const auto flat = plan::flatten_resource_plan(m, wr_lent, req, 0, nullptr, &wp, &ap);
  check(wr_lent.held_peak_bytes ==
            plan::simulate_flat_plan_held_peak(*flat.c_pass(), flat.is_decode, ~0u, plan::kLegacyVmmGranuleBytes),
        "lent-in-arena held_peak_bytes matches backend publish sim byte-for-byte");
}

// Zero-growth write-back anti-overlap: when step s writes back a persistent object released at step s and step s+1
// has slack inside arena_bytes, step s+1's workspace is placed disjoint from step s's write-back range without
// increasing arena_bytes (eliminating compute_stream_ -> wb_done_ stalls across s -> s+1 boundaries).
void test_write_back_zero_growth_anti_overlap() {
  constexpr uint64_t MiB = 1ull << 20;
  ResourceManifest m;
  auto add_obj = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx, uint64_t bytes, bool persistent) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {ok, idx};
    o.bytes = bytes;
    o.persistent = persistent;
    return m.add_object(o);
  };
  const int w0 = add_obj("L0_w", ObjectKind::dense_weights, OwnerKind::layer, 0, 8 * MiB, false);
  const int w1 = add_obj("L1_w", ObjectKind::dense_weights, OwnerKind::layer, 1, 8 * MiB, false);
  const int w2 = add_obj("L2_w", ObjectKind::dense_weights, OwnerKind::layer, 2, 24 * MiB, false);
  const int kv0 = add_obj("v0_k", ObjectKind::kv_exact, OwnerKind::visit, 0, 4 * MiB, true);

  ResourceStep s0, s1, s2;
  s0.kind = StepKind::layer;
  s0.visit = 0;
  s0.physical_layer = 0;
  s0.workspace_carry_bytes = 16 * MiB;
  s0.uses = {{w0, 0, 8 * MiB, Access::read, 0, 0, 0, 0}, {kv0, 0, 4 * MiB, Access::write, 4 * MiB, 0, 0, 0}};

  s1.kind = StepKind::layer;
  s1.visit = 1;
  s1.physical_layer = 1;
  s1.workspace_carry_bytes = 16 * MiB;
  s1.uses = {{w1, 0, 8 * MiB, Access::read, 0, 0, 0, 0}};

  // Peak step s2 sets arena_bytes = 24 (w2) + 24 (ws2) = 48 MiB, leaving plenty of slack at s1 (ws1=16, w1=8, w2=24
  // prefetch = 48? Use ws2=24 and w2=20 => peak 44 MiB at s2, while s1 has ws1=16 + w1=8 + kv0_wb=4 = 28 MiB).
  s2.kind = StepKind::layer;
  s2.visit = 2;
  s2.physical_layer = 2;
  s2.workspace_carry_bytes = 28 * MiB;
  s2.uses = {{w2, 0, 24 * MiB, Access::read, 0, 0, 0, 0}};
  m.steps = {s0, s1, s2};

  plan::WalkPlan wp = plan::floor_plan(m);
  wp.pull_ahead = 1;
  plan::WalkOptions wo;
  wo.include_workspace_in_arena = true;
  const auto wr = plan::walk(m, wp, wo);
  check(wr.valid, "wb anti-overlap walk valid");

  plan::StreamArenaOptions ao;
  ao.include_workspace = true;
  const auto ap = plan::plan_stream_arena(m, wp, wr, ao);
  std::string verr;
  check(ap.valid && plan::validate_stream_arena(m, wp, wr, ap, &verr), "wb anti-overlap validates: " + verr);
  // Peak transient bytes occur at s2 (24 + 28 = 52 MiB); arena_bytes must NOT exceed 52 MiB.
  check(ap.arena_bytes == ap.peak_transient_bytes, "wb anti-overlap adds zero bytes to arena_bytes");

  // Locate kv0's arena range at step 0 and verify step 1's workspace is completely disjoint from it.
  uint64_t kv0_lo = ~uint64_t(0), kv0_hi = 0;
  for (const auto& lt : ap.lifetimes) {
    if (lt.object == kv0 && lt.release_step == 0) {
      kv0_lo = lt.arena_offset;
      kv0_hi = lt.arena_offset + lt.bytes;
    }
  }
  check(kv0_lo != ~uint64_t(0), "kv0 lifetime found");
  const uint64_t ws1_lo = ap.step_workspace_offsets[1];
  const uint64_t ws1_hi = ws1_lo + wr.steps[1].workspace_bytes;
  check(!(kv0_lo < ws1_hi && ws1_lo < kv0_hi),
        "step 1 workspace placed disjoint from step 0 write-back kv0 inside unchanged arena_bytes");
}

// Verify G=1 per-expert objects split non-contiguously across pinned (host_pageable=0) and pageable (host_pageable=1)
// slabs coalesce into at most 2 CoalescedCopy runs per layer (one per host slab tier), preserving full PCIe DMA burst
// lengths even with arbitrary hot/cold expert rankings.
void test_g1_noncontiguous_tier_coalescing() {
  constexpr uint64_t MiB = 1ull << 20;
  ResourceManifest m;
  ResourceStep s0;
  s0.kind = StepKind::layer;
  s0.visit = 0;
  s0.physical_layer = 0;
  for (int e = 0; e < 16; ++e) {
    ResourceObject o;
    o.name = "L0_exp_" + std::to_string(e);
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, 0};
    o.part = e;
    o.expert_first = e;
    o.expert_count = 1;
    o.bytes = 4 * MiB;
    const int oid = m.add_object(std::move(o));
    s0.uses.push_back({oid, 0, 4 * MiB, Access::read, 0, 0, 0, 0});
  }
  m.steps.push_back(std::move(s0));

  plan::WalkPlan wp = plan::floor_plan(m);
  wp.host_pageable.assign(m.objects.size(), 0);
  // Alternating even=pinned(0), odd=pageable(1): 16 interleaved experts across 2 host slabs.
  for (size_t i = 0; i < m.objects.size(); ++i) {
    wp.host_pageable[i] = (i % 2 == 1) ? 1 : 0;
  }
  const auto wr = plan::walk(m, wp);
  check(wr.valid, "G=1 interleaved pinned/pageable walk valid");
  const auto ap = plan::plan_stream_arena(m, wp, wr);
  std::string verr;
  check(ap.valid && plan::validate_stream_arena(m, wp, wr, ap, &verr),
        "G=1 interleaved pinned/pageable arena valid: " + verr);
  check(ap.pull_before_first_copies.size() == 2 && ap.coalesced_pull_copies == 2,
        "16 interleaved G=1 experts coalesce into exactly 2 DMA runs (1 pinned + 1 pageable)");
  if (ap.pull_before_first_copies.size() == 2) {
    check(ap.pull_before_first_copies[0].object_count == 8 && ap.pull_before_first_copies[1].object_count == 8,
          "each tier run coalesces all 8 back-to-back experts in its slab");
  }
}

void test_zero_growth_in_place_promotion_and_clobbers() {
  // 4 sequential layers (2 MiB each) + head (2 MiB): decode layout packs head(0) < L3(2M) < L2(4M) < L1(6M) < L0(8M).
  // Prefill streams all 5 with pull_ahead=1 -> minimum arena is 4 MiB ([0, 4 MiB)).
  // Zero-growth promotion must pin head at offset 0 and L3 at offset 2 MiB WITHOUT growing arena past 4 MiB, and
  // flatten_resource_plan must emit clobbers[] for [0, 4 MiB) and FLYX_RES_PIECE_PROMOTE on head & L3!
  const uint64_t MiB = 1ull << 20;
  ResourceManifest m;
  auto add = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {ok, idx};
    o.bytes = 2 * MiB;
    return m.add_object(std::move(o));
  };
  const int l0 = add("L0", ObjectKind::dense_weights, OwnerKind::layer, 0);
  const int l1 = add("L1", ObjectKind::dense_weights, OwnerKind::layer, 1);
  const int l2 = add("L2", ObjectKind::dense_weights, OwnerKind::layer, 2);
  const int l3 = add("L3", ObjectKind::dense_weights, OwnerKind::layer, 3);
  const int hd = add("head", ObjectKind::head_weights, OwnerKind::model, 0);
  const int seq[5] = {l0, l1, l2, l3, hd};
  for (int i = 0; i < 5; ++i) {
    ResourceStep s;
    s.kind = i < 4 ? StepKind::layer : StepKind::head;
    s.name = "s" + std::to_string(i);
    s.visit = i;
    s.physical_layer = i < 4 ? i : -1;
    s.uses.push_back({seq[i], 0, 2 * MiB, Access::read, 0, 0, 0, 0});
    m.steps.push_back(std::move(s));
  }

  plan::PoolLayoutRequest dreq;
  dreq.objects = {l0, l1, l2, l3, hd};
  plan::PoolLayout dec = plan::build_pool_layout(m, dreq);
  plan::tag_dual_copy(dec, 2 * MiB);  // head at [0, 2M) is dual-copy (DROP); L3 at [2M, 4M) is single-copy (EVICT)
  check(dec.valid && dec.find(hd)->offset == 0 && dec.find(l3)->offset == 2 * MiB,
        "decode layout places head at 0 and L3 at 2 MiB");

  plan::WalkPlan wp = plan::floor_plan(m);
  wp.pull_ahead = 1;
  const auto wr = plan::walk(m, wp);
  check(wr.valid, "promotion walk valid");

  plan::StreamArenaOptions opt_base;
  const auto ap_base = plan::plan_stream_arena(m, wp, wr, opt_base);
  plan::StreamArenaOptions opt_prom;
  opt_prom.decode_layout = &dec;
  const auto ap_prom = plan::plan_stream_arena(m, wp, wr, opt_prom);
  std::string verr;
  check(ap_prom.valid && plan::validate_stream_arena(m, wp, wr, ap_prom, &verr),
        "zero-growth promoted arena valid: " + verr);
  check(ap_prom.arena_bytes == ap_base.arena_bytes && ap_prom.arena_bytes == 4 * MiB,
        "promotion grows arena by zero bytes (stays 4 MiB)");

  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.rows = req.pass_rows = 16;
  const auto flat = plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp, &ap_prom, nullptr, &dec,
                                                /*emit_promotions=*/true);
  int prom_head = 0, prom_l3 = 0;
  for (const auto& fp : flat.pieces) {
    if ((fp.flags & FLYX_RES_PIECE_PROMOTE) != 0u) {
      if (fp.object == hd && fp.arena_offset == 0) ++prom_head;
      if (fp.object == l3 && fp.arena_offset == 2 * MiB) ++prom_l3;
    }
  }
  check(prom_head == 1 && prom_l3 == 1,
        "head (0 MiB) and L3 (2 MiB) both land at decode offsets and carry FLYX_RES_PIECE_PROMOTE");
  check(flat.clobbers.size() == 2, "exactly the two decode slots inside [0, 4 MiB) appear in clobbers[]");
  if (flat.clobbers.size() == 2) {
    check(flat.clobbers[0].object == hd && flat.clobbers[0].action == FLYX_RES_CLOBBER_DROP &&
              flat.clobbers[1].object == l3 && flat.clobbers[1].action == FLYX_RES_CLOBBER_EVICT,
          "head is clobbered as DROP (dual-copy) and L3 as EVICT (single-copy); L2..L0 survive untouched");
  }
}

// The planner packs promoted (pinned) blocks by the union of their address ranges: it merges touching and
// overlapping ranges before its first fit.  A replica of that first fit (stream_arena.cpp,
// lowest_free_aligned_offset) shows the merge never moves a placement, whatever the alignment.
using Interval = std::pair<uint64_t, uint64_t>;

uint64_t first_fit(std::vector<Interval> occupied, uint64_t size, uint64_t align) {
  if (size == 0 || occupied.empty()) return 0;
  std::sort(occupied.begin(), occupied.end());
  uint64_t candidate = 0;
  for (const auto& [begin, end] : occupied) {
    if (candidate + size <= begin) return candidate;
    if (end > candidate) candidate = (end + align - 1) / align * align;
  }
  return candidate;
}

std::vector<Interval> merge_touching(std::vector<Interval> v) {
  std::sort(v.begin(), v.end());
  std::vector<Interval> out;
  for (const Interval& iv : v) {
    if (!out.empty() && iv.first <= out.back().second) {
      out.back().second = std::max(out.back().second, iv.second);
    } else {
      out.push_back(iv);
    }
  }
  return out;
}

void test_merged_touching_intervals_first_fit() {
  check(first_fit({{0, 100}, {100, 200}}, 64, 256) == 256 && first_fit({{0, 200}}, 64, 256) == 256,
        "touching [0,100)+[100,200) and merged [0,200) both place a 64 B block at 256");
  check(first_fit({{0, 100}, {100, 300}}, 64, 256) == 512 && first_fit({{0, 300}}, 64, 256) == 512,
        "touching [0,100)+[100,300) and merged [0,300) both place a 64 B block at 512");
  uint64_t state = 0x5EEDull;
  auto next = [&](uint64_t n) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (state >> 33) % n;
  };
  const uint64_t aligns[] = {1, 2, 8, 64, 256, 1024, 4096};
  int mismatches = 0;
  for (int trial = 0; trial < 20000; ++trial) {
    std::vector<Interval> pinned, others;
    uint64_t cursor = next(2048);
    const int n_pinned = 1 + int(next(10));
    for (int i = 0; i < n_pinned; ++i) {
      // Mostly back-to-back runs (decode slots touch), sometimes overlapping or apart.
      const uint64_t kind = next(4);
      const uint64_t begin = kind == 0 ? cursor + next(700) : kind == 1 && cursor > 50 ? cursor - next(50) : cursor;
      const uint64_t end = begin + 1 + next(900);
      pinned.push_back({begin, end});
      cursor = end;
    }
    const int n_others = int(next(8));
    for (int i = 0; i < n_others; ++i) {
      const uint64_t begin = next(8192);
      others.push_back({begin, begin + 1 + next(1200)});
    }
    const uint64_t size = 1 + next(2000);
    const uint64_t align = aligns[next(7)];
    std::vector<Interval> raw = pinned, merged = merge_touching(pinned);
    raw.insert(raw.end(), others.begin(), others.end());
    merged.insert(merged.end(), others.begin(), others.end());
    if (first_fit(raw, size, align) != first_fit(merged, size, align)) ++mismatches;
  }
  check(mismatches == 0, "merged pinned ranges place every block where the separate ranges do (20000 random sets)");
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Lifetimes a plan put at their decode slot (promoted in place): whole pulls at the object's last release.
int count_at_decode_slot(const ResourceManifest& m, const plan::StreamArenaPlan& ap, const plan::PoolLayout& dec) {
  std::vector<int> last_release(m.objects.size(), -1);
  for (const auto& lt : ap.lifetimes) {
    last_release[size_t(lt.object)] = std::max(last_release[size_t(lt.object)], lt.release_step);
  }
  int n = 0;
  for (const auto& lt : ap.lifetimes) {
    const plan::PoolSlotLayout* slot = dec.find(lt.object);
    if (slot != nullptr && lt.from_pull && lt.piece_offset == 0 && lt.bytes == slot->bytes &&
        lt.release_step == last_release[size_t(lt.object)] && lt.arena_offset == slot->offset) {
      ++n;
    }
  }
  return n;
}

// A prefill of a 40-layer x 256-expert MoE (10,240 expert objects, every layer's experts streamed and coalesced, KV
// written back) whose first step's workspace makes the arena large enough that about 2,800 late-layer experts' decode
// slots fall inside it: the size of the in-place promotion search on real 10K-expert models.
struct MoeScaleCase {
  ResourceManifest m;
  plan::WalkPlan wp;
  plan::WalkResult wr;
  plan::PoolLayout dec;
};

MoeScaleCase build_moe_scale_case(int steps_per_layer, int edge_steps) {
  constexpr int kLayers = 40;
  constexpr int kExperts = 256;
  constexpr uint64_t KiB = 1024, MiB = 1ull << 20;
  MoeScaleCase c;
  ResourceManifest& m = c.m;
  auto add = [&](std::string name, ObjectKind kind, OwnerKind ok, int idx, uint64_t bytes, int expert) {
    ResourceObject o;
    o.name = std::move(name);
    o.kind = kind;
    o.owner = {ok, idx};
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact;
    if (kind == ObjectKind::expert_group) {
      o.part = expert;
      o.expert_first = uint32_t(expert);
      o.expert_count = 1;
    }
    return m.add_object(std::move(o));
  };
  const int embed = add("embed", ObjectKind::embed_weights, OwnerKind::model, 0, 8 * MiB, 0);
  const int head = add("head", ObjectKind::head_weights, OwnerKind::model, 0, 4 * MiB, 0);
  std::vector<int> dense, kv;
  std::vector<std::vector<int>> experts(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    dense.push_back(add("L" + std::to_string(l) + " dense", ObjectKind::dense_weights, OwnerKind::layer, l,
                        MiB + uint64_t(l) * 4 * KiB, 0));
    kv.push_back(add("KV v" + std::to_string(l), ObjectKind::kv_exact, OwnerKind::visit, l, 256 * KiB, 0));
    for (int e = 0; e < kExperts; ++e) {
      experts[size_t(l)].push_back(add("L" + std::to_string(l) + " e" + std::to_string(e), ObjectKind::expert_group,
                                       OwnerKind::layer, l, 48 * KiB, e));
    }
  }
  auto step = [&](StepKind kind, int layer, uint64_t workspace) {
    ResourceStep s;
    s.kind = kind;
    s.name = "s" + std::to_string(m.steps.size());
    s.visit = layer;
    s.physical_layer = layer;
    s.rows = 4096;
    s.workspace_carry_bytes = workspace;
    return s;
  };
  auto read = [&](int obj) { return interfaces::StepUse{obj, 0, m.objects[size_t(obj)].bytes, Access::read, 0, 0, 0, 0}; };
  for (int i = 0; i < edge_steps; ++i) {
    ResourceStep s = step(StepKind::embed, -1, i == 0 ? 140 * MiB : 2 * MiB);
    s.uses.push_back(read(embed));
    m.steps.push_back(std::move(s));
  }
  for (int l = 0; l < kLayers; ++l) {
    ResourceStep attn = step(StepKind::layer, l, 2 * MiB);
    attn.uses.push_back(read(dense[size_t(l)]));
    attn.uses.push_back({kv[size_t(l)], 0, 256 * KiB, Access::read_write, 256 * KiB, 0, 0, 0});
    m.steps.push_back(std::move(attn));
    ResourceStep moe = step(StepKind::layer, l, 3 * MiB);
    for (int oid : experts[size_t(l)]) moe.uses.push_back(read(oid));
    m.steps.push_back(std::move(moe));
    for (int x = 2; x < steps_per_layer; ++x) {
      ResourceStep extra = step(StepKind::layer, l, MiB);
      extra.uses.push_back(read(dense[size_t(l)]));
      m.steps.push_back(std::move(extra));
    }
  }
  for (int i = 0; i < edge_steps; ++i) {
    ResourceStep s = step(StepKind::head, -1, 2 * MiB);
    s.uses.push_back(read(head));
    m.steps.push_back(std::move(s));
  }
  c.wp = plan::floor_plan(m);
  c.wr = plan::walk(m, c.wp);
  plan::PoolLayoutRequest dreq;
  for (const ResourceObject& o : m.objects) {
    if (o.kind != ObjectKind::kv_exact) dreq.objects.push_back(o.id);
  }
  c.dec = plan::build_pool_layout(m, dreq);
  return c;
}

// The most promotions the arena's bytes allow: candidates in the planner's order (latest first live step first, then
// lowest slot, then lifetime id), each holding its bytes from its release through the last step, until some step
// holds more than the arena.  No packing promotes more.
int promotion_volume_limit(const MoeScaleCase& c, const plan::StreamArenaPlan& base, uint64_t align) {
  const int n_steps = int(c.wr.steps.size());
  std::vector<uint64_t> live(size_t(n_steps), 0);
  std::vector<int> last_release(c.m.objects.size(), -1);
  for (const auto& lt : base.lifetimes) {
    for (int s = lt.first_live_step; s <= lt.release_step; ++s) live[size_t(s)] += lt.bytes;
    last_release[size_t(lt.object)] = std::max(last_release[size_t(lt.object)], lt.release_step);
  }
  for (int s = 0; s < n_steps; ++s) live[size_t(s)] += c.wr.steps[size_t(s)].workspace_bytes;
  struct Candidate {
    int first_live_step, release_step, lid;
    uint64_t offset, bytes;
  };
  std::vector<Candidate> cands;
  for (const auto& lt : base.lifetimes) {
    const plan::PoolSlotLayout* slot = c.dec.find(lt.object);
    if (slot != nullptr && lt.from_pull && lt.piece_offset == 0 && lt.bytes == slot->bytes &&
        lt.release_step == last_release[size_t(lt.object)] && slot->offset % align == 0 &&
        slot->offset + slot->bytes <= base.arena_bytes) {
      cands.push_back({lt.first_live_step, lt.release_step, lt.id, slot->offset, lt.bytes});
    }
  }
  std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
    if (a.first_live_step != b.first_live_step) return a.first_live_step > b.first_live_step;
    if (a.offset != b.offset) return a.offset < b.offset;
    return a.lid < b.lid;
  });
  for (size_t i = 0; i < cands.size(); ++i) {
    for (int s = cands[i].release_step + 1; s < n_steps; ++s) {
      live[size_t(s)] += cands[i].bytes;
      if (live[size_t(s)] > base.arena_bytes) return int(i);
    }
  }
  return int(cands.size());
}

void test_promotion_at_moe_scale() {
  struct Shape {
    int steps_per_layer, edge_steps, steps;
  };
  for (const Shape shape : {Shape{2, 2, 84}, Shape{4, 3, 166}}) {
    const MoeScaleCase c = build_moe_scale_case(shape.steps_per_layer, shape.edge_steps);
    const std::string tag = std::to_string(shape.steps) + " steps";
    check(int(c.m.steps.size()) == shape.steps && c.wr.valid && c.dec.valid, "MoE-scale case builds (" + tag + ")");
    for (const uint64_t align : {uint64_t(256), uint64_t(4096)}) {
      for (const bool wb : {true, false}) {
        plan::StreamArenaOptions base;  // as PlanAllocator::prepare plans a prefill
        base.alignment_bytes = align;
        base.optimize_wb_overlap = wb;
        base.compute_legacy_vmm = false;
        plan::StreamArenaOptions prom = base;
        prom.decode_layout = &c.dec;
        const plan::StreamArenaPlan ap_base = plan::plan_stream_arena(c.m, c.wp, c.wr, base);
        double best_ms = 1e30;
        plan::StreamArenaPlan ap;
        for (int rep = 0; rep < 3; ++rep) {
          const auto t0 = std::chrono::steady_clock::now();
          ap = plan::plan_stream_arena(c.m, c.wp, c.wr, prom);
          best_ms = std::min(best_ms, ms_since(t0));
        }
        const auto tv = std::chrono::steady_clock::now();
        std::string verr;
        const bool valid = ap.valid && plan::validate_stream_arena(c.m, c.wp, c.wr, ap, &verr);
        const double validate_ms = ms_since(tv);
        const std::string label = tag + ", align " + std::to_string(align) + (wb ? ", wb on" : ", wb off");
        check(valid, "MoE-scale promoted arena validates (" + label + "): " + verr);
        check(ap.arena_bytes == ap_base.arena_bytes, "MoE-scale promotion grows the arena by zero bytes (" + label + ")");
        int candidates = 0;
        for (const auto& slot : c.dec.slots) {
          if (slot.offset + slot.bytes <= ap_base.arena_bytes &&
              c.m.objects[size_t(slot.object_id)].kind == ObjectKind::expert_group) {
            ++candidates;
          }
        }
        const int promoted = count_at_decode_slot(c.m, ap, c.dec);
        const int limit = promotion_volume_limit(c, ap_base, align);
        std::printf("  MoE scale %-28s | arena=%8.2f MiB | expert slots in arena=%5d | promoted=%5d (bytes allow "
                    "%5d) | plan=%6.2f ms | validate=%5.2f ms\n",
                    label.c_str(), double(ap.arena_bytes) / double(1ull << 20), candidates, promoted, limit, best_ms,
                    validate_ms);
        check(candidates > 2000 && promoted > 2000 && promoted <= limit,
              "MoE-scale case promotes in place, within what the arena's bytes allow (" + label + ")");
        // Unless keeping write-backs apart costs a few pins on two steps a layer, the search reaches that limit.
        if (shape.steps == 166 || !wb) {
          check(promoted == limit, "MoE-scale promotion reaches the arena's byte limit (" + label + ")");
        }
      }
    }
  }
}

// Promotion edge cases on hand-made decode layouts (slot offsets chosen to force each outcome).
struct EdgeCase {
  ResourceManifest m;
  plan::WalkPlan wp;
  plan::WalkResult wr;
};

constexpr uint64_t kMiB = 1ull << 20;

int add_dense(ResourceManifest& m, const char* name, int layer, uint64_t bytes) {
  ResourceObject o;
  o.name = name;
  o.kind = ObjectKind::dense_weights;
  o.owner = {OwnerKind::layer, layer};
  o.bytes = bytes;
  return m.add_object(std::move(o));
}

void add_step(ResourceManifest& m, const std::vector<int>& objects) {
  ResourceStep s;
  s.kind = StepKind::layer;
  s.name = "s" + std::to_string(m.steps.size());
  s.visit = int(m.steps.size());
  s.physical_layer = int(m.steps.size());
  s.rows = 16;
  for (int obj : objects) s.uses.push_back({obj, 0, m.objects[size_t(obj)].bytes, Access::read, 0, 0, 0, 0});
  m.steps.push_back(std::move(s));
}

plan::PoolLayout hand_layout(const std::vector<plan::PoolSlotLayout>& slots) {
  plan::PoolLayout dec;
  dec.slots = slots;
  for (const auto& s : slots) dec.end_bytes = std::max(dec.end_bytes, s.offset + s.bytes);
  return dec;
}

uint64_t offset_of(const plan::StreamArenaPlan& ap, int object) {
  for (const auto& lt : ap.lifetimes) {
    if (lt.object == object) return lt.arena_offset;
  }
  return ~uint64_t(0);
}

void test_promotion_edge_cases() {
  // Zero fit: A (2 MiB, step 0) and B (2 MiB, step 1, pulled during step 0) need a 4 MiB arena.  B's decode slot at
  // 1 MiB leaves A no 2 MiB hole below 4 MiB in any packing order, so nothing is promoted.
  {
    ResourceManifest m;
    const int a = add_dense(m, "A", 0, 2 * kMiB);
    const int b = add_dense(m, "B", 1, 2 * kMiB);
    add_step(m, {a});
    add_step(m, {b});
    const auto wp = plan::floor_plan(m);
    const auto wr = plan::walk(m, wp);
    const plan::PoolLayout dec = hand_layout({{b, 1 * kMiB, 2 * kMiB, false}});
    plan::StreamArenaOptions opt;
    opt.decode_layout = &dec;
    const auto base = plan::plan_stream_arena(m, wp, wr);
    const auto ap = plan::plan_stream_arena(m, wp, wr, opt);
    std::string verr;
    check(ap.valid && plan::validate_stream_arena(m, wp, wr, ap, &verr), "zero-fit promotion arena valid: " + verr);
    check(base.arena_bytes == 4 * kMiB && ap.arena_bytes == base.arena_bytes && offset_of(ap, b) != 1 * kMiB &&
              offset_of(ap, a) == offset_of(base, a) && offset_of(ap, b) == offset_of(base, b),
          "a candidate no packing order fits is left where the plain packing put it");
  }
  // Only size-first packing fits: Z (4 MiB) alone at step 0; P (1 MiB), X (2 MiB) at step 2 and Y (1 MiB) at steps
  // 2-3, all three pulled during step 1.  P pinned at its slot [2, 3) MiB: the reverse-step and duration orders place
  // Y (the latest release, the longest life) first at 0, leaving X no 2 MiB hole below 4 MiB; size-first places X at
  // [0, 2) and Y at [3, 4).
  {
    ResourceManifest m;
    const int z = add_dense(m, "Z", 0, 4 * kMiB);
    const int p = add_dense(m, "P", 2, 1 * kMiB);
    const int x = add_dense(m, "X", 3, 2 * kMiB);
    const int y = add_dense(m, "Y", 4, 1 * kMiB);
    add_step(m, {z});
    add_step(m, {});
    add_step(m, {p, x, y});
    add_step(m, {y});
    const auto wp = plan::floor_plan(m);
    const auto wr = plan::walk(m, wp);
    check(wr.valid, "size-first-only promotion walk valid");
    const plan::PoolLayout dec = hand_layout({{p, 2 * kMiB, 1 * kMiB, false}});
    for (const bool wb : {true, false}) {
      plan::StreamArenaOptions opt;
      opt.decode_layout = &dec;
      opt.optimize_wb_overlap = wb;
      const auto ap = plan::plan_stream_arena(m, wp, wr, opt);
      std::string verr;
      check(ap.valid && plan::validate_stream_arena(m, wp, wr, ap, &verr),
            "size-first-only promotion arena valid: " + verr);
      check(ap.arena_bytes == 4 * kMiB && offset_of(ap, p) == 2 * kMiB && offset_of(ap, x) == 0 &&
                offset_of(ap, y) == 3 * kMiB && offset_of(ap, z) == 0,
            std::string("P promoted to 2 MiB through the size-first packing only (wb ") + (wb ? "on)" : "off)"));
    }
  }
  // Every candidate fits, behind a carried prefill prefix: L0..L2 (2 MiB each, one per step, pulled one step ahead)
  // need a 4 MiB arena after a 1 MiB carried prefix; L2's and L1's slots [1, 3) and [3, 5) MiB are inside it and both
  // are promoted (L1's pin holds [3, 5) MiB from step 0 to the end, so L0 and L2 share [1, 3) MiB).
  {
    ResourceManifest m;
    const int l0 = add_dense(m, "L0", 0, 2 * kMiB);
    const int l1 = add_dense(m, "L1", 1, 2 * kMiB);
    const int l2 = add_dense(m, "L2", 2, 2 * kMiB);
    add_step(m, {l0});
    add_step(m, {l1});
    add_step(m, {l2});
    const auto wp = plan::floor_plan(m);
    const auto wr = plan::walk(m, wp);
    const plan::PoolLayout dec = hand_layout({{l2, 1 * kMiB, 2 * kMiB, false}, {l1, 3 * kMiB, 2 * kMiB, false}});
    plan::StreamArenaOptions opt;
    opt.carried_prefill_bytes = 1 * kMiB;
    opt.decode_layout = &dec;
    const auto ap = plan::plan_stream_arena(m, wp, wr, opt);
    std::string verr;
    check(ap.valid && plan::validate_stream_arena(m, wp, wr, ap, &verr), "carried-prefix promotion valid: " + verr);
    check(ap.carried_prefill_bytes == 1 * kMiB && ap.arena_bytes == 5 * kMiB && offset_of(ap, l2) == 1 * kMiB &&
              offset_of(ap, l1) == 3 * kMiB && offset_of(ap, l0) == 1 * kMiB,
          "both candidates promoted to their slots above the carried prefix (all fit)");
  }
}

void test_refusals() {
  int bad_accepts = 0;
  auto expect_refused = [&](const char* tag, const ResourceManifest& m, const plan::WalkPlan& wp,
                            const plan::WalkResult& wr, const plan::StreamArenaOptions& opt) {
    const auto cur_p = plan::plan_stream_arena(m, wp, wr, opt);
    const auto cur_s = plan::measure_stream_arena(m, wp, wr, opt);
    if (cur_p.valid || cur_s.valid || cur_p.error.empty()) {
      ++bad_accepts;
      std::printf("  expected refusal on %s\n", tag);
    }
  };
  ResourceManifest m;
  ResourceObject o0;
  o0.name = "obj0";
  o0.kind = ObjectKind::kv_exact;
  o0.bytes = 1024;
  m.add_object(o0);
  ResourceObject o1;
  o1.name = "obj1";
  o1.kind = ObjectKind::dense_weights;
  o1.bytes = 1024;
  m.add_object(o1);
  ResourceStep st;
  st.name = "s0";
  m.steps.push_back(st);
  m.steps.push_back(st);

  plan::WalkPlan wp;
  wp.keep = {plan::Keep::streamed, plan::Keep::streamed};
  plan::WalkResult wr;
  wr.valid = true;
  wr.steps.resize(2);
  plan::StreamArenaOptions opt;

  {
    auto bad = wr;
    bad.valid = false;
    bad.error = nullptr;
    expect_refused("invalid walk null err", m, wp, bad, opt);
    bad.error = "broken";
    expect_refused("invalid walk msg", m, wp, bad, opt);
  }
  {
    auto bad_wp = wp;
    bad_wp.keep.pop_back();
    expect_refused("keep size mismatch", m, bad_wp, wr, opt);
  }
  {
    auto bad = wr;
    bad.steps.pop_back();
    expect_refused("steps size mismatch", m, wp, bad, opt);
  }
  for (uint64_t bad_align : {uint64_t(0), uint64_t(3), uint64_t(12)}) {
    auto bad_opt = opt;
    bad_opt.alignment_bytes = bad_align;
    expect_refused("non-pow2 align", m, wp, wr, bad_opt);
  }
  {
    auto bad = wr;
    bad.pull_before_first.push_back({-1, 0, 512, 0});
    expect_refused("bad pull_before_first id", m, wp, bad, opt);
  }
  {
    auto bad = wr;
    bad.steps[0].allocate.push_back({99, 0, 512, 0});
    expect_refused("bad allocate id", m, wp, bad, opt);
  }
  {
    auto bad = wr;
    bad.steps[0].pull_for_next.push_back({-2, 0, 512, 0});
    expect_refused("bad pull_for_next id", m, wp, bad, opt);
  }
  {
    auto bad = wr;
    bad.steps[0].release.push_back({5, 0, 512, 0});
    expect_refused("bad release id", m, wp, bad, opt);
  }
  {
    auto bad = wr;
    bad.steps[0].release.push_back({0, 0, 1024, 0});
    expect_refused("unmatched whole release", m, wp, bad, opt);
  }
  {
    auto bad = wr;
    bad.steps[0].release.push_back({0, 0, 512, 256});
    expect_refused("unmatched partial release", m, wp, bad, opt);
  }
  {
    auto bad = wr;
    bad.pull_before_first.push_back({1, 0, 1024, 0});
    expect_refused("unreleased whole", m, wp, bad, opt);
  }
  {
    auto bad = wr;
    bad.pull_before_first.push_back({0, 0, 512, 0});
    expect_refused("unreleased partial", m, wp, bad, opt);
  }
  {
    auto bad = wr;
    bad.steps[0].allocate.push_back({0, 0, 512, 0});
    bad.steps[0].release.push_back({0, 0, 512, 0});
    bad.steps[1].pull_for_next.push_back({0, 0, 1024, 0});
    bad.steps[1].pull_for_next.push_back({1, 0, 1024, 0});
    expect_refused("mixed partial then whole unreleased order", m, wp, bad, opt);
  }
  {
    auto bad = wr;
    bad.pull_before_first.push_back({0, 0, 1024, 0});
    bad.steps[0].pull_for_next.push_back({0, 0, 1024, 0});
    bad.steps[0].release.push_back({0, 0, 1024, 0});
    bad.steps[1].pull_for_next.push_back({1, 0, 1024, 0});
    expect_refused("double-open whole residual in open_by_key", m, wp, bad, opt);
  }
  check(bad_accepts == 0, "all malformed arena inputs are refused (16 cases)");
}

MoeScaleCase build_scattered_moe_scale_case(int n_passes, int steps_per_layer, int edge_front, int edge_back) {
  constexpr int kLayers = 40;
  constexpr int kExperts = 256;
  constexpr uint64_t KiB = 1024, MiB = 1ull << 20;
  MoeScaleCase c;
  ResourceManifest& m = c.m;
  auto add = [&](std::string name, ObjectKind kind, OwnerKind ok, int idx, uint64_t bytes, int expert) {
    ResourceObject o;
    o.name = std::move(name);
    o.kind = kind;
    o.owner = {ok, idx};
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact;
    if (kind == ObjectKind::expert_group) {
      o.part = expert;
      o.expert_first = uint32_t(expert);
      o.expert_count = 1;
    }
    return m.add_object(std::move(o));
  };
  const int embed = add("embed", ObjectKind::embed_weights, OwnerKind::model, 0, 8 * MiB, 0);
  const int head = add("head", ObjectKind::head_weights, OwnerKind::model, 0, 4 * MiB, 0);
  std::vector<int> dense, kv;
  std::vector<std::vector<int>> experts(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    dense.push_back(add("L" + std::to_string(l) + " dense", ObjectKind::dense_weights, OwnerKind::layer, l,
                        MiB + uint64_t(l) * 4 * KiB, 0));
    kv.push_back(add("KV v" + std::to_string(l), ObjectKind::kv_exact, OwnerKind::visit, l, 256 * KiB, 0));
    for (int e = 0; e < kExperts; ++e) {
      experts[size_t(l)].push_back(add("L" + std::to_string(l) + " e" + std::to_string(e), ObjectKind::expert_group,
                                       OwnerKind::layer, l, 48 * KiB, e));
    }
  }
  auto step = [&](StepKind kind, int visit, int layer, uint64_t workspace) {
    ResourceStep s;
    s.kind = kind;
    s.name = "s" + std::to_string(m.steps.size());
    s.visit = visit;
    s.physical_layer = layer;
    s.rows = 4096;
    s.workspace_carry_bytes = workspace;
    return s;
  };
  auto read = [&](int obj) {
    return interfaces::StepUse{obj, 0, m.objects[size_t(obj)].bytes, Access::read, 0, 0, 0, 0};
  };
  for (int i = 0; i < edge_front; ++i) {
    ResourceStep s = step(StepKind::embed, -1, -1, i == 0 ? 140 * MiB : 2 * MiB);
    s.uses.push_back(read(embed));
    m.steps.push_back(std::move(s));
  }
  for (int pass = 0; pass < n_passes; ++pass) {
    for (int l = 0; l < kLayers; ++l) {
      const int visit = pass * kLayers + l;
      ResourceStep attn = step(StepKind::layer, visit, l, 2 * MiB);
      attn.uses.push_back(read(dense[size_t(l)]));
      attn.uses.push_back({kv[size_t(l)], 0, 256 * KiB, Access::read_write, 256 * KiB, 0, 0, 0});
      m.steps.push_back(std::move(attn));
      ResourceStep moe = step(StepKind::layer, visit, l, 3 * MiB);
      for (int oid : experts[size_t(l)]) moe.uses.push_back(read(oid));
      m.steps.push_back(std::move(moe));
      for (int x = 2; x < steps_per_layer; ++x) {
        ResourceStep extra = step(StepKind::layer, visit, l, MiB);
        extra.uses.push_back(read(dense[size_t(l)]));
        m.steps.push_back(std::move(extra));
      }
    }
  }
  for (int i = 0; i < edge_back; ++i) {
    ResourceStep s = step(StepKind::head, -1, -1, 2 * MiB);
    s.uses.push_back(read(head));
    m.steps.push_back(std::move(s));
  }

  c.wp = plan::floor_plan(m);
  // Randomly scatter 50% Keep::resident + 50% Keep::streamed across experts per layer.
  uint64_t rng = 0x5CA77E5EED1234ull ^ uint64_t(n_passes * 1009);
  for (int l = 0; l < kLayers; ++l) {
    for (int oid : experts[size_t(l)]) {
      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      if (((rng >> 33) & 1ull) != 0ull) {
        c.wp.keep[size_t(oid)] = plan::Keep::resident;
      }
    }
  }
  c.wr = plan::walk(m, c.wp);
  plan::PoolLayoutRequest dreq;
  for (const ResourceObject& o : m.objects) {
    if (o.kind != ObjectKind::kv_exact && c.wp.keep[size_t(o.id)] == plan::Keep::streamed) {
      dreq.objects.push_back(o.id);
    }
  }
  c.dec = plan::build_pool_layout(m, dreq);
  return c;
}

void test_scattered_moe_scale() {
  struct ScaleShape {
    const char* name;
    int n_passes, steps_per_layer, edge_front, edge_back, want_steps;
  };
  const ScaleShape shapes[] = {
      {"40Lx256E 50%res/50%str 166 steps", 1, 4, 3, 3, 166},
      {"40Lx256E 50%res/50%str 329 steps", 2, 4, 5, 4, 329},
  };
  for (const ScaleShape& sh : shapes) {
    const MoeScaleCase c = build_scattered_moe_scale_case(sh.n_passes, sh.steps_per_layer, sh.edge_front, sh.edge_back);
    check(int(c.m.steps.size()) == sh.want_steps && c.wr.valid && c.dec.valid,
          std::string("scattered MoE scale case builds (") + sh.name + ")");

    plan::StreamArenaOptions mopt;
    mopt.optimize_wb_overlap = false;
    mopt.compute_legacy_vmm = false;
    const plan::StreamArenaSize sz = plan::measure_stream_arena(c.m, c.wp, c.wr, mopt);
    check(sz.valid && sz.arena_bytes > 0, std::string("scattered MoE measure_stream_arena valid (") + sh.name + ")");

    plan::StreamArenaOptions popt;
    popt.optimize_wb_overlap = true;
    popt.compute_legacy_vmm = false;
    popt.decode_layout = &c.dec;
    const plan::StreamArenaPlan cur_ap = plan::plan_stream_arena(c.m, c.wp, c.wr, popt);
    std::string verr;
    check(cur_ap.valid && plan::validate_stream_arena(c.m, c.wp, c.wr, cur_ap, &verr),
          std::string("scattered MoE plan validates (") + sh.name + "): " + verr);
    check(cur_ap.arena_bytes >= sz.arena_bytes,
          std::string("scattered MoE planned arena covers measured size (") + sh.name + ")");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string plans_dir = argc > 1 ? argv[1] : "tools/plans";
  test_looped_lifetimes_and_alignment();
  test_scattered_hot_coalescing_and_non_streamed_exclusion();
  test_pull_ahead_2_and_negative_validation();
  test_contiguous_raw_split_and_kind_mask();
  test_walk_masked_arena_parity();
  test_workspace_in_arena_reclaims_temporal_slack();
  test_lent_rows_packed_in_prefill_arena();
  test_write_back_zero_growth_anti_overlap();
  test_g1_noncontiguous_tier_coalescing();
  test_zero_growth_in_place_promotion_and_clobbers();
  test_merged_touching_intervals_first_fit();
  test_promotion_edge_cases();
  test_promotion_at_moe_scale();
  test_refusals();
  test_scattered_moe_scale();

  if (argc > 2 && argv[2][0] != '\0') {
    run_real_model_suite(plans_dir, argv[2]);
  }
  return flyx::test::finish("stream_arena_test");
}
