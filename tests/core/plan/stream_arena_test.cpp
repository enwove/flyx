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

// Untouched pre-change reference copy of pack_stream_arena (origin/main f97031f40) for self-contained bit-exactness
// cross-checks and apples-to-apples before/after timing benchmarks.
namespace ref_baseline {

constexpr uint64_t align_up(uint64_t value, uint64_t align) {
  return align > 0 ? (value + align - 1) / align * align : value;
}

bool is_power_of_two(uint64_t x) { return x > 0 && (x & (x - 1)) == 0; }

struct PieceKey {
  int object = -1;
  int slice = 0;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  bool operator<(const PieceKey& o) const {
    return std::tie(object, slice, offset, bytes) < std::tie(o.object, o.slice, o.offset, o.bytes);
  }
};

struct AllocationBlock {
  int block_id = 0;
  int acquire_step = -1;
  int first_live_step = 0;
  int release_step = 0;
  bool from_pull = true;
  bool has_write_back = false;
  int workspace_step = -1;
  bool sparse = false;
  uint64_t total_bytes = 0;
  uint64_t arena_offset = 0;
  std::vector<int> lifetime_ids;
};

plan::StreamArenaPlan fail_plan(std::string why) {
  plan::StreamArenaPlan p;
  p.valid = false;
  p.error = std::move(why);
  return p;
}

bool is_coalescable_expert(const ResourceObject& obj, const plan::StreamLifetime& lt) {
  return lt.from_pull && obj.kind == ObjectKind::expert_group && obj.owner.kind == OwnerKind::layer && lt.slice == 0 &&
         lt.piece_offset == 0 && lt.bytes > 0;
}

bool are_experts_adjacent(const ResourceObject& prev, const ResourceObject& next) {
  if (prev.owner.kind != next.owner.kind || prev.owner.index != next.owner.index) return false;
  if (prev.expert_count > 0 && next.expert_count > 0) {
    return next.expert_first == prev.expert_first + prev.expert_count;
  }
  return next.part == prev.part + 1;
}

uint64_t expert_sort_key(const ResourceObject& obj) {
  if (obj.expert_count > 0) return (uint64_t(obj.expert_first) << 32) | uint64_t(uint32_t(obj.part));
  return uint64_t(uint32_t(obj.part));
}

uint8_t expert_host_tier(const plan::WalkPlan& wp, int obj_id) {
  return (obj_id >= 0 && size_t(obj_id) < wp.host_pageable.size() && wp.host_pageable[size_t(obj_id)] != 0) ? 1u : 0u;
}

std::vector<int> compute_expert_slab_ranks(const ResourceManifest& m, const plan::WalkPlan& wp) {
  std::map<std::pair<int, uint8_t>, std::vector<int>> tier_order;
  std::vector<int> slab_rank(m.objects.size(), -1);
  for (const ResourceObject& obj : m.objects) {
    if (obj.kind == ObjectKind::expert_group && obj.owner.kind == OwnerKind::layer && obj.bytes > 0) {
      tier_order[{obj.owner.index, expert_host_tier(wp, obj.id)}].push_back(obj.id);
    }
  }
  for (auto& [tkey, oids] : tier_order) {
    auto before = [&](int a, int b) {
      return expert_sort_key(m.objects[size_t(a)]) < expert_sort_key(m.objects[size_t(b)]);
    };
    if (!std::is_sorted(oids.begin(), oids.end(), before)) std::sort(oids.begin(), oids.end(), before);
    for (size_t idx = 0; idx < oids.size(); ++idx) slab_rank[size_t(oids[idx])] = int(idx);
  }
  return slab_rank;
}

using Interval = std::pair<uint64_t, uint64_t>;

uint64_t lowest_free_aligned_offset(std::vector<Interval>& occupied, uint64_t size, uint64_t align) {
  if (size == 0) return 0;
  if (occupied.empty()) return 0;
  std::sort(occupied.begin(), occupied.end());
  uint64_t candidate = 0;
  for (const auto& [occ_begin, occ_end] : occupied) {
    if (candidate + size <= occ_begin) return candidate;
    if (occ_end > candidate) candidate = align_up(occ_end, align);
  }
  return candidate;
}

void merge_intervals(std::vector<Interval>& v) {
  std::sort(v.begin(), v.end());
  size_t kept = 0;
  for (const Interval& iv : v) {
    if (kept > 0 && iv.first <= v[kept - 1].second) {
      v[kept - 1].second = std::max(v[kept - 1].second, iv.second);
    } else {
      v[kept++] = iv;
    }
  }
  v.resize(kept);
}

bool kind_in_mask(ObjectKind k, uint32_t mask) {
  const uint32_t bit = uint32_t(k);
  return bit < 32u && (mask & (1u << bit)) != 0u;
}

bool keep_in_arena(plan::Keep k, bool include_lent) {
  return k == plan::Keep::streamed || (include_lent && k == plan::Keep::lent);
}

void count_legacy_vmm_granules(const ResourceManifest& m, const plan::WalkPlan& wp, const plan::WalkResult& walk,
                               uint64_t gran, uint32_t object_kind_mask, uint64_t* out_mapped,
                               uint64_t* out_unmapped) {
  *out_mapped = 0;
  *out_unmapped = 0;
  if (gran == 0) return;
  std::vector<std::vector<uint32_t>> refs(m.objects.size());

  auto acquire = [&](const plan::Piece& p) {
    if (p.bytes == 0 || p.object < 0 || size_t(p.object) >= wp.keep.size() ||
        wp.keep[size_t(p.object)] != plan::Keep::streamed ||
        !kind_in_mask(m.objects[size_t(p.object)].kind, object_kind_mask))
      return;
    auto& r = refs[size_t(p.object)];
    const uint64_t g0 = p.offset / gran;
    const uint64_t g1 = (p.offset + p.bytes + gran - 1) / gran;
    if (r.size() < g1) r.resize(size_t(g1), 0);
    for (uint64_t g = g0; g < g1; ++g) {
      if (r[size_t(g)]++ == 0) ++(*out_mapped);
    }
  };
  auto release = [&](const plan::Piece& p) {
    if (p.bytes == 0 || p.object < 0 || size_t(p.object) >= wp.keep.size() ||
        wp.keep[size_t(p.object)] != plan::Keep::streamed ||
        !kind_in_mask(m.objects[size_t(p.object)].kind, object_kind_mask))
      return;
    auto& r = refs[size_t(p.object)];
    const uint64_t g0 = p.offset / gran;
    const uint64_t g1 = (p.offset + p.bytes + gran - 1) / gran;
    for (uint64_t g = g0; g < g1 && g < r.size(); ++g) {
      if (r[size_t(g)] > 0 && --r[size_t(g)] == 0) ++(*out_unmapped);
    }
  };

  for (const plan::Piece& p : walk.pull_before_first) acquire(p);
  for (const plan::StepWalk& sw : walk.steps) {
    for (const plan::Piece& p : sw.allocate) acquire(p);
    for (const plan::Piece& p : sw.pull_for_next) acquire(p);
    for (const plan::Piece& p : sw.release) release(p);
  }
}

plan::StreamArenaPlan pack_stream_arena(const ResourceManifest& m, const plan::WalkPlan& wp,
                                        const plan::WalkResult& walk, const plan::StreamArenaOptions& options,
                                        bool emit) {
  if (!walk.valid) return fail_plan(std::string("walk is invalid: ") + (walk.error ? walk.error : "unknown"));
  if (wp.keep.size() != m.objects.size()) return fail_plan("WalkPlan::keep size does not match manifest objects");
  if (walk.steps.size() != m.steps.size()) return fail_plan("WalkResult::steps size does not match manifest steps");
  if (!is_power_of_two(options.alignment_bytes)) return fail_plan("alignment_bytes must be a positive power of two");

  plan::StreamArenaPlan plan;
  plan.alignment_bytes = options.alignment_bytes;
  plan.strategy = options.strategy;
  plan.object_kind_mask = options.object_kind_mask;
  const bool pack_workspace = options.include_workspace && ((options.object_kind_mask & plan::kWorkspaceClassBit) != 0u);
  plan.include_workspace = pack_workspace;
  plan.include_lent = options.include_lent;
  const uint64_t carried_prefix = align_up(options.carried_prefill_bytes, options.alignment_bytes);
  plan.carried_prefill_bytes = carried_prefix;
  plan.peak_transient_bytes = carried_prefix;
  const int n_steps = int(walk.steps.size());
  if (emit) {
    plan.step_pull_copies.resize(size_t(n_steps));
    plan.step_workspace_offsets.assign(size_t(n_steps), ~uint64_t(0));
  }

  if (emit && options.compute_legacy_vmm) {
    count_legacy_vmm_granules(m, wp, walk, options.legacy_vmm_granule_bytes, options.object_kind_mask,
                              &plan.legacy_vmm_mapped_granules, &plan.legacy_vmm_unmapped_granules);
  }

  std::vector<int> open_whole(m.objects.size(), -1);
  std::map<PieceKey, std::deque<int>> open_by_key;
  auto is_whole_piece = [&](const plan::Piece& p) {
    return p.slice == 0 && p.offset == 0 && p.bytes == m.objects[size_t(p.object)].bytes;
  };
  auto open_piece = [&](const plan::Piece& p, int acquire_step, bool from_pull) -> bool {
    if (p.object < 0 || size_t(p.object) >= m.objects.size()) return false;
    if (!keep_in_arena(wp.keep[size_t(p.object)], options.include_lent)) return true;
    if (!kind_in_mask(m.objects[size_t(p.object)].kind, options.object_kind_mask)) return true;
    if (p.bytes == 0) return true;
    plan::StreamLifetime lt;
    lt.id = int(plan.lifetimes.size());
    lt.object = p.object;
    lt.slice = p.slice;
    lt.piece_offset = p.offset;
    lt.bytes = p.bytes;
    lt.acquire_step = acquire_step;
    lt.first_live_step = std::max(acquire_step, 0);
    lt.release_step = -1;
    lt.from_pull = from_pull;
    plan.lifetimes.push_back(lt);
    if (from_pull) ++plan.raw_pull_pieces;
    if (is_whole_piece(p) && open_whole[size_t(p.object)] < 0 && open_by_key.empty()) {
      open_whole[size_t(p.object)] = lt.id;
    } else if (is_whole_piece(p) && open_whole[size_t(p.object)] < 0 &&
               open_by_key.find({p.object, 0, 0, p.bytes}) == open_by_key.end()) {
      open_whole[size_t(p.object)] = lt.id;
    } else {
      if (is_whole_piece(p) && open_whole[size_t(p.object)] >= 0) {
        open_by_key[{p.object, 0, 0, p.bytes}].push_back(open_whole[size_t(p.object)]);
        open_whole[size_t(p.object)] = -1;
      }
      open_by_key[{p.object, p.slice, p.offset, p.bytes}].push_back(lt.id);
    }
    return true;
  };

  for (const plan::Piece& p : walk.pull_before_first) {
    if (!open_piece(p, -1, true)) return fail_plan("pull_before_first references invalid object id");
  }
  std::vector<uint8_t> lifetime_has_wb;
  for (int s = 0; s < n_steps; ++s) {
    const plan::StepWalk& sw = walk.steps[size_t(s)];
    for (const plan::Piece& p : sw.allocate) {
      if (!open_piece(p, s, false)) return fail_plan("step allocate references invalid object id");
    }
    for (const plan::Piece& p : sw.pull_for_next) {
      if (!open_piece(p, s, true)) return fail_plan("step pull_for_next references invalid object id");
    }
    if (lifetime_has_wb.size() < plan.lifetimes.size()) lifetime_has_wb.resize(plan.lifetimes.size(), 0);
    for (const plan::Piece& p : sw.release) {
      if (p.object < 0 || size_t(p.object) >= m.objects.size()) return fail_plan("step release references invalid id");
      if (!keep_in_arena(wp.keep[size_t(p.object)], options.include_lent) ||
          !kind_in_mask(m.objects[size_t(p.object)].kind, options.object_kind_mask) || p.bytes == 0)
        continue;
      int lid = -1;
      if (is_whole_piece(p) && open_whole[size_t(p.object)] >= 0) {
        lid = open_whole[size_t(p.object)];
        open_whole[size_t(p.object)] = -1;
      } else {
        const PieceKey key{p.object, p.slice, p.offset, p.bytes};
        const auto it = open_by_key.find(key);
        if (it == open_by_key.end() || it->second.empty()) {
          return fail_plan("release without matching open streamed lifetime on object " +
                           m.objects[size_t(p.object)].name);
        }
        lid = it->second.front();
        it->second.pop_front();
      }
      auto& lt = plan.lifetimes[size_t(lid)];
      lt.release_step = s;
      for (const plan::Piece& wb : sw.write_back) {
        if (wb.bytes > 0 && wb.object == lt.object && wb.slice == lt.slice &&
            wb.offset < lt.piece_offset + lt.bytes && lt.piece_offset < wb.offset + wb.bytes) {
          lifetime_has_wb[size_t(lid)] = 1;
          break;
        }
      }
    }
  }
  if (lifetime_has_wb.size() < plan.lifetimes.size()) lifetime_has_wb.resize(plan.lifetimes.size(), 0);
  for (size_t oid = 0; oid < open_whole.size(); ++oid) {
    if (open_whole[oid] >= 0) {
      return fail_plan("unreleased streamed lifetime at end of walk on object " + m.objects[oid].name);
    }
  }
  for (const auto& [key, q] : open_by_key) {
    if (!q.empty()) {
      return fail_plan("unreleased streamed lifetime at end of walk on object " + m.objects[size_t(key.object)].name);
    }
  }

  if (n_steps > 0) {
    std::vector<int64_t> step_diff(size_t(n_steps) + 1, 0);
    for (const plan::StreamLifetime& lt : plan.lifetimes) {
      const int s0 = std::max(0, lt.first_live_step);
      const int s1 = std::min(n_steps - 1, lt.release_step);
      if (s0 <= s1) {
        step_diff[size_t(s0)] += int64_t(lt.bytes);
        step_diff[size_t(s1 + 1)] -= int64_t(lt.bytes);
      }
    }
    int64_t cur_st = 0;
    for (int s = 0; s < n_steps; ++s) {
      cur_st += step_diff[size_t(s)];
      const uint64_t padding = options.object_kind_mask == ~0u ? walk.steps[size_t(s)].streamed_padding_bytes : 0;
      const uint64_t st_b = uint64_t(std::max<int64_t>(cur_st, 0)) + padding;
      if (st_b > plan.peak_streamed_bytes || plan.peak_streamed_step < 0) {
        plan.peak_streamed_bytes = st_b;
        plan.peak_streamed_step = s;
      }
      const uint64_t tr_b = carried_prefix + st_b + (pack_workspace ? walk.steps[size_t(s)].workspace_bytes : 0);
      if (tr_b > plan.peak_transient_bytes || plan.peak_transient_step < 0) {
        plan.peak_transient_bytes = tr_b;
        plan.peak_transient_step = s;
      }
    }
  }

  std::vector<AllocationBlock> blocks;
  using CoalesceBucketKey = std::tuple<int, int, int, uint8_t>;
  std::map<CoalesceBucketKey, std::vector<int>> expert_buckets;
  std::vector<uint8_t> grouped(plan.lifetimes.size(), 0);

  if (options.coalesce_adjacent_experts && !plan.lifetimes.empty()) {
    for (const plan::StreamLifetime& lt : plan.lifetimes) {
      const ResourceObject& obj = m.objects[size_t(lt.object)];
      if (is_coalescable_expert(obj, lt)) {
        expert_buckets[{lt.acquire_step, lt.release_step, obj.owner.index, expert_host_tier(wp, lt.object)}].push_back(
            lt.id);
        grouped[size_t(lt.id)] = 1;
      }
    }
    const auto slab_rank = expert_buckets.empty() ? std::vector<int>{} : compute_expert_slab_ranks(m, wp);
    for (auto& [bkey, ids] : expert_buckets) {
      auto before = [&](int a, int b) {
        return slab_rank[size_t(plan.lifetimes[size_t(a)].object)] <
               slab_rank[size_t(plan.lifetimes[size_t(b)].object)];
      };
      if (!std::is_sorted(ids.begin(), ids.end(), before)) std::sort(ids.begin(), ids.end(), before);
      size_t i = 0;
      while (i < ids.size()) {
        AllocationBlock blk;
        blk.block_id = int(blocks.size());
        const plan::StreamLifetime& first_lt = plan.lifetimes[size_t(ids[i])];
        blk.acquire_step = first_lt.acquire_step;
        blk.first_live_step = first_lt.first_live_step;
        blk.release_step = first_lt.release_step;
        blk.from_pull = true;
        blk.lifetime_ids.push_back(ids[i]);
        blk.total_bytes = first_lt.bytes;
        size_t j = i + 1;
        while (j < ids.size()) {
          const int prev_oid = plan.lifetimes[size_t(ids[j - 1])].object;
          const int next_oid = plan.lifetimes[size_t(ids[j])].object;
          const bool slab_adjacent =
              (slab_rank[size_t(prev_oid)] >= 0 && slab_rank[size_t(next_oid)] == slab_rank[size_t(prev_oid)] + 1);
          if (!slab_adjacent && !are_experts_adjacent(m.objects[size_t(prev_oid)], m.objects[size_t(next_oid)])) break;
          blk.lifetime_ids.push_back(ids[j]);
          blk.total_bytes += plan.lifetimes[size_t(ids[j])].bytes;
          ++j;
        }
        blocks.push_back(std::move(blk));
        i = j;
      }
    }
  }

  using SameRunKey = std::tuple<int, int, int>;
  std::map<SameRunKey, std::vector<int>> same_run_buckets;
  for (const plan::StreamLifetime& lt : plan.lifetimes) {
    if (grouped[size_t(lt.id)]) continue;
    same_run_buckets[{lt.object, lt.slice, lt.release_step}].push_back(lt.id);
  }
  for (auto& [rkey, ids] : same_run_buckets) {
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
      const auto& la = plan.lifetimes[size_t(a)];
      const auto& lb = plan.lifetimes[size_t(b)];
      if (la.piece_offset != lb.piece_offset) return la.piece_offset < lb.piece_offset;
      return la.id < lb.id;
    });
    size_t i = 0;
    while (i < ids.size()) {
      AllocationBlock blk;
      blk.block_id = int(blocks.size());
      const plan::StreamLifetime& first_lt = plan.lifetimes[size_t(ids[i])];
      blk.acquire_step = first_lt.acquire_step;
      blk.first_live_step = first_lt.first_live_step;
      blk.release_step = first_lt.release_step;
      blk.from_pull = first_lt.from_pull;
      blk.has_write_back = lifetime_has_wb[size_t(ids[i])] != 0;
      blk.lifetime_ids.push_back(ids[i]);
      blk.total_bytes = first_lt.bytes;
      uint64_t cur_end = first_lt.piece_offset + first_lt.bytes;
      size_t j = i + 1;
      while (j < ids.size()) {
        const plan::StreamLifetime& next_lt = plan.lifetimes[size_t(ids[j])];
        if (next_lt.piece_offset < cur_end) break;
        if (next_lt.piece_offset > cur_end) blk.sparse = true;
        blk.lifetime_ids.push_back(ids[j]);
        blk.total_bytes = next_lt.piece_offset - first_lt.piece_offset + next_lt.bytes;
        blk.acquire_step = std::min(blk.acquire_step, next_lt.acquire_step);
        blk.first_live_step = std::min(blk.first_live_step, next_lt.first_live_step);
        blk.from_pull = blk.from_pull && next_lt.from_pull;
        blk.has_write_back = blk.has_write_back || (lifetime_has_wb[size_t(ids[j])] != 0);
        cur_end = next_lt.piece_offset + next_lt.bytes;
        ++j;
      }
      blocks.push_back(std::move(blk));
      i = j;
    }
  }

  if (pack_workspace) {
    for (int s = 0; s < n_steps; ++s) {
      const uint64_t ws_b = walk.steps[size_t(s)].workspace_bytes;
      if (ws_b == 0) continue;
      AllocationBlock blk;
      blk.block_id = int(blocks.size());
      blk.acquire_step = s;
      blk.first_live_step = s;
      blk.release_step = s;
      blk.from_pull = false;
      blk.workspace_step = s;
      blk.total_bytes = ws_b;
      blocks.push_back(std::move(blk));
    }
  }

  const uint64_t align = options.alignment_bytes;
  uint64_t max_end = 0;

  if (options.strategy == plan::StreamArenaStrategy::step_order_first_fit) {
    std::map<int, std::vector<int>> blocks_at_acquire;
    for (const AllocationBlock& b : blocks) blocks_at_acquire[b.acquire_step].push_back(b.block_id);
    std::vector<int> active;
    std::vector<std::pair<uint64_t, uint64_t>> occupied;

    for (auto& [acq, b_ids] : blocks_at_acquire) {
      const int live_start = std::max(acq, 0);
      active.erase(std::remove_if(active.begin(), active.end(),
                                  [&](int bid) { return blocks[size_t(bid)].release_step < live_start; }),
                   active.end());
      std::sort(b_ids.begin(), b_ids.end(), [&](int a, int b) {
        const auto& ba = blocks[size_t(a)];
        const auto& bb = blocks[size_t(b)];
        if (ba.total_bytes != bb.total_bytes) return ba.total_bytes > bb.total_bytes;
        if (ba.release_step != bb.release_step) return ba.release_step > bb.release_step;
        return ba.block_id < bb.block_id;
      });
      for (int bid : b_ids) {
        AllocationBlock& blk = blocks[size_t(bid)];
        occupied.clear();
        occupied.reserve(active.size());
        for (int aid : active) {
          const AllocationBlock& other = blocks[size_t(aid)];
          occupied.push_back({other.arena_offset, other.arena_offset + other.total_bytes});
        }
        blk.arena_offset = lowest_free_aligned_offset(occupied, blk.total_bytes, align);
        max_end = std::max(max_end, blk.arena_offset + blk.total_bytes);
        active.push_back(bid);
      }
    }
  } else {
    auto pack_order = [&](const std::vector<AllocationBlock>& pack_blocks,
                          const std::vector<std::pair<int, uint64_t>>& pinned, int pack_mode,
                          bool avoid_wb_overlap, uint64_t cap_end, std::vector<uint64_t>* out_offsets,
                          size_t* out_wb_overlaps) -> uint64_t {
      std::vector<uint8_t> is_pinned(pack_blocks.size(), 0);
      for (const auto& [pid, _] : pinned) is_pinned[size_t(pid)] = 1;
      std::vector<int> order;
      order.reserve(pack_blocks.size() - pinned.size());
      for (size_t i = 0; i < pack_blocks.size(); ++i) {
        if (!is_pinned[i]) order.push_back(int(i));
      }
      std::sort(order.begin(), order.end(), [&](int a, int b) {
        const auto& ba = pack_blocks[size_t(a)];
        const auto& bb = pack_blocks[size_t(b)];
        const int dur_a = ba.release_step - ba.first_live_step;
        const int dur_b = bb.release_step - bb.first_live_step;
        if (pack_mode == 2) {
          if (ba.release_step != bb.release_step) return ba.release_step > bb.release_step;
          if (ba.total_bytes != bb.total_bytes) return ba.total_bytes > bb.total_bytes;
        } else if (pack_mode == 1) {
          if (dur_a != dur_b) return dur_a > dur_b;
          if (ba.total_bytes != bb.total_bytes) return ba.total_bytes > bb.total_bytes;
        } else {
          if (ba.total_bytes != bb.total_bytes) return ba.total_bytes > bb.total_bytes;
          if (dur_a != dur_b) return dur_a > dur_b;
        }
        if (ba.first_live_step != bb.first_live_step) return ba.first_live_step < bb.first_live_step;
        return ba.block_id < bb.block_id;
      });

      out_offsets->assign(pack_blocks.size(), 0);
      const bool capped = cap_end > 0;
      constexpr int kShortSpanMax = 64;
      struct PlacedSpan {
        int first_live_step = 0;
        int release_step = 0;
        Interval bytes;
      };
      std::vector<std::vector<int>> short_at_step(size_t(std::max(n_steps, 0)));
      std::vector<PlacedSpan> long_placed;
      std::vector<std::vector<int>> starts_at_step;
      std::vector<std::vector<int>> wb_releases_at_step;
      if ((avoid_wb_overlap || out_wb_overlaps) && n_steps > 0) {
        starts_at_step.resize(size_t(n_steps));
        if (avoid_wb_overlap) wb_releases_at_step.resize(size_t(n_steps));
      }
      uint64_t end_max = 0;
      std::vector<std::vector<Interval>> pinned_unions;
      std::vector<int> pinned_union_at;
      if (!pinned.empty()) {
        std::vector<std::vector<Interval>> first_live_at(size_t(std::max(n_steps, 0)));
        for (const auto& [bid, fixed_off] : pinned) {
          const AllocationBlock& blk = pack_blocks[size_t(bid)];
          (*out_offsets)[size_t(bid)] = fixed_off;
          end_max = std::max(end_max, fixed_off + blk.total_bytes);
          if (capped && end_max > cap_end) return end_max;
          first_live_at[size_t(blk.first_live_step)].push_back({fixed_off, fixed_off + blk.total_bytes});
          if (!starts_at_step.empty()) starts_at_step[size_t(blk.first_live_step)].push_back(bid);
        }
        pinned_union_at.assign(size_t(n_steps), -1);
        for (int s = 0; s < n_steps; ++s) {
          const std::vector<Interval>& fresh = first_live_at[size_t(s)];
          if (!fresh.empty()) {
            std::vector<Interval> merged = pinned_unions.empty() ? std::vector<Interval>{} : pinned_unions.back();
            merged.insert(merged.end(), fresh.begin(), fresh.end());
            merge_intervals(merged);
            pinned_unions.push_back(std::move(merged));
          }
          pinned_union_at[size_t(s)] = int(pinned_unions.size()) - 1;
        }
      }

      std::vector<uint32_t> seen(pack_blocks.size(), 0);
      uint32_t stamp = 0;

      std::vector<Interval> occupied;
      std::vector<Interval> occupied_wb;
      for (int bid : order) {
        const AllocationBlock& blk = pack_blocks[size_t(bid)];
        occupied.clear();
        if (!pinned_union_at.empty()) {
          const int u = pinned_union_at[size_t(blk.release_step)];
          if (u >= 0) occupied.assign(pinned_unions[size_t(u)].begin(), pinned_unions[size_t(u)].end());
        }
        for (const PlacedSpan& other : long_placed) {
          if (other.first_live_step <= blk.release_step && blk.first_live_step <= other.release_step) {
            occupied.push_back(other.bytes);
          }
        }
        ++stamp;
        if (stamp == 0) {
          std::fill(seen.begin(), seen.end(), 0);
          stamp = 1;
        }
        for (int s = blk.first_live_step; s <= blk.release_step; ++s) {
          for (int pid : short_at_step[size_t(s)]) {
            if (seen[size_t(pid)] == stamp) continue;
            seen[size_t(pid)] = stamp;
            const uint64_t off = (*out_offsets)[size_t(pid)];
            occupied.push_back({off, off + pack_blocks[size_t(pid)].total_bytes});
          }
        }
        if (avoid_wb_overlap) {
          occupied_wb = occupied;
          auto add_wb = [&](int pid) {
            const uint64_t off = (*out_offsets)[size_t(pid)];
            occupied_wb.push_back({off, off + pack_blocks[size_t(pid)].total_bytes});
          };
          if (blk.has_write_back && blk.release_step + 1 < n_steps) {
            for (int pid : starts_at_step[size_t(blk.release_step + 1)]) add_wb(pid);
          }
          if (blk.first_live_step > 0) {
            for (int pid : wb_releases_at_step[size_t(blk.first_live_step - 1)]) add_wb(pid);
          }
        }
        uint64_t off = 0;
        if (avoid_wb_overlap && occupied_wb.size() > occupied.size()) {
          const uint64_t cand = lowest_free_aligned_offset(occupied_wb, blk.total_bytes, align);
          if (cand + blk.total_bytes <= cap_end) {
            off = cand;
          } else {
            off = lowest_free_aligned_offset(occupied, blk.total_bytes, align);
          }
        } else {
          off = lowest_free_aligned_offset(occupied, blk.total_bytes, align);
        }
        (*out_offsets)[size_t(bid)] = off;
        end_max = std::max(end_max, off + blk.total_bytes);
        if (capped && end_max > cap_end) return end_max;
        if (blk.release_step - blk.first_live_step <= kShortSpanMax) {
          for (int s = blk.first_live_step; s <= blk.release_step; ++s) short_at_step[size_t(s)].push_back(bid);
        } else {
          long_placed.push_back({blk.first_live_step, blk.release_step, {off, off + blk.total_bytes}});
        }
        if (!starts_at_step.empty()) {
          starts_at_step[size_t(blk.first_live_step)].push_back(bid);
          if (avoid_wb_overlap && blk.has_write_back) wb_releases_at_step[size_t(blk.release_step)].push_back(bid);
        }
      }
      if (out_wb_overlaps) {
        size_t ovs = 0;
        for (size_t i = 0; i < pack_blocks.size(); ++i) {
          if (!pack_blocks[i].has_write_back) continue;
          const int next_s = pack_blocks[i].release_step + 1;
          if (next_s < 0 || next_s >= n_steps) continue;
          const uint64_t a0 = (*out_offsets)[i];
          const uint64_t a1 = a0 + pack_blocks[i].total_bytes;
          for (int j : starts_at_step[size_t(next_s)]) {
            const uint64_t b0 = (*out_offsets)[size_t(j)];
            const uint64_t b1 = b0 + pack_blocks[size_t(j)].total_bytes;
            if (a0 < b1 && b0 < a1) ++ovs;
          }
        }
        *out_wb_overlaps = ovs;
      }
      return end_max;
    };

    const std::vector<std::pair<int, uint64_t>> no_pinned;
    std::vector<uint64_t> off_size, off_dur;
    size_t wb_ov_size = 0, wb_ov_dur = 0;
    size_t* wb_ptr_size = options.optimize_wb_overlap ? &wb_ov_size : nullptr;
    size_t* wb_ptr_dur = options.optimize_wb_overlap ? &wb_ov_dur : nullptr;
    const uint64_t end_size =
        pack_order(blocks, no_pinned, /*pack_mode=*/0, /*avoid_wb_overlap=*/false, 0, &off_size, wb_ptr_size);
    const uint64_t end_dur =
        pack_order(blocks, no_pinned, /*pack_mode=*/1, /*avoid_wb_overlap=*/false, 0, &off_dur, wb_ptr_dur);
    const uint64_t cap_end = std::min(end_size, end_dur);
    if (!emit && !options.optimize_wb_overlap) {
      plan.arena_bytes = carried_prefix + align_up(cap_end, align);
      return plan;
    }
    std::vector<uint64_t> best_off = (end_dur < end_size) ? std::move(off_dur) : std::move(off_size);
    size_t best_wb_ov = (end_dur < end_size) ? wb_ov_dur : wb_ov_size;
    max_end = cap_end;

    if (options.optimize_wb_overlap && best_wb_ov > 0) {
      for (int mode : {1, 0}) {
        std::vector<uint64_t> cand_off;
        size_t cand_ov = 0;
        const uint64_t cand_end =
            pack_order(blocks, no_pinned, mode, /*avoid_wb_overlap=*/true, cap_end, &cand_off, &cand_ov);
        if (cand_end <= cap_end && (cand_ov < best_wb_ov || (cand_ov == best_wb_ov && cand_end < max_end))) {
          best_off = std::move(cand_off);
          best_wb_ov = cand_ov;
          max_end = cand_end;
        }
      }
    }

    if (emit && options.decode_layout && options.decode_layout->valid && !options.decode_layout->slots.empty() &&
        n_steps > 0) {
      std::vector<int> last_rel(m.objects.size(), -1);
      for (const plan::StreamLifetime& lt : plan.lifetimes) {
        if (lt.object >= 0 && size_t(lt.object) < last_rel.size()) {
          last_rel[size_t(lt.object)] = std::max(last_rel[size_t(lt.object)], lt.release_step);
        }
      }
      std::vector<const plan::PoolSlotLayout*> dec_slot(m.objects.size(), nullptr);
      for (const plan::PoolSlotLayout& s : options.decode_layout->slots) {
        if (s.object_id >= 0 && size_t(s.object_id) < dec_slot.size() && dec_slot[size_t(s.object_id)] == nullptr) {
          dec_slot[size_t(s.object_id)] = &s;
        }
      }

      struct PromCand {
        int lid = -1;
        int first_live_step = 0;
        uint64_t rel_offset = 0;
      };
      std::vector<PromCand> cands;
      bool volume_bound_holds = true;
      for (const AllocationBlock& blk : blocks) {
        if (blk.workspace_step >= 0 || blk.sparse || !blk.from_pull || blk.lifetime_ids.empty()) continue;
        const size_t cands_before = cands.size();
        bool uniform = true;
        uint64_t member_bytes = 0;
        for (int lid : blk.lifetime_ids) {
          const plan::StreamLifetime& lt = plan.lifetimes[size_t(lid)];
          uniform = uniform && lt.first_live_step == blk.first_live_step && lt.release_step == blk.release_step;
          member_bytes += lt.bytes;
          if (!lt.from_pull || lt.slice != 0 || lt.piece_offset != 0 || lt.bytes == 0 ||
              lt.bytes != m.objects[size_t(lt.object)].bytes || lt.release_step != last_rel[size_t(lt.object)]) {
            continue;
          }
          if (dec_slot[size_t(lt.object)] == nullptr) continue;
          const plan::PoolSlotLayout& s = *dec_slot[size_t(lt.object)];
          if (s.bytes != lt.bytes || s.offset < carried_prefix) continue;
          const uint64_t rel = s.offset - carried_prefix;
          if ((rel % align) != 0 || rel + s.bytes > cap_end) continue;
          cands.push_back({lid, lt.first_live_step, rel});
        }
        if (cands.size() > cands_before && (!uniform || member_bytes != blk.total_bytes)) volume_bound_holds = false;
      }
      std::sort(cands.begin(), cands.end(), [](const PromCand& a, const PromCand& b) {
        if (a.first_live_step != b.first_live_step) return a.first_live_step > b.first_live_step;
        if (a.rel_offset != b.rel_offset) return a.rel_offset < b.rel_offset;
        return a.lid < b.lid;
      });
      if (!cands.empty()) {
        if (volume_bound_holds) {
          std::vector<Interval> slots;
          slots.reserve(cands.size());
          for (const PromCand& c : cands) {
            slots.push_back({c.rel_offset, c.rel_offset + plan.lifetimes[size_t(c.lid)].bytes});
          }
          std::sort(slots.begin(), slots.end());
          for (size_t i = 1; i < slots.size() && volume_bound_holds; ++i) {
            volume_bound_holds = slots[i].first >= slots[i - 1].second;
          }
        }
        size_t volume_max_k = cands.size();
        if (volume_bound_holds) {
          std::vector<int64_t> step_diff(size_t(n_steps) + 1, 0);
          for (const AllocationBlock& blk : blocks) {
            step_diff[size_t(blk.first_live_step)] += int64_t(blk.total_bytes);
            step_diff[size_t(blk.release_step) + 1] -= int64_t(blk.total_bytes);
          }
          std::vector<uint64_t> step_live(size_t(n_steps), 0);
          int64_t live = 0;
          for (int s = 0; s < n_steps; ++s) {
            live += step_diff[size_t(s)];
            step_live[size_t(s)] = uint64_t(live);
          }
          for (size_t i = 0; i < cands.size() && volume_max_k == cands.size(); ++i) {
            const plan::StreamLifetime& lt = plan.lifetimes[size_t(cands[i].lid)];
            for (int s = lt.release_step + 1; s < n_steps; ++s) {
              step_live[size_t(s)] += lt.bytes;
              if (step_live[size_t(s)] > cap_end) volume_max_k = i;
            }
          }
        }

        constexpr uint64_t kUnpromoted = ~uint64_t(0);
        std::vector<uint64_t> promoted_at(plan.lifetimes.size(), kUnpromoted);
        std::vector<AllocationBlock> blocks_without_members = blocks;
        for (AllocationBlock& blk : blocks_without_members) blk.lifetime_ids = {};
        auto try_promote = [&](size_t k, bool polish, std::vector<AllocationBlock>* out_blks,
                               std::vector<uint64_t>* out_offs, uint64_t* out_end) -> bool {
          if (k > volume_max_k) return false;
          for (size_t i = 0; i < k; ++i) promoted_at[size_t(cands[i].lid)] = cands[i].rel_offset;
          auto promoted = [&](int lid) { return promoted_at[size_t(lid)] != kUnpromoted; };

          std::vector<AllocationBlock> trial_blocks;
          trial_blocks.reserve(blocks.size() + k);
          std::vector<std::pair<int, uint64_t>> pinned_vec;
          pinned_vec.reserve(k);

          for (size_t b = 0; b < blocks.size(); ++b) {
            const AllocationBlock& blk = blocks[b];
            if (std::none_of(blk.lifetime_ids.begin(), blk.lifetime_ids.end(), promoted)) {
              AllocationBlock copy = polish ? blk : blocks_without_members[b];
              copy.block_id = int(trial_blocks.size());
              trial_blocks.push_back(std::move(copy));
              continue;
            }
            size_t i = 0;
            while (i < blk.lifetime_ids.size()) {
              const int lid = blk.lifetime_ids[i];
              if (promoted(lid)) {
                const plan::StreamLifetime& lt = plan.lifetimes[size_t(lid)];
                AllocationBlock pblk;
                pblk.block_id = int(trial_blocks.size());
                pblk.acquire_step = lt.acquire_step;
                pblk.first_live_step = lt.first_live_step;
                pblk.release_step = lt.release_step;
                pblk.from_pull = true;
                pblk.has_write_back = lifetime_has_wb[size_t(lid)] != 0;
                pblk.total_bytes = lt.bytes;
                if (polish) pblk.lifetime_ids.push_back(lid);
                pinned_vec.push_back({pblk.block_id, promoted_at[size_t(lid)]});
                trial_blocks.push_back(std::move(pblk));
                ++i;
              } else {
                AllocationBlock run;
                run.block_id = int(trial_blocks.size());
                const plan::StreamLifetime& first_lt = plan.lifetimes[size_t(lid)];
                run.acquire_step = first_lt.acquire_step;
                run.first_live_step = first_lt.first_live_step;
                run.release_step = first_lt.release_step;
                run.from_pull = first_lt.from_pull;
                while (i < blk.lifetime_ids.size() && !promoted(blk.lifetime_ids[i])) {
                  const int rlid = blk.lifetime_ids[i];
                  const plan::StreamLifetime& rlt = plan.lifetimes[size_t(rlid)];
                  if (polish) run.lifetime_ids.push_back(rlid);
                  run.total_bytes += rlt.bytes;
                  run.acquire_step = std::min(run.acquire_step, rlt.acquire_step);
                  run.first_live_step = std::min(run.first_live_step, rlt.first_live_step);
                  run.from_pull = run.from_pull && rlt.from_pull;
                  run.has_write_back = run.has_write_back || (lifetime_has_wb[size_t(rlid)] != 0);
                  ++i;
                }
                trial_blocks.push_back(std::move(run));
              }
            }
          }
          for (size_t i = 0; i < k; ++i) promoted_at[size_t(cands[i].lid)] = kUnpromoted;

          uint64_t best_cand_end = UINT64_MAX;
          size_t best_cand_ov = SIZE_MAX;
          std::vector<uint64_t> best_cand_off;
          for (int mode : {2, 1, 0}) {
            std::vector<uint64_t> cand_off;
            size_t cand_ov = 0;
            size_t* ov_ptr = options.optimize_wb_overlap ? &cand_ov : nullptr;
            const uint64_t cand_end = pack_order(trial_blocks, pinned_vec, mode, options.optimize_wb_overlap, cap_end,
                                                 &cand_off, ov_ptr);
            if (cand_end <= cap_end && (!options.optimize_wb_overlap || cand_ov <= best_wb_ov)) {
              if (!polish) return true;
              if (cand_ov < best_cand_ov || (cand_ov == best_cand_ov && cand_end < best_cand_end)) {
                best_cand_end = cand_end;
                best_cand_ov = cand_ov;
                best_cand_off = std::move(cand_off);
              }
            }
          }
          if (best_cand_end > cap_end) return false;
          *out_blks = std::move(trial_blocks);
          *out_offs = std::move(best_cand_off);
          *out_end = best_cand_end;
          return true;
        };

        size_t lo = 0, hi = cands.size();
        while (lo < hi) {
          const size_t mid = lo + (hi - lo + 1) / 2;
          if (try_promote(mid, /*polish=*/false, nullptr, nullptr, nullptr)) {
            lo = mid;
          } else {
            hi = mid - 1;
          }
        }
        if (lo > 0) {
          std::vector<AllocationBlock> prom_blocks;
          std::vector<uint64_t> prom_off;
          uint64_t prom_end = 0;
          if (try_promote(lo, /*polish=*/true, &prom_blocks, &prom_off, &prom_end)) {
            blocks = std::move(prom_blocks);
            best_off = std::move(prom_off);
            max_end = prom_end;
          }
        }
      }
    }
    for (size_t i = 0; i < blocks.size(); ++i) blocks[i].arena_offset = best_off[i];
  }

  if (carried_prefix > 0) {
    for (AllocationBlock& blk : blocks) blk.arena_offset += carried_prefix;
  }
  plan.arena_bytes = carried_prefix + align_up(max_end, align);
  if (!emit) return plan;

  for (const AllocationBlock& blk : blocks) {
    if (blk.workspace_step >= 0) {
      plan.step_workspace_offsets[size_t(blk.workspace_step)] = blk.arena_offset;
      continue;
    }
    uint64_t cursor = blk.arena_offset;
    bool all_pull = true;
    int common_acq = plan.lifetimes[size_t(blk.lifetime_ids.front())].acquire_step;
    bool same_acq = true;
    for (int lid : blk.lifetime_ids) {
      plan::StreamLifetime& lt = plan.lifetimes[size_t(lid)];
      if (blk.sparse) {
        const auto& first = plan.lifetimes[size_t(blk.lifetime_ids.front())];
        cursor = blk.arena_offset + (lt.piece_offset - first.piece_offset);
      }
      lt.arena_offset = cursor;
      lt.coalesced_block_id = blk.block_id;
      cursor += lt.bytes;
      all_pull = all_pull && lt.from_pull;
      same_acq = same_acq && (lt.acquire_step == common_acq);
    }
    if (all_pull && same_acq && !blk.sparse) {
      plan::CoalescedCopy copy;
      copy.acquire_step = common_acq;
      copy.release_step = blk.release_step;
      copy.arena_offset = blk.arena_offset;
      copy.bytes = blk.total_bytes;
      copy.first_object = plan.lifetimes[size_t(blk.lifetime_ids.front())].object;
      copy.object_count = int(blk.lifetime_ids.size());
      copy.lifetime_ids = blk.lifetime_ids;
      if (common_acq < 0) {
        plan.pull_before_first_copies.push_back(std::move(copy));
      } else {
        plan.step_pull_copies[size_t(common_acq)].push_back(std::move(copy));
      }
      ++plan.coalesced_pull_copies;
    } else {
      for (int lid : blk.lifetime_ids) {
        const plan::StreamLifetime& lt = plan.lifetimes[size_t(lid)];
        if (!lt.from_pull) continue;
        plan::CoalescedCopy copy;
        copy.acquire_step = lt.acquire_step;
        copy.release_step = lt.release_step;
        copy.arena_offset = lt.arena_offset;
        copy.bytes = lt.bytes;
        copy.first_object = lt.object;
        copy.object_count = 1;
        copy.lifetime_ids = {lid};
        if (lt.acquire_step < 0) {
          plan.pull_before_first_copies.push_back(std::move(copy));
        } else {
          plan.step_pull_copies[size_t(lt.acquire_step)].push_back(std::move(copy));
        }
        ++plan.coalesced_pull_copies;
      }
    }
  }

  auto sort_copies = [](std::vector<plan::CoalescedCopy>& cs) {
    std::sort(cs.begin(), cs.end(), [](const plan::CoalescedCopy& a, const plan::CoalescedCopy& b) {
      if (a.arena_offset != b.arena_offset) return a.arena_offset < b.arena_offset;
      return a.first_object < b.first_object;
    });
  };
  sort_copies(plan.pull_before_first_copies);
  for (auto& cs : plan.step_pull_copies) sort_copies(cs);

  return plan;
}

plan::StreamArenaPlan plan_stream_arena(const ResourceManifest& m, const plan::WalkPlan& wp,
                                        const plan::WalkResult& walk, const plan::StreamArenaOptions& options = {}) {
  return pack_stream_arena(m, wp, walk, options, true);
}

plan::StreamArenaSize measure_stream_arena(const ResourceManifest& m, const plan::WalkPlan& wp,
                                           const plan::WalkResult& walk, const plan::StreamArenaOptions& options) {
  const auto p = pack_stream_arena(m, wp, walk, options, false);
  return {p.valid, p.arena_bytes, p.peak_streamed_bytes, p.peak_transient_bytes};
}

}  // namespace ref_baseline

bool copies_equal(const std::vector<plan::CoalescedCopy>& a, const std::vector<plan::CoalescedCopy>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].acquire_step != b[i].acquire_step || a[i].release_step != b[i].release_step ||
        a[i].arena_offset != b[i].arena_offset || a[i].bytes != b[i].bytes ||
        a[i].first_object != b[i].first_object || a[i].object_count != b[i].object_count ||
        a[i].lifetime_ids != b[i].lifetime_ids) {
      return false;
    }
  }
  return true;
}

bool sizes_equal(const plan::StreamArenaSize& a, const plan::StreamArenaSize& b) {
  return a.valid == b.valid && a.arena_bytes == b.arena_bytes && a.peak_streamed_bytes == b.peak_streamed_bytes &&
         a.peak_transient_bytes == b.peak_transient_bytes;
}

bool plans_equal(const plan::StreamArenaPlan& a, const plan::StreamArenaPlan& b, std::string* diff) {
  auto mismatch = [&](const std::string& msg) {
    if (diff) *diff = msg;
    return false;
  };
  if (a.valid != b.valid) return mismatch("valid mismatch");
  if (a.error != b.error) return mismatch("error mismatch: '" + a.error + "' vs '" + b.error + "'");
  if (a.arena_bytes != b.arena_bytes)
    return mismatch("arena_bytes mismatch: " + std::to_string(a.arena_bytes) + " vs " + std::to_string(b.arena_bytes));
  if (a.carried_prefill_bytes != b.carried_prefill_bytes) return mismatch("carried_prefill_bytes mismatch");
  if (a.peak_streamed_bytes != b.peak_streamed_bytes) return mismatch("peak_streamed_bytes mismatch");
  if (a.peak_streamed_step != b.peak_streamed_step) return mismatch("peak_streamed_step mismatch");
  if (a.peak_transient_bytes != b.peak_transient_bytes) return mismatch("peak_transient_bytes mismatch");
  if (a.peak_transient_step != b.peak_transient_step) return mismatch("peak_transient_step mismatch");
  if (a.alignment_bytes != b.alignment_bytes) return mismatch("alignment_bytes mismatch");
  if (a.strategy != b.strategy) return mismatch("strategy mismatch");
  if (a.object_kind_mask != b.object_kind_mask) return mismatch("object_kind_mask mismatch");
  if (a.include_workspace != b.include_workspace) return mismatch("include_workspace mismatch");
  if (a.include_lent != b.include_lent) return mismatch("include_lent mismatch");
  if (a.raw_pull_pieces != b.raw_pull_pieces) return mismatch("raw_pull_pieces mismatch");
  if (a.coalesced_pull_copies != b.coalesced_pull_copies) return mismatch("coalesced_pull_copies mismatch");
  if (a.legacy_vmm_mapped_granules != b.legacy_vmm_mapped_granules)
    return mismatch("legacy_vmm_mapped_granules mismatch");
  if (a.legacy_vmm_unmapped_granules != b.legacy_vmm_unmapped_granules)
    return mismatch("legacy_vmm_unmapped_granules mismatch");
  if (a.step_workspace_offsets != b.step_workspace_offsets) return mismatch("step_workspace_offsets mismatch");
  if (a.lifetimes.size() != b.lifetimes.size()) return mismatch("lifetimes size mismatch");
  for (size_t i = 0; i < a.lifetimes.size(); ++i) {
    const auto& x = a.lifetimes[i];
    const auto& y = b.lifetimes[i];
    if (x.id != y.id || x.object != y.object || x.slice != y.slice || x.piece_offset != y.piece_offset ||
        x.bytes != y.bytes || x.acquire_step != y.acquire_step || x.first_live_step != y.first_live_step ||
        x.release_step != y.release_step || x.from_pull != y.from_pull || x.arena_offset != y.arena_offset ||
        x.coalesced_block_id != y.coalesced_block_id) {
      return mismatch("lifetime[" + std::to_string(i) + "] mismatch (offset " + std::to_string(x.arena_offset) +
                      " vs " + std::to_string(y.arena_offset) + ", blk " + std::to_string(x.coalesced_block_id) +
                      " vs " + std::to_string(y.coalesced_block_id) + ")");
    }
  }
  if (!copies_equal(a.pull_before_first_copies, b.pull_before_first_copies))
    return mismatch("pull_before_first_copies mismatch");
  if (a.step_pull_copies.size() != b.step_pull_copies.size()) return mismatch("step_pull_copies size mismatch");
  for (size_t s = 0; s < a.step_pull_copies.size(); ++s) {
    if (!copies_equal(a.step_pull_copies[s], b.step_pull_copies[s]))
      return mismatch("step_pull_copies[" + std::to_string(s) + "] mismatch");
  }
  return true;
}

void test_ref_cross_check_randomized_and_refusals() {
  // ---- 1. Refusal & error-message parity cases
  int refusal_mismatches = 0;
  auto check_refusal = [&](const char* tag, const ResourceManifest& m, const plan::WalkPlan& wp,
                           const plan::WalkResult& wr, const plan::StreamArenaOptions& opt) {
    const auto ref_p = ref_baseline::plan_stream_arena(m, wp, wr, opt);
    const auto cur_p = plan::plan_stream_arena(m, wp, wr, opt);
    const auto ref_s = ref_baseline::measure_stream_arena(m, wp, wr, opt);
    const auto cur_s = plan::measure_stream_arena(m, wp, wr, opt);
    std::string diff;
    if (ref_p.valid || cur_p.valid || !plans_equal(ref_p, cur_p, &diff) || !sizes_equal(ref_s, cur_s)) {
      ++refusal_mismatches;
      std::printf("  refusal mismatch on %s: %s\n", tag, diff.c_str());
    }
  };
  {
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
      check_refusal("invalid walk null err", m, wp, bad, opt);
      bad.error = "broken";
      check_refusal("invalid walk msg", m, wp, bad, opt);
    }
    {
      auto bad_wp = wp;
      bad_wp.keep.pop_back();
      check_refusal("keep size mismatch", m, bad_wp, wr, opt);
    }
    {
      auto bad = wr;
      bad.steps.pop_back();
      check_refusal("steps size mismatch", m, wp, bad, opt);
    }
    for (uint64_t bad_align : {uint64_t(0), uint64_t(3), uint64_t(12)}) {
      auto bad_opt = opt;
      bad_opt.alignment_bytes = bad_align;
      check_refusal("non-pow2 align", m, wp, wr, bad_opt);
    }
    {
      auto bad = wr;
      bad.pull_before_first.push_back({-1, 0, 512, 0});
      check_refusal("bad pull_before_first id", m, wp, bad, opt);
    }
    {
      auto bad = wr;
      bad.steps[0].allocate.push_back({99, 0, 512, 0});
      check_refusal("bad allocate id", m, wp, bad, opt);
    }
    {
      auto bad = wr;
      bad.steps[0].pull_for_next.push_back({-2, 0, 512, 0});
      check_refusal("bad pull_for_next id", m, wp, bad, opt);
    }
    {
      auto bad = wr;
      bad.steps[0].release.push_back({5, 0, 512, 0});
      check_refusal("bad release id", m, wp, bad, opt);
    }
    {
      auto bad = wr;
      bad.steps[0].release.push_back({0, 0, 1024, 0});
      check_refusal("unmatched whole release", m, wp, bad, opt);
    }
    {
      auto bad = wr;
      bad.steps[0].release.push_back({0, 0, 512, 256});
      check_refusal("unmatched partial release", m, wp, bad, opt);
    }
    {
      auto bad = wr;
      bad.pull_before_first.push_back({1, 0, 1024, 0});
      check_refusal("unreleased whole", m, wp, bad, opt);
    }
    {
      auto bad = wr;
      bad.pull_before_first.push_back({0, 0, 512, 0});
      check_refusal("unreleased partial", m, wp, bad, opt);
    }
    {
      // Mixed partial + whole unreleased: obj0 had a partial opened+released, then whole left open; obj1 whole open.
      auto bad = wr;
      bad.steps[0].allocate.push_back({0, 0, 512, 0});
      bad.steps[0].release.push_back({0, 0, 512, 0});
      bad.steps[1].pull_for_next.push_back({0, 0, 1024, 0});
      bad.steps[1].pull_for_next.push_back({1, 0, 1024, 0});
      check_refusal("mixed partial then whole unreleased order", m, wp, bad, opt);
    }
    {
      // Double-opened whole piece on obj0 with one released, leaving one in open_by_key while obj1 is in open_whole.
      auto bad = wr;
      bad.pull_before_first.push_back({0, 0, 1024, 0});
      bad.steps[0].pull_for_next.push_back({0, 0, 1024, 0});
      bad.steps[0].release.push_back({0, 0, 1024, 0});
      bad.steps[1].pull_for_next.push_back({1, 0, 1024, 0});
      check_refusal("double-open whole residual in open_by_key", m, wp, bad, opt);
    }
  }
  check(refusal_mismatches == 0, "refusal and error-message parity with pre-change reference (16 cases)");

  // ---- 2. 600 randomized manifests covering every code path
  uint64_t rng = 0xC0FFEE123456789Bull;
  auto next_u64 = [&]() {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return rng;
  };
  auto next_int = [&](int lo, int hi) { return lo + int((next_u64() >> 17) % uint64_t(hi - lo + 1)); };
  auto next_bool = [&](int pct_true = 50) { return next_int(0, 99) < pct_true; };

  constexpr int kTrials = 600;
  const uint64_t aligns[] = {1, 16, 64, 256, 4096};
  int plan_mismatches = 0;
  int measure_mismatches = 0;
  int validate_failures = 0;
  int long_span_trials = 0;
  int promo_trials = 0;
  int wb_trials = 0;
  int unsorted_expert_trials = 0;

  for (int trial = 0; trial < kTrials; ++trial) {
    ResourceManifest m;
    // Include long-horizon trials (70..95 steps -> long_placed) and wide trials (>= 300 blocks -> radix sort +
    // SmallIntervals heap-spill > 4 and > 16 fragmented holes per step).
    const bool long_horizon = (trial % 6 == 0);
    const bool wide_trial = (trial % 15 == 1);
    const int n_steps = (trial == 0) ? 0 : (long_horizon ? next_int(70, 92) : (wide_trial ? next_int(12, 24) : next_int(1, 24)));
    m.steps.resize(size_t(n_steps));
    for (int s = 0; s < n_steps; ++s) {
      m.steps[size_t(s)].kind = StepKind::layer;
      m.steps[size_t(s)].name = "s" + std::to_string(s);
      m.steps[size_t(s)].visit = s;
      m.steps[size_t(s)].physical_layer = s;
    }

    const int n_layers = wide_trial ? next_int(6, 8) : next_int(1, 4);
    const int n_exp_per_layer = wide_trial ? next_int(40, 56) : next_int(4, 16);
    const bool unsorted_experts = next_bool(30);
    const bool use_part_fallback = next_bool(25);
    const bool out_of_range_layer = next_bool(15);
    if (unsorted_experts) ++unsorted_expert_trials;

    std::vector<std::vector<int>> experts_by_layer(static_cast<size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      const int layer_idx = (out_of_range_layer && l == n_layers - 1) ? (next_bool() ? 4500 : -1) : l;
      std::vector<int> e_order(static_cast<size_t>(n_exp_per_layer));
      std::iota(e_order.begin(), e_order.end(), 0);
      if (unsorted_experts) {
        for (int i = n_exp_per_layer - 1; i > 0; --i) {
          std::swap(e_order[size_t(i)], e_order[size_t(next_int(0, i))]);
        }
      }
      for (int e : e_order) {
        ResourceObject o;
        o.name = "L" + std::to_string(layer_idx) + "_e" + std::to_string(e);
        o.kind = ObjectKind::expert_group;
        o.owner = {OwnerKind::layer, layer_idx};
        o.part = e;
        if (!use_part_fallback) {
          o.expert_first = uint32_t(e);
          o.expert_count = 1;
        }
        // In wide trials, mix repeated identical sizes (forces equal-k0 tie-break sorts) and unaligned sizes
        // (forces SmallIntervals fragmentation > 4 and > 16 intervals per step).
        if (wide_trial && next_bool(50)) {
          o.bytes = uint64_t(1 + (e % 3)) * 512ull + uint64_t(next_bool(50) ? 73ull : 0ull);
        } else {
          o.bytes = next_bool(5) ? 0 : uint64_t(next_int(1, 24)) * 256ull + uint64_t(next_bool(25) ? next_int(1, 255) : 0);
        }
        experts_by_layer[size_t(l)].push_back(m.add_object(std::move(o)));
      }
    }

    std::vector<int> kv_ids, dense_ids, row_ids;
    const int n_kv = next_int(1, 5);
    for (int i = 0; i < n_kv; ++i) {
      ResourceObject o;
      o.name = "kv_" + std::to_string(i);
      o.kind = ObjectKind::kv_exact;
      o.owner = {OwnerKind::visit, i};
      o.persistent = true;
      o.bytes = uint64_t(next_int(4, 24)) * 512ull;
      kv_ids.push_back(m.add_object(std::move(o)));
    }
    const int n_dense = wide_trial ? next_int(24, 48) : next_int(1, 6);
    for (int i = 0; i < n_dense; ++i) {
      ResourceObject o;
      o.name = "dense_" + std::to_string(i);
      o.kind = ObjectKind::dense_weights;
      o.owner = {OwnerKind::layer, i};
      o.bytes = uint64_t(next_int(1, 32)) * 256ull + uint64_t(next_bool(25) ? next_int(1, 255) : 0);
      dense_ids.push_back(m.add_object(std::move(o)));
    }
    const int n_row = next_int(1, 4);
    for (int i = 0; i < n_row; ++i) {
      ResourceObject o;
      o.name = "row_" + std::to_string(i);
      o.kind = ObjectKind::row_result;
      o.owner = {OwnerKind::visit, i};
      o.bytes = uint64_t(next_int(2, 16)) * 512ull;
      row_ids.push_back(m.add_object(std::move(o)));
    }

    plan::WalkPlan wp;
    wp.keep.resize(m.objects.size(), plan::Keep::streamed);
    wp.host_pageable.resize(m.objects.size(), 0);
    for (size_t i = 0; i < m.objects.size(); ++i) {
      const int r = next_int(0, 99);
      if (r < 25) wp.keep[i] = plan::Keep::resident;
      else if (r < 80) wp.keep[i] = plan::Keep::streamed;
      else if (r < 92) wp.keep[i] = plan::Keep::lent;
      else wp.keep[i] = plan::Keep::host_read;
      wp.host_pageable[i] = next_bool(45) ? 1 : 0;
    }

    plan::WalkResult wr;
    wr.valid = true;
    wr.steps.resize(size_t(n_steps));
    for (int s = 0; s < n_steps; ++s) {
      wr.steps[size_t(s)].workspace_bytes =
          next_bool(75) ? uint64_t(next_int(1, 40)) * 256ull + uint64_t(next_bool(20) ? next_int(1, 255) : 0) : 0;
      if (next_bool(20)) wr.steps[size_t(s)].streamed_padding_bytes = uint64_t(next_int(1, 8)) * 256ull;
    }

    bool trial_has_long_span = false;
    bool trial_has_wb = false;
    auto emit_piece = [&](int oid, int slice, uint64_t off, uint64_t bytes, int acq, int rel, bool from_pull,
                          bool with_wb) {
      const plan::Piece p{oid, slice, bytes, off};
      if (acq < 0) {
        wr.pull_before_first.push_back(p);
      } else if (from_pull) {
        wr.steps[size_t(acq)].pull_for_next.push_back(p);
      } else {
        wr.steps[size_t(acq)].allocate.push_back(p);
      }
      wr.steps[size_t(rel)].release.push_back(p);
      if (with_wb && bytes > 0) {
        const uint64_t wb_off = next_bool(70) ? off : off + bytes / 2;
        const uint64_t wb_bytes = std::max<uint64_t>(1, off + bytes - wb_off);
        wr.steps[size_t(rel)].write_back.push_back({oid, slice, wb_bytes, wb_off});
        trial_has_wb = true;
      }
      if (rel - std::max(acq, 0) > 64) trial_has_long_span = true;
    };

    if (n_steps > 0) {
      // Sprinkle zero-byte pieces (no-ops) across lists.
      if (next_bool(40) && !dense_ids.empty()) {
        const plan::Piece zp{dense_ids[0], 0, 0, 0};
        wr.pull_before_first.push_back(zp);
        wr.steps[0].allocate.push_back(zp);
        wr.steps[0].pull_for_next.push_back(zp);
        wr.steps[0].release.push_back(zp);
        wr.steps[0].write_back.push_back(zp);
      }

      // Schedule coalescable expert pulls per layer (each pass uses a distinct (acq, rel) pair, as walk() produces).
      for (int l = 0; l < n_layers; ++l) {
        const int pulls = next_int(1, 2);
        int prev_acq = -99, prev_rel = -99;
        for (int p = 0; p < pulls; ++p) {
          const int rel = next_int(0, n_steps - 1);
          const int acq = std::max(-1, rel - next_int(0, std::min(3, rel + 1)));
          if (acq == prev_acq && rel == prev_rel) continue;
          prev_acq = acq;
          prev_rel = rel;
          for (int oid : experts_by_layer[size_t(l)]) {
            if (next_bool(85)) {
              emit_piece(oid, 0, 0, m.objects[size_t(oid)].bytes, acq, rel, true, false);
            }
          }
        }
      }

      // Schedule dense weights (including occasional overlapping double-open whole objects to hit open_by_key FIFO).
      for (int oid : dense_ids) {
        const int uses = next_int(1, 3);
        for (int u = 0; u < uses; ++u) {
          const int rel = next_int(0, n_steps - 1);
          const int span = (long_horizon && u == 0 && next_bool(45)) ? next_int(65, n_steps - 1) : next_int(0, 4);
          const int acq = std::max(-1, rel - std::min(span, rel + 1));
          emit_piece(oid, 0, 0, m.objects[size_t(oid)].bytes, acq, rel, next_bool(85), next_bool(20));
        }
      }

      // Schedule KV objects with partial slices, contiguous pull+allocate, sparse gaps, and write_back.
      for (int oid : kv_ids) {
        const uint64_t total = m.objects[size_t(oid)].bytes;
        const int rel = next_int(0, n_steps - 1);
        const int mode = next_int(0, 3);
        if (mode == 0) {
          // Contiguous pull prefix + allocate tail
          const uint64_t split = total / 2;
          const int acq_p = std::max(-1, rel - next_int(0, std::min(2, rel + 1)));
          emit_piece(oid, 0, 0, split, acq_p, rel, true, next_bool(50));
          emit_piece(oid, 0, split, total - split, rel, rel, false, next_bool(60));
        } else if (mode == 1 && total >= 2048) {
          // Sparse pieces with a gap in between
          const int slice = next_int(0, 1);
          emit_piece(oid, slice, 0, 512, std::max(-1, rel - 1), rel, true, false);
          emit_piece(oid, slice, 1024, 512, rel, rel, next_bool(50), next_bool(60));
        } else if (mode == 2 && total >= 1024) {
          // Overlapping pieces at the same release_step (breaks run in Step 3b)
          emit_piece(oid, 0, 0, 768, std::max(-1, rel - 1), rel, true, next_bool(40));
          emit_piece(oid, 0, 512, 512, rel, rel, false, next_bool(40));
        } else {
          // Whole piece
          const int acq = std::max(-1, rel - next_int(0, std::min(2, rel + 1)));
          emit_piece(oid, 0, 0, total, acq, rel, next_bool(70), next_bool(65));
        }
      }

      // Schedule row_result (often long-span in long_horizon trials).
      for (int oid : row_ids) {
        const int rel = long_horizon ? next_int(66, n_steps - 1) : next_int(0, n_steps - 1);
        const int span = (long_horizon && next_bool(60)) ? next_int(65, rel) : next_int(0, std::min(6, rel));
        const int first = std::max(0, rel - span);
        emit_piece(oid, 0, 0, m.objects[size_t(oid)].bytes, first, rel, false, next_bool(35));
      }
    }

    if (trial_has_long_span) ++long_span_trials;
    if (trial_has_wb) ++wb_trials;

    plan::PoolLayout dec;
    bool use_dec = next_bool(45) && n_steps > 0;
    if (use_dec) {
      ++promo_trials;
      const bool hand_overlap = next_bool(20);
      if (hand_overlap) {
        uint64_t off = next_bool(30) ? 0 : 256;
        for (size_t i = 0; i < m.objects.size(); ++i) {
          if (m.objects[i].bytes == 0 || !next_bool(40)) continue;
          dec.slots.push_back({int(i), off, m.objects[i].bytes, false});
          // Deliberately overlap or misalign some slots to exercise volume_bound_holds=false & filters.
          off += next_bool(35) ? m.objects[i].bytes / 2 : m.objects[i].bytes;
          dec.end_bytes = std::max(dec.end_bytes, dec.slots.back().offset + dec.slots.back().bytes);
        }
      } else {
        plan::PoolLayoutRequest dreq;
        for (const ResourceObject& o : m.objects) {
          if (o.bytes > 0 && next_bool(65)) dreq.objects.push_back(o.id);
        }
        dec = plan::build_pool_layout(m, dreq);
      }
    }

    plan::StreamArenaOptions opt;
    opt.alignment_bytes = aligns[next_int(0, 4)];
    opt.coalesce_adjacent_experts = next_bool(75);
    opt.strategy =
        next_bool(80) ? plan::StreamArenaStrategy::largest_first : plan::StreamArenaStrategy::step_order_first_fit;
    opt.object_kind_mask = next_bool(75) ? ~0u : (uint32_t(next_u64()) | plan::kWorkspaceClassBit);
    opt.include_workspace = next_bool(80);
    opt.include_lent = next_bool(40);
    opt.optimize_wb_overlap = next_bool(55);
    opt.compute_legacy_vmm = next_bool(40);
    const uint64_t carried_choices[] = {0, 0, 137, 256, 4096};
    opt.carried_prefill_bytes = carried_choices[next_int(0, 4)];
    if (use_dec) opt.decode_layout = &dec;

    // 1) Full plan_stream_arena cross-check
    const auto ref_p = ref_baseline::plan_stream_arena(m, wp, wr, opt);
    const auto cur_p = plan::plan_stream_arena(m, wp, wr, opt);
    std::string diff;
    if (!plans_equal(ref_p, cur_p, &diff)) {
      if (plan_mismatches < 5) {
        std::printf("  RANDOMIZED PLAN MISMATCH trial %d: %s\n", trial, diff.c_str());
      }
      ++plan_mismatches;
    }

    // 2) measure_stream_arena cross-check (both with trial's optimize_wb_overlap and with optimize_wb_overlap=false)
    const auto ref_s1 = ref_baseline::measure_stream_arena(m, wp, wr, opt);
    const auto cur_s1 = plan::measure_stream_arena(m, wp, wr, opt);
    if (!sizes_equal(ref_s1, cur_s1)) {
      if (measure_mismatches < 5) {
        std::printf("  RANDOMIZED MEASURE(1) MISMATCH trial %d: arena %llu vs %llu\n", trial,
                    (unsigned long long)ref_s1.arena_bytes, (unsigned long long)cur_s1.arena_bytes);
      }
      ++measure_mismatches;
    }
    auto pricing_opt = opt;
    pricing_opt.optimize_wb_overlap = false;
    pricing_opt.compute_legacy_vmm = false;
    pricing_opt.decode_layout = nullptr;
    const auto ref_s2 = ref_baseline::measure_stream_arena(m, wp, wr, pricing_opt);
    const auto cur_s2 = plan::measure_stream_arena(m, wp, wr, pricing_opt);
    if (!sizes_equal(ref_s2, cur_s2)) {
      if (measure_mismatches < 5) {
        std::printf("  RANDOMIZED MEASURE(pricing) MISMATCH trial %d: arena %llu vs %llu\n", trial,
                    (unsigned long long)ref_s2.arena_bytes, (unsigned long long)cur_s2.arena_bytes);
      }
      ++measure_mismatches;
    }

    // 3) Verify validator agrees identically on ref vs cur.
    if (cur_p.valid && opt.object_kind_mask != ~0u) {
      std::string rerr, cerr;
      const bool rval = plan::validate_stream_arena(m, wp, wr, ref_p, &rerr);
      const bool cval = plan::validate_stream_arena(m, wp, wr, cur_p, &cerr);
      if (rval != cval || rerr != cerr) {
        if (validate_failures < 5) {
          std::printf("  RANDOMIZED VALIDATE PARITY FAIL trial %d: ref=%d(%s) vs cur=%d(%s)\n", trial, int(rval),
                      rerr.c_str(), int(cval), cerr.c_str());
        }
        ++validate_failures;
      }
    }
  }

  // ---- 3. 150 walk()-generated randomized manifests (full end-to-end walk + arena + validate_stream_arena parity)
  constexpr int kWalkTrials = 150;
  int walk_plan_mismatches = 0;
  int walk_measure_mismatches = 0;
  int walk_validate_failures = 0;
  for (int trial = 0; trial < kWalkTrials; ++trial) {
    ResourceManifest m;
    const int n_layers = next_int(2, 5);
    const int n_exp = next_int(4, 16);
    const int n_passes = next_int(1, 2);
    std::vector<int> dense(static_cast<size_t>(n_layers)), kv(static_cast<size_t>(n_layers));
    std::vector<std::vector<int>> exps(static_cast<size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      ResourceObject d;
      d.name = "L" + std::to_string(l) + "_d";
      d.kind = ObjectKind::dense_weights;
      d.owner = {OwnerKind::layer, l};
      d.bytes = uint64_t(next_int(2, 12)) * 1024ull;
      dense[size_t(l)] = m.add_object(std::move(d));

      ResourceObject k;
      k.name = "L" + std::to_string(l) + "_kv";
      k.kind = ObjectKind::kv_exact;
      k.owner = {OwnerKind::visit, l};
      k.persistent = true;
      k.bytes = uint64_t(next_int(2, 8)) * 1024ull;
      kv[size_t(l)] = m.add_object(std::move(k));

      for (int e = 0; e < n_exp; ++e) {
        ResourceObject eo;
        eo.name = "L" + std::to_string(l) + "_e" + std::to_string(e);
        eo.kind = ObjectKind::expert_group;
        eo.owner = {OwnerKind::layer, l};
        eo.part = e;
        eo.expert_first = uint32_t(e);
        eo.expert_count = 1;
        eo.bytes = uint64_t(next_int(1, 8)) * 512ull;
        exps[size_t(l)].push_back(m.add_object(std::move(eo)));
      }
    }
    for (int pass = 0; pass < n_passes; ++pass) {
      for (int l = 0; l < n_layers; ++l) {
        ResourceStep s_attn;
        s_attn.kind = StepKind::layer;
        s_attn.name = "p" + std::to_string(pass) + "_l" + std::to_string(l) + "_a";
        s_attn.visit = pass * n_layers + l;
        s_attn.physical_layer = l;
        s_attn.workspace_carry_bytes = uint64_t(next_int(0, 16)) * 512ull;
        s_attn.uses.push_back({dense[size_t(l)], 0, m.objects[size_t(dense[size_t(l)])].bytes, Access::read, 0, 0, 0, 0});
        const uint64_t kb = m.objects[size_t(kv[size_t(l)])].bytes;
        const uint64_t kw = next_bool(50) ? kb : kb / 2;
        s_attn.uses.push_back({kv[size_t(l)], 0, kb, Access::read_write, kw, 0, 0, kb - kw});
        m.steps.push_back(std::move(s_attn));

        ResourceStep s_moe;
        s_moe.kind = StepKind::layer;
        s_moe.name = "p" + std::to_string(pass) + "_l" + std::to_string(l) + "_m";
        s_moe.visit = pass * n_layers + l;
        s_moe.physical_layer = l;
        s_moe.workspace_carry_bytes = uint64_t(next_int(0, 20)) * 512ull;
        for (int oid : exps[size_t(l)]) {
          s_moe.uses.push_back({oid, 0, m.objects[size_t(oid)].bytes, Access::read, 0, 0, 0, 0});
        }
        m.steps.push_back(std::move(s_moe));
      }
    }
    plan::WalkPlan wp = plan::floor_plan(m);
    wp.pull_ahead = next_int(1, 2);
    wp.host_pageable.assign(m.objects.size(), 0);
    for (size_t i = 0; i < m.objects.size(); ++i) {
      if (next_bool(35)) wp.keep[i] = plan::Keep::resident;
      else if (next_bool(10) && m.objects[i].kind != ObjectKind::kv_exact) wp.keep[i] = plan::Keep::host_read;
      wp.host_pageable[i] = next_bool(45) ? 1 : 0;
    }
    const plan::WalkResult wr = plan::walk(m, wp);
    if (!wr.valid) continue;

    plan::PoolLayout dec;
    const bool use_dec = next_bool(60);
    if (use_dec) {
      plan::PoolLayoutRequest dreq;
      for (const ResourceObject& o : m.objects) {
        if (o.kind != ObjectKind::kv_exact && wp.keep[size_t(o.id)] == plan::Keep::streamed && next_bool(80)) {
          dreq.objects.push_back(o.id);
        }
      }
      dec = plan::build_pool_layout(m, dreq);
    }

    plan::StreamArenaOptions opt;
    opt.alignment_bytes = aligns[next_int(0, 4)];
    opt.coalesce_adjacent_experts = next_bool(80);
    opt.strategy =
        next_bool(80) ? plan::StreamArenaStrategy::largest_first : plan::StreamArenaStrategy::step_order_first_fit;
    opt.include_workspace = next_bool(80);
    opt.optimize_wb_overlap = next_bool(60);
    opt.compute_legacy_vmm = next_bool(40);
    opt.carried_prefill_bytes = next_bool(40) ? uint64_t(next_int(1, 8)) * 256ull : 0;
    if (use_dec && dec.valid) opt.decode_layout = &dec;

    const auto ref_p = ref_baseline::plan_stream_arena(m, wp, wr, opt);
    const auto cur_p = plan::plan_stream_arena(m, wp, wr, opt);
    std::string diff;
    if (!plans_equal(ref_p, cur_p, &diff)) {
      if (walk_plan_mismatches < 5) std::printf("  WALK PLAN MISMATCH trial %d: %s\n", trial, diff.c_str());
      ++walk_plan_mismatches;
    }
    auto pricing = opt;
    pricing.optimize_wb_overlap = false;
    pricing.decode_layout = nullptr;
    if (!sizes_equal(ref_baseline::measure_stream_arena(m, wp, wr, pricing),
                     plan::measure_stream_arena(m, wp, wr, pricing)) ||
        !sizes_equal(ref_baseline::measure_stream_arena(m, wp, wr, opt), plan::measure_stream_arena(m, wp, wr, opt))) {
      ++walk_measure_mismatches;
    }
    std::string verr;
    if (!cur_p.valid || !plan::validate_stream_arena(m, wp, wr, cur_p, &verr)) {
      if (walk_validate_failures < 5) std::printf("  WALK VALIDATE FAIL trial %d: %s\n", trial, verr.c_str());
      ++walk_validate_failures;
    }
  }
  // ---- 4. Targeted stress test: > 24 fragmented non-touching holes per step (SmallIntervals inline -> heap ->
  // lower_bound + bridging merges) AND >= 320 blocks with repeated byte sizes + mixed durations (LSD radix + k1 tie-break).
  {
    ResourceManifest m;
    const int n_steps = 8;
    m.steps.resize(size_t(n_steps));
    for (int s = 0; s < n_steps; ++s) {
      m.steps[size_t(s)].kind = StepKind::layer;
      m.steps[size_t(s)].name = "s" + std::to_string(s);
    }
    plan::WalkResult wr;
    wr.valid = true;
    wr.steps.resize(size_t(n_steps));
    // Create 320 dense objects: unaligned sizes (leaving alignment padding holes so step_occ spills past 4 & 16
    // non-touching intervals!), mixed durations (0, 1, 2, 3), repeated identical sizes, and wide byte ranges.
    for (int i = 0; i < 320; ++i) {
      ResourceObject o;
      o.name = "frag_" + std::to_string(i);
      o.kind = ObjectKind::dense_weights;
      o.owner = {OwnerKind::layer, i};
      if (i < 80) {
        // Odd unaligned sizes (500 B under 256-byte align leaves [500, 512) hole per block -> 20+ disjoint intervals!)
        o.bytes = 500ull + uint64_t(i % 4) * 256ull;
      } else if (i < 240) {
        // Identical sizes across varying durations & steps to stress equal-k0 tie-breaking in radix sort.
        o.bytes = 1024ull * uint64_t(1 + (i % 5));
      } else {
        // Large varied multi-byte sizes (up to ~64 MiB) to exercise multiple radix byte passes.
        o.bytes = (uint64_t(i - 239) << 18) + uint64_t((i * 131) & 0xFF);
      }
      const int oid = m.add_object(std::move(o));
      const int L = i % n_steps;
      const int dur = (i * 3) % 4;
      const int R = std::min(n_steps - 1, L + dur);
      const plan::Piece p{oid, 0, m.objects[size_t(oid)].bytes, 0};
      if (L == 0 && (i % 2 == 0)) {
        wr.pull_before_first.push_back(p);
      } else {
        wr.steps[size_t(L)].pull_for_next.push_back(p);
      }
      wr.steps[size_t(R)].release.push_back(p);
    }
    for (int s = 0; s < n_steps; ++s) wr.steps[size_t(s)].workspace_bytes = 777ull + uint64_t(s) * 1024ull;
    plan::WalkPlan wp;
    wp.keep.assign(m.objects.size(), plan::Keep::streamed);

    int frag_mismatches = 0;
    for (uint64_t align : {uint64_t(1), uint64_t(256), uint64_t(4096)}) {
      for (bool wb : {false, true}) {
        plan::StreamArenaOptions opt;
        opt.alignment_bytes = align;
        opt.optimize_wb_overlap = wb;
        const auto ref_p = ref_baseline::plan_stream_arena(m, wp, wr, opt);
        const auto cur_p = plan::plan_stream_arena(m, wp, wr, opt);
        std::string diff;
        if (!plans_equal(ref_p, cur_p, &diff) ||
            !sizes_equal(ref_baseline::measure_stream_arena(m, wp, wr, opt),
                         plan::measure_stream_arena(m, wp, wr, opt))) {
          std::printf("  FRAG/RADIX MISMATCH (align=%llu, wb=%d): %s\n", (unsigned long long)align, int(wb),
                      diff.c_str());
          ++frag_mismatches;
        }
      }
    }
    check(frag_mismatches == 0,
          "fragmented heap-spill (>20 intervals/step) + 320-block radix tie-break 100% bit-exact");
  }

  std::printf("  Cross-check %d synthetic + %d walk() manifests (long_span=%d, wb=%d, promo=%d, unsorted_exp=%d): "
              "plan_mismatches=%d+%d, measure_mismatches=%d+%d, validate_failures=%d+%d\n",
              kTrials, kWalkTrials, long_span_trials, wb_trials, promo_trials, unsorted_expert_trials, plan_mismatches,
              walk_plan_mismatches, measure_mismatches, walk_measure_mismatches, validate_failures,
              walk_validate_failures);
  check(plan_mismatches == 0 && walk_plan_mismatches == 0,
        "750 randomized manifests: plan_stream_arena 100% bit-exact vs pre-change reference");
  check(measure_mismatches == 0 && walk_measure_mismatches == 0,
        "750 randomized manifests: measure_stream_arena 100% bit-exact vs pre-change reference");
  check(validate_failures == 0 && walk_validate_failures == 0,
        "randomized manifests pass validate_stream_arena and validator parity");
  check(long_span_trials > 50 && wb_trials > 200 && promo_trials > 200 && unsorted_expert_trials > 100,
        "randomized suite thoroughly exercises long-span, write-back, promotion, and unsorted experts");
}

// Realistic 40-layer x 256-expert MoE case with 50% randomly scattered Keep::resident + 50% Keep::streamed experts
// (breaking each layer's 256 experts into ~64 non-contiguous runs -> ~2,560-5,120+ expert blocks across 166/329 steps).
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

void test_scattered_moe_scale_benchmark() {
  struct BenchShape {
    const char* name;
    int n_passes, steps_per_layer, edge_front, edge_back, want_steps;
  };
  const BenchShape shapes[] = {
      {"40Lx256E 50%res/50%str 166 steps", 1, 4, 3, 3, 166},
      {"40Lx256E 50%res/50%str 329 steps", 2, 4, 5, 4, 329},
  };
  constexpr int kMeasureCalls = 40;
  for (const BenchShape& sh : shapes) {
    const MoeScaleCase c = build_scattered_moe_scale_case(sh.n_passes, sh.steps_per_layer, sh.edge_front, sh.edge_back);
    check(int(c.m.steps.size()) == sh.want_steps && c.wr.valid && c.dec.valid,
          std::string("scattered MoE scale case builds (") + sh.name + ")");

    // 1) measure_stream_arena x 40 calls (as in UnifiedPlanner::plan() candidate search loop)
    plan::StreamArenaOptions mopt;
    mopt.optimize_wb_overlap = false;
    mopt.compute_legacy_vmm = false;
    const plan::StreamArenaSize ref_sz = ref_baseline::measure_stream_arena(c.m, c.wp, c.wr, mopt);
    const plan::StreamArenaSize cur_sz = plan::measure_stream_arena(c.m, c.wp, c.wr, mopt);
    check(sizes_equal(ref_sz, cur_sz), std::string("scattered MoE measure_stream_arena bit-exact (") + sh.name + ")");

    // Warmup 1 call each, then time 40 calls.
    volatile uint64_t sink = 0;
    const auto tm_ref0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kMeasureCalls; ++i) sink += ref_baseline::measure_stream_arena(c.m, c.wp, c.wr, mopt).arena_bytes;
    const double ref_m40_ms = ms_since(tm_ref0);

    const auto tm_cur0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kMeasureCalls; ++i) sink += plan::measure_stream_arena(c.m, c.wp, c.wr, mopt).arena_bytes;
    const double cur_m40_ms = ms_since(tm_cur0);
    (void)sink;

    // 2) plan_stream_arena with decode_layout & optimize_wb_overlap=true
    plan::StreamArenaOptions popt;
    popt.optimize_wb_overlap = true;
    popt.compute_legacy_vmm = false;
    popt.decode_layout = &c.dec;

    double ref_plan_ms = 1e30, cur_plan_ms = 1e30;
    plan::StreamArenaPlan ref_ap, cur_ap;
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      ref_ap = ref_baseline::plan_stream_arena(c.m, c.wp, c.wr, popt);
      ref_plan_ms = std::min(ref_plan_ms, ms_since(t0));
    }
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      cur_ap = plan::plan_stream_arena(c.m, c.wp, c.wr, popt);
      cur_plan_ms = std::min(cur_plan_ms, ms_since(t0));
    }

    std::string diff, verr;
    check(plans_equal(ref_ap, cur_ap, &diff),
          std::string("scattered MoE plan_stream_arena bit-exact (") + sh.name + "): " + diff);
    check(cur_ap.valid && plan::validate_stream_arena(c.m, c.wp, c.wr, cur_ap, &verr),
          std::string("scattered MoE plan validates (") + sh.name + "): " + verr);

    const int promoted = count_at_decode_slot(c.m, cur_ap, c.dec);
    std::printf("  Bench %-34s | copies=%5llu->%4llu | measure x40: %6.2f ms -> %5.2f ms (%5.1fx, %.3f ms/call) | "
                "plan(prom+wb): %6.2f ms -> %5.2f ms (%5.1fx, prom=%d)\n",
                sh.name, (unsigned long long)cur_ap.raw_pull_pieces, (unsigned long long)cur_ap.coalesced_pull_copies,
                ref_m40_ms, cur_m40_ms, ref_m40_ms / std::max(cur_m40_ms, 1e-6), cur_m40_ms / double(kMeasureCalls),
                ref_plan_ms, cur_plan_ms, ref_plan_ms / std::max(cur_plan_ms, 1e-6), promoted);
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
  test_ref_cross_check_randomized_and_refusals();
  test_scattered_moe_scale_benchmark();

  if (argc > 2 && argv[2][0] != '\0') {
    run_real_model_suite(plans_dir, argv[2]);
  }
  return flyx::test::finish("stream_arena_test");
}
