// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Tests for the static streaming-arena memory planner (core/plan/stream_arena.{h,cpp}):
//   * lifetime extraction (pull_before_first, pull_for_next with pull_ahead, allocate, release, looped re-pulls);
//   * zero address overlap among simultaneously live lifetimes, 256-byte alignment, arena_bytes >= peak lower bound;
//   * coalescing of adjacent same-layer experts in ascending model order at group sizes 1, 8, and scattered subsets;
//   * negative validation checks;
//   * real Inkling-2-Mini-NVFP4.gguf suite (when argv[2] is passed): 32K ring-2 Mode A & Mode B, 32K sub-8192 floor,
//     and decode g=1 with scattered hot experts (CPU only).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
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

  if (argc > 2 && argv[2][0] != '\0') {
    run_real_model_suite(plans_dir, argv[2]);
  }
  return flyx::test::finish("stream_arena_test");
}
