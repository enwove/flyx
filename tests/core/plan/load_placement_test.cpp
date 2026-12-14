// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/load_placement.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::Access;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;

namespace {

constexpr uint64_t MiB = 1ull << 20;

struct Fixture {
  ResourceManifest manifest;
  std::unordered_map<uint64_t, uint64_t> capacity;
  std::unordered_set<uint64_t> off_gpu, pinned;
  plan::ExpertHeatTable heat;
  std::map<int, int> experts;
  plan::LoadPlacementInput input{manifest, capacity, off_gpu, pinned, heat, experts};

  uint64_t add(ObjectKind kind, uint64_t bytes, int layer = 0) {
    interfaces::ResourceObject o;
    o.owner = {kind == ObjectKind::dense_weights || kind == ObjectKind::expert_group ? OwnerKind::layer
                                                                                     : OwnerKind::model,
               kind == ObjectKind::dense_weights || kind == ObjectKind::expert_group ? layer : 0};
    o.part = int(manifest.objects.size());
    o.kind = kind;
    o.bytes = bytes;
    if (kind == ObjectKind::expert_group) {
      o.expert_first = experts[layer]++;
      o.expert_count = 1;
    }
    int id = manifest.add_object(o);
    interfaces::ResourceStep step;
    step.rows = 1;
    step.uses = {{id, 0, bytes, Access::read}};
    manifest.steps.push_back(step);
    const auto key = manifest.objects.back().key;
    capacity[key] = bytes;
    return key;
  }

  plan::LoadPlacement solve(const plan::UnifiedPlan* decode = nullptr) {
    return plan::plan_load_placement(input, decode);
  }
};

void test_load_reservation() {
  flyx_resource_plan flat{};
  flat.host_peak_bytes = 100;
  flat.stream_arena_bytes = 16;
  plan::set_load_reservation(flat, nullptr, 64);
  check(flat.phase == 2 && flat.host_peak_bytes == 100 && flat.stream_arena_bytes == 64,
        "reserve VA to cover the decode pool");
  const plan::LoadReservation hand{0, 12, 128};
  plan::set_load_reservation(flat, &hand, 64);
  check(!flat.host_peak_bytes && flat.stream_arena_bytes == 128, "hand plan overrides even with zero pinned bytes");
}

void test_decode_keys() {
  Fixture f;
  const auto cold = f.add(ObjectKind::expert_group, MiB);
  const auto hot = f.add(ObjectKind::expert_group, MiB);
  std::vector<double> prior{1, 100};
  f.heat.set_layer_prior(0, prior);
  auto walk = plan::floor_plan(f.manifest);
  walk.keep = {plan::Keep::resident, plan::Keep::host_read};
  auto keys = plan::load_decode_keys(f.manifest, walk, &f.heat);
  check(keys.pinned.size() == 1 && keys.pinned.count(cold) && keys.off_gpu == keys.pinned,
        "only the cold group needs pinned storage after ranking");
  keys = plan::load_decode_keys(f.manifest, walk, nullptr);
  check(keys.pinned.size() == 1 && keys.pinned.count(hot) && keys.off_gpu == keys.pinned,
        "an explicit layout keeps the requested group on the device");
  walk.host_tier = {FLYX_RES_HOST_NONE, FLYX_RES_HOST_PAGEABLE};
  keys = plan::load_decode_keys(f.manifest, walk, nullptr);
  check(keys.pinned.empty() && keys.off_gpu.count(hot), "staged host reads are off-device without requiring pins");
  plan::UnifiedPlan decode;
  decode.manifest = std::make_shared<ResourceManifest>(f.manifest);
  decode.walk_plan = walk;
  decode.host_read_keys.insert(hot);
  f.pinned.insert(hot);
  decode.update_pinned_reads(f.pinned);
  check(f.pinned.empty(), "a final spill clears the preliminary decode pin");
}

void test_monotonic_dual_and_single_copy_split() {
  // 2-layer model: drafter (4M), head (4M), layer 0 dense+expert (4M+4M), layer 1 dense+expert (4M+4M),
  // plus a host-only cold expert on layer 0 (4M).
  Fixture f;
  const auto drafter = f.add(ObjectKind::drafter_weights, 4 * MiB);
  const auto head = f.add(ObjectKind::head_weights, 4 * MiB);
  const auto d0 = f.add(ObjectKind::dense_weights, 4 * MiB, 0);
  const auto e0_hot = f.add(ObjectKind::expert_group, 4 * MiB, 0);
  const auto e0_cold = f.add(ObjectKind::expert_group, 4 * MiB, 0);
  const auto d1 = f.add(ObjectKind::dense_weights, 4 * MiB, 1);
  const auto e1_hot = f.add(ObjectKind::expert_group, 4 * MiB, 1);

  plan::UnifiedPlan dec;
  dec.ok = true;
  dec.phase = 1;
  dec.resident_keys = {drafter, head, d0, e0_hot, d1, e1_hot};  // 24 MiB on GPU; e0_cold (4M) host-only

  // Max single-layer weight = layer 0 (d0 + e0_hot + e0_cold = 12M).
  // With pinned_bytes = 28M: host_only (4M) + headroom (12M) = 16M => D_dual = 12M!
  // Monotonic eviction order from offset 0: drafter (4M) -> head (4M) -> layer 1 e1_hot (4M) | layer 1 d1 -> layer 0.
  f.input.budgets = {64 * MiB, 28 * MiB, 128 * MiB};
  auto r = f.solve(&dec);
  check(r.error.empty() && r.direct_weights == 6 && r.dual_copy_weights == 3 && r.single_copy_keys.size() == 3,
        "monotonic split assigns exactly D_dual=12M prefix as dual-copy and remaining 3 as single-copy: " + r.error);
  check(r.dual_copy_keys.count(drafter) && r.dual_copy_keys.count(head) && r.dual_copy_keys.count(e1_hot),
        "dual-copy prefix covers drafter -> head -> tail layer 1 first");
  check(r.single_copy_keys.count(d1) && r.single_copy_keys.count(e0_hot) && r.single_copy_keys.count(d0),
        "early layer 0 and remaining suffix stay single-copy on GPU (zero VRAM/4 fixed lock)");
  check(!r.pageable.count(e0_cold) && r.pageable.count(e0_hot),
        "host-only cold expert stays pinned; single-copy expert seeds pageable spill home");

  // Verify apply_load_ownership stamps both dual-copy prefix and single-copy suffix (even if decode walk flipped
  // non-expert weights to keep_host_for_streaming).
  auto dec_wp = plan::floor_plan(f.manifest);
  dec_wp.keep.assign(f.manifest.objects.size(), plan::Keep::resident);
  dec_wp.keep[4] = plan::Keep::host_read;  // e0_cold
  dec_wp.ownership.assign(f.manifest.objects.size(), plan::OwnershipPolicy::keep_host_for_streaming);
  plan::apply_load_ownership(f.manifest, r.dual_copy_keys, r.single_copy_keys, &dec_wp);
  check(dec_wp.ownership[0] == plan::OwnershipPolicy::keep_host_for_streaming &&
            dec_wp.moves_off_device_in_other_phase[0] == 1 &&
            dec_wp.ownership[1] == plan::OwnershipPolicy::keep_host_for_streaming &&
            dec_wp.ownership[6] == plan::OwnershipPolicy::keep_host_for_streaming &&
            dec_wp.ownership[2] == plan::OwnershipPolicy::single_copy &&
            dec_wp.ownership[3] == plan::OwnershipPolicy::single_copy &&
            dec_wp.ownership[5] == plan::OwnershipPolicy::single_copy,
        "apply_load_ownership keeps dual-copy prefix mirrors alive and enforces single-copy on suffix");

  // Optional W_max cap bounds D_dual cleanly even when RAM is plentiful.
  f.input.budgets = {64 * MiB, 128 * MiB, 256 * MiB};
  f.input.dual_copy_cap_bytes = 8 * MiB;
  auto capped = f.solve(&dec);
  check(capped.error.empty() && capped.dual_copy_weights == 2 && capped.dual_copy_keys.count(drafter) &&
            capped.dual_copy_keys.count(head),
        "dual_copy_cap_bytes limits dual-copy prefix to drafter + head");

  // Explicit pinned_host_mb = 0 sets D_dual = 0 and spills only host-only weights to pageable.
  f.input.dual_copy_cap_bytes = 0;
  f.input.explicit_pinned_mb = 0;
  auto zero_pin = f.solve(&dec);
  check(zero_pin.error.empty() && zero_pin.direct_weights == 6 && zero_pin.dual_copy_weights == 0 &&
            zero_pin.spilled == 1 && zero_pin.pageable.count(e0_cold),
        "pinned_host_mb=0 keeps all GPU decode weights single-copy and spills only host-only cold weights");

  // Large GPU-only prefill scratch (row_result / feature_tap, Access::write -> Keep::lent) and max_ctx kv_exact do not
  // wipe out D_dual or trim offset-0 drafter/head weights ahead of MoE experts.
  f.input.explicit_pinned_mb = -1;
  f.input.full_device_kv = true;
  const auto kv = f.add(ObjectKind::kv_exact, 48 * MiB);
  (void)f.add(ObjectKind::row_result, 64 * MiB);
  f.manifest.steps.back().uses.back().access = Access::write;
  (void)f.add(ObjectKind::feature_tap, 64 * MiB);
  f.manifest.steps.back().uses.back().access = Access::write;
  dec.resident_keys.insert(kv);
  f.input.budgets = {20 * MiB, 28 * MiB, 128 * MiB};  // fits 5 of 6 weights (20M) once max_ctx KV is excluded
  auto tight = f.solve(&dec);
  check(tight.error.empty() && tight.direct_weights == 5 && tight.dual_copy_weights >= 2 &&
            tight.dual_copy_keys.count(drafter) && tight.dual_copy_keys.count(head),
        "GPU row_result/feature_tap do not zero D_dual and tight VRAM trims an expert instead of drafter/head: " +
            tight.error);

  // An LBL manifest reserving extra pinned headroom trims dual-copy prefix before spilling host-only weights.
  ResourceManifest lbl = f.manifest;
  interfaces::ResourceObject lbl_scratch;
  lbl_scratch.owner = {OwnerKind::model, 0};
  lbl_scratch.part = int(lbl.objects.size());
  lbl_scratch.kind = ObjectKind::row_result;
  lbl_scratch.bytes = 16 * MiB;
  const int lbl_sid = lbl.add_object(lbl_scratch);
  interfaces::ResourceStep lbl_step;
  lbl_step.rows = 1;
  lbl_step.uses = {{lbl_sid, 0, lbl_scratch.bytes, Access::read}};
  lbl.steps.push_back(lbl_step);
  f.input.lbl_manifest = &lbl;
  f.input.budgets = {64 * MiB, 28 * MiB, 128 * MiB};  // 4M host-only + 16M lbl_headroom => D_dual <= 8M, 0 spilled
  auto with_lbl = f.solve(&dec);
  check(with_lbl.error.empty() && with_lbl.spilled == 0 && with_lbl.dual_copy_weights <= 2,
        "lbl_manifest shrinks dual-copy prefix before spilling host-only weights: " + with_lbl.error);
  f.input.lbl_manifest = nullptr;
}

void test_kv_follows_decode_without_quarter_rule() {
  Fixture kv;
  const auto kv_key = kv.add(ObjectKind::kv_exact, 24 * MiB);
  kv.add(ObjectKind::recurrent_state, MiB);
  kv.input.full_device_kv = true;
  kv.input.budgets = {32 * MiB, 64 * MiB, 128 * MiB};

  plan::UnifiedPlan dec;
  dec.ok = true;
  dec.phase = 1;
  dec.resident_keys = {kv_key};
  // Even though kv_exact (24M) > device_total/4 (8M), it follows decode_plan instead of an arbitrary quarter cliff.
  auto res = kv.solve(&dec);
  check(res.error.empty() && res.plan.keep[0] == plan::Keep::resident && res.plan.keep[1] == plan::Keep::resident,
        "kv_exact follows decode_plan residency without arbitrary device_total/4 cliff");

  dec.resident_keys.clear();
  res = kv.solve(&dec);
  check(res.error.empty() && res.plan.keep[0] != plan::Keep::resident && res.plan.host_pageable[0] &&
            res.plan.keep[1] == plan::Keep::resident,
        "kv_exact offloaded in decode_plan stays pageable while recurrent_state stays resident");
}

void test_host_tiers_and_caps() {
  Fixture f;
  for (int i = 0; i < 12; ++i) f.add(ObjectKind::expert_group, 4 * MiB);
  const auto first = f.manifest.objects.front().key;
  const auto last = f.manifest.objects.back().key;
  f.pinned.insert(first);
  std::vector<double> prior(12, 1);
  prior.back() = 100;
  f.heat.set_layer_prior(0, prior);
  f.input.budgets = {256 * MiB, 32 * MiB, 128 * MiB};

  // Without decode_plan (legacy fallback): spills coldest host-only experts to fit pin_cap, preserving protected pin.
  auto r = f.solve(nullptr);
  check(r.error.empty() && r.spilled >= 4 && r.walk.host_peak_bytes <= 32 * MiB && r.pageable.count(last) &&
            !r.pageable.count(first) && r.pinned.count(first),
        "fallback spill fits exact pin_cap while preserving protected host-read keys: " + r.error);

  // Phase-2 unmapped max-width VA workspace does not reject valid physical GPU placement.
  plan::UnifiedPlan dec;
  dec.ok = true;
  dec.phase = 1;
  dec.resident_keys = {last};
  f.manifest.steps[0].workspace_carry_bytes = f.input.budgets.device_bytes;
  r = f.solve(&dec);
  check(r.error.empty() && r.direct_weights == 1 && r.plan.keep.back() == plan::Keep::resident,
        "phase-2 unmapped VA workspace does not reject valid physical load placement: " + r.error);
  f.manifest.steps[0].workspace_carry_bytes = 0;

  // Explicit pinned_host_mb tightens even protected decode keys.
  for (const auto& o : f.manifest.objects) f.pinned.insert(o.key);
  f.input.explicit_pinned_mb = 24;
  r = f.solve(nullptr);
  check(r.error.empty() && r.walk.host_peak_bytes <= 24 * MiB && r.pageable.size() >= 6,
        "explicit pinned limit bounds protected keys: " + r.error);
  check(plan::pinned_budget_limit(10 * MiB, 24) == 10 * MiB && plan::pinned_budget_limit(0, 24) == 24 * MiB,
        "pinned_budget_limit tightens system quote and applies when unknown");

  // Impossible RAM bill fails cleanly without mutating input.
  f.input.explicit_pinned_mb = -1;
  f.input.budgets.ram_bytes = 1;
  r = f.solve(nullptr);
  check(r.error.find("RAM") != std::string::npos && f.pinned.size() == 12,
        "spilling cannot hide an impossible total RAM bill or mutate the input: " + r.error);
}

void test_manual_projection() {
  Fixture f;
  const auto a = f.add(ObjectKind::dense_weights, MiB);
  const auto b = f.add(ObjectKind::dense_weights, MiB);
  f.off_gpu.insert(b);
  f.pinned.insert(b);
  ResourceManifest reverse;
  reverse.add_object(f.manifest.objects[1]);
  reverse.add_object(f.manifest.objects[0]);
  auto wp = plan::floor_plan(reverse);
  wp.keep.assign(2, plan::Keep::resident);
  wp.host_pageable = {1, 0};
  wp.pull_ahead = 3;
  wp.stage_ahead = 2;
  const auto hand = plan::hand_load_placement(reverse, wp, true, f.off_gpu);
  f.input.hand = &hand;
  auto r = f.solve();
  check(r.error.empty() && hand.resident.count(a) && !hand.resident.count(b) &&
            r.plan.keep[0] == plan::Keep::resident && r.plan.keep[1] != plan::Keep::resident &&
            !r.plan.host_pageable[1] && r.plan.moves_off_device_in_other_phase[1] && r.plan.pull_ahead == 3 &&
            r.plan.stage_ahead == 2,
        "manual load uses stable keys and decode facts: " + r.error);

  Fixture fexp;
  const auto e0 = fexp.add(ObjectKind::expert_group, MiB);
  const auto e1 = fexp.add(ObjectKind::expert_group, MiB);
  auto ewp = plan::floor_plan(fexp.manifest);
  ewp.keep.assign(2, plan::Keep::resident);
  const auto ehand = plan::hand_load_placement(fexp.manifest, ewp, true, fexp.off_gpu);
  fexp.input.hand = &ehand;
  const auto er = fexp.solve();
  check(er.error.empty() && er.single_copy_experts && er.plan.ownership.size() == 2 &&
            er.plan.ownership[0] == plan::OwnershipPolicy::single_copy &&
            er.plan.ownership[1] == plan::OwnershipPolicy::single_copy && er.walk.held_peak_bytes <= 2 * MiB &&
            ehand.resident.count(e0) && ehand.resident.count(e1),
        "manual load packs resident expert_groups as single_copy inside shared pool: " + er.error);
}

}  // namespace

int main() {
  test_load_reservation();
  test_decode_keys();
  test_monotonic_dual_and_single_copy_split();
  test_kv_follows_decode_without_quarter_rule();
  test_host_tiers_and_caps();
  test_manual_projection();
  return test::finish("load_placement");
}
