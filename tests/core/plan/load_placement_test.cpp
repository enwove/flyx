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

void test_load_prefill_policy() {
  using plan::InitialPrefill;
  using plan::LoadPrefillAction;
  check(plan::load_prefill_rows({0, 8192, 0, 0, 128, 4096}) == 4096 &&
            plan::load_prefill_rows({0, 8192, 0, 6010, 128, 4096}) == 5888,
        "an aligned explicit load limit overrides the seeded width");
  plan::UnifiedPlan p;
  p.ok = true;
  p.phase = 0;
  p.shape.rows = 512;
  p.held_peak_bytes = 64;
  check(plan::initial_prefill(p, true, 512, 32) == InitialPrefill::place, "timing only seeds placement");
  check(plan::initial_prefill(p, false, 512, 32) == InitialPrefill::skip, "target exceeds estimated pool");
  check(plan::initial_prefill(p, false, 1024, 64) == InitialPrefill::place, "wrong width cannot be reused");
  check(plan::initial_prefill(p, false, 512, 0) == InitialPrefill::retain && !plan::fits_decode_pool(p, 0),
        "a missing estimate differs from a measured zero");
  constexpr uint64_t gib = 1ull << 30;
  check(plan::load_prefill_action(&p, false, 64, gib, gib) == LoadPrefillAction::reuse,
        "an exact fit needs no headroom to solve again");
  check(plan::load_prefill_action(&p, true, 64, 0, gib) == LoadPrefillAction::solve &&
            plan::load_prefill_action(&p, false, 63, 0, 0) == LoadPrefillAction::solve,
        "changed sizes or a smaller pool require a new solve");
  check(plan::load_prefill_action(nullptr, false, 64, gib + 1, gib) == LoadPrefillAction::decode &&
            plan::load_prefill_action(&p, true, 64, 1, gib) == LoadPrefillAction::decode,
        "insufficient pinned headroom keeps decode even when usage exceeds the cap");
  flyx_resource_plan flat{};
  flat.host_peak_bytes = 100;
  flat.stream_arena_bytes = 16;
  p.walk_result.valid = true;
  p.walk_result.host_peak_bytes = 32;
  p.walk_result.stream_arena_bytes = 48;
  plan::set_load_reservation(flat, nullptr, &p, 64);
  check(flat.phase == 2 && flat.host_peak_bytes == 32 && flat.stream_arena_bytes == 64,
        "reserve the prefill pinned peak and cover the decode pool in VA");
  const plan::LoadReservation hand{0, 12, 128};
  plan::set_load_reservation(flat, &hand, &p, 64);
  check(!flat.host_peak_bytes && flat.stream_arena_bytes == 128, "hand plan overrides even with zero pinned bytes");
  p.phase = 1;
  check(plan::initial_prefill(p, true, 512, 0) == InitialPrefill::skip && !plan::fits_decode_pool(p, 64),
        "decode cannot serve as prefill");
}

void test_initial_expert_placement() {
  check(plan::load_prefill_rows({0, 8192, 38}) == 38 && plan::load_prefill_rows({0, 16, 38}) == 16,
        "keep the calibration width within the pass limit before a prompt is known");
  check(plan::load_prefill_rows({512, 8192, 38}) == 512 && plan::load_prefill_rows({512, 256, 38}) == 256,
        "a requested prefill chunk still takes precedence within the pass limit");
  check(plan::load_prefill_rows({0, 32768, 0}) == 16384 && plan::load_prefill_rows({0, 128, 0}) == 128,
        "loads without a calibration pass keep the default prefill width");
  ResourceManifest m;
  auto group = [](int part) {
    interfaces::ResourceObject o;
    o.name = "group " + std::to_string(part);
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, 0};
    o.part = part;
    o.bytes = 1024;
    o.expert_first = 4 * part;
    o.expert_count = 4;
    return o;
  };
  m.add_object(group(0));
  m.add_object(group(1));
  interfaces::ResourceStep st;
  st.rows = 16;
  st.workspace_carry_bytes = 512;
  st.uses = {{0, 0, 1024, Access::read}, {1, 0, 1024, Access::read}};
  m.steps.push_back(st);

  // The prefill refers to the same physical groups in reverse order.
  auto src = std::make_shared<ResourceManifest>();
  src->add_object(group(1));
  src->add_object(group(0));
  plan::UnifiedPlan pf;
  pf.ok = true;
  pf.manifest = src;
  pf.walk_plan.keep = {plan::Keep::resident, plan::Keep::streamed};
  const auto key = m.objects[1].key;
  std::unordered_map<uint64_t, uint64_t> capacities{{key, 1024}};
  plan::WalkOptions options{};
  auto run = [&](uint64_t bytes) {
    auto load = plan::floor_plan(m);
    const auto old = load;
    const auto n = plan::place_initial_experts(m, pf, capacities, options, bytes, load);
    if (!n) {
      check(load.keep == old.keep && load.ownership == old.ownership, "declined placement retains the load plan");
      return uint64_t(0);
    }
    check(n == 1 && load.keep[0] == old.keep[0] && load.keep[1] == plan::Keep::resident &&
              load.ownership[1] == plan::OwnershipPolicy::single_copy,
          "only the prefill's resident group goes directly to the device");
    const auto wr = plan::walk(m, load, options);
    check(wr.valid && wr.held_peak_bytes >= options.held_granule_bytes && wr.host_peak_bytes == 1024,
          "the load charges a whole device granule and only the other group on the host");
    // The step workspace and the other group's streaming arena are VA reservations only at load.
    check(wr.held_peak_bytes > options.held_granule_bytes, "serving the full pass needs more than packing it");
    return options.held_granule_bytes;
  };
  const uint64_t need = run(UINT64_MAX);
  check(need > 0 && run(need) == need && !run(need - 1), "recheck the exact device budget before committing");
  pf.walk_plan.keep[1] = plan::Keep::resident;
  capacities[m.objects[0].key] = 1024;
  {
    auto load = plan::floor_plan(m);
    const auto n = plan::place_initial_experts(m, pf, capacities, options, 2 * need - 1, load);
    check(n == 1 && load.keep[0] == plan::Keep::resident && load.keep[1] != plan::Keep::resident,
          "one byte short for two standalone mappings still places the first whole group");
    load = plan::floor_plan(m);
    check(plan::place_initial_experts(m, pf, capacities, options, 2 * need, load) == 2,
          "two complete mappings fit exactly");
    plan::WalkOptions packed = options;
    packed.pack_resident_weights_in_pool = true;
    load = plan::floor_plan(m);
    check(plan::place_initial_experts(m, pf, capacities, packed, need, load) == 2,
          "packed shared pool fits both 1024-byte groups inside one VMM granule");
  }
  pf.walk_plan.keep[1] = plan::Keep::streamed;
  // A resident that explicitly keeps a host mirror (moves_off_device_in_other_phase=1 + keep_host_for_streaming)
  // stays on the host instead of forcing single_copy; without a host mirror (single_copy or moves_off=0) it packs
  // directly to the device.
  pf.walk_plan.ownership = {plan::OwnershipPolicy::keep_host_for_streaming,
                            plan::OwnershipPolicy::keep_host_for_streaming};
  pf.walk_plan.moves_off_device_in_other_phase = {1, 0};
  check(!run(UINT64_MAX), "a resident that explicitly keeps a host mirror is not forced single_copy at load");
  pf.walk_plan.ownership = {plan::OwnershipPolicy::single_copy, plan::OwnershipPolicy::keep_host_for_streaming};
  check(run(UINT64_MAX) == need, "an explicit single_copy resident still packs directly to the device");
  pf.walk_plan.moves_off_device_in_other_phase.clear();
  pf.walk_plan.ownership = {plan::OwnershipPolicy::keep_host_for_streaming,
                            plan::OwnershipPolicy::keep_host_for_streaming};
  check(run(UINT64_MAX) == need, "a resident without a host mirror packs directly to the device");
  pf.walk_plan.ownership.clear();
  ++src->objects[0].expert_first;
  check(!run(UINT64_MAX), "same key, different range cannot be projected");
  --src->objects[0].expert_first;
  capacities[key]++;
  check(!run(UINT64_MAX), "a larger packed capacity may not use the smaller placement");
  capacities[key]--;
  pf.phase = 1;
  check(!run(UINT64_MAX), "no decode layout in place of a prefill");
  pf.phase = 0;
  pf.ok = false;
  check(!run(UINT64_MAX), "a refused prefill leaves the capacity-only load unchanged");
}

constexpr uint64_t MiB = 1ull << 20;

struct Fixture {
  ResourceManifest manifest;
  std::unordered_map<uint64_t, uint64_t> capacity;
  std::unordered_set<uint64_t> off_gpu, pinned;
  plan::ExpertHeatTable heat;
  std::map<int, int> experts;
  plan::LoadPlacementInput input{manifest, capacity, off_gpu, pinned, heat, experts};

  uint64_t add(ObjectKind kind, uint64_t bytes) {
    interfaces::ResourceObject o;
    o.owner = {OwnerKind::layer, 0};
    o.part = int(manifest.objects.size());
    o.kind = kind;
    o.bytes = bytes;
    if (kind == ObjectKind::expert_group) {
      o.expert_first = experts[0]++;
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

  plan::LoadPlacement solve() {
    return plan::plan_load_placement(input, plan::load_resident_keys(input), nullptr, 0);
  }
};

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

void test_fixed_residents() {
  check(plan::load_decode_context(65535) == 1 && plan::load_decode_context(65536) == 16384,
        "the same context seeds decode before and after packing");
  {
    Fixture bf;
    const plan::PrefillBudgets raw{12 * 1024 * MiB, 14 * 1024 * MiB, 20 * 1024 * MiB};
    const plan::PrefillBudgets padded = plan::load_prefill_solve_budgets(bf.input, raw);
    check(padded.device_bytes == raw.device_bytes && padded.pinned_bytes == raw.pinned_bytes - 1024 * MiB &&
              padded.ram_bytes == raw.ram_bytes - 384 * MiB,
          "load prefill solve budgets reserve pinned and RAM headroom without altering device room");
    const plan::PrefillBudgets tiny{256 * MiB, 512 * MiB, 512 * MiB};
    const plan::PrefillBudgets tiny_out = plan::load_prefill_solve_budgets(bf.input, tiny);
    check(tiny_out.pinned_bytes == tiny.pinned_bytes && tiny_out.ram_bytes == tiny.ram_bytes,
          "small budgets are not shrunk below their safety floor");
  }
  Fixture f;
  const auto head = f.add(ObjectKind::head_weights, MiB);
  const auto dense = f.add(ObjectKind::dense_weights, MiB);
  const auto embed = f.add(ObjectKind::embed_weights, MiB);
  f.add(ObjectKind::drafter_weights, MiB);
  f.input.decode_known = true;
  f.input.budgets.device_bytes = 16 * MiB - 1;
  check(plan::load_resident_keys(f.input).empty(), "one byte short after rounding leaves dense weights movable");
  ++f.input.budgets.device_bytes;
  auto keys = plan::load_resident_keys(f.input);
  check(keys.size() == 2 && keys.count(head) && keys.count(dense), "head and dense fit at the boundary");
  f.off_gpu.insert(dense);
  keys = plan::load_resident_keys(f.input);
  check(keys.size() == 2 && keys.count(head) && keys.count(embed), "honor decode movement and keep draft movable");

  Fixture kv;
  kv.add(ObjectKind::kv_exact, 8 * MiB);
  kv.add(ObjectKind::recurrent_state, MiB);
  kv.input.full_device_kv = true;
  kv.input.device_total = 32 * MiB;
  auto result = kv.solve();
  check(result.error.empty() && result.plan.keep[0] == plan::Keep::resident, "quarter-device cache fits");
  --kv.input.device_total;
  result = kv.solve();
  check(result.error.empty() && result.plan.keep[0] != plan::Keep::resident && result.plan.host_pageable[0] &&
            result.plan.keep[1] == plan::Keep::resident, "large KV stays pageable and recurrent state stays resident");
  kv.input.full_device_kv = false;
  kv.input.device_total = 128 * MiB;
  check(kv.solve().plan.host_pageable[0], "an explicit split prevents forcing all KV resident");
}

void test_host_tiers() {
  Fixture f;
  for (int i = 0; i < 12; ++i) f.add(ObjectKind::expert_group, 4 * MiB);
  const auto first = f.manifest.objects.front().key;
  const auto last = f.manifest.objects.back().key;
  f.pinned.insert(first);
  std::vector<double> prior(12, 1);
  prior.back() = 100;
  f.heat.set_layer_prior(0, prior);
  f.input.budgets = {256 * MiB, 40 * MiB, 128 * MiB};
  auto r = f.solve();
  check(r.error.empty() && r.spilled && r.walk.host_peak_bytes <= 30 * MiB &&
            r.pageable.count(last) && !r.pageable.count(first) && r.pinned.count(first),
        "preserve host reads and spill to the soft pinned target: " + r.error);
  f.input.allow_promotion = true;
  r = f.solve();
  check(r.error.empty() && r.promoted && r.single_copy_experts && r.plan.keep.back() == plan::Keep::resident &&
            r.plan.keep.front() != plan::Keep::resident && r.pageable.count(last),
        "promote hot groups without moving pinned reads and spill promoted single_copy groups to pageable: " + r.error);
  // When a target prefill layout is supplied, honor its streamed groups and explicit host tiers verbatim instead
  // of promoting them to single_copy device storage only for the immediate publish to D2H-retire them.
  {
    plan::UnifiedPlan target;
    target.ok = true;
    target.phase = 0;
    target.manifest = std::make_shared<ResourceManifest>(f.manifest);
    target.walk_plan = plan::floor_plan(f.manifest);
    target.walk_plan.ownership.assign(f.manifest.objects.size(), plan::OwnershipPolicy::keep_host_for_streaming);
    auto rt = plan::plan_load_placement(f.input, plan::load_resident_keys(f.input), &target, f.input.budgets.device_bytes);
    check(rt.error.empty() && rt.promoted == 0 && !rt.single_copy_experts && rt.spilled > 0 &&
              rt.plan.keep.back() != plan::Keep::resident && rt.pageable.count(last) && rt.pinned.count(first) &&
              rt.walk.host_peak_bytes <= 30 * MiB,
          "target prefill layout spills directly to pageable without single_copy promotion: " + rt.error);
    // Explicit host_pageable tiers from the solved target layout are projected verbatim onto Phase 2.
    target.walk_plan.host_pageable.assign(f.manifest.objects.size(), 0);
    for (size_t i = 6; i < f.manifest.objects.size(); ++i) target.walk_plan.host_pageable[i] = 1;
    auto rt2 =
        plan::plan_load_placement(f.input, plan::load_resident_keys(f.input), &target, f.input.budgets.device_bytes);
    check(rt2.error.empty() && rt2.promoted == 0 && !rt2.single_copy_experts && rt2.spilled == 6 &&
              rt2.pageable.size() == 6 && rt2.pageable.count(last) && !rt2.pageable.count(first) &&
              rt2.pinned.count(first),
          "target prefill layout projects explicit host_pageable tiers verbatim: " + rt2.error);
    // Direct-to-GPU single_copy expert groups placed from the target layout also spill to pageable if later retired.
    target.walk_plan.keep.back() = plan::Keep::resident;
    target.walk_plan.ownership.back() = plan::OwnershipPolicy::single_copy;
    target.walk_plan.host_pageable.assign(f.manifest.objects.size(), 0);
    auto rt3 =
        plan::plan_load_placement(f.input, plan::load_resident_keys(f.input), &target, f.input.budgets.device_bytes);
    check(rt3.error.empty() && rt3.initial_groups == 1 && rt3.promoted == 0 && rt3.single_copy_experts &&
              rt3.plan.keep.back() == plan::Keep::resident && rt3.pageable.count(last) && !rt3.pageable.count(first),
          "direct single_copy expert groups from target layout seed pageable spill home: " + rt3.error);
  }
  // Phase-2 unmapped max-width VA workspace can exceed device_bytes while physical packed residents still fit.
  f.manifest.steps[0].workspace_carry_bytes = f.input.budgets.device_bytes;
  r = f.solve();
  check(r.error.empty() && r.promoted && r.single_copy_experts,
        "phase-2 unmapped VA workspace does not reject valid physical load placement: " + r.error);
  f.manifest.steps[0].workspace_carry_bytes = 0;
  f.input.allow_promotion = false;
  f.input.explicit_pinned_mb = 0;
  r = f.solve();
  check(r.error.empty() && r.spilled == 12 && r.pageable.size() == 12 && r.pinned.empty(),
        "explicit pinned_host_mb=0 spills all non-resident weights to pageable: " + r.error);
  f.input.explicit_pinned_mb = -1;
  for (const auto& o : f.manifest.objects) f.pinned.insert(o.key);
  r = f.solve();
  check(r.error.empty() && r.walk.host_peak_bytes <= f.input.budgets.pinned_bytes && r.spilled &&
            r.pinned.size() + r.pageable.size() == f.pinned.size(), "hard pinned cap updates the published key sets");
  f.input.explicit_pinned_mb = 24;
  r = f.solve();
  check(r.error.empty() && r.walk.host_peak_bytes <= 24 * MiB && r.pageable.size() >= 6,
        "protected decode keys cannot relax an explicit pinned limit to the larger system budget: " + r.error);
  check(plan::load_prefill_solve_budgets(f.input, {}).pinned_bytes == 24 * MiB &&
            plan::pinned_budget_limit(10 * MiB, 24) == 10 * MiB,
        "the same model cap applies to unknown capacity and cannot enlarge a smaller system quote");
  f.input.explicit_pinned_mb = -1;
  f.input.budgets.ram_bytes = 1;
  r = f.solve();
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
            !r.plan.host_pageable[1] && r.plan.moves_off_device_in_other_phase[1] &&
            r.plan.pull_ahead == 3 && r.plan.stage_ahead == 2, "manual load uses stable keys and decode facts: " + r.error);

  // Resident expert_group objects from a hand plan must mark single_copy so Phase 2 packs them 256B-aligned
  // into the shared phase pool instead of mapping thousands of individual 2 MiB fixed-VA objects.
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
            er.plan.ownership[1] == plan::OwnershipPolicy::single_copy &&
            er.walk.held_peak_bytes <= 2 * MiB && ehand.resident.count(e0) && ehand.resident.count(e1),
        "manual load packs resident expert_groups as single_copy inside shared pool: " + er.error);
}
}  // namespace

int main() {
  test_load_prefill_policy();
  test_initial_expert_placement();
  test_decode_keys();
  test_fixed_residents();
  test_host_tiers();
  test_manual_projection();
  return test::finish("load_placement");
}
