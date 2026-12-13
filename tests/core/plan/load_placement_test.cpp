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

void test_initial_expert_placement() {
  check(plan::load_prefill_rows(0, 8192, 38) == 38 && plan::load_prefill_rows(0, 16, 38) == 16,
        "keep the calibration width within the pass limit before a prompt is known");
  check(plan::load_prefill_rows(512, 8192, 38) == 512 && plan::load_prefill_rows(512, 256, 38) == 256,
        "a requested prefill chunk still takes precedence within the pass limit");
  check(plan::load_prefill_rows(0, 32768, 0) == 16384 && plan::load_prefill_rows(0, 128, 0) == 128,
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
}

void test_fixed_residents() {
  check(plan::load_decode_context(65535) == 1 && plan::load_decode_context(65536) == 16384,
        "the same context seeds decode before and after packing");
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
}
}  // namespace

int main() {
  test_initial_expert_placement();
  test_decode_keys();
  test_fixed_residents();
  test_host_tiers();
  test_manual_projection();
  return test::finish("load_placement");
}
