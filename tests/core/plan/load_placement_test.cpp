// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/load_placement.h"
#include "tests/common/check.h"

#include <memory>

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
  flyx::plan::KeySet off_gpu, pinned;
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
  flyx_res_layout flat{};
  flat.pinned_peak_bytes = 100;
  flat.device_pool_va_bytes = 16;
  plan::set_load_reservation(flat, nullptr, 64);
  check(flat.pinned_peak_bytes == 100 && flat.device_pool_va_bytes == 64,
        "reserve VA to cover the decode pool");
  const plan::LoadReservation hand{0, 12, 128};
  plan::set_load_reservation(flat, &hand, 64);
  check(!flat.pinned_peak_bytes && flat.device_pool_va_bytes == 128, "hand plan overrides even with zero pinned bytes");
}

void test_decode_pinned_reads() {
  Fixture f;
  f.add(ObjectKind::expert_group, MiB);
  const auto hot = f.add(ObjectKind::expert_group, MiB);
  auto walk = plan::floor_plan(f.manifest);
  walk.keep = {plan::Keep::resident, plan::Keep::host_read};
  walk.host_tier = {FLYX_RES_HOST_NONE, FLYX_RES_HOST_PAGEABLE};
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
  // With pinned_bytes = 27M, a copy of all 28M does not fit: host_only (4M) + headroom (12M) = 16M => D_dual = 11M.
  // Monotonic eviction order from offset 0: drafter (4M) -> head (4M) | layer 1 -> layer 0.
  f.input.budgets = {64 * MiB, 27 * MiB, 128 * MiB};
  auto r = f.solve(&dec);
  check(r.error.empty() && r.direct_weights == 6 && r.dual_copy_weights == 2 && r.single_copy_keys.size() == 4,
        "the whole weights of the D_dual=11M prefix are dual-copy and the other 4 single-copy: " + r.error);
  check(r.dual_copy_keys.count(drafter) && r.dual_copy_keys.count(head),
        "dual-copy prefix covers drafter -> head first");
  check(r.single_copy_keys.count(e1_hot) && r.single_copy_keys.count(d1) && r.single_copy_keys.count(e0_hot) &&
            r.single_copy_keys.count(d0),
        "the layers past the prefix stay single-copy on GPU (zero VRAM/4 fixed lock)");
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
            dec_wp.ownership[6] == plan::OwnershipPolicy::single_copy &&
            dec_wp.ownership[2] == plan::OwnershipPolicy::single_copy &&
            dec_wp.ownership[3] == plan::OwnershipPolicy::single_copy &&
            dec_wp.ownership[5] == plan::OwnershipPolicy::single_copy,
        "apply_load_ownership keeps dual-copy prefix mirrors alive and enforces single-copy on suffix");

  f.input.budgets = {64 * MiB, 256 * MiB, 512 * MiB};  // room for all mirrors and the pinned reserve
  dec.manifest = std::make_shared<ResourceManifest>(f.manifest);
  dec.walk_plan = dec_wp;
  dec.expert_cache_layers = {0, 1};
  const auto mirrored = f.solve(&dec);
  const auto& slots = mirrored.pool_layout.slots;
  check(mirrored.error.empty() && mirrored.dual_copy_weights == 6 && slots.size() == 6 &&
            slots[0].object_id == 3 && slots[1].object_id == 0 && slots[2].object_id == 1 &&
            slots[3].object_id == 6 && mirrored.pool_layout.end_bytes == 24 * MiB,
        "only the partially resident layer's mirrored expert goes below the drafter and head");

  // Optional W_max cap bounds D_dual cleanly even when RAM is plentiful.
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

  // Offloaded (!full_device_kv) kv_exact / kv_draft in lbl_manifest stay pageable host_read in manifest_host_headroom
  // so a large-context LBL manifest does not bill host KV into pinned LBL headroom, zero D_dual, or spill weights.
  {
    Fixture off;
    const auto od = off.add(ObjectKind::drafter_weights, 4 * MiB);
    const auto oh = off.add(ObjectKind::head_weights, 4 * MiB);
    const auto oe0 = off.add(ObjectKind::expert_group, 4 * MiB);
    const auto oe1 = off.add(ObjectKind::expert_group, 4 * MiB);
    off.input.full_device_kv = false;
    plan::UnifiedPlan odec;
    odec.ok = true;
    odec.phase = 1;
    odec.resident_keys = {od, oh, oe0};
    ResourceManifest lbl_offload = off.manifest;
    interfaces::ResourceObject kv_ex_obj;
    kv_ex_obj.owner = {OwnerKind::layer, 0};
    kv_ex_obj.part = int(lbl_offload.objects.size());
    kv_ex_obj.kind = ObjectKind::kv_exact;
    kv_ex_obj.bytes = 64 * MiB;
    const int ke_id = lbl_offload.add_object(kv_ex_obj);
    interfaces::ResourceObject kv_dr_obj;
    kv_dr_obj.owner = {OwnerKind::layer, 0};
    kv_dr_obj.part = int(lbl_offload.objects.size());
    kv_dr_obj.kind = ObjectKind::kv_draft;
    kv_dr_obj.bytes = 48 * MiB;
    const int kd_id = lbl_offload.add_object(kv_dr_obj);
    lbl_offload.steps.front().uses.push_back({ke_id, 0, kv_ex_obj.bytes, Access::read});
    lbl_offload.steps.front().uses.push_back({kd_id, 0, kv_dr_obj.bytes, Access::read});
    off.input.lbl_manifest = &lbl_offload;
    off.input.budgets = {64 * MiB, 28 * MiB, 256 * MiB};
    auto offloaded_lbl = off.solve(&odec);
    check(offloaded_lbl.error.empty() && offloaded_lbl.spilled == 0 && offloaded_lbl.dual_copy_weights >= 2 &&
              !offloaded_lbl.pageable.count(oe1),
          "offloaded kv_exact/kv_draft in lbl_manifest do not inflate pinned headroom or spill weights: " +
              offloaded_lbl.error);
  }
  // Pass-by-pass feature_tap is never double-counted on top of lbl_manifest's pinned headroom while LBL's own
  // stage_ring headroom is still reserved so wide LBL passes never exhaust WDDM pinned budget.
  {
    Fixture dc;
    const auto d0 = dc.add(ObjectKind::drafter_weights, 4 * MiB);
    const auto d1 = dc.add(ObjectKind::head_weights, 4 * MiB);
    const auto d2 = dc.add(ObjectKind::dense_weights, 4 * MiB, /*layer=*/0);
    const auto d3 = dc.add(ObjectKind::expert_group, 4 * MiB, /*layer=*/0);
    dc.add(ObjectKind::expert_group, 4 * MiB, /*layer=*/1);  // host-only (4 MiB)
    const auto d5 = dc.add(ObjectKind::drafter_weights, 4 * MiB);
    const auto d6 = dc.add(ObjectKind::drafter_weights, 4 * MiB);
    // Pass-by-pass manifest has a pinned 8 MiB feature_tap (Access::write -> read across two steps -> pinned host).
    interfaces::ResourceObject pbp_tap;
    pbp_tap.owner = {OwnerKind::model, 0};
    pbp_tap.part = int(dc.manifest.objects.size());
    pbp_tap.kind = ObjectKind::feature_tap;
    pbp_tap.bytes = 8 * MiB;
    const int tap_id = dc.manifest.add_object(pbp_tap);
    dc.manifest.steps.front().uses.push_back({tap_id, 0, pbp_tap.bytes, Access::write});
    interfaces::ResourceStep pbp_read;
    pbp_read.rows = 1;
    pbp_read.uses = {{tap_id, 0, pbp_tap.bytes, Access::read}};
    dc.manifest.steps.push_back(pbp_read);

    plan::UnifiedPlan ddec;
    ddec.ok = true;
    ddec.phase = 1;
    ddec.resident_keys = {d0, d1, d2, d3, d5, d6};

    ResourceManifest lbl_dc = dc.manifest;
    interfaces::ResourceObject lbl_rows;
    lbl_rows.owner = {OwnerKind::model, 0};
    lbl_rows.part = int(lbl_dc.objects.size());
    lbl_rows.kind = ObjectKind::row_result;
    lbl_rows.bytes = 4 * MiB;
    const int lr_id = lbl_dc.add_object(lbl_rows);
    lbl_dc.steps.front().uses.push_back({lr_id, 0, lbl_rows.bytes, Access::read});
    dc.input.lbl_manifest = &lbl_dc;
    // LBL pinned headroom = 12 MiB non-weight (8 MiB tap + 4 MiB row_result) + 12 MiB stage_ring (stage_ahead=2 ->
    // 3 steps * 4 MiB) = 24 MiB; host-only = 4 MiB; with pin_cap = 36 MiB, D_dual = 8 MiB (2 dual-copy weights).
    // Double-counting the 8 MiB pbp tap on top of LBL headroom would drop D_dual to 0; dropping stage_ring would
    // over-pin 5 weights.  (A copy of all 28 MiB of weights beside the 12 MiB non-weight is past the cap.)
    dc.input.budgets = {64 * MiB, 36 * MiB, 256 * MiB};
    auto res = dc.solve(&ddec);
    check(res.error.empty() && res.spilled == 0 && res.dual_copy_weights == 2,
          "pbp feature_tap is not double-counted with LBL headroom while preserving LBL stage_ring reserve: " +
              res.error);
  }
  f.input.lbl_manifest = nullptr;
}

// Three layers of two 4 MiB experts, all but the last expert on the GPU: 24 MiB of weights, whose stage-ring headroom
// is a layer's 8 MiB.
struct MirrorFixture : Fixture {
  plan::UnifiedPlan decode;

  MirrorFixture() {
    input.mirror_pinned_reserve = 0;
    decode.ok = true;
    decode.phase = 1;
    for (int layer = 0; layer < 3; ++layer)
      for (int e = 0; e < 2; ++e) decode.resident_keys.insert(add(ObjectKind::expert_group, 4 * MiB, layer));
    decode.resident_keys.erase(manifest.objects.back().key);
  }

  plan::LoadPlacement solve_host(uint64_t pinned, uint64_t ram) {
    input.budgets = {64 * MiB, pinned, ram};
    return solve(&decode);
  }

  // A state object `m` writes in its first step and reads in its last: in host memory between them.
  static int add_state(ResourceManifest& m, ObjectKind kind, uint64_t bytes) {
    interfaces::ResourceObject o;
    o.owner = {OwnerKind::model, 0};
    o.part = int(m.objects.size());
    o.kind = kind;
    o.bytes = bytes;
    const int id = m.add_object(o);
    m.steps.front().uses.push_back({id, 0, bytes, Access::write});
    m.steps.back().uses.push_back({id, 0, bytes, Access::read});
    return id;
  }
};

bool all_mirrored(const plan::LoadPlacement& r) {
  return r.error.empty() && r.direct_weights == 5 && r.dual_copy_weights == 5 && r.single_copy_keys.empty() &&
         !r.single_copy_experts && r.pageable.empty() && r.spilled == 0 && r.walk.stage_ring_bytes == 0;
}

bool some_single_copy(const plan::LoadPlacement& r) {
  return r.error.empty() && r.direct_weights == 5 && r.dual_copy_weights < 5 && !r.single_copy_keys.empty();
}

void test_every_weight_mirrored() {
  constexpr uint64_t kWeights = 24 * MiB, kRing = 8 * MiB;
  {
    MirrorFixture f;
    const auto roomy = f.solve_host(kWeights + kRing, kWeights + kRing);
    check(all_mirrored(roomy), "every weight has a pinned copy where the ring would fit too: " + roomy.error);
    const auto r = f.solve_host(kWeights, kWeights);
    check(all_mirrored(r) && r.walk.host_peak_bytes == kWeights,
          "every weight has a pinned copy where only the ring does not fit: " + r.error);
    const auto uncapped_pin = f.solve_host(0, kWeights);
    check(all_mirrored(uncapped_pin), "the RAM budget alone holds every copy: " + uncapped_pin.error);

    const auto ram_short = f.solve_host(0, kWeights - 1);
    check(some_single_copy(ram_short) && ram_short.walk.host_peak_bytes + kRing <= kWeights - 1,
          "a byte of RAM short, the copies leave room for the ring: " + ram_short.error);
    const auto pin_short = f.solve_host(kWeights - 1, 4 * kWeights);
    check(some_single_copy(pin_short) && pin_short.walk.host_peak_bytes + kRing <= kWeights - 1,
          "a pinned budget below the RAM budget binds alone: " + pin_short.error);

    f.input.explicit_pinned_mb = 23;
    const auto limited = f.solve_host(4 * kWeights, 4 * kWeights);
    check(some_single_copy(limited), "the user's pinned limit binds as the system's does: " + limited.error);
    f.input.explicit_pinned_mb = -1;
    f.input.dual_copy_cap_bytes = 8 * MiB;
    const auto capped = f.solve_host(4 * kWeights, 4 * kWeights);
    check(some_single_copy(capped) && capped.dual_copy_weights == 2,
          "a bound on the dual-copy prefix holds where every copy would fit: " + capped.error);
  }
  {
    MirrorFixture f;
    f.input.mirror_pinned_reserve = 2 * MiB;
    const auto fits = f.solve_host(kWeights + 2 * MiB, kWeights);
    check(all_mirrored(fits), "the copies leave the pinned reserve, and none of the RAM: " + fits.error);
    const auto pin = f.solve_host(kWeights + 2 * MiB - 1, 4 * kWeights);
    check(some_single_copy(pin), "a byte into the pinned reserve, not every weight is copied: " + pin.error);
    f.input.mirror_pinned_reserve = 16 * MiB;
    const auto large = f.solve_host(kWeights + 16 * MiB - 1, 4 * kWeights);
    check(some_single_copy(large) && large.dual_copy_weights == 4,
          "a reserve larger than the ring still limits the prefix: " + large.error);
    check(Fixture().input.mirror_pinned_reserve > 0, "a load keeps a pinned reserve unless told otherwise");
  }
  {
    // A layer's experts are pinned in whole granules, the dense weights in granules of their own.
    MirrorFixture f;
    f.decode.resident_keys.insert(f.add(ObjectKind::dense_weights, 100, /*layer=*/0));
    f.add(ObjectKind::expert_group, 100, /*layer=*/1);
    const auto fits = f.solve_host(kWeights + 4 * MiB, 4 * kWeights);
    check(fits.error.empty() && fits.dual_copy_weights == 6 && fits.single_copy_keys.empty(),
          "the copies fit in whole granules: " + fits.error);
    const auto pin = f.solve_host(kWeights + 4 * MiB - 1, 4 * kWeights);
    check(pin.error.empty() && !pin.single_copy_keys.empty(),
          "the copies' bytes fit, their granules do not: " + pin.error);
  }
  {
    MirrorFixture f;
    ResourceManifest lbl = f.manifest;
    MirrorFixture::add_state(lbl, ObjectKind::row_result, 2 * MiB);
    f.input.lbl_manifest = &lbl;
    const auto fits = f.solve_host(kWeights + 2 * MiB, kWeights + 2 * MiB);
    check(all_mirrored(fits), "the copies fit beside a layer-by-layer pass's rows: " + fits.error);
    const auto pin = f.solve_host(kWeights + 2 * MiB - 1, 4 * kWeights);
    const auto ram = f.solve_host(0, kWeights + 2 * MiB - 1);
    check(some_single_copy(pin) && some_single_copy(ram),
          "a layer-by-layer pass's rows keep their host memory: " + pin.error + ram.error);
  }
  {
    MirrorFixture f;
    auto dm = std::make_shared<ResourceManifest>(f.manifest);
    const int rows = MirrorFixture::add_state(*dm, ObjectKind::row_result, 2 * MiB);
    f.decode.manifest = dm;
    f.decode.walk_plan = plan::floor_plan(*dm);
    f.decode.walk_plan.host_pageable.assign(dm->objects.size(), 1);  // weights the layout had left pageable: no ring
    f.decode.walk_plan.host_pageable[size_t(rows)] = 0;
    const auto fits = f.solve_host(kWeights + 2 * MiB, kWeights + 2 * MiB);
    check(all_mirrored(fits), "the copies fit beside the decode layout's own host memory: " + fits.error);
    const auto pin = f.solve_host(kWeights + 2 * MiB - 1, 4 * kWeights);
    check(some_single_copy(pin), "the decode layout's pinned state keeps its room: " + pin.error);
    f.decode.walk_plan.host_pageable[size_t(rows)] = 1;
    const auto ram = f.solve_host(4 * kWeights, kWeights + 2 * MiB - 1);
    check(some_single_copy(ram), "the decode layout's pageable state counts against the RAM: " + ram.error);
  }
  {
    // The decode state is larger than a layer. Even dropping one copy would still exceed the budget.
    MirrorFixture f;
    auto dm = std::make_shared<ResourceManifest>(f.manifest);
    const int rows = MirrorFixture::add_state(*dm, ObjectKind::row_result, 16 * MiB);
    f.decode.manifest = dm;
    f.decode.walk_plan = plan::floor_plan(*dm);
    f.decode.walk_plan.host_pageable.assign(dm->objects.size(), 0);
    const auto pin = f.solve_host(35 * MiB, 4 * kWeights);
    check(some_single_copy(pin) && pin.dual_copy_weights == 3,
          "the prefix leaves room for decode's pinned state beyond the ring: " + pin.error);
    f.decode.walk_plan.host_pageable[size_t(rows)] = 1;
    // A pageable row result also needs a pinned staging ring. Keep its bytes separate from the 16 MiB of rows.
    f.decode.walk_plan.pull_ahead = 1;
    const uint64_t ring = plan::walk(*dm, f.decode.walk_plan).stage_ring_bytes;
    check(ring == 2 * 16 * MiB, "the pageable decode rows stage through two slots");
    const auto ram = f.solve_host(4 * kWeights, ring + 35 * MiB);
    check(some_single_copy(ram) && ram.dual_copy_weights == 3,
          "the prefix leaves RAM for decode's pageable state beyond the ring: " + ram.error);
    ResourceManifest lbl = f.manifest;
    MirrorFixture::add_state(lbl, ObjectKind::row_result, ring + 16 * MiB);
    f.input.lbl_manifest = &lbl;
    const auto separate = f.solve_host(ring + 40 * MiB, ring + 40 * MiB);
    check(all_mirrored(separate), "a pass's pinned rows and decode's pageable rows do not coexist: " + separate.error);
  }
  {
    MirrorFixture f;
    const auto kv = f.add(ObjectKind::kv_exact, MiB);
    f.input.full_device_kv = true;
    const auto host_kv = f.solve_host(kWeights + 2 * MiB, kWeights + 2 * MiB);
    check(some_single_copy(host_kv), "K/V in host memory keeps the headroom it grows into: " + host_kv.error);
    const auto roomy = f.solve_host(4 * kWeights, 4 * kWeights);
    check(roomy.error.empty() && roomy.dual_copy_weights == 5,
          "a prefix beside host K/V can still cover every weight where the ring fits: " + roomy.error);
    f.decode.resident_keys.insert(kv);
    const auto device_kv = f.solve_host(kWeights, kWeights);
    check(all_mirrored(device_kv), "K/V on the device takes no host memory: " + device_kv.error);
  }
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

void test_host_only_granules() {
  Fixture f;
  // The four 1 MiB groups belong to separate layers. Each pinned group occupies a whole 2 MiB granule.
  for (int layer = 0; layer < 4; ++layer) f.add(ObjectKind::expert_group, MiB, layer);
  f.input.budgets = {64 * MiB, 6 * MiB, 8 * MiB};
  auto r = f.solve();
  check(r.error.empty() && r.spilled == 2 && r.walk.stage_ring_bytes == 2 * MiB &&
            r.walk.private_pageable_bytes == 2 * MiB,
        "without a dual-copy prefix, two pinned granules and the staging ring fit: " + r.error);

  f.input.budgets.ram_bytes = 7 * MiB;
  r = f.solve();
  check(r.error.empty() && r.spilled == 3 && r.walk.private_pageable_bytes == 3 * MiB,
        "private pageable copies share RAM with the pinned granules and staging ring: " + r.error);

  f.input.budgets = {64 * MiB, MiB, 64 * MiB};
  r = f.solve();
  check(!r.error.empty(), "a pinned limit below even the staging ring fails the placement");

  // Staging the dense weight would need an 8 MiB ring. Only spilling the experts fits in RAM.
  const auto dense = f.add(ObjectKind::dense_weights, 4 * MiB);
  f.input.budgets = {64 * MiB, 10 * MiB, 12 * MiB};
  r = f.solve();
  check(r.error.empty() && !r.pageable.count(dense) && r.spilled == 2 && r.walk.stage_ring_bytes == 2 * MiB,
        "a narrower staging ring fits even when spilling all weights fails: " + r.error);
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

  // Without a decode plan, spill the coldest host-only experts to fit pin_cap, preserving the protected pin.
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
  test_decode_pinned_reads();
  test_monotonic_dual_and_single_copy_split();
  test_every_weight_mirrored();
  test_kv_follows_decode_without_quarter_rule();
  test_host_only_granules();
  test_host_tiers_and_caps();
  test_manual_projection();
  return test::finish("load_placement");
}
