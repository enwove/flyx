// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PlanAllocator's bound-state facts (ActiveWeightLayout), compile-key correspondence, failure classes and epoch, and
// the loop's single snapshot producer (a prompt's host-tier facts copied, a decode round's never), on a mock backend (pure CPU, no CUDA); the live-budget check of every prefill
// bind (no exemption for the planner's own walk, cache hits and the fast path included, no query on steady decode);
// and plan::project_pass_walk_plan: decisions carried by stable key (reordered or resized manifests), the session's
// host-tier facts, plans without a manifest, and the bound layout's hash.
#include <algorithm>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/exec/execution_loop.h"
#include "core/exec/plan_allocator.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/pool_layout.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"
#include "core/plan/walk_projection.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"
#include "tests/common/exec_fixtures.h"

namespace {

using namespace flyx;
using namespace flyx::interfaces;
using namespace flyx::plan;
using namespace flyx::exec;
using flyx::test::BudgetProbe;
using flyx::test::contract_options;
using flyx::test::device_budget;
using Ids = flyx::test::TinyMoeIds;

constexpr int kExperts = flyx::test::kTinyMoeExperts;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int64_t kCtx = 8192;

uint32_t bit(ObjectKind k) { return 1u << uint32_t(k); }
const uint32_t kWeightBits = bit(ObjectKind::embed_weights) | bit(ObjectKind::dense_weights) |
                             bit(ObjectKind::expert_group) | bit(ObjectKind::head_weights);

bool g_session_scoped_experts = false;  // a manifest whose expert objects are not shared: their class is unprovable

ResourceManifest tiny_manifest(const ManifestRequest& req, Ids* ids_out = nullptr) {
  return flyx::test::build_tiny_moe_manifest(req, ids_out, g_session_scoped_experts);
}

Ids tiny_ids() {
  Ids ids;
  ManifestRequest mr;
  mr.context = kCtx;
  (void)tiny_manifest(mr, &ids);
  return ids;
}

uint64_t key_at(int id) {
  ManifestRequest mr;
  mr.context = kCtx;
  return tiny_manifest(mr).objects[size_t(id)].key;
}

// `m` with its objects listed in the order `order` names (order[i]: the old id of new object i), uses remapped.
ResourceManifest permuted(const ResourceManifest& m, const std::vector<int>& order) {
  ResourceManifest out = m;
  std::vector<int> new_id(m.objects.size(), -1);
  for (size_t i = 0; i < order.size(); ++i) {
    out.objects[i] = m.objects[size_t(order[i])];
    out.objects[i].id = int(i);
    new_id[size_t(order[i])] = int(i);
  }
  for (auto& s : out.steps)
    for (auto& u : s.uses) u.object = new_id[size_t(u.object)];
  return out;
}

std::vector<int> reversed_ids(size_t n) {
  std::vector<int> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = int(n - 1 - i);
  return v;
}

ResourceManifest reversed_tiny(const ManifestRequest& mr) {
  const ResourceManifest m = tiny_manifest(mr);
  return permuted(m, reversed_ids(m.objects.size()));
}

void attach_solved(UnifiedPlan* p, const ResourceManifest& m, const ManifestRequest& mr) {
  flyx::test::attach_solved_plan(p, m, mr);
}

ManifestRequest solved_request(int phase, int rows) {
  return flyx::test::solved_manifest_request(phase, rows, kCtx);
}

// A planner-shaped plan: embed/dense/head resident, the listed experts resident, the rest streamed; it carries its
// manifest, request and walk as the planner's solves do.
UnifiedPlan make_plan(int phase, int rows, const std::vector<int>& resident_experts, bool kv_resident,
                      uint64_t layout_hash, bool weights_resident = true, int single_copy_expert = -1,
                      bool dense_streamed = false) {
  const ManifestRequest mr = solved_request(phase, rows);
  Ids ids;
  const ResourceManifest m = tiny_manifest(mr, &ids);
  UnifiedPlan p;
  p.ok = true;
  p.phase = phase;
  p.layout_hash = layout_hash;
  p.shape.rows = rows;
  p.shape.pass_rows = rows;
  p.walk_plan = floor_plan(m);
  auto make_resident = [&](int id) {
    p.walk_plan.keep[size_t(id)] = Keep::resident;
    p.resident_keys.insert(m.objects[size_t(id)].key);
  };
  if (weights_resident) {
    make_resident(ids.embed);
    if (!dense_streamed) make_resident(ids.dense);
    make_resident(ids.head);
  }
  if (dense_streamed) p.walk_plan.keep[size_t(ids.dense)] = Keep::streamed;
  for (int e : resident_experts) make_resident(ids.exp[e]);
  p.walk_plan.keep[size_t(ids.kv)] = kv_resident ? Keep::resident : Keep::streamed;
  p.walk_plan.keep[size_t(ids.rows)] = phase == 1 ? Keep::lent : Keep::streamed;
  if (single_copy_expert >= 0) {
    p.walk_plan.ownership.assign(m.objects.size(), OwnershipPolicy::keep_host_for_streaming);
    p.walk_plan.ownership[size_t(ids.exp[single_copy_expert])] = OwnershipPolicy::single_copy;
  }
  LayerResidency2D lr;
  lr.physical_layer = 0;
  lr.resident_experts = int(resident_experts.size());
  lr.total_experts = kExperts;
  p.layers = {lr};
  attach_solved(&p, m, mr);
  return p;
}

struct BoundObject {
  int32_t keep = -1, host_tier = -2, compute_target = -1;
  uint8_t single_copy = 0;
  uint64_t pool_offset = FLYX_RES_FIXED_VA;
};

struct MockBackend {
  int calls = 0;
  int fail_next = 0;
  int fail_rc = -1;
  bool write_tiers_on_fail = false;
  bool write_mask = false;
  uint32_t mask_to_write = 0;
  uint32_t last_phase = 99;
  int32_t last_pull_ahead = -1, last_stage_ahead = -1;
  uint64_t last_device_budget_bytes = 0;
  uint64_t last_pinned_peak_bytes = 0;
  uint64_t pool_end = 0;
  uint64_t arena_offset = 0, arena_bytes = 0;  // the last plan's stream arena
  uint32_t clobbers = 0;
  int promotions = 0, pull_groups = 0;
  uint32_t round_graphs = 0;                     // the last plan's (flyx_res_pass_plan::round_graphs)
  uint64_t held_peak = 0;                        // the last plan's held_peak_bytes
  std::unordered_map<uint64_t, uint8_t> live_host_tiers;  // optional ABI 120 post-publish live host tier per key
  KeySet on_demand, leave_vacant;  // slots offered by the last publish, and those the mock may leave empty
  std::unordered_set<uint64_t> bound_resident_weights;  // what the last non-seed plan actually bound
  std::unordered_map<uint64_t, BoundObject> bound;      // the last plan's objects by key
};

const char* g_mock_error = "mock refused the plan";

int mock_pass(flyx_bmodel* bm, const flyx_res_pass_plan* plan, uint32_t phase) {
  auto* mock = reinterpret_cast<MockBackend*>(bm);
  ++mock->calls;
  if (mock->fail_next > 0) {
    --mock->fail_next;
    if (mock->write_tiers_on_fail && plan->out_object_host_tier && !mock->live_host_tiers.empty()) {
      for (uint32_t i = 0; i < plan->n_objects; ++i) {
        const auto it = mock->live_host_tiers.find(plan->objects[i].key);
        if (it != mock->live_host_tiers.end()) plan->out_object_host_tier[i] = it->second;
      }
    }
    return mock->fail_rc;
  }
  mock->last_phase = phase;
  mock->last_pull_ahead = plan->pull_ahead;
  mock->last_stage_ahead = plan->stage_ahead;
  mock->last_device_budget_bytes = plan->device_budget_bytes;
  mock->last_pinned_peak_bytes = plan->pinned_peak_bytes;
  mock->pool_end = plan->stream_arena_offset + plan->stream_arena_bytes;
  mock->arena_offset = plan->stream_arena_offset;
  mock->arena_bytes = plan->stream_arena_bytes;
  mock->clobbers = plan->n_clobbers;
  mock->promotions = mock->pull_groups = 0;
  auto note_piece = [&](const flyx_res_piece& p) {
    mock->promotions += (p.flags & FLYX_RES_PIECE_PROMOTE) != 0;
    mock->pull_groups = std::max(mock->pull_groups, p.copy_group + 1);
  };
  for (uint32_t i = 0; i < plan->n_pull_before_first; ++i) note_piece(plan->pull_before_first[i]);
  for (uint32_t i = 0; i < plan->n_pieces; ++i) note_piece(plan->pieces[i]);
  mock->round_graphs = plan->round_graphs;
  mock->held_peak = plan->held_peak_bytes;
  mock->bound.clear();
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& o = plan->objects[i];
    mock->bound[o.key] = BoundObject{o.keep, o.host_tier, o.compute_target, o.release_source_on_move,
                                     FLYX_RES_FIXED_VA};
    if (plan->out_object_host_tier && !mock->live_host_tiers.empty()) {
      const auto it = mock->live_host_tiers.find(o.key);
      plan->out_object_host_tier[i] = (it != mock->live_host_tiers.end()) ? it->second : uint8_t(2u);
    }
  }
  for (uint32_t i = 0; i < plan->n_resident; ++i) {
    const int32_t oid = plan->resident[i].object;
    if (oid >= 0 && uint32_t(oid) < plan->n_objects) {
      mock->bound[plan->objects[oid].key].pool_offset = plan->resident[i].pool_offset;
      if (plan->resident[i].pool_offset != FLYX_RES_FIXED_VA)
        mock->pool_end = std::max(mock->pool_end, plan->resident[i].pool_offset + plan->objects[oid].bytes);
    }
  }
  mock->bound_resident_weights.clear();
  mock->on_demand.clear();
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& o = plan->objects[i];
    if (plan->expert_fill && plan->expert_fill[i] != FLYX_EXPERT_EAGER) {
      CHECK(plan->expert_fill[i] == FLYX_EXPERT_ON_DEMAND);
      mock->on_demand.insert(o.key);
      if (mock->leave_vacant.count(o.key)) {
        plan->expert_fill[i] = FLYX_EXPERT_VACANT;
        continue;
      }
    }
    if (o.resident && (kWeightBits & (1u << uint32_t(o.kind))) != 0) mock->bound_resident_weights.insert(o.key);
  }
  if (mock->write_mask && plan->out_active_classes_mask) *plan->out_active_classes_mask = mock->mask_to_write;
  return 0;
}
int mock_enter_prefill(flyx_bmodel* bm, const flyx_res_pass_plan* plan) { return mock_pass(bm, plan, 0u); }
int mock_enter_decode(flyx_bmodel* bm, const flyx_res_pass_plan* plan) { return mock_pass(bm, plan, 1u); }

const char* mock_last_error() { return g_mock_error; }

struct Fixture {
  MockBackend mock;
  flyx_backend_api api = flyx::test::make_mock_resource_api(mock_enter_prefill, mock_enter_decode, mock_last_error);
  PlanAllocator alloc;
  AllocateRequest req(const UnifiedPlan* p, int64_t pos = 0) {
    AllocateRequest r;
    r.api = &api;
    r.bmodel = reinterpret_cast<flyx_bmodel*>(&mock);
    r.plan = p;
    r.work.rows = p->phase == 1 ? 1 : std::max(p->shape.rows, 1);
    r.work.pos_begin = pos;
    r.work.max_ctx = kCtx;
    r.work.is_decode_round = p->phase == 1;
    r.build_manifest = [](const ManifestRequest& mr) { return tiny_manifest(mr); };
    return r;
  }
};

std::unordered_set<uint64_t> resident_keys(const ActiveWeightLayout& w) {
  std::unordered_set<uint64_t> out;
  for (const auto& [k, e] : w.resident) out.insert(k);
  return out;
}

// A successful publish names exactly the shared weights the backend bound; snapshots and the fast path share it.
void test_publish_and_pointer_reuse() {
  Fixture f;
  const Ids ids = tiny_ids();
  const UnifiedPlan d = make_plan(1, 1, {0, 1}, /*kv_resident=*/true, 0xD1, true, /*single_copy_expert=*/0);
  const uint64_t e0 = f.alloc.epoch();
  CHECK(f.alloc.active_weights() == nullptr);  // nothing bound yet: unknown

  const PreparedExecution r = f.alloc.prepare(f.req(&d));
  CHECK(r.ok && !r.already_active && !r.projected);
  CHECK(f.mock.calls == 1);
  CHECK(f.alloc.epoch() != e0);
  const std::shared_ptr<const ActiveWeightLayout> w = f.alloc.active_weights();
  CHECK(w != nullptr);
  if (!w) return;
  CHECK(w->known_classes_mask == kWeightBits);
  CHECK(w->resident.size() == 5);  // embed, dense, head, experts 0 and 1
  CHECK(resident_keys(*w) == f.mock.bound_resident_weights);
  CHECK(w->resident.count(key_at(ids.kv)) == 0);  // session K/V (session 0, legacy key) is never a shared weight
  CHECK(w->resident.count(key_at(ids.exp[2])) == 0);
  if (w->resident.count(key_at(ids.exp[0])) && w->resident.count(key_at(ids.exp[1]))) {
    CHECK(w->resident.at(key_at(ids.exp[0])).bytes == 8 * kMiB);
    CHECK(w->resident.at(key_at(ids.exp[0])).single_copy);
    CHECK(!w->resident.at(key_at(ids.exp[1])).single_copy);
  }

  RuntimeStateSnapshot st;
  f.alloc.fill_snapshot(&st);
  CHECK(st.active_weights.get() == w.get());
  CHECK(st.active_phase == 1);
  CHECK(st.active_layout_hash == 0xD1);
  CHECK(st.current_layers.size() == 1);

  // Steady rounds: no publish, the same immutable pointer, the same epoch.
  const uint64_t e1 = f.alloc.epoch();
  for (int i = 0; i < 3; ++i) {
    const PreparedExecution again = f.alloc.prepare(f.req(&d));
    CHECK(again.ok && again.already_active && !again.cache_hit);
  }
  CHECK(f.mock.calls == 1);
  CHECK(f.alloc.fast_path_skips() == 3);
  CHECK(f.alloc.active_weights().get() == w.get());
  CHECK(f.alloc.epoch() == e1);
}

// A failed set_resource_plan leaves everything unknown (no old phase); publishing the same plan again is a fresh,
// explicit publish from the compile cache, never the fast path.
void test_backend_failure_then_same_plan() {
  Fixture f;
  const UnifiedPlan a = make_plan(1, 1, {0, 1}, true, 0xA1);
  const UnifiedPlan b = make_plan(1, 1, {2, 3}, true, 0xB1);
  CHECK(f.alloc.prepare(f.req(&a)).ok);
  const uint64_t e1 = f.alloc.epoch();

  f.mock.fail_next = 1;
  const PreparedExecution fail = f.alloc.prepare(f.req(&b));
  CHECK(!fail.ok);
  CHECK(fail.failure == PrepareFailure::backend_unknown);
  CHECK(fail.error.find("mock refused") != std::string::npos);
  CHECK(f.alloc.active_weights() == nullptr);
  CHECK(f.alloc.active_phase() == -1);
  CHECK(f.alloc.active_layout_hash() == 0);
  CHECK(f.alloc.active_layers().empty());
  CHECK(f.alloc.epoch() != e1);
  RuntimeStateSnapshot st;
  f.alloc.fill_snapshot(&st);
  CHECK(st.active_weights == nullptr && st.active_phase == -1 && st.current_layers.empty());

  // The plan bound before the failure is not active any more: preparing it publishes again.
  const int calls = f.mock.calls;
  const PreparedExecution back = f.alloc.prepare(f.req(&a));
  CHECK(back.ok && !back.already_active && back.cache_hit);
  CHECK(f.mock.calls == calls + 1);

  const PreparedExecution retry = f.alloc.prepare(f.req(&b));
  CHECK(retry.ok && !retry.already_active && retry.cache_hit);  // compiled once, published twice
  CHECK(f.alloc.compile_cache_misses() == 2);
  const auto w = f.alloc.active_weights();
  CHECK(w && w->resident.count(key_at(tiny_ids().exp[2])) == 1 && w->resident.count(key_at(tiny_ids().exp[0])) == 0);
}

// Seeding last_decode_resident_keys in core touches nothing on the backend: never active layout, never bumps epoch.
void test_seed_is_not_bound_state() {
  Fixture f;
  const UnifiedPlan home = make_plan(1, 1, {0, 1}, true, 0x5E);
  const uint64_t e0 = f.alloc.epoch();
  f.alloc.seed_last_decode_keys(home.resident_keys);
  CHECK(f.mock.calls == 0);
  CHECK(f.alloc.active_weights() == nullptr);
  CHECK(f.alloc.active_phase() == -1);
  CHECK(f.alloc.epoch() == e0);
  CHECK(f.alloc.last_decode_resident_keys() == home.resident_keys);

  const UnifiedPlan pf = make_plan(0, 512, {2}, true, 0x9F);
  CHECK(f.alloc.prepare(f.req(&pf)).ok);
  const auto w = f.alloc.active_weights();
  const uint64_t e1 = f.alloc.epoch();
  CHECK(w != nullptr);
  f.alloc.seed_last_decode_keys(home.resident_keys);  // seeding again keeps the bound prefill layout
  CHECK(f.alloc.active_weights().get() == w.get());
  CHECK(f.alloc.active_phase() == 0);
  CHECK(f.alloc.epoch() == e1);
}

// A bound decode layout with every expert of every layer on the device keeps every expert (the mid-decode heat check
// skips its reads and solve then); one short of an expert, a prompt pass's layout, or none bound does not.
void test_keeps_every_expert() {
  Fixture f;
  CHECK(!f.alloc.keeps_every_expert());
  std::vector<int> all;
  for (int e = 0; e < kExperts; ++e) all.push_back(e);
  const UnifiedPlan whole = make_plan(1, 1, all, true, 0xE1);
  CHECK(f.alloc.prepare(f.req(&whole)).ok);
  CHECK(f.alloc.keeps_every_expert());
  const UnifiedPlan part = make_plan(1, 1, {0, 1, 2}, true, 0xE2);
  CHECK(f.alloc.prepare(f.req(&part)).ok);
  CHECK(!f.alloc.keeps_every_expert());
  CHECK(f.alloc.prepare(f.req(&whole)).ok && f.alloc.keeps_every_expert());
  const UnifiedPlan prompt = make_plan(0, 512, all, true, 0xE3);
  CHECK(f.alloc.prepare(f.req(&prompt)).ok);
  CHECK(!f.alloc.keeps_every_expert());
  f.alloc.invalidate();
  CHECK(!f.alloc.keeps_every_expert());
}

// Known-empty vs unknown: an all-streamed bind is known to hold no weight; classes the backend or the manifest cannot
// vouch for are unknown.
void test_known_empty_and_unknown_classes() {
  {
    Fixture f;
    const UnifiedPlan streamed = make_plan(0, 512, {}, false, 0xE0, /*weights_resident=*/false);
    CHECK(f.alloc.prepare(f.req(&streamed)).ok);
    const auto w = f.alloc.active_weights();
    CHECK(w != nullptr);
    CHECK(w && w->resident.empty() && w->known_classes_mask == kWeightBits);
  }
  {
    Fixture f;  // the backend reports it does not manage expert groups through the plan
    f.mock.write_mask = true;
    f.mock.mask_to_write = ~bit(ObjectKind::expert_group);
    const UnifiedPlan d = make_plan(1, 1, {0, 1}, true, 0xE1);
    CHECK(f.alloc.prepare(f.req(&d)).ok);
    CHECK(f.alloc.active_weights() == nullptr);
    CHECK(f.alloc.active_phase() == 1);
  }
  {
    Fixture f;  // the caller's class mask leaves experts out: only the other classes are known
    const UnifiedPlan d = make_plan(1, 1, {0, 1}, true, 0xE2);
    AllocateRequest r = f.req(&d);
    r.active_classes_mask = ~bit(ObjectKind::expert_group);
    CHECK(f.alloc.prepare(r).ok);
    const auto w = f.alloc.active_weights();
    CHECK(w && w->known_classes_mask == (kWeightBits & ~bit(ObjectKind::expert_group)));
    CHECK(w && w->resident.size() == 3 && w->resident.count(key_at(tiny_ids().exp[0])) == 0);
  }
  {
    Fixture f;  // expert objects that are not shared: their class cannot be proven
    g_session_scoped_experts = true;
    const UnifiedPlan d = make_plan(1, 1, {0, 1}, true, 0xE3);
    CHECK(f.alloc.prepare(f.req(&d)).ok);
    const auto w = f.alloc.active_weights();
    CHECK(w && (w->known_classes_mask & bit(ObjectKind::expert_group)) == 0);
    CHECK(w && w->resident.size() == 3);
    g_session_scoped_experts = false;
  }
}

// Two layouts holding the same number of experts are different bound states (identity, not counts).
void test_same_count_different_keys() {
  Fixture f;
  const Ids ids = tiny_ids();
  const UnifiedPlan a = make_plan(1, 1, {0, 1}, true, 0xAA);
  const UnifiedPlan b = make_plan(1, 1, {2, 3}, true, 0xBB);
  CHECK(f.alloc.prepare(f.req(&a)).ok);
  const auto wa = f.alloc.active_weights();
  const PreparedExecution rb = f.alloc.prepare(f.req(&b));
  CHECK(rb.ok && !rb.already_active);
  const auto wb = f.alloc.active_weights();
  CHECK(f.mock.calls == 2);
  CHECK(wa && wb && wa->resident.size() == wb->resident.size());
  CHECK(wa && wa->resident.count(key_at(ids.exp[0])) == 1 && wa->resident.count(key_at(ids.exp[2])) == 0);
  CHECK(wb && wb->resident.count(key_at(ids.exp[2])) == 1 && wb->resident.count(key_at(ids.exp[0])) == 0);
  CHECK(wb && resident_keys(*wb) == f.mock.bound_resident_weights);
}

// The fast path ends at an external publish, and every compile input outside the plan is part of the key.
void test_fast_path_and_compile_key() {
  Fixture f;
  const UnifiedPlan pf = make_plan(0, 512, {0}, false, 0xC0);
  CHECK(f.alloc.prepare(f.req(&pf)).ok);
  CHECK(f.alloc.prepare(f.req(&pf)).already_active);
  CHECK(f.mock.calls == 1);

  const uint64_t e = f.alloc.epoch();
  f.alloc.invalidate();  // Engine::publish_* bound something else
  CHECK(f.alloc.epoch() != e);
  CHECK(f.alloc.active_weights() == nullptr);
  const PreparedExecution re = f.alloc.prepare(f.req(&pf));
  CHECK(re.ok && !re.already_active && re.cache_hit);
  CHECK(f.mock.calls == 2);

  const uint64_t misses = f.alloc.compile_cache_misses();
  AllocateRequest r = f.req(&pf);
  r.held_granule_bytes = 4ull << 20;
  CHECK(f.alloc.prepare(r).cache_hit == false);
  r = f.req(&pf);
  r.active_classes_mask = ~bit(ObjectKind::graph);
  CHECK(f.alloc.prepare(r).cache_hit == false);
  CHECK(f.alloc.compile_cache_misses() == misses + 2);

  // Decode: the round width shapes the manifest request.
  const UnifiedPlan d = make_plan(1, 1, {0}, true, 0xC1);
  AllocateRequest dr = f.req(&d);
  CHECK(f.alloc.prepare(dr).ok);
  dr.work.round_width = 3;
  const PreparedExecution wide = f.alloc.prepare(dr);
  CHECK(wide.ok && !wide.already_active && !wide.cache_hit);

  // A new seeded pinned key changes the allocator's compile inputs: no stale fast path or cache hit.
  const uint64_t v = f.alloc.inputs_version();
  f.alloc.seed_session_keys({key_at(tiny_ids().exp[3])}, {});
  CHECK(f.alloc.inputs_version() != v);
  const PreparedExecution after_seed = f.alloc.prepare(dr);
  CHECK(after_seed.ok && !after_seed.already_active && !after_seed.cache_hit);
  CHECK(f.alloc.prepare(dr).already_active);
}

// Position-invariant passes (all K/V resident) share one compiled entry and stay active across chunks; passes that
// stream K/V compile per position.
void test_pos_invariance() {
  Fixture f;
  const UnifiedPlan inv = make_plan(0, 512, {0}, /*kv_resident=*/true, 0x11);
  CHECK(f.alloc.prepare(f.req(&inv, 0)).ok);
  const PreparedExecution next = f.alloc.prepare(f.req(&inv, 512));
  CHECK(next.ok && next.already_active);
  CHECK(f.mock.calls == 1);

  Fixture g;
  const UnifiedPlan var = make_plan(0, 512, {0}, /*kv_resident=*/false, 0x12);
  CHECK(g.alloc.prepare(g.req(&var, 0)).ok);
  const PreparedExecution moved = g.alloc.prepare(g.req(&var, 512));
  CHECK(moved.ok && !moved.already_active && !moved.cache_hit);
  CHECK(g.mock.calls == 2);
  CHECK(g.alloc.compile_cache_misses() == 2);
}

// A shared width can end the prompt or leave a tail. Even a position-invariant
// bind must distinguish them: the decode slots split a contiguous pull only where the pass can return to decode.
void test_shared_bind_promotions() {
  Fixture f;
  const UnifiedPlan pf = make_plan(0, 512, {}, true, 0x13);
  const Ids ids = tiny_ids();
  PoolLayout pool;
  pool.slots = {{ids.exp[0], 0, 8 * kMiB, true}, {ids.exp[3], 8 * kMiB, 8 * kMiB, true}};
  pool.end_bytes = 16 * kMiB;
  f.alloc.seed_decode_pool_layout(*pf.manifest, pool);
  auto req = [&](int pos, int end) {
    auto r = f.req(&pf, pos);
    r.prompt_end = end;
    return r;
  };
  auto first = req(0, 1152);
  (void)f.alloc.compile_ahead(first);  // join before preparing
  CHECK(f.alloc.prepare(first).ok && f.alloc.ahead_hits() == 1);
  CHECK(f.mock.clobbers == 2 && f.mock.promotions == 0 && f.mock.pull_groups == 1);
  CHECK(f.alloc.prepare(req(512, 1152)).already_active);

  CHECK(f.alloc.prepare(req(0, 1024)).ok);
  CHECK(f.mock.clobbers == 2 && f.mock.promotions == 2 && f.mock.pull_groups > 1);
  CHECK(f.alloc.prepare(req(512, 1024)).already_active);
  CHECK(f.alloc.prepare(req(0, 1152)).cache_hit && f.mock.promotions == 0);
  // A cut at 640 shifts the grid. The full pass after the cut now reaches the same prompt's end.
  CHECK(f.alloc.prepare(req(640, 1152)).cache_hit && f.mock.promotions == 2);
  const UnifiedPlan tail = make_plan(0, 128, {}, true, 0x14);
  CHECK(f.alloc.prepare(f.req(&tail, 1024)).ok && f.mock.promotions == 2);
}

// A pass projected from another shape's plan names its own layout and is re-checked against its pass budget before
// the backend is touched; a refusal changes nothing (the caller may recompute once).
void test_projection_budget_recheck() {
  Fixture f;
  const UnifiedPlan base = make_plan(0, 1024, {0, 1}, false, 0xBA5E);
  CHECK(f.alloc.prepare(f.req(&base)).ok);
  const auto w_before = f.alloc.active_weights();
  const uint64_t e_before = f.alloc.epoch();
  const int calls = f.mock.calls;

  UnifiedPlan chunk = base;
  chunk.shape.rows = 512;
  chunk.shape.pass_rows = 512;
  chunk.walk_plan.keep.clear();  // another shape: project by object key

  PrefillBudgets tight;
  tight.device_bytes = 1;
  PrefillBudgets roomy;
  roomy.device_bytes = 1ull << 40;
  HandPlanShape asked{};
  AllocateRequest r = f.req(&chunk, 1024);
  r.budget_for_shape = [&](const HandPlanShape& sh) -> std::optional<PrefillBudgets> {
    asked = sh;
    return tight;
  };
  const PreparedExecution refused = f.alloc.prepare(r);
  CHECK(!refused.ok);
  CHECK(refused.failure == PrepareFailure::rejected);
  CHECK(asked.rows == 512);
  CHECK(f.mock.calls == calls);
  CHECK(f.alloc.active_weights().get() == w_before.get());
  CHECK(f.alloc.epoch() == e_before);
  CHECK(f.alloc.active_layout_hash() == 0xBA5E);

  r.budget_for_shape = [&](const HandPlanShape&) -> std::optional<PrefillBudgets> { return roomy; };
  const PreparedExecution ok = f.alloc.prepare(r);
  CHECK(ok.ok && ok.projected && ok.cache_hit);  // compiled by the refused attempt, re-checked now
  CHECK(ok.layout_hash != 0xBA5E);
  CHECK(f.alloc.active_layout_hash() == ok.layout_hash);
  const auto w = f.alloc.active_weights();
  CHECK(w && w->resident.size() == 5 && resident_keys(*w) == f.mock.bound_resident_weights);

  // A cached projected entry is re-checked on every publish (budgets move with other sessions).
  f.alloc.invalidate();
  r.budget_for_shape = [&](const HandPlanShape&) -> std::optional<PrefillBudgets> { return tight; };
  const PreparedExecution later = f.alloc.prepare(r);
  CHECK(!later.ok && later.failure == PrepareFailure::rejected && later.cache_hit);
}

// The loop's snapshot: engine facts from the callback, every allocator field from the allocator alone.
void test_single_snapshot_producer() {
  Fixture f;
  const UnifiedPlan d = make_plan(1, 1, {0, 1}, true, 0x77);
  CHECK(f.alloc.prepare(f.req(&d)).ok);
  LoopContext ctx;
  ctx.allocator = &f.alloc;
  ctx.snapshot_state = [](const WorkBatch&) {
    RuntimeStateSnapshot st;
    st.budgets.device_bytes = 123;
    st.active_phase = 7;  // an engine-side guess never survives
    return st;
  };
  WorkBatch work;
  work.is_decode_round = true;
  const RuntimeStateSnapshot st = snapshot_runtime_state(ctx, work);
  CHECK(st.budgets.device_bytes == 123);
  CHECK(st.active_phase == 1);
  CHECK(st.active_layout_hash == 0x77);
  CHECK(st.active_weights.get() == f.alloc.active_weights().get());
  CHECK(st.prev_decode_resident_keys == d.resident_keys);

  f.alloc.invalidate();
  const RuntimeStateSnapshot st2 = snapshot_runtime_state(ctx, work);
  CHECK(st2.active_phase == -1);
  CHECK(st2.active_weights == nullptr);
  CHECK(st2.current_layers.empty());
}

// The host-tier facts a prompt's solve prices with (RuntimeStateSnapshot::session_pinned_keys,
// other_phase_off_gpu_keys): the allocator's own sets at the snapshot, copied, so a later seed, publish or clear()
// never moves them under a snapshot already taken; a decode round's snapshot copies neither (empty, whatever the
// engine callback or a reused snapshot held).
void test_prefill_facts_snapshot() {
  Fixture f;
  const Ids ids = tiny_ids();
  const uint64_t k0 = key_at(ids.exp[0]), k1 = key_at(ids.exp[1]), k2 = key_at(ids.exp[2]), k3 = key_at(ids.exp[3]);
  f.alloc.seed_session_keys({k2}, {k0});

  RuntimeStateSnapshot dec;
  dec.session_pinned_keys = {99};
  dec.other_phase_off_gpu_keys = {98};
  f.alloc.fill_snapshot(&dec);  // the default: a decode round's
  CHECK(dec.session_pinned_keys.empty() && dec.other_phase_off_gpu_keys.empty());

  RuntimeStateSnapshot a;
  f.alloc.fill_snapshot(&a, /*include_prefill_facts=*/true);
  CHECK(a.session_pinned_keys == f.alloc.session_pinned_keys());
  CHECK(a.session_pinned_keys == flyx::plan::KeySet{k2});
  CHECK(a.other_phase_off_gpu_keys == flyx::plan::KeySet{k0});

  // The loop's producer: a prompt's work gets the facts, a decode round's never does (an engine guess never survives).
  LoopContext ctx;
  ctx.allocator = &f.alloc;
  ctx.snapshot_state = [](const WorkBatch&) {
    RuntimeStateSnapshot st;
    st.session_pinned_keys = {7};
    st.other_phase_off_gpu_keys = {8};
    return st;
  };
  WorkBatch prompt;
  prompt.rows = 512;
  WorkBatch round;
  round.is_decode_round = true;
  const RuntimeStateSnapshot ps = snapshot_runtime_state(ctx, prompt);
  CHECK(ps.session_pinned_keys == a.session_pinned_keys && ps.other_phase_off_gpu_keys == a.other_phase_off_gpu_keys);
  for (int i = 0; i < 3; ++i) {
    const RuntimeStateSnapshot ds = snapshot_runtime_state(ctx, round);
    CHECK(ds.session_pinned_keys.empty() && ds.other_phase_off_gpu_keys.empty());
  }

  // Across rounds: a later seed changes the allocator, never a snapshot already taken.
  f.alloc.seed_session_keys({k3}, {});
  CHECK(a.session_pinned_keys == flyx::plan::KeySet{k2});
  RuntimeStateSnapshot b;
  f.alloc.fill_snapshot(&b, true);
  CHECK(b.session_pinned_keys == (flyx::plan::KeySet{k2, k3}));
  CHECK(b.other_phase_off_gpu_keys == flyx::plan::KeySet{k0});

  // A publish whose plan reads expert 1 in place pins it (prepare's commit swaps the set): the snapshots stand.
  UnifiedPlan pf = make_plan(0, 512, {0}, /*kv_resident=*/false, 0x5A);
  pf.walk_plan.keep[size_t(ids.exp[1])] = Keep::host_read;
  const ResourceManifest solved = *pf.manifest;
  const ManifestRequest solved_mr = pf.manifest_req;
  attach_solved(&pf, solved, solved_mr);
  CHECK(f.alloc.prepare(f.req(&pf)).ok);
  CHECK(f.alloc.session_pinned_keys().count(k1) == 1);
  CHECK(a.session_pinned_keys == flyx::plan::KeySet{k2});
  CHECK(b.session_pinned_keys == (flyx::plan::KeySet{k2, k3}));
  RuntimeStateSnapshot c;
  f.alloc.fill_snapshot(&c, true);
  CHECK(c.session_pinned_keys == f.alloc.session_pinned_keys() && c.session_pinned_keys.count(k1) == 1);

  // clear() drops the allocator's sets; the snapshots own theirs (nothing dangles).
  f.alloc.clear();
  CHECK(b.session_pinned_keys.size() == 2 && b.other_phase_off_gpu_keys.count(k0) == 1);
  CHECK(c.session_pinned_keys.count(k1) == 1);
  RuntimeStateSnapshot d;
  f.alloc.fill_snapshot(&d, true);
  CHECK(d.session_pinned_keys.empty() && d.other_phase_off_gpu_keys.empty());
}

constexpr size_t kNpos = std::string::npos;

uint64_t need_device(const WalkResult& w) {
  return w.held_peak_bytes > 0 ? w.held_peak_bytes : w.peak_bytes;
}

// The WalkSource PlanAllocator builds for a plan.
WalkSource source_of(const UnifiedPlan& p, const HandPlan* manual = nullptr) {
  WalkSource s;
  s.phase = p.phase;
  s.walk_plan = &p.walk_plan;
  s.manifest = p.manifest.get();
  s.layout_hash = p.layout_hash;
  s.shape = p.shape;
  s.kv_indexed = p.kv_indexed;
  s.resident_keys = &p.resident_keys;
  s.host_read_keys = &p.host_read_keys;
  s.host_compute_keys = &p.host_compute_keys;
  s.off_gpu_keys = &p.off_gpu_keys;
  s.hand_plan = manual;
  return s;
}

int id_of_key(const ResourceManifest& m, uint64_t key) {
  for (const auto& o : m.objects)
    if (o.key == key) return o.id;
  return -1;
}

// The planner's own walk over the live budget is refused like any other: there is no exemption for a walk the planner
// chose over budget. Device, pinned and private RAM are each checked; nothing is published until it fits.
void test_planner_own_walk_over_budget_refused() {
  Fixture f;
  const UnifiedPlan pf = make_plan(0, 512, {0, 1}, /*kv_resident=*/false, 0xF1);
  const WalkResult& wr = pf.walk_result;
  const uint64_t need = need_device(wr);
  CHECK(need > 0 && wr.host_peak_bytes > 0);
  if (need == 0 || wr.host_peak_bytes == 0) return;
  BudgetProbe probe;
  PrefillBudgets b = device_budget(need - 1);
  probe.answer = b;
  AllocateRequest r = f.req(&pf);
  r.budget_for_shape = probe.fn();
  const uint64_t e0 = f.alloc.epoch();
  const PreparedExecution over = f.alloc.prepare(r);
  CHECK(!over.ok && over.failure == PrepareFailure::rejected && over.budget_checked);
  CHECK(!over.projected && !over.retiered && over.projection == ProjectionSource::own);  // the planner's own walk
  CHECK(over.error.find("exceeds the live budgets") != kNpos);
  CHECK(probe.queries == 1 && probe.last.rows == 512);
  CHECK(f.mock.calls == 0 && f.alloc.epoch() == e0 && f.alloc.active_weights() == nullptr);

  b.device_bytes = need;
  b.pinned_bytes = wr.host_peak_bytes - 1;
  probe.answer = b;
  CHECK(f.alloc.prepare(r).failure == PrepareFailure::rejected);
  b.pinned_bytes = wr.host_peak_bytes;
  b.ram_bytes = wr.host_peak_bytes + wr.private_pageable_bytes - 1;
  probe.answer = b;
  CHECK(f.alloc.prepare(r).failure == PrepareFailure::rejected);
  CHECK(f.mock.calls == 0 && f.alloc.epoch() == e0);

  b.ram_bytes += 1;  // at the limit: bound once, from the entry the refused attempts compiled
  probe.answer = b;
  const PreparedExecution ok = f.alloc.prepare(r);
  CHECK(ok.ok && ok.budget_checked && ok.cache_hit && !ok.already_active && f.mock.calls == 1);
  CHECK(ok.layout_hash == 0xF1 && f.alloc.compile_cache_misses() == 1);
}

// A decode plan whose walk the allocator makes itself (here: another class mask) is admitted with the pageable expert
// stage its rounds take beside the pool (core/plan/pageable_stage.h), priced for the plan's rounds; plans that differ
// only in those rounds are not served each other's compiled peaks.
uint64_t held_in(const std::string& error) {
  const size_t at = error.find("held ");
  return at == std::string::npos ? 0 : std::stoull(error.substr(at + 5));
}

void test_decode_pageable_stage_admitted() {
  const ManifestRequest mr = solved_request(1, 1);
  Ids ids;
  const ResourceManifest m = tiny_manifest(mr, &ids);
  auto staged_plan = [&](int round_rows, uint64_t hash) {
    UnifiedPlan p = make_plan(1, 1, {0, 1}, true, hash);
    p.walk_plan.host_pageable.assign(m.objects.size(), 0);
    for (int e : {2, 3}) {
      p.walk_plan.keep[size_t(ids.exp[e])] = Keep::host_read;
      p.walk_plan.host_pageable[size_t(ids.exp[e])] = 1;
    }
    attach_solved(&p, m, mr);
    if (round_rows > 0) p.pageable_stage_rounds = PageableStageRounds{round_rows, {{0, 1}}};
    return p;
  };
  const UnifiedPlan none = staged_plan(0, 0x57A0), one = staged_plan(1, 0x57A1), two = staged_plan(2, 0x57A2);
  auto refused_held = [&](Fixture& f, const UnifiedPlan& p) {
    BudgetProbe probe;
    probe.answer = device_budget(1);
    AllocateRequest r = f.req(&p);
    r.active_classes_mask = ~bit(ObjectKind::graph);  // not the planner's walk: the allocator walks and checks it
    r.budget_for_shape = probe.fn();
    const PreparedExecution out = f.alloc.prepare(r);
    CHECK(!out.ok && out.failure == PrepareFailure::rejected && out.budget_checked && probe.queries == 1);
    return held_in(out.error);
  };
  Fixture f;
  const uint64_t pool = refused_held(f, none);
  const uint64_t held1 = refused_held(f, one);
  const uint64_t held2 = refused_held(f, two);
  std::fprintf(stderr, "decode stage admitted: pool %llu, 1 row %llu, 2 rows %llu\n", (unsigned long long)pool,
               (unsigned long long)held1, (unsigned long long)held2);
  CHECK(pool > 0);
  CHECK(held1 == pool + 8 * kMiB);   // one row x top_k 1: the one 8 MiB group a round can route to
  CHECK(held2 == pool + 16 * kMiB);  // two rows: both pageable groups, not a cached peak of the one-row plan
  CHECK(f.mock.calls == 0);

  Fixture g;
  BudgetProbe probe;
  AllocateRequest r = g.req(&two);
  r.active_classes_mask = ~bit(ObjectKind::graph);
  r.budget_for_shape = probe.fn();
  probe.answer = device_budget(held2 - 1);  // the pool fits, the stage beside it does not
  const PreparedExecution over = g.alloc.prepare(r);
  CHECK(!over.ok && over.failure == PrepareFailure::rejected && g.mock.calls == 0);
  probe.answer = device_budget(held2);
  const PreparedExecution fits = g.alloc.prepare(r);
  CHECK(fits.ok && fits.budget_checked && g.mock.calls == 1);
  CHECK(g.mock.last_device_budget_bytes == pool);  // Keep the stage reserved until the backend takes it.
  CHECK(g.mock.bound.count(key_at(ids.exp[3])) && g.mock.bound[key_at(ids.exp[3])].host_tier == FLYX_RES_HOST_PAGEABLE);
}

// Budgets drift between passes: a cache hit and the fast path of a bound prefill pass are checked again (one query a
// pass, no publish); unknown budgets refuse; no callback binds unchecked and says so.
void test_budget_drift_cache_and_fast_path() {
  Fixture f;
  const UnifiedPlan pf = make_plan(0, 512, {0}, /*kv_resident=*/true, 0xD7);  // position-invariant passes
  BudgetProbe probe;
  const PrefillBudgets roomy = device_budget(1ull << 40);
  const PrefillBudgets tight = device_budget(1);
  probe.answer = roomy;
  AllocateRequest r = f.req(&pf, 0);
  r.budget_for_shape = probe.fn();
  CHECK(f.alloc.prepare(r).ok && f.mock.calls == 1 && probe.queries == 1);

  AllocateRequest next = f.req(&pf, 512);
  next.budget_for_shape = probe.fn();
  const PreparedExecution again = f.alloc.prepare(next);
  CHECK(again.ok && again.already_active && again.budget_checked && probe.queries == 2 && f.mock.calls == 1);

  // Another session took memory: the bound pass no longer fits, and the fast path does not let it through.
  probe.answer = tight;
  const auto w = f.alloc.active_weights();
  const uint64_t e = f.alloc.epoch();
  const uint64_t skips = f.alloc.fast_path_skips();
  AllocateRequest third = f.req(&pf, 1024);
  third.budget_for_shape = probe.fn();
  const PreparedExecution drift = f.alloc.prepare(third);
  CHECK(!drift.ok && drift.failure == PrepareFailure::rejected && !drift.already_active && probe.queries == 3);
  CHECK(f.mock.calls == 1 && f.alloc.epoch() == e && f.alloc.active_weights().get() == w.get());
  CHECK(f.alloc.fast_path_skips() == skips && f.alloc.active_layout_hash() == 0xD7);

  // After another publish the plan comes back from the compile cache: checked again, refused while over.
  const UnifiedPlan other = make_plan(0, 512, {2}, true, 0xD8);
  probe.answer = roomy;
  AllocateRequest ro = f.req(&other);
  ro.budget_for_shape = probe.fn();
  CHECK(f.alloc.prepare(ro).ok && f.mock.calls == 2);
  probe.answer = tight;
  const PreparedExecution hit = f.alloc.prepare(r);
  CHECK(!hit.ok && hit.cache_hit && hit.failure == PrepareFailure::rejected && f.mock.calls == 2);
  CHECK(f.alloc.active_layout_hash() == 0xD8);
  probe.answer = roomy;
  const PreparedExecution back = f.alloc.prepare(r);
  CHECK(back.ok && back.cache_hit && !back.already_active && f.mock.calls == 3);

  // Unknown budgets (the callback answers nothing) are an error, never a pass.
  f.alloc.invalidate();
  probe.answer = std::nullopt;
  const PreparedExecution unknown = f.alloc.prepare(r);
  CHECK(!unknown.ok && unknown.failure == PrepareFailure::rejected && unknown.error.find("unavailable") != kNpos);
  CHECK(f.mock.calls == 3);
  // No callback (a mock without memory facts): bound unchecked, and said so.
  const PreparedExecution unchecked = f.alloc.prepare(f.req(&pf));
  CHECK(unchecked.ok && !unchecked.budget_checked && f.mock.calls == 4);
}

// Steady decode: the planner's own round walk is bound without a query, and steady rounds make none (no compile, no
// publish, no budget query); a decode walk the session's facts re-tiered is checked once, when it is bound.
void test_steady_decode_no_budget_query() {
  Fixture f;
  const UnifiedPlan d = make_plan(1, 1, {0, 1}, true, 0xDEC);
  BudgetProbe probe;
  probe.answer = device_budget(1);  // would refuse anything checked
  AllocateRequest r = f.req(&d);
  r.budget_for_shape = probe.fn();
  const PreparedExecution first = f.alloc.prepare(r);
  CHECK(first.ok && !first.budget_checked && probe.queries == 0 && f.mock.calls == 1);
  const uint64_t misses = f.alloc.compile_cache_misses(), hits = f.alloc.compile_cache_hits();
  for (int i = 0; i < 16; ++i) {
    const PreparedExecution round = f.alloc.prepare(r);
    CHECK(round.ok && round.already_active && !round.budget_checked);
  }
  CHECK(probe.queries == 0 && f.mock.calls == 1 && f.alloc.fast_path_skips() == 16);
  CHECK(f.alloc.compile_cache_misses() == misses && f.alloc.compile_cache_hits() == hits);

  Fixture g;
  g.alloc.seed_host_pageable_keys({key_at(tiny_ids().exp[3])});  // load put expert 3's host copy in pageable RAM
  AllocateRequest gr = g.req(&d);
  gr.budget_for_shape = probe.fn();
  const PreparedExecution refused = g.alloc.prepare(gr);
  CHECK(!refused.ok && refused.failure == PrepareFailure::rejected && refused.retiered && probe.queries == 1);
  CHECK(g.mock.calls == 0);
  probe.answer = device_budget(1ull << 40);
  const PreparedExecution bound = g.alloc.prepare(gr);
  CHECK(bound.ok && bound.retiered && bound.budget_checked && bound.layout_hash != 0xDEC && probe.queries == 2);
  for (int i = 0; i < 4; ++i) CHECK(g.alloc.prepare(gr).already_active);
  CHECK(probe.queries == 2 && g.mock.calls == 1);
}

// A steady decode layout names every object's host tier (device-only rows lent with HOST_NONE): bound as the
// planner's own, under its hash, so the planner's steady fast path (active hash == decode layout's) holds from round 2 on.
void test_decode_explicit_tiers_keep_planner_hash() {
  Fixture f;
  const Ids ids = tiny_ids();
  UnifiedPlan d = make_plan(1, 1, {0, 1}, /*kv_resident=*/true, 0xD0D0);
  const size_t n = d.walk_plan.keep.size();
  d.walk_plan.host_tier.assign(n, int8_t(FLYX_RES_HOST_PINNED));
  for (size_t id = 0; id < n; ++id) {
    const Keep k = d.walk_plan.keep[id];
    if (k == Keep::resident || k == Keep::lent) d.walk_plan.host_tier[id] = int8_t(FLYX_RES_HOST_NONE);
  }
  CHECK(d.walk_plan.keep[size_t(ids.rows)] == Keep::lent);
  const ResourceManifest m = *d.manifest;
  const ManifestRequest mr = d.manifest_req;
  attach_solved(&d, m, mr);
  const PassProjection pr = project_pass_walk_plan(source_of(d), m, false, {});
  CHECK(pr.ok && pr.source == ProjectionSource::own && pr.same_as_source && !pr.retiered);
  CHECK(pr.wp.host_tier[size_t(ids.rows)] == int8_t(FLYX_RES_HOST_NONE));
  const PreparedExecution r = f.alloc.prepare(f.req(&d));
  CHECK(r.ok && !r.projected && !r.retiered && r.layout_hash == 0xD0D0 && f.alloc.active_layout_hash() == 0xD0D0);
  CHECK(f.mock.bound[key_at(ids.rows)].host_tier == FLYX_RES_HOST_NONE);
}

// The live budgets count what the bound plan holds as reclaimable (compute_prefill_budgets): the bound walk's whole
// peak is compared once, so a pass that holds all it needs still fits on the fast path.
void test_reclaimable_held_counted_once() {
  Fixture f;
  const UnifiedPlan pf = make_plan(0, 512, {0, 1}, /*kv_resident=*/true, 0xAC);
  const uint64_t need = need_device(pf.walk_result);
  const uint64_t host = pf.walk_result.host_peak_bytes;
  PrefillBudgetInputs in;
  in.device_total_bytes = 8ull << 30;
  in.device_reserve_override_bytes = 0;
  in.device_free_bytes = paged_prefill_device_reserve(in.device_total_bytes, false, 0, 0, 0);  // the reserve alone
  in.live_paged_pool_device_bytes = need;  // the bound walk's held VRAM
  in.pinned_cap_bytes = std::max<uint64_t>(host, 1);
  in.pinned_usage_bytes = host;  // the bound walk's pinned slabs
  in.live_paged_pinned_bytes = host;
  const PrefillBudgets held = compute_prefill_budgets(in);
  CHECK(held.device_bytes == need);

  BudgetProbe probe;
  probe.answer = device_budget(1ull << 40);
  AllocateRequest r = f.req(&pf);
  r.budget_for_shape = probe.fn();
  CHECK(f.alloc.prepare(r).ok && f.mock.calls == 1);
  probe.answer = held;
  const PreparedExecution again = f.alloc.prepare(r);
  CHECK(again.ok && again.already_active && again.budget_checked && f.mock.calls == 1);
  // Charging the held pool twice (not reclaimable) would refuse the pass its own memory.
  PrefillBudgetInputs naive = in;
  naive.live_paged_pool_device_bytes = 0;
  probe.answer = compute_prefill_budgets(naive);
  CHECK(!f.alloc.prepare(r).ok && f.mock.calls == 1);
}

// A narrowed pass keeps its solve's walk plan and manifest (prefill_pass_shape); its own manifest lists the same
// objects in another order. Every decision binds by key: keep, CPU target, host tier, ownership and depth.
void test_same_count_reorder_restored_by_key() {
  Fixture f;
  const Ids ids = tiny_ids();
  UnifiedPlan base = make_plan(0, 512, {0}, /*kv_resident=*/false, 0x0EDE);
  WalkPlan& wp = base.walk_plan;
  const size_t n = wp.keep.size();
  wp.keep[size_t(ids.exp[1])] = Keep::host_read;
  wp.keep[size_t(ids.exp[2])] = Keep::host_read;
  wp.compute_target.assign(n, FLYX_RES_COMPUTE_GPU);
  wp.compute_target[size_t(ids.exp[1])] = FLYX_RES_COMPUTE_CPU;
  wp.compute_target[size_t(ids.exp[2])] = FLYX_RES_COMPUTE_GPU_HOST_READ;
  wp.ownership.assign(n, OwnershipPolicy::keep_host_for_streaming);
  wp.ownership[size_t(ids.exp[0])] = OwnershipPolicy::single_copy;
  wp.host_tier.assign(n, int8_t(FLYX_RES_HOST_UNSPECIFIED));
  wp.host_tier[size_t(ids.exp[0])] = int8_t(FLYX_RES_HOST_NONE);
  wp.host_tier[size_t(ids.exp[2])] = int8_t(FLYX_RES_HOST_PINNED);
  wp.host_tier[size_t(ids.exp[3])] = int8_t(FLYX_RES_HOST_PAGEABLE);
  wp.hold_between_uses.assign(n, 0);
  wp.hold_between_uses[size_t(ids.exp[3])] = 1;
  wp.pull_ahead = 2;
  wp.stage_ahead = 1;
  const ResourceManifest solved = *base.manifest;  // attach_solved replaces the plan's manifest: pass a copy
  const ManifestRequest solved_mr = base.manifest_req;
  attach_solved(&base, solved, solved_mr);

  UnifiedPlan pass = base;  // only the shape changes
  pass.shape.rows = 256;
  pass.shape.pass_rows = 256;
  AllocateRequest r = f.req(&pass);
  r.build_manifest = [](const ManifestRequest& mr) { return reversed_tiny(mr); };
  const PreparedExecution res = f.alloc.prepare(r);
  CHECK(res.ok && res.projected && !res.retiered);
  CHECK(res.projection == ProjectionSource::by_key && res.missing_objects == 0);
  CHECK(f.mock.calls == 1 && f.mock.last_pull_ahead == 2 && f.mock.last_stage_ahead == 1);
  const auto at = [&](int id) { return f.mock.bound[key_at(id)]; };
  CHECK(at(ids.exp[0]).keep == FLYX_RES_KEEP_RESIDENT && at(ids.exp[0]).host_tier == FLYX_RES_HOST_NONE &&
        at(ids.exp[0]).single_copy == 1);
  CHECK(at(ids.exp[1]).keep == FLYX_RES_KEEP_HOST_READ && at(ids.exp[1]).compute_target == FLYX_RES_COMPUTE_CPU &&
        at(ids.exp[1]).single_copy == 0);
  CHECK(at(ids.exp[2]).keep == FLYX_RES_KEEP_HOST_READ &&
        at(ids.exp[2]).compute_target == FLYX_RES_COMPUTE_GPU_HOST_READ &&
        at(ids.exp[2]).host_tier == FLYX_RES_HOST_PINNED);
  CHECK(at(ids.exp[3]).keep == FLYX_RES_KEEP_STREAMED && at(ids.exp[3]).host_tier == FLYX_RES_HOST_PAGEABLE);
  CHECK(at(ids.embed).keep == FLYX_RES_KEEP_RESIDENT && at(ids.kv).keep == FLYX_RES_KEEP_STREAMED &&
        at(ids.rows).keep == FLYX_RES_KEEP_STREAMED);

  // The bound layout is named by the bound walk: the projection's own hash over the reordered manifest.
  const ResourceManifest target = reversed_tiny(solved_request(0, 256));
  const PassProjection pr = project_pass_walk_plan(source_of(pass), target, false, {});
  CHECK(pr.ok && pr.source == ProjectionSource::by_key && pr.per_id_adopted);
  CHECK(pr.wp.hold_between_uses.size() == n &&
        pr.wp.hold_between_uses[size_t(id_of_key(target, key_at(ids.exp[3])))] == 1);
  const uint64_t expect = compute_plan_layout_hash(
      target, pr.wp, HandPlanShape{256, ManifestOrder::pass_by_pass, 0, 256}, 0, ~0u, false);
  CHECK(res.layout_hash == expect && res.layout_hash != 0x0EDE && f.alloc.active_layout_hash() == expect);
}

// Every per-object decision follows its key across reorder and a resized object set: the source object the pass lacks
// is dropped (its hold ends at the pass), the object the source lacks takes its kind's rule and is named missing.
void test_projection_fields_by_key() {
  const ManifestRequest mr = solved_request(0, 512);
  Ids ids;
  ResourceManifest sm = tiny_manifest(mr, &ids);
  {
    ResourceObject extra;
    extra.name = "L1.dense";
    extra.kind = ObjectKind::dense_weights;
    extra.owner = {OwnerKind::layer, 1};
    extra.bytes = 4 * kMiB;
    sm.add_object(std::move(extra));
  }
  ResourceManifest tm = tiny_manifest(mr);
  {
    ResourceObject tap;
    tap.name = "tap";
    tap.kind = ObjectKind::feature_tap;
    tap.owner = {OwnerKind::region, 0};
    tap.bytes = kMiB;
    tm.add_object(std::move(tap));
  }
  tm = permuted(tm, reversed_ids(tm.objects.size()));
  const size_t n = sm.objects.size();
  const size_t extra_id = n - 1;
  WalkPlan sw = floor_plan(sm);
  sw.keep[size_t(ids.embed)] = Keep::resident;
  sw.keep[size_t(ids.exp[0])] = Keep::resident;
  sw.keep[size_t(ids.exp[1])] = Keep::host_read;
  sw.keep[extra_id] = Keep::resident;
  sw.compute_target.assign(n, FLYX_RES_COMPUTE_GPU);
  sw.compute_target[size_t(ids.exp[1])] = FLYX_RES_COMPUTE_CPU;
  sw.ownership.assign(n, OwnershipPolicy::keep_host_for_streaming);
  sw.ownership[size_t(ids.exp[0])] = OwnershipPolicy::single_copy;
  sw.host_tier.assign(n, int8_t(FLYX_RES_HOST_UNSPECIFIED));
  sw.host_tier[size_t(ids.exp[0])] = int8_t(FLYX_RES_HOST_NONE);
  sw.host_tier[size_t(ids.exp[3])] = int8_t(FLYX_RES_HOST_PAGEABLE);
  sw.hold_between_uses.assign(n, 0);
  sw.hold_between_uses[size_t(ids.exp[3])] = 1;
  sw.hold_between_uses[extra_id] = 1;
  sw.moves_off_device_in_other_phase.assign(n, 0);
  sw.moves_off_device_in_other_phase[size_t(ids.exp[0])] = 1;
  sw.host_pageable.assign(n, 0);
  sw.host_pageable[size_t(ids.exp[3])] = 1;
  sw.host_file_backed.assign(n, 0);
  sw.host_file_backed[size_t(ids.exp[2])] = 1;
  sw.pull_ahead = 3;
  sw.stage_ahead = 2;
  WalkSource src;
  src.phase = 0;
  src.walk_plan = &sw;
  src.manifest = &sm;
  const PassProjection pr = project_pass_walk_plan(src, tm, false, {});
  CHECK(pr.ok && pr.source == ProjectionSource::by_key && !pr.same_as_source && !pr.retiered);
  CHECK(pr.dropped == 1 && pr.missing == 1 && pr.per_id_adopted);
  CHECK(pr.wp.pull_ahead == 3 && pr.wp.stage_ahead == 2);
  int matched = 0;
  for (const auto& o : tm.objects) {
    const size_t t = size_t(o.id);
    const int s = id_of_key(sm, o.key);
    if (s < 0) {  // the tap: its kind's rule
      CHECK(o.kind == ObjectKind::feature_tap && pr.wp.keep[t] == Keep::streamed);
      CHECK(pr.wp.hold_between_uses[t] == 0 && pr.wp.moves_off_device_in_other_phase[t] == 0);
      CHECK(pr.wp.ownership[t] == OwnershipPolicy::keep_host_for_streaming);
      CHECK(pr.wp.host_tier[t] == int8_t(FLYX_RES_HOST_UNSPECIFIED) && pr.wp.host_pageable[t] == 0);
      continue;
    }
    ++matched;
    const size_t si = size_t(s);
    CHECK(pr.wp.keep[t] == sw.keep[si]);
    CHECK(pr.wp.compute_target[t] == sw.compute_target[si]);
    CHECK(pr.wp.ownership[t] == sw.ownership[si]);
    CHECK(pr.wp.host_tier[t] == sw.host_tier[si]);
    CHECK(pr.wp.hold_between_uses[t] == sw.hold_between_uses[si]);
    CHECK(pr.wp.moves_off_device_in_other_phase[t] == sw.moves_off_device_in_other_phase[si]);
    CHECK(pr.wp.host_pageable[t] == sw.host_pageable[si]);
    CHECK(pr.wp.host_file_backed[t] == sw.host_file_backed[si]);
  }
  CHECK(matched == int(n) - 1);
  CHECK(pr.wp.compute_target[size_t(id_of_key(tm, key_at(ids.exp[1])))] == FLYX_RES_COMPUTE_CPU);

  // The same keys in the same order: the identity, the source's own walk plan.
  const ResourceManifest same = tiny_manifest(mr);
  WalkPlan own = floor_plan(same);
  own.keep[size_t(ids.exp[0])] = Keep::resident;
  own.hold_between_uses.assign(same.objects.size(), 0);
  own.hold_between_uses[size_t(ids.exp[2])] = 1;
  WalkSource os;
  os.walk_plan = &own;
  os.manifest = &same;
  const PassProjection po = project_pass_walk_plan(os, tiny_manifest(solved_request(0, 128)), false, {});
  CHECK(po.ok && po.source == ProjectionSource::own && po.same_as_source && po.dropped == 0 && po.missing == 0);

  // A source whose keys repeat cannot carry decisions by key: refused, never guessed.
  ResourceManifest dup = same;
  dup.objects[1].key = dup.objects[0].key;
  os.manifest = &dup;
  const PassProjection pd = project_pass_walk_plan(os, same, false, {});
  CHECK(!pd.ok && pd.error.find("share one stable key") != kNpos);
}

// The session's host-tier facts apply where the plan left a tier open; the plan's own depth stands (no constant).
void test_host_tier_facts() {
  const ManifestRequest mr = solved_request(0, 512);
  Ids ids;
  const ResourceManifest m = tiny_manifest(mr, &ids);
  const size_t n = m.objects.size();
  const auto key = [&](int id) { return m.objects[size_t(id)].key; };
  const auto exp = [&](int e) { return size_t(ids.exp[e]); };
  WalkPlan sw = floor_plan(m);
  sw.keep[size_t(ids.embed)] = Keep::resident;
  sw.keep[exp(0)] = Keep::resident;
  sw.pull_ahead = 1;
  sw.stage_ahead = 1;
  WalkSource src;
  src.walk_plan = &sw;
  src.manifest = &m;

  // Tiers fixed at load: expert 3's host copy is pageable; the walk says so and keeps the plan's stage depth.
  flyx::plan::KeySet pg = {key(ids.exp[3])};
  HostTierFacts fixed;
  fixed.fixed = true;
  fixed.fixed_pageable_keys = &pg;
  PassProjection a = project_pass_walk_plan(src, m, false, fixed);
  CHECK(a.ok && a.retiered && !a.same_as_source && a.wp.host_pageable.size() == n);
  CHECK(a.ok && a.wp.host_pageable[exp(3)] == 1 && a.wp.stage_ahead == 1);
  sw.stage_ahead = 0;  // 0 = pull_ahead: kept, never raised to 2
  a = project_pass_walk_plan(src, m, false, fixed);
  CHECK(a.ok && a.wp.stage_ahead == 0);
  sw.keep[exp(2)] = Keep::host_read;  // a host_read copy is pinned whatever its load tier
  pg.insert(key(ids.exp[2]));
  a = project_pass_walk_plan(src, m, false, fixed);
  CHECK(a.ok && a.wp.host_pageable[exp(2)] == 0 && a.wp.host_pageable[exp(3)] == 1);
  // Nothing in the fixed set: an unchanged plan is the planner's own.
  const flyx::plan::KeySet none;
  HostTierFacts fixed_none;
  fixed_none.fixed = true;
  fixed_none.fixed_pageable_keys = &none;
  a = project_pass_walk_plan(src, m, false, fixed_none);
  CHECK(a.ok && !a.retiered && a.same_as_source && a.wp.host_pageable.empty());
  // The plan's explicit tiers stand.
  WalkPlan tiered = sw;
  tiered.host_tier.assign(n, int8_t(FLYX_RES_HOST_PINNED));
  WalkSource ts = src;
  ts.walk_plan = &tiered;
  a = project_pass_walk_plan(ts, m, false, fixed);
  CHECK(a.ok && !a.retiered && a.same_as_source);

  // Read in place by another phase: pinned; a prefill pass's pageable K/V stays pageable (its write-backs stream).
  WalkPlan pgp = floor_plan(m);
  pgp.host_pageable.assign(n, 0);
  pgp.host_pageable[exp(3)] = 1;
  pgp.host_pageable[size_t(ids.kv)] = 1;
  pgp.stage_ahead = 2;
  WalkSource ps = src;
  ps.walk_plan = &pgp;
  const flyx::plan::KeySet pinned = {key(ids.exp[3]), key(ids.kv)};
  HostTierFacts pin;
  pin.session_pinned_keys = &pinned;
  a = project_pass_walk_plan(ps, m, false, pin);
  CHECK(a.ok && a.retiered && a.wp.host_pageable[exp(3)] == 0 && a.wp.host_pageable[size_t(ids.kv)] == 1);
  CHECK(a.ok && a.wp.stage_ahead == 2);  // the K/V still stages
  ps.phase = 1;                          // a decode round: the K/V is read in place, pinned; nothing left to stage
  a = project_pass_walk_plan(ps, m, false, pin);
  CHECK(a.ok && a.wp.host_pageable[size_t(ids.kv)] == 0 && a.wp.stage_ahead == 0);

  // No ownership decisions: a resident another phase moves off the device keeps its host copy.
  const flyx::plan::KeySet off = {key(ids.exp[0])};
  HostTierFacts other;
  other.other_phase_off_gpu_keys = &off;
  a = project_pass_walk_plan(src, m, false, other);
  CHECK(a.ok && a.retiered && a.wp.moves_off_device_in_other_phase.size() == n &&
        a.wp.moves_off_device_in_other_phase[exp(0)] == 1);
  WalkPlan owned = sw;
  owned.ownership.assign(n, OwnershipPolicy::single_copy);
  WalkSource os = src;
  os.walk_plan = &owned;
  a = project_pass_walk_plan(os, m, false, other);
  CHECK(a.ok && !a.retiered && a.wp.moves_off_device_in_other_phase.empty());
}

// A manual plan may mix single_copy and ordinary residents: each ordinary resident another phase moves off the device
// keeps its host copy, by key (the walk charges it); a single_copy one does not. A solve's arrays are its own pricing:
// the same mixed ownership, or a mask it set, is never completed.
void test_manual_mixed_ownership_moves_off() {
  const ManifestRequest mr = solved_request(0, 512);
  Ids ids;
  const ResourceManifest m = tiny_manifest(mr, &ids);
  const size_t n = m.objects.size();
  const auto key = [&](int id) { return m.objects[size_t(id)].key; };
  const size_t dense = size_t(ids.dense), e0 = size_t(ids.exp[0]), e1 = size_t(ids.exp[1]), e2 = size_t(ids.exp[2]),
               e3 = size_t(ids.exp[3]);
  WalkPlan sw = floor_plan(m);
  for (size_t id : {dense, e0, e1, e2}) sw.keep[id] = Keep::resident;
  sw.ownership.assign(n, OwnershipPolicy::keep_host_for_streaming);
  sw.ownership[e0] = OwnershipPolicy::single_copy;
  const flyx::plan::KeySet off = {key(ids.dense), key(ids.exp[0]), key(ids.exp[1]), key(ids.exp[3])};
  HostTierFacts facts;
  facts.other_phase_off_gpu_keys = &off;
  HandPlan manual_rules;
  manual_rules.default_keep = Keep::resident;
  WalkSource src;
  src.walk_plan = &sw;
  src.manifest = &m;
  src.hand_plan = &manual_rules;

  const auto moves = [](const PassProjection& p, size_t id) {
    return id < p.wp.moves_off_device_in_other_phase.size() ? int(p.wp.moves_off_device_in_other_phase[id]) : 0;
  };
  PassProjection a = project_pass_walk_plan(src, m, false, facts);
  CHECK(a.ok && a.retiered && !a.same_as_source && a.wp.moves_off_device_in_other_phase.size() == n);
  CHECK(moves(a, dense) == 1 && moves(a, e1) == 1);  // ordinary residents another phase moves off
  CHECK(moves(a, e0) == 0);                          // single_copy: its only copy moves
  CHECK(moves(a, e2) == 0 && moves(a, e3) == 0);     // not moved off / not resident
  const WalkOptions o = contract_options(0);
  const WalkResult before = walk(m, sw, o);
  const WalkResult after = walk(m, a.wp, o);
  CHECK(before.valid && after.valid && before.other_phase_host_bytes == 0);
  CHECK(after.other_phase_host_bytes == m.objects[dense].bytes + m.objects[e1].bytes);

  // A set bit stands; the open ones are completed.
  sw.moves_off_device_in_other_phase.assign(n, 0);
  sw.moves_off_device_in_other_phase[e2] = 1;
  a = project_pass_walk_plan(src, m, false, facts);
  CHECK(a.ok && a.retiered && moves(a, e2) == 1 && moves(a, dense) == 1 && moves(a, e1) == 1 && moves(a, e0) == 0);
  // A decode round: never derived.
  WalkSource dec = src;
  dec.phase = 1;
  a = project_pass_walk_plan(dec, m, false, facts);
  CHECK(a.ok && !a.retiered && a.same_as_source);

  // The solve's mask (given or absent with its ownership) is its own.
  WalkSource solve = src;
  solve.hand_plan = nullptr;
  a = project_pass_walk_plan(solve, m, false, facts);
  CHECK(a.ok && !a.retiered && a.same_as_source && moves(a, e1) == 0 && moves(a, e2) == 1);
  sw.moves_off_device_in_other_phase.clear();
  a = project_pass_walk_plan(solve, m, false, facts);
  CHECK(a.ok && !a.retiered && a.same_as_source && a.wp.moves_off_device_in_other_phase.empty());

  // Through the allocator: a manual plan (no manifest: the planner's hand-plan path) is completed and named by its
  // own layout; an automatic plan with identical content (same arrays, same hand_plan) binds unchanged under the
  // planner's hash.  Manual is the explicit origin alone: all-default rules count, an exported hand_plan does not,
  // and a preset moves_off mask stands uncompleted for an automatic plan (never cleared, never filled).
  struct OriginCase {
    bool manual;
    bool preset_mask;
    bool default_rules;
  };
  for (const OriginCase c : {OriginCase{true, false, false}, OriginCase{false, false, false},
                             OriginCase{true, false, true}, OriginCase{false, false, true},
                             OriginCase{true, true, false}, OriginCase{false, true, false}}) {
    Fixture f;
    f.alloc.seed_session_keys({}, off);
    UnifiedPlan p;
    p.ok = true;
    p.phase = 0;
    p.shape = HandPlanShape{512, ManifestOrder::pass_by_pass, 0, 512};
    p.walk_plan = sw;
    p.walk_plan.stage_ahead = 0;
    if (c.preset_mask) {
      p.walk_plan.moves_off_device_in_other_phase.assign(n, 0);
      p.walk_plan.moves_off_device_in_other_phase[e2] = 1;  // a resident another phase does not move off: stands
    }
    p.hand_plan = c.default_rules ? HandPlan{} : manual_rules;  // identical content in both origins
    p.manual_origin = c.manual;
    p.layout_hash = compute_plan_layout_hash(m, p.walk_plan, p.shape, 0, ~0u, false);
    const PreparedExecution r = f.alloc.prepare(f.req(&p));
    CHECK(r.ok && r.projection == ProjectionSource::own && f.mock.calls == 1);
    CHECK(r.retiered == c.manual && (r.layout_hash == p.layout_hash) == !c.manual);
  }

  // One allocator, identical content, two origins: the compile cache never serves one's bound walk for the other.
  {
    Fixture f;
    f.alloc.seed_session_keys({}, off);
    for (const bool is_manual : {false, true}) {
      UnifiedPlan p;
      p.ok = true;
      p.phase = 0;
      p.shape = HandPlanShape{512, ManifestOrder::pass_by_pass, 0, 512};
      p.walk_plan = sw;
      p.walk_plan.stage_ahead = 0;
      p.hand_plan = manual_rules;
      p.manual_origin = is_manual;
      p.layout_hash = compute_plan_layout_hash(m, p.walk_plan, p.shape, 0, ~0u, false);
      const PreparedExecution r = f.alloc.prepare(f.req(&p));
      CHECK(r.ok && !r.cache_hit && r.retiered == is_manual && (r.layout_hash == p.layout_hash) == !is_manual);
    }
    CHECK(f.mock.calls == 2 && f.alloc.compile_cache_misses() == 2);
  }

  // The bound peak: at the automatic walk's exact pinned/RAM peak the automatic plan binds, while the manual plan
  // (its completed moves_off charges the residents' host copies) is refused before the backend is touched.
  const WalkResult auto_wr = walk(m, sw, contract_options(0));
  const PassProjection mp = project_pass_walk_plan(src, m, false, facts);
  CHECK(mp.ok && auto_wr.valid && auto_wr.host_peak_bytes > 0);
  if (mp.ok && auto_wr.valid && auto_wr.host_peak_bytes > 0) {
    const WalkResult manual_wr = walk(m, mp.wp, contract_options(0));
    CHECK(manual_wr.valid && manual_wr.other_phase_host_bytes == m.objects[dense].bytes + m.objects[e1].bytes);
    CHECK(manual_wr.host_peak_bytes > auto_wr.host_peak_bytes);
    PrefillBudgets at_auto;
    at_auto.pinned_bytes = auto_wr.host_peak_bytes;
    at_auto.ram_bytes = auto_wr.host_peak_bytes + auto_wr.private_pageable_bytes;
    for (const bool is_manual : {false, true}) {
      Fixture f;
      f.alloc.seed_session_keys({}, off);
      UnifiedPlan p;
      p.ok = true;
      p.phase = 0;
      p.shape = HandPlanShape{512, ManifestOrder::pass_by_pass, 0, 512};
      p.walk_plan = sw;
      p.walk_plan.stage_ahead = 0;
      p.hand_plan = manual_rules;
      p.manual_origin = is_manual;
      p.layout_hash = compute_plan_layout_hash(m, p.walk_plan, p.shape, 0, ~0u, false);
      AllocateRequest req = f.req(&p);
      req.budget_for_shape = [&at_auto](const HandPlanShape&) -> std::optional<PrefillBudgets> { return at_auto; };
      const PreparedExecution r = f.alloc.prepare(req);
      CHECK(r.ok == !is_manual && r.budget_checked);
      if (is_manual) {
        CHECK(!r.ok && r.failure == PrepareFailure::rejected && f.mock.calls == 0);
      } else {
        CHECK(f.mock.calls == 1);
      }
    }
  }
}

// Without a source manifest: the plan's own hash proves its ids; a narrowed pass of the same objects adopts them by
// key-set agreement; a reordered pass takes placements from the key sets only (missing named); a manual plan's rules
// are applied to the pass's manifest.
void test_no_manifest_sources() {
  const Ids ids = tiny_ids();
  UnifiedPlan p = make_plan(0, 512, {0}, /*kv_resident=*/false, 0);
  const ResourceManifest m = *p.manifest;
  p.manifest.reset();
  p.walk_plan.hold_between_uses.assign(m.objects.size(), 0);
  p.walk_plan.hold_between_uses[size_t(ids.exp[3])] = 1;
  p.layout_hash = compute_plan_layout_hash(m, p.walk_plan, p.shape, 0, ~0u, false);
  PassProjection a = project_pass_walk_plan(source_of(p), m, false, {});
  CHECK(a.ok && a.source == ProjectionSource::own && a.same_as_source && a.per_id_adopted);

  UnifiedPlan narrow = p;
  narrow.shape = HandPlanShape{256, ManifestOrder::pass_by_pass, 0, 256};
  const ResourceManifest m256 = tiny_manifest(solved_request(0, 256));
  a = project_pass_walk_plan(source_of(narrow), m256, false, {});
  CHECK(a.ok && a.source == ProjectionSource::key_sets && a.per_id_adopted && !a.same_as_source);
  CHECK(a.ok && a.wp.hold_between_uses.size() == m.objects.size() &&
        a.wp.hold_between_uses[size_t(ids.exp[3])] == 1);

  const ResourceManifest rev = reversed_tiny(solved_request(0, 256));
  a = project_pass_walk_plan(source_of(narrow), rev, false, {});
  CHECK(a.ok && a.source == ProjectionSource::key_sets && !a.per_id_adopted && a.missing == 0);
  CHECK(a.ok && a.wp.keep[size_t(id_of_key(rev, key_at(ids.exp[0])))] == Keep::resident);
  CHECK(a.ok && a.wp.keep[size_t(id_of_key(rev, key_at(ids.exp[3])))] == Keep::streamed);
  CHECK(a.ok && a.wp.hold_between_uses.empty());  // per-id decisions are not guessed by position
  UnifiedPlan bare = narrow;
  bare.off_gpu_keys.clear();  // streamed objects no key set names
  a = project_pass_walk_plan(source_of(bare), rev, false, {});
  CHECK(a.ok && a.missing == 4);  // experts 1-3 and the K/V: floor (streamed)

  HandPlan hp;
  hp.default_keep = Keep::resident;
  hp.pull_ahead = 2;
  hp.stage_ahead = 1;
  HandPlanRule rule;
  rule.kind = ObjectKind::expert_group;
  rule.keep = Keep::streamed;
  rule.has_parts = true;
  rule.parts = {3};
  rule.has_hold_between_uses = true;
  rule.hold_between_uses = 1;
  rule.has_host = true;
  rule.host = HostTier::pageable;
  hp.rules = {rule};
  UnifiedPlan manual;
  manual.ok = true;
  manual.phase = 0;
  manual.shape = HandPlanShape{256, ManifestOrder::pass_by_pass, 0, 256};
  manual.hand_plan = hp;
  manual.manual_origin = true;
  std::string why;
  manual.walk_plan = floor_plan(m);
  CHECK(build_hand_plan_walk(hp, m, &manual.walk_plan, &why));
  a = project_pass_walk_plan(source_of(manual, &manual.hand_plan), rev, false, {});
  const size_t e3 = size_t(id_of_key(rev, key_at(ids.exp[3])));
  CHECK(a.ok && a.source == ProjectionSource::hand_rules);
  CHECK(a.ok && a.wp.keep[e3] == Keep::streamed && a.wp.hold_between_uses[e3] == 1 && a.wp.host_pageable[e3] == 1);
  CHECK(a.ok && a.wp.keep[size_t(id_of_key(rev, key_at(ids.exp[0])))] == Keep::resident);
  CHECK(a.ok && a.wp.pull_ahead == 2 && a.wp.stage_ahead == 1);
}

// The bound layout's hash: the planner's own walk keeps its hash; a re-tier or a narrowed pass is named by its own.
void test_bound_layout_hash() {
  const Ids ids = tiny_ids();
  {
    Fixture f;
    const UnifiedPlan pf = make_plan(0, 512, {0}, /*kv_resident=*/false, 0x7E7);
    f.alloc.seed_host_pageable_keys({key_at(ids.exp[3])});
    const PreparedExecution r = f.alloc.prepare(f.req(&pf));
    flyx::plan::KeySet pg = {key_at(ids.exp[3])};
    HostTierFacts facts;
    facts.fixed = true;
    facts.fixed_pageable_keys = &pg;
    const PassProjection pr = project_pass_walk_plan(source_of(pf), *pf.manifest, false, facts);
    const uint64_t expect = compute_plan_layout_hash(
        *pf.manifest, pr.wp, HandPlanShape{512, ManifestOrder::pass_by_pass, 0, 512}, 0, ~0u, false);
    CHECK(r.ok && r.retiered && !r.projected && r.layout_hash == expect && expect != 0x7E7);
    CHECK(f.alloc.active_layout_hash() == expect);
    CHECK(f.mock.bound[key_at(ids.exp[3])].host_tier == FLYX_RES_HOST_PAGEABLE);
  }
  {
    Fixture f;  // tiers fixed, none pageable: nothing changes, the planner's own hash
    const UnifiedPlan pf = make_plan(0, 512, {0}, /*kv_resident=*/false, 0x7E8);
    f.alloc.seed_host_pageable_keys({});
    const PreparedExecution r = f.alloc.prepare(f.req(&pf));
    CHECK(r.ok && !r.retiered && !r.projected && r.layout_hash == 0x7E8);
    // A pass narrowed from it (same objects and order): projected, named by its own shape.
    UnifiedPlan narrow = pf;
    narrow.shape.rows = 128;
    narrow.shape.pass_rows = 128;
    const PreparedExecution rn = f.alloc.prepare(f.req(&narrow, 512));
    const uint64_t expect =
        compute_plan_layout_hash(tiny_manifest(solved_request(0, 128)), pf.walk_plan,
                                 HandPlanShape{128, ManifestOrder::pass_by_pass, 0, 128}, 0, ~0u, false);
    CHECK(rn.ok && rn.projected && rn.projection == ProjectionSource::own && rn.layout_hash == expect);
    CHECK(f.mock.calls == 2);
  }
}

// ABI 120 post-publish host-tier feedback: when the backend leaves a planned-pinned host_read expert in pageable
// RAM (e.g. live_pinned_ceiling cap), PlanAllocator keeps that key in host_pageable_keys_ so the next phase=0 pass
// emits FLYX_RES_HOST_PAGEABLE instead of triggering a bind_weights tier mismatch; when promotion succeeds (0), it
// drops the key from host_pageable_keys_; single-copy GPU residents (2) preserve their seeded spill tier.
void test_live_host_tier_feedback_prevents_tier_mismatch() {
  Fixture f;
  const Ids ids = tiny_ids();
  const uint64_t k_exp0 = key_at(ids.exp[0]);
  const uint64_t k_exp3 = key_at(ids.exp[3]);
  // Load placed exp0 single-copy on GPU (seeded pageable spill home) and exp3 in pageable RAM.
  f.alloc.seed_host_pageable_keys({k_exp0, k_exp3}, /*single_copy_experts=*/true);

  // Decode plan keeps exp0 resident (single_copy) and requests exp3 as pinned host_read.
  UnifiedPlan dec = make_plan(1, 1, {0, 1}, /*kv_resident=*/true, 0xD120, true, /*single_copy_expert=*/0);
  dec.walk_plan.keep[size_t(ids.exp[3])] = Keep::host_read;
  dec.walk_plan.host_tier.assign(dec.manifest->objects.size(), int8_t(FLYX_RES_HOST_UNSPECIFIED));
  dec.walk_plan.host_tier[size_t(ids.exp[3])] = int8_t(FLYX_RES_HOST_PINNED);
  const ResourceManifest dm = *dec.manifest;
  const ManifestRequest dmr = dec.manifest_req;
  attach_solved(&dec, dm, dmr);

  // Backend refuses promotion of exp3 under live_pinned_ceiling (reports 1 = still pageable), and exp0 has no host
  // copy (2 = unchanged).
  f.mock.live_host_tiers[k_exp0] = 2u;
  f.mock.live_host_tiers[k_exp3] = 1u;
  const PreparedExecution r_dec = f.alloc.prepare(f.req(&dec));
  CHECK(r_dec.ok);
  CHECK(f.alloc.host_pageable_keys().count(k_exp3) == 1);
  CHECK(f.alloc.host_pageable_keys().count(k_exp0) == 1);
  CHECK(f.alloc.session_pinned_keys().count(k_exp3) == 0);

  // Next prefill pass streams exp3: allocator must emit FLYX_RES_HOST_PAGEABLE, never pinned.
  const UnifiedPlan pf = make_plan(0, 512, {0}, /*kv_resident=*/false, 0xF120);
  const PreparedExecution r_pf1 = f.alloc.prepare(f.req(&pf));
  CHECK(r_pf1.ok);
  CHECK(f.mock.bound[k_exp3].host_tier == FLYX_RES_HOST_PAGEABLE);

  // Now backend actually promotes exp3 to pinned on decode (reports 0 = pinned).
  f.mock.live_host_tiers[k_exp3] = 0u;
  const PreparedExecution r_dec2 = f.alloc.prepare(f.req(&dec));
  CHECK(r_dec2.ok);
  CHECK(f.alloc.host_pageable_keys().count(k_exp3) == 0);
  CHECK(f.alloc.host_pageable_keys().count(k_exp0) == 1);
  CHECK(f.alloc.session_pinned_keys().count(k_exp3) == 1);

  // Subsequent prefill pass now sees exp3 promoted to pinned and emits FLYX_RES_HOST_PINNED.
  const PreparedExecution r_pf2 = f.alloc.prepare(f.req(&pf));
  CHECK(r_pf2.ok);
  CHECK(f.mock.bound[k_exp3].host_tier == FLYX_RES_HOST_PINNED);
}

// The bound layout's single_copy follows the backend's live host tier, not the plan's release_source_on_move intent:
// a single_copy expert the backend keeps a host mirror of (its dual-copy pool prefix) moves off the device with no
// copy back, and a dual-copy expert with no host copy left must be copied back. A republish of the same cached plan
// under another report gives another layout (the cached entry's own layout is never rewritten).
void test_live_host_tier_reconciles_single_copy() {
  Fixture f;
  const Ids ids = tiny_ids();
  const uint64_t k_exp0 = key_at(ids.exp[0]);
  const uint64_t k_exp1 = key_at(ids.exp[1]);
  const UnifiedPlan dec = make_plan(1, 1, {0, 1}, /*kv_resident=*/true, 0xD121, true, /*single_copy_expert=*/0);
  const UnifiedPlan pf = make_plan(0, 512, {0}, /*kv_resident=*/false, 0xF121);

  // No report (mock leaves the sentinel): the intent stands.
  const PreparedExecution r0 = f.alloc.prepare(f.req(&dec));
  CHECK(r0.ok);
  auto w = f.alloc.active_weights();
  CHECK(w && w->resident.count(k_exp0) && w->resident.count(k_exp1));
  if (!w || !w->resident.count(k_exp0) || !w->resident.count(k_exp1)) return;
  CHECK(w->resident.at(k_exp0).single_copy && !w->resident.at(k_exp1).single_copy);
  const ActiveWeightLayout* intent_layout = w.get();

  // The backend kept exp0's pinned mirror (0) and holds no host copy of exp1 (2).
  CHECK(f.alloc.prepare(f.req(&pf)).ok);
  f.mock.live_host_tiers[k_exp0] = 0u;
  f.mock.live_host_tiers[k_exp1] = 2u;
  const PreparedExecution r1 = f.alloc.prepare(f.req(&dec));
  CHECK(r1.ok && !r1.already_active);
  w = f.alloc.active_weights();
  CHECK(w != nullptr);
  if (!w) return;
  CHECK(!w->resident.at(k_exp0).single_copy);
  CHECK(w->resident.at(k_exp1).single_copy);
  CHECK(w->resident.at(k_exp0).bytes == 8 * kMiB);
  RuntimeStateSnapshot st;
  f.alloc.fill_snapshot(&st);
  CHECK(st.active_weights.get() == w.get());
  CHECK(intent_layout->resident.at(k_exp0).single_copy);  // the earlier bound layout is immutable

  // Pageable mirror (1) is a host copy too; a later report restores single_copy on the same cached plan.
  CHECK(f.alloc.prepare(f.req(&pf)).ok);
  f.mock.live_host_tiers[k_exp0] = 2u;
  f.mock.live_host_tiers[k_exp1] = 1u;
  CHECK(f.alloc.prepare(f.req(&dec)).ok);
  w = f.alloc.active_weights();
  CHECK(w && w->resident.at(k_exp0).single_copy && !w->resident.at(k_exp1).single_copy);
}

// ABI 120 device_budget_bytes: PlanAllocator stamps the live device budget (clamped by device_budget_ceiling_bytes)
// onto flyx_resource_plan so phase=0 shared-pool retention respects --vram-reserve and steady decode headroom.
void test_device_budget_bytes_forwarded_to_backend() {
  Fixture f;
  const UnifiedPlan pf = make_plan(0, 512, {0}, /*kv_resident=*/false, 0xB120);
  BudgetProbe probe;
  probe.answer = device_budget(100 * kMiB);
  AllocateRequest r = f.req(&pf);
  r.budget_for_shape = probe.fn();
  const PreparedExecution r1 = f.alloc.prepare(r);
  CHECK(r1.ok && f.mock.last_device_budget_bytes == 100 * kMiB);

  f.alloc.invalidate();
  r.device_budget_ceiling_bytes = 80 * kMiB;
  const PreparedExecution r2 = f.alloc.prepare(r);
  CHECK(r2.ok && f.mock.last_device_budget_bytes == 80 * kMiB);
}

// The shorter pass has its own 2 MiB arena. With room for the full pass, its weights stay above 4 MiB.
// The gap counts against the live budget even on a fast-path or cache hit.
void test_prefill_weights_stay_across_widths() {
  Fixture f;
  const UnifiedPlan pf = make_plan(0, 512, {0, 1, 2, 3}, true, 0xF001);
  BudgetProbe probe;
  probe.answer = device_budget(56 * kMiB);
  AllocateRequest r = f.req(&pf);
  r.budget_for_shape = probe.fn();
  CHECK(f.alloc.prepare(r).ok && f.mock.arena_bytes == 4 * kMiB);
  const auto wide = f.mock.bound;
  r.work.pos_begin = 512;
  r.work.rows = 256;
  r.pass_shape = HandPlanShape{256, ManifestOrder::pass_by_pass, 0, 256};
  CHECK(f.alloc.prepare(r).ok && f.mock.arena_bytes == 2 * kMiB);
  for (const auto& [key, o] : wide)
    if (o.pool_offset != FLYX_RES_FIXED_VA) CHECK(f.mock.bound.at(key).pool_offset == o.pool_offset);
  CHECK(f.alloc.prepare(r).already_active);
  probe.answer = device_budget(54 * kMiB);
  const auto tight = f.alloc.prepare(r);
  CHECK(tight.ok && !tight.already_active && !tight.cache_hit);
  CHECK(f.mock.pool_end == 46 * kMiB);  // weights and the smaller arena beside 8 MiB of fixed K/V
}

// A previous decode kept one weight high in the pool. Its offset fits in the new device budget when viewed
// alone, but retaining it alongside the bound session's fixed KV would exceed that budget.
void test_pool_padding_obeys_live_budget() {
  const UnifiedPlan pf = make_plan(0, 512, {0, 1, 2, 3}, true, 0xF002);
  constexpr uint64_t weights = 44 * kMiB;
  const auto check_padding = [&](bool cached, uint64_t live, uint64_t steady) {
    Fixture f;
    PoolLayout old;
    old.slots.push_back({tiny_ids().embed, 48 * kMiB, 4 * kMiB, true});
    old.end_bytes = 52 * kMiB;
    f.alloc.seed_decode_pool_layout(*pf.manifest, old);
    BudgetProbe probe;
    probe.answer = device_budget(100 * kMiB);
    AllocateRequest r = f.req(&pf);
    r.budget_for_shape = probe.fn();
    CHECK(f.alloc.prepare(r).ok && f.mock.pool_end >= old.end_bytes);
    const auto same = f.alloc.prepare(r);
    CHECK(same.ok && same.already_active);
    if (cached) {
      const UnifiedPlan other = make_plan(0, 256, {0, 1}, true, 0xF003);
      CHECK(f.alloc.prepare(f.req(&other)).ok);
    }
    probe.answer = device_budget(live);
    r.decode_budgets = device_budget(steady);
    const auto tight = f.alloc.prepare(r);
    CHECK(tight.ok && !tight.already_active && !tight.cache_hit);
    CHECK(f.mock.pool_end == weights + 4 * kMiB);
    CHECK(f.mock.last_device_budget_bytes == live);
    CHECK(f.alloc.prepare(r).already_active);
    CHECK(probe.queries == 4);
  };
  const uint64_t need = need_device(pf.walk_result);
  CHECK(need == 56 * kMiB);  // 4 MiB of rows + 44 MiB of weights + 8 MiB of fixed KV
  for (const bool cached : {false, true}) {
    check_padding(cached, need + kMiB, 100 * kMiB);  // a partial granule buys no extra slot
    check_padding(cached, 100 * kMiB, need - kMiB);  // only the compact pass may exceed the steady budget
  }

  // Decode must also give up holes left by a larger layout, without a new live query per token.
  Fixture f;
  const UnifiedPlan wide = make_plan(1, 1, {0, 1, 2, 3}, true, 0xD003);
  CHECK(f.alloc.prepare(f.req(&wide)).ok);
  const UnifiedPlan small = make_plan(1, 1, {0, 1}, true, 0xD004);
  AllocateRequest r = f.req(&small);
  r.device_budget_ceiling_bytes = need_device(small.walk_result);
  CHECK(f.alloc.prepare(r).ok);
  CHECK(f.mock.pool_end == weights - 16 * kMiB);
  CHECK(f.alloc.prepare(r).already_active);
}

// The decode pool's room past its budget (set_decode_pool_fragment_bytes, which the steady decode budget leaves out):
// a decode layout whose holes it covers keeps every slot in place and stays bound round after round, while holes
// past the budget plus that room still give way to a compact layout.
void test_decode_pool_room_counts_against_padding() {
  constexpr uint64_t weights = 44 * kMiB;
  const UnifiedPlan wide = make_plan(1, 1, {0, 1, 2, 3}, true, 0xD005);
  const UnifiedPlan small = make_plan(1, 1, {0, 1}, true, 0xD006);
  for (const uint64_t room : {uint64_t(16 * kMiB), uint64_t(8 * kMiB)}) {
    Fixture f;
    f.alloc.set_decode_pool_fragment_bytes(room);
    CHECK(f.alloc.prepare(f.req(&wide)).ok);
    const uint64_t wide_end = f.mock.pool_end;
    const auto wide_bound = f.mock.bound;
    AllocateRequest r = f.req(&small);
    r.device_budget_ceiling_bytes = need_device(small.walk_result);
    CHECK(f.alloc.prepare(r).ok);
    if (room == 16 * kMiB) {
      CHECK(f.mock.pool_end == wide_end && wide_end > weights - 16 * kMiB);
      for (const auto& [key, o] : f.mock.bound) {
        if (o.pool_offset == FLYX_RES_FIXED_VA) continue;
        const auto was = wide_bound.find(key);
        CHECK(was != wide_bound.end() && was->second.pool_offset == o.pool_offset);
      }
    } else {
      CHECK(f.mock.pool_end <= weights - 16 * kMiB + room);
    }
    const auto again = f.alloc.prepare(r);
    CHECK(again.ok && again.already_active);
  }
}

// The budget published to the backend is the limit the layout was placed under: a decode pool that keeps a slot in its
// swap room past the budget is admitted by the backend too, while a prefill pass gets no room on top of its budget.
void test_decode_pool_room_published_to_backend() {
  {
    Fixture f;
    f.alloc.set_decode_pool_fragment_bytes(16 * kMiB);
    const UnifiedPlan p = make_plan(1, 1, {0, 1, 2, 3}, true, 0xD007);
    PoolLayout old;
    old.slots.push_back({tiny_ids().embed, 56 * kMiB, 4 * kMiB, true});
    old.end_bytes = 60 * kMiB;
    f.alloc.seed_decode_pool_layout(*p.manifest, old);
    AllocateRequest r = f.req(&p);
    r.device_budget_ceiling_bytes = need_device(p.walk_result);
    CHECK(f.alloc.prepare(r).ok);
    CHECK(f.mock.pool_end <= f.mock.last_device_budget_bytes);
    CHECK(f.mock.last_device_budget_bytes == r.device_budget_ceiling_bytes + 16 * kMiB);
  }
  {
    Fixture f;
    f.alloc.set_decode_pool_fragment_bytes(16 * kMiB);
    const UnifiedPlan pf = make_plan(0, 512, {0}, /*kv_resident=*/false, 0xB121);
    BudgetProbe probe;
    probe.answer = device_budget(100 * kMiB);
    AllocateRequest r = f.req(&pf);
    r.budget_for_shape = probe.fn();
    r.device_budget_ceiling_bytes = 80 * kMiB;
    CHECK(f.alloc.prepare(r).ok && f.mock.last_device_budget_bytes == 80 * kMiB);
  }
  {
    // Temporarily zeroing decode_pool_fragment_bytes during load-time retry compacts strictly to ceiling, and
    // restoring it afterwards keeps CompileKey unchanged so active_bind / try_active_decode still hits.
    Fixture f;
    const UnifiedPlan wide = make_plan(1, 1, {0, 1, 2, 3}, true, 0xD008);
    const UnifiedPlan compact = make_plan(1, 1, {0, 1}, true, 0xD009);
    f.alloc.set_decode_pool_fragment_bytes(16 * kMiB);
    CHECK(f.alloc.prepare(f.req(&wide)).ok);
    const int calls_before = f.mock.calls;
    f.alloc.set_decode_pool_fragment_bytes(0);
    AllocateRequest r = f.req(&compact);
    r.device_budget_ceiling_bytes = need_device(compact.walk_result);
    CHECK(f.alloc.prepare(r).ok);
    CHECK(f.mock.calls == calls_before + 1);
    CHECK(f.mock.last_device_budget_bytes == r.device_budget_ceiling_bytes);
    CHECK(f.mock.pool_end <= r.device_budget_ceiling_bytes);
    f.alloc.set_decode_pool_fragment_bytes(16 * kMiB);
    PreparedExecution reused;
    CHECK(f.alloc.try_active_decode(r, &reused) && reused.ok && reused.already_active);
    const PreparedExecution again = f.alloc.prepare(r);
    CHECK(again.ok && again.already_active && f.mock.calls == calls_before + 1);
  }
}

// A decode published after a prompt keeps the prompt's pinned room past its own pinned peak while its steady budgets
// hold it, and publishes that room in its pinned peak; a later prompt keeps the session's largest peak alike.
void test_published_pinned_peak_keeps_session_room() {
  const UnifiedPlan pf = make_plan(0, 512, {0}, /*kv_resident=*/false, 0xB130);
  const UnifiedPlan d = make_plan(1, 1, {0, 1, 2, 3}, true, 0xD130);
  {
    Fixture f;
    const PreparedExecution r0 = f.alloc.prepare(f.req(&pf));
    const uint64_t prompt_peak = f.mock.last_pinned_peak_bytes;
    CHECK(r0.ok && r0.kept_pinned_bytes == 0 && prompt_peak > 0);
    CHECK(f.alloc.session_pinned_peak_bytes() == prompt_peak);
    // Unchecked budgets: the decode keeps all of the prompt's room past its own peak.
    const PreparedExecution r1 = f.alloc.prepare(f.req(&d));
    CHECK(r1.ok && f.mock.last_phase == 1u && r1.kept_pinned_bytes > 0);
    CHECK(f.mock.last_pinned_peak_bytes == prompt_peak);
    const uint64_t own = prompt_peak - r1.kept_pinned_bytes;
    CHECK(f.alloc.session_pinned_peak_bytes() == prompt_peak);
    // A pinned budget with half that room past the decode's own peak keeps half.
    const uint64_t half = r1.kept_pinned_bytes / 2;
    f.alloc.invalidate();
    AllocateRequest r = f.req(&d);
    r.decode_budgets = PrefillBudgets{};
    r.decode_budgets->pinned_bytes = own + half;
    const PreparedExecution r2 = f.alloc.prepare(r);
    CHECK(r2.ok && r2.kept_pinned_bytes == half && f.mock.last_pinned_peak_bytes == own + half);
    // A RAM budget with a quarter of the room past the decode's own pinned and private pageable bytes keeps a quarter.
    const uint64_t quarter = r1.kept_pinned_bytes / 4;
    f.alloc.invalidate();
    r.decode_budgets->pinned_bytes = 0;
    r.decode_budgets->ram_bytes = own + d.walk_result.private_pageable_bytes + quarter;
    const PreparedExecution r3 = f.alloc.prepare(r);
    CHECK(r3.ok && r3.kept_pinned_bytes == quarter && f.mock.last_pinned_peak_bytes == own + quarter);
  }
  {
    // clear() forgets the session's peaks: nothing is kept past a decode's own.
    Fixture f;
    CHECK(f.alloc.prepare(f.req(&pf)).ok);
    f.alloc.clear();
    CHECK(f.alloc.session_pinned_peak_bytes() == 0);
    const PreparedExecution r1 = f.alloc.prepare(f.req(&d));
    CHECK(r1.ok && r1.kept_pinned_bytes == 0);
  }
}

// Prefill on a roomy device raises soft_ceil (clamped to hard_ceil) when displaced decode slots exceed interior
// holes above floor, keeping non-overlapping stationary decode weights at their exact decode offsets instead of
// cascading a full-pool slide.
void test_prefill_stationary_soft_ceil_no_cascade() {
  Fixture f;
  // All 7 weight objects (embed 4M + dense 4M + 4x8M experts + head 4M = 44M) resident in both decode and prefill.
  const UnifiedPlan dec = make_plan(1, 1, {0, 1, 2, 3}, /*kv_resident=*/true, 0xD001);
  CHECK(f.alloc.prepare(f.req(&dec)).ok);
  std::unordered_map<uint64_t, uint64_t> dec_offsets;
  for (const auto& [k, bo] : f.mock.bound) {
    if (bo.pool_offset != FLYX_RES_FIXED_VA) dec_offsets[k] = bo.pool_offset;
  }
  CHECK(dec_offsets.size() == 7);

  // Prefill with 6 MiB row workspace (rows = 768 -> 6 MiB row_result) on a roomy 256 MiB GPU: only slots overlapping
  // [0, floor) move above prev_end; every stationary slot with decode offset >= floor keeps its exact offset.
  const UnifiedPlan pf = make_plan(0, 768, {0, 1, 2, 3}, /*kv_resident=*/true, 0xF001);
  BudgetProbe probe;
  probe.answer = device_budget(256 * kMiB);
  AllocateRequest r = f.req(&pf);
  r.budget_for_shape = probe.fn();
  const PreparedExecution rp = f.alloc.prepare(r);
  CHECK(rp.ok);
  int stationary_kept = 0;
  int displaced_cnt = 0;
  for (const auto& [k, off] : dec_offsets) {
    const auto it = f.mock.bound.find(k);
    CHECK(it != f.mock.bound.end() && it->second.pool_offset != FLYX_RES_FIXED_VA);
    if (off >= 6 * kMiB) {
      CHECK(it->second.pool_offset == off);
      ++stationary_kept;
    } else {
      ++displaced_cnt;
    }
  }
  CHECK(displaced_cnt >= 1 && stationary_kept >= 5);
}

// Concurrent sessions sharing an unchanged phase=1 decode layout each publish once to map their own KV ranges, then
// hit already_active on subsequent batched decode rounds without draining/republishing; any phase=0 prefill or layout
// change clears the active decode session set.
void test_multi_session_batched_decode_fast_path() {
  Fixture f;
  // Distinct layout_hash per session mirrors real session-scoped KV keys while sharing identical decode weights.
  const UnifiedPlan dec_s1 = make_plan(1, 1, {0, 1}, /*kv_resident=*/true, 0xBA7C1);
  const UnifiedPlan dec_s2 = make_plan(1, 1, {0, 1}, /*kv_resident=*/true, 0xBA7C2);
  const UnifiedPlan dec_s3 = make_plan(1, 1, {0, 1}, /*kv_resident=*/true, 0xBA7C3);
  auto req_for = [&](const UnifiedPlan& pl, uint64_t sid) {
    AllocateRequest r = f.req(&pl);
    r.work.session_id = sid;
    return r;
  };
  for (auto [pl, sid] : std::vector<std::pair<const UnifiedPlan*, uint64_t>>{{&dec_s1, 1}, {&dec_s2, 2}, {&dec_s3, 3}}) {
    const PreparedExecution p = f.alloc.prepare(req_for(*pl, sid));
    CHECK(p.ok && !p.already_active && p.layout_hash == pl->layout_hash);
  }
  CHECK(f.mock.calls == 3);

  // Subsequent decode steps across all three concurrent sessions take the fast path with zero backend publishes.
  for (int step = 0; step < 3; ++step) {
    for (auto [pl, sid] :
         std::vector<std::pair<const UnifiedPlan*, uint64_t>>{{&dec_s1, 1}, {&dec_s2, 2}, {&dec_s3, 3}}) {
      const PreparedExecution p = f.alloc.prepare(req_for(*pl, sid));
      CHECK(p.ok && p.already_active && p.layout_hash == pl->layout_hash);
    }
  }
  CHECK(f.mock.calls == 3);

  // A different decode weights layout clears earlier sessions; only the new layout's sessions become active.
  const UnifiedPlan dec2 = make_plan(1, 1, {2, 3}, /*kv_resident=*/true, 0xBA7D);
  CHECK(f.alloc.prepare(req_for(dec2, 1)).ok);
  CHECK(f.mock.calls == 4);
  const PreparedExecution s2_old = f.alloc.prepare(req_for(dec_s2, 2));
  CHECK(s2_old.ok && !s2_old.already_active);
  CHECK(f.mock.calls == 5);

  // Entering prefill clears the active decode session set.
  const UnifiedPlan pf = make_plan(0, 512, {0}, /*kv_resident=*/false, 0xFA7C);
  CHECK(f.alloc.prepare(f.req(&pf)).ok);
  CHECK(f.mock.calls == 6);
  const PreparedExecution s1_after = f.alloc.prepare(req_for(dec_s1, 1));
  CHECK(s1_after.ok && !s1_after.already_active);
  CHECK(f.mock.calls == 7);
}

// Experts that changed places while rounds ran (flyx_backend_api::expert_cache_moves): the bound facts name what the
// device holds, move by move, the next layout keeps each expert at the pool bytes it came to, and the bound plan stays
// active.  The host tiers a session fixed go with the host places: an expert takes the one it replaced's, or none.
// Nothing is learnt before a decode layout was bound or under a prompt's; once the allocator forgot what it
// bound, the decode residents the next solve keeps are still renamed.
void test_exchange_residents() {
  Fixture f;
  const Ids ids = tiny_ids();
  uint64_t e[kExperts];
  for (int i = 0; i < kExperts; ++i) e[i] = key_at(ids.exp[i]);
  const flyx_expert_move first{e[0], e[3]};
  CHECK(!f.alloc.exchange_residents(&first, 1));  // nothing bound yet

  f.alloc.seed_session_keys({e[1], e[3]}, {});
  f.alloc.seed_host_pageable_keys({e[2]}, /*single_copy_experts=*/true);  // (0 is on the device alone)
  const UnifiedPlan d = make_plan(1, 1, {0, 1}, /*kv_resident=*/true, 0xE1);
  AllocateRequest other = f.req(&d);
  other.work.session_id = 9;
  CHECK(f.alloc.prepare(f.req(&d)).ok && f.alloc.prepare(other).ok);
  const std::shared_ptr<const ActiveWeightLayout> before = f.alloc.active_weights();
  const uint64_t at0 = f.mock.bound.at(e[0]).pool_offset, at1 = f.mock.bound.at(e[1]).pool_offset;
  CHECK(at0 != at1 && at0 != FLYX_RES_FIXED_VA && at1 != FLYX_RES_FIXED_VA);
  const uint64_t epoch = f.alloc.epoch(), hash = f.alloc.last_decode_resident_hash();
  CHECK(f.alloc.session_pinned_keys() == (KeySet{e[1], e[3]}) && f.alloc.host_pageable_keys() == KeySet{e[2]});
  CHECK(!f.alloc.exchange_residents(nullptr, 0) && f.alloc.epoch() == epoch);

  // Expert 3 takes 0's place, 0 comes back in 1's, 2 takes 3's: the slots hold 2 and 0.
  const flyx_expert_move moves[] = {{e[0], e[3]}, {e[1], e[0]}, {e[3], e[2]}};
  CHECK(f.alloc.exchange_residents(moves, 3));
  CHECK(f.alloc.epoch() != epoch && f.alloc.last_decode_resident_hash() != hash);
  const KeySet& residents = f.alloc.last_decode_resident_keys();
  CHECK(residents.count(e[2]) && residents.count(e[0]) && !residents.count(e[1]) && !residents.count(e[3]));
  CHECK(f.alloc.session_pinned_keys() == (KeySet{e[0], e[1]}));
  CHECK(f.alloc.host_pageable_keys() == KeySet{e[3]});  // (2 is on the device alone, in the slot 0 had)
  RuntimeStateSnapshot st;
  f.alloc.fill_snapshot(&st);
  CHECK(st.prev_decode_resident_keys == residents);
  CHECK(st.active_weights && resident_keys(*st.active_weights).count(e[2]) && !st.active_weights->resident.count(e[1]));
  CHECK(st.active_weights->resident.size() == before->resident.size());
  CHECK(before->resident.count(e[1]) && !before->resident.count(e[2]));  // an earlier snapshot keeps its facts

  // Both sessions' bound plans stay active, without a publish.
  const int calls = f.mock.calls;
  CHECK(f.alloc.prepare(f.req(&d)).already_active && f.alloc.prepare(other).already_active);
  CHECK(f.mock.calls == calls);

  // The layout solved from those facts leaves the experts where they are; a fresh packing would put 0 before 2.
  const UnifiedPlan next = make_plan(1, 1, {0, 2}, /*kv_resident=*/true, 0xE2);
  CHECK(f.alloc.prepare(f.req(&next)).ok && f.mock.calls == calls + 1);
  CHECK(f.mock.bound.at(e[2]).pool_offset == at0);
  CHECK(f.mock.bound.at(e[0]).pool_offset == at1);

  // A prompt's layout, and none.
  const UnifiedPlan pf = make_plan(0, 512, {0}, /*kv_resident=*/false, 0xE3);
  CHECK(f.alloc.prepare(f.req(&pf)).ok && !f.alloc.exchange_residents(&first, 1));
  CHECK(f.alloc.prepare(f.req(&next)).ok);
  f.alloc.invalidate();
  CHECK(f.alloc.exchange_residents(&first, 1));  // e[0] out, e[3] in
  CHECK(f.alloc.last_decode_resident_keys().count(e[3]) && !f.alloc.last_decode_resident_keys().count(e[0]));
}

// Two residents that exchange slots (one move, both resident): no resident changes, the slots and their entries do,
// and the layout solved next leaves each where the device holds it (a fresh packing puts 0 first, as the first layout
// does).
void test_exchange_residents_transposition() {
  Fixture f;
  const Ids ids = tiny_ids();
  const uint64_t e0 = key_at(ids.exp[0]), e1 = key_at(ids.exp[1]);
  const UnifiedPlan d = make_plan(1, 1, {0, 1}, /*kv_resident=*/true, 0xE1, true, /*single_copy_expert=*/0);
  CHECK(f.alloc.prepare(f.req(&d)).ok);
  const uint64_t at0 = f.mock.bound.at(e0).pool_offset, at1 = f.mock.bound.at(e1).pool_offset;
  CHECK(at0 != at1 && at0 != FLYX_RES_FIXED_VA && at1 != FLYX_RES_FIXED_VA);
  RuntimeStateSnapshot before;
  f.alloc.fill_snapshot(&before);
  CHECK(before.decode_pool && before.active_weights && before.active_weights->resident.at(e0).single_copy &&
        !before.active_weights->resident.at(e1).single_copy);
  const uint64_t epoch = f.alloc.epoch(), hash = f.alloc.last_decode_resident_hash();

  const flyx_expert_move swap{e0, e1};
  CHECK(f.alloc.exchange_residents(&swap, 1));
  CHECK(f.alloc.epoch() != epoch && f.alloc.last_decode_resident_hash() == hash);
  RuntimeStateSnapshot st;
  f.alloc.fill_snapshot(&st);
  CHECK(st.decode_pool && st.decode_pool->hash != before.decode_pool->hash);
  int seen = 0;
  for (const auto& slot : st.decode_pool->slots)
    if (slot.offset == at0 || slot.offset == at1) {
      CHECK(slot.key == (slot.offset == at0 ? e1 : e0));
      ++seen;
    }
  CHECK(seen == 2);
  CHECK(st.active_weights->resident.at(e1).single_copy && !st.active_weights->resident.at(e0).single_copy);
  CHECK(before.active_weights->resident.at(e0).single_copy);  // an earlier snapshot keeps its facts

  // Moved back: the facts are the first again, and a second exchange that changes nothing reports nothing.
  CHECK(f.alloc.exchange_residents(&swap, 1));
  const flyx_expert_move both[] = {swap, swap};
  const uint64_t back = f.alloc.epoch();
  CHECK(!f.alloc.exchange_residents(both, 2) && f.alloc.epoch() == back);
  CHECK(f.alloc.exchange_residents(&swap, 1));

  const UnifiedPlan next = make_plan(1, 1, {0, 1}, /*kv_resident=*/true, 0xE2, true, /*single_copy_expert=*/1);
  CHECK(f.alloc.prepare(f.req(&next)).ok);
  CHECK(f.mock.bound.at(e1).pool_offset == at0 && f.mock.bound.at(e0).pool_offset == at1);
}

// A vacant slot keeps its name and pool bytes for the next solve. Only a fill makes it a physical resident.
void test_vacant_expert_slots() {
  Fixture f;
  const Ids ids = tiny_ids();
  const uint64_t e0 = key_at(ids.exp[0]), e1 = key_at(ids.exp[1]), e2 = key_at(ids.exp[2]);
  constexpr uint64_t bytes = 8 * kMiB;
  UnifiedPlan d = make_plan(1, 1, {0, 1}, /*kv_resident=*/true, 0xE4);
  d.expert_cache_layers = {0};
  d.demand_fill_keys = {e0, e1};
  const UnifiedPlan pf = make_plan(0, 512, {}, /*kv_resident=*/false, 0xE5);
  AllocateRequest decode = f.req(&d);
  decode.expert_cache = true;
  f.mock.leave_vacant = {e0};
  auto eager = [&](const AllocateRequest& req) {
    CHECK(f.alloc.prepare(req).ok && f.mock.on_demand.empty());
    CHECK(f.alloc.active_weights() && f.alloc.active_weights()->resident.count(e0));
  };
  eager(decode);  // cold publish
  AllocateRequest other = decode;
  other.work.session_id = 9;
  eager(other);  // a new session joining decode
  CHECK(f.alloc.prepare(f.req(&pf)).ok);
  eager(f.req(&d));  // cache disabled
  CHECK(f.alloc.prepare(f.req(&pf)).ok);
  d.demand_fill_keys.clear();  // the solve kept the layer warm
  eager(decode);
  d.demand_fill_keys = {e0, e1};

  UnifiedPlan single = make_plan(1, 1, {0}, true, 0xE6, /*weights_resident=*/true, /*single_copy_expert=*/0);
  single.expert_cache_layers = {0};
  single.demand_fill_keys = {e0};  // a projected slot acquired single-copy ownership
  AllocateRequest sole = f.req(&single);
  sole.expert_cache = true;
  CHECK(f.alloc.prepare(f.req(&pf)).ok);
  eager(sole);

  // Switch sessions before the first route. The pool layout matches but the bytes are still missing.
  CHECK(f.alloc.prepare(f.req(&pf)).ok && f.alloc.prepare(decode).ok);
  CHECK(!f.alloc.active_weights()->resident.count(e0));
  eager(other);

  CHECK(f.alloc.prepare(f.req(&pf)).ok && f.alloc.prepare(decode).ok);
  CHECK(f.mock.on_demand == (KeySet{e0, e1}));  // excludes streamed experts and other resident weights
  const uint64_t at0 = f.mock.bound.at(e0).pool_offset, at1 = f.mock.bound.at(e1).pool_offset;
  auto slot_at = [](const RuntimeStateSnapshot& st, uint64_t offset, uint64_t key) {
    return st.decode_pool && std::any_of(st.decode_pool->slots.begin(), st.decode_pool->slots.end(),
                                         [&](const auto& s) { return s.offset == offset && s.key == key; });
  };
  RuntimeStateSnapshot before;
  f.alloc.fill_snapshot(&before);
  CHECK(before.prev_decode_resident_keys == d.resident_keys && slot_at(before, at0, e0) && slot_at(before, at1, e1));
  CHECK(before.active_weights && before.active_weights->known_classes_mask == kWeightBits &&
        resident_keys(*before.active_weights) == f.mock.bound_resident_weights &&
        !before.active_weights->resident.count(e0) && before.active_weights->resident.count(e1));
  CHECK(f.alloc.prepare(decode).already_active && f.alloc.active_weights() == before.active_weights);

  // A fill without a rename changes only the physical facts, even when the backend reported no host tiers.
  const uint64_t epoch = f.alloc.epoch();
  const flyx_expert_move fill{e0, e0};
  CHECK(f.alloc.exchange_residents(&fill, 1) && f.alloc.epoch() != epoch);
  RuntimeStateSnapshot full;
  f.alloc.fill_snapshot(&full);
  CHECK(full.prev_decode_resident_keys == d.resident_keys && same_bound_pool(full.decode_pool, before.decode_pool));
  const ActiveWeightLayout::Entry dual{bytes, false};
  CHECK(full.active_weights && full.active_weights->resident.count(e0) && full.active_weights->resident.at(e0) == dual);
  CHECK(before.active_weights && !before.active_weights->resident.count(e0));

  // This time both slots start vacant. The first fill wants the second slot's name, not its bytes.
  CHECK(f.alloc.prepare(f.req(&pf)).ok);
  f.mock.leave_vacant = {e0, e1};
  f.mock.live_host_tiers = {{e0, 0}, {e1, 0}, {e2, 0}, {key_at(ids.exp[3]), 1}};
  CHECK(f.alloc.prepare(decode).ok && f.mock.on_demand == (KeySet{e0, e1}));
  const auto empty = f.alloc.active_weights();
  CHECK(empty && !empty->resident.count(e0) && !empty->resident.count(e1));
  const flyx_expert_move crossed{e0, e1};
  CHECK(f.alloc.exchange_residents(&crossed, 1));
  RuntimeStateSnapshot one;
  f.alloc.fill_snapshot(&one);
  CHECK(one.prev_decode_resident_keys == d.resident_keys && slot_at(one, at0, e1) && slot_at(one, at1, e0));
  CHECK(one.active_weights && !one.active_weights->resident.count(e0) && one.active_weights->resident.count(e1) &&
        one.active_weights->resident.at(e1) == dual);

  // Fill the renamed vacancy with a streamed expert, then replace the first slot's resident as usual.
  const flyx_expert_move moves[] = {{e0, e2}, {e1, e0}};
  CHECK(f.alloc.exchange_residents(moves, 2));
  RuntimeStateSnapshot after;
  f.alloc.fill_snapshot(&after);
  CHECK(after.prev_decode_resident_keys.count(e0) && after.prev_decode_resident_keys.count(e2) &&
        !after.prev_decode_resident_keys.count(e1) && slot_at(after, at0, e0) && slot_at(after, at1, e2));
  CHECK(after.active_weights && after.active_weights->resident.count(e0) && after.active_weights->resident.count(e2) &&
        !after.active_weights->resident.count(e1) && after.active_weights->resident.at(e0) == dual &&
        after.active_weights->resident.at(e2) == dual);
  CHECK(f.alloc.prepare(decode).already_active);
}

// PlanAllocator::cache_ uses LRU eviction (retaining hot entries past 64 inserts and protecting active entries)
// rather than cliff-clearing the entire cache at capacity.
void test_compile_cache_lru_eviction() {
  Fixture f;
  // Make entries position-variant (streamed KV) or distinct layout hashes so each gets its own cache key.
  auto make_unique_plan = [](uint64_t hash) {
    return make_plan(1, 1, {0, 1}, /*kv_resident=*/true, hash);
  };
  const UnifiedPlan hot = make_unique_plan(0xC00001);
  const UnifiedPlan active_keep = make_unique_plan(0xC00002);
  std::vector<UnifiedPlan> cold;
  cold.reserve(80);
  for (int i = 0; i < 80; ++i) cold.push_back(make_unique_plan(0xD00000 + uint64_t(i)));

  // Insert hot, active_keep, and 60 cold entries (62 total, below 64 cap).
  CHECK(f.alloc.prepare(f.req(&hot)).ok);
  CHECK(f.alloc.prepare(f.req(&active_keep)).ok);
  for (int i = 0; i < 60; ++i) CHECK(f.alloc.prepare(f.req(&cold[size_t(i)])).ok);
  CHECK(f.alloc.compile_cache_misses() == 62 && f.alloc.compile_cache_hits() == 0);

  // Touch `hot` (cache hit bumps its recency above cold[0..59]) and make `active_keep` the active entry.
  const PreparedExecution hot_hit1 = f.alloc.prepare(f.req(&hot));
  CHECK(hot_hit1.ok && hot_hit1.cache_hit);
  CHECK(f.alloc.compile_cache_hits() == 1);
  const PreparedExecution act_hit = f.alloc.prepare(f.req(&active_keep));
  CHECK(act_hit.ok && act_hit.cache_hit);
  CHECK(f.alloc.compile_cache_hits() == 2);

  // Insert 15 more cold entries (77 distinct plans > 64 cap). Under cliff-clearing, `hot` would be wiped;
  // under LRU, only the oldest cold entries (cold[0..12]) are evicted while `hot` remains cached.
  for (int i = 60; i < 75; ++i) CHECK(f.alloc.prepare(f.req(&cold[size_t(i)])).ok);

  const uint64_t hits_before = f.alloc.compile_cache_hits();
  const uint64_t misses_before = f.alloc.compile_cache_misses();
  const PreparedExecution hot_hit2 = f.alloc.prepare(f.req(&hot));
  CHECK(hot_hit2.ok && hot_hit2.cache_hit);
  CHECK(f.alloc.compile_cache_hits() == hits_before + 1);
  CHECK(f.alloc.compile_cache_misses() == misses_before);

  // Oldest cold entry (cold[0]) was evicted and must recompile on re-access.
  const PreparedExecution cold0_re = f.alloc.prepare(f.req(&cold[0]));
  CHECK(cold0_re.ok && !cold0_re.cache_hit);
  CHECK(f.alloc.compile_cache_misses() == misses_before + 1);

  // Active entry is protected from eviction even when it has the oldest recency stamp in a full cache.
  f.alloc.clear();
  const UnifiedPlan pinned_active = make_unique_plan(0xE00001);
  {
    AllocateRequest r = f.req(&pinned_active);
    r.work.session_id = 1;
    CHECK(f.alloc.prepare(r).ok);
  }
  // Fill the remaining 63 cache slots on session 2 (sharing identical decode weights so session 1 stays active in
  // active_decode_keys_ while cold[0..61] are non-active).
  for (int i = 0; i < 63; ++i) {
    AllocateRequest r = f.req(&cold[size_t(i)]);
    r.work.session_id = 2;
    CHECK(f.alloc.prepare(r).ok);
  }
  CHECK(f.alloc.has_active_decode_session(1) && f.alloc.has_active_decode_session(2));
  // Overflow by 1 on session 2: pinned_active has the oldest recency (last_used=1) but is active, so a non-active
  // cold entry must be evicted instead of pinned_active.
  {
    AllocateRequest r = f.req(&cold[63]);
    r.work.session_id = 2;
    CHECK(f.alloc.prepare(r).ok);
  }
  // Switch to prefill (evicts another non-active cold entry while pinned_active is still active, then enters phase 0)
  // and verify pinned_active still hits the compile cache!
  const UnifiedPlan pf = make_plan(0, 512, {0}, /*kv_resident=*/false, 0xE0F000);
  CHECK(f.alloc.prepare(f.req(&pf)).ok);
  {
    AllocateRequest r = f.req(&pinned_active);
    r.work.session_id = 1;
    const PreparedExecution pinned_hit = f.alloc.prepare(r);
    CHECK(pinned_hit.ok && pinned_hit.cache_hit);
  }
}

// Typed OOM classification via FLYX_ERR_OOM / FLYX_ERR_HOST_OOM (never substring matching on last_error),
// plus post-OOM live host-tier reconciliation so a retry plans against reclaimed pageable tiers.
void test_typed_oom_classification_and_tier_reconcile() {
  Fixture f;
  const Ids ids = tiny_ids();
  const uint64_t exp0_key = key_at(ids.exp[0]);
  const UnifiedPlan pf = make_plan(0, 512, {0, 1}, /*kv_resident=*/false, 0x00AA);
  const UnifiedPlan dec = make_plan(1, 1, {0, 1}, /*kv_resident=*/true, 0x00BB);

  f.alloc.seed_session_keys({exp0_key}, {});
  f.alloc.seed_host_pageable_keys({});
  const uint64_t iv0 = f.alloc.inputs_version();

  // 1. FLYX_ERR_HOST_OOM with a generic message (no legacy substrings) + reclaimed tier feedback -> backend_host_oom.
  g_mock_error = "driver pinned budget exhausted";
  f.mock.fail_next = 1;
  f.mock.fail_rc = FLYX_ERR_HOST_OOM;
  f.mock.write_tiers_on_fail = true;
  f.mock.live_host_tiers[exp0_key] = 1u;  // demoted to pageable during emergency reclaim
  const PreparedExecution host_oom = f.alloc.prepare(f.req(&pf));
  CHECK(!host_oom.ok);
  CHECK(host_oom.failure == PrepareFailure::backend_host_oom);
  CHECK(host_oom.backend_rc == FLYX_ERR_HOST_OOM);
  CHECK(is_backend_oom(host_oom.failure));
  CHECK(f.alloc.active_weights() == nullptr && f.alloc.active_phase() == -1);
  CHECK(f.alloc.session_pinned_keys().count(exp0_key) == 0);
  CHECK(f.alloc.host_pageable_keys().count(exp0_key) == 1);
  CHECK(f.alloc.inputs_version() > iv0);

  // 2. FLYX_ERR_OOM with a generic message -> backend_oom.
  g_mock_error = "vram short";
  f.mock.fail_next = 1;
  f.mock.fail_rc = FLYX_ERR_OOM;
  f.mock.write_tiers_on_fail = false;
  const PreparedExecution dev_oom = f.alloc.prepare(f.req(&pf));
  CHECK(!dev_oom.ok);
  CHECK(dev_oom.failure == PrepareFailure::backend_oom);
  CHECK(dev_oom.backend_rc == FLYX_ERR_OOM);
  CHECK(is_backend_oom(dev_oom.failure));

  // 3. Generic -1 EVEN WITH legacy OOM substrings in last_error() -> backend_unknown (not classified as OOM).
  g_mock_error = "out of memory: setting host+device access: pinned allocation refused";
  f.mock.fail_next = 1;
  f.mock.fail_rc = -1;
  const PreparedExecution str_only = f.alloc.prepare(f.req(&pf));
  CHECK(!str_only.ok);
  CHECK(str_only.failure == PrepareFailure::backend_unknown);
  CHECK(str_only.backend_rc == -1);
  CHECK(!is_backend_oom(str_only.failure));

  // 4. enter_decode classifies FLYX_ERR_OOM / FLYX_ERR_HOST_OOM / FLYX_ERR_DEVICE identically.
  g_mock_error = "decode failure";
  f.mock.fail_next = 1;
  f.mock.fail_rc = FLYX_ERR_OOM;
  const PreparedExecution dec_oom = f.alloc.prepare(f.req(&dec));
  CHECK(!dec_oom.ok && dec_oom.failure == PrepareFailure::backend_oom && dec_oom.backend_rc == FLYX_ERR_OOM);

  f.mock.fail_next = 1;
  f.mock.fail_rc = FLYX_ERR_HOST_OOM;
  const PreparedExecution dec_hoom = f.alloc.prepare(f.req(&dec));
  CHECK(!dec_hoom.ok && dec_hoom.failure == PrepareFailure::backend_host_oom &&
        dec_hoom.backend_rc == FLYX_ERR_HOST_OOM);

  f.mock.fail_next = 1;
  f.mock.fail_rc = FLYX_ERR_DEVICE;
  const PreparedExecution dec_dev = f.alloc.prepare(f.req(&dec));
  CHECK(!dec_dev.ok && dec_dev.failure == PrepareFailure::backend_unknown && dec_dev.backend_rc == FLYX_ERR_DEVICE);

  g_mock_error = "mock refused the plan";
}

}  // namespace

// A decode plan that streams its dense layer publishes the dense ring as its stream arena, above every slot
// it binds; the prompt after it lays its arena on the same span (no slot moves), and the decode after that binds the
// ring there again.  A decode plan with nothing to stream publishes no arena.
void test_decode_ring_span() {
  Fixture f;
  const Ids ids = tiny_ids();
  const uint64_t dense_key = key_at(ids.dense);
  const UnifiedPlan dec = make_plan(1, 1, {0, 1}, true, 0xD0A1, true, -1, /*dense_streamed=*/true);
  const uint64_t dense_bytes = dec.manifest->objects[size_t(ids.dense)].bytes;
  const uint64_t ring = (dense_bytes + 255) / 256 * 256;  // one streamed layer: its room
  CHECK(decode_ring_bytes(*dec.manifest, dec.walk_plan, {}) == ring);
  CHECK(f.alloc.prepare(f.req(&dec)).ok && f.mock.last_phase == 1u);
  CHECK(f.mock.arena_bytes == ring && f.mock.arena_offset % 256 == 0);
  uint64_t slots_end = 0;
  for (const auto& [key, o] : f.mock.bound) {
    if (o.pool_offset == FLYX_RES_FIXED_VA) continue;
    CHECK(key != dense_key);
    slots_end = std::max(slots_end, o.pool_offset + dec.manifest->objects[size_t(id_of_key(*dec.manifest, key))].bytes);
  }
  CHECK(slots_end > 0 && f.mock.arena_offset >= slots_end && f.mock.arena_offset < slots_end + 256);
  const uint64_t ring_at = f.mock.arena_offset;
  const auto decode_bound = f.mock.bound;

  const UnifiedPlan pf = make_plan(0, 256, {0, 1}, true, 0xD0A2, true, -1, /*dense_streamed=*/true);
  CHECK(f.alloc.prepare(f.req(&pf)).ok && f.mock.last_phase == 0u);
  std::printf("decode ring: %llu B at %llu; the prompt's arena %llu B at %llu\n",
              static_cast<unsigned long long>(ring), static_cast<unsigned long long>(ring_at),
              static_cast<unsigned long long>(f.mock.arena_bytes), static_cast<unsigned long long>(f.mock.arena_offset));
  CHECK(f.mock.arena_offset == ring_at);
  for (const auto& [key, o] : f.mock.bound) {
    if (o.pool_offset == FLYX_RES_FIXED_VA) continue;
    const auto was = decode_bound.find(key);
    CHECK(was != decode_bound.end() && was->second.pool_offset == o.pool_offset);
  }

  CHECK(f.alloc.prepare(f.req(&dec)).ok && f.mock.last_phase == 1u);
  CHECK(f.mock.arena_offset == ring_at && f.mock.arena_bytes == ring);

  Fixture g;
  const UnifiedPlan held = make_plan(1, 1, {0, 1}, true, 0xD0A3);
  CHECK(decode_ring_bytes(*held.manifest, held.walk_plan, {}) == 0);
  CHECK(g.alloc.prepare(g.req(&held)).ok && g.mock.arena_bytes == 0);
}

// A decode plan's held peak is its walk's with the dense ring in place of the walk's arena share (decode_ring_held_bytes),
// as the planner states it, whether the allocator takes the planner's walk or walks the pass itself (here: the plan
// walked under other classes): the backend admits the pass by it.
void test_decode_ring_held_rewalked() {
  UnifiedPlan dec = make_plan(1, 1, {0, 1}, true, 0xD0A5, true, -1, /*dense_streamed=*/true);
  const uint64_t raw = dec.walk_result.held_peak_bytes;
  dec.held_peak_bytes = decode_ring_held_bytes(*dec.manifest, dec.walk_plan, dec.walk_result, {}, dec.walk_granule_bytes);
  dec.walk_result.held_peak_bytes = dec.held_peak_bytes;
  CHECK(dec.held_peak_bytes != raw);
  Fixture f;
  CHECK(f.alloc.prepare(f.req(&dec)).ok && f.mock.held_peak == dec.held_peak_bytes);
  UnifiedPlan other = dec;
  other.layout_hash = 0xD0A6;
  other.walk_arena_mask ^= 1u << uint32_t(ObjectKind::kv_exact);
  Fixture g;
  CHECK(g.alloc.prepare(g.req(&other)).ok && g.mock.held_peak == dec.held_peak_bytes);
}

// A decode plan publishes the round graphs its rounds may capture (plan::round_graph_bits) and tells the observer once
// it is bound, with the graph room its weights took, which its device limit adds: the backend admits the pool the
// planner lent it.  Streamed dense decode keeps FLYX_ROUND_GRAPHS_OWN (segmented CUDA graphs) while clearing
// FLYX_ROUND_GRAPHS_BATCH; pageable cold-expert staging clears both bits.
void test_decode_round_graphs_published() {
  Fixture f;
  std::vector<std::pair<uint32_t, uint64_t>> bound;
  f.alloc.set_on_decode_bound([&](uint32_t bits, uint64_t lent) { bound.emplace_back(bits, lent); });
  const UnifiedPlan held = make_plan(1, 1, {0, 1, 2, 3}, true, 0xD0B1);
  CHECK(f.alloc.prepare(f.req(&held)).ok && f.mock.round_graphs == round_graph_bits(held) &&
        f.mock.round_graphs == (FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH));
  CHECK(bound.size() == 1 && bound[0].first == f.mock.round_graphs && bound[0].second == 0);
  UnifiedPlan streamed = make_plan(1, 1, {0, 1}, true, 0xD0B2, true, -1, /*dense_streamed=*/true);
  streamed.lent_graph_bytes = 4 * kMiB;
  AllocateRequest r = f.req(&streamed);
  r.device_budget_ceiling_bytes = need_device(streamed.walk_result);
  CHECK(f.alloc.prepare(r).ok && f.mock.round_graphs == FLYX_ROUND_GRAPHS_OWN);
  CHECK(f.mock.last_device_budget_bytes == r.device_budget_ceiling_bytes + 4 * kMiB);
  CHECK(bound.size() == 2 && bound[1].first == FLYX_ROUND_GRAPHS_OWN && bound[1].second == 4 * kMiB);
  const auto again = f.alloc.prepare(r);
  CHECK(again.ok && again.already_active && bound.size() == 2);
  UnifiedPlan paged_stage = make_plan(1, 1, {0, 1}, true, 0xD0B4);
  {
    const Ids ids = tiny_ids();
    const ResourceManifest m = *paged_stage.manifest;
    const ManifestRequest mr = paged_stage.manifest_req;
    paged_stage.walk_plan.host_pageable.assign(m.objects.size(), 0);
    for (int e : {2, 3}) {
      paged_stage.walk_plan.keep[size_t(ids.exp[e])] = Keep::host_read;
      paged_stage.walk_plan.host_pageable[size_t(ids.exp[e])] = 1;
    }
    attach_solved(&paged_stage, m, mr);
    paged_stage.pageable_stage_rounds = PageableStageRounds{1, {{0, 1}}};
    paged_stage.walk_result.pageable_stage_bytes =
        decode_pageable_stage_bytes(*paged_stage.manifest, paged_stage.walk_plan, paged_stage.pageable_stage_rounds);
  }
  CHECK(paged_stage.walk_result.pageable_stage_bytes > 0);
  paged_stage.lent_graph_bytes = 6 * kMiB;
  AllocateRequest rp = f.req(&paged_stage);
  rp.device_budget_ceiling_bytes = need_device(paged_stage.walk_result) + paged_stage.walk_result.pageable_stage_bytes;
  CHECK(f.alloc.prepare(rp).ok && f.mock.round_graphs == 0);
  CHECK(bound.size() == 3 && bound[2].first == 0 && bound[2].second == 6 * kMiB);
  UnifiedPlan ungraphed = make_plan(1, 1, {0, 1}, true, 0xD0B5, true, -1, /*dense_streamed=*/true);
  ungraphed.walk_plan.disable_own_graphs = true;
  ungraphed.lent_graph_bytes = 8 * kMiB;
  AllocateRequest ru = f.req(&ungraphed);
  ru.device_budget_ceiling_bytes = need_device(ungraphed.walk_result);
  CHECK(f.alloc.prepare(ru).ok && f.mock.round_graphs == 0);
  CHECK(f.mock.last_device_budget_bytes == ru.device_budget_ceiling_bytes + 8 * kMiB);
  CHECK(bound.size() == 4 && bound[3].first == 0 && bound[3].second == 8 * kMiB);
  const UnifiedPlan pf = make_plan(0, 256, {0, 1}, true, 0xD0B3);
  CHECK(f.alloc.prepare(f.req(&pf)).ok && f.mock.round_graphs == 0 && bound.size() == 4);
}

int main() {
  {
    Fixture f;
    RuntimeStateSnapshot st;
    f.alloc.seed_host_pageable_keys({42}, true);
    f.alloc.set_decode_pool_fragment_bytes(16 * kMiB);
    f.alloc.fill_snapshot(&st, false);
    CHECK(st.single_copy_experts && st.fixed_host_pageable_keys.count(42));
    CHECK(f.alloc.decode_pool_fragment_bytes() == 16 * kMiB);
    f.alloc.clear();
    f.alloc.fill_snapshot(&st, true);
    CHECK(!st.single_copy_experts && !st.host_tiers_fixed && st.fixed_host_pageable_keys.empty());
    CHECK(f.alloc.decode_pool_fragment_bytes() == 0);
  }
  test_publish_and_pointer_reuse();
  test_backend_failure_then_same_plan();
  test_seed_is_not_bound_state();
  test_keeps_every_expert();
  test_known_empty_and_unknown_classes();
  test_same_count_different_keys();
  test_fast_path_and_compile_key();
  test_pos_invariance();
  test_shared_bind_promotions();
  test_projection_budget_recheck();
  test_single_snapshot_producer();
  test_prefill_facts_snapshot();
  test_planner_own_walk_over_budget_refused();
  test_decode_pageable_stage_admitted();
  test_budget_drift_cache_and_fast_path();
  test_steady_decode_no_budget_query();
  test_decode_explicit_tiers_keep_planner_hash();
  test_reclaimable_held_counted_once();
  test_same_count_reorder_restored_by_key();
  test_projection_fields_by_key();
  test_host_tier_facts();
  test_manual_mixed_ownership_moves_off();
  test_no_manifest_sources();
  test_bound_layout_hash();
  test_live_host_tier_feedback_prevents_tier_mismatch();
  test_live_host_tier_reconciles_single_copy();
  test_device_budget_bytes_forwarded_to_backend();
  test_prefill_weights_stay_across_widths();
  test_pool_padding_obeys_live_budget();
  test_decode_pool_room_counts_against_padding();
  test_decode_pool_room_published_to_backend();
  test_published_pinned_peak_keeps_session_room();
  test_prefill_stationary_soft_ceil_no_cascade();
  test_multi_session_batched_decode_fast_path();
  test_exchange_residents();
  test_exchange_residents_transposition();
  test_vacant_expert_slots();
  test_compile_cache_lru_eviction();
  test_typed_oom_classification_and_tier_reconcile();
  test_decode_ring_span();
  test_decode_round_graphs_published();
  test_decode_ring_held_rewalked();
  return flyx::test::finish("plan_allocator_facts_test");
}
