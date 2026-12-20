// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Exercise the production placement, object keys and physical layout on a tied model.
#include "core/plan/planner/planner.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::interfaces;
using namespace flyx::plan;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr int kLayers = 4, kExpertObjects = 4;

struct Fixture {
  ResourceManifest m;
  int embed = -1, head = -1, drafter = -1, kv = -1;
  int dense[kLayers], experts[kLayers][kExpertObjects];
};

int add(ResourceManifest& m, const std::string& name, ObjectKind kind, OwnerKind owner, int index, uint64_t bytes,
        uint32_t expert_first = 0, double heat = 0.0) {
  ResourceObject o;
  o.name = name;
  o.kind = kind;
  o.owner = {owner, index};
  o.bytes = bytes;
  o.expert_first = expert_first;
  o.part = int(expert_first);
  o.expert_count = kind == ObjectKind::expert_group ? 2 : 0;
  o.prior_heat = heat;
  o.persistent = kind == ObjectKind::kv_exact;
  return m.add_object(o);
}

StepUse use(int object, uint64_t bytes, uint64_t in_place = 0) {
  StepUse u;
  u.object = object;
  u.bytes = bytes;
  u.read_in_place_bytes = in_place;
  return u;
}

// embed, 4 x (dense, 4 expert objects of 2 experts each), head reading the embedding too (tied), an unread drafter.
// Odd sizes, so the pool's 256-byte slots show.
Fixture fixture(uint64_t kv_bytes = 4096) {
  Fixture x;
  ResourceManifest& m = x.m;
  x.embed = add(m, "embed", ObjectKind::embed_weights, OwnerKind::model, 0, 10 * kMiB + 13);
  for (int l = 0; l < kLayers; ++l) {
    x.dense[l] = add(m, "L" + std::to_string(l) + ".dense", ObjectKind::dense_weights, OwnerKind::layer, l,
                     3 * kMiB + 77 + 1000 * l);
    for (int e = 0; e < kExpertObjects; ++e)
      x.experts[l][e] =
          add(m, "L" + std::to_string(l) + ".e" + std::to_string(2 * e), ObjectKind::expert_group, OwnerKind::layer, l,
              2 * kMiB + 1001 + 17 * e, uint32_t(2 * e), double(1 + (e * 3 + l) % 5));
  }
  x.head = add(m, "head", ObjectKind::head_weights, OwnerKind::model, 0, 12 * kMiB + 5);
  x.drafter = add(m, "drafter", ObjectKind::drafter_weights, OwnerKind::model, 0, 6 * kMiB);
  x.kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, kv_bytes);

  ResourceStep embed;
  embed.kind = StepKind::embed;
  embed.uses.push_back(use(x.embed, 4096));
  m.steps.push_back(embed);
  for (int l = 0; l < kLayers; ++l) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.physical_layer = l;
    st.visit = l;
    st.uses.push_back(use(x.dense[l], m.objects[size_t(x.dense[l])].bytes));
    for (int e = 0; e < kExpertObjects; ++e) {
      const uint64_t b = m.objects[size_t(x.experts[l][e])].bytes;
      st.uses.push_back(use(x.experts[l][e], b, b / 4));
    }
    st.uses.push_back(use(x.kv, kv_bytes));
    m.steps.push_back(st);
  }
  ResourceStep head;
  head.kind = StepKind::head;
  head.uses.push_back(use(x.head, m.objects[size_t(x.head)].bytes));
  head.uses.push_back(use(x.embed, m.objects[size_t(x.embed)].bytes));  // a tied pick reads the table in place
  m.steps.push_back(head);
  return x;
}

struct QwenScale {
  ResourceManifest m;
  std::vector<int> experts;  // every expert object
};

// embed, 40 x (attention, router + shared expert, 256 experts of one expert each), head: ~10,300 objects.
QwenScale qwen_scale_manifest() {
  QwenScale q;
  ResourceManifest& m = q.m;
  const int embed = add(m, "embed", ObjectKind::embed_weights, OwnerKind::model, 0, 500 * kMiB);
  std::vector<std::vector<int>> layer_experts(40);
  std::vector<int> attn(40), shared(40);
  for (int l = 0; l < 40; ++l) {
    attn[size_t(l)] = add(m, "L.attn", ObjectKind::dense_weights, OwnerKind::layer, l, 18 * kMiB + 4096);
    shared[size_t(l)] = add(m, "L.shared", ObjectKind::dense_weights, OwnerKind::layer, l, 6 * kMiB + 512);
    m.objects.back().part = 1;
    m.objects.back().key = default_object_key(ObjectKind::dense_weights, {OwnerKind::layer, l}, 1);
    for (int e = 0; e < 256; ++e) {
      ResourceObject o;
      o.name = "L.e";
      o.kind = ObjectKind::expert_group;
      o.owner = {OwnerKind::layer, l};
      o.bytes = 1769472;  // 3 x 2048 x 512 at 4.5 bits
      o.part = e;
      o.expert_first = uint32_t(e);
      o.expert_count = 1;
      o.prior_heat = 1.0 / std::pow(double((e + 37 * l) % 256 + 1), 0.8);
      const int id = m.add_object(o);
      layer_experts[size_t(l)].push_back(id);
      q.experts.push_back(id);
    }
  }
  const int head = add(m, "head", ObjectKind::head_weights, OwnerKind::model, 0, 500 * kMiB);
  ResourceStep es;
  es.kind = StepKind::embed;
  es.uses.push_back(use(embed, 4096));
  m.steps.push_back(es);
  for (int l = 0; l < 40; ++l) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.physical_layer = l;
    st.visit = l;
    st.uses.push_back(use(attn[size_t(l)], m.objects[size_t(attn[size_t(l)])].bytes));
    st.uses.push_back(use(shared[size_t(l)], m.objects[size_t(shared[size_t(l)])].bytes));
    for (int id : layer_experts[size_t(l)]) st.uses.push_back(use(id, m.objects[size_t(id)].bytes, 0));
    m.steps.push_back(st);
  }
  ResourceStep hs;
  hs.kind = StepKind::head;
  hs.uses.push_back(use(head, m.objects[size_t(head)].bytes));
  m.steps.push_back(hs);
  return q;
}

void exercise(const ResourceManifest& m, int rows, uint64_t budget) {
  HardwareProbe hw = HardwareProbe::conservative_defaults();
  int calls = 0;
  PlanRequest r;
  r.work.rows = rows;
  r.work.passes = PassInputs{0, rows};
  r.candidate_shapes = {{rows, ManifestOrder::pass_by_pass, 0, rows}};
  r.state.budgets.device_bytes = budget;
  r.state.budgets.pinned_bytes = 32ull << 30;
  r.state.budgets.ram_bytes = 64ull << 30;
  r.speeds = &hw;
  r.build_manifest = [&](const ManifestRequest& mr) {
    ++calls;
    CHECK(mr.rows == rows);
    return m;
  };
  Planner planner;
  auto a = planner.plan(r);
  check(a.ok, a.error);
  if (!a.ok) return;
  CHECK(a.walk_result.valid);
  CHECK(a.held_peak_bytes <= budget);
  CHECK(a.walk_plan.keep.size() == m.objects.size());
  CHECK(a.object_locations.size() == m.objects.size());
  PoolLayoutRequest pool;
  for (auto& o : m.objects) {
    const auto k = object_key_of(o);
    const bool resident = a.walk_plan.keep[o.id] == Keep::resident;
    CHECK(a.resident_keys.contains(k) == resident);
    if (resident && is_weight_object_kind(o.kind)) pool.objects.push_back(o.id);
  }
  auto layout = build_pool_layout(m, pool);
  CHECK(layout.valid);
  CHECK(layout.end_bytes <= a.held_peak_bytes);
  auto cached = planner.plan(r);
  CHECK(cached.cache_hit && calls == 1);
  CHECK(cached.layout_hash == a.layout_hash);
  CHECK(cached.walk_plan.keep == a.walk_plan.keep);
  CHECK(cached.total_cost_ms == a.total_cost_ms);
  ++hw.version;
  auto b = planner.plan(r);
  CHECK(b.ok && !b.cache_hit && calls == 2);
  CHECK(b.resident_keys == a.resident_keys);
  r.state.budgets.device_bytes = 1;
  auto tight = planner.plan(r);
  CHECK(!tight.ok && !tight.cache_hit);
  r.state.budgets.device_bytes = budget;
  ++r.work.session_id;
  auto fresh = planner.plan(r);
  CHECK(fresh.ok && !fresh.cache_hit);
  CHECK(fresh.layout_hash == a.layout_hash);
}

void check_manual_ownership(const Fixture& f) {
  HandPlan manual;
  manual.shape.rows = 1;
  manual.default_keep = Keep::resident;
  PlanRequest req;
  req.work.rows = 1;
  req.hand_plan_override = &manual;
  req.state.single_copy_experts = true;
  auto hw = HardwareProbe::conservative_defaults();
  req.speeds = &hw;
  req.build_manifest = [&](const ManifestRequest&) { return f.m; };
  const auto p = Planner{}.plan(req);
  check(p.ok, p.error);
  if (!p.ok) return;
  CHECK(p.walk_plan.ownership.size() == f.m.objects.size());
  for (const auto& o : f.m.objects) {
    const auto single = o.kind == ObjectKind::expert_group;
    CHECK((p.walk_plan.ownership.at(o.id) == OwnershipPolicy::single_copy) == single);
  }
}

void check_draft_backing() {
  ResourceManifest m;
  int id = add(m, "index", ObjectKind::kv_draft, OwnerKind::visit, 0, kMiB);
  ResourceStep step;
  step.rows = 1;
  m.steps.push_back(step);
  Plan initial;
  LoadPlacementInput in{m, {}, {}, {}, {}, {}};
  in.budgets.pinned_bytes = 8 * kMiB;
  const auto idle = plan_load_placement(in, &initial);
  check(idle.error.empty(), idle.error);
  CHECK(idle.plan.keep.at(id) == Keep::lent);
  CHECK(resolved_host_tier(idle.plan, id) == FLYX_RES_HOST_NONE);
  initial.kv_indexed = true;
  m.steps.front().uses.push_back(use(id, kMiB));
  const auto mapped = plan_load_placement(in, &initial);
  check(mapped.error.empty(), mapped.error);
  CHECK(mapped.plan.keep.at(id) == Keep::host_read);
  CHECK(resolved_host_tier(mapped.plan, id) == FLYX_RES_HOST_PINNED);

  // A sliding window also reads a fraction of a plane. Without an active
  // index the backend can only address mapped pages, even with a draft.
  const int exact = add(m, "window", ObjectKind::kv_exact, OwnerKind::visit, 0, 4 * kMiB);
  m.steps.front().uses = {use(exact, 4 * kMiB, kMiB)};
  PlanRequest req;
  auto hw = HardwareProbe::conservative_defaults();
  req.speeds = &hw;
  req.work.rows = 1;
  req.work.kv_draft = true;
  req.work.force_kv_indexed = false;
  req.state.budgets.device_bytes = kMiB;
  req.state.budgets.pinned_bytes = 8 * kMiB;
  req.build_manifest = [&](const ManifestRequest&) { return m; };
  auto window = Planner{}.plan(req);
  check(window.ok, window.error);
  if (window.ok) {
    CHECK(window.walk_plan.keep.at(exact) == Keep::host_read);
    CHECK(resolved_host_tier(window.walk_plan, exact) == FLYX_RES_HOST_PINNED);
  }
}
}  // namespace
int main() {
  auto f = fixture();
  check_manual_ownership(f);
  check_draft_backing();
  UseTimeline visits(f.m);
  CHECK(visits.valid_references());
  CHECK(visits[f.embed].visits.size() == 2);
  CHECK(visits[f.drafter].visits.empty());
  CHECK(visits[f.kv].visits.size() == kLayers);
  for (int rows : {1, 2, 17, 128, 4096}) exercise(f.m, rows, 48 * kMiB);
  exercise(qwen_scale_manifest().m, 32, 12ull << 30);
  return test::finish("live_bridge");
}
