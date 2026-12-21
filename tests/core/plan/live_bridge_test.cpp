// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The live bridge (core/plan/planner/live_bridge.h) on a synthetic manifest: a manifest's movable weights indexed as
// a tree (one object per manifest weight, a layer's expert objects one group, a tied read a second visit of the same
// leaf, an unread weight worth nothing), the structural cache (a new session's manifest hits it; another movable set
// does not), packed_pool_end byte for byte against build_pool_layout, and plan_live_step's answer (residents densest
// first within the room, a step's reads moving a weight's value).  Pure CPU.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/planner/live_bridge.h"
#include "core/plan/planner/planner.h"
#include "core/plan/pool_layout.h"
#include "tests/common/check.h"

using namespace flyx;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepKind;
using interfaces::StepUse;
using plan::ManifestTreeCache;
using plan::ManifestTreeIndex;
using test::check;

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
      x.experts[l][e] = add(m, "L" + std::to_string(l) + ".e" + std::to_string(2 * e), ObjectKind::expert_group,
                            OwnerKind::layer, l, 2 * kMiB + 1001 + 17 * e, uint32_t(2 * e), double(1 + (e * 3 + l) % 5));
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

std::vector<uint8_t> all_weights(const ResourceManifest& m) {
  std::vector<uint8_t> mv(m.objects.size(), 0);
  for (const ResourceObject& o : m.objects)
    mv[size_t(o.id)] = o.kind != ObjectKind::kv_exact ? 1 : 0;
  return mv;
}

plan::LayerMoe moe_of(int) { return {2, 1e6}; }

void test_index() {
  const Fixture x = fixture();
  const ManifestTreeIndex t = plan::index_manifest(x.m, all_weights(x.m), moe_of);
  const auto& tree = t.index.tree();
  check(t.index.object_count() == 1 + kLayers * (1 + kExpertObjects) + 2, "one tree object per movable weight");
  bool round_trip = true;
  for (int o = 0; o < t.index.object_count(); ++o)
    round_trip = round_trip && t.tree_obj[size_t(t.manifest_id[size_t(o)])] == o;
  check(round_trip && t.tree_obj[size_t(x.kv)] == -1, "manifest ids and tree objects map one to one; K/V is not placed");
  check(tree.groups.size() == size_t(kLayers), "a layer's expert objects are one group");
  bool groups_ok = true;
  for (const auto& g : tree.groups) {
    groups_ok = groups_ok && g.count == kExpertObjects && g.top_k == 2;
    for (int j = 0; j < g.count; ++j) groups_ok = groups_ok && tree.experts[size_t(g.first + j)].expert_count == 2;
  }
  check(groups_ok, "each group holds its 4 objects of 2 experts, top_k from the layer");
  const int embed_leaf = t.index.objects()[size_t(t.tree_obj[size_t(x.embed)])].leaf;
  const int drafter_leaf = t.index.objects()[size_t(t.tree_obj[size_t(x.drafter)])].leaf;
  check(embed_leaf >= 0 && tree.leaf_visits[size_t(embed_leaf)] == 2, "the tied head's read is the embedding's 2nd visit");
  check(drafter_leaf >= 0 && tree.leaf_visits[size_t(drafter_leaf)] == 0 &&
            tree.leaves[size_t(drafter_leaf)].read_multiplier == 0.0,
        "a weight no step reads is indexed, read 0 times");

  // With work: two weightless leaves a step before its weights.
  const ManifestTreeIndex w = plan::index_manifest(x.m, all_weights(x.m), moe_of, true);
  check(w.index.object_count() == t.index.object_count(), "work leaves hold no object");
  bool work_ok = true;
  for (size_t s = 0; s < x.m.steps.size(); ++s)
    work_ok = work_ok && w.gemm_leaf[s] >= 0 && w.attn_leaf[s] == w.gemm_leaf[s] + 1 &&
              w.index.tree().leaves[size_t(w.gemm_leaf[s])].obj < 0;
  check(work_ok, "every step has its GEMM and attention leaves");
  plan::StepWorkLine line;
  line.gemm_flops.per_row = 5e6;
  line.attn_flops_per_row_ctx = 3.0;
  line.physical_layer = 1;
  ManifestTreeIndex w2 = w;
  plan::set_step_work(w2, 2, line);
  const auto& gl = w2.index.tree().leaves[size_t(w2.gemm_leaf[2])];
  const auto& al = w2.index.tree().leaves[size_t(w2.attn_leaf[2])];
  check(gl.flops.per_row == 5e6 && al.flops.per_row_ctx == 3.0 && al.op == plan::formula::OpKind::kAttn,
        "set_step_work prices a step's GEMM and attention leaves");
}

void test_cache() {
  auto a = std::make_shared<const ResourceManifest>(fixture().m);
  auto b = std::make_shared<const ResourceManifest>(fixture(1 << 20).m);  // another session: K/V sized otherwise
  ManifestTreeCache cache;
  const std::vector<uint8_t> mv = all_weights(*a);
  ManifestTreeIndex& i1 = cache.get(a, mv, moe_of);
  ManifestTreeIndex& i2 = cache.get(a, mv, moe_of);
  check(&i1 == &i2 && cache.builds() == 1 && cache.hits() == 1, "the same manifest: built once, then hit");
  ManifestTreeIndex& i3 = cache.get(b, mv, moe_of);
  check(&i3 == &i1 && cache.builds() == 1 && cache.hits() == 2, "a manifest that indexes alike hits the same index");
  std::vector<uint8_t> fewer = mv;
  fewer[size_t(fixture().head)] = 0;  // the head became session-resident
  ManifestTreeIndex& i4 = cache.get(a, fewer, moe_of);
  check(&i4 != &i1 && cache.builds() == 2 && i4.index.object_count() == i1.index.object_count() - 1,
        "another movable set is another index");
  check(&cache.get(a, mv, moe_of, true) != &i1 && cache.builds() == 3, "with work is another index too");
}

void test_packed_pool_end() {
  const Fixture x = fixture();
  ManifestTreeIndex t = plan::index_manifest(x.m, all_weights(x.m), moe_of);
  const auto& tree = t.index.tree();
  std::mt19937 rng(7);
  bool all_equal = true;
  int trials = 0;
  for (int trial = 0; trial < 200; ++trial) {
    plan::formula::ResidencyDecision d;
    d.leaf_place.assign(tree.leaves.size(), uint8_t(plan::formula::LeafPlace::kStreamed));
    d.group_k.assign(tree.groups.size(), 0);
    d.group_cold.assign(tree.groups.size(), 0);
    plan::PoolLayoutRequest req;
    for (size_t i = 0; i < tree.leaves.size(); ++i) {
      if (tree.leaves[i].obj < 0 || (rng() & 1)) continue;
      d.leaf_place[i] = uint8_t(plan::formula::LeafPlace::kResident);
      req.objects.push_back(t.manifest_id[size_t(tree.leaves[i].obj)]);
    }
    for (size_t g = 0; g < tree.groups.size(); ++g) {
      d.group_k[g] = int(rng() % (uint32_t(tree.groups[g].count) + 1));
      for (int j = 0; j < d.group_k[g]; ++j)
        req.objects.push_back(t.manifest_id[size_t(tree.experts[size_t(tree.groups[g].first + j)].obj)]);
    }
    std::sort(req.objects.begin(), req.objects.end());
    const plan::PoolLayout l = plan::build_pool_layout(x.m, req);
    all_equal = all_equal && l.valid && plan::packed_pool_end(t.index, d, plan::kPoolSlotAlignment) == l.end_bytes;
    ++trials;
  }
  check(all_equal && trials == 200, "packed_pool_end equals build_pool_layout's end on 200 random resident sets");
}

plan::HardwareSpeeds speeds() {
  plan::HardwareSpeeds sp = plan::HardwareSpeeds::conservative_defaults();
  sp.host_read_bytes_per_ms = 40e6;
  sp.pcie_h2d_bytes_per_ms = 50e6;
  sp.gpu_hbm_bytes_per_ms = 800e6;
  return sp;
}

void test_plan_live_step() {
  const Fixture x = fixture();
  const auto& m = x.m;
  ManifestTreeIndex t = plan::index_manifest(m, all_weights(m), moe_of);
  const plan::HardwareSpeeds sp = speeds();
  auto step_for = [&](double head_reads) {
    plan::LiveStep st;
    st.tree = &t;
    st.speeds = &sp;
    st.step_read_bytes.assign(m.objects.size(), -1.0);
    st.step_read_bytes[size_t(x.head)] = head_reads * double(m.objects[size_t(x.head)].bytes);
    st.step_read_bytes[size_t(x.embed)] = 4096.0 + double(m.objects[size_t(x.embed)].bytes);
    st.step_read_bytes[size_t(x.drafter)] = 0.0;
    st.on_device.assign(m.objects.size(), 0);
    st.host_pageable.assign(m.objects.size(), 0);
    st.free_placement = true;
    st.room_bytes = 30 * kMiB;
    st.granule_bytes = 2 * kMiB;
    st.shape.rows = 1;
    st.shape.next_expected_rows = 1;
    st.shape.graph_reuse_hint = 1 << 20;
    st.shape.allowed_shapes = {plan::PassShape{1, 1}};
    st.shape.cold_modes = uint8_t(1u << unsigned(plan::formula::ColdMode::kHostRead));
    st.formula.max_prefetch_depth = 1;
    return st;
  };
  const plan::LiveAnswer a = plan::plan_live_step(step_for(1.0));
  check(a.ok, a.ok ? "plan_live_step: a plan" : a.error.c_str());
  uint64_t held = 0;
  bool sorted = true, drafter_out = true;
  for (size_t i = 0; i < a.resident.size(); ++i) {
    held += m.objects[size_t(a.resident[i])].bytes;
    if (i) sorted = sorted && a.resident_density[i] <= a.resident_density[i - 1];
    drafter_out = drafter_out && a.resident[i] != x.drafter;
  }
  for (int id : a.rest) drafter_out = drafter_out && id != x.drafter;
  check(!a.resident.empty() && held <= 30 * kMiB, "residents fit the room");
  check(sorted, "residents densest first (the least valuable trimmed first)");
  check(drafter_out, "the unread drafter is neither resident nor worth adding");
  bool rest_below = true;
  for (double d : a.rest_density) rest_below = rest_below && d > 0.0;
  check(rest_below, "what a larger room would add has a positive value");

  // A speculative round reading the head 6 times makes it worth more per byte than once.
  auto density_of = [&](const plan::LiveAnswer& ans, int id) {
    for (size_t i = 0; i < ans.resident.size(); ++i)
      if (ans.resident[i] == id) return ans.resident_density[i];
    for (size_t i = 0; i < ans.rest.size(); ++i)
      if (ans.rest[i] == id) return ans.rest_density[i];
    return 0.0;
  };
  const plan::LiveAnswer six = plan::plan_live_step(step_for(6.0));
  check(six.ok && density_of(six, x.head) > 5.0 * density_of(a, x.head),
        "the head's value follows its reads (6 reads a round: ~6x the density)");
  bool head_resident = false;
  for (int id : six.resident) head_resident = head_resident || id == x.head;
  check(head_resident, "read 6 times a round, the head is resident");
}

// ---- Qwen4 scale: 40 layers x 256 expert objects, the narrow decode residency timed ----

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
    for (int e = 0; e < 256; ++e) {
      ResourceObject o;
      o.name = "L.e";
      o.kind = ObjectKind::expert_group;
      o.owner = {OwnerKind::layer, l};
      o.bytes = 1769472;  // 3 x 2048 x 512 at 4.5 bits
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

plan::HardwareSpeeds qwen_speeds() {
  plan::HardwareSpeeds sp = plan::HardwareSpeeds::conservative_defaults();
  sp.pcie_h2d_bytes_per_ms = 25e6;
  sp.pcie_d2h_bytes_per_ms = 25e6;
  sp.host_read_bytes_per_ms = 20e6;
  sp.pcie_mapped_bytes_per_ms = 20e6;
  sp.gpu_hbm_bytes_per_ms = 800e6;
  sp.gather_overhead_ms = 0.02;
  sp.gather_save_per_cold_ms = 0.001;
  return sp;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

// The narrow decode residency as solve_decode_layout asks for it (5 rows: a speculative round of 4 drafts, cold experts
// read in place, placement free: retention is the expert bonus's), timed on a steady heat (the same shares every round:
// no group's tables move) and on a heat update every round (every group's shares move).
void test_qwen_scale_narrow() {
  QwenScale q = qwen_scale_manifest();
  const ResourceManifest& m = q.m;
  ManifestTreeIndex t = plan::index_manifest(m, all_weights(m), [](int) { return plan::LayerMoe{8, 2.0 * 3 * 2048 * 512}; });
  const plan::HardwareSpeeds sp = qwen_speeds();
  plan::LiveStep st;
  st.tree = &t;
  st.speeds = &sp;
  st.expert_share.assign(m.objects.size(), 0.0);
  for (int id : q.experts) st.expert_share[size_t(id)] = m.objects[size_t(id)].prior_heat;
  st.step_read_bytes.assign(m.objects.size(), -1.0);
  st.on_device.assign(m.objects.size(), 0);
  st.host_pageable.assign(m.objects.size(), 0);
  st.room_bytes = 10 * (1ull << 30);
  st.granule_bytes = 2 * kMiB;
  st.shape.rows = 5;
  st.shape.pos_begin = 4096;
  st.shape.next_expected_rows = 5;
  st.shape.graph_reuse_hint = 64;
  st.shape.max_slice_rows = 16384;
  st.shape.allowed_shapes = {plan::PassShape{5, 5}};
  st.shape.cold_modes = uint8_t(1u << unsigned(plan::formula::ColdMode::kHostRead));
  st.formula.max_prefetch_depth = 1;
  st.free_placement = true;
  plan::LiveAnswer first = plan::plan_live_step(st);
  check(first.ok, first.ok ? "Qwen4 scale narrow: a plan" : first.error.c_str());

  int reps = 41;
  if (const char* e = std::getenv("FLYX_PLAN_BENCH_REPS")) reps = std::max(1, std::atoi(e));
  auto timed = [&](bool heat_moves) {
    std::vector<double> ms;
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> jitter(0.97, 1.03);
    plan::LiveAnswer a;
    for (int r = 0; r < reps; ++r) {
      if (heat_moves)
        for (int id : q.experts) st.expert_share[size_t(id)] = m.objects[size_t(id)].prior_heat * jitter(rng);
      const auto t0 = std::chrono::steady_clock::now();
      a = plan::plan_live_step(st);
      ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    check(a.ok, "Qwen4 scale narrow: every round plans");
    return std::make_pair(median(ms), a);
  };
  const auto [steady_ms, steady] = timed(false);
  const auto [update_ms, update] = timed(true);
  uint64_t held = 0;
  for (int id : steady.resident) held += m.objects[size_t(id)].bytes;
  std::printf("plan_live_step at 40L x 256E narrow (rows = 5, in place), median of %d: steady heat %.3f ms, heat "
              "update %.3f ms; %zu residents, %.1f MiB of %.1f MiB room\n",
              reps, steady_ms, update_ms, steady.resident.size(), double(held) / double(kMiB),
              double(st.room_bytes) / double(kMiB));
  check(held <= st.room_bytes, "Qwen4 scale narrow: the residents fit the room");
  // Densest first; equal densities (a hull segment's experts) keep the segment's order, a layer's hottest first, so a
  // caller trimming the least valuable end drops the coldest expert of the segment (the steady step's shares).
  auto ranked = [&](const std::vector<int>& ids, const std::vector<double>& d) {
    bool ok = ids.size() == d.size();
    for (size_t i = 1; ok && i < ids.size(); ++i) {
      const ResourceObject& a = m.objects[size_t(ids[i - 1])];
      const ResourceObject& b = m.objects[size_t(ids[i])];
      const bool same_layer = a.owner.kind == b.owner.kind && a.owner.index == b.owner.index;
      ok = d[i] < d[i - 1] || (d[i] == d[i - 1] && (!same_layer || b.prior_heat <= a.prior_heat));
    }
    return ok;
  };
  check(ranked(steady.resident, steady.resident_density) && ranked(steady.rest, steady.rest_density),
        "Qwen4 scale narrow: residents and the rest by density, a segment's experts hottest first");
}

// The index keeps the last step's tables, segment lists and answer lists: a steady step reads them again, a changed
// one (heat, device copies) rebuilds what it changes.  Each answers as a freshly indexed manifest does.
void test_kept_tables_match_fresh() {
  QwenScale q = qwen_scale_manifest();
  const ResourceManifest& m = q.m;
  const auto moe = [](int) { return plan::LayerMoe{8, 2.0 * 3 * 2048 * 512}; };
  ManifestTreeIndex t = plan::index_manifest(m, all_weights(m), moe);
  const plan::HardwareSpeeds sp = qwen_speeds();
  plan::LiveStep st;
  st.tree = &t;
  st.speeds = &sp;
  st.expert_share.assign(m.objects.size(), 0.0);
  for (int id : q.experts) st.expert_share[size_t(id)] = m.objects[size_t(id)].prior_heat;
  st.on_device.assign(m.objects.size(), 0);
  st.room_bytes = 10 * (1ull << 30);
  st.granule_bytes = 2 * kMiB;
  st.shape.rows = 5;
  st.shape.pos_begin = 4096;
  st.shape.next_expected_rows = 5;
  st.shape.graph_reuse_hint = 64;
  st.shape.allowed_shapes = {plan::PassShape{5, 5}};
  st.shape.cold_modes = uint8_t(1u << unsigned(plan::formula::ColdMode::kHostRead));
  st.formula.max_prefetch_depth = 1;
  st.free_placement = true;
  const plan::LiveAnswer first = plan::plan_live_step(st);
  check(first.ok, "kept tables: a first plan");
  st.free_placement = false;
  for (int id : first.resident) st.on_device[size_t(id)] = 1;
  auto same_as_fresh = [&](const plan::LiveAnswer& a, const char* what) {
    ManifestTreeIndex fresh = plan::index_manifest(m, all_weights(m), moe);
    plan::LiveStep fs = st;
    fs.tree = &fresh;
    const plan::LiveAnswer b = plan::plan_live_step(fs);
    check(a.ok && b.ok && a.resident == b.resident && a.rest == b.rest && a.resident_density == b.resident_density &&
              a.rest_density == b.rest_density && a.plan.total_ms == b.plan.total_ms &&
              a.plan.pass_copy_sets == b.plan.pass_copy_sets && a.plan.object_density == b.plan.object_density,
          what);
  };
  const uint64_t built = t.index.weights_version();
  plan::plan_live_step(st);
  const plan::LiveAnswer steady = plan::plan_live_step(st);
  check(t.index.weights_version() == built && t.index.last_reorder_rebuilt() == 0,
        "kept tables: a steady step reorders nothing and keeps the weights' version");
  same_as_fresh(steady, "kept tables: a steady step answers as a fresh index");
  for (int id : q.experts) st.expert_share[size_t(id)] *= 1.0 + 0.03 * double(id % 7) / 7.0;
  const plan::LiveAnswer heated = plan::plan_live_step(st);
  check(t.index.weights_version() != built && t.index.last_reorder_rebuilt() > 0,
        "kept tables: a heat update rebuilds its groups under a new version");
  same_as_fresh(heated, "kept tables: a heat update answers as a fresh index");
  st.on_device[size_t(heated.resident.back())] = 0;
  st.on_device[size_t(heated.rest.front())] = 1;
  same_as_fresh(plan::plan_live_step(st), "kept tables: other device copies answer as a fresh index");
}

void test_hardware_probe_of_unification_and_host_wiring() {
  using I = plan::formula::SingleGpuIds;
  constexpr uint64_t kDevBytes = 8ull << 30;
  constexpr uint64_t kGranule = 2ull << 20;

  // 1. Canonical mapped-read rate agreement across all precedence cases.
  {
    // Slow measured link_mapped (pcie_mapped_bytes_per_ms) must NOT be overridden by 0.95 * pcie_h2d.
    plan::HardwareSpeeds sp = plan::HardwareSpeeds::conservative_defaults();
    sp.pcie_h2d_bytes_per_ms = 50e6;
    sp.host_read_bytes_per_ms = 0.0;
    sp.pcie_mapped_bytes_per_ms = 12e6;
    const plan::HardwareProbe hw = plan::hardware_probe_of(sp, kDevBytes, kGranule);
    const plan::formula::Link* inp = hw.topo.find_in_place_link(I::kHostPinned, I::kDevice);
    check(inp != nullptr && std::abs(inp->bandwidth_bps - sp.mapped_read_bytes_per_ms() * 1e3) < 1e-3 &&
              std::abs(inp->bandwidth_bps - 12e9) < 1e-3,
          "hardware_probe_of uses HardwareSpeeds::mapped_read_bytes_per_ms (slow pcie_mapped preserved)");
  }
  {
    // Measured host_read_bytes_per_ms wins over stale pcie_mapped_bytes_per_ms.
    plan::HardwareSpeeds sp = plan::HardwareSpeeds::conservative_defaults();
    sp.pcie_h2d_bytes_per_ms = 50e6;
    sp.host_read_bytes_per_ms = 18e6;
    sp.pcie_mapped_bytes_per_ms = 30e6;
    const plan::HardwareProbe hw = plan::hardware_probe_of(sp, kDevBytes, kGranule);
    const plan::formula::Link* inp = hw.topo.find_in_place_link(I::kHostPinned, I::kDevice);
    check(inp != nullptr && std::abs(inp->bandwidth_bps - sp.mapped_read_bytes_per_ms() * 1e3) < 1e-3 &&
              std::abs(inp->bandwidth_bps - 18e9) < 1e-3,
          "hardware_probe_of prefers measured host_read_bytes_per_ms identically to HardwareSpeeds");
  }
  {
    // Unmeasured mapped rate falls back to 0.95 * pcie_h2d.
    plan::HardwareSpeeds sp = plan::HardwareSpeeds::conservative_defaults();
    sp.pcie_h2d_bytes_per_ms = 40e6;
    sp.host_read_bytes_per_ms = 0.0;
    sp.pcie_mapped_bytes_per_ms = 0.0;
    const plan::HardwareProbe hw = plan::hardware_probe_of(sp, kDevBytes, kGranule);
    const plan::formula::Link* inp = hw.topo.find_in_place_link(I::kHostPinned, I::kDevice);
    check(inp != nullptr && std::abs(inp->bandwidth_bps - sp.mapped_read_bytes_per_ms() * 1e3) < 1e-3 &&
              std::abs(inp->bandwidth_bps - 38e9) < 1e-3,
          "hardware_probe_of falls back to 0.95 * pcie_h2d when unmeasured");
  }

  // 2. Host DDR contention curve wiring into Host_DDR bus.
  {
    plan::HardwareSpeeds sp = plan::HardwareSpeeds::conservative_defaults();
    sp.pcie_h2d_bytes_per_ms = 25e6;
    sp.host_read_bytes_per_ms = 20e6;
    sp.pcie_mapped_bytes_per_ms = 20e6;
    sp.stage_bytes_per_ms = 20e6;
    sp.decode_copy_bytes_per_ms = 20e6;
    sp.ddr_contention_curve.clear();
    sp.ddr_contention_curve.push_back({4, 20e6, 55e6});  // 75 GB/s joint DDR read (> 2 * 20 GB/s stage)
    const plan::HardwareProbe hw = plan::hardware_probe_of(sp, kDevBytes, kGranule);
    const plan::formula::BusGroup* ddr = hw.topo.bus(I::kHostDdr);
    const double expected_ddr_bps =
        std::max({sp.effective_host_ddr_bytes_per_ms() * 1e3, sp.mapped_read_bytes_per_ms() * 1e3,
                  sp.cpu_cold_bytes_per_ms * 1e3});
    check(ddr != nullptr && std::abs(expected_ddr_bps - 75e9) < 1.0 && std::abs(ddr->bandwidth_bps - expected_ddr_bps) < 1.0,
          "hardware_probe_of wires ddr_contention_curve into Host_DDR shared bus");
  }

  // 3. Host CPU ComputeDevice wiring & Gate 4 bit_exact_with_gpu flag.
  {
    plan::HardwareSpeeds sp = plan::HardwareSpeeds::conservative_defaults();
    sp.cpu_cold_bytes_per_ms = 0.0;
    const plan::HardwareProbe no_cpu = plan::hardware_probe_of(sp, kDevBytes, kGranule);
    check(no_cpu.devices.size() == 1 && !no_cpu.devices[0].is_cpu,
          "hardware_probe_of omits CPU device when cpu_cold_bytes_per_ms == 0");

    sp.cpu_cold_bytes_per_ms = 75e6;
    sp.cpu_cold_flops_per_ms = 2e9;
    sp.cpu_cold_bit_exact_with_gpu = true;
    const plan::HardwareProbe exact_cpu = plan::hardware_probe_of(sp, kDevBytes, kGranule);
    check(exact_cpu.devices.size() == 2 && exact_cpu.devices[1].is_cpu && exact_cpu.devices[1].bit_exact_with_gpu &&
              std::abs(exact_cpu.devices[1].mem_bw_bps - 75e9) < 1.0 &&
              std::abs(exact_cpu.devices[1].op(plan::formula::OpKind::kMoe, plan::formula::DtypeBucket::kWide)
                           .flops_per_ms(1.0, 0.0) -
                       2e9) < 1.0,
          "hardware_probe_of wires CPU ComputeDevice bandwidth, FLOPs and Gate 4 exact flag");

    sp.cpu_cold_bit_exact_with_gpu = false;
    const plan::HardwareProbe non_exact_cpu = plan::hardware_probe_of(sp, kDevBytes, kGranule);
    check(non_exact_cpu.devices.size() == 2 && non_exact_cpu.devices[1].is_cpu &&
              !non_exact_cpu.devices[1].bit_exact_with_gpu,
          "hardware_probe_of propagates cpu_cold_bit_exact_with_gpu = false for Gate 4 refusal");
  }
}

}  // namespace

int main() {
  test_index();
  test_cache();
  test_packed_pool_end();
  test_plan_live_step();
  test_qwen_scale_narrow();
  test_kept_tables_match_fresh();
  test_hardware_probe_of_unification_and_host_wiring();
  return flyx::test::finish("live_bridge_test");
}
