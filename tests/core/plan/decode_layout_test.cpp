// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode layout's stages (core/plan/decode_layout.h), each asked its own question on a small synthetic model: the
// placement record's locations, what is resident whatever the room, the K/V a small device gives up, the weights the
// rest holds, the host copies a pinned budget spills, the dense layers' paths, and the round's price following them.
// The whole solve's plans: unified_planner_test.  Pure CPU.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/plan/decode_layout.h"
#include "core/plan/manifest_objects.h"
#include "tests/common/check.h"

using namespace flyx;
using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepKind;
using interfaces::StepUse;
using plan::DecodeDraft;
using plan::DecodeTask;
using plan::DecodeVariant;
using test::check;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr int kLayers = 4, kExperts = 8;

struct Model {
  std::shared_ptr<ResourceManifest> m = std::make_shared<ResourceManifest>();
  int embed = -1, head = -1, graph = -1;
  int dense[kLayers], kv[kLayers], draft[kLayers], experts[kLayers][kExperts];
};

// embed, 4 x (32 MiB dense, 8 experts of 4 MiB with falling prior heat, 16 MiB of K/V and its 2 MiB low-bit copy),
// head.
Model model() {
  Model x;
  ResourceManifest& m = *x.m;
  const auto add = [&](const std::string& name, ObjectKind kind, OwnerKind owner, int index, uint64_t bytes,
                       int part = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {owner, index};
    o.part = part;
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact || kind == ObjectKind::kv_draft;
    return m.add_object(o);
  };
  const auto read = [&](ResourceStep& st, int id, uint64_t in_place = 0) {
    StepUse u;
    u.object = id;
    u.bytes = m.objects[size_t(id)].bytes;
    u.read_in_place_bytes = in_place;
    st.uses.push_back(u);
  };
  const auto step = [&](StepKind kind, int layer) -> ResourceStep& {
    ResourceStep st;
    st.kind = kind;
    st.physical_layer = st.visit = layer;
    m.steps.push_back(st);
    return m.steps.back();
  };
  x.embed = add("embed", ObjectKind::embed_weights, OwnerKind::model, 0, 8 * kMiB);
  for (int l = 0; l < kLayers; ++l) {
    const std::string at = "L" + std::to_string(l) + ".";
    x.dense[l] = add(at + "dense", ObjectKind::dense_weights, OwnerKind::layer, l, 32 * kMiB);
    for (int e = 0; e < kExperts; ++e) {
      const int id = x.experts[l][e] =
          add(at + "e" + std::to_string(e), ObjectKind::expert_group, OwnerKind::layer, l, 4 * kMiB, e);
      m.objects[size_t(id)].expert_first = uint32_t(e);
      m.objects[size_t(id)].expert_count = 1;
      m.objects[size_t(id)].prior_heat = double(kExperts - e);
    }
    x.kv[l] = add(at + "kv", ObjectKind::kv_exact, OwnerKind::visit, l, 16 * kMiB);
    x.draft[l] = add(at + "kv2", ObjectKind::kv_draft, OwnerKind::visit, l, 2 * kMiB);
  }
  x.head = add("head", ObjectKind::head_weights, OwnerKind::model, 0, 16 * kMiB);
  x.graph = add("graphs", ObjectKind::graph, OwnerKind::model, 0, 2 * kMiB);
  read(step(StepKind::embed, -1), x.embed, 4096);
  for (int l = 0; l < kLayers; ++l) {
    ResourceStep& st = step(StepKind::layer, l);
    read(st, x.dense[l]);
    for (int id : x.experts[l]) read(st, id, kMiB);
    read(st, x.kv[l]);
  }
  read(step(StepKind::head, -1), x.head);
  return x;
}

// One solve's inputs, by default a device that holds it all, streamed decode rounds, and no limit on host memory.
struct Solve {
  Model x = model();
  plan::HardwareSpeeds speeds = plan::HardwareSpeeds::conservative_defaults();
  plan::PlanRequest req;
  DecodeVariant variant;
  plan::PlacementIndexCache index;
  std::unique_ptr<plan::DecodeProblem> problem;
  std::unique_ptr<plan::DecodeFacts> facts;

  explicit Solve(uint64_t device_bytes, const std::function<void(Solve&)>& set = {}) {
    req.speeds = &speeds;
    req.work.is_decode_round = true;
    req.work.max_ctx = 4096;
    req.state.budgets.device_bytes = device_bytes;
    req.state.decode_streamed_weights = true;
    if (set) set(*this);
    problem = std::make_unique<plan::DecodeProblem>(req, 1024);
    facts = std::make_unique<plan::DecodeFacts>(*problem, x.m, variant.kv_indexed);
  }
  DecodeTask task() const { return {*problem, *facts, variant, problem->budgets}; }
  uint64_t held(const DecodeDraft& d) const { return walk_held_vram(task().walk(d.walk)); }
  DecodeDraft with_weights() {
    DecodeDraft d = base_layout(task());
    place_weights(task(), demote_kv_to_fit(task(), &d), index, &d);
    return d;
  }
};

void one_placement_record() {
  const Solve s(0);
  DecodeDraft d = base_layout(s.task());
  d.walk.compute_target.assign(s.x.m->objects.size(), FLYX_RES_COMPUTE_GPU);
  const int id = s.x.dense[1];
  for (ObjectLocation to : {ObjectLocation::streamed, ObjectLocation::host_read, ObjectLocation::host_compute,
                            ObjectLocation::lent, ObjectLocation::resident}) {
    d.place(id, to);
    check(d.location(id) == to, "an object is where it was placed");
    check(d.resident(id) == (to == ObjectLocation::resident), "only a resident object is resident");
    check(d.on_cpu(id) == (to == ObjectLocation::host_compute), "only one the CPU computes is on the CPU");
  }
  d.place(id, ObjectLocation::host_read, true);
  check(d.pageable(id) && !d.pinned(id) && d.walk.host_pageable[size_t(id)] == 1, "a pageable copy, by either record");
  d.set_host_tier(id, false);
  check(d.pinned(id) && !d.pageable(id) && d.walk.host_pageable[size_t(id)] == 0, "a pinned copy, by either record");
}

void what_is_no_choice() {
  const Solve s(0, [](Solve& w) {
    w.req.state.session_resident_keys.insert(plan::object_key_of(w.x.m->objects[size_t(w.x.dense[2])]));
  });
  const DecodeDraft d = base_layout(s.task());
  check(d.resident(s.x.graph) && d.resident(s.x.kv[0]), "graphs and the K/V a round reads whole are resident");
  check(d.host_read(s.x.dense[0]) && d.host_read(s.x.experts[0][0]) && d.host_read(s.x.head),
        "every weight starts in host memory");
  check(d.resident(s.x.dense[2]), "a weight the session holds on the device stays");
  check(d.location(s.x.draft[0]) == ObjectLocation::lent, "exact rounds read no low-bit copy");
  const Solve indexed(0, [](Solve& w) {
    // An indexed round reads the low-bit copy.
    for (int l = 0; l < kLayers; ++l) {
      StepUse u;
      u.object = w.x.draft[l];
      u.bytes = 2 * kMiB;
      w.x.m->steps[size_t(l) + 1].uses.push_back(u);
    }
    w.variant.kv_indexed = true;
  });
  check(indexed.facts->refusal.empty() && indexed.facts->strata_visits.size() == size_t(kLayers),
        "every visit has a low-bit copy");
  const DecodeDraft i = base_layout(indexed.task());
  check(i.host_read(indexed.x.kv[0]) && i.resident(indexed.x.draft[0]), "indexed rounds hold the copy, not the K/V");
}

void kv_gives_way_from_the_last_visit() {
  const Solve s(40 * kMiB);  // room for two of the four visits' K/V
  DecodeDraft d = base_layout(s.task());
  const plan::WalkResult walked = demote_kv_to_fit(s.task(), &d);
  check(walked.valid && walk_held_vram(walked) <= 40 * kMiB, "what is left fits the device");
  check(d.kv_demoted && !d.draft_demoted, "it says the exact K/V gave way");
  check(d.host_read(s.x.kv[3]) && d.resident(s.x.kv[0]), "the last visit's K/V goes first");
  const Solve roomy(1024 * kMiB);
  DecodeDraft all = base_layout(roomy.task());
  demote_kv_to_fit(roomy.task(), &all);
  check(!all.kv_demoted && all.resident(roomy.x.kv[3]), "nothing gives way where it all fits");
}

void weights_fill_the_room_left() {
  Solve all(0);
  const DecodeDraft whole = all.with_weights();
  for (const ResourceObject& o : all.x.m->objects)
    if (plan::is_weight_object_kind(o.kind)) check(whole.resident(o.id), "an unlimited device holds every weight");
  Solve some(200 * kMiB);
  const DecodeDraft d = some.with_weights();
  check(some.held(d) <= 200 * kMiB, "the weights held fit the device");
  check(!d.held.empty() && d.resident(d.held.front().id), "and take the room there is");
  for (int l = 0; l < kLayers; ++l)
    for (int e = 1; e < kExperts; ++e)
      check(d.resident(some.x.experts[l][e - 1]) || !d.resident(some.x.experts[l][e]),
            "no expert is held before a hotter one of its layer");
}

void pinned_budget_spills_the_coldest() {
  Solve s(200 * kMiB, [](Solve& w) { w.req.state.budgets.pinned_bytes = 100 * kMiB; });
  DecodeDraft d = s.with_weights();
  place_host_copies(s.task(), &d);
  int pageable = 0, pinned = 0;
  for (int l = 0; l < kLayers; ++l)
    for (int e = 0; e < kExperts; ++e) {
      const int id = s.x.experts[l][e];
      if (d.resident(id)) continue;
      ++(d.pageable(id) ? pageable : pinned);
      if (e > 0 && !d.resident(s.x.experts[l][e - 1]) && d.pageable(s.x.experts[l][e - 1]))
        check(d.pageable(id), "no expert is spilled before a colder one of its layer");
    }
  check(pageable > 0, "a pinned budget too small for the cold experts spills some of them");
  Solve free(200 * kMiB);
  DecodeDraft f = free.with_weights();
  place_host_copies(free.task(), &f);
  for (const ResourceObject& o : free.x.m->objects)
    if (f.host_read(o.id)) check(f.pinned(o.id), "without a budget every copy the rounds read is pinned");
}

void dense_layers_take_a_path() {
  const auto stream_all = [](Solve& w) {
    w.variant.dense_offload = true;
    w.req.state.decode_stream_all = true;
  };
  Solve s(200 * kMiB, stream_all);
  DecodeDraft d = s.with_weights();
  place_host_copies(s.task(), &d);
  place_dense_paths(s.task(), &d);
  check(d.error.empty() && d.any_streamed && !d.any_dense_cpu, "every dense layer is streamed when asked");
  for (int id : s.x.dense) check(d.location(id) == ObjectLocation::streamed, "a dense layer comes through the ring");
  const plan::WalkResult walked = s.task().walk(d.walk);
  check(plan::decode_ring_held_bytes(*s.x.m, d.walk, walked, {}, s.problem->walk.held_granule_bytes) <= 200 * kMiB,
        "the ring and the weights fit the device");

  Solve stuck(64 * kMiB, [](Solve& w) {
    w.variant.dense_offload = true;
    w.req.state.decode_streamed_weights = false;
  });
  DecodeDraft p = base_layout(stuck.task());
  place_host_copies(stuck.task(), &p);
  for (int id : stuck.x.dense) p.set_host_tier(id, true);
  place_dense_paths(stuck.task(), &p);
  check(p.error.find("dense weights spill to pageable memory") != std::string::npos,
        "a pageable dense layer has no path without streamed rounds, and the stage says so");
}

void price_follows_the_placement() {
  Solve s(0);
  DecodeDraft d = s.with_weights();
  place_host_copies(s.task(), &d);
  const auto price = [&](const DecodeDraft& at) { return price_layout_round(s.task(), at, s.task().walk(at.walk)); };
  const double held = price(d);
  DecodeDraft read = d;
  read.place(s.x.dense[0], ObjectLocation::host_read, false);
  check(held > 0.0 && price(read) > held, "a dense layer read over the link costs a round more");
  DecodeDraft staged = d, pinned = d;
  pinned.place(s.x.experts[0][0], ObjectLocation::host_read, false);
  staged.place(s.x.experts[0][0], ObjectLocation::host_read, true);
  check(price(pinned) > held && price(staged) > held, "so does an expert, read in place or staged");
}

}  // namespace

int main() {
  one_placement_record();
  what_is_no_choice();
  kv_gives_way_from_the_last_visit();
  weights_fill_the_room_left();
  pinned_budget_spills_the_coldest();
  dense_layers_take_a_path();
  price_follows_the_placement();
  return test::finish("decode_layout_test");
}
