// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode placement search (core/plan/decode_placement.h) on synthetic manifests: a manifest's movable weights
// indexed (a tied read a second visit, an unread weight worth nothing), the index cache (a new session's manifest hits
// it; another movable set does not), the chosen sets against every subset of small manifests priced here from the
// routing chances themselves, the answer's order, the pinned memory's room, a drafter's own routed experts held for
// the rounds that draft, an index's later rounds against a fresh one's, and the search timed at 40 layers x 256
// experts.  Pure CPU.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/decode_placement.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/sort_value.h"
#include "tests/common/check.h"

using namespace flyx;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepKind;
using interfaces::StepUse;
using plan::DecodePlacement;
using plan::PlacementIndex;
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
        uint32_t expert_first = 0, uint32_t expert_count = 0, double heat = 0.0) {
  ResourceObject o;
  o.name = name;
  o.kind = kind;
  o.owner = {owner, index};
  o.bytes = bytes;
  o.expert_first = expert_first;
  o.expert_count = expert_count;
  o.prior_heat = heat;
  o.persistent = kind == ObjectKind::kv_exact;
  return m.add_object(o);
}

StepUse use(const ResourceManifest& m, int object) {
  StepUse u;
  u.object = object;
  u.bytes = m.objects[size_t(object)].bytes;
  return u;
}

ResourceStep step_of(StepKind kind, int layer = -1) {
  ResourceStep st;
  st.kind = kind;
  st.physical_layer = layer;
  st.visit = layer;
  return st;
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
                            OwnerKind::layer, l, 2 * kMiB + 1001 + 17 * e, uint32_t(2 * e), 2,
                            double(1 + (e * 3 + l) % 5));
  }
  x.head = add(m, "head", ObjectKind::head_weights, OwnerKind::model, 0, 12 * kMiB + 5);
  x.drafter = add(m, "drafter", ObjectKind::drafter_weights, OwnerKind::model, 0, 6 * kMiB);
  x.kv = add(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, 0, kv_bytes);

  m.steps.push_back(step_of(StepKind::embed));
  m.steps.back().uses.push_back(use(m, x.embed));
  for (int l = 0; l < kLayers; ++l) {
    ResourceStep st = step_of(StepKind::layer, l);
    st.uses.push_back(use(m, x.dense[l]));
    for (int id : x.experts[l]) st.uses.push_back(use(m, id));
    st.uses.push_back(use(m, x.kv));
    m.steps.push_back(st);
  }
  m.steps.push_back(step_of(StepKind::head));
  m.steps.back().uses.push_back(use(m, x.head));
  m.steps.back().uses.push_back(use(m, x.embed));  // a tied pick reads the table in place
  return x;
}

std::vector<uint8_t> all_weights(const ResourceManifest& m) {
  std::vector<uint8_t> mv(m.objects.size(), 0);
  for (const ResourceObject& o : m.objects) mv[size_t(o.id)] = o.kind != ObjectKind::kv_exact ? 1 : 0;
  return mv;
}

plan::LayerMoe moe_of(int) { return {2, 1e6}; }

plan::HardwareSpeeds speeds() {
  plan::HardwareSpeeds sp = plan::HardwareSpeeds::conservative_defaults();
  sp.host_read_bytes_per_ms = 40e6;
  sp.pcie_h2d_bytes_per_ms = 50e6;
  sp.gpu_hbm_bytes_per_ms = 800e6;
  return sp;
}

// A round over one manifest: the spans of a DecodeStep, by default every weight read whole once a visit and the
// experts by their prior heat.
struct Round {
  const ResourceManifest* m;
  plan::HardwareSpeeds sp = speeds();
  std::vector<double> share, bonus, read;
  std::vector<uint8_t> needs_pinned;
  plan::PinnedCap pinned_room;
  int rows = 1;
  double draft_share = 1.0;
  bool cpu_experts = false, staged_experts = false;
  uint64_t room = 0, granule = 1;

  explicit Round(const ResourceManifest& manifest, uint64_t room_bytes) : m(&manifest), room(room_bytes) {
    const size_t n = m->objects.size();
    share.assign(n, 0.0);
    bonus.assign(n, 0.0);
    read.assign(n, 0.0);
    needs_pinned.assign(n, 0);
    for (const ResourceObject& o : m->objects) share[size_t(o.id)] = o.prior_heat;
    for (const ResourceStep& st : m->steps)
      for (const StepUse& u : st.uses)
        if (m->objects[size_t(u.object)].kind != ObjectKind::expert_group) read[size_t(u.object)] += double(u.bytes);
  }

  DecodePlacement place(PlacementIndex& index) const {
    plan::DecodeStep st;
    st.speeds = &sp;
    st.rows = rows;
    st.draft_share = draft_share;
    st.cpu_experts = cpu_experts;
    st.staged_experts = staged_experts;
    st.expert_share = share;
    st.expert_bonus = bonus;
    st.read_bytes = read;
    st.needs_pinned = needs_pinned;
    st.pinned_room = pinned_room;
    st.room_bytes = room;
    st.granule_bytes = granule;
    return plan::place_decode_weights(index, st);
  }
  uint64_t held_bytes(const DecodePlacement& a) const {
    uint64_t b = 0;
    for (int id : a.resident) b += (m->objects[size_t(id)].bytes + 255) / 256 * 256;
    return b;
  }
};

bool holds(const DecodePlacement& a, int id) {
  return std::find(a.resident.begin(), a.resident.end(), id) != a.resident.end();
}

double density_of(const DecodePlacement& a, int id) {
  const auto it = std::find(a.resident.begin(), a.resident.end(), id);
  return it == a.resident.end() ? 0.0 : a.density[size_t(it - a.resident.begin())];
}

// The same weights at the same densities, but for the rounding of a layer's shares summed in another order.
bool alike(const DecodePlacement& a, const DecodePlacement& b) {
  if (a.resident.size() != b.resident.size()) return false;
  std::map<int, double> of;
  for (size_t i = 0; i < b.resident.size(); ++i) of[b.resident[i]] = b.density[i];
  for (size_t i = 0; i < a.resident.size(); ++i) {
    const auto it = of.find(a.resident[i]);
    if (it == of.end() || std::abs(it->second - a.density[i]) > 1e-9 * it->second) return false;
  }
  return true;
}

void test_index() {
  const Fixture x = fixture();
  const PlacementIndex t = plan::index_placement(x.m, all_weights(x.m), moe_of);
  check(t.weights.size() == size_t(kLayers) + 3 && t.groups.size() == size_t(kLayers),
        "one entry a movable weight, a layer's expert objects one group, K/V not placed");
  const auto visits = [](const PlacementIndex& index, int id) {
    for (const PlacementIndex::Weight& w : index.weights)
      if (w.id == id) return w.visits;
    return -1;
  };
  check(visits(t, x.embed) == 2, "the tied head's read is the embedding's 2nd visit");
  check(visits(t, x.head) == 1 && visits(t, x.dense[2]) == 1, "a weight one step reads has one visit");
  check(visits(t, x.drafter) == 0, "a weight no step reads is indexed, read 0 times");
  bool groups_ok = true;
  for (const PlacementIndex::Group& g : t.groups) {
    groups_ok = groups_ok && g.experts.size() == size_t(kExpertObjects) && g.top_k == 2 && g.visits == 1 &&
                g.flops_per_route == 1e6;
    for (const PlacementIndex::Expert& e : g.experts) groups_ok = groups_ok && e.count == 2;
  }
  check(groups_ok, "each group holds its 4 objects of 2 experts, its routes and FLOPs from the layer");

  // A looped layer: one set of weights, a visit each time round.
  Fixture loop = fixture();
  for (int r = 0; r < 3; ++r) loop.m.steps.push_back(loop.m.steps[1]);
  const PlacementIndex l = plan::index_placement(loop.m, all_weights(loop.m), moe_of);
  check(l.weights.size() == t.weights.size() && l.groups.size() == t.groups.size() && l.groups[0].visits == 4 &&
            visits(l, loop.dense[0]) == 4,
        "a looped layer's weights are indexed once, read every time round");
}

void test_cache() {
  auto a = std::make_shared<const ResourceManifest>(fixture().m);
  auto b = std::make_shared<const ResourceManifest>(fixture(1 << 20).m);  // another session: K/V sized otherwise
  int asked = 0;
  const plan::LayerMoeFn counted = [&](int layer) { return ++asked, moe_of(layer); };
  plan::PlacementIndexCache cache;
  const std::vector<uint8_t> mv = all_weights(*a);
  PlacementIndex& i1 = cache.get(a, mv, counted);
  check(&cache.get(a, mv, counted) == &i1 && asked == kLayers, "the same manifest is indexed once");
  check(&cache.get(b, mv, counted) == &i1 && asked == kLayers, "a manifest that indexes alike hits the same index");
  std::vector<uint8_t> fewer = mv;
  fewer[size_t(fixture().head)] = 0;  // the head became session-resident
  PlacementIndex& i4 = cache.get(a, fewer, counted);
  check(&i4 != &i1 && asked == 2 * kLayers && i4.weights.size() == i1.weights.size() - 1,
        "another movable set is another index");
  ResourceManifest bigger = fixture().m;
  bigger.objects[size_t(fixture().dense[1])].bytes += 256;
  check(&cache.get(std::make_shared<const ResourceManifest>(bigger), mv, counted) != &i1 && asked == 3 * kLayers,
        "other weight bytes are another index");
}

void test_round() {
  const Fixture x = fixture();
  PlacementIndex t = plan::index_placement(x.m, all_weights(x.m), moe_of);
  Round r(x.m, 30 * kMiB);
  r.granule = 2 * kMiB;
  const DecodePlacement one = r.place(t);
  check(!one.resident.empty() && r.held_bytes(one) <= r.room, "residents fit the room");
  const auto less = [](double a, double b) { return plan::sort_value(a) < plan::sort_value(b); };
  check(std::is_sorted(one.density.rbegin(), one.density.rend(), less) && one.density.back() > 0.0,
        "residents densest first (the least valuable trimmed first), each worth something");
  check(!holds(one, x.drafter), "the unread drafter is not held");

  // A speculative round reading the head 6 times makes it worth more per byte than once.
  Round once = r, six = r;
  once.room = six.room = 100 * kMiB;
  six.read[size_t(x.head)] *= 6.0;
  const double d1 = density_of(once.place(t), x.head), d6 = density_of(six.place(t), x.head);
  check(d1 > 0.0 && std::abs(d6 - 6.0 * d1) < 1e-9 * d6, "the head's value follows its reads");
  six.room = r.room;
  check(holds(six.place(t), x.head), "read 6 times a round, the head is held in the smaller room too");

  // The room is mapped in whole granules.
  Round floor = r;
  floor.room = floor.granule - 1;
  check(floor.place(t).resident.empty(), "less room than a granule holds nothing");

  // A bonus orders a layer's experts (the hottest per byte first) without pricing them.
  Round kept = r;
  kept.room = 100 * kMiB;
  const int cold = x.experts[0][0];  // heat 1 of 1, 4, 2, 5
  const auto rank = [&](const DecodePlacement& a, int id) {
    return std::find(a.resident.begin(), a.resident.end(), id) - a.resident.begin();
  };
  check(rank(kept.place(t), cold) > rank(kept.place(t), x.experts[0][3]), "the hotter expert comes first");
  kept.bonus[size_t(cold)] = 1e3;
  check(rank(kept.place(t), cold) < rank(kept.place(t), x.experts[0][3]), "a bonus puts its expert first");
}

// Dense weights alone, a layer each, read whole once a round.
ResourceManifest dense_manifest(const std::vector<uint64_t>& bytes) {
  ResourceManifest m;
  for (size_t l = 0; l < bytes.size(); ++l) {
    m.steps.push_back(step_of(StepKind::layer, int(l)));
    m.steps.back().uses.push_back(
        use(m, add(m, "dense", ObjectKind::dense_weights, OwnerKind::layer, int(l), bytes[l])));
  }
  return m;
}

void test_whole_weights() {
  // Equal savings: the layers left out lie spread over the round, whatever their number and sizes (their slots'
  // padding is no reason to hold one before another), and less room leaves out the same ones and more.
  const ResourceManifest same = dense_manifest(std::vector<uint64_t>(6, 4 * kMiB));
  PlacementIndex t = plan::index_placement(same, all_weights(same), moe_of);
  const std::vector<int> three = Round(same, 14 * kMiB).place(t).resident;
  const std::vector<int> five = Round(same, 20 * kMiB).place(t).resident;
  check(three.size() == 3 && five.size() == 5 && std::equal(three.begin(), three.end(), five.begin()),
        "equal savings: what a smaller room holds, a larger one holds first");
  for (const int layers : {24, 52, 65}) {
    std::vector<uint64_t> bytes;
    for (int l = 0; l < layers; ++l) bytes.push_back(200 * kMiB + uint64_t(l * 37 % 11) * 100003);
    const ResourceManifest m = dense_manifest(bytes);
    PlacementIndex index = plan::index_placement(m, all_weights(m), moe_of);
    const DecodePlacement a = Round(m, uint64_t(layers - 5) * 202 * kMiB).place(index);
    std::vector<uint8_t> held(size_t(layers), 0);
    for (int id : a.resident) held[size_t(m.objects[size_t(id)].owner.index)] = 1;
    int nearest = layers;
    for (int l = 0, before = -layers; l < layers; ++l) {
      if (held[size_t(l)]) continue;
      nearest = std::min(nearest, l - before);
      before = l;
    }
    check(int(a.resident.size()) < layers && nearest >= layers / 10,
          "the layers left out lie spread over the round");
  }

  // The denser weight leaves room that the larger one beside it cannot use: the larger one alone saves more.
  const ResourceManifest two = dense_manifest({6 * kMiB, 10 * kMiB, 1 * kMiB});
  PlacementIndex u = plan::index_placement(two, all_weights(two), moe_of);
  Round r(two, 10 * kMiB);
  r.read[0] *= 1.1;
  r.read[2] *= 0.1;
  check(r.place(u).resident == std::vector<int>{1}, "a weight that did not fit is held in the place of a denser one");
  r.read[0] *= 2.0;
  check(r.place(u).resident == std::vector<int>({0, 2}), "but not where the denser ones save more");
}

// ---- against every subset ----

// What a round costs with `held` on the device, from the chances themselves: a row routes to top_k different experts of
// a layer (p an expert's share of a route), to a given one with top_k p, so R rows touch it with 1 - (1 - top_k p)^R.
double round_ms(const Round& r, const std::vector<uint8_t>& held, int top_k, double flops_per_route) {
  const ResourceManifest& m = *r.m;
  const double mapped = r.sp.mapped_read_bytes_per_ms(), hbm = r.sp.gpu_hbm_bytes_per_ms;
  double ms = 0.0;
  for (const ResourceObject& o : m.objects)
    if (o.kind != ObjectKind::expert_group && o.kind != ObjectKind::kv_exact)
      ms += r.read[size_t(o.id)] / (held[size_t(o.id)] ? hbm : mapped);
  for (const ResourceStep& st : m.steps) {
    double sum = 0.0, held_bytes = 0.0, cold_bytes = 0.0, cold_experts = 0.0, no_cold = 1.0;
    int objects = 0;
    for (const StepUse& u : st.uses)
      if (m.objects[size_t(u.object)].kind == ObjectKind::expert_group) sum += r.share[size_t(u.object)], ++objects;
    if (!objects) continue;
    for (const StepUse& u : st.uses) {
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (o.kind != ObjectKind::expert_group) continue;
      const double p = (sum > 0.0 ? r.share[size_t(o.id)] / sum : 1.0 / objects) / o.expert_count;
      const double miss = std::pow(1.0 - std::min(1.0, double(top_k) * p), double(r.rows)), touch = 1.0 - miss;
      (held[size_t(o.id)] ? held_bytes : cold_bytes) += double(o.bytes) * touch;
      if (held[size_t(o.id)]) continue;
      cold_experts += o.expert_count * touch;
      no_cold *= std::pow(miss, double(o.expert_count));
    }
    double cold_ms = cold_bytes / mapped;
    if (r.sp.gather_overhead_ms > 0.0 && r.sp.gather_save_per_cold_ms > 0.0)
      cold_ms = std::min(cold_ms, std::max(cold_bytes / r.sp.pcie_h2d_bytes_per_ms,
                                           cold_ms + (1.0 - no_cold) * r.sp.gather_overhead_ms -
                                               r.sp.gather_save_per_cold_ms * cold_experts));
    const double flops_ms = double(r.rows) * top_k * flops_per_route / r.sp.effective_flops_per_ms(r.rows);
    ms += std::max(held_bytes / hbm, flops_ms) + cold_ms;
  }
  return ms;
}

struct Small {
  ResourceManifest m;
  std::vector<int> weights;  // every placeable object
};

// 2 dense layers' weights, a head, and 2 layers of 4 experts each: 2^11 subsets.
Small small_manifest(std::mt19937& rng, bool equal_sizes) {
  Small s;
  const auto bytes = [&] { return equal_sizes ? 4 * kMiB : uint64_t(1 + rng() % 8) * kMiB + rng() % 4096; };
  const auto weight = [&](ObjectKind kind, OwnerKind owner, int layer, uint32_t first = 0, uint32_t count = 0,
                          double heat = 0.0) {
    s.weights.push_back(add(s.m, "w", kind, owner, layer, bytes(), first, count, heat));
    return s.weights.back();
  };
  for (int l = 0; l < 2; ++l) {
    ResourceStep st = step_of(StepKind::layer, l);
    st.uses.push_back(use(s.m, weight(ObjectKind::dense_weights, OwnerKind::layer, l)));
    for (uint32_t e = 0; e < 4; ++e)
      st.uses.push_back(use(s.m, weight(ObjectKind::expert_group, OwnerKind::layer, l, e, 1, double(rng() % 100))));
    s.m.steps.push_back(st);
  }
  s.m.steps.push_back(step_of(StepKind::head));
  s.m.steps.back().uses.push_back(use(s.m, weight(ObjectKind::head_weights, OwnerKind::model, 0)));
  return s;
}

// The chosen set against every subset that fits.  Weights of one size without a gather leave the fill no gap: its set
// is the best one.  Else (sizes that do not tile the room, a gather's cost worth paying only for several cold experts)
// it is within what the room it left empty, or cut a segment at, could have saved.
void test_against_every_subset() {
  std::mt19937 rng(20260);
  constexpr int kTopK = 2;
  bool fits = true, best = true, near = true, priced = true;
  double worst = 0.0;
  for (int trial = 0; trial < 120; ++trial) {
    const bool equal_sizes = trial % 2 == 0, gather = trial % 4 == 3;
    const double flops = trial % 3 == 0 ? 2e8 : 0.0;
    const Small s = small_manifest(rng, equal_sizes);
    uint64_t total = 0;
    for (int id : s.weights) total += s.m.objects[size_t(id)].bytes;
    Round r(s.m, total * (1 + rng() % 9) / 10);
    r.rows = 1 + int(rng() % 12);
    r.sp.gather_overhead_ms = gather ? 0.05 : 0.0;
    r.sp.gather_save_per_cold_ms = gather ? 0.06 : 0.0;
    r.read[size_t(s.weights.back())] *= r.rows;  // a head read once a draft
    PlacementIndex t = plan::index_placement(s.m, all_weights(s.m), [&](int) { return plan::LayerMoe{kTopK, flops}; });
    const DecodePlacement a = r.place(t);
    std::vector<uint8_t> held(s.m.objects.size(), 0);
    const double none_ms = round_ms(r, held, kTopK, flops);
    for (int id : a.resident) held[size_t(id)] = 1;
    const double got = none_ms - round_ms(r, held, kTopK, flops);
    fits = fits && r.held_bytes(a) <= r.room;
    double opt = 0.0, one_weight = 0.0;
    for (uint32_t set = 0; set < 1u << s.weights.size(); ++set) {
      uint64_t bytes = 0;
      for (size_t i = 0; i < s.weights.size(); ++i) {
        held[size_t(s.weights[i])] = uint8_t(set >> i & 1);
        if (set >> i & 1) bytes += (s.m.objects[size_t(s.weights[i])].bytes + 255) / 256 * 256;
      }
      if (bytes > r.room) continue;
      const double saved = none_ms - round_ms(r, held, kTopK, flops);
      opt = std::max(opt, saved);
      if (std::has_single_bit(set)) one_weight = std::max(one_weight, saved);
    }
    if (equal_sizes && !gather) best = best && got >= opt * (1.0 - 1e-9);
    near = near && got >= opt - one_weight * (1.0 + 1e-9);
    worst = std::max(worst, opt > 0.0 ? 1.0 - got / opt : 0.0);
    // Of one size, without a gather or a compute floor, each expert is a segment of its own: worth what it says.
    if (equal_sizes && !gather && flops == 0.0) {
      double sum = 0.0;
      for (size_t i = 0; i < a.resident.size(); ++i)
        sum += a.density[i] * double(s.m.objects[size_t(a.resident[i])].bytes);
      priced = priced && std::abs(sum - got) <= 1e-9 * got;
    }
  }
  std::printf("against every subset of 11 weights: at worst %.2f%% of the best saving missed\n", 100.0 * worst);
  check(fits, "every chosen set fits the room");
  check(best, "weights of one size: no subset saves more");
  check(near, "other sizes and gathers: no subset saves more by the best single weight");
  check(priced, "the densities sum to what the set saves");
}

// What holding every expert saves a round, against the closed form: exact to 16 rows and at the powers of two past
// them, between the neighbouring ones elsewhere.  A gather's copy where that is faster than the read in place, and a
// staged expert's.
void test_expert_savings() {
  std::mt19937 rng(5);
  constexpr int kTopK = 3;
  const Small s = small_manifest(rng, /*equal_sizes=*/true);
  PlacementIndex t = plan::index_placement(s.m, all_weights(s.m), [](int) { return plan::LayerMoe{kTopK, 0.0}; });
  Round r(s.m, 1ull << 30);
  std::fill(r.read.begin(), r.read.end(), 0.0);
  const auto saved = [&](int rows) {
    r.rows = rows;
    const DecodePlacement a = r.place(t);
    double ms = 0.0;
    for (size_t i = 0; i < a.resident.size(); ++i)
      ms += a.density[i] * double(s.m.objects[size_t(a.resident[i])].bytes);
    return a.resident.size() == 8 ? ms : 0.0;
  };
  const auto exact = [&](int rows, double cold_bytes_per_ms) {  // reading cold experts at that rate
    double ms = 0.0;
    for (int l = 0; l < 2; ++l) {
      double sum = 0.0;
      for (const ResourceObject& o : s.m.objects)
        if (o.kind == ObjectKind::expert_group && o.owner.index == l) sum += o.prior_heat;
      for (const ResourceObject& o : s.m.objects)
        if (o.kind == ObjectKind::expert_group && o.owner.index == l)
          ms += double(o.bytes) * (1.0 - std::pow(1.0 - std::min(1.0, kTopK * o.prior_heat / sum), rows)) *
                (1.0 / cold_bytes_per_ms - 1.0 / r.sp.gpu_hbm_bytes_per_ms);
    }
    return ms;
  };
  const auto near = [](double a, double b) { return std::abs(a - b) <= 1e-9 * b; };
  const double mapped = r.sp.host_read_bytes_per_ms;
  bool ok = true;
  for (int rows = 1; rows <= 16; ++rows) ok = ok && near(saved(rows), exact(rows, mapped));
  check(ok, "the experts' saving is exact at every width to 16 rows");
  check(near(saved(32), exact(32, mapped)) && near(saved(64), exact(64, mapped)), "and at 32 and 64 rows");
  ok = true;
  for (int rows : {17, 20, 31, 33, 48, 65}) {
    const int lo = int(std::bit_floor(unsigned(rows)));
    ok = ok && saved(rows) > exact(lo, mapped) && saved(rows) < exact(2 * lo, mapped);
  }
  check(ok, "between them, the saving is too");

  // A gather that costs next to nothing copies every cold expert at the DMA rate (50e6 against 40e6 in place).
  r.sp.gather_overhead_ms = 1e-9;
  r.sp.gather_save_per_cold_ms = 1e3;
  check(near(saved(4), exact(4, r.sp.pcie_h2d_bytes_per_ms)), "a gather's cold experts cost their copy");
  // No pinned host copy of any: each is staged, at the slower of the two copies, and then read from device memory.
  r.staged_experts = true;
  r.sp.stage_bytes_per_ms = 20e6;
  check(near(saved(4), exact(4, 1.0 / (1.0 / 20e6 + 1.0 / r.sp.gpu_hbm_bytes_per_ms))),
        "a staged expert costs its copy and its read from device memory");
}

// An MTP's own routed experts: layer 3's, read by the drafter's round alone.  They save what a layer's do in the rounds
// that draft, and nothing where none does.
void test_drafter_experts() {
  Fixture x = fixture();
  ResourceManifest& m = x.m;
  ResourceStep& layer3 = m.steps[size_t(kLayers)];
  layer3.uses.erase(std::remove_if(layer3.uses.begin(), layer3.uses.end(),
                                   [&](const StepUse& u) { return m.objects[size_t(u.object)].owner.index == 3 &&
                                                                  m.objects[size_t(u.object)].kind ==
                                                                      ObjectKind::expert_group; }),
                    layer3.uses.end());
  ResourceStep round = step_of(StepKind::drafter_round);
  for (int id : x.experts[3]) round.uses.push_back(use(m, id));
  m.steps.push_back(round);
  PlacementIndex t = plan::index_placement(m, all_weights(m), moe_of);
  bool flags = t.groups.size() == size_t(kLayers);
  for (const PlacementIndex::Group& g : t.groups)
    flags = flags && g.drafter == (m.objects[size_t(g.experts[0].id)].owner.index == 3);
  check(flags, "the group only the drafter's round reads is the drafter's");
  Round r(m, 1ull << 30);
  const DecodePlacement all = r.place(t);
  r.draft_share = 0.5;
  const DecodePlacement half = r.place(t);
  r.draft_share = 0.0;
  const DecodePlacement none = r.place(t);
  bool ok = true;
  for (int id : x.experts[3]) {
    ok = ok && holds(all, id) && holds(half, id) && !holds(none, id) &&
         std::abs(density_of(half, id) - 0.5 * density_of(all, id)) <= 1e-12 * density_of(all, id);
  }
  for (int id : x.experts[2]) ok = ok && density_of(none, id) == density_of(all, id);
  check(ok, "the drafter's experts save their share of the rounds (half: half the density), none where no round "
            "drafts; a layer's as before");
}

// ---- pinned memory ----

void test_pinned_room() {
  const Fixture x = fixture();
  PlacementIndex t = plan::index_placement(x.m, all_weights(x.m), moe_of);
  // A weight worth next to nothing, read in place from pinned memory as long as there is room for it.
  Round r(x.m, 30 * kMiB);
  r.read[size_t(x.embed)] = 4096.0;
  check(!holds(r.place(t), x.embed), "a barely read table is not held");
  r.needs_pinned[size_t(x.embed)] = 1;
  const uint64_t embed_bytes = x.m.objects[size_t(x.embed)].bytes, head_bytes = x.m.objects[size_t(x.head)].bytes;
  r.pinned_room = plan::PinnedCap::of(embed_bytes);
  check(!holds(r.place(t), x.embed), "nor where pinned memory has just the room for it");
  r.pinned_room = plan::PinnedCap::of(embed_bytes - 1);
  const DecodePlacement held = r.place(t);
  check(holds(held, x.embed) && r.held_bytes(held) <= r.room, "where pinned memory has no room for it, it is held");
  r.room = 10 * kMiB;
  const DecodePlacement small = r.place(t);
  check(!holds(small, x.embed) && !small.resident.empty() && r.held_bytes(small) <= r.room,
        "where it does not fit, the room goes to the others");
  r.room = 30 * kMiB;
  r.read[size_t(x.embed)] = 0.0;
  check(!holds(r.place(t), x.embed), "a weight the round does not read stays cold");
  // Two that do not fit together: the one that saves more a byte.
  Round two(x.m, 14 * kMiB);
  two.needs_pinned[size_t(x.embed)] = two.needs_pinned[size_t(x.head)] = 1;
  two.pinned_room = plan::PinnedCap::of(0);
  two.read[size_t(x.embed)] = 4096.0;
  check(holds(two.place(t), x.head) && !holds(two.place(t), x.embed), "the denser of the two is held");
  two.room = 200 * kMiB;
  two.sp.gpu_hbm_bytes_per_ms = two.sp.host_read_bytes_per_ms / 2.0;  // neither saves anything
  two.pinned_room = plan::PinnedCap::of(std::max(embed_bytes, head_bytes));
  const DecodePlacement one = two.place(t);
  check(holds(one, x.head) != holds(one, x.embed), "no more are held than pinned memory has no room for");

  // Device memory slower than the read in place: holding dense weights saves nothing, and the pageable one comes last.
  Round slow(x.m, 200 * kMiB);
  slow.sp.gpu_hbm_bytes_per_ms = slow.sp.host_read_bytes_per_ms / 2.0;
  slow.needs_pinned[size_t(x.head)] = 1;
  slow.pinned_room = plan::PinnedCap::of(0);
  const DecodePlacement last = slow.place(t);
  check(last.resident.back() == x.head && last.density.back() == 0.0 && !holds(last, x.dense[0]),
        "held only for want of pinned memory: worth 0, last");
}

// Where the CPU computes the cold experts, holding one saves what it takes off the longer of the two processors: with a
// CPU that reads host memory faster than the link, less than it saves where the GPU reads them in place.
void test_cpu_experts() {
  const Fixture x = fixture();
  PlacementIndex t = plan::index_placement(x.m, all_weights(x.m), [](int) { return plan::LayerMoe{2, 1e6, 1024}; });
  Round r(x.m, 1ull << 30);
  r.rows = 4;
  // Links slow enough that the reads outweigh waking the CPU and handing it the rows.
  r.sp.host_read_bytes_per_ms = 4e6;
  r.sp.pcie_h2d_bytes_per_ms = 5e6;
  r.sp.cpu_cold_bytes_per_ms = 8e6;
  r.sp.cpu_cold_flops_per_ms = 1e9;
  const auto value = [&](const DecodePlacement& a, int layer) {
    double ms = 0.0;
    for (int id : x.experts[layer]) ms += density_of(a, id) * double((x.m.objects[size_t(id)].bytes + 255) / 256 * 256);
    return ms;
  };
  const DecodePlacement gpu = r.place(t);
  r.cpu_experts = true;
  check(alike(r.place(t), gpu), "no layer the CPU can run: as without it");
  r.sp.cold_layer_caps.assign(size_t(kLayers), FLYX_COLD_CAP_CPU_GATE_UP);
  r.sp.cold_layer_caps[3] = 0;
  const DecodePlacement cpu = r.place(t);
  check(value(cpu, 0) > 0.0 && value(cpu, 0) < value(gpu, 0) && value(cpu, 3) == value(gpu, 3),
        "the CPU's layers: an expert held saves less; the others': as before");
  // All of a layer's experts held leave the CPU nothing: what that saves is the whole split less the GPU's own work.
  const plan::HardwareSpeeds& sp = r.sp;
  double sum = 0.0, bytes = 0.0, experts = 0.0;
  for (int id : x.experts[0]) sum += r.share[size_t(id)];
  for (int id : x.experts[0]) {
    const ResourceObject& o = x.m.objects[size_t(id)];
    const double touch = 1.0 - std::pow(1.0 - r.share[size_t(id)] / sum, double(r.rows));  // 2 of an object's 2
    bytes += double(o.bytes) * touch;
    experts += 2.0 * touch;
  }
  const double split =
      plan::HardwareSpeeds::expected_split_ms(sp.cold_split_costs(bytes / experts, 1e6, 1024), r.rows, 2, experts,
                                              2.0 * r.rows, /*hot_ms=*/0.0, /*take_all=*/true);
  const double own = std::max(bytes / sp.gpu_hbm_bytes_per_ms, 2.0 * r.rows * 1e6 / sp.effective_flops_per_ms(r.rows));
  check(std::abs(value(cpu, 0) - (split - own)) < 1e-6 * split, "holding a whole layer saves its split");
  r.cpu_experts = false;
  check(alike(r.place(t), gpu), "the rounds after: priced without the CPU again");
}

// ---- Qwen4 scale: 40 layers x 256 expert objects ----

struct QwenScale {
  ResourceManifest m;
  std::vector<int> experts;  // every expert object
};

// embed, 40 x (attention, router + shared expert, 256 experts of one expert each), head: ~10,300 objects.
QwenScale qwen_scale_manifest() {
  QwenScale q;
  ResourceManifest& m = q.m;
  m.steps.push_back(step_of(StepKind::embed));
  m.steps.back().uses.push_back(use(m, add(m, "embed", ObjectKind::embed_weights, OwnerKind::model, 0, 500 * kMiB)));
  for (int l = 0; l < 40; ++l) {
    ResourceStep st = step_of(StepKind::layer, l);
    st.uses.push_back(
        use(m, add(m, "L.attn", ObjectKind::dense_weights, OwnerKind::layer, l, 18 * kMiB + 4096)));
    st.uses.push_back(use(m, add(m, "L.shared", ObjectKind::dense_weights, OwnerKind::layer, l, 6 * kMiB + 512)));
    for (int e = 0; e < 256; ++e) {
      const int id = add(m, "L.e", ObjectKind::expert_group, OwnerKind::layer, l, 1769472, uint32_t(e), 1,
                         1.0 / std::pow(double((e + 37 * l) % 256 + 1), 0.8));  // 3 x 2048 x 512 at 4.5 bits
      st.uses.push_back(use(m, id));
      q.experts.push_back(id);
    }
    m.steps.push_back(st);
  }
  m.steps.push_back(step_of(StepKind::head));
  m.steps.back().uses.push_back(use(m, add(m, "head", ObjectKind::head_weights, OwnerKind::model, 0, 500 * kMiB)));
  return q;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

// A speculative round of 4 drafts, on a steady heat and on a heat update every round, timed.  An index orders its
// groups by what the last round gave them: every round answers as a freshly indexed manifest does.
void test_qwen_scale() {
  const QwenScale q = qwen_scale_manifest();
  const ResourceManifest& m = q.m;
  const auto moe = [](int) { return plan::LayerMoe{8, 2.0 * 3 * 2048 * 512}; };
  PlacementIndex t = plan::index_placement(m, all_weights(m), moe);
  Round r(m, 10ull << 30);
  r.rows = 5;
  r.granule = 2 * kMiB;
  r.sp = plan::HardwareSpeeds::conservative_defaults();
  r.sp.pcie_h2d_bytes_per_ms = 25e6;
  r.sp.host_read_bytes_per_ms = 20e6;
  r.sp.gpu_hbm_bytes_per_ms = 800e6;
  r.sp.gather_overhead_ms = 0.02;
  r.sp.gather_save_per_cold_ms = 0.001;

  int reps = 41;
  if (const char* e = std::getenv("FLYX_PLAN_BENCH_REPS")) reps = std::max(1, std::atoi(e));
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> jitter(0.97, 1.03);
  const auto timed = [&](bool heat_moves) {
    std::vector<double> ms;
    DecodePlacement a;
    for (int i = 0; i < reps; ++i) {
      if (heat_moves)
        for (int id : q.experts) r.share[size_t(id)] = m.objects[size_t(id)].prior_heat * jitter(rng);
      const auto t0 = std::chrono::steady_clock::now();
      a = r.place(t);
      ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return std::make_pair(median(ms), a);
  };
  const auto as_fresh = [&](const DecodePlacement& a) {
    PlacementIndex fresh = plan::index_placement(m, all_weights(m), moe);
    return alike(a, r.place(fresh));
  };
  const auto [steady_ms, steady] = timed(false);
  check(r.held_bytes(steady) <= r.room && as_fresh(steady), "steady heat: answers as a fresh index");
  // Equal densities (a hull segment's experts) keep the segment's order, a layer's hottest first, so a caller trimming
  // the least valuable end drops the coldest expert of the segment.
  bool ranked = true;
  for (size_t i = 1; i < steady.resident.size(); ++i) {
    const ResourceObject& a = m.objects[size_t(steady.resident[i - 1])];
    const ResourceObject& b = m.objects[size_t(steady.resident[i])];
    const bool same_layer = a.owner.kind == b.owner.kind && a.owner.index == b.owner.index;
    const float before = plan::sort_value(steady.density[i - 1]), here = plan::sort_value(steady.density[i]);
    ranked = ranked && (here < before || (here == before && (!same_layer || b.prior_heat <= a.prior_heat)));
  }
  check(ranked, "residents by density, a segment's experts hottest first");
  const auto [update_ms, update] = timed(true);
  check(as_fresh(update), "a heat update: answers as a fresh index");
  r.room /= 2;
  r.rows = 1;
  check(as_fresh(r.place(t)), "another room and width: answers as a fresh index");
  std::printf("place_decode_weights at 40L x 256E (rows = 5), median of %d: steady heat %.3f ms, heat update %.3f ms; "
              "%zu residents\n",
              reps, steady_ms, update_ms, steady.resident.size());
}

// Defensive guards: rows <= 0, granule_bytes == 0, and NaN/Inf in expert_bonus / expert_share /
// prior_heat (total strict weak ordering in sort_experts without UB).
void test_defensive_guards() {
  const Fixture x = fixture();
  PlacementIndex t = plan::index_placement(x.m, all_weights(x.m), moe_of);

  // rows <= 0 clamps to 1 without dividing by zero in bit_floor(rows) or leaving NaN rates.
  Round r1(x.m, 30 * kMiB);
  r1.rows = 1;
  const DecodePlacement at1 = r1.place(t);
  for (int bad_rows : {0, -1, -64}) {
    Round r = r1;
    r.rows = bad_rows;
    const DecodePlacement got = r.place(t);
    check(got.resident == at1.resident && got.density == at1.density,
          "rows <= 0 clamps cleanly to 1 without NaN or overflow");
  }
  // Subsequent valid round still prices cleanly after clamped calls.
  Round r4 = r1;
  r4.rows = 4;
  PlacementIndex fresh = plan::index_placement(x.m, all_weights(x.m), moe_of);
  check(alike(r4.place(t), r4.place(fresh)), "subsequent round after rows <= 0 matches a fresh index");

  // granule_bytes == 0 clamps to 1 without integer division by zero.
  Round g0 = r1;
  g0.granule = 0;
  const DecodePlacement at_g0 = g0.place(t);
  check(at_g0.resident == at1.resident && at_g0.density == at1.density,
        "granule_bytes == 0 clamps cleanly to 1");

  // NaN / Inf in prior_heat, expert_share, and expert_bonus over 32 experts (exercises std::sort partitioning).
  constexpr int kExperts = 32;
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double kInf = std::numeric_limits<double>::infinity();
  ResourceManifest m;
  ResourceStep st = step_of(StepKind::layer, 0);
  std::vector<int> ids;
  for (int e = 0; e < kExperts; ++e) {
    const double prior = (e % 7 == 0) ? kNaN : (e == 11 ? kInf : double((e * 5) % 13 + 1));
    const int id = add(m, "e" + std::to_string(e), ObjectKind::expert_group, OwnerKind::layer, 0,
                       2 * kMiB + uint64_t(e) * 256, uint32_t(e), 1, prior);
    ids.push_back(id);
    st.uses.push_back(use(m, id));
  }
  m.steps.push_back(st);
  PlacementIndex nt = plan::index_placement(m, all_weights(m), moe_of);
  check(nt.groups.size() == 1 && nt.groups[0].experts.size() == kExperts,
        "index_placement survives NaN and Inf prior_heat");

  // NaN in expert_bonus: non-NaN experts sort before NaN experts, and NaN experts sort by ascending id.
  Round rn(m, 1ull << 30);
  for (int e = 0; e < kExperts; ++e) {
    rn.share[size_t(ids[size_t(e)])] = double(1 + (e % 5));
    rn.bonus[size_t(ids[size_t(e)])] = (e % 4 == 0) ? kNaN : double(e % 3) * 0.1;
  }
  const DecodePlacement ans_bonus = rn.place(nt);
  bool all_finite = ans_bonus.resident.size() == kExperts;
  for (double d : ans_bonus.density) all_finite = all_finite && std::isfinite(d) && d >= 0.0;
  bool nan_tail_ordered = true;
  bool seen_nan = false;
  int prev_nan_id = -1;
  for (const PlacementIndex::Expert& e : nt.groups[0].experts) {
    const bool is_nan = std::isnan(e.bonus);
    if (is_nan) {
      if (seen_nan && e.id <= prev_nan_id) nan_tail_ordered = false;
      seen_nan = true;
      prev_nan_id = e.id;
    } else if (seen_nan) {
      nan_tail_ordered = false;
    }
  }
  check(all_finite && seen_nan && nan_tail_ordered,
        "NaN expert_bonus sorts deterministically after finite keys by id with finite densities");

  // NaN and Inf in expert_share produce finite placement without UB.
  Round rs(m, 30 * kMiB);
  for (int e = 0; e < kExperts; ++e) {
    rs.share[size_t(ids[size_t(e)])] = (e % 5 == 0) ? kNaN : (e == 3 ? kInf : double(e + 1));
    rs.bonus[size_t(ids[size_t(e)])] = 0.0;
  }
  const DecodePlacement ans_share = rs.place(nt);
  bool share_ok = !ans_share.resident.empty() && rs.held_bytes(ans_share) <= rs.room;
  for (double d : ans_share.density) share_ok = share_ok && std::isfinite(d) && d >= 0.0;
  check(share_ok, "NaN and Inf expert_share produce finite valid placement");
}

}  // namespace

int main() {
  test_index();
  test_cache();
  test_round();
  test_whole_weights();
  test_against_every_subset();
  test_expert_savings();
  test_drafter_experts();
  test_pinned_room();
  test_cpu_experts();
  test_qwen_scale();
  test_defensive_guards();
  return flyx::test::finish("decode_placement_test");
}
