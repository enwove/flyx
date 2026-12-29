// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Tests for the host-tier demotion (core/plan/tier_demotion.h) and the rows worth holding (core/plan/row_holds.h):
// random manifests against models that apply each rule one choice at a time.
#include <algorithm>
#include <map>
#include <random>
#include <set>
#include <tuple>
#include <vector>

#include "core/plan/row_holds.h"
#include "core/plan/tier_demotion.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using plan::RowHold;
using plan::TierDemotion;

namespace {

using Rng = std::mt19937;
int pick(Rng& rng, int lo, int hi) { return lo + int(rng() % uint32_t(hi - lo + 1)); }
bool chance(Rng& rng, int percent) { return pick(rng, 1, 100) <= percent; }

int add(ResourceManifest* m, ObjectKind kind, uint64_t bytes) {
  interfaces::ResourceObject o;
  o.kind = kind;
  o.owner = {OwnerKind::layer, int(m->objects.size())};
  o.bytes = bytes;
  return m->add_object(o);
}

void use(ResourceManifest* m, int step, int object, int slice, uint64_t bytes) {
  interfaces::StepUse u;
  u.object = object;
  u.slice = slice;
  u.bytes = bytes;
  m->steps[size_t(step)].uses.push_back(u);
}

// The model of a weight: what the rules read of it.
struct Weight {
  TierDemotion::Candidate c;
  uint64_t bytes = 0;
  int first_step = -1;
  size_t pulls = 0;
};

// The weight that moves next: nothing on the device's side before a host copy, then the fewest pulls; among those, at
// the step with the fewest pageable bytes, the later step and then the higher id on ties.
std::vector<int> model_order(const std::vector<Weight>& weights) {
  std::vector<int> order;
  std::map<int, uint64_t> pageable;
  std::set<int> left;
  for (size_t i = 0; i < weights.size(); ++i) {
    if (weights[i].c.pageable) pageable[weights[i].first_step] += weights[i].bytes;
    else if (!weights[i].c.keep_pinned) left.insert(int(i));
  }
  while (!left.empty()) {
    const auto rank = [&](int i) {
      const Weight& w = weights[size_t(i)];
      return std::tuple(!w.c.device_only, w.pulls, pageable[w.first_step], -w.first_step, -w.c.id);
    };
    const int next = *std::min_element(left.begin(), left.end(), [&](int a, int b) { return rank(a) < rank(b); });
    left.erase(next);
    pageable[weights[size_t(next)].first_step] += weights[size_t(next)].bytes;
    order.push_back(next);
  }
  return order;
}

uint64_t ring_peak(const std::vector<Weight>& weights) {
  std::map<int, uint64_t> staged;
  uint64_t peak = 0;
  for (const Weight& w : weights) {
    if (w.c.pageable && w.pulls > 0) peak = std::max(peak, staged[w.first_step] += w.bytes);
  }
  return peak;
}

void test_demotion_matches_the_model() {
  Rng rng(11);
  int wrong = 0, ring_grew = 0;
  for (int round = 0; round < 3000; ++round) {
    ResourceManifest m;
    m.steps.resize(size_t(pick(rng, 1, 9)));
    std::vector<Weight> weights;
    for (int i = pick(rng, 0, 14); i > 0; --i) {
      Weight w;
      w.bytes = uint64_t(pick(rng, 1, 6));
      w.c = {add(&m, ObjectKind::expert_group, w.bytes), chance(rng, 30), chance(rng, 15), chance(rng, 30)};
      int last = -5;
      for (int s = 0; s < int(m.steps.size()); ++s) {
        if (!chance(rng, 35)) continue;
        use(&m, s, w.c.id, 0, w.bytes);
        if (w.first_step < 0) w.first_step = s;
        if (last + 1 < s) ++w.pulls;
        last = s;
      }
      weights.push_back(w);
    }
    const plan::UseTimeline uses(m);
    std::vector<TierDemotion::Candidate> candidates;
    for (const Weight& w : weights) candidates.push_back(w.c);
    const int ring_steps = pick(rng, 2, 4);
    TierDemotion demotion(m, uses, candidates, ring_steps);
    const std::vector<int> order = model_order(weights);
    size_t next = 0;
    while (!demotion.exhausted()) {
      const uint64_t target = uint64_t(pick(rng, 0, 20));
      const uint64_t before = ring_peak(weights);
      uint64_t freed = 0, model_freed = 0;
      const std::vector<int> taken = demotion.take(target, &freed);
      wrong += taken.empty();
      for (size_t i = 0; i < taken.size(); ++i) {
        // Every weight but the last was not enough.
        const uint64_t ring = uint64_t(ring_steps) * (ring_peak(weights) - before);
        const uint64_t net = model_freed > ring ? model_freed - ring : 0;
        if (i > 0 && (net >= target || model_freed >= 2 * target)) ++wrong;
        if (next >= order.size() || weights[size_t(order[next])].c.id != taken[i]) {
          ++wrong;
          break;
        }
        Weight& w = weights[size_t(order[next++])];
        w.c.pageable = true;
        model_freed += w.bytes;
      }
      const uint64_t ring = uint64_t(ring_steps) * (ring_peak(weights) - before);
      const uint64_t net = model_freed > ring ? model_freed - ring : 0;
      ring_grew += ring > 0;
      wrong += freed != model_freed;
      wrong += !demotion.exhausted() && net < target && model_freed < 2 * target;
      if (wrong) break;
    }
    wrong += next != order.size();
    if (wrong) break;
  }
  check(wrong == 0, "the weights demoted, their order and how many");
  check(ring_grew > 500, "demotions often made the ring larger");
}

void test_row_holds_match_the_model() {
  Rng rng(12);
  int wrong = 0, held = 0;
  for (int round = 0; round < 3000; ++round) {
    ResourceManifest m;
    m.steps.resize(size_t(pick(rng, 1, 10)));
    struct Row {
      uint64_t saved = 0;
      int first = 99, last = -1;
    };
    std::map<int, Row> model;
    for (int i = pick(rng, 0, 4); i > 0; --i) {
      const bool row = chance(rng, 85);
      const int id = add(&m, row ? ObjectKind::row_result : ObjectKind::kv_exact, uint64_t(pick(rng, 0, 9)));
      for (int slice = pick(rng, 1, 3); slice > 0; --slice) {
        // Per step the most bytes of any use of the slice; 0 = not used there.
        std::vector<uint64_t> at(m.steps.size(), 0);
        for (size_t s = 0; s < at.size(); ++s) {
          for (int n = chance(rng, 45) ? pick(rng, 1, 2) : 0; n > 0; --n) {
            const uint64_t bytes = uint64_t(pick(rng, 0, 5));
            use(&m, int(s), id, slice, bytes);
            at[s] = std::max(at[s], bytes);
          }
        }
        uint64_t runs = 0, most = 0;
        int first = -1, last = -1;
        for (size_t s = 0; s < at.size(); ++s) {
          if (at[s] == 0) continue;
          if (s == 0 || at[s - 1] == 0) ++runs;
          if (first < 0) first = int(s);
          last = int(s);
          most = std::max(most, at[s]);
        }
        if (!row || runs < 2 || m.objects[size_t(id)].bytes == 0) continue;
        Row& r = model[id];
        r.saved += runs * most;
        r.first = std::min(r.first, first);
        r.last = std::max(r.last, last);
      }
    }
    const std::vector<RowHold> got = plan::row_hold_candidates(m);
    wrong += got.size() != model.size();
    for (size_t i = 0; i < got.size(); ++i) {
      const Row& r = model[got[i].id];
      wrong += got[i].saved_bytes != r.saved || got[i].first_step != r.first || got[i].last_step != r.last ||
               got[i].bytes != m.objects[size_t(got[i].id)].bytes;
      if (i == 0) continue;
      const auto rank = [](const RowHold& h) { return std::tuple(-h.saved_per_byte(), h.first_step, h.id); };
      wrong += !(rank(got[i - 1]) < rank(got[i]));
    }
    held += int(got.size());
  }
  check(wrong == 0, "the rows, what a hold saves and occupies, and their order");
  check(held > 1000, "many rows were worth holding");
}

}  // namespace

int main() {
  test_demotion_matches_the_model();
  test_row_holds_match_the_model();
  return flyx::test::finish("tier_demotion_test");
}
