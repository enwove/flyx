// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/decode_placement.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>

#include "core/plan/manifest_objects.h"
#include "core/plan/pool_layout.h"
#include "core/plan/sort_value.h"

namespace flyx::plan {

namespace {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

using Weight = PlacementIndex::Weight;
using Expert = PlacementIndex::Expert;
using Group = PlacementIndex::Group;
using Rates = PlacementIndex::Rates;
using Segment = PlacementIndex::Segment;

// ---- indexing ----

uint64_t mix(uint64_t h, uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h;
}

// What indexing reads of a manifest: its weight objects, their bytes, owners and heat priors, and every step's reads.
// Manifests that differ only in session stamps, positions or K/V sizes index alike.
uint64_t manifest_fingerprint(const ResourceManifest& m) {
  uint64_t h = mix(0x2545f4914f6cdd1dull, m.objects.size());
  for (const ResourceObject& o : m.objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    h = mix(h, uint64_t(o.id));
    h = mix(h, uint64_t(o.kind) | uint64_t(uint8_t(o.owner.kind)) << 8 | uint64_t(uint32_t(o.owner.index)) << 16);
    h = mix(h, o.bytes);
    h = mix(h, uint64_t(o.expert_first) << 32 | uint64_t(o.expert_count));
    h = mix(h, std::bit_cast<uint64_t>(o.prior_heat));
  }
  h = mix(h, m.steps.size());
  for (const interfaces::ResourceStep& st : m.steps) {
    h = mix(h, uint64_t(st.kind) | uint64_t(uint32_t(st.physical_layer)) << 8);
    for (const interfaces::StepUse& u : st.uses) h = mix(h, uint64_t(uint32_t(u.object)));
  }
  return h;
}

bool routed_expert(const ResourceObject& o) {
  return o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer;
}

// The bytes an object takes in the pool.
uint64_t slot(uint64_t bytes) { return (bytes + kPoolSlotAlignment - 1) & ~(kPoolSlotAlignment - 1); }

// Sorts the group by its experts' shares and bonuses.  The order is unique (ids differ), whatever it was before.
// NaN keys sort deterministically after all non-NaN keys by id so std::sort always sees a strict weak ordering.
void sort_experts(Group& g) {
  struct Key {
    double per_byte;
    const Expert* e;
  };
  std::vector<Key> keys;
  keys.reserve(g.experts.size());
  for (const Expert& e : g.experts)
    keys.push_back({e.bytes > 0 ? (e.share + e.bonus) / double(e.bytes) : 0.0, &e});
  const auto before = [](const Key& a, const Key& b) {
    const bool na = std::isnan(a.per_byte), nb = std::isnan(b.per_byte);
    if (na != nb) return !na;
    if (!na && a.per_byte != b.per_byte) return a.per_byte > b.per_byte;
    return a.e->id < b.e->id;
  };
  if (std::is_sorted(keys.begin(), keys.end(), before)) return;
  std::sort(keys.begin(), keys.end(), before);
  std::vector<Expert> sorted;
  sorted.reserve(keys.size());
  for (const Key& k : keys) sorted.push_back(*k.e);
  g.experts = std::move(sorted);
}

// Takes the step's shares and bonuses into the group: its order, and what the order and the shares fix.  False where
// they are the last round's.
bool order_experts(Group& g, std::span<const double> share, std::span<const double> bonus) {
  if (g.experts.empty()) return false;
  bool same = true;
  for (const Expert& e : g.experts) same = same && share[size_t(e.id)] == e.heat && bonus[size_t(e.id)] == e.bonus;
  if (same) return false;
  double sum = 0.0;
  for (Expert& e : g.experts) {
    const double h = share[size_t(e.id)];
    e.heat = std::isfinite(h) && h > 0.0 ? h : 0.0;
    e.bonus = bonus[size_t(e.id)];
    sum += e.heat;
  }
  const bool valid_sum = std::isfinite(sum) && sum > 0.0;
  for (Expert& e : g.experts) {
    e.share = valid_sum ? e.heat / sum : 1.0 / double(g.experts.size());
    // One row's top_k routes are independent draws: it misses an expert with (1 - p)^top_k, so touches it with
    // p sum_{i < top_k} (1 - p)^i, which keeps a small chance's relative precision.
    const double p = std::clamp(e.share / double(e.count), 0.0, 0.999999), q = 1.0 - p;
    double geo = 1.0;
    for (int i = 1; i < g.top_k; ++i) geo = 1.0 + q * geo;
    e.touch = p * geo;
  }
  sort_experts(g);
  g.packed.assign(1, 0);
  g.routes_per_row = 0.0;
  for (const Expert& e : g.experts) {
    g.packed.push_back(g.packed.back() + slot(e.bytes));
    g.routes_per_row += double(g.top_k) * e.share;
  }
  return true;
}

// ---- what holding a weight saves ----

double read_ms(double bytes, double bytes_per_s) { return bytes / bytes_per_s * 1000.0; }

Rates round_rates(const HardwareSpeeds& sp, int rows, bool pageable_experts) {
  Rates r;
  r.mapped = sp.mapped_read_bytes_per_ms() * 1e3;
  r.hbm = std::max(sp.gpu_hbm_bytes_per_ms, 1.0) * 1e3;
  r.copy = sp.pcie_h2d_bytes_per_ms * 1e3;
  if (pageable_experts) {
    // The copy shares host DDR with the staging of the pageable experts: equal parts until one of the two has its own
    // rate, the rest to the other.
    const double stage = sp.staging_bytes_per_ms() * 1e3;
    const double ddr = std::max({sp.effective_host_ddr_bytes_per_ms() * 1e3, r.mapped, sp.cpu_cold_bytes_per_ms * 1e3});
    const double both = std::min(r.copy, stage);
    r.copy = both + std::min(r.copy - both, ddr - both * 2.0);
  }
  r.gather_ms = sp.gather_overhead_ms;
  r.gather_save_ms = sp.gather_save_per_cold_ms;
  // Linear between the measured curve's values at powers of two.
  rows = std::max(rows, 1);
  const int lo = int(std::bit_floor(unsigned(rows)));
  const int hi = lo <= std::numeric_limits<int>::max() / 2 ? 2 * lo : std::numeric_limits<int>::max();
  const double at_lo = std::max(sp.effective_flops_per_ms(lo), 1.0);
  const double at_hi = std::max(sp.effective_flops_per_ms(hi), 1.0);
  r.gemm_flops_per_ms = at_lo + double(rows - lo) / double(lo) * (at_hi - at_lo);
  return r;
}

// The bytes one visit reads of a weight the round reads `round_bytes` of: some part of it, some times over.
double visit_bytes(const Weight& w, double round_bytes) {
  const double bytes = double(w.bytes);
  const double part = std::min(1.0, round_bytes / bytes);
  const double times = part > 0.0 ? round_bytes / (bytes * part * double(std::max(w.visits, 1))) : 0.0;
  return bytes * part * times;
}

double weight_saving_ms(const Weight& w, double round_bytes, const Rates& r) {
  const double read = visit_bytes(w, round_bytes);
  return double(w.visits) * (read_ms(read, r.mapped) - read_ms(read, r.hbm));
}

// The experts of a group from the k-th on, as one visit finds them cold.
struct ColdExperts {
  double bytes = 0.0;       // expected bytes its rows touch
  double in_place_ms = 0.0;  // reading those in place
};

// cold[k] for k = 0 .. experts.size().  A given expert's touch chance after r rows follows
// t_{r+1} = t_r + (1 - t_r) t_1 up to 16 rows; past those it is known at the powers of two (t_{2r} = t_r (2 - t_r)),
// the sums between them linear in log2(rows).
void cold_experts(const Group& g, int rows, const Rates& r, std::vector<ColdExperts>& cold) {
  rows = std::max(rows, 1);
  constexpr int kExactRows = 16;
  const bool exact = rows <= kExactRows;
  const double grid = exact ? 0.0 : 11.0 + std::log2(double(rows));  // 15: 16 rows, then one a doubling
  const int doublings = exact ? 0 : int(grid) - 15;
  const double between = exact ? 0.0 : grid - std::floor(grid);
  const bool gather = r.gather_ms > 0.0 && r.gather_save_ms > 0.0;
  double lo_bytes = 0.0, lo_experts = 0.0, hi_bytes = 0.0, hi_experts = 0.0;
  double none = 1.0, log_none = 0.0;  // the chance the rows touch none of them (between powers of two: one row's log)
  cold.assign(g.experts.size() + 1, {});
  for (size_t j = g.experts.size(); j-- > 0;) {
    const Expert& e = g.experts[j];
    double t = e.touch;
    for (int i = 1; i < std::min(rows, kExactRows); ++i) t += (1.0 - t) * e.touch;
    for (int i = 0; i < doublings; ++i) t *= 2.0 - t;
    lo_bytes += double(e.bytes) * t;
    lo_experts += double(e.count) * t;
    double bytes = lo_bytes, experts = lo_experts, untouched;
    if (between > 0.0) {
      t *= 2.0 - t;
      hi_bytes += double(e.bytes) * t;
      hi_experts += double(e.count) * t;
      bytes += between * (hi_bytes - lo_bytes);
      experts += between * (hi_experts - lo_experts);
      log_none += double(e.count) * std::log1p(-e.touch);
      untouched = std::exp(double(rows) * log_none);
    } else {
      double miss = 1.0 - t, all_miss = 1.0;
      for (int c = e.count; c > 0; c >>= 1, miss *= miss)
        if (c & 1) all_miss *= miss;
      untouched = none *= all_miss;
    }
    cold[j].bytes = bytes;
    double ms = read_ms(bytes, r.mapped);
    if (gather)
      ms = std::min(ms, std::max(read_ms(bytes, r.copy),
                                 ms + (1.0 - untouched) * r.gather_ms - r.gather_save_ms * experts));
    cold[j].in_place_ms = ms;
  }
}

struct Buffers {
  std::vector<ColdExperts> cold;
  std::vector<double> gain;
  std::vector<int> hull;
};

// The segments of G(k) = visits x (C(0) - C(k)): its upper concave hull over the bytes held, from (0, 0).
void add_group_segments(const Group& g, int item, int rows, double draft_share, const Rates& r, Buffers& b,
                        std::vector<Segment>& out) {
  cold_experts(g, rows, r, b.cold);
  const double all = b.cold[0].bytes;
  const double compute_ms = double(rows) * g.routes_per_row * g.flops_per_route / r.gemm_flops_per_ms;
  const auto visit_ms = [&](const ColdExperts& c) {
    return std::max(read_ms(all - c.bytes, r.hbm), compute_ms) + c.in_place_ms;
  };
  const double none_held = visit_ms(b.cold[0]);
  const int n = int(g.experts.size());
  b.gain.assign(1, 0.0);
  b.hull.assign(1, 0);
  const auto at = [&](int k) { return double(g.packed[size_t(k)]); };
  for (int k = 1; k <= n; ++k) {
    b.gain.push_back((g.drafter ? draft_share : 1.0) * double(g.visits) * (none_held - visit_ms(b.cold[size_t(k)])));
    const std::vector<double>& gain = b.gain;
    if (!(gain[size_t(k)] > gain[size_t(b.hull.back())])) continue;
    while (b.hull.size() >= 2) {
      const int p = b.hull[b.hull.size() - 2], q = b.hull.back();
      // q lies on or below the chord p -> k: no corner.
      if ((gain[size_t(q)] - gain[size_t(p)]) * (at(k) - at(p)) > (gain[size_t(k)] - gain[size_t(p)]) * (at(q) - at(p)))
        break;
      b.hull.pop_back();
    }
    b.hull.push_back(k);
  }
  for (size_t h = 1; h < b.hull.size(); ++h) {
    const int p = b.hull[h - 1], q = b.hull[h];
    const uint64_t bytes = g.packed[size_t(q)] - g.packed[size_t(p)];
    out.push_back({(b.gain[size_t(q)] - b.gain[size_t(p)]) / double(bytes), item, p, q});
  }
}

// Every weight's and every group's segments at the index's rates, rows and reads, densest first.
void price_segments(PlacementIndex& index) {
  std::vector<Segment>& out = index.segments;
  out.clear();
  for (size_t i = 0; i < index.weights.size(); ++i) {
    const double save = weight_saving_ms(index.weights[i], index.priced_reads[i], index.priced_rates);
    if (save > 0.0) out.push_back({save / double(index.weights[i].bytes), int(i), 0, 0});
  }
  Buffers buffers;
  for (size_t g = 0; g < index.groups.size(); ++g)
    add_group_segments(index.groups[g], ~int(g), index.priced_rows, index.priced_draft_share, index.priced_rates,
                       buffers, out);
  std::stable_sort(out.begin(), out.end(), [](const Segment& a, const Segment& b) {
    return sort_value(a.density) > sort_value(b.density);
  });
}

// The turn a layer leaves the device at among layers whose weights save the same a byte, lowest first: its place on a
// circle walked in steps of the golden ratio.  Any first few of the turns lie spread over the layers, however many
// there are, so the copies that bring those layers back run beside the steps of the ones that stayed.  Layers that lay
// together would wait for one another's copies.
uint32_t leaving_turn(int layer) { return (uint32_t(layer) + 1u) * 0x9e3779b9u; }

// ---- the fill ----

struct Fill {
  std::vector<uint8_t> weight_held;  // per weight
  std::vector<int> experts_held;     // per group: its first k
  std::vector<int> taken;            // the weights the fill itself took, densest first
  uint64_t left = 0;
  double saved_ms = 0.0;
  bool skipped = false;  // a weight did not fit whole
};

// Gives `f`'s room to the segments in order, `without` (a weight, or -1) left out: a weight that does not fit is passed
// over; a group takes the longest prefix that fits and nothing after it.
void fill(const PlacementIndex& index, int without, Fill& f) {
  for (const Segment& s : index.segments) {
    if (s.item >= 0) {
      if (f.weight_held[size_t(s.item)] || s.item == without) continue;
      const uint64_t bytes = index.weights[size_t(s.item)].bytes;
      if (slot(bytes) > f.left) {
        f.skipped = true;
        continue;
      }
      f.weight_held[size_t(s.item)] = 1;
      f.taken.push_back(s.item);
      f.left -= slot(bytes);
      f.saved_ms += s.density * double(bytes);
      continue;
    }
    int& k = f.experts_held[size_t(~s.item)];
    if (k != s.first) continue;  // what comes before it is not held
    const std::vector<uint64_t>& packed = index.groups[size_t(~s.item)].packed;
    const uint64_t from = packed[size_t(k)];
    const auto end = packed.begin() + s.last + 1;
    k = int(std::upper_bound(packed.begin() + k, end, from + f.left) - packed.begin()) - 1;
    const uint64_t bytes = packed[size_t(k)] - from;
    f.left -= bytes;
    f.saved_ms += s.density * double(bytes);
  }
}

}  // namespace

PlacementIndex index_placement(const ResourceManifest& m, const std::vector<uint8_t>& movable,
                               const LayerMoeFn& moe_of_layer) {
  PlacementIndex out;
  const auto placed = [&](const ResourceObject& o) {
    return movable[size_t(o.id)] && o.bytes > 0 && is_weight_object_kind(o.kind);
  };
  std::map<int, std::vector<Expert>> layer_experts;  // by id, whichever steps read them
  for (const ResourceObject& o : m.objects) {
    if (!placed(o) || !routed_expert(o)) continue;
    Expert e;
    e.id = o.id;
    e.bytes = o.bytes;
    e.count = std::max<int>(int(o.expert_count), 1);
    layer_experts[o.owner.index].push_back(e);
  }
  std::vector<int> weight_of(m.objects.size(), -1);
  const auto weight = [&](const ResourceObject& o) -> Weight& {
    int& at = weight_of[size_t(o.id)];
    if (at < 0) {
      at = int(out.weights.size());
      out.weights.push_back({o.id, o.bytes, 0});
    }
    return out.weights[size_t(at)];
  };
  std::unordered_map<int, int> group_of;  // by layer
  std::vector<int> seen;
  for (const interfaces::ResourceStep& st : m.steps) {
    seen.clear();
    int layer = -1;
    for (const interfaces::StepUse& u : st.uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (!placed(o)) continue;
      if (routed_expert(o)) {
        layer = o.owner.index;
      } else if (std::find(seen.begin(), seen.end(), o.id) == seen.end()) {
        seen.push_back(o.id);
        ++weight(o).visits;
      }
    }
    if (layer < 0) continue;
    const auto [it, fresh] = group_of.try_emplace(layer, int(out.groups.size()));
    if (fresh) {
      Group g;
      const LayerMoe moe = moe_of_layer(layer);
      g.top_k = std::max(moe.top_k, 1);
      g.flops_per_route = std::max(moe.flops_per_route, 0.0);
      g.experts = std::move(layer_experts[layer]);
      g.drafter = st.kind == interfaces::StepKind::drafter_round;
      // Until a step gives its shares the group keeps the order of the manifest's prior ones.
      double sum = 0.0;
      for (const Expert& e : g.experts) {
        const double h = m.objects[size_t(e.id)].prior_heat;
        if (std::isfinite(h) && h > 0.0) sum += h;
      }
      const bool valid_sum = std::isfinite(sum) && sum > 0.0;
      for (Expert& e : g.experts) {
        const double h = m.objects[size_t(e.id)].prior_heat;
        const double clean = std::isfinite(h) && h > 0.0 ? h : 0.0;
        e.share = valid_sum ? clean / sum : 1.0 / double(g.experts.size());
      }
      sort_experts(g);
      out.groups.push_back(std::move(g));
    }
    Group& g = out.groups[size_t(it->second)];
    ++g.visits;
    g.drafter = g.drafter && st.kind == interfaces::StepKind::drafter_round;
  }
  for (const ResourceObject& o : m.objects)
    if (placed(o) && !routed_expert(o)) weight(o);
  // The last to leave first.  The head and a drafter's weights leave after every layer's, which can stream beside the
  // other layers' steps.
  std::stable_sort(out.weights.begin(), out.weights.end(), [&](const Weight& a, const Weight& b) {
    const ResourceObject &x = m.objects[size_t(a.id)], &y = m.objects[size_t(b.id)];
    const bool layer_x = x.owner.kind == OwnerKind::layer, layer_y = y.owner.kind == OwnerKind::layer;
    if (layer_x != layer_y) return layer_y;
    return layer_x && leaving_turn(x.owner.index) > leaving_turn(y.owner.index);
  });
  return out;
}

PlacementIndex& PlacementIndexCache::get(const std::shared_ptr<const ResourceManifest>& m,
                                         const std::vector<uint8_t>& movable, const LayerMoeFn& moe_of_layer) {
  if (m != last_) {
    last_ = m;
    last_fingerprint_ = manifest_fingerprint(*m);
  }
  uint64_t h = last_fingerprint_;
  for (size_t i = 0; i < movable.size(); ++i)
    if (movable[i]) h = mix(h, i);
  for (Entry& e : entries_)
    if (e.key == h) return *e.index;
  if (entries_.size() >= kCap) entries_.erase(entries_.begin());
  entries_.push_back({h, std::make_unique<PlacementIndex>(index_placement(*m, movable, moe_of_layer))});
  return *entries_.back().index;
}

DecodePlacement place_decode_weights(PlacementIndex& index, const DecodeStep& step) {
  DecodePlacement out;
  if (!step.speeds) return out;
  const int rows = std::max(step.rows, 1);
  const uint64_t granule = std::max<uint64_t>(step.granule_bytes, 1ull);
  const auto pageable = [&](int id) { return step.host_pageable[size_t(id)] != 0; };
  bool pageable_experts = false;
  for (Group& g : index.groups) {
    if (order_experts(g, step.expert_share, step.expert_bonus)) index.priced_rows = 0;
    for (const Expert& e : g.experts) pageable_experts = pageable_experts || pageable(e.id);
  }

  Fill held;
  held.weight_held.assign(index.weights.size(), 0);
  held.experts_held.assign(index.groups.size(), 0);
  held.left = step.room_bytes / granule * granule;
  std::vector<double> reads;
  for (size_t i = 0; i < index.weights.size(); ++i) {
    const Weight& w = index.weights[i];
    reads.push_back(step.read_bytes[size_t(w.id)]);
    if (reads[i] > 0.0 && pageable(w.id)) {
      if (slot(w.bytes) > held.left) return out;
      held.left -= slot(w.bytes);
      held.weight_held[i] = 1;
    }
  }
  const Rates rates = round_rates(*step.speeds, rows, pageable_experts);
  const double draft_share = std::clamp(step.draft_share, 0.0, 1.0);
  if (rows != index.priced_rows || rates != index.priced_rates || reads != index.priced_reads ||
      draft_share != index.priced_draft_share) {
    index.priced_rates = rates;
    index.priced_rows = rows;
    index.priced_draft_share = draft_share;
    index.priced_reads = std::move(reads);
    price_segments(index);
  }

  Fill best = held;
  fill(index, -1, best);
  constexpr size_t kMaxSwaps = 16;
  if (best.left > 0 && best.skipped && best.taken.size() <= kMaxSwaps) {
    const std::vector<int> taken = best.taken;
    for (int w : taken) {
      Fill other = held;
      fill(index, w, other);
      if (other.saved_ms > best.saved_ms * (1.0 + 1e-12)) best = std::move(other);
    }
  }
  if (pageable_experts) {
    for (size_t g = 0; g < index.groups.size(); ++g) {
      // At share 0 a drafter's own routed experts stay in host memory: a round that drafts stages the pageable ones it
      // routes to, as a target layer's cold pageable experts are staged (in rounds no graph captures), and no target
      // round waits on them.
      if (index.groups[g].drafter && draft_share <= 0.0) continue;
      bool cold = false, read = false;
      for (size_t j = size_t(best.experts_held[g]); j < index.groups[g].experts.size(); ++j) {
        cold = cold || pageable(index.groups[g].experts[j].id);
        read = read || index.groups[g].experts[j].share > 0.0;
      }
      if (cold && read) return out;
    }
  }

  out.ok = true;
  const auto emit = [&](int id, double density) {
    out.resident.push_back(id);
    out.density.push_back(density);
  };
  for (const Segment& s : index.segments) {
    if (s.item < 0) {
      const size_t g = size_t(~s.item);
      for (int k = s.first; k < std::min(s.last, best.experts_held[g]); ++k)
        emit(index.groups[g].experts[size_t(k)].id, s.density);
    } else if (best.weight_held[size_t(s.item)]) {
      emit(index.weights[size_t(s.item)].id, s.density);
      best.weight_held[size_t(s.item)] = 0;
    }
  }
  // What is held only because its host copy is pageable saves nothing: last.
  for (size_t i = 0; i < index.weights.size(); ++i)
    if (best.weight_held[i]) emit(index.weights[i].id, 0.0);
  return out;
}

}  // namespace flyx::plan
