// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/mapped_placement.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace flyx::cuda {

namespace {

inline std::vector<int> visit_projections(const MappedMoeVisitSpec& v) {
  return v.separate ? std::vector<int>{v.gate, v.up, v.down} : std::vector<int>{v.gate, v.down};
}

inline bool bank_holds(std::pair<int, int> pair, int up, int weight) {
  return weight == pair.first || weight == pair.second || (up >= 0 && weight == up);
}

}  // namespace

// Mapped experts run the GPU's own kernels wherever they live, so a layer's cold experts cost only the reads of the
// ones a token picks; a layer's least-picked experts are picked least, so the misses are fewest spread over as many
// layers as can still stage their host experts for a prompt pass (expects_cold_route: one expected host route a
// visit; below it every row block of a pass reads them in place). Consolidating further makes the few cold layers
// give up experts they pick often (Inkling-2 Q2_K_XL at 120 of 128: 93.9% hits against 98.8% spread, 99.9 against
// 145 tok/s). From one expected cold route a visit every layer keeps the same number.
std::vector<int> mapped_cold_split(int experts, int routed, size_t layers, int gpu_experts) {
  const int cold = std::clamp(experts - gpu_experts, 0, experts);
  std::vector<int> split(layers, cold);
  if (!cold || !layers || expects_cold_route(experts, cold, routed)) return split;
  // As many layers as hold rows_per_expert_route each (none past every expert), the misses spread evenly among them.
  const size_t total = size_mul(layers, size_t(cold));
  const size_t spread = std::clamp(total / size_t(rows_per_expert_route(experts, routed)),
                                   (total + size_t(experts) - 1) / size_t(experts), layers);
  for (size_t i = 0; i < layers; ++i)
    split[i] = i < spread ? int(total / spread + (i < total % spread ? 1 : 0)) : 0;
  return split;
}

MappedSplitResult plan_mapped_bank_split(const MappedModelSpec& spec, int cap, bool target_only) {
  MappedSplitResult out;
  const size_t nw = size_t(std::max(0, spec.n_weights));
  out.hot.assign(nw, cap);
  out.layer_max_stride.assign(nw, 0);

  std::map<int, int> partner;
  auto link = [&](int a, int b) {
    auto [it, inserted] = partner.emplace(a, b);
    if (!inserted && it->second != b) it->second = -1;
  };
  std::set<int> target_first;
  for (const auto& v : spec.visits) {
    if (target_only && v.is_draft) continue;
    for (int w : visit_projections(v))
      if (w != v.down) link(w, v.down);
    link(v.down, v.gate);
    if (!v.is_draft) target_first.insert(v.gate);
  }
  auto own = [&](const MappedMoeVisitSpec& v) {
    const auto ws = visit_projections(v);
    return std::all_of(ws.begin(), ws.end() - 1, [&](int w) { return w != v.down && partner[w] == v.down; }) &&
           partner[v.down] == v.gate;
  };

  std::set<int> seen;
  std::map<std::pair<int, int>, std::vector<const MappedMoeVisitSpec*>> groups;
  for (const auto& v : spec.visits) {
    if (target_only && v.is_draft) continue;
    if (own(v) && seen.insert(v.gate).second && cap < v.n_experts) groups[{v.n_experts, v.top_k}].push_back(&v);
  }

  auto proj_bytes = [&](const MappedMoeVisitSpec* v) {
    size_t sum = 0;
    for (int w : visit_projections(*v)) {
      if (const auto it = spec.weights.find(w); it != spec.weights.end()) sum = size_add(sum, it->second.total_bytes);
    }
    return sum;
  };

  for (auto& [shape, group] : groups) {
    const auto [experts, routed] = shape;
    // Evict the larger projections first so redistribution never adds resident weight bytes.
    std::stable_sort(group.begin(), group.end(), [&](const auto* a, const auto* b) { return proj_bytes(a) > proj_bytes(b); });
    auto& kept = out.groups.emplace_back();
    kept.experts = experts;
    kept.routed = routed;
    for (const auto* v : group) {
      kept.layers.emplace_back(v->gate, v->down);
      kept.draft_only.push_back(target_first.count(v->gate) ? 0 : 1);
    }
    const auto split = mapped_cold_split(experts, routed, group.size(), cap);
    for (size_t i = 0; i < group.size(); ++i) {
      for (int w : visit_projections(*group[i])) {
        if (w >= 0 && size_t(w) < out.hot.size()) out.hot[size_t(w)] = experts - split[i];
      }
    }
  }

  for (const auto& v : spec.visits) {
    if (target_only && v.is_draft) continue;
    if (v.n_experts <= 0) continue;
    const size_t e = size_t(v.n_experts);
    const auto ws = visit_projections(v);
    size_t max_stride = 0;
    for (int w : ws) {
      const auto it = spec.weights.find(w);
      if (it == spec.weights.end()) continue;
      for (const auto& pl : it->second.planes) max_stride = std::max(max_stride, pl.bytes / e);
    }
    for (int w : ws) {
      if (w >= 0 && size_t(w) < out.layer_max_stride.size())
        out.layer_max_stride[size_t(w)] = std::max(out.layer_max_stride[size_t(w)], max_stride);
    }
  }

  return out;
}

std::vector<int> mapped_attach_sequence(const MappedModelSpec& spec, const MappedSplitResult& split, bool target_only) {
  std::vector<int> seq;
  std::set<std::pair<int, int>> seen_pairs;
  auto pass = [&](bool draft_pass) {
    for (size_t vi = 0; vi < spec.visits.size(); ++vi) {
      const auto& v = spec.visits[vi];
      if (v.is_draft != draft_pass) continue;
      if (v.gate < 0 || size_t(v.gate) >= split.hot.size()) continue;
      if (split.hot[size_t(v.gate)] >= v.n_experts) continue;
      if (seen_pairs.emplace(v.gate, v.down).second) seq.push_back(int(vi));
    }
  };
  pass(false);
  if (!target_only) pass(true);
  return seq;
}

void precompute_mapped_fingerprints(MappedModelSpec& spec,
                                    const std::function<uint64_t(uint64_t prev_hash, int visit_idx)>& hash_visit) {
  spec.fingerprints.clear();
  if (!hash_visit || spec.visits.empty()) return;
  int max_experts = 0;
  for (const auto& v : spec.visits) max_experts = std::max(max_experts, v.n_experts);
  if (max_experts <= 0) return;

  std::set<std::vector<int>> unique_seqs;
  for (bool target_only : {false, true}) {
    for (int cap = 0; cap <= max_experts; ++cap) {
      const auto split = plan_mapped_bank_split(spec, cap, target_only);
      auto seq = mapped_attach_sequence(spec, split, target_only);
      if (!seq.empty()) unique_seqs.insert(std::move(seq));
    }
  }

  // `unique_seqs` is lexicographically sorted; reuse shared prefix hashes via a stack.
  std::vector<std::pair<int, uint64_t>> stack;
  for (const auto& seq : unique_seqs) {
    size_t common = 0;
    while (common < stack.size() && common < seq.size() && stack[common].first == seq[common]) ++common;
    stack.resize(common);
    uint64_t h = stack.empty() ? kFingerprintSeed : stack.back().second;
    for (size_t k = common; k < seq.size(); ++k) {
      h = hash_visit(h, seq[k]);
      stack.emplace_back(seq[k], h);
    }
    spec.fingerprints.emplace(seq, h);
  }
}

MappedHeatResult resolve_mapped_heat(const std::vector<ProfileLayer>& loaded_layers,
                                     const std::vector<MappedBankHeatRef>& banks) {
  MappedHeatResult out;
  for (const auto& layer : loaded_layers)
    for (const auto n : layer.scores) out.local_slots = add_routes(out.local_slots, n);
  const bool any_prior = std::any_of(banks.begin(), banks.end(),
                                     [](const MappedBankHeatRef& b) { return b.prior && !b.prior->empty(); });
  out.has_prior = any_prior && std::all_of(banks.begin(), banks.end(), [](const MappedBankHeatRef& b) {
                    return b.draft_only || (b.prior && !b.prior->empty());
                  });
  if (!out.has_prior && !out.local_slots) return out;
  for (size_t i = 0; i < banks.size(); ++i) {
    auto& b = banks[i];
    if (i < loaded_layers.size())
      *b.heat = loaded_layers[i].scores;
    else
      std::fill(b.heat->begin(), b.heat->end(), uint64_t(0));
    if (out.has_prior && b.prior && !b.prior->empty()) {
      for (size_t e = 0; e < b.heat->size() && e < b.prior->size(); ++e)
        (*b.heat)[e] = add_routes((*b.heat)[e], uint64_t((*b.prior)[e]) * kMappedPriorWeight);
    }
    *b.order_scores = *b.heat;
  }
  out.warm_start = true;
  return out;
}

std::vector<size_t> plan_rank_experts(const std::vector<MappedPlaneStateView>& planes,
                                      const std::vector<MappedRankBankRef>& banks, size_t granule, bool all,
                                      const std::function<void(size_t bank_idx, int a, int b)>& on_swap) {
  struct Candidate {
    size_t bank_idx;
    size_t bytes;
    double density;
  };
  std::vector<Candidate> candidates;
  std::map<int, int> uses;
  size_t budget = 0;
  for (const auto& plane : planes)
    budget += size_t(std::count(plane.hot->begin(), plane.hot->end(), uint8_t(1))) * granule;
  for (size_t bi = 0; bi < banks.size(); ++bi) {
    const auto& b = banks[bi];
    ++uses[b.pair.first];
    ++uses[b.pair.second];
    if (b.up >= 0) ++uses[b.up];
    *b.desired = 0;
    size_t bytes = 0;
    for (const auto& plane : planes)
      if (!plane.hot->empty() && bank_holds(b.pair, b.up, plane.weight)) bytes += plane.stride;
    if (bytes) {
      for (const auto score : b.order->scores) candidates.push_back({bi, bytes, double(score) / double(bytes)});
    }
  }
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const Candidate& a, const Candidate& b) { return a.density > b.density; });
  for (const auto& c : candidates) {
    if (c.bytes <= budget) {
      ++(*banks[c.bank_idx].desired);
      budget -= c.bytes;
    }
  }

  std::vector<size_t> changed(banks.size(), 0);
  for (size_t bi = 0; bi < banks.size(); ++bi) {
    const auto& b = banks[bi];
    if (uses[b.pair.first] != 1 || uses[b.pair.second] != 1 || (b.up >= 0 && uses[b.up] != 1)) continue;
    const int desired = int(*b.desired);
    auto cb = [&](int a, int b_slot) {
      if (on_swap) on_swap(bi, a, b_slot);
    };
    size_t ch = b.order->update(desired, b.order->scores.data(), cb, all);
    if (all && desired > 0) {
      // A multi-expert payload page straddling slot `desired - 1` shares its page score with the slots right after
      // `desired`. Pack the next highest-scoring experts into that boundary page so promote(Load) never evicts a
      // payload page backing slot `desired - 1` in favor of a later unsorted host page.
      size_t padded = size_t(desired);
      for (const auto& plane : planes) {
        if (plane.hot->empty() || plane.is_scale || !plane.stride || !bank_holds(b.pair, b.up, plane.weight)) continue;
        const size_t last_pg = (size_t(desired) * plane.stride - 1) / granule;
        const size_t pg_end_slots =
            std::min(b.order->id.size(), ((last_pg + 1) * granule + plane.stride - 1) / plane.stride);
        padded = std::max(padded, pg_end_slots);
      }
      if (padded > size_t(desired)) ch += b.order->update(int(padded), b.order->scores.data(), cb, true);
    }
    changed[bi] = ch;
  }
  return changed;
}

std::vector<MappedPageSwap> plan_load_page_swaps(const std::vector<MappedPlaneStateView>& planes,
                                                 const std::vector<MappedLoadBankView>& banks, size_t granule) {
  struct Page {
    double frequency;
    size_t order;
    size_t plane_idx;
    size_t page_idx;
  };
  std::vector<Page> device, host;
  size_t order = 0;
  for (size_t pi = 0; pi < planes.size(); ++pi) {
    const auto& plane = planes[pi];
    if (plane.hot->empty()) continue;
    std::vector<uint64_t> scores;
    for (const auto& b : banks) {
      if (!bank_holds(b.pair, b.up, plane.weight)) continue;
      scores.resize(b.order->id.size());
      for (size_t slot = 0; slot < scores.size(); ++slot) scores[slot] += b.order->scores[size_t(b.order->id[slot])];
    }
    for (size_t p = 0; p < plane.hot->size(); ++p) {
      const size_t start = p * granule, end = std::min(start + granule, scores.size() * plane.stride);
      double demand = 0.0;
      if (plane.is_scale) {
        // Unpriced (Load): a scale page packs many experts per granule; keep it on device whenever its hottest expert
        // clears the global payload cutoff so resident payloads remain whole across all planes.
        double peak = 0.0;
        for (size_t offset = start; offset < end;) {
          const size_t e = offset / plane.stride;
          peak = std::max(peak, double(scores[e]));
          offset = std::min(end, (e + 1) * plane.stride);
        }
        demand = peak * double(granule);
      } else {
        for (size_t offset = start; offset < end;) {
          const size_t e = offset / plane.stride;
          const size_t next = std::min(end, (e + 1) * plane.stride);
          demand += double(scores[e]) * double(next - offset);
          offset = next;
        }
      }
      ((*plane.hot)[p] ? device : host).push_back({demand, order++, pi, p});
    }
  }
  auto less = [](const Page& a, const Page& b) {
    return a.frequency != b.frequency ? a.frequency < b.frequency : a.order < b.order;
  };
  std::sort(device.begin(), device.end(), less);
  std::sort(host.rbegin(), host.rend(), less);
  // A tie retains the existing backing.
  size_t limit = 0;
  while (limit < std::min(device.size(), host.size()) && host[limit].frequency > device[limit].frequency) ++limit;
  std::vector<MappedPageSwap> swaps;
  swaps.reserve(limit);
  for (size_t k = 0; k < limit; ++k)
    swaps.push_back({device[k].plane_idx, device[k].page_idx, host[k].plane_idx, host[k].page_idx});
  return swaps;
}

PlannedMappedOpen plan_mapped_open(const MappedModelSpec& spec, int cap, bool target_only, size_t granule,
                                   bool host_reads_supported, const MappedProfileLoader& load_profile) {
  PlannedMappedOpen out;
  out.granule = granule;
  if (!granule) return out;
  out.split = plan_mapped_bank_split(spec, cap, target_only);

  std::set<int> allocated_weights;
  std::vector<int> attach_seq;

  auto process_visit = [&](size_t vi) {
    const auto& v = spec.visits[vi];
    if (v.n_experts <= 0 || v.gate < 0 || size_t(v.gate) >= out.split.hot.size()) return;
    const auto ws = visit_projections(v);
    for (int w : ws) {
      if (w < 0 || size_t(w) >= out.split.hot.size()) continue;
      if (!allocated_weights.insert(w).second) continue;
      const int hot = out.split.hot[size_t(w)];
      if (hot >= v.n_experts) continue;
      const auto wit = spec.weights.find(w);
      if (wit == spec.weights.end()) continue;
      for (const auto& ps : wit->second.planes) {
        if (!ps.bytes) continue;
        const size_t stride = ps.bytes / size_t(v.n_experts);
        const size_t lms =
            out.split.layer_max_stride[size_t(w)] ? out.split.layer_max_stride[size_t(w)] : stride;
        const auto pp = plan_mapped_plane(ps.bytes, size_t(v.n_experts), size_t(std::max(0, hot)), lms, granule);
        auto& pl = out.planes.emplace_back();
        pl.weight = w;
        pl.role = ps.role;
        pl.experts = size_t(v.n_experts);
        pl.stride = stride;
        pl.layer_max_stride = lms;
        pl.in_model_memory = pp.in_model_memory;
        if (!pp.in_model_memory) {
          pl.hot.assign(pp.total_pages, 0);
          std::fill_n(pl.hot.begin(), pp.device_pages, 1);
        }
      }
    }

    const int hot = out.split.hot[size_t(v.gate)];
    if (hot < v.n_experts) {
      auto [it, added] = out.banks.try_emplace({v.gate, v.down}, size_t(v.n_experts));
      auto& h = it->second;
      h.weights = {v.gate, v.down};
      h.up = v.up;
      h.planned = hot;
      if (added) {
        if (spec.profiles_enabled && !v.prior.empty()) h.prior = v.prior;
        attach_seq.push_back(int(vi));
      }
      for (int w : ws) {
        size_t payload_stride = 0;
        for (const auto& pl : out.planes) {
          if (pl.weight == w && pl.role == MappedPlaneRole::kPayload) payload_stride = pl.stride;
        }
        for (auto& pl : out.planes) {
          if (pl.weight == w && (pl.role == MappedPlaneRole::kBlockScales || pl.role == MappedPlaneRole::kExpertScales)) {
            pl.is_scale = true;
            pl.payload_stride = payload_stride;
          }
        }
      }
      size_t max_stride = 0;
      for (const auto& pl : out.planes)
        if (bank_holds(h.weights, h.up, pl.weight)) max_stride = std::max(max_stride, pl.stride);
      for (auto& pl : out.planes)
        if (bank_holds(h.weights, h.up, pl.weight)) pl.layer_max_stride = std::max(pl.layer_max_stride, max_stride);

      auto& pair = out.pairs.emplace_back();
      pair.weights = {v.gate, v.down};
      pair.up = v.up;
      pair.n_experts = v.n_experts;
      pair.hidden = v.hidden;
      pair.inter = v.inter;
      pair.top_k = v.top_k;
      pair.separate = v.separate;
      pair.is_draft = v.is_draft;
      if (!v.is_draft) {
        h.target_top_ks.push_back(std::max(1, v.top_k));
        h.top_k = v.top_k;
        out.has_target_bank = true;
      } else if (h.top_k == 0) {
        h.top_k = v.top_k;
      }
      ++h.visits;
    } else if (!v.is_draft) {
      out.has_target_bank = true;
    }
  };

  // Match bind.cpp Pass 1 (target) then Pass 2 (draft).
  for (size_t vi = 0; vi < spec.visits.size(); ++vi)
    if (!spec.visits[vi].is_draft) process_visit(vi);
  if (!target_only) {
    for (size_t vi = 0; vi < spec.visits.size(); ++vi)
      if (spec.visits[vi].is_draft) process_visit(vi);
  }

  if (const auto fit = spec.fingerprints.find(attach_seq); fit != spec.fingerprints.end())
    out.fingerprint = fit->second;

  // Match ExpertAddressSpace::load_profile() -> rank_experts(true) -> promote(Placement::Load).
  if (spec.profiles_enabled && !out.banks.empty()) {
    std::vector<ProfileLayer> layers;
    layers.reserve(out.banks.size());
    std::vector<MappedBankHeatRef> heat_refs;
    heat_refs.reserve(out.banks.size());
    for (auto& [weights, h] : out.banks) {
      layers.push_back({weights, std::vector<uint64_t>(h.order.id.size(), 0)});
      heat_refs.push_back({h.target_top_ks.empty(), &h.prior, &h.heat, &h.order.scores});
    }
    if (load_profile && !attach_seq.empty()) load_profile(out.fingerprint, &layers);
    const MappedHeatResult hr = resolve_mapped_heat(layers, heat_refs);
    out.has_prior = hr.has_prior;
    out.warm_start = hr.warm_start;
    if (out.warm_start) {
      std::vector<MappedPlaneStateView> plane_views;
      plane_views.reserve(out.planes.size());
      for (const auto& pl : out.planes) plane_views.push_back({pl.weight, pl.stride, pl.is_scale, &pl.hot});
      std::vector<MappedRankBankRef> rank_refs;
      rank_refs.reserve(out.banks.size());
      for (auto& [weights, h] : out.banks) rank_refs.push_back({weights, h.up, &h.order, &h.desired});
      plan_rank_experts(plane_views, rank_refs, granule, /*all=*/true);

      std::vector<MappedLoadBankView> load_refs;
      load_refs.reserve(out.banks.size());
      for (const auto& [weights, h] : out.banks) load_refs.push_back({weights, h.up, &h.order});
      const auto swaps = plan_load_page_swaps(plane_views, load_refs, granule);
      for (const auto& sw : swaps) {
        out.planes[sw.device_plane].hot[sw.device_page] = 0;
        out.planes[sw.host_plane].hot[sw.host_page] = 1;
      }
    }
  }

  // Match ExpertAddressSpace::start_hybrid() eligibility and host-read grant checks.
  if (spec.expert_hybrid > 0 && !out.pairs.empty()) {
    auto mat_desc = [&](int w) -> HybridMatDesc {
      const auto it = spec.weights.find(w);
      return it != spec.weights.end() ? it->second.hybrid : HybridMatDesc{};
    };
    auto grant_mat = [&](int w, bool* scale_copy) -> bool {
      *scale_copy = false;
      bool payload_ok = false, scales_ok = false;
      for (auto& pl : out.planes) {
        if (pl.weight != w) continue;
        if (pl.role != MappedPlaneRole::kPayload && pl.role != MappedPlaneRole::kBlockScales) continue;
        if (pl.in_model_memory) {
          if (pl.role != MappedPlaneRole::kBlockScales) continue;
          *scale_copy = true;
          scales_ok = true;
          continue;
        }
        bool granted = true;
        for (uint8_t h : pl.hot) {
          if (!h && !host_reads_supported) {
            granted = false;
            break;
          }
        }
        pl.host_reads = granted;
        if (pl.role == MappedPlaneRole::kBlockScales)
          scales_ok = granted;
        else
          payload_ok = granted;
      }
      return payload_ok && scales_ok;
    };
    for (auto& pair : out.pairs) {
      const HybridMatDesc g = mat_desc(pair.weights.first);
      const HybridMatDesc u = pair.separate ? mat_desc(pair.up) : g;
      const HybridMatDesc d = mat_desc(pair.weights.second);
      const HybridLayerEligibility elig = hybrid_layer_eligibility(
          pair.separate, pair.hidden, g, u, d, spec.nvfp4_vec, spec.nvfp4_q8, spec.expert_hybrid, spec.situ_exact);
      if (!elig.gate_up) continue;
      if (!grant_mat(pair.weights.first, &pair.gate_scale_copy) ||
          (pair.separate && !grant_mat(pair.up, &pair.up_scale_copy)))
        continue;
      pair.cpu_ok = true;
      out.any_hybrid = true;
      if (elig.down && grant_mat(pair.weights.second, &pair.down_scale_copy)) {
        pair.hybrid_down = true;
        out.any_hybrid_down = true;
      }
    }
  }

  return out;
}

flyx_cold_bytes_point price_mapped_open(const PlannedMappedOpen& plan, bool hybrid_active_1,
                                        const HybridPolicyLookup& hybrid_policy) {
  if (!plan.granule) return {};
  const size_t gran = plan.granule;

  auto mat_readable = [&](int w, bool scale_copy, size_t slot) -> bool {
    bool payload = false, scale = scale_copy;
    for (const auto& pl : plan.planes) {
      if (pl.weight != w) continue;
      if (pl.role != MappedPlaneRole::kPayload && pl.role != MappedPlaneRole::kBlockScales) continue;
      if (pl.role == MappedPlaneRole::kBlockScales && scale) continue;
      if (pl.hot.empty() || !pl.host_reads || pl.stride == 0) return false;
      const size_t first = slot * pl.stride / gran, last = ((slot + 1) * pl.stride - 1) / gran;
      for (size_t p = first; p <= last; ++p)
        if (pl.hot[p]) return false;
      (pl.role == MappedPlaneRole::kBlockScales ? scale : payload) = true;
    }
    return payload && scale;
  };

  auto slot_planes_host_bytes = [&](const std::vector<size_t>& pl_ids, size_t slot) -> double {
    double bytes = 0.0;
    for (size_t idx : pl_ids) {
      const auto& pl = plan.planes[idx];
      const size_t begin = slot * pl.stride, end = begin + pl.stride;
      for (size_t pg = begin / gran; pg < pl.hot.size() && pg * gran < end; ++pg)
        if (!pl.hot[pg]) bytes += double(std::min(end, (pg + 1) * gran) - std::max(begin, pg * gran));
    }
    return bytes;
  };

  std::array<double, 4> sums{};
  std::vector<double> share;
  std::vector<size_t> gu_planes, dn_planes;
  std::vector<uint8_t> gu_ok, dn_ok;

  for (const auto& p : plan.pairs) {
    if (p.is_draft) continue;
    const auto bit = plan.banks.find(p.weights);
    if (bit == plan.banks.end()) continue;
    const auto& bank = bit->second;
    const size_t e = bank.order.id.size();
    if (e == 0) continue;

    double total_score = 0.0;
    for (uint64_t s : bank.order.scores) total_score += double(s);
    share.resize(e);
    for (size_t slot = 0; slot < e; ++slot) {
      const size_t id = size_t(bank.order.id[slot]);
      share[slot] = total_score > 0.0 ? double(bank.order.scores[id]) / total_score : 1.0 / double(e);
    }

    gu_planes.clear();
    dn_planes.clear();
    for (size_t idx = 0; idx < plan.planes.size(); ++idx) {
      const auto& pl = plan.planes[idx];
      if (pl.hot.empty() || pl.stride == 0 || !bank_holds(p.weights, p.up, pl.weight)) continue;
      if (pl.weight == p.weights.second)
        dn_planes.push_back(idx);
      else
        gu_planes.push_back(idx);
    }

    bool layer_pays = false;
    bool layer_whole = false;
    gu_ok.assign(e, 0);
    dn_ok.assign(e, 0);
    if (hybrid_active_1 && p.cpu_ok && p.top_k <= kMappedHybridPublishPairs) {
      double host_route_share = 0.0;
      for (size_t s = 0; s < e; ++s) {
        if (mat_readable(p.weights.first, p.gate_scale_copy, s) &&
            (!p.separate || mat_readable(p.up, p.up_scale_copy, s))) {
          gu_ok[s] = 1;
          host_route_share += share[s];
          if (p.hybrid_down && mat_readable(p.weights.second, p.down_scale_copy, s)) dn_ok[s] = 1;
        }
      }
      PlannedHybridPolicy pol = hybrid_policy ? hybrid_policy(p, bank, host_route_share) : PlannedHybridPolicy{};
      if (pol.eligible) {
        const bool whole_mode = p.hybrid_down && pol.whole_mode;
        int eligible_slots = 0;
        for (size_t s = 0; s < e; ++s)
          if (whole_mode ? dn_ok[s] : gu_ok[s]) ++eligible_slots;
        const int pairs_1 = std::min(std::max(1, p.top_k), p.n_experts);
        const int min_n = std::max(1, pairs_1 - (int(e) - eligible_slots));
        const int max_n = std::min(pairs_1, eligible_slots);
        if (min_n <= max_n) {
          for (int c = min_n; c <= max_n; ++c) {
            if (hybrid_take(c, pol.take_1) > 0 && ((c * pol.share_1 + 128) >> 8) > 0) {
              layer_pays = true;
              break;
            }
          }
        }
        layer_whole = layer_pays && whole_mode;
      }
    }

    const double top_k = double(std::max(1, p.top_k));
    for (size_t s = 0; s < e; ++s) {
      const double gu_b = slot_planes_host_bytes(gu_planes, s);
      const double dn_b = slot_planes_host_bytes(dn_planes, s);
      if (gu_b == 0.0 && dn_b == 0.0) continue;
      const double w = top_k * share[s];
      if (!layer_pays || !gu_ok[s]) {
        sums[0] += w * (gu_b + dn_b);
      } else if (layer_whole) {
        if (dn_ok[s])
          sums[3] += w * (gu_b + dn_b);
        else
          sums[0] += w * (gu_b + dn_b);
      } else {
        sums[1] += w * gu_b;
        sums[2] += w * dn_b;
      }
    }
  }

  return {sums[0] + sums[1] + sums[2] + sums[3], sums[0], sums[1], sums[2], sums[3]};
}

}  // namespace flyx::cuda
