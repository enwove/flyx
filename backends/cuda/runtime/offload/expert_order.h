// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "core/interfaces/atomic_file.h"
#include "flyx/backend_abi.h"

namespace flyx::cuda {

struct ExpertProfileLayer {
  std::span<const uint64_t> scores;
  size_t bytes_per_expert;
  size_t resident;
};

inline std::vector<size_t> rank_profile_residency(std::span<const ExpertProfileLayer> layers, size_t budget,
                                                  bool exact_layer_counts) {
  std::vector<size_t> resident(layers.size());
  if (exact_layer_counts) {
    std::transform(layers.begin(), layers.end(), resident.begin(), [](const auto& layer) { return layer.resident; });
    return resident;
  }

  struct Candidate {
    size_t layer;
    size_t bytes;
    double density;
  };
  std::vector<Candidate> candidates;
  for (size_t i = 0; i < layers.size(); ++i) {
    const auto& layer = layers[i];
    if (layer.bytes_per_expert)
      for (const auto score : layer.scores)
        candidates.push_back({i, layer.bytes_per_expert, double(score) / layer.bytes_per_expert});
  }
  std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) { return a.density > b.density; });
  for (const auto& candidate : candidates) {
    if (candidate.bytes > budget) continue;
    ++resident[candidate.layer];
    budget -= candidate.bytes;
  }
  return resident;
}

template <typename Placements, typename Clear, typename Publish>
void clear_calibration_routes(Placements& placements, Clear clear, Publish publish) {
  for (auto& [_, p] : placements) clear(p);
  publish();
}

// The share of a layer's rows with at least one of their `top_k` routes on a host expert, each route on one as often as
// `host_routes` of `routes`: what gathering a round's host experts pays for (ExpertAddressSpace::select_gather).
inline double host_row_share(double routes, double host_routes, int top_k) {
  if (routes <= 0 || top_k <= 0) return 0;
  return 1 - std::pow(1 - std::clamp(host_routes / routes, 0.0, 1.0), top_k);
}
// A layer's multirow rounds gather its host experts from this share of its rows with one.
constexpr double kGatherRowShare = 0.2;

// Whether a visit of `top_k` routes is expected to select at least one of a layer's `cold` host experts out of
// `experts`, routing uniform (top_k * cold / experts >= 1).  Below it the plan concentrates the misses in fewer layers
// (plan_offload); from it a layer keeps prompt staging slots and its multirow rounds start out gathering
// (ExpertAddressSpace::attach).  One rule, so the slots the plan sizes are the ones the binding takes.
inline bool expects_cold_route(int64_t experts, int64_t cold, int64_t top_k) { return cold * top_k >= experts; }
// The prompt rows from which a pass routes, on average, at least once to each of `experts`: ceil(experts / top_k),
// the least pass that stages a layer's cold experts unless option expert_prefill_min (or the GPU's table) says.
inline int rows_per_expert_route(int experts, int top_k) { return 1 + (experts - 1) / top_k; }

// How much of a request's decode its prompt's routing explains beside the prior (the load's decode profile and the
// decode counted since): the weight lambda in [0, 1] of the mixture lambda * prompt + (1 - lambda) * prior that makes
// the decode's routes `decode` most likely, sum_e decode_e log(lambda prompt_e + (1 - lambda) prior_e), `prompt` and
// `prior` each a distribution over one layer's experts (several layers pooled: the spans concatenated).  The
// likelihood is concave in lambda, so its maximum, where EM's steps lambda <- sum_e decode_e lambda prompt_e /
// (lambda prompt_e + (1 - lambda) prior_e) / sum_e decode_e converge, is where its derivative
// sum_e decode_e (prompt_e - prior_e) / (lambda prompt_e + (1 - lambda) prior_e) changes sign: found by bisection,
// which reaches an end of [0, 1] exactly where EM only creeps towards it.  An expert both give 0 says nothing of lambda
// and is left out.  -1: no route left to fit.
inline double fit_mixture(std::span<const double> prompt, std::span<const double> prior,
                          std::span<const uint32_t> decode) {
  const size_t n = std::min({prompt.size(), prior.size(), decode.size()});
  bool any = false;
  for (size_t e = 0; e < n && !any; ++e) any = decode[e] && (prompt[e] > 0 || prior[e] > 0);
  if (!any) return -1;
  auto slope = [&](double lambda) {  // the derivative's sign: positive where a larger lambda explains the decode better
    double s = 0;
    for (size_t e = 0; e < n; ++e) {
      if (!decode[e] || (prompt[e] <= 0 && prior[e] <= 0)) continue;
      const double mix = lambda * prompt[e] + (1 - lambda) * prior[e];
      if (mix <= 0) return prompt[e] > 0 ? HUGE_VAL : -HUGE_VAL;  // at an end where this expert's share is 0
      s += decode[e] * (prompt[e] - prior[e]) / mix;
    }
    return s;
  };
  if (slope(0) <= 0) return 0;
  if (slope(1) >= 0) return 1;
  double lo = 0, hi = 1;
  for (int i = 0; i < 60; ++i) {  // [0, 1] halved down to the double's resolution near the answer
    const double mid = 0.5 * (lo + hi);
    (slope(mid) > 0 ? lo : hi) = mid;
  }
  return 0.5 * (lo + hi);
}

// The prompt's weight to rank experts by at a prompt's end, learned from the requests whose decode it was fitted on
// (fit_mixture), by the prompt's rows to the nearest power of two, as kinds of requests may differ with length (on
// the D1 prompts they did not: 0.33 to 0.41 from 3.8K to 512K tokens; the ranking this replaces weighed the prompt's
// counts against a fixed prior, so a long prompt's weight grew towards 1: Inkling-2 at 71 of 128 experts gained 4.5
// points of hits at 3K and lost 15 at 512K).  Each fit halves the weight of those before it, as the placement's other
// decaying observations do.  An octave none was fitted in takes its nearest neighbour's (the shorter on a tie), and
// `unknown` before any fit.
struct PromptMixture {
  static constexpr int kOctaves = 40;
  double lambda[kOctaves] = {};
  bool fitted[kOctaves] = {};
  static int octave(double rows) {
    return rows < 1 ? 0 : std::min(kOctaves - 1, int(std::lround(std::log2(rows))));
  }
  void learn(double rows, double fit) {
    if (fit < 0) return;
    const int o = octave(rows);
    lambda[o] = fitted[o] ? 0.5 * lambda[o] + 0.5 * fit : fit;
    fitted[o] = true;
  }
  double at(double rows, double unknown) const {
    const int o = octave(rows);
    for (int d = 0; d < kOctaves; ++d) {
      if (o - d >= 0 && fitted[o - d]) return lambda[o - d];
      if (o + d < kOctaves && fitted[o + d]) return lambda[o + d];
    }
    return unknown;
  }
};

// What a machine's (or a session's) requests taught the placement, kept between loads (ExpertAddressSpace's file
// beside the decode profile): the prompt's weight by prompt length (PromptMixture) and the decode rows a request has
// had (decaying; negative: none yet).  Text, one value a line.
struct LearnedPlacement {
  PromptMixture mixture;
  double rows = -1;
};
inline std::string encode_learned(const LearnedPlacement& l) {
  std::string out = "flyx-expert-learned 1\n";
  char line[64];
  std::snprintf(line, sizeof(line), "rows %.17g\n", l.rows);
  out += line;
  for (int o = 0; o < PromptMixture::kOctaves; ++o)
    if (l.mixture.fitted[o]) {
      std::snprintf(line, sizeof(line), "octave %d %.17g\n", o, l.mixture.lambda[o]);
      out += line;
    }
  return out;
}
constexpr size_t kMaxLearnedBytes = 4096;

inline double max_learned_rows(int max_ctx = INT_MAX) {
  return double(std::max(0, max_ctx)) * double(FLYX_MAX_WIDE_ROWS);
}

// False (and *l untouched) for anything but encode_learned's text: another version, a value out of range.
// `rows` must be either -1 (no reply measured yet) or in [0, max_rows].
inline bool decode_learned(const std::string& text, LearnedPlacement* l, double max_rows = max_learned_rows()) {
  if (!std::isfinite(max_rows) || max_rows < 0) return false;
  std::istringstream in(text);
  std::string word;
  int version = 0;
  if (!(in >> word >> version) || word != "flyx-expert-learned" || version != 1) return false;
  LearnedPlacement got;
  while (in >> word) {
    if (word == "rows") {
      if (!(in >> got.rows) || !std::isfinite(got.rows)) return false;
      if (got.rows != -1.0 && !(got.rows >= 0.0 && got.rows <= max_rows)) return false;
    } else if (word == "octave") {
      int o = -1;
      double lambda = -1;
      if (!(in >> o >> lambda) || o < 0 || o >= PromptMixture::kOctaves || !(lambda >= 0 && lambda <= 1)) return false;
      got.mixture.lambda[o] = lambda;
      got.mixture.fitted[o] = true;
    } else {
      return false;
    }
  }
  *l = got;
  return true;
}

// Reads and decodes a learned-*.txt file, refusing files larger than kMaxLearnedBytes without buffering the tail.
inline bool load_learned_file(const std::filesystem::path& path, LearnedPlacement* l,
                              double max_rows = max_learned_rows()) {
  const auto text = interfaces::read_small_file(path, kMaxLearnedBytes);
  return text && decode_learned(*text, l, max_rows);
}

// Expected decode rows a prompt's placement serves.  `decode_limit` (< 0 when the request named no limit below
// max_ctx) and `context_room` (max_ctx - position, < 0 when unknown) are hard upper bounds in tokens (scaled by
// planned_rows for speculative verification rows per token); `replies` (< 0 before any reply was measured) falls back
// to `decode_limit` when named else `prompt_rows`, still capped by `context_room`.
inline double expected_decode_rows(double replies, double prompt_rows, int decode_limit, int context_room,
                                   int planned_rows) {
  const double rows_per_tok = double(std::max(1, planned_rows));
  const double limit_cap = decode_limit >= 0 ? double(decode_limit) * rows_per_tok : HUGE_VAL;
  const double ctx_cap = context_room >= 0 ? double(context_room) * rows_per_tok : HUGE_VAL;
  if (replies >= 0) return std::min({replies, limit_cap, ctx_cap});
  const double base = decode_limit >= 0 ? double(decode_limit) : std::max(0.0, prompt_rows);
  return std::min(base, ctx_cap);
}

// How many of a placement's moves pay, taken in the order of their gain: move i saves gain_ms[i] ms a decode row over
// the `rows` rows it is expected to serve and costs cost_ms (each move measured alike), so it goes ahead while
// gain_ms[i] * rows >= cost_ms.  Gains must not increase.
inline size_t moves_that_pay(std::span<const double> gain_ms, double rows, double cost_ms) {
  size_t i = 0;
  while (i < gain_ms.size() && gain_ms[i] > 0 && gain_ms[i] * rows >= cost_ms) ++i;
  return i;
}

// The routes past the first k of a layer's experts ranked by `scores` (most first) that `rows` rows take, for k = 0 ..
// e (tail[e] = 0): each expert taken by a row as often as top_k times its share of the scores (no score yet: an even
// share), the rows independent.  ExpertAddressSpace::cold_routes, the CPU path's and the estimate's.
inline std::vector<double> route_tail(std::vector<uint64_t> scores, int top_k, int rows) {
  std::sort(scores.begin(), scores.end(), std::greater<>());
  const size_t e = scores.size();
  double total = 0;
  for (const uint64_t v : scores) total += double(v);
  std::vector<double> tail(e + 1, 0.0);
  for (size_t k = e; k-- > 0;) {
    const double share = total > 0 ? double(scores[k]) / total : 1.0 / double(e);
    const double taken = std::min(1.0, double(top_k) * share);
    tail[k] = tail[k + 1] + (rows == 1 ? taken : 1.0 - std::pow(1.0 - taken, double(rows)));
  }
  return tail;
}

struct ExpertOrder {
  explicit ExpertOrder(size_t n) : slot(n), id(n), scores(n), counts(n) {
    std::iota(slot.begin(), slot.end(), 0);
    id = slot;
  }
  std::vector<int> slot, id;
  std::vector<uint64_t> scores;
  std::vector<uint32_t> counts;

  void observe() {
    for (size_t i = 0; i < scores.size(); ++i) scores[i] = scores[i] / 2 + counts[i];
  }

  // Swaps are between whole sessions. Prefer the existing resident on ties and use logical ID to break other ties.
  template <class Exchange>
  size_t update(int hot, const uint64_t* score, Exchange exchange, bool all = false) {
    size_t swaps = 0;
    for (size_t limit = all ? id.size() : (id.size() + 7) / 8; swaps < limit; ++swaps) {
      auto less = [&](int a, int b) { return score[a] != score[b] ? score[a] < score[b] : a > b; };
      auto victim = std::min_element(id.begin(), id.begin() + hot, less);
      auto incoming = std::max_element(id.begin() + hot, id.end(), less);
      if (victim == id.begin() + hot || incoming == id.end() || score[*incoming] <= score[*victim]) break;
      exchange(slot[*victim], slot[*incoming]);
      std::swap(slot[*victim], slot[*incoming]);
      std::iter_swap(victim, incoming);
    }
    return swaps;
  }

  // Swaps by the slots' host shares (by physical slot: the part of an expert's bytes there that is host memory)
  // in place of their order: an expert in a slot of a larger share changes places with a lower scoring one in a slot
  // of a smaller share, the swap taking the most off sum_e score_e share_e first, (score_e - score_f) (share_e -
  // share_f), while that is at least min_gain.  Slots keep their shares; experts move (each swap one exchange(slot
  // of the lower scoring expert, slot of the higher)).  Each step compares the best and worst expert of every two
  // distinct shares, which are few (wholly device, wholly host, and the slots a page boundary or a plane's split cuts).
  template <class Exchange>
  size_t exchange_by_share(std::span<const double> share, const uint64_t* score, Exchange exchange,
                           double min_gain = 0) {
    std::vector<double> tiers(share.begin(), share.end());
    std::sort(tiers.begin(), tiers.end());
    tiers.erase(std::unique(tiers.begin(), tiers.end()), tiers.end());
    auto less = [&](int a, int b) { return score[a] != score[b] ? score[a] < score[b] : a > b; };
    std::vector<int> best(tiers.size()), worst(tiers.size());
    size_t swaps = 0;
    for (;; ++swaps) {
      std::fill(best.begin(), best.end(), -1);
      std::fill(worst.begin(), worst.end(), -1);
      for (int e = 0; e < int(id.size()); ++e) {
        const size_t t = size_t(std::lower_bound(tiers.begin(), tiers.end(), share[size_t(slot[size_t(e)])]) -
                                tiers.begin());
        if (best[t] < 0 || less(best[t], e)) best[t] = e;
        if (worst[t] < 0 || less(e, worst[t])) worst[t] = e;
      }
      int in = -1, out = -1;  // in: the higher scoring expert, in the slot of the larger share
      double gain = 0;
      for (size_t lo = 0; lo < tiers.size(); ++lo)
        for (size_t hi = lo + 1; hi < tiers.size(); ++hi) {
          const int e = best[hi], f = worst[lo];
          if (e < 0 || f < 0 || score[e] <= score[f]) continue;
          const double g = double(score[e] - score[f]) * (tiers[hi] - tiers[lo]);
          if (g > gain) gain = g, in = e, out = f;
        }
      if (in < 0 || gain < min_gain) break;
      exchange(slot[size_t(out)], slot[size_t(in)]);
      std::swap(id[size_t(slot[size_t(out)])], id[size_t(slot[size_t(in)])]);
      std::swap(slot[size_t(out)], slot[size_t(in)]);
    }
    return swaps;
  }
};

// Per-expert router hit counters scoped strictly to the current (D, T) residency unit.
// Resets accumulated unit counts (and baselines any un-zeroed live counters if supplied) whenever
// the layer's logical resident expert set changes, so counts from earlier residencies never leak
// into the new (D, T) unit or get reclassified by current residency.
struct RouterHitUnitTracker {
  explicit RouterHitUnitTracker(size_t n = 0)
      : unit_hits(n, 0), baseline_live(n, 0), last_logical_resident(n, 0) {}

  std::vector<uint64_t> unit_hits;
  std::vector<uint64_t> baseline_live;
  std::vector<uint8_t> last_logical_resident;
  bool residency_initialized = false;
  uint64_t unit_epoch = 0;

  void record_drained(size_t expert, uint64_t drained_total) {
    if (expert >= unit_hits.size()) return;
    const uint64_t base = baseline_live[expert];
    const uint64_t delta = drained_total > base ? drained_total - base : 0;
    unit_hits[expert] += delta;
    baseline_live[expert] = 0;
  }

  bool needs_residency_reset(const std::vector<uint8_t>& logical_resident) const {
    return logical_resident.size() != unit_hits.size() ||
           (residency_initialized && logical_resident != last_logical_resident);
  }

  bool on_residency_published(const std::vector<uint8_t>& logical_resident,
                              const std::vector<uint64_t>* live_total = nullptr) {
    if (logical_resident.size() != unit_hits.size()) {
      unit_hits.assign(logical_resident.size(), 0);
      baseline_live.assign(logical_resident.size(), 0);
      if (live_total && live_total->size() == baseline_live.size()) baseline_live = *live_total;
      last_logical_resident = logical_resident;
      residency_initialized = true;
      ++unit_epoch;
      return true;
    }
    if (!residency_initialized) {
      last_logical_resident = logical_resident;
      residency_initialized = true;
      return false;
    }
    if (logical_resident == last_logical_resident) return false;
    last_logical_resident = logical_resident;
    std::fill(unit_hits.begin(), unit_hits.end(), 0);
    if (live_total && live_total->size() == baseline_live.size()) {
      baseline_live = *live_total;
    } else {
      std::fill(baseline_live.begin(), baseline_live.end(), 0);
    }
    ++unit_epoch;
    return true;
  }

  template <class IsSlotResident>
  int summarize(const std::vector<int>& slot_of_expert, const uint32_t* live_a, const uint32_t* live_b,
                IsSlotResident&& is_slot_resident, uint64_t* out_distinct, uint64_t* out_rows,
                uint64_t* per_expert, int32_t n_per_expert) const {
    const int n = int(unit_hits.size());
    if (int(slot_of_expert.size()) != n) return -1;
    uint64_t distinct = 0, cold_rows = 0;
    for (int e = 0; e < n; ++e) {
      const uint64_t raw_live = (live_a ? uint64_t(live_a[size_t(e)]) : 0) +
                                (live_b ? uint64_t(live_b[size_t(e)]) : 0);
      const uint64_t base = baseline_live[size_t(e)];
      const uint64_t live_delta = raw_live > base ? raw_live - base : 0;
      const uint64_t hits_e = unit_hits[size_t(e)] + live_delta;
      if (per_expert && e < n_per_expert) per_expert[e] = hits_e;
      const int slot = slot_of_expert[size_t(e)];
      if (slot >= 0 && slot < n && !is_slot_resident(size_t(slot)) && hits_e > 0) {
        ++distinct;
        cold_rows += hits_e;
      }
    }
    if (out_distinct) *out_distinct = distinct;
    if (out_rows) *out_rows = cold_rows;
    return 0;
  }
};

}  // namespace flyx::cuda
