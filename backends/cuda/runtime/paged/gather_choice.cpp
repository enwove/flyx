// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which layers' rounds copy their cold experts to the device before they run them (a gather), and for how many rows:
// each layer priced by the rates the probe measured for its layout (gather_probe.cpp) and by the routes its experts
// take; and the scratch a sequence reserves for it.
#include "backends/cuda/regions/paged_gather.h"
#include "backends/cuda/runtime/paged/gather_reserve.h"
#include "backends/cuda/runtime/paged/paged_weights_state.h"
#include "backends/cuda/runtime/working_set.h"
#include "core/interfaces/op_sizing.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <vector>

namespace flyx::cuda::paged {

bool layer_separate(const flyx_bmodel* m, const ExpertLayer& el) {
  return !el.moe_blocks.empty() && std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]).separate_gate_up;
}

namespace {

// The rows of gather scratch a layer of either class would read for `pairs` pairs, and the bytes the sequences
// reserve for them (take_round_rows: paged_gather_bytes): a layer whose copies do not fit there is
// refused by the flags as by the round, never enabled to run direct.
bool separate_gather_fits(const flyx_bmodel* m, const PagedGatherLayer& l, int pairs) {
  const size_t avail = paged_gather_bytes(m, pairs);
  const bool fuse = m && m->opt.fusion && moe_act_base(l.act);
  return avail > 0 && paged_layer_gather_bytes(l, pairs, fuse) <= avail;
}

class GatherChoice {
 public:
  GatherChoice(flyx_bmodel* m, PagedWeightsState& st) : m_(m), st_(st), layers_(st.expert_layers.size()) {}

  // Sets every layer's flags; whether one changed.
  bool publish() {
    read_routes();
    for (size_t i = 0; i < layers_.size(); ++i) choose(i);
    settle_multi();
    st_.gather_flags_published = true;
    bool changed = false;
    for (size_t i = 0; i < layers_.size(); ++i) changed |= set_flags(i);
    return changed;
  }

  void report() const {
    for (const bool separate : {false, true}) {
      const Seen& seen = seen_[separate];
      if (!seen.layers) continue;
      const PagedGatherRates& rates = rates_of(separate);
      std::fprintf(stderr,
                   "flyx-cuda: paged gather flags (class=%s): r1 %d/%d layers, multi %d/%d (probe save r1=%.1f "
                   "multi=%.1f us/cold, ovh r1=%.1f multi=%.1f us)%s%s\n",
                   separate ? "separate" : "gate|up", seen.r1, seen.layers, seen.multi, seen.layers,
                   rates.r1_save * 1e3, rates.multi_save * 1e3, rates.r1_overhead * 1e3, rates.multi_overhead * 1e3,
                   seen.refusal ? "; not: " : "", seen.refusal ? seen.refusal : "");
    }
  }

 private:
  struct Choice {
    bool r1 = false, multi = false;  // gather in rounds of one row, of several
  };
  // What was found of one layout's layers, for the report: those that could gather, those that do, and why others do
  // not (the last reason seen).
  struct Seen {
    int layers = 0, r1 = 0, multi = 0;
    const char* refusal = nullptr;  // a static string
  };

  const PagedGatherRates& rates_of(bool separate) const { return separate ? st_.sep_gather : st_.fused_gather; }

  // The route counters in host memory: those read_paged_router_hits or the expert cache's seeding fetched, else one
  // fetch here; none where no rate saves anything.
  void read_routes() {
    const auto saves = [](const PagedGatherRates& r) { return r.r1_save > 0.0 || r.multi_save > 0.0; };
    routes_read_ = !st_.from_test && (saves(st_.fused_gather) || saves(st_.sep_gather)) &&
                   (st_.hist_cached_for_gather || fetch_route_histograms(st_));
    st_.hist_cached_for_gather = false;
  }

  // The share of a layer's routes each expert takes: by its rounds' counters, before any by a prompt's, before those by
  // the routing prior, else all alike.
  std::vector<double> route_shares(size_t i) const {
    const ExpertLayer& el = st_.expert_layers[i];
    const size_t n = size_t(el.n_experts);
    if (const uint32_t* counts = routes_read_ ? st_.route_counts(i) : nullptr) {
      for (const uint32_t* half : {counts + n, counts}) {
        double sum = 0.0;
        for (size_t e = 0; e < n; ++e) sum += double(half[e]);
        if (!(sum > 0.0)) continue;
        std::vector<double> share(n);
        for (size_t e = 0; e < n; ++e) share[e] = double(half[e]) / sum;
        return share;
      }
    }
    return el.prior_scores.size() == n ? el.prior_scores : std::vector<double>(n, 1.0 / double(n));
  }

  void choose(size_t i) {
    const ExpertLayer& el = st_.expert_layers[i];
    const int top_k = std::max(el.top_k, 1);
    most_top_k_ = std::max(most_top_k_, top_k);
    most_experts_ = std::max(most_experts_, el.n_experts);
    visits_ += el.moe_blocks.size();
    const bool separate = layer_separate(m_, el);
    Seen& seen = seen_[separate];
    seen.layers += !el.moe_blocks.empty();
    // (a cached layer's rounds bring their cold experts into its slots: nothing is left to gather)
    const bool cached = i < st_.expert_cache.layers.size() && st_.expert_cache.layers[i].live;
    if (cached || el.resident_experts >= el.n_experts || el.biased) return;

    const PagedGatherRates& rates = rates_of(separate);
    const int rows = std::max(rates.multi_rows, 2);
    Choice fits{true, true};
    if (separate) fits = separate_fits(el, rows * top_k, top_k, &seen.refusal);
    if (!fits.r1 && !fits.multi) return;
    if (!(rates.r1_save > 0.0) && !(rates.multi_save > 0.0)) {
      if (!seen.refusal)
        seen.refusal = !rates.probed ? "not probed" : rates.refusal ? rates.refusal : "no measured saving";
      return;
    }

    const std::vector<double> share = route_shares(i);
    double cold_share = 0.0, cold_experts = 0.0;  // of a row's routes; those a round of `rows` rows touches
    for (size_t e = 0; e < share.size() && e < el.last_resident.size(); ++e) {
      if (el.last_resident[e]) continue;
      cold_share += share[e];
      cold_experts += interfaces::op_sizing::expert_touch(share[e], 1, top_k, rows);
    }
    const double saved_ms = cold_experts * rates.multi_save - rates.multi_overhead;
    Choice& c = layers_[i];
    c.r1 = fits.r1 && rates.r1_save > 0.0 && double(top_k) * cold_share * rates.r1_save >= rates.r1_overhead;
    c.multi = fits.multi && rates.multi_save > 0.0 && saved_ms >= 0.0;
    if (c.multi) {
      multi_saved_ms_ += saved_ms * double(std::max<size_t>(1, el.moe_blocks.size()));
      multi_rows_ = std::max(multi_rows_, rows);
    }
    if (!c.r1 && !c.multi && !seen.refusal) seen.refusal = "expected cold routes below the measured overhead";
  }

  // A separately stored layer gathers through paged_gather.h: the layer's own shape, and copies of all three
  // projections within the scratch the sequences reserve (the round checks both again and runs direct when either
  // fails, so a layer failing them here is never enabled and never priced as gathering).
  Choice separate_fits(const ExpertLayer& el, int multi_pairs, int r1_pairs, const char** refusal) const {
    const PagedGatherLayer l = paged_gather_layer(std::get<MoeBlock>(m_->blocks[size_t(el.moe_blocks.front())]));
    if (const char* why = paged_gather_shape_refusal(l, &m_->opt.kernels)) {
      *refusal = why;
      return {};
    }
    const Choice fits{separate_gather_fits(m_, l, r1_pairs), separate_gather_fits(m_, l, multi_pairs)};
    if (!fits.r1 || !fits.multi) *refusal = "copies past the reserved gather scratch";
    return fits;
  }

  // A gather of several rows takes scratch from every session, beside the resident experts or of the memory left.  Its
  // rows are cut to that memory once, before a session allocates (moe.cpp copies what fits and reads the rest in
  // place), and it is on only where what it saves a round exceeds a careful price of the experts its scratch displaces.
  void settle_multi() {
    const int planned = std::min(FLYX_MAX_ROWS, std::max(1, m_->round_rows));
    if (most_top_k_ > 0 && st_.multi_gather_max_rows == 0) st_.multi_gather_max_rows = rows_with_room(planned);
    const int rows = st_.multi_gather_max_rows >= 2 ? std::min(planned, st_.multi_gather_max_rows) : 0;
    const size_t scratch = most_top_k_ > 0 && rows >= 2 ? paged_gather_bytes(m_, rows * most_top_k_) : 0;
    bool keep = rows >= 2;
    if (multi_saved_ms_ > 0.0 && scratch > 0 && most_experts_ > 0) {
      const double link_ms_per_byte = 1.0 / (60.0 * 1e6);
      const double visits = double(std::max(visits_, layers_.size())) / double(layers_.size());
      const double displaced_ms = 0.25 * (double(scratch) * link_ms_per_byte) *
                                  (double(multi_rows_ * most_top_k_) / double(most_experts_)) * visits;
      keep = multi_saved_ms_ >= displaced_ms;
    }
    if (!keep)
      for (Choice& c : layers_) c.multi = false;
  }

  // The rows whose scratch takes a third of the memory left at most, -1: not even two.
  int rows_with_room(int planned) const {
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return planned;
    const uint64_t reserve = wddm_budget_reserve(free, device_reserve_floor());
    const size_t most = (free > reserve ? size_t(free - reserve) : 0) / 3;
    int rows = planned;
    while (rows >= 2 && paged_gather_bytes(m_, rows * most_top_k_) > most)
      rows = rows > 8 ? 8 : rows > 4 ? 4 : rows > 2 ? 2 : 0;
    return rows >= 2 ? rows : -1;
  }

  bool set_flags(size_t i) {
    const ExpertLayer& el = st_.expert_layers[i];
    const Choice& c = layers_[i];
    Seen& seen = seen_[layer_separate(m_, el)];
    seen.r1 += c.r1;
    seen.multi += c.multi;
    bool changed = false;
    for (const int block : el.moe_blocks) {
      auto& moe = std::get<MoeBlock>(m_->blocks[size_t(block)]);
      changed |= moe.paged_gather_r1 != c.r1 || moe.paged_gather_multi != c.multi;
      moe.paged_gather_r1 = c.r1;
      moe.paged_gather_multi = c.multi;
    }
    return changed;
  }

  flyx_bmodel* const m_;
  PagedWeightsState& st_;
  std::vector<Choice> layers_;
  Seen seen_[2];  // gate|up in one, stored apart
  bool routes_read_ = false;
  int most_top_k_ = 0, most_experts_ = 0;
  size_t visits_ = 0;
  double multi_saved_ms_ = 0.0;  // a round's, over the layers that gather several rows
  int multi_rows_ = 2;
};

}  // namespace

void update_paged_gather_flags(flyx_bmodel* m, PagedWeightsState& st, bool* any_ptr_changed) {
  if (!m || st.expert_layers.empty()) return;
  GatherChoice choice(m, st);
  if (!choice.publish()) return;
  if (any_ptr_changed) *any_ptr_changed = true;
  // Each round graph keeps its count until it is counted again, by a session's next capture of it (plan_counted) or
  // by the next seq_size, so the graphs' room comes to hold the gather nodes and forks now on.  No graph_mu here:
  // this publish holds prefill_mu, and seq_size's count takes prefill_mu under graph_mu.
  m->gather_flips.fetch_add(1, std::memory_order_release);
  if (m->verbose) choice.report();
}

namespace {

// One separately stored layer's gather reserve, by its own eligibility and the separate class's measured rates
// (gather_reserve.h).  Neither the moe's enabled flags (false until the first decode publish enables them, after a
// first session's sequence is built) nor its paged_all_resident (the prefill plan's, at that build) decides here:
// both are phase=1 / decode facts the build cannot read yet, and update_paged_gather_flags prices the layer again
// for the decode plan when it publishes.  The structural checks are the round's own (moe.cpp sep_gather, via
// paged_gather_shape_refusal) and update's fits (separate_gather_fits against the sequences' scratch).
int reserve_separate_gather_rows_for(const flyx_bmodel* m, const PagedWeightsState& st, const ExpertLayer& el,
                                     int planned_rows) {
  if (el.moe_blocks.empty() || el.biased || el.top_k <= 0 || !layer_separate(m, el)) return 0;
  if (st.from_test || !m->opt.expert_overlap || !m->opt.expert_gather) return 0;
  const MoeBlock& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
  if (moe.paged_groups.empty()) return 0;
  const PagedGatherLayer sl = paged_gather_layer(moe);
  if (paged_gather_shape_refusal(sl, &m->opt.kernels)) return 0;
  const int K = std::max(el.top_k, 1);
  if (!separate_gather_fits(m, sl, K)) return 0;
  const bool measured = st.sep_gather.probed;
  const int multi_candidate = std::min(planned_rows, std::max(st.sep_gather.multi_rows, 2));
  const bool fits_multi =
      measured && st.sep_gather.multi_save > 0.0 && separate_gather_fits(m, sl, multi_candidate * K);
  return separate_gather_reserve_rows(/*eligible=*/true, measured, st.sep_gather.r1_save > 0.0,
                                      st.sep_gather.multi_save > 0.0, st.sep_gather.multi_rows,
                                      /*fits_r1=*/true, fits_multi, planned_rows);
}

}  // namespace

int max_paged_gather_rows(const flyx_bmodel* m, int planned_rows) {
  if (!has_paged_weights(m) || planned_rows <= 0) return 0;
  const PagedWeightsState& st = *m->paged_weights;
  const int capped_planned = st.multi_gather_max_rows > 0   ? std::min(planned_rows, st.multi_gather_max_rows)
                             : st.multi_gather_max_rows < 0 ? 1
                                                            : planned_rows;
  bool any_r1 = false;
  int best = 0;
  for (const auto& blk : m->blocks) {
    const auto* moe = std::get_if<MoeBlock>(&blk);
    if (!moe || moe->paged_groups.empty()) continue;
    if (moe->separate_gate_up) {
      // Flags already published (a later session): they stay authoritative, whatever the prefill plan now says
      // about residency.  Before the first decode publish they are all false and the reserve below decides.
      best = std::max(best, published_gather_reserve_rows(moe->paged_gather_r1, moe->paged_gather_multi,
                                                          capped_planned));
      continue;
    }
    if (moe->paged_all_resident) continue;
    if (moe->paged_gather_multi) {
      best = capped_planned;
      break;
    }
    if (moe->paged_gather_r1) any_r1 = true;
  }
  if (any_r1) best = std::max(best, 1);
  // The measured rates decide a separate layer's reserve only until a decode publish priced it (its flags above):
  // after that a layer the flags left off reserves nothing, whatever its class's rates would have reserved.
  if (best < planned_rows && !st.gather_flags_published) {
    for (const auto& el : st.expert_layers) {
      best = std::max(best, reserve_separate_gather_rows_for(m, st, el, planned_rows));
      if (best >= planned_rows) break;
    }
  }
  if (best > 0 && m->verbose && !st.from_test) {
    // Reserved (this sizing) is not enabled (update_paged_gather_flags at the decode publish, printed there) and
    // not run (moe.cpp's round): the three lines are told apart by their wording.
    static std::atomic<bool> told_reserve{false};
    if (!told_reserve.exchange(true))
      std::fprintf(stderr, "flyx-cuda: paged gather scratch reserved rows=%d (flags publish at decode)\n", best);
  }
  return best;
}

}  // namespace flyx::cuda::paged
