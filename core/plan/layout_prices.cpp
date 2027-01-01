// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/layout_prices.h"

#include "core/plan/decode_round_cost.h"
#include "core/plan/manifest_objects.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::ResourceManifest;

LayoutRoundPrices price_layout_rounds(const LayoutRounds& rounds, const UnifiedPlan& decode_plan,
                                      const ResourceManifest& manifest, int context,
                                      const std::vector<int>& cache_layers, int sessions) {
  const double hbm_bpms = std::max(rounds.speeds->gpu_hbm_bytes_per_ms, kLeastDeviceReadBytesPerMs);
  const double launch_ms = std::max(rounds.speeds->gpu_launch_overhead_ms, kLeastLaunchMs);
  // The target's share of a round, as the layouts are solved by (price_decode_round), at `context`: what a longer
  // context adds, the clock learns (RoundCosts::observe).
  DecodeRoundModel round_model;
  round_model.manifest = decode_plan.manifest ? decode_plan.manifest.get() : &manifest;
  if (decode_plan.ok && decode_plan.manifest) {
    round_model.walk = &decode_plan.walk_plan;
    round_model.kv_geometry = decode_plan.manifest_req.kv_geometry.get();
  }
  round_model.estimate = rounds.estimate;
  const ExpertGroupShares shares(*round_model.manifest, rounds.heat);
  round_model.shares = &shares;
  round_model.speeds = rounds.speeds;
  round_model.dense_cpu = rounds.dense_cpu;
  round_model.cache_layers = &cache_layers;
  round_model.tree = rounds.model_tree;
  round_model.index_scan_ms = rounds.index_scan_ms;
  std::map<int, double> target_prices;  // by verified rows
  const auto target = [&](int r) -> double {
    if (const auto it = target_prices.find(r); it != target_prices.end()) return it->second;
    return target_prices.emplace(r, std::max(kLeastRoundMs, price_decode_round(round_model, r, context))).first->second;
  };
  // Every one of `sessions` sessions' rounds of `rows` rows once: those of a launch (rounds_per_launch) go out
  // together, the weights read once for them, the launches one after another.
  const int together = sessions;
  const bool shared = together > 1 && rounds_share_launch(decode_plan);
  const auto target_all = [&](int rows) -> double {
    const int r = std::max(1, rows);
    const int per_launch = rounds_per_launch(r, shared);
    const int full = together / per_launch, rest = together % per_launch;
    const double full_ms = full > 0 ? double(full) * target(per_launch * r) : 0.0;
    return full_ms + (rest > 0 ? target(rest * r) : 0.0);
  };

  // The drafters' weights where the placement keeps them (price_drafter_reads): every round reads those their context
  // step reads, a plain or a lookup round too, but those whose context step may wait where the backend keeps the taps
  // (context_read_rows): a round of no drafts reads them once in so many of its rows.  A drafted round reads every
  // part in each of its steps, and each step the routed experts of a drafter's own expert layer (an MTP's) it touches.
  // A manifest with none (a drafter whose weights the target's description holds): the bytes the description states,
  // from device memory.
  DrafterReadPrice drafter = price_drafter_reads(round_model);
  if (drafter.bytes <= 0.0) drafter.draft_ms = drafter.draft_hbm_ms = rounds.described_drafter_bytes / hbm_bpms;
  const auto draft_ms = [&](const LayoutRoundPlan& p) -> double {
    const double share = p.sequential && !drafter.own_experts ? kSequentialDraftStepShare : 1.0;
    const double least_ms = kLeastDraftStepBytes / hbm_bpms;
    const double step_ms = std::max(drafter.draft_ms * share, least_ms) + kDraftStepLaunches * launch_ms;
    if (p.sequential) return double(p.width) * (step_ms + drafter.experts_ms);
    return step_ms + kBlockDraftRowShare * double(p.width) *
                         (std::max(drafter.draft_hbm_ms * share, least_ms) + kDraftStepLaunches * launch_ms);
  };
  const auto undrafted_context_ms = [&](int rows) {
    if (rounds.context_read_rows <= 0) return drafter.context_ms;
    return drafter.context_ms - drafter.waiting_ms +
           drafter.waiting_ms * double(rows) / double(rounds.context_read_rows);
  };
  LayoutRoundPrices out;
  for (const LayoutRoundPlan& p : rounds.plans) {
    const bool drafts = p.drafter >= 0 && p.width > 0;
    const double drafters_ms = double(together) * (drafts ? drafter.context_ms + draft_ms(p)
                                                        : undrafted_context_ms(p.width + 1));
    out.ms.push_back(std::max(kLeastRoundMs, target_all(p.width + 1) + drafters_ms));
    const bool block = drafts && !p.sequential && !p.draft_tree;
    out.stop_ms.push_back(block ? std::max(kLeastRoundMs, target_all(1) + drafters_ms) : out.ms.back());
  }
  for (const int k : rounds.lookup_widths)
    out.lookup_ms.push_back(target_all(k + 1) + double(together) * undrafted_context_ms(k + 1));
  return out;
}

double layout_chain(const LayoutRounds& rounds, const LayoutRoundPrices& prices) {
  double chain = 0.0;
  for (size_t i = 0; i < prices.ms.size(); ++i) {
    if (rounds.plans[i].draft_tree) continue;
    chain = std::max(chain, rounds.plans[i].tokens / prices.ms[i]);
  }
  return chain;
}

double layout_rate(const LayoutRounds& rounds, const LayoutRoundPrices& prices, const DecodedMix& mix, int sessions) {
  return mixed_rate(mix, double(sessions) * layout_chain(rounds, prices), prices, sessions);
}

std::vector<double> layout_round_tokens(const LayoutRounds& rounds) {
  std::vector<double> tokens;
  if (std::any_of(rounds.plans.begin(), rounds.plans.end(), [](const LayoutRoundPlan& p) { return p.drafter >= 0; }))
    for (const LayoutRoundPlan& p : rounds.plans) tokens.push_back(p.draft_tree ? 0.0 : p.tokens);
  return tokens;
}

DecodedTokenPrice layout_token_price(const LayoutRounds& rounds, std::span<const double> tokens,
                                     const UnifiedPlan& layout, int context) {
  DecodedTokenPrice p;
  if (!tokens.empty() && layout.manifest)
    p = decoded_token_price(price_layout_rounds(rounds, layout, *layout.manifest, context, /*cache_layers=*/{}).ms,
                            tokens);
  if (p.round < 0) p.ms = layout.exec_ms;
  return p;
}

}  // namespace flyx::plan
