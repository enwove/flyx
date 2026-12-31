// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a placed plan says of itself beside its walk: where its objects are by layer and by key, and its price.  With
// the lookups by key that carry a placement from one manifest to another.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/expert_heat.h"
#include "core/plan/key_set.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"

namespace flyx::plan {

std::vector<LayerResidency2D> summarize_layers(const interfaces::ResourceManifest& m, const WalkPlan& wp,
                                               const std::vector<interfaces::ObjectLocation>& locs,
                                               const ExpertHeatTable* heat = nullptr);
// Cached layers with a host route. The initial load knows these before it places the host mirrors.
std::unordered_set<int> partial_cache_layers(const interfaces::ResourceManifest& m, const WalkPlan& wp,
                                             const std::vector<int>& cached);
void populate_key_sets(const interfaces::ResourceManifest& m, const WalkPlan& wp, UnifiedPlan* out);

// A prompt plan of `shape` from its walk.  `walk_contract`: the options it was walked under, stamped into the plan so
// that the first pass's bind reuses the walk (none: the bind walks again); `carried_override`: the carried prefill
// bytes they had, where not the walk's own.
UnifiedPlan finalize_prefill_plan(const HandPlanShape& shape,
                                  std::shared_ptr<const interfaces::ResourceManifest> manifest,
                                  const interfaces::ManifestRequest& manifest_req, WalkPlan wp, WalkResult wr,
                                  uint32_t active_classes_mask, const ExpertHeatTable* heat,
                                  const WalkOptions* walk_contract = nullptr,
                                  std::optional<uint64_t> carried_override = std::nullopt);
void apply_prefill_quote(UnifiedPlan* out, const PrefillQuote& q);

// Per object of `m`, whether `pred` names it.
template <class Pred>
std::vector<uint8_t> build_object_mask(const interfaces::ResourceManifest& m, Pred&& pred) {
  std::vector<uint8_t> mask(m.objects.size(), 0);
  for (const interfaces::ResourceObject& o : m.objects)
    if (o.id >= 0 && size_t(o.id) < mask.size() && pred(o)) mask[size_t(o.id)] = 1;
  return mask;
}
std::vector<uint8_t> build_key_mask(const interfaces::ResourceManifest& m, const KeySet& keys);
// The weights of `m`: key -> object id.
std::unordered_map<uint64_t, size_t> weight_index_by_key(const interfaces::ResourceManifest& m);

}  // namespace flyx::plan
