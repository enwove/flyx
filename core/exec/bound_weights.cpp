// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/bound_weights.h"

namespace flyx::exec {

WeightLayout resident_weights(const plan::FlatResourcePlan& flat, uint32_t known, const WeightLayout& bound,
                              const WeightLayout& other, std::span<const uint8_t> live,
                              std::span<const uint8_t> fill) {
  auto binds = [&](size_t i) {
    const auto& fo = flat.objects[i];
    return fo.resident != 0 && (known & kind_bit(fo.kind)) != 0 && (fill.empty() || fill[i] != FLYX_EXPERT_VACANT);
  };
  auto entry_of = [&](size_t i) {
    const flyx_res_object& fo = flat.objects[i];
    const bool reported = i < live.size() && live[i] <= 2u;
    return plan::ActiveWeightLayout::Entry{fo.bytes, reported ? live[i] == 2u : fo.release_source_on_move != 0};
  };
  for (const auto* held : {&bound, &other}) {
    if (!*held || (*held)->known_classes_mask != known) continue;
    auto next = (*held)->resident.begin();
    const auto end = (*held)->resident.end();
    bool same = true;
    for (size_t i = 0; i < flat.objects.size() && same; ++i) {
      if (!binds(i)) continue;
      same = next != end && next->first == flat.objects[i].key && next->second == entry_of(i);
      if (same) ++next;
    }
    if (same && next == end) return *held;
  }
  auto w = std::make_shared<plan::ActiveWeightLayout>();
  w->known_classes_mask = known;
  w->resident.reserve(flat.objects.size());
  for (size_t i = 0; i < flat.objects.size(); ++i)
    if (binds(i)) w->resident[flat.objects[i].key] = entry_of(i);
  return w;
}

WeightLayout bound_weights(const interfaces::ResourceManifest& m, const plan::FlatResourcePlan& flat,
                           const WeightLayout& bound) {
  if (flat.objects.size() != m.objects.size()) return nullptr;
  uint32_t declared = 0;
  uint32_t unprovable = 0;
  for (const auto& o : m.objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    const uint32_t bit = kind_bit(int32_t(o.kind));
    declared |= bit;
    if (o.scope != interfaces::ObjectScope::shared) unprovable |= bit;
  }
  return resident_weights(flat, declared & ~unprovable, bound);
}

WeightLayout restrict_weights(const WeightLayout& weights, const plan::FlatResourcePlan& flat, uint32_t mask) {
  if (!weights) return nullptr;
  const uint32_t known = weights->known_classes_mask & mask;
  if (known == 0) return nullptr;
  if (known == weights->known_classes_mask) return weights;
  return resident_weights(flat, known, nullptr);
}

}  // namespace flyx::exec
