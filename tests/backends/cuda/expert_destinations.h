// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The destinations a load packs a layer's experts to (deferred_layer_destinations), the layer described by its planes'
// bytes an expert alone.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "backends/cuda/runtime/paged/deferred_expert_pack.h"

namespace flyx::test {

using ExpertDestinations = cuda::paged::DeferredLayerDestinations;

// A group object's start, in host memory or (device) in device memory.
struct ExpertGroupBase {
  uint8_t* base = nullptr;
  bool device = false;
};

// `experts` experts in groups of `group_experts`, the last one holding the rest; up: a separately stored up's bytes
// (null for a gate|up layer).
inline ExpertDestinations expert_destinations(int experts, int group_experts, const std::vector<ExpertGroupBase>& bases,
                                              const cuda::PagedProjectionBytes& gu,
                                              const cuda::PagedProjectionBytes* up,
                                              const cuda::PagedProjectionBytes& dn) {
  const auto projection = [experts](const cuda::PagedProjectionBytes& b) {
    cuda::PagedExpertProjection p;
    p.weights = {0};
    p.experts = experts;
    p.shape = {experts, 1, size_t(experts) * b.data, size_t(experts) * b.scales, b.data > 0, b.scales > 0, false, b.rs};
    return p;
  };
  cuda::PagedExpertLayer layer;
  layer.separate = up != nullptr;
  layer.gate_up = projection(gu);
  if (up) layer.up = projection(*up);
  layer.down = projection(dn);
  std::vector<cuda::paged::DeferredGroupTarget> groups;
  for (int first = 0; first < experts; first += group_experts) {
    const ExpertGroupBase& at = bases.at(groups.size());
    const int count = std::min(group_experts, experts - first);
    groups.push_back({at.base, at.device, first, count, layer.group(count).offsets.bytes});
  }
  return cuda::paged::deferred_layer_destinations(layer, groups, "experts");
}

}  // namespace flyx::test
