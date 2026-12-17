// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::cuda {

// Describes staged nodes independently of model architecture or execution width.
enum class WeightLayerKind : uint8_t { dense_layer, embed, head };
struct WeightLayer {
  WeightLayerKind kind;
  std::vector<int> blocks;
};
std::vector<WeightLayer> weight_layers(const flyx_model_desc& desc, std::span<const char> draft);

// Rebind a packed field when the owning object's base address changes.
struct PagedFixup {
  size_t offset = 0;
  std::function<void(uint8_t*)> set;
};

}  // namespace flyx::cuda
