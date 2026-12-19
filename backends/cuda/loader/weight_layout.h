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
// The blocks the load packs and binds together, the embedding's first and the head's last (regions/step_spans.h's
// block_weight_layers() states the same rule over a program's blocks).  A dense layer is a mixer with the FFN after it,
// or an FFN of its own; with each body the HC MIX or READ right before it, the HC WRITE right after it (its tail), a
// mixer's PLE right before its MIX or READ (or right before the mixer), an MoE's beside MLP.  The head's layer holds the
// head, output_hc's COLLAPSE and the head's HC READ (the READ whose next block read is the head).  A drafter's blocks
// (`draft`) are in none.  Throws, in core/interfaces/abi_checks.h's words, at an HC WRITE that is not right after its
// mixer or FFN and at a READ whose side rows no single MoE of its layer reads (cpu_ref's open checks refuse the same).
std::vector<WeightLayer> weight_layers(const flyx_model_desc& desc, std::span<const char> draft);

// Rebind a packed field when the owning object's base address changes.
struct PagedFixup {
  size_t offset = 0;
  std::function<void(uint8_t*)> set;
};

}  // namespace flyx::cuda
