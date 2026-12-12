// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The ModelTree (core/interfaces/model_tree.h) of a decoder whose layers are a mixer (attention or a gated delta net)
// then a dense MLP, read from the blocks the model built: each layer's weights as a backend packs them, its K/V, one
// workspace every layer shares, the head's own, and the paged block drafters' node (models/drafters/drafter_tree.h).
// The architecture says only which blocks run in which order; the tree follows from the blocks themselves.
#pragma once

#include <cstdint>
#include <span>
#include <string>

#include "core/interfaces/layer_work.h"
#include "core/interfaces/model_tree.h"
#include "flyx/backend_abi.h"

namespace flyx::models::common {

// The bytes weight `wi` of `d` takes on the device: each of its tensors 256-byte aligned (a 1-D one as float32), and
// the allocator's two alignment pads; 0 for none.  A LoRA adapter's: its two weights, where it has a rank.
uint64_t packed_weight_bytes(const flyx_model_desc& d, int wi);
uint64_t packed_lora_bytes(const flyx_model_desc& d, const flyx_lora& l);

struct DecoderTreeSpec {
  std::string name;                  // the root node's
  std::span<const int> mixers;       // layer i's attention or GDN block, in execution order
  std::span<const int> ffns;         // layer i's MLP block
  interfaces::ModelPassLayers pass;  // the embedding and head blocks and their bytes (Model::pass_layers)
  bool force_q8 = false;             // workspaces sized for 8-bit inputs whatever the weights' formats
};

// Throws std::invalid_argument where mixers and ffns differ in length or name a block of another kind.
interfaces::ModuleNode build_decoder_tree(const flyx_model_desc& d, const DecoderTreeSpec& spec);

}  // namespace flyx::models::common
