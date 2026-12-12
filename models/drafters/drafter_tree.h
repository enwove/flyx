// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The drafters' part of a target's ModelTree (models/common/decoder_tree.h), read from the drafter blocks alone: what
// they add to the workspace the target's layers share, and the node of the paged block drafters (DFlash2, DSpark) with
// their weights, one K/V per drafter layer and the workspace of their context step.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "flyx/backend_abi.h"
#include "models/common/model_tree_builder.h"

namespace flyx::models::drafters {

// Widens `ws` to what the drafter blocks of `d` (MTP, EAGLE-4, DFlash2, DSpine, DSpark) run in it.
void widen_workspace(const flyx_model_desc& d, interfaces::op_sizing::GenericWorkspaceDims* ws);

// One weight object of the paged block drafters (DFlash2, DSpark): a drafter block's own weights (its header: the
// tapped-feature projection, DFlash2's stacked context K/V projection, DSpark's Markov head and joint projection, their
// norms) or one of its layers' (attention, MLP, DSpark's context projections), each a drafter_weights object of the
// manifest with part = its index in drafter_weight_parts' order.  That order is the binding's: the CUDA backend
// (backends/cuda/runtime/paged/bind_weights.cpp, drafter_part_blocks) binds part k to the same blocks, so each part is
// placed, streamed and budgeted on its own like a target layer's dense weights.
struct DrafterWeightPart {
  std::string name;
  int header_block = -1;  // the DFLASH2 or DSPARK block the part belongs to
  int block = -1;         // the block whose weights the part holds: the header itself, or one of its layer blocks
  int layer = -1;         // -1: the header; j: the drafter's layer j (block = first_layer + j)
  uint64_t bytes = 0;
  // The drafter's prefill context step reads it (DFlash2: its header only, the stacked K/V projection and the feature
  // projection; DSpark: every part, each layer projecting its own context K/V).  The draft round reads every part.
  bool read_by_context = true;
};

// The parts of the paged block drafters of `d`, in binding order: drafter blocks in description order, each header
// first and then its layers in order.  `bytes(w)` sizes one description weight as the model packs it.  Empty where `d`
// has no DFlash2 or DSpark block.
std::vector<DrafterWeightPart> drafter_weight_parts(const flyx_model_desc& d, const std::function<uint64_t(int)>& bytes);

// The node of the paged block drafters of `d` in *node, one weight block per drafter_weight_parts part (part = its
// index); false where `d` has none.  vocab_out: the target head's rows;
// embed_dtype: the drafter weights' format unless `ws` takes 8-bit inputs.  The node's id is taken from `tb` either
// way, so the nodes after it keep their ids whether or not a drafter is there.
bool paged_drafter_node(const flyx_model_desc& d, const interfaces::op_sizing::GenericWorkspaceDims& ws, int vocab_out,
                        flyx_dtype embed_dtype, common::ModelTreeBuilder& tb, interfaces::ModuleNode* node);

}  // namespace flyx::models::drafters
