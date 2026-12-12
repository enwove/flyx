// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The drafters' part of a target's ModelTree (models/common/decoder_tree.h), read from the drafter blocks alone: what
// they add to the workspace the target's layers share, and the node of the paged block drafters (DFlash2, DSpark) with
// their weights, one K/V per drafter layer and the workspace of their context step.
#pragma once

#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "flyx/backend_abi.h"
#include "models/common/model_tree_builder.h"

namespace flyx::models::drafters {

// Widens `ws` to what the drafter blocks of `d` (MTP, EAGLE-4, DFlash2, DSpine, DSpark) run in it.
void widen_workspace(const flyx_model_desc& d, interfaces::op_sizing::GenericWorkspaceDims* ws);

// The node of the paged block drafters of `d` in *node; false where `d` has none.  vocab_out: the target head's rows;
// embed_dtype: the drafter weights' format unless `ws` takes 8-bit inputs.  The node's id is taken from `tb` either
// way, so the nodes after it keep their ids whether or not a drafter is there.
bool paged_drafter_node(const flyx_model_desc& d, const interfaces::op_sizing::GenericWorkspaceDims& ws, int vocab_out,
                        flyx_dtype embed_dtype, common::ModelTreeBuilder& tb, interfaces::ModuleNode* node);

}  // namespace flyx::models::drafters
