// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The drafters' part of a target's ModelTree (models/common/decoder_tree.h), read from the drafter blocks alone: what
// they add to the workspace the target's layers share, and the node of the paged block drafters (DFlash2, DSpark) with
// their weights, one K/V per drafter layer and the workspace of their context step, and an MTP layer's weight parts.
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

// One weight object of the paged drafters (DFlash2, DSpark, and an MTP layer between hyper-connections): a drafter
// block's own weights (its header: the tapped-feature projection, DFlash2's stacked context K/V projection, DSpark's
// Markov head and joint projection, their norms) or one of its layers' (attention, MLP, DSpark's context projections),
// each a drafter_weights object of the manifest with part = its index in drafter_weight_parts' order.  That order is the
// binding's: the CUDA backend (backends/cuda/runtime/paged/bind_weights.cpp, drafter_part_blocks) binds part k to the
// same blocks, so each part is placed, streamed and budgeted on its own like a target layer's dense weights.
//
// An MTP layer (FLYX_BLOCK_MTP) is two parts when mtp_weight_parts_refusal accepts it:
//   - its context part: the MTP block's own (norm_emb, norm_hidden, norm, fc), its HC attention mix and its attention
//     block -- what its prefill context reads (the CUDA mtp_context: gather, fc, hc_attn's mix, the attention's input
//     projection and its K/V write);
//   - its layer part: its HC FFN mix, its MLP when that is a dense MLP, and its HC head collapse -- read by its draft
//     alone.
// The target's embedding and head it reads are never an MTP part (the target's embed_weights / head_weights objects
// hold them once).  An MTP MoE's router, shared expert and routed experts stay out of every part: the CUDA bind keeps
// them in the load arena and the offload's mapped experts (the backend's fixed bill), so they are not counted as
// movable here.
struct DrafterWeightPart {
  std::string name;
  int header_block = -1;  // the DFLASH2, DSPARK or MTP block the part belongs to
  int block = -1;         // the block whose weights the part holds: the header itself, or one of its layer blocks
  int layer = -1;         // -1: the header; j: the drafter's layer j (block = first_layer + j; MTP: its layer part)
  std::vector<int> blocks;  // every block whose weights the part holds, in description order (block among them)
  uint64_t bytes = 0;
  // The drafter's prefill context step reads it (DFlash2: its header only, the stacked K/V projection and the feature
  // projection; DSpark: every part, each layer projecting its own context K/V; MTP: its context part).  The draft
  // round reads every part.
  bool read_by_context = true;
};

// Why the MTP block `b` of `d` gets no weight parts ("" when it does).  Its parts need: hyper-connections (has_hc,
// its three HC blocks MIX, MIX, COLLAPSE), an attention and an MLP or MoE block, and the description's only embedding
// and only head (the target's, which it borrows).  A plain MTP layer's context reads the head's norm outside the head's
// step (CUDA mtp_context's head_norm), and one with an embedding or head of its own binds them with the target's, so
// neither can be a drafter part on its own; the backend leaves them where bind put them.
std::string mtp_weight_parts_refusal(const flyx_model_desc& d, int b);

// The parts of the paged drafters of `d`, in binding order: drafter blocks in description order, each header first
// and then its layers in order (an MTP block: its context part, then its layer part).  `bytes(w)` sizes one
// description weight as the model packs it.  Empty where `d` has no DFlash2, DSpark or accepted MTP block.
std::vector<DrafterWeightPart> drafter_weight_parts(const flyx_model_desc& d, const std::function<uint64_t(int)>& bytes);

// The node of the paged drafters of `d` in *node, one weight block per drafter_weight_parts part (part = its
// index); false where `d` has none.  An MTP layer adds its parts and its dims (its attention and FFN widths, one row a
// draft step), never a state: its K/V and hidden ring stay the session's.  vocab_out: the target head's rows;
// embed_dtype: the drafter weights' format unless `ws` takes 8-bit inputs.  The node's id is taken from `tb` either
// way, so the nodes after it keep their ids whether or not a drafter is there.
bool paged_drafter_node(const flyx_model_desc& d, const interfaces::op_sizing::GenericWorkspaceDims& ws, int vocab_out,
                        flyx_dtype embed_dtype, common::ModelTreeBuilder& tb, interfaces::ModuleNode* node);

}  // namespace flyx::models::drafters
