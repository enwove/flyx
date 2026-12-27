// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The drafters' part of a target's ModelTree (models/common/decoder_tree.h), read from the drafter blocks alone: what
// they add to the workspace the target's layers share, and the node of the paged block drafters (DFlash2, DSpark) with
// their weights, one K/V per drafter layer and the workspace of their context step, and an MTP layer's weight parts.
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "flyx/backend_abi.h"
#include "models/common/model_tree_builder.h"

namespace flyx::models::drafters {

// Widens `ws` to what the drafter blocks of `d` (MTP, EAGLE-4, DFlash2, DSpine, DSpark) run in it.
void widen_workspace(const flyx_model_desc& d, interfaces::op_sizing::GenericWorkspaceDims* ws);

// One weight object of the paged drafters (DFlash2, DSpine, DSpark, EAGLE-4, MTP, KV-shared MTP): a drafter
// block's own weights (its header: tapped-feature projection, stacked context K/V, bridge/Markov/codebook,
// norms), one of its layers' (attention, MLP/MoE, convs, LoRA adapters), or a DFlash2 block's decode-only sparse
// selector codebooks (sel_pred + sel_succ), each a drafter_weights object of the manifest with part = its index in
// drafter_weight_parts' order.  That order is the binding's: the CUDA backend
// (backends/cuda/runtime/paged/paged_weights_state.cpp, drafter_part_blocks) binds part k to the same blocks/slice,
// so every drafter in the repository is objectified, placed, streamed and budgeted on its own like a target layer's
// weights.
//
// An MTP layer (FLYX_BLOCK_MTP) is two parts:
//   - its context part: the MTP block's own (norm_emb, norm_hidden, norm, fc and, with has_side, side_norm),
//     optional hc_attn mix, attention (a DSA indexer's weights with it), and any dedicated embed/head read by its
//     context (plain MTP with its own head);
//   - its layer part: optional hc_ffn / hc_head, its MLP or MoE block (an MoE's latent projections and the
//     MLP block beside its experts, has_mlp, a block of the part), and any dedicated head read by draft only.  An
//     MoE's routed experts (mtp_routed_experts) are not the part's: they are an expert layer of their own
//     (paged_drafter_node).
// Target's shared embedding and head stay in the target's embed_weights / head_weights objects.
struct DrafterWeightPart {
  std::string name;
  int header_block = -1;  // the drafter header block the part belongs to
  int block = -1;         // the block whose weights the part holds: the header itself, or one of its layer blocks
  int layer = -1;         // -1: the header (or its selector codebooks); j: the drafter's layer j (MTP: its layer part)
  std::vector<int> blocks;  // every block whose weights the part holds, in description order (block among them)
  uint64_t bytes = 0;
  // The drafter's prefill context step reads this part (false: only its draft round does, so prefill evicts it).
  bool read_by_context = true;
  // A context step of a round may wait for a later round that drafts (DFlash2's and DSpine's: a row's context reads
  // that row's taps alone), so a backend that keeps a round's taps (flyx_backend_abilities::context_kept_rows) reads
  // this part in the rounds that draft, and once every so many rows (context_read_rows).
  bool context_may_wait = false;
  // The drafter's prefill context step reads the target's head_weights (head.norm in non-HC MTP and kv-shared MTP).
  bool context_reads_target_head = false;
  // How its draft round (draft_embed_read) and prefill context step (context_embed_read) read the target's one
  // embedding table, which stays the target's embed_weights object (no part holds it).
  interfaces::EmbedRead draft_embed_read = interfaces::EmbedRead::none;
  interfaces::EmbedRead context_embed_read = interfaces::EmbedRead::none;
  // > 0 for sparse-lookup drafter parts (e.g. DFlash2 selector codebooks: 1 pred row + sel_topk succ rows per step):
  // bytes read in place per draft step (0: whole object read in place).
  uint64_t sparse_read_bytes_per_step = 0;
  // > 0 on a part of a drafter that drafts a step at a time (MTP, KV-shared MTP, EAGLE-4): what one of its draft steps
  // reads of the part, so a round of w drafts reads it w times.  The part whole, but the routed experts it holds by
  // the share of them a row routes to, its own embedding table a row, a head whose candidates it scores (a KV-shared
  // MTP's clusters, EAGLE-4's) by their rows, and none of what only its context step reads (EAGLE-4's tap projection).
  // 0: a block drafter's part, read once a round by its pass.
  uint64_t draft_step_bytes = 0;
  // Of draft_step_bytes, a head of the drafter's own whose every row a step reads to pick its draft (an MTP layer's, a
  // KV-shared MTP's without clusters), and its rows: the manifest prices the pick as the backend binds it
  // (ManifestGenOptions::draft_pick_rows).
  uint64_t draft_head_bytes = 0;
  int draft_head_rows = 0;
  // The drafter picks its drafts through the target's own head, of which its draft round reads what a pick reads
  // (ManifestGenOptions::draft_pick_rows): once a draft step where the part is read a step at a time
  // (draft_step_bytes), else once.  False for a head of the drafter's own (its part's bytes) and for a tied target
  // head, whose table the round reads as the embedding (draft_embed_read).
  bool draft_reads_target_head = false;
};

// Why the MTP block `b` of `d` is malformed and cannot produce weight parts ("" for every valid MTP block, with or
// without hyper-connections, dense MLP or MoE, shared or dedicated embed/head).
std::string mtp_weight_parts_refusal(const flyx_model_desc& d, int b);

// The models' choice for the MoE `e` of an MTP layer over `weights` (the model sets MtpLayerBlocks::expert_layer by it,
// which DrafterRegistry::attach records in the MTP block: flyx_mtp_block::expert_layer): whether its routed experts are
// an expert layer of their own, the physical layer past the target's (paged_drafter_node), and not in the MTP's layer
// part.  So they are where every bank is 3-D MXFP4 blocks with no scale planes beside them.  Grouped as a target
// layer's experts, they are placed by the manifest's expert groups, which hold the bytes the file holds; that suits any
// backend only where the drafter's round reads the experts in those bytes, and MXFP4 experts are as few bits as any
// expert type: no backend holds a drafter's copy of them in other bits (a draft-only requantization has nothing smaller
// to make of them).  Experts of any other type stay in the layer part, which a backend binds as it binds the drafter's
// other weights, in its draft bits.
bool mtp_experts_apart(std::span<const flyx_weight> weights, const flyx_moe_block& e);

// Whether the routed experts of the MTP block `b` of `d` are an expert layer of their own: its expert_layer, on a
// well-formed MTP layer whose FFN is an MoE.
bool mtp_routed_experts(const flyx_model_desc& d, int b);

// The parts of all drafters of `d`, in binding order: drafter blocks in description order, each header first and then
// its layers in order.  `bytes(w)` sizes one description weight as the model packs it.
std::vector<DrafterWeightPart> drafter_weight_parts(const flyx_model_desc& d, const std::function<uint64_t(int)>& bytes);

// The node of all drafters of `d` in *node, one weight block per drafter_weight_parts part (part = its index); false
// where `d` has none.  vocab_out: the target head's rows; embed_dtype: the drafter weights' format unless `ws` takes
// 8-bit inputs.  The node's id is taken from `tb` either way, so the nodes after it keep their ids.  An MTP's routed
// experts (mtp_routed_experts) are a ModuleKind::moe child of the node whose expert leaves sit at physical layer
// tb.layers() (taken before the node: one past the target's layers, which `tb` has made by then), as a target layer's.
bool paged_drafter_node(const flyx_model_desc& d, const interfaces::op_sizing::GenericWorkspaceDims& ws, int vocab_out,
                        flyx_dtype embed_dtype, common::ModelTreeBuilder& tb, interfaces::ModuleNode* node);

}  // namespace flyx::models::drafters
