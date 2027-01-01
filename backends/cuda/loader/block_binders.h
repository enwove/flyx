// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the binder's files share (bind.cpp: bind_single_block; bind_layers.cpp, bind_drafters.cpp, bind_vision.cpp,
// bind_skeleton.cpp, adapters.cpp): the checks every block binder makes, and the binders of the kinds
// bind_single_block hands to another file.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/loader/adapters.h"
#include "backends/cuda/loader/loader.h"

namespace flyx::cuda {

inline void expect(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

inline int state_of(const std::vector<int>& map, int i, const char* kind) {
  expect(i >= 0 && i < int(map.size()) && map[size_t(i)] >= 0, std::string("block names no ") + kind + " state");
  return map[size_t(i)];
}

inline Norm norm(WeightLoader& L, const flyx_norm& n) { return {L.vec(n.w), float(n.offset), float(n.eps)}; }
// None (Norm::w null) where the block names no weight for it.
inline Norm optional_norm(WeightLoader& L, const flyx_norm& n) { return n.w < 0 ? Norm{} : norm(L, n); }

// A vector of `count` floats that the binding works out from the file's, uploaded.  `values()` is not asked where the
// load only measures.
template <class Values>
float* made_vec(WeightLoader& L, size_t count, Values values) {
  if (L.measuring()) return L.model()->alloc<float>(count);
  const std::vector<float> made = values();
  expect(made.size() == count, "a vector of another length than its block's dimensions say");
  return L.put(made);
}

// ---- a layer's blocks (bind_layers.cpp) --------------------------------------------------------------------------
AttnBlock bind_attention(WeightLoader& L, const flyx_attn_block& b, const StateMap& sm, AdapterCarve& carve,
                         DraftQuant dq);
GdnBlock bind_gdn(WeightLoader& L, const flyx_gdn_block& b, const StateMap& sm, AdapterCarve& carve);
MlpBlock bind_mlp(WeightLoader& L, const flyx_model_desc& d, const flyx_mlp_block& b, AdapterCarve& carve,
                  DraftQuant dq);
RelAttnBlock bind_rel_attn(WeightLoader& L, const flyx_rel_attn_block& b, const StateMap& sm, AdapterCarve& carve);
// described: the experts of a paged layer, which a plan gives a place later; null: packed here.
MoeBlock bind_moe(WeightLoader& L, const flyx_model_desc& d, const flyx_moe_block& b, const StateMap& sm,
                  AdapterCarve& carve, std::shared_ptr<const PagedExpertLayer> described);
HcBlock bind_hc(WeightLoader& L, const flyx_hc_block& b, DraftQuant dq);
// The weights a GDN block's in-projection stacks, in its rows' order.
std::vector<int> gdn_in_weights(const flyx_gdn_block& b);

AdapterOrder attn_adapter_order(const flyx_attn_block& b);
AdapterOrder gdn_adapter_order(const flyx_gdn_block& b);

// ---- drafters' blocks (bind_drafters.cpp) ------------------------------------------------------------------------
DFlashLayer dflash_layer(WeightLoader& L, const flyx_dflash2_layer_block& b, DraftQuant dq);
DFlashBlock dflash(WeightLoader& L, const flyx_model_desc& d, const flyx_dflash2_block& b, const StateMap& sm,
                   DraftQuant dq, bool skip_selector_codebooks = false);
DFlashLayer dspine_layer(WeightLoader& L, const flyx_dspine_layer_block& b, DraftQuant dq);
DFlashBlock dspine(WeightLoader& L, const flyx_model_desc& d, const flyx_dspine_block& b, const StateMap& sm,
                   DraftQuant dq);
DSparkLayer dspark_layer(WeightLoader& L, const flyx_dspark_layer_block& b, const StateMap& sm, DraftQuant dq);
DSparkBlock dspark(WeightLoader& L, const flyx_model_desc& d, const flyx_dspark_block& b, const StateMap& sm);
Eagle4Block eagle4(WeightLoader& L, const flyx_model_desc& d, const flyx_eagle4_block& b, const StateMap& sm,
                   DraftQuant dq);

// The blocks of every MTP layer's drafter_weights parts (models/drafters/drafter_tree.h, drafter_weight_parts: its
// MTP block, optional HC blocks, attention, MLP or MoE (and the MLP beside its experts), and any dedicated embed/head
// not shared with the target).
std::vector<char> mtp_part_blocks_of(const flyx_model_desc& d);
// The MoE block of an MTP layer of mtp_part_blocks_of whose routed experts are an expert layer of their own in the
// manifest (the model's choice: flyx_mtp_block::expert_layer), -1: none.
int mtp_routed_moe_block(const flyx_model_desc& d);
bool is_block_drafter_kind(int k);
// Which blocks are a drafter's, by block index.
std::vector<char> drafter_blocks(const flyx_model_desc& d);
// Both preflight and the binder choose AUTO from the same resident target linears, a fixed stack in its format.
StackForm target_quant(const flyx_model_desc& d, const std::vector<char>& is_draft, bool packed_blocks);
DraftQuants resolve_draft_quant(const flyx_model_desc& d, interfaces::DraftWeightsMode mode, StackForm tq);
DraftQuant resolve_hc_quant(const BackendOptions& o, StackForm tq);
// The linears of a drafter that draft_weights decides, as bound (an alternative left unbound, a split or stacked form,
// is skipped by held_precision).  An MTP's hyper-connections are not among them: hc_quant decides those.
std::vector<const Lin*> drafter_lins(const flyx_bmodel* m, int block);

// ---- the vision encoder's (bind_vision.cpp) ----------------------------------------------------------------------
VisionStemBlock vision_stem(WeightLoader& L, const flyx_vision_stem_block& b);
VitAttnBlock vit_attn(WeightLoader& L, const flyx_vit_attn_block& b);
VitMlpBlock vit_mlp(WeightLoader& L, const flyx_vit_mlp_block& b);
VisionMergeBlock vision_merge(WeightLoader& L, const flyx_vision_merge_block& b);

}  // namespace flyx::cuda
