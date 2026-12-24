// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The ModelTree (core/interfaces/model_tree.h) of a decoder whose layers are a mixer (attention or a gated delta net)
// then, where the layer has one, an FFN (a dense MLP or routed experts), read from the blocks the model built: each
// layer's weights as a backend packs them, its K/V, one workspace every layer shares, the head's own, and the paged
// block drafters' node (models/drafters/drafter_tree.h).  The architecture says only which blocks run in which order;
// the tree follows from the blocks themselves.  Qwen3.5, the Llama family, gpt-oss, Gemma 4 (its dense and 26B-A4B's
// layers) and NemoChonk (FFN-less layers, a wide residual's READ and WRITE blocks, DSA attention, latent experts)
// build theirs here.
#pragma once

#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "flyx/backend_abi.h"

namespace flyx::models::common {

// Whether a tensor dtype is a GGML block-quantized weight requiring 8-bit quantized GEMM inputs.
inline bool is_q8_block_dtype(int32_t dt) {
  return dt >= FLYX_DT_GGML_Q4_0 && dt <= FLYX_DT_GGML_Q2_0 && dt != FLYX_DT_GGML_NVFP4 && dt != FLYX_DT_GGML_MXFP4;
}

// The bytes weight `wi` of `d` takes on the device: each of its tensors 256-byte aligned (a 1-D one as float32), and
// the allocator's two alignment pads; 0 for none.
uint64_t packed_weight_bytes(const flyx_model_desc& d, int wi);

// The bytes weight `wi` of `d` holds as stored: its tensor and scales, unpadded (an expert bank's, which the backend
// lays out expert by expert and reports exactly); 0 for none.
uint64_t tensor_bytes(const flyx_model_desc& d, int wi);

// A norm vector's bytes as the backend uploads it: float32 (at least its stored bytes), 256-byte aligned; 0 for none.
uint64_t norm_vector_bytes(const flyx_tensor_view* t);

// The largest rank among a block's adapters (0 for none).
int max_lora_rank(std::span<const flyx_lora> loras);

struct DecoderTreeSpec {
  std::string name;                  // the root node's
  std::span<const int> mixers;       // layer i's attention or GDN block, in execution order
  // Layer i's MLP or MoE block, -1 for a mixer with none after it (Nemotron-H's before an attention, NemoChonk's M
  // blocks).
  std::span<const int> ffns;
  interfaces::ModelPassLayers pass;  // the embedding and head blocks and their bytes (Model::pass_layers)
  bool force_q8 = false;             // workspaces sized for 8-bit inputs whatever the weights' formats
  // Whether a global attention layer states the paged runtime's low-bit copy (ObjectClass::kv_draft, which strata
  // reads past FLYX_KV_AUTO's switch, rebuilt from the stored K/V).  false: each session keeps its own, which each
  // round writes from the K/V before rounding (k_attn_prep), as the legacy load does.  A copy rebuilt from the stored
  // K/V gives other codes for a plain attention's rows, so an OWNER session would decode otherwise than a private one
  // past the switch: the Llama family and gpt-oss keep their own.
  bool paged_copy = true;
  // Whether manifest() refuses requests without SessionKvGeometry (true for Llama/Gemma4/gpt-oss; Qwen3.5 also
  // serves unbound requests used by cpu_ref and offline solve-plan tests).
  bool require_kv_geometry = true;
  // Blocks run in layer i beside its mixer and FFN whose weights are the layer's dense bytes: a wide residual's READ
  // and WRITE blocks (NemoChonk).  Empty: none (every other model); else one list a layer, the blocks before and after
  // its mixer, then before and after its FFN where it has one (DecoderTreeModel's programs run them so).  Each is an
  // FLYX_BLOCK_HC of phase FLYX_HC_READ (its weights, norm and, with has_side, its side read's weights and norm) or
  // FLYX_HC_WRITE (its weights and retention), stated with the layer's mixer node.
  std::span<const std::vector<int>> layer_extras;
  // Blocks run in the head's step whose weights join the head object: the READ before NemoChonk's head (FLYX_HC_READ
  // alone).
  std::span<const int> head_extras;
};

// The workspace every layer of the target (and the drafters' attention, MLP and MoE blocks) shares, `force_q8` with
// 8-bit inputs on every linear: the dims build_decoder_tree sizes each step's workspace from.
interfaces::op_sizing::GenericWorkspaceDims target_workspace(const flyx_model_desc& d, bool force_q8 = false);

// Throws std::invalid_argument where mixers and ffns differ in length, or a block is of another kind than its place
// takes (an extra that is no wide residual's READ or WRITE, a head extra that is no READ).
interfaces::ModuleNode build_decoder_tree(const flyx_model_desc& d, const DecoderTreeSpec& spec);

// A model's tree, built once (and once more with 8-bit inputs when a manifest asks for force_q8_workspace), and its
// manifests, whose prefill runs the drafters' contexts before the head as these models' prefill programs do.  `spec`
// names the model's own blocks, the same at every call.  A manifest is stated for a request bound to a session's K/V
// geometry only: each session owns the paged slots its own layout lays out, a sliding window's ring or an FP8 cache's
// scale plane among them, which no static sizing matches.  An unbound request (the legacy loader's, before its fit
// settles a session) is refused, as qwen4exp's tree refuses one; the load's weight view (target_weights_only), which
// states no K/V, is not.  Each step of a layer whose attention has a DSA indexer names that layer's selection
// (ResourceStep::kv_indexer, a native grouped indexer of one-token blocks keeping its token_budget; kv_indexers.h) and
// the target cache it reads (ResourceStep::indexed_cache).
class DecoderTree {
 public:
  const interfaces::ModuleNode* tree(const flyx_model_desc& d, const DecoderTreeSpec& spec) const;
  interfaces::GeneratedManifest manifest(const flyx_model_desc& d, const DecoderTreeSpec& spec,
                                         const interfaces::ManifestRequest& request,
                                         const interfaces::ManifestGenOptions& opts) const;

 private:
  mutable std::once_flag once_, q8_once_;
  mutable interfaces::ModuleNode tree_, q8_tree_;
};

// Shared ModelPassLayers readout for architectures backed by DecoderTree.
inline interfaces::ModelPassLayers make_pass_layers(const flyx_model_desc& d, int embed_block, int head_block) {
  const auto& embed = d.blocks[embed_block].embed;
  const auto& head = d.blocks[head_block].head;
  return {embed_block, head_block, d.weights[embed.table].t->nbytes, d.weights[head.w].t->nbytes,
          head.w == embed.table};
}

}  // namespace flyx::models::common
