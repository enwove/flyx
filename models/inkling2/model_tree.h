// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Inkling-2-Mini as a nested ModelTree (core/interfaces/model_tree.h) and generic manifest generator.
//
// Builds the nested object tree from an InklingTreeSpec, the sizes and shapes Inkling2 reads from its own description
// (models/inkling2/inkling2.cpp):
//   Model -> Embed, Prelude (L0..L5), CoreLoop (3x L6..L17), Coda (L18..L23), [Drafter], Head
//   Layer -> Attention (KV + ShortConv states, attn dense weights, scratch)
//         -> MoE (MoE dense weights, scratch)
//              -> Expert[0..127] (packed back-to-back in the layer's expert VA range)
//
// Traversing the tree produces a layer-visit ResourceManifest (one step per layer visit per sub-batch).
// Supports arbitrary expert group sizes (1 = per-expert leaf objects, 8 = today's grid) and per-object
// valid_bytes(request, step).
//
// 48 logical visits of 24 physical layers.  A visit is one layer step: attention and the routed MoE, with their bank
// mixing and (in the looped passes) loop control inside it.  Ownership:
//   * dense weights and expert groups: the physical layer (its visits read the same objects);
//   * K/V (exact, and the 2-bit draft where used) and ShortConv state: the visit;
//   * the rows a visit outputs (hidden, and the pending post-convolution rows the next visit's first kernel folds
//     in): the visit.  Nothing is copied: the AttnRes bank entries, the prelude copy, the loop bank and the loop
//     output are the hidden rows of the visits that produced them, and the visits that read them name those
//     objects.  A pushing visit's entry is its own input rows.
//   * feature taps (a drafter's input): the visit that writes them; read by the drafter's steps only;
//   * the step's workspace: the largest of its ops, beside the loop messages that live through the whole layer.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"

namespace flyx::models::inkling2 {

struct PhysicalLayerSpec {
  int physical_layer = 0;
  int window = 0;        // > 0: sliding window; 0: global
  bool res_push = false; // layer's input rows join the AttnRes bank
  int n_heads = 0;
  int n_kv = 0;
  int head_dim = 0;
  int d_rel = 0;
  int conv = 0;
  int n_experts = 0;
  int top_k = 0;
  int inter = 0;
  uint64_t attn_dense_bytes = 0;
  uint64_t moe_dense_bytes = 0;
  uint64_t expert_bytes = 0;  // all routed experts + per-expert scales combined
  flyx_dtype expert_dtype = FLYX_DT_GGML_Q8_0;
  bool has_q8_dense = true;
  int lora_rank = 0;
  int lora_in_floats = 0;
  int lora_out_rank = 0;
  int moe_lora_rank = 0;
  int moe_lora_in_floats = 0;
  int moe_lora_out_rank = 0;
  std::vector<uint16_t> expert_prior;  // optional trained routing prior counts [n_experts]
};

enum class LayerWeightKind : uint8_t {
  attn_dense = 0,
  moe_dense = 1,
  expert = 2,
};

struct LayerTensorInfo {
  int layer = -1;
  const char* suffix = nullptr;
  LayerWeightKind kind = LayerWeightKind::attn_dense;
  bool is_primary_expert_weight = false;
};

// Parse a GGUF "blk.<layer>.<suffix>" name (layer in [0, n_phys)) and classify it as attention dense, MoE dense, or
// routed expert weight.  Returns false for names outside "blk.<0..n_phys-1>.".
bool classify_layer_tensor(const char* name, int n_phys, LayerTensorInfo* out);

// Account one classified layer tensor's bytes (and primary expert dtype) onto its PhysicalLayerSpec.
void account_layer_tensor(const LayerTensorInfo& info, int32_t dtype, uint64_t bytes, PhysicalLayerSpec* layer);

// A tap a drafter reads: the rows after `after_visits` visits (0: the embedding's output), through the output norm
// where `normed` (then after the last visit's bank mixing, in the head's step).
struct TapShape {
  int after_visits = 0;
  bool normed = false;
};

struct InklingTreeSpec {
  int hidden = 0;
  int vocab_padded = 0;    // rows of token_embd.weight / output.weight
  int vocab_unpadded = 0;  // logits width (head output)
  int core_start = 0;
  int core_end = 0;
  int n_passes = 0;
  int gate_rank = 0;
  std::vector<PhysicalLayerSpec> layers;  // physical layers 0..n_phys-1
  uint64_t embed_bytes = 0;
  uint64_t head_bytes = 0;
  bool head_tied = false;
  int head_lora_rank = 0;
  std::vector<TapShape> taps;
};

// Build the nested ModuleNode tree for Inkling-2-Mini.  The workspace widening and the ModuleKind::drafter node of
// `desc`'s drafters are models/drafters/drafter_tree.h's.
interfaces::ModuleNode build_inkling_model_tree(const InklingTreeSpec& spec, const flyx_model_desc& desc);

// Traverse a model tree for `request` and emit a ResourceManifest.
interfaces::GeneratedManifest generate_manifest(const interfaces::ModuleNode& tree,
                                                const interfaces::ManifestRequest& request,
                                                const interfaces::ManifestGenOptions& options = {});

}  // namespace flyx::models::inkling2
