// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Inkling-2-Mini as a nested ModelTree (core/interfaces/model_tree.h) and generic manifest generator.
//
// Builds the nested object tree directly from a GGUF ModelFile (or from a synthetic InklingTreeSpec / Layout for unit
// tests):
//   Model -> Embed, Prelude (L0..L5), CoreLoop (3x L6..L17), Coda (L18..L23), [Drafter], Head
//   Layer -> Attention (KV + ShortConv states, attn dense weights, scratch)
//         -> MoE (MoE dense weights, scratch)
//              -> Expert[0..127] (packed back-to-back in the layer's expert VA range)
//
// Traversing the tree produces a ResourceManifest in either:
//   * Mode A (StepGranularity::layer_visit): one step per layer visit per sub-batch;
//   * Mode B (StepGranularity::leaf):        Attention and MoE as separate steps.
// Supports arbitrary expert group sizes (1 = per-expert leaf objects, 8 = today's grid), subtree-inherited node
// placement rules, per-object valid_bytes(request, step), and host_compute splitting for MoE leaves.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "models/inkling2/manifest.h"

namespace flyx {
class ModelFile;
}

namespace flyx::models::inkling2 {

struct PhysicalLayerSpec {
  int physical_layer = 0;
  bool is_swa = false;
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
  int moe_lora_rank = 0;
  std::vector<uint16_t> expert_prior;  // optional trained routing prior counts [n_experts]
};

struct InklingTreeSpec {
  int hidden = 0;
  int vocab_padded = 0;    // rows of token_embd.weight / output.weight
  int vocab_unpadded = 0;  // logits width (head output)
  int core_start = 0;
  int core_end = 0;
  int n_passes = 0;
  int gate_rank = 0;
  int attn_res_block = 0;
  std::vector<PhysicalLayerSpec> layers;  // physical layers 0..n_phys-1
  uint64_t embed_bytes = 0;
  uint64_t head_bytes = 0;
  bool head_tied = false;
  int head_lora_rank = 0;
  std::vector<TapShape> taps;
  DrafterShape drafter;
  int extra_k_max = 0;
  int extra_cx = 0;
  int extra_ckv = 0;
  bool extra_q8_gemm = false;
};

// Read an Inkling-2-Mini tree spec directly from a GGUF ModelFile (metadata + tensor byte sizes).
bool read_inkling_tree_spec(const ModelFile& file, InklingTreeSpec* out, std::string* err = nullptr);

// Convert an existing Layout (models/inkling2/manifest.h) into an InklingTreeSpec for regression tests.
InklingTreeSpec spec_from_layout(const Layout& layout);

// Build the nested ModuleNode tree for Inkling-2-Mini.
interfaces::ModuleNode build_inkling_model_tree(const InklingTreeSpec& spec);

// Compute one visit's workspace ops (loop control, attention, moe) directly from shared op-sizing formulas.
std::vector<interfaces::WorkspaceOp> inkling_visit_workspace_ops(const VisitShape& v, int hidden, int rows,
                                                                 bool prefill, bool per_layer_moe_stage_dtype = false);

// Traverse a model tree for `request` and emit a ResourceManifest + provenance + per-step CPU/GPU compute splits.
// When `placement` is provided, rules attach to tree nodes and inherit down subtrees; objects placed at
// ObjectLocation::host_compute are split out of GPU StepUses into StepComputeSplit::cpu_objects so the walk never
// pulls them.
interfaces::GeneratedManifest generate_manifest(const interfaces::ModuleNode& tree,
                                                const interfaces::ManifestRequest& request,
                                                const interfaces::ManifestGenOptions& options = {},
                                                const interfaces::TreePlacementSpec* placement = nullptr);

}  // namespace flyx::models::inkling2
