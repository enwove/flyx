// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Reusable ModelTree construction and generic ResourceManifest generation shared across model architectures.
//
// Standard transformer / MoE architectures only need to build a nested ModuleNode tree (using ModelTreeBuilder) and
// call generate_tree_manifest(tree, req, opts, placement) with zero boilerplate. Architectures with custom cross-layer
// edges (e.g. Inkling-2's AttnRes bank, looped core passes, or pending ShortConv carry) supply a small ManifestHooks
// struct while sharing all object registration, KV/draft/recurrent span slicing, TreePlacementSpec resolution,
// host_compute splitting, and step emission.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"

namespace flyx::models::common {

// One logical visit unfolded from a ModuleNode tree (sequence, region, loop x iterations, or direct layer).
struct UnfoldedVisit {
  int visit = 0;
  int physical_layer = 0;
  int pass = 0;
  bool is_loop_body = false;
  bool is_loop_prelude = false;  // first visit of pass 0 inside a ModuleKind::loop node
  bool is_loop_next = false;     // first visit of pass > 0 inside a ModuleKind::loop node
  const interfaces::ModuleNode* layer_node = nullptr;
  const interfaces::ModuleNode* attn_node = nullptr;  // ModuleKind::attention or ModuleKind::gdn
  const interfaces::ModuleNode* ffn_node = nullptr;   // ModuleKind::moe or ModuleKind::mlp
  std::vector<int> layer_ancestors;
  std::vector<int> attn_ancestors;
  std::vector<int> ffn_ancestors;
  int active_loop_rank = 0;
  bool has_kv = false;
  interfaces::KvCache kv_spec{};
  bool has_kv_draft = false;
  interfaces::KvCache kv_draft_spec{};
  bool has_recurrent = false;
  interfaces::RecurrentState recurrent_spec{};
};

// Complete unfolded view of a ModuleNode tree in execution order.
struct UnfoldedTree {
  const interfaces::ModuleNode* embed_node = nullptr;
  std::vector<int> embed_anc;
  const interfaces::ModuleNode* head_node = nullptr;
  std::vector<int> head_anc;
  const interfaces::ModuleNode* drafter_node = nullptr;
  std::vector<int> drafter_anc;
  std::vector<UnfoldedVisit> visits;
  std::map<int, const interfaces::ModuleNode*> phys_layer_nodes;
  std::map<int, std::vector<int>> phys_layer_ancestors;
  int core_start_visit = -1;
};

// Cross-layer activation dataflow edges produced by an architecture (or defaulted to linear chain hidden[v]->hidden[v+1]).
struct ManifestDataflowEdges {
  std::vector<int> input_of;                      // [V]: hidden index read as visit v's primary input (default: v)
  std::vector<std::vector<int>> attn_extra_reads; // [V]: extra hidden indices read by visit v (Mode A & Mode B attn)
  std::vector<std::vector<int>> ffn_extra_reads;  // [V]: extra hidden indices read by FFN/MoE in Mode B
  std::vector<int> head_extra_reads;              // extra hidden indices read by head before hidden[V]
  bool has_pending_post_conv = false;             // decode-only pending post-conv hidden buffer per visit
  bool ffn_updates_recurrent_state = false;       // Mode B FFN/MoE also writes visit's recurrent state
};

// Optional architecture hooks for generate_tree_manifest(). Every callback is optional; leaving ManifestHooks
// default-constructed handles standard dense or MoE decoder models with linear residuals out of the box.
struct ManifestHooks {
  // Populate non-linear residual/loop edges and recurrent/pending flags.
  std::function<void(const UnfoldedTree&, const interfaces::ManifestRequest&, ManifestDataflowEdges*)> compute_edges;

  // Optional workspace sizing overrides (default: call node->scratch_fn(rows, prefill)).
  std::function<std::vector<interfaces::WorkspaceOp>(const UnfoldedVisit&, int rows, bool prefill, bool leaf_mode,
                                                     const interfaces::ManifestGenOptions&)>
      attn_workspace_ops;
  std::function<std::vector<interfaces::WorkspaceOp>(const UnfoldedVisit&, int rows, bool prefill, bool leaf_mode,
                                                     const interfaces::ManifestGenOptions&)>
      ffn_workspace_ops;

  // Optional intra-layer carry bytes for Mode A (layer_visit) steps (default: layer_node->carry_fn or 0).
  std::function<uint64_t(const UnfoldedVisit&, int rows, bool prefill)> mode_a_carry_bytes;

  // Optional adjustment to head step workspace ops (e.g., adapter projections on the last slice).
  std::function<void(int rows, bool prefill, bool is_last_slice, std::vector<interfaces::WorkspaceOp>& ops)>
      adjust_head_workspace_ops;

  // Optional override for drafter_context step workspace ops.
  std::function<std::vector<interfaces::WorkspaceOp>(const interfaces::ModuleNode& tree,
                                                     const interfaces::ModuleNode& drafter, int rows)>
      drafter_context_workspace_ops;

  // Display label for recurrent state objects (e.g. "ShortConv" or "GDN state").
  std::string recurrent_state_label = "State";
};

// Lightweight builder for assembling nested ModuleNode trees with consistent sequential IDs and standard ports/leaves.
class ModelTreeBuilder {
 public:
  interfaces::ModuleNode make_node(std::string name, interfaces::ModuleKind kind, int physical_layer = -1,
                                   int expert_index = -1);

  interfaces::ModuleNode make_embed(int hidden, int vocab_padded, uint64_t bytes,
                                    flyx_dtype dtype = FLYX_DT_GGML_Q8_0,
                                    interfaces::ScratchSizingFn scratch_fn = {});

  // bytes: the head object's own (a tied head's leave the embedding's table out); tied: its step reads that table
  // whole, through the one embed object.
  interfaces::ModuleNode make_head(int hidden, int vocab_unpadded, uint64_t bytes, bool tied, int lora_rank,
                                   bool has_q8_gemm, flyx_dtype dtype = FLYX_DT_GGML_Q8_0,
                                   interfaces::ScratchSizingFn scratch_fn = {});

  // Append E packed ModuleKind::expert leaf children to `moe`, sharing packed_group_id = physical_layer.
  // Optional `expert_prior` (length E) seeds each expert leaf's `prior_heat` from the model's trained routing prior.
  void add_packed_experts(interfaces::ModuleNode& moe, int physical_layer, const std::string& layer_prefix,
                          int n_experts, int top_k, uint64_t total_expert_bytes, flyx_dtype dtype,
                          std::span<const uint16_t> expert_prior = {});

  // Attach kv_exact (and optional rebuildable 2-bit kv_draft on global layers) to an attention leaf.
  static void add_kv_states(interfaces::ModuleNode& attn, const interfaces::KvCache& exact_kv,
                            bool attach_rebuildable_draft_2bit = true);

  // Attach a persistent recurrent state (ShortConv, GDN, etc.) to a layer leaf.
  static void add_recurrent_state(interfaces::ModuleNode& attn, std::string name,
                                  const interfaces::RecurrentState& state);

  int next_id() const { return next_id_; }

 private:
  int next_id_ = 0;
};

// Utility: find first direct child of `node` with matching kind (nullptr if none).
const interfaces::ModuleNode* find_child(const interfaces::ModuleNode& node, interfaces::ModuleKind kind);

// Utility: sum bytes across all WeightBlocks directly attached to `node`.
uint64_t sum_node_weight_bytes(const interfaces::ModuleNode& node);

// Unfold a ModuleNode tree into execution-order visits (expanding sequence/region/loop nodes).
UnfoldedTree unfold_model_tree(const interfaces::ModuleNode& tree);

// Generic ModelTree -> ResourceManifest generator with provenance, TreePlacementSpec resolution, and StepComputeSplit.
interfaces::GeneratedManifest generate_tree_manifest(const interfaces::ModuleNode& tree,
                                                     const interfaces::ManifestRequest& req,
                                                     const interfaces::ManifestGenOptions& opts = {},
                                                     const interfaces::TreePlacementSpec* placement = nullptr,
                                                     const ManifestHooks* hooks = nullptr);

}  // namespace flyx::models::common
