// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Reusable ModelTree construction and generic ResourceManifest generation shared across model architectures.
//
// Standard transformer / MoE architectures only need to build a nested ModuleNode tree (using ModelTreeBuilder) and
// call generate_tree_manifest(tree, req, opts) with zero boilerplate. Architectures with custom cross-layer
// edges (e.g. Inkling-2's AttnRes bank, looped core passes, or pending ShortConv carry) supply a small ManifestHooks
// struct while sharing all object registration, KV/draft/recurrent span slicing, and step emission.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"

namespace flyx::models::common {

// The sizing arithmetic every tree's workspace and state formulas share: a count as bytes (a negative one as 0), and
// a buffer rounded up to the backend's buffer alignment (op_sizing::kBufferAlignBytes).
namespace sizing {
inline uint64_t u(int64_t v) { return v > 0 ? uint64_t(v) : 0; }
inline uint64_t align256(uint64_t b) {
  return interfaces::op_sizing::align_up(b, interfaces::op_sizing::kBufferAlignBytes);
}
}  // namespace sizing

// A feature tap a drafter reads, as the `part` of its ModuleKind::drafter input port encodes it: the rows after
// `after_visits` visits (0: the embedding's output), through the output norm where `normed` (then in the head's step).
struct FeatureTap {
  int after_visits = 0;
  bool normed = false;
};
inline int encode_feature_tap(int after_visits, bool normed) { return after_visits * 2 + (normed ? 1 : 0); }
inline FeatureTap decode_feature_tap(int part) { return {part / 2, (part & 1) != 0}; }

// One slot's row in each plane of an exact K/V object (K or V): the data plane, then the row factors (one float per
// K/V head; none in binary16).  The backend's KvRef holds one pointer per plane.
struct KvPlaneRows {
  uint64_t data = 0;
  uint64_t scale = 0;
};
inline KvPlaneRows kv_plane_rows(int n_kv, int head_dim, kv_storage::KvFormat fmt) {
  return {kv_storage::row_bytes(n_kv, head_dim, fmt), kv_storage::scale_row_bytes(n_kv, fmt)};
}

// One logical visit unfolded from a ModuleNode tree (sequence, region, loop x iterations, or direct layer).
struct UnfoldedVisit {
  int visit = 0;
  int physical_layer = 0;
  int pass = 0;
  bool is_loop_prelude = false;  // first visit of pass 0 inside a ModuleKind::loop node
  bool is_loop_next = false;     // first visit of pass > 0 inside a ModuleKind::loop node
  const interfaces::ModuleNode* layer_node = nullptr;
  const interfaces::ModuleNode* attn_node = nullptr;  // ModuleKind::attention or ModuleKind::gdn
  const interfaces::ModuleNode* ffn_node = nullptr;   // ModuleKind::moe or ModuleKind::mlp
  int active_loop_rank = 0;
  bool has_kv = false;
  int kv_cache = -1;  // its place in SessionKvGeometry::cache_home: a description lists its caches as its visits hold them
  interfaces::KvCache kv_spec{};
  bool has_kv_draft = false;
  interfaces::KvCache kv_draft_spec{};
  bool has_recurrent = false;
  interfaces::RecurrentState recurrent_spec{};
  // The visit whose kv_exact this visit's attention reads, holding none of its own (ModelTreeBuilder::add_kv_source);
  // -1: its own, or none.
  int kv_source_visit = -1;
};

// Complete unfolded view of a ModuleNode tree in execution order.
struct UnfoldedTree {
  const interfaces::ModuleNode* embed_node = nullptr;
  const interfaces::ModuleNode* head_node = nullptr;
  const interfaces::ModuleNode* drafter_node = nullptr;
  std::vector<UnfoldedVisit> visits;
  int kv_caches = 0;  // the visits that hold one
  std::map<int, const interfaces::ModuleNode*> phys_layer_nodes;
  int core_start_visit = -1;
};

// Cross-layer activation dataflow edges produced by an architecture (or defaulted to linear chain hidden[v]->hidden[v+1]).
struct ManifestDataflowEdges {
  std::vector<int> input_of;                      // [V]: hidden index read as visit v's primary input (default: v)
  std::vector<std::vector<int>> attn_extra_reads; // [V]: extra hidden indices read by visit v
  std::vector<int> head_extra_reads;              // extra hidden indices read by head before hidden[V]
  bool has_pending_post_conv = false;             // decode-only pending post-conv hidden buffer per visit
};

// Optional architecture hooks for generate_tree_manifest(). Every callback is optional; leaving ManifestHooks
// default-constructed handles standard dense or MoE decoder models with linear residuals out of the box.
struct ManifestHooks {
  // Populate non-linear residual/loop edges and recurrent/pending flags.
  std::function<void(const UnfoldedTree&, const interfaces::ManifestRequest&, ManifestDataflowEdges*)> compute_edges;

  // Optional workspace sizing overrides (default: call node->scratch_fn(rows, prefill)).
  std::function<std::vector<interfaces::WorkspaceOp>(const UnfoldedVisit&, int rows, bool prefill,
                                                     const interfaces::ManifestGenOptions&)>
      attn_workspace_ops;
  std::function<std::vector<interfaces::WorkspaceOp>(const UnfoldedVisit&, int rows, bool prefill,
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
  // One past the highest physical layer of the nodes made so far (0: none).
  int layers() const { return layers_; }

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

  // Declare that an attention leaf reads the kv_exact of physical layer `source_layer`'s attention (an input port:
  // it holds no cache and writes none).  Its visit's steps read the planes of the last visit of that layer before it.
  static void add_kv_source(interfaces::ModuleNode& attn, const interfaces::KvCache& source_kv, int source_layer);

  // Attach a persistent recurrent state (ShortConv, GDN, etc.) to a layer leaf.
  static void add_recurrent_state(interfaces::ModuleNode& attn, std::string name,
                                  const interfaces::RecurrentState& state);

  // Attach a dense_weights block (a module's projections, norms and adapters, one object of its layer).
  static void add_dense_weights(interfaces::ModuleNode& node, std::string name, uint64_t bytes,
                                flyx_dtype dtype = FLYX_DT_BF16, int part = 0);

  // Attach a drafter K/V cache ("drafter K/V i", part i its drafter ordinal: core/interfaces/drafter_kv.h):
  // `layers` caches stacked in one plane (a DFlash2's or DSpine's layers, following req.kv_format when `allow_scaled`
  // is true; a DSpark layer's binary16 alone), of `window` rows (0: full context).
  static void add_drafter_kv_state(interfaces::ModuleNode& drafter, int n_kv, int head_dim, int window, int layers,
                                   int ordinal, bool allow_scaled = false);

  // Declare a feature tap the drafter reads (encode_feature_tap in the port's part).
  static void add_feature_tap_input(interfaces::ModuleNode& drafter, std::string name, int hidden, int after_visits,
                                    bool normed);

  // Attach one drafter_weights block per drafter weight part (part = its index), in `dtype`.  Part: any type with
  // the fields of drafters::DrafterWeightPart the manifest reads (name, bytes, read_by_context, context_may_wait,
  // context_reads_target_head, draft_reads_target_head, draft_embed_read, context_embed_read,
  // sparse_read_bytes_per_step, draft_step_bytes, draft_head_bytes, draft_head_rows).
  template <class Part>
  static void add_drafter_weight_blocks(interfaces::ModuleNode& drafter, const std::vector<Part>& parts,
                                        flyx_dtype dtype) {
    for (size_t k = 0; k < parts.size(); ++k) {
      interfaces::WeightBlock w;
      w.name = parts[k].name;
      w.kind = interfaces::ObjectKind::drafter_weights;
      w.bytes = parts[k].bytes;
      w.dtype = dtype;
      w.part = int(k);
      w.read_by_context = parts[k].read_by_context;
      w.context_may_wait = parts[k].context_may_wait;
      w.context_reads_target_head = parts[k].context_reads_target_head;
      w.draft_reads_target_head = parts[k].draft_reads_target_head;
      w.embed_read = parts[k].draft_embed_read;
      w.context_embed_read = parts[k].context_embed_read;
      w.sparse_read_bytes_per_step = parts[k].sparse_read_bytes_per_step;
      w.draft_step_bytes = parts[k].draft_step_bytes;
      w.draft_head_bytes = parts[k].draft_head_bytes;
      w.draft_head_rows = parts[k].draft_head_rows;
      drafter.weights.push_back(std::move(w));
    }
  }

 private:
  int next_id_ = 0;
  int layers_ = 0;
};

// Utility: find first direct child of `node` with matching kind (nullptr if none).
const interfaces::ModuleNode* find_child(const interfaces::ModuleNode& node, interfaces::ModuleKind kind);

// Utility: a layer's mixer (its ModuleKind::attention child, else its ModuleKind::gdn one) and FFN (its
// ModuleKind::moe child, else its ModuleKind::mlp one); nullptr where it has none.
const interfaces::ModuleNode* layer_mixer(const interfaces::ModuleNode& layer);
const interfaces::ModuleNode* layer_ffn(const interfaces::ModuleNode& layer);

// Utility: sum bytes across all WeightBlocks directly attached to `node`.
uint64_t sum_node_weight_bytes(const interfaces::ModuleNode& node);

// A block drafter's prefill context step workspace (one "context" op): its context inputs and K/V rows (at least the
// tree's GDN-sized carve, tree.dims.gdn_nk / gdn_nv), the target's normed rows, the stage-tap rows of a drafter that
// stacks them (dims.lora_rank) and the GEMM staging of `rows` over `gemm_k` inputs (8-bit inputs where `q8_gemm`).
std::vector<interfaces::WorkspaceOp> drafter_context_workspace_ops(const interfaces::ModuleNode& tree,
                                                                   const interfaces::ModuleNode& drafter, int rows,
                                                                   int gemm_k, bool q8_gemm);

// Unfold a ModuleNode tree into execution-order visits (expanding sequence/region/loop nodes).
UnfoldedTree unfold_model_tree(const interfaces::ModuleNode& tree);

// Generic ModelTree -> ResourceManifest generator (one step per layer visit per sub-batch).
interfaces::GeneratedManifest generate_tree_manifest(const interfaces::ModuleNode& tree,
                                                     const interfaces::ManifestRequest& req,
                                                     const interfaces::ManifestGenOptions& opts = {},
                                                     const ManifestHooks* hooks = nullptr);

}  // namespace flyx::models::common
