// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Qwen4 (qwen4exp / qwen4_moe GGUF) trunk as a ModelTree, and its no-spec resource manifests (prefill passes and
// plain decode rounds), model-private.
//
// Decoder's model_tree / generate_tree_manifest / resource_manifest overrides return these: read_qwen4_trunk,
// read_qwen4_round and build_qwen4_model_tree once from what open() built (Qwen4ManifestSource holds the three), and
// generate_qwen4_manifest per request.
//
// Where each attention visit's K/V lives is the bound session's K/V geometry (ManifestRequest::kv_geometry: its caches'
// kv_cap, rows_cap and wide_rows, and each target cache's home as the backend placed it), read per target cache: the
// ABI 90 cache ordinal (flyx_seq_layout's per-cache arrays, CUDA alloc_state's target_ord_of), the place of the layer's
// K/V state among the description's non-draft K/V states, never the mixer's place (GDN layers count there).  One
// session may mix homes.  A paged cache's K/V is two kv_exact objects of kv_cap slots; the session's own arena (a
// session that does not own the paged K/V) and a hosted QSA cache are no object.  A missing geometry, one of another
// shape, a tiered or unknown home refuse the manifest, the reason in ResourceManifest::refusal.
//
// One tree layer per program layer, the same grouping as the CUDA backend's weight_layers
// (backends/cuda/runtime/offload/layer_ring.cpp): its dense part is the layer's PLE weights (key, value, conv and
// norms; the table apart), the HC attention mix, the mixer (GDN or attention with its indexer), the HC FFN mix and the
// FFN's dense weights (router, shared expert); its routed experts are expert_group objects.  The head object holds
// output_hc's COLLAPSE weights beside the head's own (weight_layers puts the COLLAPSE in the head's layer; it runs in
// the head's step).  No trunk weight stays outside the manifest but the PLE table.  Outside the manifest, and reported
// apart by reconcile_qwen4_manifest, which only checks and names each payer:
//   - the PLE table (host, disk or hybrid by placement; on the card at FLYX_PLE_GPU; never a manifest object);
//   - the GDN, indexer and PLE states (FLYX_STATE_GDN/INDEXER/PLE): unpaged, priced by flyx_seq_size.unpaged_*;
//   - the hyper-connection residual (streams x hidden per row): the pass's hc_wide/hc_inject buffers (and a round's
//     hc_norm; a pass's sits in its steps' generic workspace);
//   - an attention visit's K/V the session does not page (its arena, or a hosted QSA cache);
//   - a decode round's CUDA graph: its room is flyx_seq_size.unpaged_device's, so no graph object (one payer).
// No ShortConv or recurrent_state objects are declared for them, and no 2-bit draft K/V.
// The GDN, indexer and PLE states, and a hosted QSA cache's K and V, are the manifest's fixed objects instead
// (ResourceManifest::fixed_objects: identity and floor only, never planned, mapped or priced; the session's own quote
// is their one payer), which reconcile_qwen4_manifest holds one to a state, with its layer's visit and floor.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "flyx/backend_abi.h"

namespace flyx::models::qwen4exp {

// One trunk layer as the prefill program runs it: [PLE] [HC mix] mixer [HC scatter] [HC mix] FFN [HC scatter].
struct TrunkLayer {
  int layer = 0;
  int ple = -1, hc_attn_mix = -1, mixer = -1, hc_attn_scatter = -1, hc_ffn_mix = -1, ffn = -1, hc_ffn_scatter = -1;
  bool attention = false;  // the mixer is FLYX_BLOCK_ATTN; false: FLYX_BLOCK_GDN
  bool qsa = false;        // attention with an indexer (QSA)
  bool moe = false;        // the FFN is FLYX_BLOCK_MOE; false: FLYX_BLOCK_MLP
  // Description weight indices, each claimed once in the whole trunk.
  std::vector<int> mixer_weights;   // HC attention mix + mixer (+ indexer)
  std::vector<int> ffn_weights;     // HC FFN mix + FFN dense (router, shared expert; an MLP's gate/up/down)
  std::vector<int> expert_weights;  // routed gate and up (or gate_up), down
  std::vector<int> ple_weights;     // the layer's PLE key/value/conv/norms (the table apart): its dense object's
  uint64_t mixer_bytes = 0, ffn_bytes = 0, expert_bytes = 0, ple_bytes = 0;
  // The layer's dense_weights object: PLE, mixer and FFN dense (the experts and the PLE table apart).
  uint64_t dense_bytes() const { return ple_bytes + mixer_bytes + ffn_bytes; }
  // Attention.
  int n_heads = 0, n_kv = 0, head_dim = 0, window = 0, kv_state = -1;
  // The ABI 90 target cache ordinal of kv_state: its place among the description's non-draft K/V states (the index of
  // its entry in the session's per-cache geometry).  -1 on a GDN layer.
  int kv_cache = -1;
  int index_heads = 0, index_dim = 0, index_group = 0, index_budget = 0, index_state = -1;
  int mixer_in = 0;  // rows of the mixer's input projections (q|k|v, or qkv|z|b|a)
  // The mixer's place among the description's mixers in block order (ATTN or REL_ATTN on a non-draft K/V, GDN): the
  // visit a paged K/V plane is bound to (CUDA alloc_state's kv_visit).  -1 when the block is not counted.
  int mixer_ordinal = -1;
  // GDN.
  int gdn_nk = 0, gdn_nv = 0, gdn_dk = 0, gdn_dv = 0, gdn_conv = 0, gdn_state = -1;
  // FFN.
  int n_experts = 0, top_k = 0, expert_inter = 0, shared_inter = 0, inter = 0;
  bool separate_gate_up = false;
  flyx_dtype expert_dtype = FLYX_DT_F32;  // gate's (or gate_up's); down may differ (expert_dtypes)
  std::vector<flyx_dtype> expert_dtypes;  // each routed tensor's
  std::vector<uint16_t> expert_prior;     // [n_experts] or empty
  // PLE.
  int ple_state = -1, ple_heads = 0, ple_row_width = 0;
};

struct Qwen4Trunk {
  int hidden = 0, vocab = 0;
  bool hc = false;
  int streams = 1, hc_rank = 0;
  int embed = -1, hc_expand = -1, output_hc = -1, head = -1;  // blocks
  std::vector<TrunkLayer> layers;
  std::vector<int> embed_weights, head_weights, output_hc_weights;
  uint64_t embed_bytes = 0, head_bytes = 0, output_hc_bytes = 0;  // head_bytes: the head's own (norm, w, adapter)
  // The head_weights object: output_hc's COLLAPSE and the head's own (a tied table is the embedding's).
  uint64_t head_object_bytes() const { return head_bytes + output_hc_bytes; }
  bool head_tied = false;
  flyx_dtype embed_dtype = FLYX_DT_F32, head_dtype = FLYX_DT_F32;
  int ple_table = -1;  // weight index of the PLE table, -1 without PLE
  uint64_t ple_table_bytes = 0;
  std::vector<int> unpaged_states;     // GDN, indexer and PLE state indices
  std::vector<int> unclaimed_weights;  // description weights no trunk block names (a drafter's, a vision encoder's)
  // [the description's target caches (non-draft K/V states) in ABI 90 order]: the trunk layer reading each, -1 for a
  // cache no trunk layer reads.  Its size is the count a session's per-cache geometry holds.
  std::vector<int> kv_cache_layer;
  bool q8_inputs = false;          // some trunk weight takes 8-bit inputs (FLYX_ACT_Q8 / MXFP8_Q8)
  int program_taps = 0, program_contexts = 0;  // TAP / CONTEXT nodes the program holds (no-spec: none)
  bool has_post_norm_tap = false;              // FLYX_NODE_TAP with FLYX_TAP_NORMED inside the head span
  // Unique feature taps in program order: after_visits (0 = embed, v + 1 = visit v, layers.size() = head), normed.
  struct ProgramTap {
    int after_visits = 0;
    bool normed = false;
  };
  std::vector<ProgramTap> taps;
  // The description's states (flyx_model_desc::states, by index), as read: the fixed objects' floors are theirs.
  std::vector<flyx_state> states;
  // Set by read_qwen4_round: the no-spec round program runs this trunk's blocks, the head on every row, ACCEPT of
  // width 0 and COMMIT.  A decode manifest is refused without it.
  bool round_read = false;
  // The shared row workspace also serves draft context and verification.  MTP state (its K/V and hidden ring) stays
  // in the backend session; its weights are drafter_weights parts of the drafter node when mtp_parts
  // (drafters::mtp_weight_parts_refusal accepts its block), beside a block drafter's own parts.
  interfaces::op_sizing::GenericWorkspaceDims draft_workspace{};
  bool has_drafter = false;
  bool mtp_parts = false;  // the drafter node holds an MTP layer's parts: its context step maps the generic carve
};

// Read the trunk from a description and the prefill program open() built for it.  Refuses (false, *err) a program
// that is not Qwen4's shape, a block field this reader does not claim (adapters, loops, ShortConv), a routed tensor
// whose bytes do not split evenly over its experts, or a weight claimed twice (the head's tied table aside).
bool read_qwen4_trunk(const flyx_model_desc& desc, std::span<const flyx_node> prefill_program, Qwen4Trunk* out,
                      std::string* err = nullptr);

// Read the no-spec round program open() built (round_program(0, d, false)) against a trunk read_qwen4_trunk filled
// from the same open: every trunk block run in the prefill program's order (arg0 = arg1 = 0), the head on every row
// (arg0 = 0), ACCEPT of width 0, COMMIT, and nothing else (no DRAFT, GIVEN, TAP or CONTEXT).  Sets
// trunk->round_read; refuses (false, *err) anything else and leaves round_read false.
bool read_qwen4_round(const flyx_model_desc& desc, std::span<const flyx_node> round_program, Qwen4Trunk* trunk,
                      std::string* err = nullptr);

// The ModelTree: embed, sequence of layers (mixer: attention or gdn node; FFN: moe with packed expert leaves, or
// mlp), head.  K/V exact on attention visits only (visit = layer), without the rebuildable 2-bit draft.
interfaces::ModuleNode build_qwen4_model_tree(const Qwen4Trunk& trunk, const flyx_model_desc* desc = nullptr);

// Where an attention visit's K/V lives, as the session's geometry places its cache.
enum class Qwen4KvHome : uint8_t {
  none,           // a GDN layer: no K/V
  paged_object,   // KvHome::paged: two kv_exact objects (K, V) of the manifest, bound by the session as its planes
  session_arena,  // KvHome::arena: the session's own device allocation (it does not own the paged K/V): no object
  hosted_qsa,     // KvHome::hosted_qsa: device cells in the session's arena, every position in host memory: no object
};

struct Qwen4Manifest {
  // A refused request: gen.manifest.refusal holds the first reason, no objects and no steps.
  interfaces::GeneratedManifest gen;
  std::shared_ptr<const interfaces::SessionKvGeometry> geometry;  // the request's (the session's caches)
  std::vector<Qwen4KvHome> kv_home;        // [layers], as the geometry places each attention visit's cache
  std::vector<std::string> estimates;      // values priced by formula, not checked against the backend
  uint64_t hc_pass_carry_bytes = 0;        // hc_wide + hc_inject of one pass or round, + a round's hc_norm (arena)
  std::vector<int> unpaged_states;         // as Qwen4Trunk::unpaged_states: flyx_seq_size.unpaged_* prices them
  bool refused() const { return !gen.manifest.refusal.empty(); }
  const std::string& reason() const { return gen.manifest.refusal; }
};

// The model-global generic workspace (WorkspaceOpKind::generic) of one pass of `rows`, as an estimate: scratch,
// PLE rows, index projection, post_raw, MoE buffers and the three slots (backends/cuda/runtime/state.cpp:
// carve_prefill_workspace).  Items name each piece; `exact` lists nothing (every piece is an estimate).
interfaces::WorkspaceOp qwen4_generic_workspace(const Qwen4Trunk& trunk, int rows, bool prefill);

// The floor, in bytes, of the session state `st` as a fixed object (ResourceObject::fixed): the committed content its
// ABI layout names, in float32 as both backends keep it (CUDA alloc_state and checkpoint_slot_bytes, cpu_ref's
// recurrent state): a gated delta net's state [nv][dv][dk] and convolution window [conv - 1][2 nk dk + nv dv], a PLE
// history's conv - 1 rows of channels and its width token IDs.  0 for an indexer's keys and a K/V cache, whose store
// (precision, grouping, a hosted store's packing) is the backend's alone, and for every other kind.
uint64_t fixed_state_floor_bytes(const flyx_state& st);

// The manifest of a bound session (request.kv_geometry), Mode A (one step a layer visit), pass by pass or layer by layer:
//   - prefill: the request's rows in passes from pos_begin (0: a fresh prompt; > 0: a continuation), K/V written at
//     the absolute positions [pos_begin, pos_begin + rows);
//   - decode: one row without a drafter, or the verification rows of an attached drafter.  pos_begin
//     > 0 is the live position the round writes; pos_begin = 0 is the capacity case, the round at the context's end.
// req.context is the request's capacity (core: max(max_ctx, pos_begin + rows)).  A paged cache is two kv_exact
// objects of the geometry's kv_cap slots (KvCache's bound sizing), so every manifest of one session names the same
// objects (keys and bytes); its arena and a hosted QSA cache are none, and no graph object is declared.  The geometry
// is refused (interfaces::kv_geometry_refusal, then Qwen4's): missing, a cache count other than the description's
// target caches, a cache no trunk layer reads, a tiered cache, a hosted QSA cache without an indexer, a paged cache bound
// to another visit, or a prefill slice wider than a hosted QSA cache's ring (rows_cap).  req.kv_draft only allows a 2-bit
// draft (none is declared); req.kv_indexed, Mode B, speculation without a drafter, or a
// decode round program not read refuse it.  The tree is never copied: what the session holds itself is left out of the
// generated manifest.  Each QSA layer's own selection (its group and token budget, a native KvIndexerSpec, layers of
// different budgets apart) is named on its visit's steps (ResourceManifest::kv_indexers, ResourceStep::kv_indexer),
// whatever its cache's home, and a paged full-context cache's exact K/V uses state the positions the step's rows read
// in place (read_in_place_bytes) once they read fewer than they see.  No 2-bit draft is declared for it.
// Every GDN, indexer and PLE state of the trunk, and each hosted QSA cache's K and V, is a fixed object of the session
// (ResourceManifest::fixed_objects, owner its layer's visit, key scoped to req.session_id): GDN state and PLE history
// recurrent_state parts 0 and 1, a hosted cache's K and V kv_exact parts 0 and 1 (the identity its paged planes would
// have), an indexer's keys kv_exact part 2; the same objects whatever the phase, pass or paged_kv mode (none of them is
// ever in the slots).  The manifest is refused when they do not stand (interfaces::fixed_objects_refusal) or when
// their floor is past the geometry's own quote (interfaces::fixed_objects_quote_refusal).
Qwen4Manifest generate_qwen4_manifest(const interfaces::ModuleNode& tree, const Qwen4Trunk& trunk,
                                      const interfaces::ManifestRequest& request,
                                      const interfaces::ManifestGenOptions& options,
                                      const interfaces::TreePlacementSpec* placement = nullptr);

// Facts that only account a generated manifest, read after open (the PLE table).
struct Qwen4LedgerFacts {
  std::optional<int> ple_placement;  // FLYX_PLE_GPU/HOST/DISK/HYBRID as resolved (AUTO is not resolved)
  uint64_t ple_hot_bytes = 0;        // the hybrid row cache
};

// One line of the ledger: what the manifest leaves out (or holds), and who already pays for it.
struct Qwen4LedgerEntry {
  std::string what;
  uint64_t bytes = 0;  // the model's count; with known = false the backend's alone (the payer names where)
  bool known = true;
  std::string payer;
};

struct Qwen4Ledger {
  bool ok = false;
  std::string reason;                      // the first refusal
  std::vector<std::string> missing_facts;  // Qwen4LedgerFacts not given
  std::vector<Qwen4LedgerEntry> entries;
  uint64_t fixed_device_bytes = 0;         // the PLE table on the card at FLYX_PLE_GPU (no trunk weight is fixed)
  uint64_t ple_table_host_bytes = 0;       // interfaces::ple_host_bytes of the placement
};

// Check a generated manifest against its trunk and geometry -- each layer's dense_weights object holds that layer's
// PLE, mixer and FFN dense bytes (Mode A: one object; leaf mode: the mixer half's with the PLE, the FFN's apart), the
// head_weights object the head's with output_hc's, the expert_group objects the layer's experts; every paged K/V
// object holds kv_cap slots of the request's row (data plane, then the FP8 scales); no object for the rest, and no
// graph object -- and account every byte it leaves out, each with its payer, none counted twice (the round graph's
// room and the arena's K/V: unpaged_device).
Qwen4Ledger reconcile_qwen4_manifest(const Qwen4Manifest& manifest, const Qwen4Trunk& trunk,
                                     const interfaces::ManifestRequest& request, const Qwen4LedgerFacts& facts);

// The trunk and its tree, read and built once from what open() produced: what Decoder's overrides return.
class Qwen4ManifestSource {
 public:
  // The description, its prefill program and its no-spec round program (round_program(0, d, false)).  A trunk that
  // does not read is kept as the refusal of every manifest (tree() null); a round program that does not read refuses
  // decode manifests only.
  Qwen4ManifestSource(const flyx_model_desc& desc, std::span<const flyx_node> prefill_program,
                      std::span<const flyx_node> round_program);

  const interfaces::ModuleNode* tree() const { return refusal_.empty() ? &tree_ : nullptr; }
  const Qwen4Trunk& trunk() const { return trunk_; }
  const std::string& refusal() const { return refusal_; }

  // On the request's geometry (request.kv_geometry); a refusal in .manifest.refusal.
  interfaces::GeneratedManifest generate(const interfaces::ManifestRequest& request,
                                         const interfaces::ManifestGenOptions& options = {},
                                         const interfaces::TreePlacementSpec* placement = nullptr) const;
  interfaces::ResourceManifest manifest(const interfaces::ManifestRequest& request) const {
    return generate(request).manifest;
  }

 private:
  Qwen4Trunk trunk_;
  interfaces::ModuleNode tree_;
  std::string refusal_;      // the trunk's
  std::string round_error_;  // the round program's
};

}  // namespace flyx::models::qwen4exp
