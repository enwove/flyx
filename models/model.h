// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A model file as the engine hands it to a backend: the
// description (weights, per-sequence state, typed blocks; backend_abi.h) and
// its programs.  models/<arch> builds one from the file; nothing outside
// models/ knows an architecture.
#pragma once

#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "flyx/backend_abi.h"

namespace flyx::models {

// The most a model file's dimensions may be: far past any model's, and small enough that the products the
// descriptions take of two of them (heads * head_dim, the GDN's heads * dims) fit an int with room.  A file that gives
// more is not a model; without the bound a product that wraps round would pass every shape check against tensors of
// the wrapped size, and a backend would index by dimensions its weights do not have.
inline constexpr int kMaxWidth = 1 << 20, kMaxVocab = 1 << 24, kMaxLayers = 1 << 12, kMaxHeads = 1 << 12,
                     kMaxHeadDim = 1 << 14;

using interfaces::ModelOptions;

// The drafters the architectures here can have.  Only models/ knows them by
// name: the engine sees drafters by number and the round widths each offers
// (draft_widths).  DFlash2, DFlash, DSpark and DSpine (models/drafters/) draft a block at once, EAGLE-4 (there too) a
// step a draft from the target's taps.
enum class Drafter { kNone, kMtp, kDFlash2, kDSpark, kDSpine, kDFlash, kEagle4 };
const char* drafter_name(Drafter d);   // --drafter's word for it ("none" for kNone)
const char* drafter_title(Drafter d);  // its name in messages ("DFlash2", "DSpark")
Drafter drafter_named(std::string_view name);  // kNone when no drafter is called so
// A drafter of the target's taps the registry's one slot holds (models/drafters/registry.h): a block drafter or
// EAGLE-4.
bool is_tapped_drafter(Drafter d);
// A drafter whose trees beside its chains pay on attention-only targets (DFlash2's, DSpark's, EAGLE-4's), and on a
// target of gated delta nets too where `recurrent` (EAGLE-4's): drafted by default there.
bool drafts_trees_by_default(Drafter d, bool recurrent);
// Whether a target of these blocks drafts trees by default with these drafters (Model::draft_trees_by_default): one
// of them drafts_trees_by_default on it, `recurrent` where a block is a gated delta net (its tree recurrence runs a
// tree's rows), and the target verifies trees at all: none where a block reads a round's rows in their order
// (relative-position attention scores them as consecutive positions; a ShortConv, an attention's or an MoE's, folds
// them in order with no replay of a fork), which verifies chains only.  The drafters' own blocks are not the target's
// and never decide it.
bool target_drafts_trees_by_default(const std::vector<flyx_block>& blocks, const std::vector<Drafter>& drafters);
// How a drafter's adaptive rounds stop (flyx_program::stop_mode) and the verify checkpoints they stop at, by its kind:
// its round widths (Model::draft_widths), the most it drafts as trained, and whether the target's verify cost climbs
// steeply with the rows a round verifies (a sparse MoE: every row reads its own experts).  FLYX_STOP_NONE and no
// checkpoints where stopping does not pay.
struct DrafterStop {
  flyx_stop_mode mode = FLYX_STOP_NONE;
  std::vector<int> checkpoints;
};
DrafterStop drafter_stop(Drafter d, const std::vector<int>& widths, int max_drafts, bool verify_scales_with_width);
// What a drafter drafts a round, as its blocks say: the most as trained, and whether its block stretches past them up
// to a round's rows (DFlash2's block: one shared mask token every row) or drafts its block at most.
struct DrafterReach {
  int max_drafts = 0;
  bool stretch = false;
};
// The round widths a drafter of this kind and reach offers (Model::draft_widths), by whether the target's verify
// cost climbs steeply with the rows a round verifies.
std::vector<int> drafter_widths(Drafter d, DrafterReach reach, bool verify_scales_with_width);

// What a .flyx file says of its NVFP4 weights' inputs ("quant": {"activations": ...}; "" if nothing).
std::string declared_activations(const ModelFile& file);

// The drafters a model has: in its own file, or in drafter files beside it (ModelFile::add).
struct DrafterSources {
  bool mtp = false, mtp_beside = false;   // the model has an MTP layer; ... from a drafter file
  // its drafter of the target's taps (kDFlash2, kDFlash or kDSpark of DFlash2's block, kDSpine, kEagle4); kNone: none
  Drafter block = Drafter::kNone;
  bool block_beside = false;               // ... from a drafter file
  bool dspark_gguf = false;                // llama.cpp's DSpark GGUF beside it (its own block): kDSpark beside `block`
};

// The drafters a model holds, the MTP layer first: the one
// named; "all": every one it has; none named: every drafter given in a file of
// its own, and of the model file's own the MTP layer if it has one, else its
// block drafter (a file with both keeps the one measured faster on it, until
// choosing between them is measured there), the MTP layer alone without block drafters (ModelOptions::block_drafters);
// none when the options say so.  EAGLE-4 and a DSpark GGUF both given are refused unless one is named.
bool choose_drafters(const ModelOptions& o, const DrafterSources& has, std::vector<Drafter>* out, std::string* err);

// A norm a block does not have.
inline constexpr flyx_norm kNoNorm{-1, 0, 0.0, 0.0};

// Parameters for building a standard dense-decoder attention block via Tables::attn_block().
struct AttnBlockSpec {
  int hidden, n_heads, n_kv, head_dim, rot_dim;
  int gate;  // FLYX_GATE_NONE, FLYX_GATE_AFTER_Q, FLYX_GATE_PER_HEAD, or FLYX_GATE_SEPARATE ("attn.gate")
  double theta, norm_offset, eps;
  bool draft = false;
  bool qk_norm = true;  // false: no RMSNorm of each head's q and k (the block names none, weight -1)
  int mrope_section[3] = {0, 0, 0};  // 3D MRoPE sections (T, H, W); all 0 = standard 1D RoPE
  bool mrope_interleaved = false;
  bool bias = false;   // biases on q, k, v and o ("attn.q.bias" ...; gpt-oss)
  bool sinks = false;  // a learned sink logit per head ("attn.sinks"; gpt-oss)
  int window = 0;      // > 0: each query reads the window positions up to its own (its K/V state a ring of that size)
  // Gemma 4 (ABI 91): which dims the rotary turns (a flyx_rope_kind; FLYX_ROPE_PROPORTIONAL: its global layers',
  // FLYX_ROPE_INTERLEAVED: q and k rows as llama.cpp's GGUF stores them, ABI 133);
  // q.k's scale (0: 1 / sqrt(head_dim)); v is k's projection (no "attn.v"); each head's v normed without a weight;
  // o's output normed before the residual add ("attn.post_norm").
  int rope_kind = FLYX_ROPE_PLAIN;
  float scale = 0.f;
  bool v_from_k = false, v_norm = false, post_norm = false;
  // >= 0: the K/V state the block reads, another block's, which writes it: no k or v projection, no k norm (Gemma 4's
  // assistant's layers, its E models' later layers)
  int kv_from = -1;
};

// A LoRA adapter given beside the model (--lora; core/modelfile/peft_dir.cpp): global rank and scale plus optional
// per-linear overrides (rank_pattern / alpha_pattern) on the linears its description names ("attn.q", "mlp.down",
// "gdn.qkv": the target's, layer by layer), its tensors under the companion's names (ModelFile::companion_name),
// "target.L<i>.<linear>.lora_a" [rank, in] and ".lora_b" [out, rank], stored bf16, f16 or f32, their rows in Hugging
// Face's order.
struct CompanionLora {
  struct Entry {
    int rank = 0;
    int rank8 = 0;
    float scale = 1.f;
  };
  int companion = -1;  // -1: none
  int rank = 0;
  float scale = 1.f;
  int layers = 0;  // the layers it adapts: the last one's index + 1
  bool packed = false;
  std::unordered_map<std::string, Entry> modules;
  Entry for_linear(const std::string& name) const {
    if (const auto it = modules.find(name); it != modules.end()) return it->second;
    return {rank, 0, scale};
  }
  explicit operator bool() const { return companion >= 0; }
};
// The file's LoRA companion (none: companion -1).  Throws for more than one, an adapter on a linear not in `linears`
// (the architecture's that take one) or past `layers`, or a rank or scale out of range.
CompanionLora find_lora(const ModelFile& file, const std::set<std::string>& linears, int layers);
// Whether companion i is a LoRA adapter, which the architectures' own companion readers pass by.
bool is_lora_companion(const ModelFile& file, int i);

// The tables of a description, built from a file's tensors by name.
class Tables {
 public:
  using NameFn = std::function<std::string(const std::string&)>;

  explicit Tables(const ModelFile& file) : file_(&file) {}
  void add_view(const std::string& name, flyx_tensor_view view) {
    auto it = views_.emplace(name, view).first;
    it->second.name = it->first.c_str();
  }
  const flyx_tensor_view* tensor(const std::string& name) const {
    auto it = views_.find(name);
    return it == views_.end() ? file_->tensor(name) : &it->second;
  }
  bool has(const std::string& name) const { return tensor(name) != nullptr; }
  // A float32 vector the file does not hold, kept by the tables for as long as they live, as weight `name` (a
  // weightless norm's ones; never a copy of a file's tensor).  Throws where the file or the tables have the name.
  void add_f32(const std::string& name, std::vector<float> values);
  // Splits a llama.cpp merged matrix (`prefix + merged`, rows `[first | second]`) into two zero-copy row-range views
  // (`prefix + first`, `prefix + second`) when present, propagating any scalar per-tensor `.scale` view to both parts.
  // Throws if both merged and separate tensors exist, if a non-scalar scale tensor sits beside the merged matrix, or if
  // its row count does not equal first_rows + second_rows.
  void split_merged(const std::string& prefix, const char* merged, const char* first, int64_t first_rows,
                    const char* second, int64_t second_rows);
  // A weight of this shape (NVFP4: the logical [N, K], with its scales).
  // Asking for the same tensor twice gives the same index.  Throws when the
  // tensor is missing or has another shape.  Optional `ggml_scale_name` binds
  // a per-tensor or per-expert F32 scale to GGML weights (NVFP4 or requantized MoE experts, ABI 45).
  int weight(const std::string& name, std::vector<int64_t> shape, const std::string& ggml_scale_name = "");
  flyx_norm norm(const std::string& name, int64_t n, double offset, double eps) {
    return {weight(name, {n}), 0, offset, eps};
  }
  flyx_vnorm vnorm(int kind, const std::string& w_name, const std::string& b_name, int64_t n, double offset,
                   double eps) {
    const int wi = w_name.empty() ? -1 : weight(w_name, {n});
    const int bi = b_name.empty() ? -1 : weight(b_name, {n});
    return {kind, wi, bi, 0, offset, eps};
  }
  // Linear `name`'s adapter from `l` ("target.L3.attn.q": [out, in]), rank 0 where it has none (CompanionLora).
  // Packed adapters (patch-packed-1) store b transposed as B^T [rank, out] plus optional (.lora_a8, .lora_b8).
  flyx_lora lora(const CompanionLora& l, const std::string& name, int64_t out, int64_t in) {
    const int r = l.for_linear(name).rank;
    if (l.packed) return lora(l, name, {r, in}, {r, out});
    return lora(l, name, {r, in}, {out, r});
  }
  // The same with its lora_a and lora_b of these shapes: a routed expert stack's ("target.L3.moe.gate": a [rank, H]
  // the experts share and b [E, I, rank]; "moe.down": a [E, rank, I] and b [H, rank]).
  flyx_lora lora(const CompanionLora& l, const std::string& name, std::vector<int64_t> a, std::vector<int64_t> b);
  int state(const flyx_state& s);
  int block(const flyx_block& b);
  flyx_block& at(int i) { return blocks[size_t(i)]; }
  // Standard dense-decoder block builders shared across architectures.
  int embed_block(int hidden, int vocab, const NameFn& n);
  int head_block(int hidden, int vocab, int embed_block_idx, double norm_offset, double eps, const NameFn& n);
  int attn_block(const std::string& prefix, const AttnBlockSpec& s, const NameFn& n);
  int mlp_block(const std::string& prefix, int hidden, int inter, double norm_offset, double eps, const NameFn& n);
  // An MoE block with none of its optional parts: every weight, norm, block and state it may name is none, the kept
  // experts' weights are normalized and not scaled.  Its architecture gives it the weights and parts it has.
  static flyx_block moe_block(int hidden, int inter, int n_experts, int top_k);
  // How weights round their inputs: `how` (ModelOptions::activations) PREFILL[/DECODE], the inputs of passes of more
  // rows then of rounds (the same where left out): "" = each format's default, "exact" = the formats' own rounding in
  // every pass, "q8" = GGML blocks' 8 bits (their default), "nvfp4/bf16" (or "nvfp4") = every 2D NVFP4 weight takes
  // NVFP4 inputs in passes of more rows whatever the file and the device, "bf16" / "mxfp8" / "mxfp8/q8" = MXFP4
  // weights take bf16, MXFP8, or MXFP8 then 8 bits.  2D NVFP4 weights by default ("") take NVFP4 inputs in those
  // passes where `fp4_inputs` (the device computes them) and their K is a multiple of kNvfp4InputTile, whatever the
  // file declares, and bf16 ones otherwise; with any word but nvfp4 they take bf16 ones.  `declared` is what the file
  // says of its NVFP4 weights' inputs ("bf16", "nvfp4", or ""), checked for its form alone.  False with *err set for
  // anything else.
  bool set_activations(const std::string& how, const std::string& declared, bool fp4_inputs, std::string* err);
  // The K of a 2D NVFP4 weight whose inputs the W4A4 kernels round (their tiles of 128 values of K): a weight of
  // another K keeps bf16 inputs by default (finer).
  static constexpr int64_t kNvfp4InputTile = 128;

  std::vector<flyx_weight> weights;
  std::vector<flyx_state> states;
  std::vector<flyx_block> blocks;

 private:
  const ModelFile* file_;
  std::map<std::string, flyx_tensor_view> views_;  // model-owned names and slices of mapped directory tensors
  std::deque<std::vector<float>> owned_;            // add_f32's values (a deque: where they are stays)
  std::set<std::string> split_;                     // merged matrices whose parts are views already
  std::map<std::string, int> index_;
  bool exact_ = false;
  // Which 2D NVFP4 weights take NVFP4 inputs in passes of more rows (FLYX_ACT_NVFP4_BF16): none; those whose K is a
  // multiple of kNvfp4InputTile (the default on a device that computes them); all (asked for by name).
  enum class Nvfp4Inputs { kNone, kByK, kAll };
  Nvfp4Inputs nvfp4_inputs_ = Nvfp4Inputs::kByK;
  std::string mxfp4_inputs_;  // "bf16", "mxfp8", "mxfp8/q8": MXFP4 weights' inputs (FLYX_ACT_BF16, _MXFP8, _MXFP8_Q8)
};

// The engine's view of a model (core/interfaces/model.h) with the tables it is built from.
class Model : public interfaces::Model {
 public:
  const flyx_model_desc& desc() const override { return desc_; }
  int drafters() const override { return int(drafters_.size()); }
  const char* drafter_name(int d) const override { return models::drafter_name(drafters_[size_t(d)].kind); }
  const char* drafter_title(int d) const override { return models::drafter_title(drafters_[size_t(d)].kind); }
  const char* drafter() const override { return drafter_names_.c_str(); }
  std::vector<int> draft_widths(int d) const override;
  std::vector<int> adaptive_checkpoints(int d) const override { return stop(d).checkpoints; }
  flyx_stop_mode stop_mode(int d) const override { return stop(d).mode; }
  bool drafts_sequentially(int d) const override;
  int block_drafts(int d) const override;
  int trained_ctx() const override { return trained_ctx_; }
  bool widest_trees(int d) const override;
  bool draft_trees_by_default() const override { return draft_trees_by_default_; }
  kv_storage::KvFormat default_kv_format() const override { return default_kv_format_; }
  const interfaces::VisionAdapter* vision() const override { return vision_adapter_.get(); }
  std::shared_ptr<const interfaces::VisionAdapter> vision_shared() const override { return vision_adapter_; }
  std::vector<flyx_node> vision_program() const override { return vision_nodes_; }

 protected:
  explicit Model(const ModelFile& file) : tables_(file) {}
  int trained_ctx_ = 0;  // set by the architecture from its file
  // A drafter the model holds: its block, the most drafts it proposes in a round.
  void add_drafter(Drafter kind, int block, DrafterReach reach);
  void set_vision(std::unique_ptr<interfaces::VisionAdapter> adapter, std::vector<flyx_node> nodes) {
    vision_adapter_ = std::move(adapter);
    vision_nodes_ = std::move(nodes);
  }
  // desc() points into the tables from here on; call once they are complete.
  void finish(int hidden, int vocab);

  struct DrafterBlock {
    Drafter kind;
    int block;       // its FLYX_BLOCK_MTP / FLYX_BLOCK_DFLASH2 / FLYX_BLOCK_DSPINE / FLYX_BLOCK_DSPARK block
    int max_drafts;  // the most it proposes in a round as trained
    bool stretch;    // its block drafts past them, up to a round's rows (DrafterReach)
  };
  Tables tables_;
  std::vector<DrafterBlock> drafters_;
  std::shared_ptr<const interfaces::VisionAdapter> vision_adapter_;
  std::vector<flyx_node> vision_nodes_;
  kv_storage::KvFormat default_kv_format_ = kv_storage::KvFormat::fp8;  // default K/V format for global layers
  bool draft_trees_by_default_ = false;   // finish(): target_drafts_trees_by_default of its blocks and drafters
  bool verify_scales_with_width_ = false; // sparse-MoE targets whose verify cost climbs steeply with verify width

 private:
  DrafterStop stop(int d) const;
  flyx_model_desc desc_{};
  std::string drafter_names_ = "none";
};

// Look up an added/special token's ID by its exact text in the model file's tokenizer.added blob (-1 if absent).
int32_t find_added_token(const ModelFile& file, std::string_view content);

// The model in a file, by its architecture; null with *err set if the file
// cannot be read as one.
std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err);
// The architectures open() knows, as model files name theirs, whose GGUF files it reads (a Llama: .flyx only),
// another name for one of them included (qwen4moe: qwen4exp's model).
std::vector<std::string> architectures();
// The architectures open() opens with a vision projector (--mmproj).
std::vector<std::string> vision_architectures();
// The architecture whose model open() builds for a file of architecture `name` (`name` for an architecture it
// does not know): files of one model under two names (a target and its MTP layer's file) compare by it.  A name it
// knows is the table's own, which lasts; any other is `name` itself.
std::string_view canonical_architecture(std::string_view name);

}  // namespace flyx::models
