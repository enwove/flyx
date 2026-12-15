// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The Llama family from its model file: every layer attention + MLP; the layer
// math as block flags: no output gate, plain-weight RMSNorms (offset 0),
// rotary on the whole head.  Qwen3 (arch "qwen3") normalises each head's q and
// k before the rotary; Llama (arch "llama": MiniCPM5) does not, and its
// attention blocks name no q/k norm.  A .flyx file has the
// config in its header and the names python/convert writes; a GGUF file
// llama.cpp's metadata keys and tensor names, the same layout otherwise (Qwen3
// only: llama.cpp's converter reorders a Llama's q and k rows).  A Llama
// .flyx file may hold a DV drafter (models/dv.h; python/convert --dv), whose
// canvas runs this model's own attention and MLP blocks, and a .flyx file of
// either may hold the target's own adapters (a V-LoRA, python/convert --lora:
// the header's "lora" section), on every linear of every layer, in every pass.
// A model of either takes a DFlash2 or DSpine drafter made for it (models/drafters/):
// its taps and context nodes go into the programs here; DV still drafts alone.
#include "models/llama/llama.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "models/common/decoder_tree.h"
#include "models/drafters/registry.h"
#include "models/dv.h"
#include "models/gguf.h"
#include "models/layer_work.h"

namespace flyx::models::llama {
namespace {

using nlohmann::json;

struct Config {
  int hidden, layers, vocab, inter, n_heads, n_kv, head_dim;
  double theta, eps;
  int trained_ctx = 0;  // the context the model was made for (0: the file does not say)
  bool gguf = false;
};

// A tensor's name in a GGUF file, from the name python/convert gives it.
std::string gguf_name(const std::string& name) {
  if (const char* top = gguf_top_name(name)) return top;
  const size_t dot = name.find('.', 8);  // "target.L<i>."
  const std::string_view suffix = std::string_view(name).substr(dot + 1);
  const char* mapped = gguf_dense_layer_name(suffix, "ffn_norm.weight");
  if (!mapped) throw std::out_of_range("unknown Qwen3 GGUF tensor: " + name);
  return "blk." + name.substr(8, dot - 8) + "." + mapped;
}

void validate_config(const Config& f) {
  if (f.hidden <= 0 || f.layers <= 0 || f.vocab <= 0 || f.inter <= 0 || f.n_heads <= 0 || f.n_kv <= 0 ||
      f.head_dim <= 0 || f.n_heads % f.n_kv != 0 || f.head_dim % 2 != 0 || !(f.eps > 0) || !(f.theta > 0) ||
      f.hidden > kMaxWidth || f.inter > kMaxWidth || f.vocab > kMaxVocab || f.layers > kMaxLayers ||
      f.n_heads > kMaxHeads || f.head_dim > kMaxHeadDim)
    throw std::runtime_error("invalid Qwen3 or Llama model config dimensions");
}

Config read_gguf_config(const ModelFile& file) {
  const GgufDecoderBase b = read_gguf_decoder_base(file, /*allow_partial_rotary=*/false);
  Config f{};
  f.gguf = true;
  f.vocab = b.vocab;
  f.hidden = b.hidden;
  f.layers = b.blocks;
  f.inter = b.inter;
  f.n_heads = b.n_heads;
  f.n_kv = b.n_kv;
  f.head_dim = b.head_dim;
  f.theta = b.theta;
  f.eps = b.eps;
  f.trained_ctx = b.trained_ctx;
  validate_config(f);
  return f;
}

// The target's own adapters (ABI 43): the header's "lora" section, y = W x + scale b (a x) on every linear of every
// layer with one rank; rank 0: none.  The file names them among the parts a reader must not ignore ("requires",
// .flyx format 2), so that a build that would read the target without them refuses the file instead.
struct Lora {
  int rank = 0;
  float scale = 1.f;
};

Lora read_lora(const ModelFile& file) {
  const json& h = file.header();
  if (!h.is_object() || !h.contains("lora") || h.at("lora").is_null()) return {};
  const json& l = h.at("lora");
  bool required = false;
  if (h.contains("requires"))
    for (const auto& r : h.at("requires")) required = required || r == "lora";
  if (!required)
    throw std::runtime_error("lora: adapters the file does not require (\"requires\": [\"lora\"], .flyx format 2), "
                             "which a build without them would read as the plain model: convert the file again");
  Lora a;
  a.rank = l.at("rank").get<int>();
  a.scale = l.at("scale").get<float>();
  if (a.rank < 1 || !std::isfinite(a.scale) || a.scale == 0.f)
    throw std::runtime_error("lora: rank " + std::to_string(a.rank) + ", scale " + std::to_string(a.scale) +
                             " (a rank of 1 or more, a finite scale other than 0)");
  if (a.rank > kMaxHeadDim)  // bounded as a model's dimensions are (models/model.h)
    throw std::runtime_error("lora: rank " + std::to_string(a.rank) + ", past any model's (at most " +
                             std::to_string(kMaxHeadDim) + ")");
  return a;
}

Config read_config(const json& c) {
  Config f{};
  f.hidden = c.at("hidden");
  f.layers = c.at("layers");
  f.vocab = c.at("vocab");
  f.inter = c.at("inter");
  f.n_heads = c.at("n_heads");
  f.n_kv = c.at("n_kv");
  f.head_dim = c.at("head_dim");
  f.theta = c.at("rope_theta");
  f.eps = c.at("eps");
  f.trained_ctx = c.value("max_pos", 0);
  validate_config(f);
  return f;
}

class Llama final : public Model {
 public:
  explicit Llama(const ModelFile& file) : Model(file) {}
  bool build(const ModelFile& file, const ModelOptions& o, std::string* err);
  std::vector<flyx_node> prefill_program() const override;
  std::vector<flyx_node> round_program(int width, int d, bool given) const override;
  interfaces::LayerWork layer_work(const interfaces::LayerWorkInput& in) const override;
  bool layer_work_into(const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                       std::vector<interfaces::WorkStage>* stage_pool = nullptr) const override;
  interfaces::LayerWorkBranchPoints layer_work_branch_points(int layer_index,
                                                             const interfaces::LayerPlacementInput& placement,
                                                             int rows_max, int64_t ctx_max) const override;
  const interfaces::ModuleNode* model_tree() const override { return tree_.tree(desc(), tree_spec()); }
  interfaces::GeneratedManifest generate_tree_manifest(
      const interfaces::ManifestRequest& request, const interfaces::ManifestGenOptions& opts = {},
      const interfaces::TreePlacementSpec* placement = nullptr) const override {
    return tree_.manifest(desc(), tree_spec(), request, opts, placement);
  }
  interfaces::ResourceManifest resource_manifest(const interfaces::ManifestRequest& request) const override {
    return generate_tree_manifest(request).manifest;
  }

 private:
  void add_layers(std::vector<flyx_node>* p) const;

  int embed_ = -1, head_ = -1;
  std::vector<int> layers_;  // per layer: attention block, MLP block
  int dv_block_ = -1;        // DV, when it drafts
  drafters::DrafterRegistry drafters_reg_;
  // The tree's (models/common/decoder_tree.h): per layer its mixer and FFN, the embedding and the head.
  std::string tree_name_;
  std::vector<int> mixers_, ffns_;
  interfaces::ModelPassLayers tree_pass_;
  common::DecoderTree tree_;
  common::DecoderTreeSpec tree_spec() const {
    return {.name = tree_name_, .mixers = mixers_, .ffns = ffns_, .pass = tree_pass_, .paged_copy = false};
  }
};

bool Llama::build(const ModelFile& file, const ModelOptions& o, std::string* err) {
  const bool qwen3 = file.arch() == "qwen3", qk_norm = qwen3;  // Qwen3 normalises each head's q and k
  const char* family = qwen3 ? "Qwen3" : "Llama";
  // DV: in a Llama .flyx file of its own (python/convert --dv).
  const auto& header = file.header();
  const bool has_dv = header.contains("dv") && header.at("dv").is_object();
  if (has_dv && (qwen3 || GgufMeta::is(file))) return *err = "a DV drafter in a file that is not a Llama .flyx", false;
  // MiniCPM5-1B's next tokens move visibly with an FP8 cache (KL 0.0064, top-1 97.2%): binary16 unless
  // the caller asks for FP8.
  kv_fp8_by_default_ = qwen3;
  // llama.cpp's converter permutes a Llama's q and k rows for its interleaved rotary pairs, a layout no backend
  // reads; python/convert keeps the checkpoint's.
  if (GgufMeta::is(file) && !qwen3)
    return *err = "a Llama GGUF file (q and k rows in llama.cpp's interleaved order) is not read; convert the "
                  "checkpoint with python/convert",
           false;
  const Config c = GgufMeta::is(file) ? read_gguf_config(file) : read_config(file.header().at("config"));
  const Lora lora = GgufMeta::is(file) ? Lora{} : read_lora(file);
  // A PEFT adapter given beside the model (--lora): Hugging Face's rows, which are this family's in either format.
  const CompanionLora peft = find_lora(
      file, {"attn.q", "attn.k", "attn.v", "attn.o", "mlp.gate", "mlp.up", "mlp.down"}, c.layers);
  if (peft && lora.rank) return *err = "a LoRA adapter (--lora) beside a file with adapters of its own", false;
  if (peft && has_dv) return *err = "a LoRA adapter (--lora) beside a DV drafter", false;
  trained_ctx_ = c.trained_ctx;

  drafters::TargetSpec target{};
  target.arch = file.arch();
  target.hidden = c.hidden;
  target.vocab = c.vocab;
  target.layers = c.layers;
  target.gguf = c.gguf;

  std::vector<int> unclaimed;
  drafters_reg_.scan(file, target, /*mtp=*/nullptr, has_dv, &unclaimed);
  // a PEFT adapter beside the model (--lora) is no drafter: find_lora read it above
  unclaimed.erase(std::remove_if(unclaimed.begin(), unclaimed.end(), [&](int i) { return is_lora_companion(file, i); }),
                  unclaimed.end());
  if (!unclaimed.empty()) {  // a file beside the model that is no drafter of its: the family reads nothing else
    const int i = unclaimed.front();
    const json& ch = file.header().at("companions").at(size_t(i));
    if (ch.is_object() && ch.value("arch", "") == "clip")
      return *err = std::string("a ") + family + " model does not support a vision projector (--mmproj)", false;
    return *err = "companion file " + std::to_string(i + 1) + ": holds no drafter a " + family + " model takes", false;
  }

  std::vector<Drafter> drafters;
  if (!choose_drafters(o, drafters_reg_.sources(), &drafters, err, &passed_over_)) return false;
  drafters_reg_.validate_selected(file, drafters, target);
  // Only embedded DV requires exact reads independently of selection. Optional trees use the target's AUTO switch.
  file_drafts_trees_ = has_dv;
  draft_trees_by_default_ = std::any_of(drafters.begin(), drafters.end(),
                                        [](Drafter d) { return drafts_trees_by_default(d, false); });
  if (!tables_.set_activations(o.activations, declared_activations(file), o.fp4_inputs, err)) return false;

  const int H = c.hidden, layers = c.layers, V = c.vocab, I = c.inter;
  const int nh = c.n_heads, nkv = c.n_kv, hd = c.head_dim;
  const double eps = c.eps;
  auto n = [&](const std::string& name) { return c.gguf ? gguf_name(name) : name; };  // the file's name for a tensor
  Tables& T = tables_;
  // A linear's adapter: its a [rank, in] and b [out, rank] beside the linear's weight (python/convert --lora), bf16;
  // or the PEFT adapter's (--lora), none (rank 0) on a linear it leaves out.
  auto adapter = [&](const std::string& linear, int64_t out, int64_t in) {
    if (peft) return T.lora(peft, linear, out, in);
    const flyx_lora l{T.weight(linear + ".lora_a", {lora.rank, in}), T.weight(linear + ".lora_b", {out, lora.rank}),
                      lora.rank, lora.scale};
    for (int w : {l.a, l.b})
      if (T.weights[size_t(w)].t->dtype != FLYX_DT_BF16)
        throw std::runtime_error(std::string(T.weights[size_t(w)].t->name) + ": an adapter that is not bf16");
    return l;
  };
  const bool adapted = lora.rank || peft;
  embed_ = T.embed_block(H, V, n);
  head_ = T.head_block(H, V, embed_, 0.0, c.eps, n);
  target.embed = embed_;
  target.head = head_;
  AttnBlockSpec attn_spec{H, c.n_heads, c.n_kv, c.head_dim, c.head_dim, FLYX_GATE_NONE, c.theta, 0.0, c.eps};
  attn_spec.qk_norm = qk_norm;
  for (int i = 0; i < layers; ++i) {
    const std::string p = "target.L" + std::to_string(i) + ".";
    // A Llama names no q/k norms: a file with them is a Qwen3 checkpoint converted as a Llama.
    if (!qk_norm && (T.has(n(p + "attn.q_norm")) || T.has(n(p + "attn.k_norm"))))
      throw std::runtime_error(p + "attn: q/k norms in a Llama file (a Qwen3 checkpoint converted as Llama?)");
    layers_.push_back(T.attn_block(p, attn_spec, n));
    if (adapted) {
      flyx_attn_block& a = T.blocks[size_t(layers_.back())].attn;
      a.lora[0] = adapter(p + "attn.q", nh * hd, H);
      a.lora[1] = adapter(p + "attn.k", nkv * hd, H);
      a.lora[2] = adapter(p + "attn.v", nkv * hd, H);
      a.lora[3] = adapter(p + "attn.o", H, nh * hd);
    } else if (!c.gguf) {  // any of the seven linears' adapters: refused, never read as none
      for (const char* l : {"attn.q", "attn.k", "attn.v", "attn.o", "mlp.gate", "mlp.up", "mlp.down"})
        if (T.has(p + l + ".lora_a") || T.has(p + l + ".lora_b"))
          throw std::runtime_error(p + l + ": adapters without the header's lora section");
    }
    layers_.push_back(T.mlp_block(p, H, I, 0.0, c.eps, n));
    if (adapted) {
      flyx_mlp_block& f = T.blocks[size_t(layers_.back())].mlp;
      f.lora[0] = adapter(p + "mlp.gate", I, H);
      f.lora[1] = adapter(p + "mlp.up", I, H);
      f.lora[2] = adapter(p + "mlp.down", H, I);
    }
  }
  for (Drafter kind : drafters) {
#if FLYX_ENABLE_DV
    if (kind == Drafter::kDv) {
      dv::Target t;
      t.hidden = H;
      t.vocab = V;
      t.n_heads = nh;
      t.n_kv = nkv;
      t.head_dim = hd;
      t.inter = I;
      t.eps = eps;
      t.embed = embed_;
      t.head = head_;
      for (size_t i = 0; i < layers_.size(); i += 2) {
        t.attn.push_back(layers_[i]);
        t.mlp.push_back(layers_[i + 1]);
      }
      dv_block_ = dv::describe(T, file, t);
      add_drafter(Drafter::kDv, dv_block_, {T.at(dv_block_).dv.tree_width, false});
      continue;
    }
#endif
    DrafterReach reach;
    const int blk = drafters_reg_.attach(kind, file, T, target, /*mtp=*/nullptr, &reach);
    add_drafter(kind, blk, reach);
  }
  finish(H, V);
  // A Llama layer is attention + MLP: anything else is a bad file, refused
  // at open rather than priced wrong per layer. The hook re-checks kinds and
  // reads exact weight bytes from the description per call.
  for (size_t i = 0; i < layers_.size(); i += 2) {
    const flyx_block& ab = desc().blocks[layers_[i]];
    const flyx_block& mb = desc().blocks[layers_[i + 1]];
    if (ab.kind != FLYX_BLOCK_ATTN) return *err = "layer " + std::to_string(i / 2) + ": not an attention block", false;
    if (mb.kind != FLYX_BLOCK_MLP)
      return *err = "layer " + std::to_string(i / 2) + ": not an MLP block", false;
  }
  tree_name_ = family;
  for (size_t i = 0; i < layers_.size(); i += 2) {
    mixers_.push_back(layers_[i]);
    ffns_.push_back(layers_[i + 1]);
  }
  {
    const auto& d = desc();
    const auto& embed = d.blocks[embed_].embed;
    const auto& head = d.blocks[head_].head;
    tree_pass_ = {embed_, head_, d.weights[embed.table].t->nbytes, d.weights[head.w].t->nbytes,
                  head.w == embed.table};
  }
  return true;
}

void Llama::add_layers(std::vector<flyx_node>* p) const {
  for (size_t i = 0; i < layers_.size(); i += 2) {
    p->push_back({FLYX_NODE_RUN, layers_[i], 0, 0});
    p->push_back({FLYX_NODE_RUN, layers_[i + 1], 0, 0});
    drafters_reg_.emit_taps(p, int(i / 2) + 1);
  }
}

std::vector<flyx_node> Llama::prefill_program() const {
  std::vector<flyx_node> p;
  p.push_back({FLYX_NODE_RUN, embed_, 0, 0});
  add_layers(&p);
  drafters_reg_.emit_contexts(&p);
  p.push_back({FLYX_NODE_RUN, head_, 1, 0});
  if (dv_block_ >= 0) p.push_back({FLYX_NODE_CONTEXT, dv_block_, 0, 0});  // DV's canvas starts over
  return p;
}

// Plain decoding, a round of given drafts, a block drafter's round, or DV's round or warm-up (width 0; models/dv.h).
// Only DV's rounds run its canvas: a round of another kind leaves it behind, and DV's next round starts it over.
std::vector<flyx_node> Llama::round_program(int width, int d, bool given) const {
#if FLYX_ENABLE_DV
  if (!given && d >= 0 && drafters_.at(size_t(d)).kind == Drafter::kDv) {
    std::vector<flyx_node> verify;
    verify.push_back({FLYX_NODE_RUN, embed_, 0, 0});
    for (int b : layers_) verify.push_back({FLYX_NODE_RUN, b, 0, 0});
    verify.push_back({FLYX_NODE_RUN, head_, 0, 0});
    return dv::round_program(drafters_.at(size_t(d)).block, width, verify);
  }
#endif
  std::vector<flyx_node> p;
  if (width > 0)
    p.push_back(given ? flyx_node{FLYX_NODE_GIVEN, -1, width, 0}
                      : flyx_node{FLYX_NODE_DRAFT, drafters_.at(size_t(d)).block, width, 0});
  p.push_back({FLYX_NODE_RUN, embed_, 0, 0});
  add_layers(&p);
  p.push_back({FLYX_NODE_RUN, head_, 0, 0});
  p.push_back({FLYX_NODE_ACCEPT, -1, width, 0});
  p.push_back({FLYX_NODE_COMMIT, -1, 0, 0});
  drafters_reg_.emit_contexts(&p);
  return p;
}

}  // namespace

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err) {
  auto m = std::make_unique<Llama>(file);
  return m->build(file, o, err) ? std::move(m) : nullptr;
}

// The layer's work from its ACTUAL built blocks and exact weight bytes: the
// entry point inspects only the real per-layer flyx_blocks and tensor views
// for in.layer_index, fills the shared LayerDims, and calls the shared
// per-block-kind formulas. No per-model dims, no per-model formula copies.
bool Llama::layer_work_into(const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                            std::vector<interfaces::WorkStage>* stage_pool) const {
  out.layer_index = in.layer_index;
  out.rows = in.shape.rows;
  out.context_pos = in.shape.context_pos;
  const int n = int(layers_.size()) / 2;
  if (in.layer_index < 0 || in.layer_index >= n) {
    out.valid = false;
    out.error =
        "layer " + std::to_string(in.layer_index) + " out of range (0.." + std::to_string(n - 1) + ")";
    return true;
  }
  const flyx_block& ab = desc().blocks[layers_[size_t(2 * in.layer_index)]];
  const flyx_block& mb = desc().blocks[layers_[size_t(2 * in.layer_index + 1)]];
  if (ab.kind != FLYX_BLOCK_ATTN || mb.kind != FLYX_BLOCK_MLP) {
    out.valid = false;
    out.error = "layer " + std::to_string(in.layer_index) + ": not an attention + MLP layer";
    return true;
  }
  auto weight_bytes = [&](int w) -> double {
    if (w < 0 || w >= desc().n_weights || !desc().weights[w].t) return -1;
    return double(desc().weights[w].t->nbytes);
  };
  interfaces::LayerDims dims;
  dims.hidden = ab.attn.hidden;
  dims.inter = mb.mlp.inter;
  dims.n_heads = ab.attn.n_heads;
  dims.n_kv = ab.attn.n_kv;
  dims.head_dim = ab.attn.head_dim;
  dims.sliding_window = ab.attn.window;
  dims.attn_gate = ab.attn.gate;
  dims.attn_qkv_bytes = 0;
  for (int w : {ab.attn.q, ab.attn.k, ab.attn.v}) {
    const double b = weight_bytes(w);
    if (b < 0) {
      out.valid = false;
      out.error = "layer " + std::to_string(in.layer_index) + ": unreadable attention weight";
      return true;
    }
    dims.attn_qkv_bytes += b;
  }
  dims.attn_o_bytes = weight_bytes(ab.attn.o);
  if (dims.attn_o_bytes < 0) {
    out.valid = false;
    out.error = "layer " + std::to_string(in.layer_index) + ": unreadable attention weight";
    return true;
  }
  dims.dense_ffn_bytes = 0;
  for (int w : {mb.mlp.gate, mb.mlp.up, mb.mlp.down}) {
    const double b = weight_bytes(w);
    if (b < 0) {
      out.valid = false;
      out.error = "layer " + std::to_string(in.layer_index) + ": unreadable MLP weight";
      return true;
    }
    dims.dense_ffn_bytes += b;
  }
  build_layer_work_into(in, dims, out, stage_pool);
  return true;
}

interfaces::LayerWork Llama::layer_work(const interfaces::LayerWorkInput& in) const {
  interfaces::LayerWork out;
  layer_work_into(in, out, nullptr);
  return out;
}

interfaces::LayerWorkBranchPoints Llama::layer_work_branch_points(int layer_index,
                                                                  const interfaces::LayerPlacementInput& placement,
                                                                  int rows_max, int64_t ctx_max) const {
  const int n = int(layers_.size()) / 2;
  if (layer_index < 0 || layer_index >= n) return {};
  const flyx_block& ab = desc().blocks[layers_[size_t(2 * layer_index)]];
  if (ab.kind != FLYX_BLOCK_ATTN) return {};
  interfaces::LayerDims dims;
  dims.hidden = ab.attn.hidden;
  dims.n_heads = ab.attn.n_heads;
  dims.n_kv = ab.attn.n_kv;
  dims.head_dim = ab.attn.head_dim;
  dims.sliding_window = ab.attn.window;
  return models::layer_work_branch_points(dims, placement, rows_max, ctx_max);
}

}  // namespace flyx::models::llama
