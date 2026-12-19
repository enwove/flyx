// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Muse Glimmer 1.5 from llama.cpp's GGUF layout (arch "muse-glimmer").  What the file says: which layers slide
// (attention.sliding_window_pattern) and over how many positions (attention.sliding_window), the heads
// (attention.head_count, head_count_kv, key_length), the sliding layers' rotary base (rope.freq_base_swa, else
// rope.freq_base), the norms' eps, the logits' scale (logit_scale) and softcap (final_logit_softcapping).  What the
// file does not say, the architecture does (Hugging Face's MuseGlimmerForConditionalGeneration): the global layers turn
// no dims (NoPE); the embedding RMS-normed without a weight; each head's q and k RMS-normed without a weight, q then
// times qk_scale_factor, which llama.cpp's converter writes as attn_q_norm's weights (attn_k_norm's ones); the
// attention's output times the sigmoid of gate_proj of the layer's normed input (attn_gate); the norms before and
// after attention and the MLP centered (1 + w; the converter adds the 1), those after at post_norm_eps; the head's
// norm plain, its logits cap * tanh(logit_scale * z / cap).  The converter stores each head's q and k rows with the
// rotary's pairs adjacent (ggml's NORM rotary): FLYX_ROPE_INTERLEAVED.  Its vision encoder: build_vision.  Its
// drafter: a DFlash2 GGUF beside it (llama.cpp's arch "dflash"), which reads its embedding table's rows without the
// embedding's norm (embed_raw, as Hugging Face's DFlash candidate generator embeds them) and its lm_head's weights,
// the logits before their scale and cap (Hugging Face's drafts take lm_head's alone), or prompt lookup.
#include "models/muse_glimmer/muse_glimmer.h"

#include <climits>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "models/common/decoder_tree_model.h"
#include "models/drafters/registry.h"
#include "models/gguf.h"
#include "models/vision/preprocess.h"
#include "models/vision/qwen3vl.h"

namespace flyx::models::muse_glimmer {
namespace {

// Hugging Face's post_norm_eps: the eps of the norms after attention and after the MLP (the file has none).
constexpr double kPostNormEps = 1e-8;
// The vision encoder's rotary base (Hugging Face's vision rope_theta; the mmproj file has none).
constexpr double kVisionTheta = 10000.0;
// The most image tokens (merged patches) an image takes (Hugging Face's max_image_tokens).
constexpr int kMaxImageTokens = 4096;
constexpr const char* kProjector = "muse-glimmer-1.5";

struct Config {
  int hidden = 0, vocab = 0, layers = 0, n_heads = 0, n_kv = 0, head_dim = 0, inter = 0, window = 0;
  int trained_ctx = 0;
  double eps = 0, theta_swa = 0, logit_scale = 1, softcap = 0;
  std::vector<char> sliding;  // per layer
};

Config read_gguf_config(const ModelFile& file) {
  const GgufMeta m(file);
  Config c;
  const auto* embed = file.tensor("token_embd.weight");
  if (!embed || embed->ndim != 2) throw std::runtime_error("GGUF without a token_embd.weight matrix");
  c.vocab = int(embed->shape[0]);
  c.hidden = m.count("embedding_length");
  c.layers = m.count("block_count");
  c.n_heads = m.count("attention.head_count");
  c.n_kv = m.count("attention.head_count_kv");
  c.head_dim = m.count("attention.key_length");
  if (m.count_or("attention.value_length", c.head_dim) != c.head_dim)
    throw std::runtime_error("Muse Glimmer attention key and value lengths differ");
  if (m.count_or("rope.dimension_count", c.head_dim) != c.head_dim)
    throw std::runtime_error("Muse Glimmer sliding layers rotating part of the head");
  c.inter = m.count("feed_forward_length");
  c.window = m.count("attention.sliding_window");
  c.eps = m.real_or("attention.layer_norm_rms_epsilon", 0);
  c.theta_swa = m.real_or("rope.freq_base_swa", m.real_or("rope.freq_base", 0));
  c.logit_scale = m.real_or("logit_scale", 1);
  c.softcap = m.real_or("final_logit_softcapping", 0);
  c.trained_ctx = m.count_or("context_length", 0, 0);
  if (!(c.eps > 0) || !(c.theta_swa > 0))
    throw std::runtime_error("GGUF Muse Glimmer without its norms' eps or its rotary's base");
  const auto& pattern = m.at("attention.sliding_window_pattern");
  if (!pattern.is_array() || pattern.size() != size_t(c.layers))
    throw std::runtime_error("GGUF Muse Glimmer attention.sliding_window_pattern: not one flag per layer");
  for (const auto& f : pattern) {
    if (!f.is_boolean()) throw std::runtime_error("GGUF Muse Glimmer attention.sliding_window_pattern: not flags");
    c.sliding.push_back(f.get<bool>() ? 1 : 0);
  }
  if (c.hidden > kMaxWidth || c.vocab > kMaxVocab || c.layers > kMaxLayers || c.n_heads > kMaxHeads ||
      c.n_heads % c.n_kv || c.head_dim > kMaxHeadDim || c.head_dim % 2 || c.inter > kMaxWidth ||
      int64_t(c.n_heads) * c.head_dim > kMaxWidth || !std::isfinite(c.logit_scale) || !std::isfinite(c.softcap))
    throw std::runtime_error("invalid Muse Glimmer configuration");
  return c;
}

// A tensor's GGUF name from the canonical name the Tables builders ask for ("target.L3.attn.gate").
std::string gguf_name(const std::string& name) {
  if (const char* top = gguf_top_name(name)) return top;
  constexpr std::string_view prefix = "target.L";
  const size_t dot = name.find('.', prefix.size());
  if (name.compare(0, prefix.size(), prefix) != 0 || dot == std::string::npos)
    throw std::out_of_range("unknown Muse Glimmer GGUF tensor: " + name);
  const std::string layer = "blk." + name.substr(prefix.size(), dot - prefix.size()) + ".";
  const std::string_view suffix = std::string_view(name).substr(dot + 1);
  if (suffix == "attn.gate") return layer + "attn_gate.weight";
  if (suffix == "attn.post_norm") return layer + "post_attention_norm.weight";
  if (suffix == "mlp.post_norm") return layer + "post_ffw_norm.weight";
  // "post_norm" is the MLP's own norm before it (Hugging Face's pre_feedforward_layernorm)
  if (const char* mapped = gguf_dense_layer_name(suffix, "ffn_norm.weight")) return layer + mapped;
  throw std::out_of_range("unknown Muse Glimmer GGUF tensor: " + name);
}

class MuseGlimmer final : public common::DecoderTreeModel {
 public:
  explicit MuseGlimmer(const ModelFile& file) : common::DecoderTreeModel(file) {}
  bool build(const ModelFile& file, const ModelOptions& o, std::string* err);
  std::vector<flyx_node> prefill_program() const override;
  std::vector<flyx_node> round_program(int width, int d, bool given) const override;

 private:
  void build_vision(const ModelFile& file, const Config& c, int companion);
  void add_layers(std::vector<flyx_node>* p) const;

  int embed_ = -1, head_ = -1;
  std::vector<int> layers_;  // per layer: attention block, MLP block
  drafters::DrafterRegistry drafters_reg_;
};

bool MuseGlimmer::build(const ModelFile& file, const ModelOptions& o, std::string* err) {
  if (!GgufMeta::is(file)) return *err = "a Muse Glimmer model is read from llama.cpp's GGUF file", false;
  const Config c = read_gguf_config(file);
  drafters::TargetSpec target{};
  target.arch = file.arch();
  target.hidden = c.hidden;
  target.vocab = c.vocab;
  target.layers = c.layers;
  target.gguf = true;
  std::vector<int> unclaimed;
  drafters_reg_.scan(file, target, /*mtp=*/nullptr, &unclaimed);
  int projector = -1;
  for (int i : unclaimed) {  // a file beside the model that is no drafter of its: its vision projector, or refused
    const auto& h = file.header().at("companions").at(size_t(i));
    if (!vision::is_mmproj_header(h) || GgufMeta(h).text_or("vision.projector_type", "") != kProjector)
      return *err = "companion file " + std::to_string(i + 1) +
                    ": holds no drafter a Muse Glimmer model takes (DFlash2's) and no vision projector of its (" +
                    kProjector + ")",
             false;
    if (projector >= 0) return *err = "more than one vision projector for a Muse Glimmer model", false;
    projector = i;
  }
  trained_ctx_ = c.trained_ctx;
  kv_fp8_by_default_ = true;  // sliding layers stay binary16; global layers use FP8 K/V (G=16 at hd=128)
  std::vector<Drafter> drafters;
  if (!choose_drafters(o, drafters_reg_.sources(), &drafters, err, &passed_over_)) return false;
  drafters_reg_.validate_selected(file, drafters, target);
  if (!tables_.set_activations(o.activations, declared_activations(file), o.fp4_inputs, err)) return false;

  Tables& T = tables_;
  const int H = c.hidden;
  const Tables::NameFn n(gguf_name);
  embed_ = T.embed_block(H, c.vocab, n);
  {  // the embedding's weightless RMSNorm, its weights ones
    T.add_f32("muse.embed_norm", std::vector<float>(size_t(H), 1.f));
    flyx_embed_block& e = T.at(embed_).embed;
    e.has_norm = 1;
    e.norm = T.norm("muse.embed_norm", H, 0.0, c.eps);
  }
  {  // logits cap * tanh(logit_scale * z / cap): the head scales, then softcaps
    flyx_block hb{};
    hb.kind = FLYX_BLOCK_HEAD;
    hb.head.hidden = H;
    hb.head.vocab = c.vocab;
    hb.head.norm = T.norm(n("target.norm"), H, 0.0, c.eps);
    hb.head.w = T.weight(n("target.lm_head"), {c.vocab, H});
    hb.head.softcap = float(c.softcap);
    hb.head.logit_scale = float(c.logit_scale);
    head_ = T.block(hb);
  }
  for (int i = 0; i < c.layers; ++i) {
    const std::string p = "target.L" + std::to_string(i) + ".";
    const bool sliding = c.sliding[size_t(i)] != 0;
    // a global layer turns no dims: rot_dim 0
    AttnBlockSpec a{H,         c.n_heads, c.n_kv, c.head_dim, sliding ? c.head_dim : 0, FLYX_GATE_SEPARATE,
                    c.theta_swa, 0.0,     c.eps};
    a.window = sliding ? c.window : 0;
    a.rope_kind = FLYX_ROPE_INTERLEAVED;
    a.post_norm = true;
    const int attn = T.attn_block(p, a, n);
    T.at(attn).attn.post_norm.eps = kPostNormEps;
    layers_.push_back(attn);
    const int mlp = T.mlp_block(p, H, c.inter, 0.0, c.eps, n);
    flyx_mlp_block& f = T.at(mlp).mlp;
    f.has_post_norm = 1;
    f.post_norm = T.norm(n(p + "mlp.post_norm"), H, 0.0, kPostNormEps);
    layers_.push_back(mlp);
  }
  target.embed = embed_;
  target.head = head_;
  for (Drafter kind : drafters) {
    DrafterReach reach;
    const int blk = drafters_reg_.attach(kind, file, T, target, /*mtp=*/nullptr, &reach);
    // DFlash's rows are the embedding table's, without the target's embedding norm (Hugging Face's DFlash candidate
    // generator embeds them past embed_norm, as llama.cpp's DFlash graph reads token_embd)
    if (kind == Drafter::kDFlash2) T.at(blk).dflash2.embed_raw = 1;
    add_drafter(kind, blk, reach);
  }
  if (o.vision && projector >= 0) build_vision(file, c, projector);
  finish(H, c.vocab);
  init_decoder_tree_pairs("muse-glimmer", embed_, head_, layers_, /*paged_copy=*/true);
  return true;
}

// The vision encoder of an mmproj GGUF of projector type "muse-glimmer-1.5" (Hugging Face's MuseGlimmerVisionModel,
// MuseGlimmerVisionAdapter and vision_projection).  Patches of patch_size pixels, two frames of an image (the same
// one) through two patch weights; the position table bilinearly resampled to the image's patch grid, half-pixel
// centers, a tap past its edge 0 (grid_sample's "zeros"); a pre-norm; layers of attention with 2D rotary (adjacent
// pairs, width's then height's, one-based) and a GELU MLP, LayerNorms before each, most layers attending within
// windows of the position table's side of patches, every fourth and the last to the whole image; a post-norm; each
// 2 x 2 patches' features interleaved into one row; two linears with GELU after each, a third into the model's width,
// and a weightless RMSNorm (perception_emb_norm).
void MuseGlimmer::build_vision(const ModelFile& file, const Config& c, int companion) {
  const GgufMeta meta(file.header().at("companions").at(companion));
  const int H = meta.count("vision.embedding_length"), heads = meta.count("vision.attention.head_count");
  const int I = meta.count("vision.feed_forward_length"), layers = meta.count("vision.block_count");
  const int P = meta.count("vision.patch_size"), M = meta.count("vision.spatial_merge_size");
  const int D = meta.count("vision.projection_dim");
  if (D != c.hidden) throw std::runtime_error("Muse Glimmer vision projection_dim differs from the model's width");
  if (H % heads || (H / heads) % 4 || H > kMaxWidth || I > kMaxWidth || layers > kMaxLayers || P > 64 || M > 8 ||
      int64_t(H) * M * M > kMaxWidth)
    throw std::runtime_error("invalid Muse Glimmer vision dimensions");
  const double eps = meta.real_or("vision.attention.layer_norm_epsilon", 1e-5);
  auto name = [&](const std::string& s) { return ModelFile::companion_name(companion, s); };
  auto weight = [&](const std::string& s, std::vector<int64_t> dims) { return tables_.weight(name(s), dims); };
  auto rows = [&](const std::string& s) {
    const flyx_tensor_view* t = file.tensor(name(s));
    if (!t || t->ndim != 2 || t->shape[0] < 1 || t->shape[0] > kMaxWidth)
      throw std::runtime_error("invalid Muse Glimmer vision tensor " + s);
    return int(t->shape[0]);
  };
  auto layer_norm = [&](const std::string& s) {
    return tables_.vnorm(FLYX_NORM_LAYER, name(s + ".weight"), name(s + ".bias"), H, 0, eps);
  };
  const int positions = rows("v.position_embd.weight");
  const int side = int(std::lround(std::sqrt(double(positions))));
  if (side < 1 || side * side != positions) throw std::runtime_error("Muse Glimmer vision position table not square");

  vision::MuseGlimmerVisionParams params;
  params.patch_size = P;
  params.merge_size = M;
  params.out_hidden = D;
  params.max_tokens = kMaxImageTokens;
  params.patch_token = find_added_token(file, "<|patch|>");
  params.start_token = find_added_token(file, "<|image_start|>");
  params.end_token = find_added_token(file, "<|image_end|>");
  for (int32_t t : {params.patch_token, params.start_token, params.end_token})
    if (t < 0 || t >= c.vocab)
      throw std::runtime_error("Muse Glimmer vision requires <|patch|>, <|image_start|> and <|image_end|> tokens");
  if (meta.at("vision.image_mean").size() != 3 || meta.at("vision.image_std").size() != 3)
    throw std::runtime_error("Muse Glimmer vision requires three RGB normalization components");
  params.mean = meta.at("vision.image_mean").get<std::array<float, 3>>();
  params.std = meta.at("vision.image_std").get<std::array<float, 3>>();
  for (int i = 0; i < 3; ++i)
    if (!std::isfinite(params.mean[size_t(i)]) || !(params.std[size_t(i)] > 0) || !std::isfinite(params.std[size_t(i)]))
      throw std::runtime_error("invalid Muse Glimmer vision image normalization");

  const flyx_vnorm no_norm{FLYX_NORM_LAYER, -1, -1, 0, 0, eps};
  std::vector<flyx_node> nodes;
  auto run = [&](const flyx_block& block) { nodes.push_back({FLYX_NODE_RUN, tables_.block(block), 0, 0}); };

  flyx_block stem{};
  stem.kind = FLYX_BLOCK_VISION_STEM;
  auto& s = stem.vision_stem;
  s.hidden = H;
  s.in_dim = 2 * 3 * P * P;  // two frames, the image twice
  s.patch_w = weight("v.patch_embd.weight", {H, 3, P, P});
  s.patch_w2 = weight("v.patch_embd.weight.1", {H, 3, P, P});
  s.patch_b = s.cls_token = s.cls_position = -1;
  s.pos_mode = FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO;
  s.pos_w = weight("v.position_embd.weight", {positions, H});
  s.pos_grid_h = s.pos_grid_w = side;
  s.merge_size = M;
  s.pre_norm = layer_norm("v.pre_ln");
  run(stem);
  for (int l = 0; l < layers; ++l) {
    const std::string p = "v.blk." + std::to_string(l) + ".";
    flyx_block attn{};
    attn.kind = FLYX_BLOCK_VIT_ATTN;
    auto& a = attn.vit_attn;
    a.hidden = H;
    a.n_heads = heads;
    a.head_dim = H / heads;
    a.norm = layer_norm(p + "ln1");
    a.q_norm = a.k_norm = no_norm;
    a.rope_mode = FLYX_VROPE_PAIRWISE_WH;
    a.merge_size = M;
    a.theta = kVisionTheta;
    a.window = (l + 1) % 4 == 0 || l == layers - 1 ? 0 : side;
    a.qkv = a.qkv_b = -1;
    a.q = weight(p + "attn_q.weight", {H, H});
    a.k = weight(p + "attn_k.weight", {H, H});
    a.v = weight(p + "attn_v.weight", {H, H});
    a.q_b = weight(p + "attn_q.bias", {H});
    a.k_b = weight(p + "attn_k.bias", {H});
    a.v_b = weight(p + "attn_v.bias", {H});
    a.o = weight(p + "attn_out.weight", {H, H});
    a.o_b = weight(p + "attn_out.bias", {H});
    a.layer_scale = -1;
    run(attn);
    flyx_block mlp{};
    mlp.kind = FLYX_BLOCK_VIT_MLP;
    auto& f = mlp.vit_mlp;
    f.hidden = H;
    f.inter = I;
    f.norm = layer_norm(p + "ln2");
    f.act = FLYX_VACT_GELU;
    f.gate = f.gate_b = -1;
    f.fc1 = weight(p + "ffn_up.weight", {I, H});
    f.fc1_b = weight(p + "ffn_up.bias", {I});
    f.fc2 = weight(p + "ffn_down.weight", {H, I});
    f.fc2_b = weight(p + "ffn_down.bias", {H});
    f.layer_scale = -1;
    run(mlp);
  }
  flyx_block merge{};
  merge.kind = FLYX_BLOCK_VISION_MERGE;
  auto& m = merge.vision_merge;
  m.merge_mode = FLYX_VMERGE_SPATIAL_INTERLEAVE;
  m.merge_size = M;
  m.in_hidden = H;
  m.out_hidden = D;
  m.post_norm = 0;  // the post-norm before the merge
  m.norm = layer_norm("v.post_ln");
  m.act = m.act2 = FLYX_VACT_GELU;
  m.fc1_out = rows("mm.0.weight");
  m.fc2_out = rows("mm.1.weight");
  m.fc1 = weight("mm.0.weight", {m.fc1_out, int64_t(M) * M * H});
  m.fc2 = weight("mm.1.weight", {m.fc2_out, m.fc1_out});
  m.fc3 = weight("mm.2.weight", {D, m.fc2_out});
  m.fc1_b = m.fc2_b = m.fc3_b = -1;
  tables_.add_f32("muse.vision_out_norm", std::vector<float>(size_t(D), 1.f));
  m.out_norm = {FLYX_NORM_RMS, tables_.weight("muse.vision_out_norm", {D}), -1, 0, 0.0, c.eps};
  run(merge);
  set_vision(std::make_unique<vision::MuseGlimmerVisionAdapter>(params), std::move(nodes));
}

void MuseGlimmer::add_layers(std::vector<flyx_node>* p) const {
  for (size_t i = 0; i < layers_.size(); i += 2) {
    p->push_back({FLYX_NODE_RUN, layers_[i], 0, 0});
    p->push_back({FLYX_NODE_RUN, layers_[i + 1], 0, 0});
    drafters_reg_.emit_taps(p, int(i / 2) + 1);
  }
}

std::vector<flyx_node> MuseGlimmer::prefill_program() const {
  std::vector<flyx_node> p;
  p.push_back({FLYX_NODE_RUN, embed_, 0, 0});
  add_layers(&p);
  drafters_reg_.emit_contexts(&p);
  p.push_back({FLYX_NODE_RUN, head_, 1, 0});
  return p;
}

// Plain decoding (width 0), a round of given drafts (prompt lookup) or of its DFlash2 drafter's.
std::vector<flyx_node> MuseGlimmer::round_program(int width, int d, bool given) const {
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
  auto m = std::make_unique<MuseGlimmer>(file);
  return m->build(file, o, err) ? std::move(m) : nullptr;
}

}  // namespace flyx::models::muse_glimmer
