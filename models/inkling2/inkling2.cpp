// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Inkling-2 looped MoE architecture (`inkling2_loop`) from its GGUF file, with optional DSpark / DFlash2 drafters:
//   * 24 physical layers unfolded across loop passes (middle core [core_start, core_end) run n_passes times),
//     sharing physical weight indices while each logical visit owns its own KV cache and ShortConv state.
//   * Relative-position-bias attention (no RoPE), per-query sink, Q/K/R L2 clipping, no-gamma V RMSNorm,
//     SWA-1024 + Global Full attention hybrid with position log-scaling and dynamic K/V shortconvs on global layers.
//   * Block Attention Residuals (depth-wise attention over block history) and low-rank cross-pass loop controllers.
//   * Sparse MoE (128 experts, top-8 sigmoid routing with bias, SiTU activation, 3D NVFP4 with per-expert scales).
//   * Padded weight vocab (201024) truncated to unpadded vocab (200058) at the head with final logit softcapping.
#include "models/inkling2/inkling2.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/interfaces/adapter_sizing.h"
#include "core/interfaces/op_sizing.h"
#include "models/common/decoder_tree.h"
#include "models/drafters/drafter_tree.h"
#include "models/drafters/registry.h"
#include "models/gguf.h"
#include "models/formats/inkling2.h"
#include "models/inkling2/manifest.h"
#include "models/inkling2/model_tree.h"
#include "models/layer_work.h"
#include "models/vision/preprocess.h"

namespace flyx::models::inkling2 {
namespace {

using nlohmann::json;

struct DefaultRow {
  uint64_t router;
  uint16_t scores[128];
};
#include "models/inkling2/default_expert_scores.inc"

constexpr uint64_t kFingerprintSeed = 14695981039346656037ull;

// FNV-1a over 8-byte words, the tail's bytes zero-padded (matches bench/expert_profiles/generate.py).
uint64_t fingerprint_bytes(uint64_t h, const void* data, size_t bytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < bytes; i += 8) {
    uint64_t word = 0;
    std::memcpy(&word, p + i, std::min<size_t>(8, bytes - i));
    h = (h ^ word) * 1099511628211ull;
  }
  return h;
}

uint64_t fingerprint_tensor_whole(uint64_t h, const flyx_tensor_view* v) {
  if (!v) return h;
  const int64_t meta[6] = {v->dtype, v->ndim, v->shape[0], v->shape[1], v->shape[2], int64_t(v->nbytes)};
  h = fingerprint_bytes(h, meta, sizeof(meta));
  if (!v->data) return h;
  return fingerprint_bytes(h, v->data, v->nbytes);
}

const uint16_t* lookup_expert_prior(const flyx_tensor_view* router, const flyx_tensor_view* bias, size_t experts) {
  const uint64_t fp = fingerprint_tensor_whole(fingerprint_tensor_whole(kFingerprintSeed, router), bias);
  const auto scores = default_expert_scores(fp, experts);
  return scores.empty() ? nullptr : scores.data();
}

int int_or_uniform_arr(const GgufMeta& m, const std::string& key, int expected_len, int min_v = 1) {
  const auto& v = m.at(key);
  if (v.is_number_integer()) return m.count(key, min_v);
  if (!v.is_array() || v.size() != size_t(expected_len) || v.empty())
    throw std::runtime_error("GGUF " + key + ": expected scalar or array of length " + std::to_string(expected_len));
  if (!v[0].is_number_integer() || v[0] < min_v || v[0] > INT_MAX) throw std::runtime_error("GGUF " + key + ": value out of range");
  const int first = v[0].get<int>();
  for (int i = 1; i < expected_len; ++i)
    if (!v[size_t(i)].is_number_integer() || v[size_t(i)] != first)
      throw std::runtime_error("GGUF " + key + ": non-uniform per-layer dimensions are not supported");
  return first;
}

struct Config {
  int hidden = 0, n_phys = 0, vocab_padded = 0, vocab_unpadded = 0, inter = 0;
  int n_heads = 0, n_kv = 0, head_dim = 0;
  int d_rel = 0, rel_extent = 0, window = 0, conv = 0, log_scale_floor = 0;
  int attn_res_block = 0, n_experts = 0, top_k = 0;
  int core_start = 0, core_end = 0, n_passes = 0, gate_rank = 0;
  int trained_ctx = 0;
  double eps = 1e-6, qk_clip = 0, rel_clip = 0, log_scale_alpha = 0;
  double route_scale = 1.0, situ_beta = 0, situ_linear_beta = 0, softcap = 0;
  std::vector<bool> is_swa;
};

Config read_gguf_config(const ModelFile& file) {
  if (!GgufMeta::is(file)) throw std::runtime_error("inkling2_loop currently requires a GGUF file");
  const GgufMeta m(file);
  Config c{};
  c.n_phys = m.count("block_count");
  if (c.n_phys > kMaxLayers) throw std::runtime_error("inkling2_loop: too many physical layers");
  c.hidden = m.count("embedding_length");
  const auto* embed = file.tensor("token_embd.weight");
  if (!embed || embed->ndim != 2) throw std::runtime_error("GGUF without token_embd.weight");
  if (embed->shape[0] < 1 || embed->shape[0] > kMaxVocab) throw std::runtime_error("invalid token embedding rows");
  c.vocab_padded = m.count_or("vocab_size", int(embed->shape[0]));
  c.vocab_unpadded = m.count_or("vocab_size_unpadded", c.vocab_padded);
  c.n_heads = int_or_uniform_arr(m, "attention.head_count", c.n_phys);
  c.n_kv = int_or_uniform_arr(m, "attention.head_count_kv", c.n_phys);
  c.head_dim = m.count_or("attention.key_length", c.hidden / c.n_heads);
  if (m.count_or("attention.value_length", c.head_dim) != c.head_dim)
    throw std::runtime_error("inkling2_loop: attention key and value head_dim must match");
  c.inter = int_or_uniform_arr(m, "expert_feed_forward_length", c.n_phys);
  c.n_experts = m.count("expert_count");
  c.top_k = m.count("expert_used_count");
  c.eps = m.real_or("attention.layer_norm_rms_epsilon", 1e-6);
  c.d_rel = m.count("attention.relative_length");
  c.rel_extent = m.count("attention.relative_extent");
  c.window = m.count("attention.sliding_window");
  c.conv = m.count("shortconv.l_cache", 2);
  c.qk_clip = m.real_or("attention.qk_clip", 0.0);
  c.rel_clip = m.real_or("attention.relative_clip", 0.0);
  c.log_scale_floor = m.count("attention.log_scale_floor");
  c.log_scale_alpha = m.has("attention.log_scale_alpha") ? m.at("attention.log_scale_alpha").get<double>() : 0.0;
  c.attn_res_block = m.count("attn_res.block_size");
  c.route_scale = m.real_or("expert_weights_scale", 1.0);
  c.situ_beta = m.real_or("activation.situ_beta", 0.0);
  c.situ_linear_beta = m.real_or("activation.situ_linear_beta", 0.0);
  c.softcap = m.has("final_logit_softcapping") ? m.at("final_logit_softcapping").get<double>() : 0.0;
  c.trained_ctx = m.count_or("context_length", 0, 0);

  c.core_start = m.count("loop.start");
  c.core_end = m.count("loop.end");
  c.n_passes = m.count("loop.count");
  c.gate_rank = m.count("loop.gate_rank");
  if (m.has("loop.varying") && m.at("loop.varying").is_boolean() && m.at("loop.varying").get<bool>())
    throw std::runtime_error("inkling2_loop: variable-pass looping is not supported");

  const auto& pat = m.at("attention.sliding_window_pattern");
  if (!pat.is_array() || pat.size() != size_t(c.n_phys))
    throw std::runtime_error("inkling2_loop: sliding_window_pattern does not match block_count");
  c.is_swa.reserve(size_t(c.n_phys));
  for (int i = 0; i < c.n_phys; ++i) c.is_swa.push_back(pat[size_t(i)].get<bool>());

  if (c.hidden <= 0 || c.hidden > kMaxWidth || c.inter <= 0 || c.inter > kMaxWidth ||
      c.vocab_padded <= 0 || c.vocab_padded > kMaxVocab || c.vocab_unpadded <= 0 ||
      c.vocab_unpadded > c.vocab_padded || c.n_phys <= 0 || c.n_phys > kMaxLayers ||
      c.n_heads > kMaxHeads || c.n_kv <= 0 || c.n_heads % c.n_kv != 0 || c.head_dim <= 0 || c.head_dim > kMaxHeadDim ||
      c.top_k <= 0 || c.top_k > c.n_experts || c.n_passes < 2 || c.core_start <= 0 || c.core_start >= c.core_end ||
      c.core_end > c.n_phys || c.attn_res_block <= 0 || c.core_start % c.attn_res_block != 0 ||
      c.core_end % c.attn_res_block != 0 || c.gate_rank > kMaxWidth ||
      int64_t(c.n_heads) * (2LL * c.head_dim + c.d_rel) > INT_MAX ||
      int64_t(c.n_experts) * std::max(2 * c.inter, c.hidden) > INT_MAX ||
      c.conv < 2 || c.conv > 64 || !(c.eps > 0) || !(c.qk_clip > 0) || !(c.rel_clip > 0) || !(c.situ_beta > 0) ||
      !(c.situ_linear_beta > 0) || c.log_scale_alpha < 0.0 || !std::isfinite(c.log_scale_alpha))
    throw std::runtime_error("invalid inkling2_loop GGUF configuration");
  // The logical layers the loop unfolds to (each with its own K/V and ShortConv state), counted in 64 bits.
  const long long visits = (long long)c.core_start + (long long)c.n_passes * (c.core_end - c.core_start) +
                           (c.n_phys - c.core_end);
  if (visits > kMaxLayers)
    throw std::runtime_error("inkling2_loop: " + std::to_string(c.n_passes) + " passes unfold to " +
                             std::to_string(visits) + " logical layers, more than " + std::to_string(kMaxLayers));
  return c;
}

class Inkling2 final : public Model {
 public:
  explicit Inkling2(const ModelFile& file) : Model(file) {}
  bool build(const ModelFile& file, const ModelOptions& o, std::string* err);
  std::vector<flyx_node> prefill_program() const override;
  interfaces::ModelPassLayers pass_layers() const override;
  std::vector<flyx_node> round_program(int width, int d, bool given) const override;
  interfaces::LayerWork layer_work(const interfaces::LayerWorkInput& in) const override;
  interfaces::ResourceManifest resource_manifest(const interfaces::ManifestRequest& request) const override;
  const interfaces::ModuleNode* model_tree() const override;
  interfaces::GeneratedManifest generate_tree_manifest(
      const interfaces::ManifestRequest& request, const interfaces::ManifestGenOptions& opts = {},
      const interfaces::TreePlacementSpec* placement = nullptr) const override;

 private:
  struct LogicalLayer {
    int attn = -1;
    int moe = -1;
    int residual_bank_depth = 0;
    int loop_bank_depth = 0;
  };
  LogicalLayer build_logical_layer(int ip, int pass, const Config& c, const CompanionLora& peft);
  void build_vision(const ModelFile&, const Config&, int companion);
  void add_body(std::vector<flyx_node>* p) const;

  int embed_ = -1, head_ = -1, output_res_query_ = -1;
  int core_start_ = 0, core_end_ = 0, n_passes_ = 0, n_phys_ = 0, max_bank_ = 0;
  std::vector<LogicalLayer> visits_;  // 48 logical visits in execution order
  drafters::DrafterRegistry drafters_reg_;
  mutable std::once_flag tree_once_;
  mutable interfaces::ModuleNode cached_tree_;
  void ensure_model_tree() const;
};

Inkling2::LogicalLayer Inkling2::build_logical_layer(int ip, int pass, const Config& c, const CompanionLora& peft) {
  Tables& T = tables_;
  const std::string blk = "blk." + std::to_string(ip) + ".";
  const bool swa = c.is_swa[size_t(ip)];
  const int H = c.hidden, nh = c.n_heads, nkv = c.n_kv, hd = c.head_dim;
  const int q_dim = nh * hd, kv_dim = nkv * hd;
  const int extent = swa ? c.window : c.rel_extent;
  const bool looped = pass > 0;

  // Each logical visit owns its own KV cache and ShortConv recurrent state.
  flyx_state kv_st{};
  kv_st.kind = FLYX_STATE_KV;
  kv_st.draft = 0;
  kv_st.layers = 1;
  kv_st.n_kv = nkv;
  kv_st.head_dim = hd;
  kv_st.window = swa ? c.window : 0;
  const int kv_id = T.state(kv_st);

  flyx_state sc_st{};
  sc_st.kind = FLYX_STATE_SHORTCONV;
  sc_st.draft = 0;
  sc_st.conv = c.conv;
  sc_st.channels = 2 * kv_dim + 2 * H;
  const int sc_id = T.state(sc_st);

  // Attention block
  flyx_block ab{};
  ab.kind = FLYX_BLOCK_REL_ATTN;
  auto& a = ab.rel_attn;
  a.hidden = H;
  a.n_heads = nh;
  a.n_kv = nkv;
  a.head_dim = hd;
  a.d_rel = c.d_rel;
  a.rel_extent = extent;
  a.window = swa ? c.window : 0;
  a.conv = c.conv;
  a.log_scale_floor = c.log_scale_floor;
  a.qk_clip = float(c.qk_clip);
  a.rel_clip = float(c.rel_clip);
  a.log_scale_alpha = float(c.log_scale_alpha);
  a.eps = float(c.eps);
  if (swa) {
    a.q_norm_in = a.k_norm_in = a.v_norm_in = T.norm(blk + "attn_norm.weight", H, 0.0, c.eps);
    a.k_conv_proj = -1;
    a.v_conv_proj = -1;
  } else {
    a.q_norm_in = T.norm(blk + "attn_q_inp_norm.weight", H, 0.0, c.eps);
    a.k_norm_in = T.norm(blk + "attn_k_inp_norm.weight", H, 0.0, c.eps);
    a.v_norm_in = T.norm(blk + "attn_v_inp_norm.weight", H, 0.0, c.eps);
    a.k_conv_proj = T.weight(blk + "attn_k_conv_proj.weight", {c.conv * nkv, H});
    a.v_conv_proj = T.weight(blk + "attn_v_conv_proj.weight", {c.conv * nkv, H});
  }
  a.q = T.weight(blk + "attn_q.weight", {q_dim, H});
  a.k = T.weight(blk + "attn_k.weight", {kv_dim, H});
  a.v = T.weight(blk + "attn_v.weight", {kv_dim, H});
  a.o = T.weight(blk + "attn_output.weight", {H, q_dim});
  a.gate = T.weight(blk + "attn_gate.weight", {q_dim, H});
  a.rel = T.weight(blk + "attn_rel.weight", {c.d_rel * nh, H});
  a.rel_bias = T.weight(blk + "attn_rel_bias.weight", {extent, c.d_rel});
  a.q_clip_w = T.weight(blk + "attn_q_clip.weight", {nh, hd});
  a.rel_clip_w = T.weight(blk + "attn_rel_clip.weight", {nh, c.d_rel});
  a.sink_proj = T.weight(blk + "attn_sink_proj.weight", {nh, H});
  a.k_conv = T.weight(blk + "attn_k_conv.weight", {kv_dim, c.conv});
  a.v_conv = T.weight(blk + "attn_v_conv.weight", {kv_dim, c.conv});
  a.post_conv = T.weight(blk + "attn_post_conv.weight", {H, c.conv});
  if (ip > 0) {
    a.res_query = swa ? T.weight(blk + "attn_res_query.weight", {H})
                      : T.weight(blk + "attn_res_query.weight", {3, H});
  } else {
    a.res_query = -1;
  }
  a.res_push = (ip % c.attn_res_block == 0) ? 1 : 0;
  if (looped) {
    a.loop_msg_query = T.weight(blk + "loop_msg_query.weight", {4, H});
    a.loop_rank = c.gate_rank;
    const char* ctrl_names[3] = {"loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl"};
    for (int j = 0; j < 3; ++j) {
      a.loop_ctrl_down[j] = T.weight(blk + ctrl_names[j] + "_down.weight", {c.gate_rank, 2 * H});
      a.loop_ctrl_gain[j] = T.weight(blk + ctrl_names[j] + "_gain.weight", {H, c.gate_rank});
      a.loop_ctrl_forget[j] = T.weight(blk + ctrl_names[j] + "_forget.weight", {H, c.gate_rank});
    }
  } else {
    a.loop_msg_query = -1;
    a.loop_rank = 0;
    for (int j = 0; j < 3; ++j) a.loop_ctrl_down[j] = a.loop_ctrl_gain[j] = a.loop_ctrl_forget[j] = -1;
  }
  a.kv = kv_id;
  a.sconv = sc_id;
  // A PEFT adapter (--lora) on the physical layer's linears, every visit of it reading the same one.  Hugging Face's
  // rows are the GGUF's here: llama.cpp's converter reorders none of these.
  const std::string lp = "target.L" + std::to_string(ip) + ".";
  a.lora[FLYX_REL_LIN_Q] = T.lora(peft, lp + "rel.q", q_dim, H);
  a.lora[FLYX_REL_LIN_K] = T.lora(peft, lp + "rel.k", kv_dim, H);
  a.lora[FLYX_REL_LIN_V] = T.lora(peft, lp + "rel.v", kv_dim, H);
  a.lora[FLYX_REL_LIN_O] = T.lora(peft, lp + "rel.o", H, q_dim);
  a.lora[FLYX_REL_LIN_GATE] = T.lora(peft, lp + "rel.gate", q_dim, H);
  a.lora[FLYX_REL_LIN_REL] = T.lora(peft, lp + "rel.rel", c.d_rel * nh, H);
  const int attn_id = T.block(ab);

  // MoE block
  flyx_block mb{};
  mb.kind = FLYX_BLOCK_MOE;
  auto& m = mb.moe;
  m.hidden = H;
  m.inter = c.inter;
  m.n_experts = c.n_experts;
  m.expert_residency_step = 8;
  m.top_k = c.top_k;
  m.conv = c.conv;
  m.gating = 1;  // sigmoid
  m.norm_weights = 1;
  m.route_scale = float(c.route_scale);
  m.norm_eps = 1e-20f;
  m.act = FLYX_MOE_SITU;
  m.situ_beta = float(c.situ_beta);
  m.situ_linear_beta = float(c.situ_linear_beta);
  m.gate = m.up = m.gate_b = m.up_b = m.down_b = m.router_logit_b = -1;
  m.norm = T.norm(blk + "ffn_norm.weight", H, 0.0, c.eps);
  m.router = T.weight(blk + "ffn_gate_inp.weight", {c.n_experts, H});
  m.router_bias = T.has(blk + "exp_probs_b.bias") ? T.weight(blk + "exp_probs_b.bias", {c.n_experts}) : -1;
  m.expert_prior = lookup_expert_prior(T.weights[size_t(m.router)].t,
                                       m.router_bias >= 0 ? T.weights[size_t(m.router_bias)].t : nullptr,
                                       size_t(c.n_experts));
  m.gate_up = T.weight(blk + "ffn_gate_up_exps.weight", {c.n_experts, 2 * c.inter, H}, blk + "ffn_gate_up_exps.scale");
  m.down = T.weight(blk + "ffn_down_exps.weight", {c.n_experts, H, c.inter}, blk + "ffn_down_exps.scale");
  m.post_conv = T.weight(blk + "ffn_post_conv.weight", {H, c.conv});
  m.res_query = T.weight(blk + "ffn_res_query.weight", {H});
  if (looped) {
    m.loop_rank = c.gate_rank;
    m.loop_ctrl_down = T.weight(blk + "loop_ffn_ctrl_down.weight", {c.gate_rank, 2 * H});
    m.loop_ctrl_gain = T.weight(blk + "loop_ffn_ctrl_gain.weight", {H, c.gate_rank});
    m.loop_ctrl_forget = T.weight(blk + "loop_ffn_ctrl_forget.weight", {H, c.gate_rank});
  } else {
    m.loop_rank = 0;
    m.loop_ctrl_down = m.loop_ctrl_gain = m.loop_ctrl_forget = -1;
  }
  m.sconv = sc_id;
  m.sconv_offset = 2 * kv_dim + H;
  // Its routed experts' adapter as Tinker packs it: gate and up share their lora_a, down its lora_b.
  const int64_t r = peft.rank, E = c.n_experts, I = c.inter;
  m.lora[0] = T.lora(peft, lp + "moe.gate", {r, H}, {E, I, r});
  m.lora[1] = T.lora(peft, lp + "moe.up", {r, H}, {E, I, r});
  m.lora[2] = T.lora(peft, lp + "moe.down", {E, r, I}, {H, r});
  const int moe_id = T.block(mb);
  return {attn_id, moe_id};
}

void Inkling2::build_vision(const ModelFile& file, const Config& c, int companion) {
  const GgufMeta meta(file.header().at("companions").at(companion));
  if (meta.text_or("vision.projector_type", "") != "inkling2v")
    throw std::runtime_error("Inkling-2 requires an inkling2v vision projector");
  const int H = meta.count("vision.embedding_length"), heads = meta.count("vision.attention.head_count");
  const int I = meta.count("vision.feed_forward_length"), layers = meta.count("vision.block_count");
  const int P = meta.count("vision.patch_size"), M = meta.count("vision.spatial_merge_size");
  const int base = meta.count("vision.image_size"), side = base / P;
  const int D = meta.count("vision.projection_dim");
  if (D != c.hidden) throw std::runtime_error("inkling2v projection_dim differs from target embedding width");
  if (H % heads || H / heads % 4 || H > INT_MAX / 3 || base % P || !side ||
      side > INT_MAX / side || P > INT_MAX / 3 / P || M > INT_MAX / M / H || M > INT_MAX / P)
    throw std::runtime_error("invalid inkling2v dimensions");
  const int token = find_added_token(file, formats::kInkling2ImagePlaceholder);
  if (token < 0 || token >= c.vocab_unpadded)
    throw std::runtime_error("inkling2v requires its image placeholder in the target vocabulary");
  vision::Inkling2VisionParams params{P, M, D, token, {}, {}};
  if (meta.at("vision.image_mean").size() != 3 || meta.at("vision.image_std").size() != 3)
    throw std::runtime_error("inkling2v requires three RGB normalization components");
  params.mean = meta.at("vision.image_mean").get<std::array<float, 3>>();
  params.std = meta.at("vision.image_std").get<std::array<float, 3>>();
  for (int i = 0; i < 3; ++i)
    if (!std::isfinite(params.mean[i]) || !std::isfinite(params.std[i]) || !(params.std[i] > 0))
      throw std::runtime_error("invalid inkling2v image normalization");
  const double eps = meta.real_or("vision.attention.layer_norm_epsilon", 1e-5);
  auto name = [&](const std::string& n) { return ModelFile::companion_name(companion, n); };
  auto weight = [&](const std::string& n, std::vector<int64_t> dims) {
    return tables_.weight(name(n), std::move(dims));
  };
  auto norm = [&](const std::string& n) {
    return tables_.vnorm(FLYX_NORM_LAYER, name(n + ".weight"), name(n + ".bias"), H, 0, eps);
  };
  const flyx_vnorm no_norm{FLYX_NORM_LAYER, -1, -1, 0, 0, eps};
  std::vector<flyx_node> nodes;
  auto run = [&](const flyx_block& block) { nodes.push_back({FLYX_NODE_RUN, tables_.block(block), 0, 0}); };

  flyx_block stem{};
  stem.kind = FLYX_BLOCK_VISION_STEM;
  auto& s = stem.vision_stem;
  s.hidden = H;
  s.in_dim = 3 * P * P;
  s.patch_w = weight("v.patch_embd.weight", {H, 3, P, P});
  s.patch_w2 = s.patch_b = -1;
  s.cls_token = weight("v.class_embd", {H});
  s.cls_position = weight("v.class_position_embd.weight", {H});
  s.pos_mode = FLYX_VPOS_BILINEAR_HALF_PIXEL;
  s.pos_w = weight("v.position_embd.weight", {side * side, H});
  s.pos_grid_h = s.pos_grid_w = side;
  s.merge_size = M;
  s.pre_norm = norm("v.pre_ln");
  run(stem);
  for (int layer = 0; layer < layers; ++layer) {
    const auto prefix = "v.blk." + std::to_string(layer) + ".";
    flyx_block attn{};
    attn.kind = FLYX_BLOCK_VIT_ATTN;
    auto& a = attn.vit_attn;
    a.hidden = H;
    a.n_heads = heads;
    a.head_dim = H / heads;
    a.norm = norm(prefix + "ln1");
    a.q_norm = a.k_norm = no_norm;
    a.rope_mode = FLYX_VROPE_PAIRWISE_WH;
    a.merge_size = M;
    a.theta = 10000;
    a.qkv = a.qkv_b = -1;
    a.q = weight(prefix + "attn_q.weight", {H, H});
    a.k = weight(prefix + "attn_k.weight", {H, H});
    a.v = weight(prefix + "attn_v.weight", {H, H});
    a.q_b = weight(prefix + "attn_q.bias", {H});
    a.k_b = weight(prefix + "attn_k.bias", {H});
    a.v_b = weight(prefix + "attn_v.bias", {H});
    a.o = weight(prefix + "attn_out.weight", {H, H});
    a.o_b = weight(prefix + "attn_out.bias", {H});
    a.layer_scale = weight(prefix + "ls1.weight", {H});
    run(attn);
    flyx_block mlp{};
    mlp.kind = FLYX_BLOCK_VIT_MLP;
    auto& f = mlp.vit_mlp;
    f.hidden = H;
    f.inter = I;
    f.norm = norm(prefix + "ln2");
    f.act = FLYX_VACT_GELU;
    f.gate = f.gate_b = -1;
    f.fc1 = weight(prefix + "ffn_up.weight", {I, H});
    f.fc1_b = weight(prefix + "ffn_up.bias", {I});
    f.fc2 = weight(prefix + "ffn_down.weight", {H, I});
    f.fc2_b = weight(prefix + "ffn_down.bias", {H});
    f.layer_scale = weight(prefix + "ls2.weight", {H});
    run(mlp);
  }
  flyx_block merge{};
  merge.kind = FLYX_BLOCK_VISION_MERGE;
  auto& m = merge.vision_merge;
  m.merge_mode = FLYX_VMERGE_SPATIAL_CONCAT;
  m.merge_size = M;
  m.in_hidden = H;
  m.out_hidden = D;
  m.norm = no_norm;
  m.act = FLYX_VACT_GELU;
  const auto* fc = file.tensor(name("mm.1.weight"));
  if (!fc || fc->ndim != 2 || fc->shape[0] < 1 || fc->shape[0] > INT_MAX)
    throw std::runtime_error("invalid inkling2v mm.1.weight");
  m.fc1_out = int(fc->shape[0]);
  m.fc1 = weight("mm.1.weight", {m.fc1_out, M * M * H});
  m.fc2 = weight("mm.2.weight", {D, m.fc1_out});
  m.fc1_b = tables_.has(name("mm.1.bias")) ? weight("mm.1.bias", {m.fc1_out}) : -1;
  m.fc2_b = tables_.has(name("mm.2.bias")) ? weight("mm.2.bias", {D}) : -1;
  run(merge);
  set_vision(std::make_unique<vision::Inkling2VisionAdapter>(params), std::move(nodes));
}

bool Inkling2::build(const ModelFile& file, const ModelOptions& o, std::string* err) {
  Config c = read_gguf_config(file);
  const int n_visits = c.core_start + c.n_passes * (c.core_end - c.core_start) + (c.n_phys - c.core_end);
  drafters::TargetSpec target{};
  target.arch = "inkling2_loop";
  target.hidden = c.hidden;
  target.vocab = c.vocab_unpadded;
  target.vocab_padded = c.vocab_padded;
  target.layers = n_visits;
  target.softcap = float(c.softcap);
  target.gguf = true;
  target.has_post_norm_tap = true;
  target.dspark_taps = true;

  std::vector<int> unclaimed;
  drafters_reg_.scan(file, target, nullptr, /*has_dv=*/false, &unclaimed);
  int projector = -1;
  for (int i : unclaimed) {
    if (is_lora_companion(file, i)) continue;  // find_lora's
    const auto& header = file.header().at("companions").at(i);
    if (!header.is_object() || header.value("arch", "") != "clip")
      return *err = "companion file " + std::to_string(i + 1) +
                    ": inkling2_loop requires a supported companion drafter or vision projector", false;
    if (projector >= 0) return *err = "duplicate vision projector for inkling2_loop", false;
    projector = i;
  }

  trained_ctx_ = c.trained_ctx;
  // Every row of a sparse MoE reads its own experts' weights, so verifying more drafts costs nearly in proportion:
  // a block drafter's rounds take the finer width ladder and stop on the device where its confidence falls
  // (Model::draft_widths, adaptive_checkpoints).
  verify_scales_with_width_ = true;
  // Default FP8 KV cache on non-roomy GPUs (matches Qwen3.8-27B default path; verified in docs/design/numerics.md).
  std::vector<Drafter> drafters;
  if (!choose_drafters(o, drafters_reg_.sources(), &drafters, err, &passed_over_)) return false;
  drafters_reg_.validate_selected(file, drafters, target);
  if (!tables_.set_activations(o.activations, declared_activations(file), o.fp4_inputs, err)) return false;

  Tables& T = tables_;
  core_start_ = c.core_start;
  core_end_ = c.core_end;
  n_passes_ = c.n_passes;
  n_phys_ = c.n_phys;
  max_bank_ = (c.n_phys / c.attn_res_block) + 2;

  flyx_block eb{};
  eb.kind = FLYX_BLOCK_EMBED;
  eb.embed.hidden = c.hidden;
  eb.embed.vocab = c.vocab_padded;
  eb.embed.table = T.weight("token_embd.weight", {c.vocab_padded, c.hidden});
  eb.embed.has_norm = 1;
  eb.embed.norm = T.norm("token_embd_norm.weight", c.hidden, 0.0, c.eps);
  embed_ = T.block(eb);

  output_res_query_ = T.weight("output_res_query.weight", {c.hidden});

  flyx_block hb{};
  hb.kind = FLYX_BLOCK_HEAD;
  hb.head.hidden = c.hidden;
  hb.head.vocab = c.vocab_padded;
  hb.head.norm = T.norm("output_norm.weight", c.hidden, 0.0, c.eps);
  hb.head.w = T.has("output.weight") ? T.weight("output.weight", {c.vocab_padded, c.hidden}) : eb.embed.table;
  hb.head.vocab_out = c.vocab_unpadded;
  hb.head.softcap = float(c.softcap);
  // A PEFT adapter given beside the model (--lora), on the physical layers' attention and routed experts and on the
  // head (its lora_b's rows the padded head's, past the vocabulary zero as the head's own are).
  const CompanionLora peft = find_lora(file,
                                       {"rel.q", "rel.k", "rel.v", "rel.o", "rel.gate", "rel.rel", "moe.gate", "moe.up",
                                        "moe.down", "head"},
                                       c.n_phys);
  hb.head.lora = T.lora(peft, "target.head", c.vocab_padded, c.hidden);
  head_ = T.block(hb);

  // Unfold physical layers into execution order: prelude [0..core_start), core [core_start..core_end) x n_passes,
  // epilogue [core_end..n_phys).
  for (int ip = 0; ip < c.core_start; ++ip) visits_.push_back(build_logical_layer(ip, 0, c, peft));
  for (int pass = 0; pass < c.n_passes; ++pass)
    for (int ip = c.core_start; ip < c.core_end; ++ip) visits_.push_back(build_logical_layer(ip, pass, c, peft));
  for (int ip = c.core_end; ip < c.n_phys; ++ip) visits_.push_back(build_logical_layer(ip, 0, c, peft));

  int depth = 0, prelude = 0, loop = 0;
  size_t visit = 0;
  auto attach_depths = [&](int first, int end) {
    for (int layer = first; layer < end; ++layer, ++visit) {
      visits_[visit].residual_bank_depth = depth;
      visits_[visit].loop_bank_depth = loop;
      if (layer % c.attn_res_block == 0) ++depth;
    }
  };
  attach_depths(0, c.core_start);
  prelude = depth;
  for (int pass = 0; pass < c.n_passes; ++pass) {
    if (pass > 0) {
      loop = std::max(0, depth - prelude - 1);
      depth = prelude;
    }
    attach_depths(c.core_start, c.core_end);
  }
  attach_depths(c.core_end, c.n_phys);

  target.embed = embed_;
  target.head = head_;
  for (Drafter kind : drafters) {
    DrafterReach reach;
    const int blk = drafters_reg_.attach(kind, file, T, target, nullptr, &reach);
    add_drafter(kind, blk, reach);
  }
  if (o.vision && projector >= 0) build_vision(file, c, projector);
  finish(c.hidden, c.vocab_unpadded);
  return true;
}

void Inkling2::add_body(std::vector<flyx_node>* p) const {
  p->push_back({FLYX_NODE_RES_RESET, -1, max_bank_, 0});
  int visit = 0;
  for (int i = 0; i < core_start_; ++i, ++visit) {
    drafters_reg_.emit_pre_visit_taps(p, visit);
    p->push_back({FLYX_NODE_RUN, visits_[size_t(visit)].attn, 0, 0});
    p->push_back({FLYX_NODE_RUN, visits_[size_t(visit)].moe, 0, 0});
    drafters_reg_.emit_taps(p, visit + 1);
  }
  p->push_back({FLYX_NODE_LOOP_PRELUDE, -1, 0, 0});
  const int core_len = core_end_ - core_start_;
  for (int pass = 0; pass < n_passes_; ++pass) {
    if (pass > 0) p->push_back({FLYX_NODE_LOOP_NEXT, -1, 0, 0});
    for (int j = 0; j < core_len; ++j, ++visit) {
      drafters_reg_.emit_pre_visit_taps(p, visit);
      p->push_back({FLYX_NODE_RUN, visits_[size_t(visit)].attn, 0, 0});
      p->push_back({FLYX_NODE_RUN, visits_[size_t(visit)].moe, 0, 0});
      drafters_reg_.emit_taps(p, visit + 1);
    }
  }
  for (int i = core_end_; i < n_phys_; ++i, ++visit) {
    drafters_reg_.emit_pre_visit_taps(p, visit);
    p->push_back({FLYX_NODE_RUN, visits_[size_t(visit)].attn, 0, 0});
    p->push_back({FLYX_NODE_RUN, visits_[size_t(visit)].moe, 0, 0});
    drafters_reg_.emit_taps(p, visit + 1);
  }
  p->push_back({FLYX_NODE_RES_MIX, -1, output_res_query_, 0});
  drafters_reg_.emit_post_norm_taps(p, visit);  // tap final output_norm(cur) for DSpark and DFlash2 (visit == 48)
}

std::vector<flyx_node> Inkling2::prefill_program() const {
  std::vector<flyx_node> p;
  p.push_back({FLYX_NODE_RUN, embed_, 0, 0});
  add_body(&p);
  p.push_back({FLYX_NODE_RUN, head_, 1, 0});
  drafters_reg_.emit_contexts(&p);
  return p;
}

std::vector<flyx_node> Inkling2::round_program(int width, int d, bool given) const {
  std::vector<flyx_node> p;
  if (width > 0) p.push_back(given ? flyx_node{FLYX_NODE_GIVEN, -1, width, 0}
                                   : flyx_node{FLYX_NODE_DRAFT, drafters_.at(size_t(d)).block, width, 0});
  p.push_back({FLYX_NODE_RUN, embed_, 0, 0});
  add_body(&p);
  p.push_back({FLYX_NODE_RUN, head_, 0, 0});
  p.push_back({FLYX_NODE_ACCEPT, -1, width, 0});
  p.push_back({FLYX_NODE_COMMIT, -1, 0, 0});
  drafters_reg_.emit_contexts(&p);
  return p;
}

interfaces::ModelPassLayers Inkling2::pass_layers() const {
  const auto& d = desc();
  const auto& embed = d.blocks[embed_].embed;
  const auto& head = d.blocks[head_].head;
  return {embed_, head_, d.weights[embed.table].t->nbytes, d.weights[head.w].t->nbytes, head.w == embed.table};
}

interfaces::LayerWork Inkling2::layer_work(const interfaces::LayerWorkInput& in) const {
  if (in.kind != interfaces::LayerKind::transformer) return build_pass_layer_work(in, desc(), embed_, head_);
  interfaces::LayerWork out;
  out.layer_index = in.layer_index;
  out.rows = in.shape.rows;
  out.context_pos = in.shape.context_pos;
  if (in.layer_index < 0 || size_t(in.layer_index) >= visits_.size()) {
    out.valid = false;
    out.error = "layer " + std::to_string(in.layer_index) + " out of range (0.." +
                std::to_string(int(visits_.size()) - 1) + ")";
    return out;
  }
  const LogicalLayer& ll = visits_[size_t(in.layer_index)];
  const flyx_block& ab = desc().blocks[ll.attn];
  const flyx_block& mb = desc().blocks[ll.moe];
  if (ab.kind != FLYX_BLOCK_REL_ATTN || mb.kind != FLYX_BLOCK_MOE) {
    out.valid = false;
    out.error = "layer " + std::to_string(in.layer_index) + " has an unsupported block kind";
    return out;
  }
  auto weight_bytes = [&](int w) -> double {
    if (w < 0 || w >= desc().n_weights || !desc().weights[w].t) return -1.0;
    return double(desc().weights[w].t->nbytes);
  };
  auto sum = [&](std::initializer_list<int> ws) -> double {
    double t = 0.0;
    for (int w : ws) {
      const double b = weight_bytes(w);
      if (b < 0.0) return -1.0;
      t += b;
    }
    return t;
  };
  const auto& a = ab.rel_attn;
  const auto& m = mb.moe;
  interfaces::LayerDims dims;
  dims.hidden = a.hidden;
  dims.n_heads = a.n_heads;
  dims.n_kv = a.n_kv;
  dims.head_dim = a.head_dim;
  dims.sliding_window = a.window;
  dims.attn_qkv_bytes = sum({a.q, a.k, a.v});
  dims.attn_o_bytes = sum({a.o});
  dims.n_experts = m.n_experts;
  dims.top_k = m.top_k;
  dims.expert_inter = m.inter;
  dims.moe_router_bytes = sum({m.router});
  const double gate_up = weight_bytes(m.gate_up);
  const double down = weight_bytes(m.down);
  if (gate_up < 0.0 || down < 0.0 || m.n_experts <= 0 || dims.attn_qkv_bytes < 0.0 ||
      dims.attn_o_bytes < 0.0 || dims.moe_router_bytes < 0.0) {
    out.valid = false;
    out.error = "layer " + std::to_string(in.layer_index) + " has unresolved weights";
    return out;
  }
  dims.moe_expert_one_bytes = (gate_up + down) / double(m.n_experts);
  out = build_layer_work(in, dims);
  for (auto& stage : out.stages) {
    if (stage.stage_id.starts_with("attn_")) {
      stage.dims.residual_bank_depth = ll.residual_bank_depth;
      stage.dims.loop_bank_depth = a.loop_rank ? ll.loop_bank_depth : 0;
      stage.dims.loop_rank = a.loop_rank;
    } else if (stage.stage_id.starts_with("moe_")) {
      stage.dims.residual_bank_depth = ll.residual_bank_depth + a.res_push;
      stage.dims.loop_bank_depth = m.loop_rank ? ll.loop_bank_depth : 0;
      stage.dims.loop_rank = m.loop_rank;
    }
  }
  return out;
}

}  // namespace

// ---- the resource manifest (models/inkling2/model_tree.h): built from the nested object tree ----------------

namespace {

uint64_t view_bytes(const flyx_tensor_view* t) { return t ? t->nbytes : 0; }

uint64_t view_numel_local(const flyx_tensor_view* t) {
  if (!t) return 0;
  uint64_t n = 1;
  for (int di = 0; di < t->ndim; ++di) n *= uint64_t(t->shape[di]);
  return n;
}

uint64_t packed_dense_weight_bytes(const flyx_weight& w, const char* suffix) {
  auto a256 = [](uint64_t b) { return interfaces::op_sizing::align_up(b, interfaces::op_sizing::kBufferAlignBytes); };
  uint64_t b = 0;
  if (w.t) {
    uint64_t payload = w.t->nbytes;
    if (w.t->ndim == 1 && w.t->shape[0] > 0) {
      payload = std::max(payload, uint64_t(w.t->shape[0]) * sizeof(float));
    }
    // Account for 256-byte plane alignment across packed payload + scale planes (up to 3 planes).
    b += a256(payload);
    if (w.t->ndim == 2 && w.t->shape[0] > 0 && w.t->shape[1] > 0 &&
        (std::strstr(suffix, "ffn_gate_inp") != nullptr || std::strstr(suffix, "sink") != nullptr ||
         std::strstr(suffix, "conv") != nullptr)) {
      b += a256(uint64_t(w.t->shape[0]) * uint64_t(w.t->shape[1]) * sizeof(float));
    }
  }
  if (w.scale) b += a256(w.scale->nbytes);
  if (w.scale2) b += a256(w.scale2->nbytes);
  // Up to 2 extra aligned auxiliary planes (e.g. stacked scale / packed block scale buffers).
  if (b > 0) b += 2 * interfaces::op_sizing::kBufferAlignBytes;
  return b;
}

bool is_moe_dense_suffix(const char* suffix) {
  return std::strncmp(suffix, "ffn_", 4) == 0 || std::strncmp(suffix, "exp_probs_", 10) == 0 ||
         std::strncmp(suffix, "loop_ffn_", 9) == 0;
}

bool is_q8_block_weight(int32_t dt) {
  return dt >= FLYX_DT_GGML_Q4_0 && dt <= FLYX_DT_GGML_Q2_0 && dt != FLYX_DT_GGML_NVFP4 && dt != FLYX_DT_GGML_MXFP4;
}

// Fill per-physical-layer weight byte counts and dtypes from target "blk.<n>." weights only (excluding companion
// drafter/vision blocks whose tensors also use "blk.<n>." names, e.g. DSpark blk.0..2).
void populate_layer_weights(const flyx_model_desc& d, const std::vector<uint8_t>& is_target_layer_w,
                            std::vector<PhysicalLayerSpec>* layers) {
  const int n_phys = int(layers->size());
  bool model_has_q8 = false;
  for (int w = 0; w < d.n_weights; ++w) {
    const flyx_weight& weight = d.weights[w];
    if (!weight.t || !weight.t->name) continue;
    if (is_q8_block_weight(weight.t->dtype)) model_has_q8 = true;
    if (size_t(w) >= is_target_layer_w.size() || !is_target_layer_w[size_t(w)]) continue;
    if (std::strncmp(weight.t->name, "blk.", 4) != 0) continue;
    char* dot = nullptr;
    const long p = std::strtol(weight.t->name + 4, &dot, 10);
    if (!dot || *dot != '.' || p < 0 || p >= n_phys) continue;
    PhysicalLayerSpec& ls = (*layers)[size_t(p)];
    const char* suffix = dot + 1;
    const uint64_t bytes = view_bytes(weight.t) + view_bytes(weight.scale) + view_bytes(weight.scale2);
    if (std::strstr(suffix, "_exps") != nullptr) {
      ls.expert_bytes += bytes;
      if (std::strstr(suffix, "gate_up_exps.weight") != nullptr ||
          std::strstr(suffix, "gate_exps.weight") != nullptr) {
        ls.expert_dtype = static_cast<flyx_dtype>(weight.t->dtype);
      }
      if (is_q8_block_weight(weight.t->dtype)) ls.has_q8_dense = true;
    } else if (is_moe_dense_suffix(suffix)) {
      ls.moe_dense_bytes += packed_dense_weight_bytes(weight, suffix);
      if (is_q8_block_weight(weight.t->dtype)) ls.has_q8_dense = true;
    } else {
      ls.attn_dense_bytes += packed_dense_weight_bytes(weight, suffix);
      if (is_q8_block_weight(weight.t->dtype)) ls.has_q8_dense = true;
    }
  }
  if (model_has_q8) {
    for (auto& ls : *layers) ls.has_q8_dense = true;
  }
}

}  // namespace

void Inkling2::ensure_model_tree() const {
  std::call_once(tree_once_, [this] {
    const flyx_model_desc& d = desc();
    InklingTreeSpec spec;
    spec.hidden = d.hidden;
    spec.vocab_padded = (embed_ >= 0 && embed_ < d.n_blocks) ? d.blocks[embed_].embed.vocab : d.vocab;
    spec.vocab_unpadded = (head_ >= 0 && head_ < d.n_blocks) ? d.blocks[head_].head.vocab_out : d.vocab;
    spec.core_start = core_start_;
    spec.core_end = core_end_;
    spec.n_passes = n_passes_;
    spec.layers.resize(size_t(n_phys_));
    std::vector<bool> seen(size_t(n_phys_), false);
    const int core_len = core_end_ - core_start_;
    std::vector<uint8_t> is_target_layer_w(size_t(std::max(d.n_weights, 0)), 0);
    auto mark_tw = [&](int w) {
      if (w >= 0 && size_t(w) < is_target_layer_w.size()) is_target_layer_w[size_t(w)] = 1;
    };
    for (size_t v = 0; v < visits_.size(); ++v) {
      const auto& a = d.blocks[visits_[v].attn].rel_attn;
      const auto& m = d.blocks[visits_[v].moe].moe;
      for (int w : {a.q_norm_in.w, a.k_norm_in.w, a.v_norm_in.w, a.k_conv_proj, a.v_conv_proj, a.q, a.k, a.v, a.o,
                    a.gate, a.rel, a.rel_bias, a.q_clip_w, a.rel_clip_w, a.sink_proj, a.k_conv, a.v_conv, a.post_conv,
                    a.res_query, a.loop_msg_query})
        mark_tw(w);
      for (int j = 0; j < 3; ++j) {
        mark_tw(a.loop_ctrl_down[j]);
        mark_tw(a.loop_ctrl_gain[j]);
        mark_tw(a.loop_ctrl_forget[j]);
      }
      // Adapters are not counted by their stored tensors (a --lora companion's are not named blk.<n>. at all): the
      // layer's nodes take them below as the backend carves them.
      for (int w : {m.norm.w, m.router, m.router_bias, m.gate_up, m.down, m.post_conv, m.res_query, m.loop_ctrl_down,
                    m.loop_ctrl_gain, m.loop_ctrl_forget})
        mark_tw(w);
      if (a.loop_rank > spec.gate_rank) spec.gate_rank = a.loop_rank;
      const int iv = int(v);
      const int p = iv < core_start_ ? iv : iv < core_start_ + n_passes_ * core_len
                                                ? core_start_ + (iv - core_start_) % core_len
                                                : core_end_ + (iv - core_start_ - n_passes_ * core_len);
      if (p < 0 || p >= n_phys_ || seen[size_t(p)]) continue;
      seen[size_t(p)] = true;
      PhysicalLayerSpec& ls = spec.layers[size_t(p)];
      ls.physical_layer = p;
      ls.is_swa = a.window > 0;
      ls.window = a.window;
      ls.res_push = a.res_push != 0;
      ls.n_heads = a.n_heads;
      ls.n_kv = a.n_kv;
      ls.head_dim = a.head_dim;
      ls.d_rel = a.d_rel;
      ls.conv = a.conv;
      ls.n_experts = m.n_experts;
      ls.top_k = m.top_k;
      ls.inter = m.inter;
      ls.has_q8_dense = false;
      int a_rank = 0;
      for (const auto& lr : a.lora) a_rank = std::max(a_rank, lr.rank);
      int m_rank = 0;
      for (const auto& lr : m.lora) m_rank = std::max(m_rank, lr.rank);
      ls.lora_rank = a_rank;
      ls.moe_lora_rank = m_rank;
      // The physical layer's adapters (every visit reads the same ones; the carve holds them once) as the backend carves
      // them: the padded rank, zeros for the block's unadapted linears (adapter_sizing).  The carve pins their blocks.
      ls.attn_dense_bytes += interfaces::adapter_sizing::block_bytes(d, visits_[v].attn);
      ls.moe_dense_bytes += interfaces::adapter_sizing::block_bytes(d, visits_[v].moe);
      if (m.expert_prior && m.n_experts > 0) {
        ls.expert_prior.assign(m.expert_prior, m.expert_prior + m.n_experts);
      }
    }
    populate_layer_weights(d, is_target_layer_w, &spec.layers);
    const auto layers = pass_layers();
    auto align256 = [](uint64_t b) { return (b + 255ull) & ~255ull; };
    uint64_t embed_norm = 0, head_norm = 0;
    for (int b = 0; b < d.n_blocks; ++b) {
      if (d.blocks[b].kind == FLYX_BLOCK_EMBED && d.blocks[b].embed.has_norm && d.blocks[b].embed.norm.w >= 0) {
        const auto* t = d.weights[d.blocks[b].embed.norm.w].t;
        embed_norm = align256(std::max(view_bytes(t), view_numel_local(t) * sizeof(float)));
      }
      if (d.blocks[b].kind == FLYX_BLOCK_HEAD && d.blocks[b].head.norm.w >= 0) {
        const auto* t = d.weights[d.blocks[b].head.norm.w].t;
        head_norm = align256(std::max(view_bytes(t), view_numel_local(t) * sizeof(float)));
      }
    }
    spec.embed_bytes = align256(layers.embed_bytes) + embed_norm;
    spec.head_tied = layers.tied;
    spec.head_bytes = layers.tied ? 0 : align256(layers.head_bytes) + head_norm;
    if (head_ >= 0 && head_ < d.n_blocks && d.blocks[head_].kind == FLYX_BLOCK_HEAD) {
      spec.head_lora_rank = d.blocks[head_].head.lora.rank;
      // The head's adapter (b over the padded vocabulary) as carved, on the object holding the head's residency: the
      // head's own, or the embedding's where the head reads its table.
      (layers.tied ? spec.embed_bytes : spec.head_bytes) += interfaces::adapter_sizing::block_bytes(d, head_);
    }
    int done = 0;
    for (const flyx_node& n : prefill_program()) {
      if (n.kind == FLYX_NODE_RUN && n.block >= 0 && d.blocks[n.block].kind == FLYX_BLOCK_MOE) ++done;
      if (n.kind != FLYX_NODE_TAP) continue;
      const TapShape tap{done, (n.arg1 & FLYX_TAP_NORMED) != 0};
      bool seen_tap = false;
      for (const auto& t : spec.taps) seen_tap |= t.after_visits == tap.after_visits && t.normed == tap.normed;
      if (!seen_tap) spec.taps.push_back(tap);
    }
    auto is_q8_weight = [&](int w) -> bool {
      if (w < 0 || w >= d.n_weights || !d.weights[w].t) return false;
      const int32_t dt = int32_t(d.weights[w].t->dtype);
      return dt >= FLYX_DT_GGML_Q4_0 && dt <= FLYX_DT_GGML_Q2_0 && dt != FLYX_DT_GGML_NVFP4 && dt != FLYX_DT_GGML_MXFP4;
    };
    auto merge_drafter_dims = [&](int hidden, int n_heads, int n_kv, int head_dim, int inter, int block_w, int n_taps) {
      DrafterShape& dr = spec.drafter;
      if (!dr.present) {
        dr.present = true;
        dr.hidden = hidden;
        dr.n_heads = n_heads;
        dr.n_kv = n_kv;
        dr.head_dim = head_dim;
        dr.inter = inter;
        dr.block = block_w;
        dr.n_taps = n_taps;
      } else {
        dr.hidden = std::max(dr.hidden, hidden);
        dr.n_heads = std::max(dr.n_heads, n_heads);
        dr.n_kv = std::max(dr.n_kv, n_kv);
        dr.head_dim = std::max(dr.head_dim, head_dim);
        dr.inter = std::max(dr.inter, inter);
        dr.block = std::max(dr.block, block_w);
        dr.n_taps = std::max(dr.n_taps, n_taps);
      }
    };
    for (int b = 0; b < d.n_blocks; ++b) {
      const flyx_block& blk = d.blocks[b];
      if (blk.kind == FLYX_BLOCK_DSPARK) {
        const auto& ds = blk.dspark;
        if (is_q8_weight(ds.markov_w2) || is_q8_weight(ds.joint_proj)) spec.extra_q8_gemm = true;
        for (int i = 0; i < ds.layers; ++i) {
          const auto& l = d.blocks[ds.first_layer + i].dspark_layer;
          for (int w : {l.q, l.k, l.v, l.o, l.k_ctx, l.v_ctx, l.gate, l.up, l.down})
            if (is_q8_weight(w)) spec.extra_q8_gemm = true;
        }
        merge_drafter_dims(ds.hidden, ds.n_heads, ds.n_kv, ds.head_dim, ds.inter, ds.block, ds.n_taps);
        DrafterShape& dr = spec.drafter;
        dr.markov_rank = std::max(dr.markov_rank, ds.markov_rank);
        dr.vocab_out = std::max(dr.vocab_out, ds.vocab_out);
        dr.layers += ds.layers;
        for (int i = 0; i < ds.layers; ++i) dr.window.push_back(d.blocks[ds.first_layer + i].dspark_layer.window);
      } else if (blk.kind == FLYX_BLOCK_DFLASH2) {
        const auto& df = blk.dflash2;
        spec.extra_k_max = std::max({spec.extra_k_max, df.hidden, df.inter, df.n_heads * df.head_dim,
                                     df.n_taps * d.hidden});
        spec.extra_cx = std::max(spec.extra_cx, df.hidden);
        spec.extra_ckv = std::max(spec.extra_ckv, df.layers * 2 * df.n_kv * df.head_dim);
        if (df.q8_weights || is_q8_weight(df.fc) || is_q8_weight(df.sel_hid)) spec.extra_q8_gemm = true;
        for (int i = 0; i < df.layers; ++i) {
          const auto& l = d.blocks[df.first_layer + i].dflash2_layer;
          for (int w : {l.q, l.k, l.v, l.o, l.gate, l.up, l.down, l.attn_conv_proj, l.mlp_conv_proj})
            if (is_q8_weight(w)) spec.extra_q8_gemm = true;
        }
        merge_drafter_dims(df.hidden, df.n_heads, df.n_kv, df.head_dim, df.inter, df.block, df.n_taps);
        DrafterShape& dr = spec.drafter;
        dr.stage_taps = std::max(dr.stage_taps, df.n_taps);
        dr.ckv_layers = std::max(dr.ckv_layers, df.layers);
        dr.layers += df.layers;
        for (int i = 0; i < df.layers; ++i) dr.window.push_back(df.window);
      } else if (blk.kind == FLYX_BLOCK_DSPINE) {
        const auto& sp = blk.dspine;
        spec.extra_k_max = std::max({spec.extra_k_max, sp.hidden, sp.inter, sp.n_heads * sp.head_dim,
                                     sp.n_taps * d.hidden, sp.code, sp.rank});
        spec.extra_cx = std::max(spec.extra_cx, sp.hidden);
        spec.extra_ckv = std::max(spec.extra_ckv, sp.layers * 2 * sp.n_kv * sp.head_dim);
        if (is_q8_weight(sp.fc)) spec.extra_q8_gemm = true;
        for (int i = 0; i < sp.layers; ++i) {
          const auto& l = d.blocks[sp.first_layer + i].dspine_layer;
          for (int w : {l.q, l.k, l.v, l.o, l.gate, l.up, l.down})
            if (is_q8_weight(w)) spec.extra_q8_gemm = true;
        }
        merge_drafter_dims(sp.hidden, sp.n_heads, sp.n_kv, sp.head_dim, sp.inter, sp.block, sp.n_taps);
        DrafterShape& dr = spec.drafter;
        dr.stage_taps = std::max(dr.stage_taps, sp.n_taps);
        dr.ckv_layers = std::max(dr.ckv_layers, sp.layers);
        dr.layers += sp.layers;
        for (int i = 0; i < sp.layers; ++i) dr.window.push_back(sp.window);
      } else if (blk.kind == FLYX_BLOCK_EAGLE4) {
        const auto& e = blk.eagle4;
        spec.extra_k_max = std::max({spec.extra_k_max, 2 * e.hidden, e.n_heads * e.head_dim, e.inter,
                                     e.n_taps * e.target_hidden, e.cand_rank});
        merge_drafter_dims(e.hidden, e.n_heads, e.n_kv, e.head_dim, e.inter, 1, e.n_taps);
        spec.drafter.stage_taps = std::max(spec.drafter.stage_taps, e.n_taps);
      } else if (blk.kind == FLYX_BLOCK_MTP && drafters::mtp_weight_parts_refusal(d, b).empty()) {
        const auto& a = d.blocks[blk.mtp.attn].attn;
        const auto& f = d.blocks[blk.mtp.mlp];
        const int fi = f.kind == FLYX_BLOCK_MLP ? f.mlp.inter : f.moe.inter;
        merge_drafter_dims(a.hidden, a.n_heads, a.n_kv, a.head_dim, fi, 1, 0);
      } else if (blk.kind == FLYX_BLOCK_KV_SHARED_MTP) {
        const auto& g = blk.kv_shared_mtp;
        int nh = 0, nkv = 0, hd = 0, fi = 0;
        for (int i = 0; i < g.layers; ++i) {
          const auto& a = d.blocks[g.first_layer + 2 * i].attn;
          nh = std::max(nh, a.n_heads);
          nkv = std::max(nkv, a.n_kv);
          hd = std::max(hd, a.head_dim);
          fi = std::max(fi, d.blocks[g.first_layer + 2 * i + 1].mlp.inter);
        }
        merge_drafter_dims(g.hidden, nh, nkv, hd, fi, 1, 0);
      } else if (blk.kind == FLYX_BLOCK_DV) {
        const auto& v = blk.dv;
        merge_drafter_dims(v.hidden, 0, 0, 0, 0, v.slots, 0);
      }
    }
    // All drafters' weights, one object per drafter_weights part in the binding's order.
    if (spec.drafter.present) {
      for (const drafters::DrafterWeightPart& p :
           drafters::drafter_weight_parts(d, [&d](int w) { return common::packed_weight_bytes(d, w); }))
        spec.drafter.parts.push_back(
            {p.name, p.bytes, p.read_by_context, p.context_reads_target_head, p.draft_embed_read, p.context_embed_read});
    }
    cached_tree_ = build_inkling_model_tree(spec);
  });
}

const interfaces::ModuleNode* Inkling2::model_tree() const {
  ensure_model_tree();
  return &cached_tree_;
}

interfaces::GeneratedManifest Inkling2::generate_tree_manifest(
    const interfaces::ManifestRequest& request, const interfaces::ManifestGenOptions& opts,
    const interfaces::TreePlacementSpec* placement) const {
  ensure_model_tree();
  return generate_manifest(cached_tree_, request, opts, placement);
}

interfaces::ResourceManifest Inkling2::resource_manifest(const interfaces::ManifestRequest& request) const {
  interfaces::ManifestGenOptions opts;
  opts.granularity = interfaces::StepGranularity::layer_visit;
  opts.expert_group_size = request.expert_group > 0 ? request.expert_group : 8;
  opts.per_layer_moe_stage_dtype = false;
  return generate_tree_manifest(request, opts, nullptr).manifest;
}

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err) {
  auto m = std::make_unique<Inkling2>(file);
  return m->build(file, o, err) ? std::move(m) : nullptr;
}

std::span<const uint16_t> default_expert_scores(uint64_t router, size_t experts) {
  for (const auto& row : kDefaultRows)
    if (router == row.router && experts == std::size(row.scores)) return row.scores;
  return {};
}

}  // namespace flyx::models::inkling2
