// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/vision/qwen3vl.h"

#include <climits>
#include <cmath>
#include <stdexcept>

#include "models/gguf.h"
#include "models/vision/preprocess.h"

namespace flyx::models::vision {

using nlohmann::json;

bool is_mmproj_header(const json& h) {
  if (!GgufMeta::is_header(h)) return false;
  if (h.value("arch", "") != "clip") return false;
  const json& g = h.at("gguf");
  if (!g.is_object()) return false;
  if (g.value("general.type", "") == "mmproj") return true;
  return g.contains("clip.has_vision_encoder") &&
         ((g["clip.has_vision_encoder"].is_boolean() && g["clip.has_vision_encoder"].get<bool>()) ||
          (g["clip.has_vision_encoder"].is_number_integer() && g["clip.has_vision_encoder"].get<int>() != 0));
}

int find_projector(const ModelFile& file, const std::vector<int>& unclaimed, bool (*takes)(const json& header)) {
  int projector = -1;
  for (int i : unclaimed) {
    const std::string what = "companion file " + std::to_string(i + 1) + ": ";
    if (!takes(file.header().at("companions").at(size_t(i))))
      throw std::runtime_error(what + "no drafter, LoRA adapter or vision projector this model takes");
    if (projector >= 0) throw std::runtime_error(what + "a second vision projector");
    projector = i;
  }
  return projector;
}

void read_qwen3vl_mmproj(const json& h, int companion_idx, int target_hidden, Qwen3VlConfig* out,
                         const std::string& what) {
  const json& g = h.at("gguf");
  const std::string proj = g.value("clip.projector_type", "");
  if (proj != "qwen3vl_merger" && proj != "qwen35")
    throw std::runtime_error(what + "unsupported mmproj projector_type '" + proj + "' (need qwen3vl_merger)");
  auto req_i = [&](const char* key) -> int {
    if (!g.contains(key) || !g.at(key).is_number_integer())
      throw std::runtime_error(what + "missing mmproj key " + key);
    const int64_t val = g.at(key).get<int64_t>();
    if (val <= 0 || val > INT_MAX) throw std::runtime_error(what + "invalid mmproj key " + key);
    return int(val);
  };
  Qwen3VlConfig v{};
  v.enabled = true;
  v.companion = companion_idx;
  v.depth = req_i("clip.vision.block_count");
  v.hidden = req_i("clip.vision.embedding_length");
  v.inter = req_i("clip.vision.feed_forward_length");
  v.n_heads = req_i("clip.vision.attention.head_count");
  v.patch_size = req_i("clip.vision.patch_size");
  v.merge_size = g.contains("clip.vision.spatial_merge_size") ? req_i("clip.vision.spatial_merge_size") : 2;
  v.out_hidden = req_i("clip.vision.projection_dim");
  if (v.out_hidden != target_hidden)
    throw std::runtime_error(what + "mmproj projection_dim (" + std::to_string(v.out_hidden) +
                             ") does not match model hidden size (" + std::to_string(target_hidden) + ")");
  if (v.hidden % v.n_heads != 0) throw std::runtime_error(what + "mmproj hidden not divisible by head_count");
  v.head_dim = v.hidden / v.n_heads;
  if (v.head_dim % 4 != 0 || v.hidden > kMaxWidth || v.inter > kMaxWidth || v.depth > kMaxLayers ||
      v.patch_size > 64 || v.merge_size > 16)
    throw std::runtime_error(what + "invalid mmproj vision dimensions");
  if (g.contains("clip.vision.attention.layer_norm_epsilon") &&
      g["clip.vision.attention.layer_norm_epsilon"].is_number())
    v.eps = g["clip.vision.attention.layer_norm_epsilon"].get<double>();
  if (!(v.eps > 0.0) || !std::isfinite(v.eps))
    throw std::runtime_error(what + "invalid mmproj layer_norm_epsilon");
  auto read_rgb_triple = [&](const char* key, const char* label, float dst[3], bool positive) {
    if (!g.contains(key) || !g[key].is_array() || g[key].size() != 3) return;
    for (int c = 0; c < 3; ++c) {
      if (!g[key][size_t(c)].is_number()) throw std::runtime_error(what + "invalid mmproj " + label);
      dst[c] = g[key][size_t(c)].get<float>();
      if (!std::isfinite(dst[c]))
        throw std::runtime_error(what + (positive ? "invalid mmproj " : "non-finite mmproj ") + label);
      if (positive && !(dst[c] > 0.0f)) throw std::runtime_error(what + "invalid mmproj " + label);
    }
  };
  read_rgb_triple("clip.vision.image_mean", "image_mean", v.mean, false);
  read_rgb_triple("clip.vision.image_std", "image_std", v.std, true);
  if (g.contains("clip.vision.is_deepstack_layers") && g["clip.vision.is_deepstack_layers"].is_array()) {
    for (const auto& flag : g["clip.vision.is_deepstack_layers"]) {
      const bool on = (flag.is_boolean() && flag.get<bool>()) ||
                      (flag.is_number_integer() && flag.get<int>() != 0);
      if (on) throw std::runtime_error(what + "mmproj deepstack visual layers are not supported yet");
    }
  }
  *out = v;
}

Qwen3VlBuilt build_qwen3vl_vision(const ModelFile& file, Tables& T, const Qwen3VlConfig& v, int target_vocab) {
  auto vn = [&](const std::string& name) -> std::string {
    return v.companion >= 0 ? ModelFile::companion_name(v.companion, name) : name;
  };
  auto opt_weight = [&](const std::string& name, std::vector<int64_t> shape) -> int {
    const std::string k = vn(name);
    return T.has(k) ? T.weight(k, std::move(shape)) : -1;
  };
  const int H = v.hidden, I = v.inter, P = v.patch_size, M = v.merge_size;
  const int slice_dim = 3 * P * P;
  const bool has_t1 = T.has(vn("v.patch_embd.weight.1"));
  const int temporal = has_t1 ? 2 : 1;
  const int in_dim = temporal * slice_dim;

  const flyx_tensor_view* pos_t = file.tensor(vn("v.position_embd.weight"));
  if (!pos_t || pos_t->ndim != 2 || pos_t->shape[0] <= 0 || pos_t->shape[0] > INT_MAX || pos_t->shape[1] != H)
    throw std::runtime_error("mmproj: missing or invalid v.position_embd.weight");
  const int num_pos = int(pos_t->shape[0]);
  const int pos_side = int(std::llround(std::sqrt(double(num_pos))));
  if (pos_side <= 0 || int64_t(pos_side) * pos_side != num_pos)
    throw std::runtime_error("mmproj: v.position_embd.weight row count is not a positive square");

  std::vector<flyx_node> vnodes;
  {
    flyx_block b{};
    b.kind = FLYX_BLOCK_VISION_STEM;
    auto& st = b.vision_stem;
    st.in_dim = in_dim;
    st.hidden = H;
    st.patch_w = T.weight(vn("v.patch_embd.weight"), {H, 3, P, P});
    st.patch_w2 = has_t1 ? T.weight(vn("v.patch_embd.weight.1"), {H, 3, P, P}) : -1;
    st.patch_b = opt_weight("v.patch_embd.bias", {H});
    st.pos_mode = FLYX_VPOS_BILINEAR_2D;
    st.pos_w = T.weight(vn("v.position_embd.weight"), {num_pos, H});
    st.pos_grid_h = pos_side;
    st.pos_grid_w = pos_side;
    st.merge_size = M;
    st.cls_token = st.cls_position = -1;
    st.pre_norm = {FLYX_NORM_LAYER, -1, -1, 0, 0.0, v.eps};
    vnodes.push_back({FLYX_NODE_RUN, T.block(b), 0, 0});
  }

  for (int l = 0; l < v.depth; ++l) {
    const std::string p = "v.blk." + std::to_string(l) + ".";
    {
      flyx_block b{};
      b.kind = FLYX_BLOCK_VIT_ATTN;
      auto& a = b.vit_attn;
      a.hidden = H;
      a.n_heads = v.n_heads;
      a.head_dim = v.head_dim;
      a.rope_mode = FLYX_VROPE_AXIAL_2D;
      a.merge_size = M;
      a.theta = v.rope_theta;
      a.norm = T.vnorm(FLYX_NORM_LAYER, vn(p + "ln1.weight"), vn(p + "ln1.bias"), H, 0.0, v.eps);
      a.q_norm = {FLYX_NORM_LAYER, -1, -1, 0, 0.0, v.eps};
      a.k_norm = {FLYX_NORM_LAYER, -1, -1, 0, 0.0, v.eps};
      a.qkv = T.weight(vn(p + "attn_qkv.weight"), {3 * H, H});
      a.qkv_b = opt_weight(p + "attn_qkv.bias", {3 * H});
      a.q = a.k = a.v = a.q_b = a.k_b = a.v_b = -1;
      a.o = T.weight(vn(p + "attn_out.weight"), {H, H});
      a.o_b = opt_weight(p + "attn_out.bias", {H});
      a.layer_scale = -1;
      vnodes.push_back({FLYX_NODE_RUN, T.block(b), 0, 0});
    }
    {
      flyx_block b{};
      b.kind = FLYX_BLOCK_VIT_MLP;
      auto& f = b.vit_mlp;
      f.hidden = H;
      f.inter = I;
      f.gated = 0;
      f.act = FLYX_VACT_GELU_TANH;
      f.norm = T.vnorm(FLYX_NORM_LAYER, vn(p + "ln2.weight"), vn(p + "ln2.bias"), H, 0.0, v.eps);
      f.fc1 = T.weight(vn(p + "ffn_up.weight"), {I, H});
      f.fc1_b = opt_weight(p + "ffn_up.bias", {I});
      f.gate = f.gate_b = -1;
      f.fc2 = T.weight(vn(p + "ffn_down.weight"), {H, I});
      f.fc2_b = opt_weight(p + "ffn_down.bias", {H});
      f.layer_scale = -1;
      vnodes.push_back({FLYX_NODE_RUN, T.block(b), 0, 0});
    }
  }

  {
    const int merged = H * M * M;
    flyx_block b{};
    b.kind = FLYX_BLOCK_VISION_MERGE;
    auto& mg = b.vision_merge;
    mg.in_hidden = H;
    mg.merge_size = M;
    mg.merge_mode = FLYX_VMERGE_SPATIAL_CONCAT;
    mg.post_norm = 0;
    mg.fc1_out = merged;
    mg.out_hidden = v.out_hidden;
    mg.act = FLYX_VACT_GELU;
    mg.norm = T.vnorm(FLYX_NORM_LAYER, vn("v.post_ln.weight"), vn("v.post_ln.bias"), H, 0.0, v.eps);
    mg.fc1 = T.weight(vn("mm.0.weight"), {merged, merged});
    mg.fc1_b = opt_weight("mm.0.bias", {merged});
    mg.fc2 = T.weight(vn("mm.2.weight"), {v.out_hidden, merged});
    mg.fc2_b = opt_weight("mm.2.bias", {v.out_hidden});
    vnodes.push_back({FLYX_NODE_RUN, T.block(b), 0, 0});
  }

  int32_t img_tok = v.image_token_id;
  if (img_tok < 0) img_tok = find_added_token(file, "<|image_pad|>");
  if (img_tok < 0 || img_tok >= target_vocab)
    throw std::runtime_error("vision encoder requires <|image_pad|> token in the model vocabulary");

  Qwen35VisionParams vp{};
  vp.patch_size = P;
  vp.temporal_patch_size = temporal;
  vp.merge_size = M;
  vp.out_hidden = v.out_hidden;
  vp.placeholder_token = img_tok;
  vp.min_pixels = v.min_pixels;
  vp.max_pixels = v.max_pixels;
  for (int i = 0; i < 3; ++i) vp.image_mean[i] = v.mean[i], vp.image_std[i] = v.std[i];
  return {std::make_unique<Qwen35VisionAdapter>(vp), std::move(vnodes)};
}

}  // namespace flyx::models::vision
