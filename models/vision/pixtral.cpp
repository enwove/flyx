// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/vision/pixtral.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>

#include "models/gguf.h"
#include "models/vision/mistral_image.h"
#include "models/vision/qwen3vl.h"
#include "models/vision/vit_layer.h"

namespace flyx::models::vision {
namespace {

using nlohmann::json;

std::runtime_error refused(const std::string& why) { return std::runtime_error("pixtral mmproj: " + why); }

// The row of [IMG_BREAK]'s embedding llama.cpp's converter copies out of the text model for its own graph; here the
// text model embeds the token itself.
constexpr const char* kImgBreakRow = "v.token_embd.img_break";

// A file's patch side and image side at most these, as models/model.h bounds its widths: far past any tower's, and
// the products the description takes of them fit an int with room.
constexpr int kMaxPatchSize = 64, kMaxImageSize = 1 << 15;

}  // namespace

bool is_pixtral_mmproj(const json& header) {
  return is_mmproj_header(header) && GgufMeta(header).text_or("projector_type", "") == "pixtral";
}

PixtralConfig read_pixtral_mmproj(const json& header, const std::vector<std::string>& names,
                                  const PixtralTarget& target) {
  const GgufMeta meta(header);
  const std::string type = meta.text_or("projector_type", "");
  if (type != "pixtral") throw refused("projector_type '" + type + "' is not a Pixtral projector");
  auto has = [&](const char* tensor) { return std::find(names.begin(), names.end(), tensor) != names.end(); };
  if (!has("mm.patch_merger.weight") || !has("mm.input_norm.weight"))
    throw refused("no patch merger (mm.patch_merger, mm.input_norm): Pixtral-12B's tower, not Mistral 3's, which is "
                  "the one supported (NemoChonk's)");
  if (!has("mm.1.weight") || !has("mm.2.weight")) throw refused("no adapter (mm.1, mm.2)");

  PixtralConfig c;
  c.layers = meta.count("vision.block_count");
  c.hidden = meta.count("vision.embedding_length");
  c.inter = meta.count("vision.feed_forward_length");
  c.heads = meta.count("vision.attention.head_count");
  c.patch_size = meta.count("vision.patch_size");
  c.merge_size = meta.count("vision.spatial_merge_size");
  c.max_image_size = meta.has("vision.preproc_image_size") ? meta.count("vision.preproc_image_size")
                                                           : meta.count("vision.image_size");
  c.out_hidden = meta.count("vision.projection_dim");
  c.eps = meta.real_or("vision.attention.layer_norm_epsilon", 1e-5);
  c.theta = meta.real_or("rope.freq_base", 10000);
  if (c.merge_size != 2)
    throw refused("a " + std::to_string(c.merge_size) + " x " + std::to_string(c.merge_size) +
                  " patch merger; Mistral 3's merges 2 x 2");
  const json* silu = meta.has("use_silu") ? &meta.at("use_silu") : nullptr;
  if (!silu || !silu->is_boolean() || !silu->get<bool>())
    throw refused("its feed-forward is not gated SiLU (clip.use_silu), as NemoChonk's is");
  if (c.out_hidden != target.hidden)
    throw refused("it projects to " + std::to_string(c.out_hidden) + " wide embeddings, the text model's are " +
                  std::to_string(target.hidden) + " wide: the projector of another model");
  if (c.hidden % c.heads) throw refused("embedding_length is not a whole number of heads");
  c.head_dim = c.hidden / c.heads;
  if (c.head_dim % 4 || c.hidden > kMaxWidth / (c.merge_size * c.merge_size) || c.inter > kMaxWidth ||
      c.layers > kMaxLayers || c.heads > kMaxHeads || c.patch_size > kMaxPatchSize ||
      c.max_image_size > kMaxImageSize || c.out_hidden > kMaxWidth)
    throw refused("dimensions out of range");
  read_rgb_normalization(meta, "pixtral mmproj", &c.mean, &c.std);
  for (const int32_t id : {target.image_token, target.break_token, target.end_token})
    if (id < 0 || id >= target.vocab) throw refused("an image token id past the text model's vocabulary");
  return c;
}

PixtralVision build_pixtral_vision(const json& header, const std::vector<std::string>& names, Tables& T,
                                   const Tables::NameFn& name, const PixtralTarget& target) {
  const PixtralConfig c = read_pixtral_mmproj(header, names, target);
  const int H = c.hidden, I = c.inter, P = c.patch_size, M = c.merge_size, D = c.out_hidden;
  std::set<std::string> taken = {kImgBreakRow};
  auto weight = [&](const std::string& n, std::vector<int64_t> shape) {
    taken.insert(n);
    return T.weight(name(n), std::move(shape));
  };
  auto rms = [&](const std::string& n, int width) {
    taken.insert(n);
    return T.vnorm(FLYX_NORM_RMS, name(n), "", width, 0.0, c.eps);
  };
  const flyx_vnorm none{FLYX_NORM_RMS, -1, -1, 0, 0.0, c.eps};
  std::vector<flyx_node> program;
  auto run = [&](const flyx_block& b) { program.push_back({FLYX_NODE_RUN, T.block(b), 0, 0}); };

  flyx_block stem{};
  stem.kind = FLYX_BLOCK_VISION_STEM;
  auto& s = stem.vision_stem;
  s.in_dim = 3 * P * P;
  s.hidden = H;
  s.patch_w = weight("v.patch_embd.weight", {H, 3, P, P});
  s.patch_w2 = s.patch_b = -1;
  s.pos_mode = FLYX_VPOS_NONE;  // the rotary alone places a patch
  s.pos_w = -1;
  s.merge_size = M;
  s.cls_token = s.cls_position = -1;
  s.pre_norm = rms("v.pre_ln.weight", H);
  run(stem);

  for (int l = 0; l < c.layers; ++l) {
    const std::string p = "v.blk." + std::to_string(l) + ".";
    flyx_block attn{};
    attn.kind = FLYX_BLOCK_VIT_ATTN;
    auto& a = attn.vit_attn;
    a.hidden = H;
    a.n_heads = c.heads;
    a.head_dim = c.head_dim;
    a.rope_mode = FLYX_VROPE_PAIRWISE_HW_INTERLEAVED;  // q and k rows as llama.cpp's converter orders them
    a.merge_size = M;
    a.theta = c.theta;
    a.norm = rms(p + "ln1.weight", H);
    a.q_norm = a.k_norm = none;
    a.qkv = a.qkv_b = -1;
    a.q = weight(p + "attn_q.weight", {H, H});
    a.k = weight(p + "attn_k.weight", {H, H});
    a.v = weight(p + "attn_v.weight", {H, H});
    a.q_b = a.k_b = a.v_b = -1;
    a.o = weight(p + "attn_out.weight", {H, H});
    a.o_b = -1;
    a.layer_scale = -1;
    run(attn);

    flyx_block mlp{};
    mlp.kind = FLYX_BLOCK_VIT_MLP;
    auto& f = mlp.vit_mlp;
    f.hidden = H;
    f.inter = I;
    f.gated = 1;  // down(silu(gate(h)) * up(h))
    f.act = FLYX_VACT_SILU;
    f.norm = rms(p + "ln2.weight", H);
    f.fc1 = weight(p + "ffn_up.weight", {I, H});
    f.gate = weight(p + "ffn_gate.weight", {I, H});
    f.fc2 = weight(p + "ffn_down.weight", {H, I});
    f.fc1_b = f.gate_b = f.fc2_b = -1;
    f.layer_scale = -1;
    run(mlp);
  }

  // Mistral 3's patch merger: the RMSNorm, each 2 x 2 window unfolded channel by channel (the channel-interleaved
  // merge), a linear back to H.  The file keeps its matrix in float32; it is held at least as bf16 whatever
  // vision_quant says (exact_weights).
  flyx_block merger{};
  merger.kind = FLYX_BLOCK_VISION_MERGE;
  auto& mg = merger.vision_merge;
  mg.in_hidden = H;
  mg.merge_size = M;
  mg.merge_mode = FLYX_VMERGE_SPATIAL_INTERLEAVE;
  mg.post_norm = 0;
  mg.fc1_out = 0;
  mg.out_hidden = H;
  mg.act = FLYX_VACT_NONE;
  mg.exact_weights = 1;
  mg.norm = rms("mm.input_norm.weight", H);
  mg.fc1 = mg.fc1_b = -1;
  mg.fc2 = weight("mm.patch_merger.weight", {H, int64_t(H) * M * M});
  mg.fc2_b = -1;
  run(merger);

  // The adapter to the text model's width: w_in, GELU (tanh), w_out, a merged token a row.
  flyx_block adapter{};
  adapter.kind = FLYX_BLOCK_VISION_MERGE;
  auto& ad = adapter.vision_merge;
  ad.in_hidden = H;
  ad.merge_size = 1;
  ad.merge_mode = FLYX_VMERGE_NONE;
  ad.post_norm = 0;
  ad.fc1_out = D;
  ad.out_hidden = D;
  ad.act = FLYX_VACT_GELU_TANH;
  ad.norm = none;
  ad.fc1 = weight("mm.1.weight", {D, H});
  ad.fc2 = weight("mm.2.weight", {D, D});
  ad.fc1_b = ad.fc2_b = -1;
  run(adapter);

  for (const auto& n : names)
    if (!taken.count(n))
      throw refused("tensor " + n + " is none of the tower's (Mistral 3's Pixtral has no biases, positional table or "
                    "class token)");

  MistralVisionParams params;
  params.patch_size = P;
  params.merge_size = M;
  params.max_image_size = c.max_image_size;
  params.out_hidden = D;
  params.image_token = target.image_token;
  params.break_token = target.break_token;
  params.end_token = target.end_token;
  params.mean = c.mean;
  params.std = c.std;
  return {std::make_unique<MistralVisionAdapter>(params), std::move(program)};
}

PixtralVision build_pixtral_vision(const ModelFile& file, Tables& T, int companion, const PixtralTarget& target) {
  return build_pixtral_vision(
      file.header().at("companions").at(size_t(companion)), file.companion(companion).names, T,
      [companion](const std::string& n) { return ModelFile::companion_name(companion, n); }, target);
}

}  // namespace flyx::models::vision
