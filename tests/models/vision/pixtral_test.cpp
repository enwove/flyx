// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Mistral 3's Pixtral tower from an mmproj's header (models/vision/pixtral.h), without a backend or tensor data:
//  * NemoChonk's three published mmproj layouts (llama.cpp's Nano and Flash Q8_0, unsloth's Nano BF16: their keys and
//    277 tensors as their headers list them) give the program: a stem, 30 attention and MLP blocks, the patch merger
//    (channel-interleaved, its float32 matrix held exact) and the adapter to the text model's width, every tensor
//    read but the [IMG_BREAK] row; the adapter Mistral's preprocessing with the file's mean and std;
//  * what is refused, with the reason: another projector, Pixtral-12B's tower (no merger), another model's projector
//    (another width), another merge, a feed-forward that is not gated SiLU, a file without its preproc_image_size,
//    layer_norm_epsilon or rope.freq_base, a tensor the tower does not read, a missing or misshapen one, token ids
//    past the vocabulary, a std of zero.
//   pixtral_models_test --listing FILE.json   the same for a real file's header, listed as JSON ({"header": its
//                                             header as flyx's GGUF reader gives it, "tensors": [{name, type, ne}]})
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/modelfile/modelfile.h"
#include "models/model.h"
#include "models/vision/mistral_image.h"
#include "models/vision/pixtral.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::models::Tables;
using flyx::test::check;
using nlohmann::json;
namespace vision = flyx::models::vision;

namespace {

// A header and its tensors (dtype, row-major shape; no data: the description reads shapes alone).
struct Mmproj {
  json header;
  std::vector<std::string> names;
  std::map<std::string, std::pair<int, std::vector<int64_t>>> tensors;

  void add(const std::string& name, int dtype, std::vector<int64_t> shape) {
    names.push_back(name);
    tensors[name] = {dtype, std::move(shape)};
  }
  void remove(const std::string& name) {
    std::erase(names, name);
    tensors.erase(name);
  }
};

// NemoChonk's mmproj as llama.cpp's converter writes it: `out` the text model's width (Nano 3072, Flash 5632), the
// linears `linear` (Q8_0 in ggml-org's files, BF16 in unsloth's), the rest float32.
Mmproj nemochonk(int out, int linear) {
  Mmproj m;
  json g;
  g["general.architecture"] = "clip";
  g["general.type"] = "mmproj";
  g["clip.has_vision_encoder"] = true;
  g["clip.vision.projection_dim"] = out;
  g["clip.vision.image_size"] = 1540;
  g["clip.vision.patch_size"] = 14;
  g["clip.vision.embedding_length"] = 2048;
  g["clip.vision.feed_forward_length"] = 6144;
  g["clip.vision.block_count"] = 30;
  g["clip.vision.attention.head_count"] = 16;
  g["clip.vision.image_mean"] = {0.48145467042922974, 0.45782750844955444, 0.40821072459220886};
  g["clip.vision.image_std"] = {0.2686295509338379, 0.2613025903701782, 0.27577710151672363};
  g["clip.projector_type"] = "pixtral";
  g["clip.vision.attention.layer_norm_epsilon"] = 9.999999747378752e-06;
  g["clip.rope.freq_base"] = 10000.0;
  g["clip.use_silu"] = true;
  g["clip.vision.preproc_image_size"] = 1540;
  g["clip.vision.image_resize_algo"] = "bicubic_opencv";
  g["clip.vision.spatial_merge_size"] = 2;
  m.header = {{"arch", "clip"}, {"source", {{"format", "gguf"}, {"version", 3}}}, {"gguf", g}};
  m.add("mm.patch_merger.weight", FLYX_DT_F32, {2048, 8192});
  m.add("mm.input_norm.weight", FLYX_DT_F32, {2048});
  m.add("v.token_embd.img_break", FLYX_DT_F32, {out});
  m.add("v.pre_ln.weight", FLYX_DT_F32, {2048});
  m.add("v.patch_embd.weight", FLYX_DT_F32, {2048, 3, 14, 14});
  for (int l = 0; l < 30; ++l) {
    const std::string p = "v.blk." + std::to_string(l) + ".";
    for (const char* n : {"attn_k", "attn_out", "attn_q", "attn_v"}) m.add(p + n + ".weight", linear, {2048, 2048});
    m.add(p + "ln1.weight", FLYX_DT_F32, {2048});
    m.add(p + "ffn_gate.weight", linear, {6144, 2048});
    m.add(p + "ffn_down.weight", linear, {2048, 6144});
    m.add(p + "ffn_up.weight", linear, {6144, 2048});
    m.add(p + "ln2.weight", FLYX_DT_F32, {2048});
  }
  m.add("mm.1.weight", linear, {out, 2048});
  m.add("mm.2.weight", linear, {out, out});
  return m;
}

// The tower an mmproj gives on tables of its tensors (`tables` kept for the caller's checks), or the refusal's text.
struct Built {
  vision::PixtralVision v;
  std::string error;
};
Built build(const Mmproj& m, Tables& tables, vision::PixtralTarget target) {
  for (const auto& [name, t] : m.tensors) {
    flyx_tensor_view view{};
    view.dtype = t.first;
    view.ndim = int32_t(t.second.size());
    for (size_t i = 0; i < t.second.size(); ++i) view.shape[i] = t.second[i];
    tables.add_view(name, view);
  }
  Built b;
  try {
    b.v = vision::build_pixtral_vision(m.header, m.names, tables, [](const std::string& n) { return n; }, target);
  } catch (const std::exception& e) {
    b.error = e.what();
  }
  return b;
}

const flyx_tensor_view* weight(const Tables& t, int i) { return i >= 0 ? t.weights[size_t(i)].t : nullptr; }
bool named(const Tables& t, int i, const char* name) {
  const flyx_tensor_view* v = weight(t, i);
  return v && v->name && std::string(v->name) == name;
}

void published_layouts() {
  struct Case {
    const char* what;
    int out, linear;
  };
  for (const Case& c : {Case{"Nano Q8_0", 3072, FLYX_DT_GGML_Q8_0}, Case{"Flash Q8_0", 5632, FLYX_DT_GGML_Q8_0},
                        Case{"Nano BF16 (unsloth)", 3072, FLYX_DT_BF16}}) {
    const std::string what = c.what;
    const Mmproj m = nemochonk(c.out, c.linear);
    check(m.names.size() == 277, what + ": 277 tensors");
    check(vision::is_pixtral_mmproj(m.header), what + ": a Pixtral mmproj");
    ModelFile none;
    Tables t(none);
    const Built b = build(m, t, {c.out, 131072});
    check(b.error.empty(), what + ": built (" + b.error + ")");
    if (!b.error.empty()) continue;
    const auto& prog = b.v.program;
    bool runs = prog.size() == 63;
    for (size_t i = 0; runs && i < prog.size(); ++i) runs = prog[i].kind == FLYX_NODE_RUN && prog[i].block == int(i);
    check(runs, what + ": 63 blocks run in order");
    check(t.weights.size() == 276, what + ": every tensor read but the [IMG_BREAK] row");
    if (!runs) continue;

    const flyx_vision_stem_block& s = t.blocks[0].vision_stem;
    check(t.blocks[0].kind == FLYX_BLOCK_VISION_STEM && s.in_dim == 588 && s.hidden == 2048 &&
              s.pos_mode == FLYX_VPOS_NONE && s.merge_size == 2 && s.patch_b < 0 && s.cls_token < 0 &&
              named(t, s.patch_w, "v.patch_embd.weight") && s.pre_norm.kind == FLYX_NORM_RMS &&
              named(t, s.pre_norm.w, "v.pre_ln.weight") && s.pre_norm.b < 0 && s.pre_norm.offset == 0 &&
              s.pre_norm.eps == 9.999999747378752e-06,
          what + ": the stem: 3 x 14 x 14 patches, no bias or positions, ln_pre (RMS, the file's eps)");
    bool layers = true;
    for (int l = 0; l < 30; ++l) {
      const std::string p = "v.blk." + std::to_string(l) + ".";
      const flyx_block& ab = t.blocks[size_t(1 + 2 * l)];
      const flyx_block& mb = t.blocks[size_t(2 + 2 * l)];
      const flyx_vit_attn_block& a = ab.vit_attn;
      const flyx_vit_mlp_block& f = mb.vit_mlp;
      layers = layers && ab.kind == FLYX_BLOCK_VIT_ATTN && a.hidden == 2048 && a.n_heads == 16 &&
               a.head_dim == 128 && a.rope_mode == FLYX_VROPE_PAIRWISE_HW_INTERLEAVED && a.merge_size == 2 &&
               a.theta == 10000 && named(t, a.norm.w, (p + "ln1.weight").c_str()) && a.norm.kind == FLYX_NORM_RMS &&
               a.q_norm.w < 0 && a.k_norm.w < 0 && a.qkv < 0 && named(t, a.q, (p + "attn_q.weight").c_str()) &&
               named(t, a.k, (p + "attn_k.weight").c_str()) && named(t, a.v, (p + "attn_v.weight").c_str()) &&
               named(t, a.o, (p + "attn_out.weight").c_str()) && a.q_b < 0 && a.k_b < 0 && a.v_b < 0 && a.o_b < 0 &&
               a.layer_scale < 0;
      layers = layers && mb.kind == FLYX_BLOCK_VIT_MLP && f.hidden == 2048 && f.inter == 6144 && f.gated == 1 &&
               f.act == FLYX_VACT_SILU && named(t, f.norm.w, (p + "ln2.weight").c_str()) &&
               named(t, f.fc1, (p + "ffn_up.weight").c_str()) && named(t, f.gate, (p + "ffn_gate.weight").c_str()) &&
               named(t, f.fc2, (p + "ffn_down.weight").c_str()) && f.fc1_b < 0 && f.gate_b < 0 && f.fc2_b < 0 &&
               f.layer_scale < 0;
    }
    check(layers, what + ": 30 layers of 16 heads of 128 (interleaved 2D rotary) and gated SiLU 6144, no biases");
    const flyx_vision_merge_block& mg = t.blocks[61].vision_merge;
    check(t.blocks[61].kind == FLYX_BLOCK_VISION_MERGE && mg.in_hidden == 2048 && mg.merge_size == 2 &&
              mg.merge_mode == FLYX_VMERGE_SPATIAL_INTERLEAVE && mg.post_norm == 0 && mg.fc1_out == 0 &&
              mg.out_hidden == 2048 && mg.act == FLYX_VACT_NONE && mg.exact_weights == 1 &&
              named(t, mg.norm.w, "mm.input_norm.weight") && mg.norm.kind == FLYX_NORM_RMS && mg.fc1 < 0 &&
              named(t, mg.fc2, "mm.patch_merger.weight") && mg.fc2_b < 0,
          what + ": the patch merger: norm, 2 x 2 channel-interleaved, 8192 -> 2048, held exact");
    const flyx_vision_merge_block& ad = t.blocks[62].vision_merge;
    check(t.blocks[62].kind == FLYX_BLOCK_VISION_MERGE && ad.in_hidden == 2048 && ad.merge_size == 1 &&
              ad.merge_mode == FLYX_VMERGE_NONE && ad.fc1_out == c.out && ad.out_hidden == c.out &&
              ad.act == FLYX_VACT_GELU_TANH && ad.exact_weights == 0 && ad.norm.w < 0 &&
              named(t, ad.fc1, "mm.1.weight") && named(t, ad.fc2, "mm.2.weight") && ad.fc1_b < 0 && ad.fc2_b < 0,
          what + ": the adapter: 2048 -> " + std::to_string(c.out) + ", GELU (tanh), -> " + std::to_string(c.out));

    const auto* a = dynamic_cast<const vision::MistralVisionAdapter*>(b.v.adapter.get());
    check(a && std::string(a->name()) == "pixtral" && a->placeholder_token() == 10 && a->out_hidden() == c.out &&
              a->max_tokens() == 3080 && a->max_patches() == 12100 && a->params().patch_size == 14 &&
              a->params().merge_size == 2 && a->params().max_image_size == 1540 && a->params().break_token == 12 &&
              a->params().end_token == 13 &&
              a->params().mean[0] == 0.48145466f && a->params().std[2] == 0.27577711f,
          what + ": the adapter takes 1540 pixels, [IMG] 10, [IMG_BREAK] 12, [IMG_END] 13, CLIP's mean and std");
  }
}

void refused() {
  auto refusal = [](Mmproj m, vision::PixtralTarget target, const std::string& reason, const std::string& what) {
    ModelFile none;
    Tables t(none);
    const Built b = build(m, t, target);
    check(b.error.find(reason) != std::string::npos, what + " refused (" + (b.error.empty() ? "built" : b.error) + ")");
  };
  const vision::PixtralTarget nano{3072, 131072};
  Mmproj m = nemochonk(3072, FLYX_DT_BF16);
  m.header["gguf"]["clip.projector_type"] = "qwen3vl_merger";
  check(!vision::is_pixtral_mmproj(m.header), "a Qwen3-VL mmproj is not a Pixtral one");
  refusal(m, nano, "is not a Pixtral projector", "another projector");

  m = nemochonk(3072, FLYX_DT_BF16);  // Pixtral-12B: no merger, no norm before it
  m.remove("mm.patch_merger.weight");
  m.remove("mm.input_norm.weight");
  m.header["gguf"].erase("clip.vision.spatial_merge_size");
  refusal(m, nano, "Pixtral-12B's tower", "Pixtral-12B's tower");
  refusal(nemochonk(5120, FLYX_DT_BF16), nano, "the projector of another model", "a projector to 5120 wide (Mistral Small 3.x's)");
  m = nemochonk(3072, FLYX_DT_BF16);
  m.header["gguf"]["clip.vision.spatial_merge_size"] = 1;
  refusal(m, nano, "merges 2 x 2", "a 1 x 1 merger");
  m = nemochonk(3072, FLYX_DT_BF16);
  m.header["gguf"].erase("clip.use_silu");
  refusal(m, nano, "gated SiLU", "a feed-forward without use_silu");
  for (const char* key : {"clip.vision.preproc_image_size", "clip.vision.attention.layer_norm_epsilon",
                          "clip.rope.freq_base"}) {
    m = nemochonk(3072, FLYX_DT_BF16);
    m.header["gguf"].erase(key);
    refusal(m, nano, std::string("GGUF without ") + key, std::string("an mmproj without ") + key);
  }
  m = nemochonk(3072, FLYX_DT_BF16);
  m.add("v.blk.3.attn_q.bias", FLYX_DT_F32, {2048});
  refusal(m, nano, "is none of the tower's", "a bias");
  m = nemochonk(3072, FLYX_DT_BF16);
  m.remove("v.blk.29.ffn_up.weight");
  refusal(m, nano, "missing tensor v.blk.29.ffn_up.weight", "a missing tensor");
  m = nemochonk(3072, FLYX_DT_BF16);
  m.tensors["mm.2.weight"].second = {3072, 3071};
  refusal(m, nano, "mm.2.weight: shape", "a misshapen tensor");
  refusal(nemochonk(3072, FLYX_DT_BF16), {3072, 12}, "past the text model's vocabulary", "[IMG_END] past the vocabulary");
  m = nemochonk(3072, FLYX_DT_BF16);
  m.header["gguf"]["clip.vision.image_std"] = {0.27, 0.0, 0.27};
  refusal(m, nano, "invalid pixtral mmproj image normalization", "a std of zero");
  m = nemochonk(3072, FLYX_DT_BF16);
  m.header["gguf"]["clip.vision.attention.head_count"] = 12;
  refusal(m, nano, "whole number of heads", "12 heads of 2048");
}

int listing(const char* path) {
  std::ifstream f(path);
  const json l = json::parse(f);
  Mmproj m;
  m.header = l.at("header");
  for (const json& t : l.at("tensors")) {
    const int type = t.at("type").get<int>();
    const int dtype = type == 0 ? FLYX_DT_F32 : type == 1 ? FLYX_DT_F16 : type == 8 ? FLYX_DT_GGML_Q8_0
                    : type == 30 ? FLYX_DT_BF16 : -1;
    if (dtype < 0) return std::printf("%s: %s has GGML type %d, not listed here\n", path,
                                      t.at("name").get<std::string>().c_str(), type), 2;
    std::vector<int64_t> shape;
    for (const json& d : t.at("ne")) shape.insert(shape.begin(), d.get<int64_t>());
    m.add(t.at("name").get<std::string>(), dtype, shape);
  }
  const int out = m.header.at("gguf").at("clip.vision.projection_dim").get<int>();
  ModelFile none;
  Tables t(none);
  const Built b = build(m, t, {out, 131072});
  if (!b.error.empty()) return std::printf("%s: refused: %s\n", path, b.error.c_str()), 1;
  const auto* a = dynamic_cast<const vision::MistralVisionAdapter*>(b.v.adapter.get());
  const flyx_vit_attn_block& at = t.blocks[1].vit_attn;
  const flyx_vit_mlp_block& ml = t.blocks[2].vit_mlp;
  const flyx_vision_merge_block& mg = t.blocks[t.blocks.size() - 2].vision_merge;
  const flyx_vision_merge_block& ad = t.blocks.back().vision_merge;
  std::printf("%s: %zu tensors, %zu read; %zu blocks: stem %d -> %d, %zu layers of %d heads of %d (rope mode %d, "
              "theta %g), gated FFN %d, merger %d -> %d (merge mode %d, exact %d), adapter %d -> %d -> %d (act %d); "
              "images to %d pixels (%d tokens), eps %.17g\n",
              path, m.names.size(), t.weights.size(), b.v.program.size(), t.blocks[0].vision_stem.in_dim,
              t.blocks[0].vision_stem.hidden, (t.blocks.size() - 3) / 2, at.n_heads, at.head_dim, at.rope_mode,
              at.theta, ml.inter, mg.in_hidden * 4, mg.out_hidden, mg.merge_mode, mg.exact_weights, ad.in_hidden,
              ad.fc1_out, ad.out_hidden, ad.act, a->params().max_image_size, a->max_tokens(),
              t.blocks[0].vision_stem.pre_norm.eps);
  Tables t2(none);
  const Built wrong = build(m, t2, {out + 1, 131072});
  std::printf("  beside a text model %d wide: %s\n", out + 1, wrong.error.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--listing") return listing(argv[2]);
  published_layouts();
  refused();
  return flyx::test::finish("pixtral_models_test");
}
