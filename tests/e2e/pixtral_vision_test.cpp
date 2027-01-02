// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Mistral 3's Pixtral tower (models/vision/pixtral.h) on the backends: a tiny one, built from an mmproj's header and
// tensors into the tables of the tiny VLM's text model and MTP drafter (tests/common/tiny_vlm.h) as a text model's
// open() builds it into its own (NemoChonk's text model is another program's):
//  * Mistral's preprocessing (models/vision/mistral_image.h) of an image of whole tiles, one resized up, and one over a
//    token budget, encoded at the longest edge that fits; each image's [IMG] / [IMG_BREAK] / [IMG_END] tokens;
//  * cpu_ref and CUDA (where this build has it) encode them alike: exact, q8 and nvfp4 vision weights, a file's Q8_0
//    matrices, the patch merger's float32 matrix exact under each (and quantized with the others where its block
//    asks for that: the backends alike again, and the embeddings not those of the exact merger); fusion=0 the same
//    as fused, bit for bit; two images in one encode (two grids, two attention segments) the same as each alone.
//    CUDA with every GEMM on its float32 row path (gemm=rows): cpu_ref's exact tower within float32 rounding, two
//    images in one encode each alone bit for bit; by default, and with quantized weights, within their inputs'
//    rounding.  CUDA with the weights in host memory or on the disk: bit for bit as on the GPU;
//  * a prompt holding both images, the tower's embeddings at the [IMG] tokens alone (the markers keep the text
//    model's own): on each backend the same greedy tokens with MTP and without, fused and not, prefilled whole or in
//    two passes split inside an image; on CUDA's row path cpu_ref's tokens.
//   pixtral_vision_test --oracle DIR   the tower of DIR/mmproj.gguf on the images DIR/oracle.json lists: their tokens,
//                                      patches and embeddings (cpu_ref, CUDA) written to DIR for
//                                      tests/e2e/pixtral_oracle.py, which holds them to transformers'
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/exec/engine.h"
#include "core/interfaces/vision.h"
#include "core/modelfile/modelfile.h"
#include "core/modelfile/readers.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "flyx/backend_abi.h"
#include "models/model.h"
#include "models/vision/mistral_image.h"
#include "models/vision/pixtral.h"
#include "ops/dtype/ref.h"
#include "tests/common/check.h"
#include "tests/common/tiny_vlm.h"
#include "tests/common/tiny_vlm_plans.h"

namespace {

using namespace flyx;
using flyx::models::Tables;
using flyx::test::check;
using flyx::test::TinyVlm;
using interfaces::PreparedMedia;
using nlohmann::json;
namespace vision = flyx::models::vision;

constexpr int32_t kImg = 10, kImgBreak = 12, kImgEnd = 13;  // Tekken's [IMG], [IMG_BREAK], [IMG_END]
constexpr int kTokens = 16;                                 // generated a prompt

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

// A tiny mmproj of NemoChonk's kind as llama.cpp's converter writes one: its keys, its tensors' names and types (the
// linears BF16 as unsloth's file has them, or Q8_0 where their rows are whole blocks of it, as ggml-org's; the patch
// embedding, norms and patch merger float32).  A 4 x 4 patch, 64 wide, two layers of 2 heads of 32, a feed-forward 144
// wide (not a whole number of the quantized copies' blocks: they pad it), images up to 64 pixels, projected to the
// tiny text model's width.
struct TinyMmproj {
  static constexpr int kP = 4, kH = 64, kHeads = 2, kInter = 144, kLayers = 2, kMaxImage = 64;
  json header;
  std::vector<std::string> names;
  std::map<std::string, flyx_tensor_view> views;
  std::deque<std::vector<uint8_t>> bytes;  // the views' data
  std::mt19937 rng{7};

  explicit TinyMmproj(bool q8_linears) {
    json g;
    g["general.architecture"] = "clip";
    g["general.type"] = "mmproj";
    g["clip.has_vision_encoder"] = true;
    g["clip.vision.projection_dim"] = TinyVlm::kH;
    g["clip.vision.image_size"] = kMaxImage;
    g["clip.vision.patch_size"] = kP;
    g["clip.vision.embedding_length"] = kH;
    g["clip.vision.feed_forward_length"] = kInter;
    g["clip.vision.block_count"] = kLayers;
    g["clip.vision.attention.head_count"] = kHeads;
    g["clip.vision.image_mean"] = {0.48145467042922974, 0.45782750844955444, 0.40821072459220886};
    g["clip.vision.image_std"] = {0.2686295509338379, 0.2613025903701782, 0.27577710151672363};
    g["clip.projector_type"] = "pixtral";
    g["clip.vision.attention.layer_norm_epsilon"] = 9.999999747378752e-06;
    g["clip.rope.freq_base"] = 10000.0;
    g["clip.use_silu"] = true;
    g["clip.vision.preproc_image_size"] = kMaxImage;
    g["clip.vision.image_resize_algo"] = "bicubic_opencv";
    g["clip.vision.spatial_merge_size"] = 2;
    header = {{"arch", "clip"}, {"source", {{"format", "gguf"}, {"version", 3}}}, {"gguf", g}};
    auto linear = [&](const std::string& name, int64_t rows, int64_t cols, float scale = 0.08f) {
      if (q8_linears && cols % 32 == 0)
        q8_0(name, rows, cols, scale);
      else
        bf16(name, rows, cols, scale);
    };
    f32("mm.patch_merger.weight", {kH, 4 * kH}, 0.05f);
    f32("mm.input_norm.weight", {kH}, 0.05f, 1.f);
    f32("v.token_embd.img_break", {TinyVlm::kH}, 0.25f);
    f32("v.pre_ln.weight", {kH}, 0.05f, 1.f);
    f32("v.patch_embd.weight", {kH, 3, kP, kP}, 0.1f);
    for (int l = 0; l < kLayers; ++l) {
      const std::string p = "v.blk." + std::to_string(l) + ".";
      // q and k large enough for attention to follow position
      for (const char* n : {"attn_k", "attn_q"}) linear(p + n + ".weight", kH, kH, 0.25f);
      for (const char* n : {"attn_out", "attn_v"}) linear(p + n + ".weight", kH, kH);
      f32(p + "ln1.weight", {kH}, 0.05f, 1.f);
      linear(p + "ffn_gate.weight", kInter, kH);
      linear(p + "ffn_down.weight", kH, kInter);
      linear(p + "ffn_up.weight", kInter, kH);
      f32(p + "ln2.weight", {kH}, 0.05f, 1.f);
    }
    linear("mm.1.weight", TinyVlm::kH, kH);
    linear("mm.2.weight", TinyVlm::kH, TinyVlm::kH);
  }

 private:
  uint8_t* add(const std::string& name, int dtype, const std::vector<int64_t>& shape, size_t nbytes) {
    names.push_back(name);
    bytes.emplace_back(nbytes);
    flyx_tensor_view v{};
    v.data = bytes.back().data();
    v.nbytes = nbytes;
    v.dtype = dtype;
    v.ndim = int32_t(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) v.shape[i] = shape[i];
    views[name] = v;
    return bytes.back().data();
  }
  std::vector<float> normal(size_t n, float scale, float mean = 0.f) {
    std::normal_distribution<float> dist(mean, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  }
  void f32(const std::string& name, const std::vector<int64_t>& shape, float scale, float mean = 0.f) {
    size_t n = 1;
    for (int64_t s : shape) n *= size_t(s);
    const std::vector<float> v = normal(n, scale, mean);
    std::memcpy(add(name, FLYX_DT_F32, shape, n * 4), v.data(), n * 4);
  }
  void bf16(const std::string& name, int64_t rows, int64_t cols, float scale) {
    const size_t n = size_t(rows) * size_t(cols);
    const std::vector<float> v = normal(n, scale);
    uint8_t* out = add(name, FLYX_DT_BF16, {rows, cols}, n * 2);
    for (size_t i = 0; i < n; ++i) {
      const uint16_t b = ops::bf16_bits(v[i]);
      std::memcpy(out + 2 * i, &b, 2);
    }
  }
  void q8_0(const std::string& name, int64_t rows, int64_t cols, float scale) {
    const size_t blocks = size_t(cols / 32);
    uint8_t* out = add(name, FLYX_DT_GGML_Q8_0, {rows, cols}, size_t(rows) * blocks * 34);
    std::vector<uint8_t> codes(static_cast<size_t>(cols));
    std::vector<uint16_t> scales(blocks);
    for (int64_t r = 0; r < rows; ++r) {
      const std::vector<float> row = normal(size_t(cols), scale);
      ops::quantize_row_q8_0(row.data(), int(cols), int(cols), codes.data(), scales.data());
      for (size_t b = 0; b < blocks; ++b) {
        uint8_t* block = out + (size_t(r) * blocks + b) * 34;
        std::memcpy(block, &scales[b], 2);
        std::memcpy(block + 2, codes.data() + b * 32, 32);
      }
    }
  }
};

// The tower of an mmproj (its header, its tensors' names and views) in the tables of the tiny VLM's text model and
// MTP drafter (blocks 0-6), after them, as a text model's open() builds it into its own.
struct Model {
  TinyVlm text{false, false};
  ModelFile none;
  Tables tables{none};
  vision::PixtralVision tower;
  int merger = -1;  // the patch merger's block
  flyx_model_desc desc{};

  Model(const json& header, const std::vector<std::string>& names,
        const std::map<std::string, flyx_tensor_view>& views) {
    tables.weights = text.weights;
    tables.states = text.states;
    tables.blocks = text.blocks;
    for (const auto& [name, view] : views) tables.add_view(name, view);
    tower = vision::build_pixtral_vision(header, names, tables, [](const std::string& n) { return n; },
                                         {TinyVlm::kH, TinyVlm::kV});
    for (const flyx_node& n : tower.program) {
      const flyx_block& b = tables.blocks[size_t(n.block)];
      if (b.kind == FLYX_BLOCK_VISION_MERGE && b.vision_merge.merge_mode == FLYX_VMERGE_SPATIAL_INTERLEAVE)
        merger = n.block;
    }
    desc = {TinyVlm::kH,
            TinyVlm::kV,
            int32_t(tables.weights.size()),
            int32_t(tables.states.size()),
            int32_t(tables.blocks.size()),
            tables.weights.data(),
            tables.states.data(),
            tables.blocks.data()};
  }
  Model(const Model&) = delete;
  const vision::MistralVisionAdapter& adapter() const {
    const auto* a = dynamic_cast<const vision::MistralVisionAdapter*>(tower.adapter.get());
    require(a != nullptr, "the tower's adapter is Mistral's");
    return *a;
  }
  void merger_exact(bool exact) { tables.blocks[size_t(merger)].vision_merge.exact_weights = exact ? 1 : 0; }
};

// A model open on a backend, its programs lowered: the tower's, the text model's prefill, rounds without drafts and
// with three of the MTP drafter's.
struct Run {
  std::string name, options;
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  flyx_bmodel* bm = nullptr;
  test::ResidentPlans plans;
  flyx_plan *vision = nullptr, *prefill = nullptr, *plain = nullptr, *mtp = nullptr;

  Run() = default;
  Run(const Run&) = delete;
  ~Run() {
    for (flyx_plan* p : {vision, prefill, plain, mtp})
      if (p) api->plan_free(p);
    if (bm) api->close(bm);
  }
  bool cuda() const { return name == "cuda"; }
  std::string error(const char* what) const { return name + " " + what + ": " + api->last_error(); }
  // A backend call's return held to 0, with the error the call left: read after it returns, which a require() whose
  // message calls last_error() does not promise (MSVC builds its arguments right to left, the message first).
  void succeeded(int rc, const char* what) const {
    if (rc != 0) require(false, error(what));
  }
  // CUDA's layout for the next pass: a prefill's or a round's.
  void publish(bool decode) {
    if (!cuda()) return;
    const int rc = decode ? api->enter_decode(bm, plans.decode.c_pass()) : api->enter_prefill(bm, plans.prefill.c_pass());
    require(rc == 0, error(decode ? "enter_decode" : "enter_prefill"));
  }
};

std::unique_ptr<Run> open_run(const char* backend, const Model& m, int32_t vision_quant, const char* options = "",
                              int32_t vision_rows = 128, int32_t device = FLYX_VISION_DEV_GPU) {
  auto r = std::make_unique<Run>();
  r->name = backend;
  r->options = options;
  EngineOptions eo;
  eo.backend = backend;
  eo.backend_options = options;
  flyx_device_info info{};
  std::string err;
  const bool opened = open_backend(eo, &r->lib, &r->api, &info, &err);
  require(opened, r->name + ": " + err);
  flyx_open_options oo{};
  oo.max_ctx = 256;
  oo.options = r->options.c_str();
  oo.vision_device = device;
  oo.vision_quant = vision_quant;
  r->succeeded(r->api->open(&m.desc, &oo, &r->bm), "open");
  if (r->cuda()) r->plans = test::materialize_tiny_vlm(r->api, r->bm, m.text, r->name);
  const flyx_program vp{FLYX_PHASE_VISION, 0, vision_rows, int32_t(m.tower.program.size()), m.tower.program.data()};
  r->succeeded(r->api->lower(r->bm, &vp, &r->vision), "lower vision");
  const std::vector<flyx_node> pre = m.text.prefill_program();
  const flyx_program pp{FLYX_PHASE_PREFILL, 0, 128, int32_t(pre.size()), pre.data()};
  r->succeeded(r->api->lower(r->bm, &pp, &r->prefill), "lower prefill");
  for (const int width : {0, 3}) {
    std::vector<flyx_node> rn;
    if (width > 0) rn.push_back({FLYX_NODE_DRAFT, 6, width, 0});
    rn.insert(rn.end(), {{FLYX_NODE_RUN, 0, 0, 0},
                         {FLYX_NODE_RUN, 1, 0, 0},
                         {FLYX_NODE_RUN, 2, 0, 0},
                         {FLYX_NODE_RUN, 3, 0, 0},
                         {FLYX_NODE_ACCEPT, 0, width, 0},
                         {FLYX_NODE_COMMIT, 0, 0, 0},
                         {FLYX_NODE_CONTEXT, 6, 0, 0}});
    const flyx_program rp{FLYX_PHASE_ROUND, width, width + 1, int32_t(rn.size()), rn.data()};
    r->succeeded(r->api->lower(r->bm, &rp, width ? &r->mtp : &r->plain), "lower round");
  }
  return r;
}

// The embeddings of images encoded together (one grid and attention segment each), in their order.
std::vector<float> encode(Run& r, const std::vector<const PreparedMedia*>& images) {
  std::vector<float> patches;
  std::vector<int32_t> grids, cu = {0};
  int32_t embeds = 0;
  for (const PreparedMedia* pm : images) {
    patches.insert(patches.end(), pm->patches.begin(), pm->patches.end());
    grids.insert(grids.end(), pm->grid_thw.begin(), pm->grid_thw.end());
    cu.push_back(cu.back() + pm->n_patches);
    embeds += pm->n_embeds;
  }
  flyx_vision_input vi{};
  vi.patches = patches.data();
  vi.n_patches = cu.back();
  vi.patch_dim = images.front()->patch_dim;
  vi.grid_thw = grids.data();
  vi.n_grids = int32_t(grids.size() / 3);
  vi.cu_seqlens = cu.data();
  vi.n_segs = int32_t(cu.size() - 1);
  std::vector<float> out(size_t(embeds) * TinyVlm::kH);
  int32_t rows = 0;
  r.succeeded(r.api->encode_vision(r.vision, &vi, out.data(), embeds, &rows), "encode_vision");
  require(rows == embeds, r.name + ": encode_vision gave " + std::to_string(rows) + " rows of " +
                              std::to_string(embeds));
  return out;
}

// An RGB image of smooth gradients and noise.
interfaces::RgbImage picture(int w, int h, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> noise(-40, 40);
  interfaces::RgbImage img;
  img.width = w;
  img.height = h;
  img.rgb.resize(size_t(w) * size_t(h) * 3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c) {
        const int v = (x * 255 / std::max(1, w - 1) * (c + 1) + y * 255 / std::max(1, h - 1) * (3 - c)) / 4;
        img.rgb[(size_t(y) * size_t(w) + size_t(x)) * 3 + size_t(c)] = uint8_t(std::clamp(v + noise(rng), 0, 255));
      }
  return img;
}

// Whether an image came out as a grid of cols x rows merged tokens: [IMG] x cols a row, an [IMG_BREAK] after each row
// but the last, which ends with [IMG_END]; its embeddings at the [IMG] tokens; its patches 2 x 2 a token, one grid and
// one attention segment.
bool laid_out(const PreparedMedia& pm, int cols, int rows) {
  std::vector<int32_t> tokens, offsets;
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      offsets.push_back(int32_t(tokens.size()));
      tokens.push_back(kImg);
    }
    tokens.push_back(r + 1 < rows ? kImgBreak : kImgEnd);
  }
  const int patches = 4 * rows * cols, dim = 3 * TinyMmproj::kP * TinyMmproj::kP;
  return pm.tokens == tokens && pm.embed_offsets == offsets && pm.n_embeds == rows * cols &&
         pm.n_patches == patches && pm.patch_dim == dim && pm.patches.size() == size_t(patches) * size_t(dim) &&
         pm.grid_thw == std::vector<int32_t>{1, 2 * rows, 2 * cols} && pm.cu_seqlens == std::vector<int32_t>{0, patches};
}

struct Images {
  PreparedMedia a, b, c;  // 40 x 24, whole tiles; 20 x 30, resized up to 24 x 32; 100 x 60 at 30 tokens
};

// 64 tokens: two of text, image a, one of text, image b, text; the embeddings of a and b at their [IMG] tokens.
struct Prompt {
  std::vector<int32_t> tokens, rows;
  std::vector<float> embeds;
};

Prompt prompt_of(const Images& im, const std::vector<float>& a, const std::vector<float>& b) {
  Prompt p;
  p.tokens = {5, 7};
  auto put = [&](const PreparedMedia& pm, const std::vector<float>& embeds) {
    const int32_t at = int32_t(p.tokens.size());
    p.tokens.insert(p.tokens.end(), pm.tokens.begin(), pm.tokens.end());
    for (const int32_t off : pm.embed_offsets) p.rows.push_back(at + off);
    p.embeds.insert(p.embeds.end(), embeds.begin(), embeds.end());
  };
  put(im.a, a);
  p.tokens.push_back(9);
  put(im.b, b);
  for (int i = int(p.tokens.size()); i < 64; ++i) p.tokens.push_back((i * 7 + 3) % (TinyVlm::kV - 1));
  return p;
}

// The greedy tokens after the prompt, prefilled whole (split 0) or as [0, split) then the rest.
std::vector<int32_t> generate(Run& r, const Prompt& p, flyx_plan* round, int split) {
  flyx_seq_layout layout{};
  layout.max_ctx = 128;
  layout.device_positions = 128;
  layout.paged_kv = FLYX_PAGED_KV_OFF;
  flyx_seq* seq = nullptr;
  r.succeeded(r.api->seq_new_in(r.bm, &layout, &seq), "seq_new_in");
  flyx_gen_params g{};
  g.limit = 128;
  auto pass = [&](int from, int to, const flyx_gen_params* gp) {
    std::vector<int32_t> rows;
    size_t first = 0;
    for (size_t i = 0; i < p.rows.size(); ++i)
      if (p.rows[i] >= from && p.rows[i] < to) {
        if (rows.empty()) first = i;
        rows.push_back(p.rows[i] - from);
      }
    flyx_prefill_input in{};
    in.tokens = p.tokens.data() + from;
    in.n = to - from;
    in.n_embeds = int32_t(rows.size());
    in.embeds = rows.empty() ? nullptr : p.embeds.data() + first * TinyVlm::kH;
    in.embed_rows = rows.empty() ? nullptr : rows.data();
    r.publish(false);
    r.succeeded(r.api->prefill_ex(r.prefill, seq, &in, gp), "prefill_ex");
  };
  if (split > 0) pass(0, split, nullptr);
  pass(split, int(p.tokens.size()), &g);
  flyx_round_result rr{};
  r.succeeded(r.api->read(seq, &rr), "read");
  std::vector<int32_t> out = {rr.tokens[0]};
  while (out.size() < size_t(kTokens)) {
    r.publish(true);
    r.succeeded(r.api->launch(round, seq, &g), "launch");
    r.succeeded(r.api->read(seq, &rr), "read");
    for (int i = 0; i < rr.n_tokens && out.size() < size_t(kTokens); ++i) out.push_back(rr.tokens[i]);
  }
  r.api->seq_free(seq);
  return out;
}

// What a backend makes of the images and the prompt holding two of them.
struct Outcome {
  std::vector<float> a, b, both, c;        // a alone, b alone, a and b in one encode, c
  std::vector<int32_t> plain, mtp, split;  // greedy: without drafts, with MTP, with MTP after a split prefill
};

Outcome run(const char* backend, const Model& m, const Images& im, int32_t vision_quant, const char* options = "") {
  const auto r = open_run(backend, m, vision_quant, options);
  Outcome o;
  o.a = encode(*r, {&im.a});
  o.b = encode(*r, {&im.b});
  o.both = encode(*r, {&im.a, &im.b});
  o.c = encode(*r, {&im.c});
  const Prompt p = prompt_of(im, o.a, o.b);
  o.plain = generate(*r, p, r->plain, 0);
  o.mtp = generate(*r, p, r->mtp, 0);
  // The first pass ends inside image b, between two [IMG] tokens of its second row; both passes have more than 16
  // rows (where a pass of 16 or fewer computes as a round, it is not promised the bits of a longer one: numerics.md, K).
  o.split = generate(*r, p, r->mtp, 26);
  return o;
}

// The RMS of got - want over the RMS of want.
double rel(const std::vector<float>& got, const std::vector<float>& want) {
  if (got.size() != want.size() || want.empty()) return std::numeric_limits<double>::infinity();
  double num = 0, den = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = double(got[i]) - double(want[i]);
    num += d * d;
    den += double(want[i]) * double(want[i]);
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

// A backend's outcome agrees with itself: drafting and a prefill split inside an image leave the greedy tokens; two
// images in one encode give each one's embeddings alone, bit for bit (tolerance 0), or within `tolerance` where a
// kernel is chosen by a pass's rows (the merged rows: 15 and 12 alone, 27 together).  The two's difference.
double consistent(const Outcome& o, const std::string& what, double tolerance = 0) {
  std::vector<float> each = o.a;
  each.insert(each.end(), o.b.begin(), o.b.end());
  const double apart = rel(o.both, each);
  if (tolerance == 0)
    check(o.both == each, what + ": two images in one encode give each one's embeddings alone, bit for bit");
  else
    check(apart < tolerance, what + ": two images in one encode give each one's embeddings alone within " +
                                 std::to_string(tolerance) + " (" + std::to_string(apart) + ")");
  check(std::all_of(o.both.begin(), o.both.end(), [](float v) { return std::isfinite(v); }),
        what + ": finite embeddings");
  check(o.mtp == o.plain, what + ": MTP's tokens are plain decoding's");
  check(o.split == o.plain, what + ": a prefill split inside an image gives the whole prefill's tokens");
  return apart;
}

// Its embeddings against another backend's (the reference's), and where they agree to float32 rounding, its greedy
// tokens (further apart, a near tie of the tiny text model may go the other way).
double agree(const Outcome& got, const Outcome& want, const std::string& what, double tolerance, bool tokens) {
  const double worst = std::max({rel(got.a, want.a), rel(got.b, want.b), rel(got.c, want.c)});
  check(worst < tolerance, what + ": embeddings within " + std::to_string(tolerance) + " of the reference's (" +
                               std::to_string(worst) + ")");
  if (tokens) check(got.plain == want.plain, what + ": the reference's greedy tokens");
  return worst;
}

// The embeddings of images a, b and c alone, and the largest difference of two such.
struct Embeds {
  std::vector<float> a, b, c;
};
Embeds encode_each(const char* backend, const Model& m, const Images& im, int32_t vision_quant,
                   const char* options = "", int32_t device = FLYX_VISION_DEV_GPU) {
  const auto r = open_run(backend, m, vision_quant, options, 128, device);
  return {encode(*r, {&im.a}), encode(*r, {&im.b}), encode(*r, {&im.c})};
}
double apart(const Embeds& got, const Embeds& want) {
  return std::max({rel(got.a, want.a), rel(got.b, want.b), rel(got.c, want.c)});
}

// Whether this build's CUDA backend runs here.  Where the build has one (its module beside this program, where the
// probe looks first) a backend that does not load or finds no device fails the test rather than leave it to pass on
// cpu_ref alone; a build without one runs the cpu_ref half only.
bool cuda_here() {
  EngineOptions probe;
  probe.backend = "cuda";
  std::string backend, err;
  flyx_device_info info{};
  if (probe_device(probe, &backend, &info, &err)) return true;
  const std::string module = os::executable_dir() + "/libflyx-cuda" + os::kDynLibSuffix;
  require(!std::filesystem::exists(os::to_path(module)),
          "this build has a CUDA backend (" + module + "), and it is not usable here: " + err);
  std::printf("  skip cuda: no CUDA backend in this build (%s)\n", err.c_str());
  return false;
}

void tower() {
  const TinyMmproj bf16_file(false), q8_file(true);
  Model m(bf16_file.header, bf16_file.names, bf16_file.views);
  const Model mq(q8_file.header, q8_file.names, q8_file.views);

  // The program: a stem, two layers' attention and MLP, the patch merger, the adapter, after the text's 7 blocks.
  const auto& prog = m.tower.program;
  bool blocks = prog.size() == 7;
  for (size_t i = 0; blocks && i < prog.size(); ++i) blocks = prog[i].kind == FLYX_NODE_RUN && prog[i].block == 7 + int(i);
  check(blocks, "the tower's program: its 7 blocks after the text model's");
  check(m.merger == 12 && m.tables.blocks[12].vision_merge.exact_weights == 1,
        "the patch merger, its float32 matrix held exact");

  const vision::MistralVisionAdapter& ad = m.adapter();
  check(ad.max_tokens() == 72, "an image at the long edge, 64: 8 x 8 merged tokens and their markers, 72");
  Images im;
  std::string err;
  const bool whole = ad.preprocess(picture(40, 24, 1), 0, &im.a, &err);
  require(whole, err);
  const bool resized = ad.preprocess(picture(20, 30, 2), 0, &im.b, &err);
  require(resized, err);
  const bool budgeted = ad.preprocess(picture(100, 60, 3), 30, &im.c, &err);
  require(budgeted, err);
  check(laid_out(im.a, 5, 3), "40 x 24: 5 x 3 tiles whole, 18 tokens, 15 embeddings at their [IMG] tokens");
  check(laid_out(im.b, 3, 4), "20 x 30: resized up to 3 x 4 tiles (24 x 32), 16 tokens, 12 embeddings");
  const vision::MistralGrid native = ad.grid(100, 60, 0);
  check(native.cols == 8 && native.rows == 5, "100 x 60 at the long edge, 64: 8 x 5 tiles, 45 tokens");
  check(laid_out(im.c, 6, 4), "100 x 60 under a budget of 30 tokens: at the longest edge that fits, 48 (6 x 4, 28)");

  const Outcome ref = run("cpu_ref", m, im, FLYX_VISION_QUANT_EXACT);
  const Outcome ref_q8 = run("cpu_ref", m, im, FLYX_VISION_QUANT_Q8);
  const Outcome ref_fp4 = run("cpu_ref", m, im, FLYX_VISION_QUANT_NVFP4);
  const Outcome ref_pre = run("cpu_ref", mq, im, FLYX_VISION_QUANT_EXACT);
  m.merger_exact(false);
  const Outcome ref_mq = run("cpu_ref", m, im, FLYX_VISION_QUANT_Q8);
  m.merger_exact(true);
  consistent(ref, "cpu_ref exact");
  consistent(ref_q8, "cpu_ref q8");
  consistent(ref_fp4, "cpu_ref nvfp4");
  consistent(ref_pre, "cpu_ref Q8_0 file");
  consistent(ref_mq, "cpu_ref q8, the merger too");
  const double merger_q8 = rel(ref_mq.c, ref_q8.c);
  check(merger_q8 > 1e-4, "the merger's matrix quantized with the others changes the embeddings (" +
                              std::to_string(merger_q8) + "): its exact_weights is read");
  std::printf("  ok   cpu_ref: Pixtral tower, two images in one encode == each alone, MTP == plain, split prefill "
              "(exact, q8, nvfp4, Q8_0 file; the merger quantized: %.2e off)\n",
              merger_q8);

  if (!cuda_here()) return;
  // CUDA's GEMMs take bf16 inputs on tensor cores in a pass of more than 16 rows (numerics.md: the prefill GEMMs) and
  // a round's kernels with float32 inputs in one of 16 or fewer (an image's merged rows: 15 and 12 alone, 27
  // together); quantized weights their 8-bit or bf16 inputs in either.  With every GEMM on the float32 row path
  // (backend option gemm=rows) the exact tower is cpu_ref's within float32 rounding and two images in one encode each
  // alone bit for bit.  With quantized weights, and by default, within their inputs' rounding: an input next to a
  // rounding boundary may round apart from float32 and from float64 activations (here up to 1e-2).
  const Outcome rows = run("cuda", m, im, FLYX_VISION_QUANT_EXACT, "gemm=rows");
  const Outcome rows_unfused = run("cuda", m, im, FLYX_VISION_QUANT_EXACT, "gemm=rows,fusion=0");
  const Outcome rows_q8 = run("cuda", m, im, FLYX_VISION_QUANT_Q8, "gemm=rows");
  const Outcome rows_fp4 = run("cuda", m, im, FLYX_VISION_QUANT_NVFP4, "gemm=rows");
  const Outcome rows_pre = run("cuda", mq, im, FLYX_VISION_QUANT_EXACT, "gemm=rows");
  const Outcome gpu = run("cuda", m, im, FLYX_VISION_QUANT_EXACT);
  const Outcome gpu_unfused = run("cuda", m, im, FLYX_VISION_QUANT_EXACT, "fusion=0");
  const Outcome gpu_q8 = run("cuda", m, im, FLYX_VISION_QUANT_Q8);
  const Outcome gpu_fp4 = run("cuda", m, im, FLYX_VISION_QUANT_NVFP4);
  const Outcome gpu_pre = run("cuda", mq, im, FLYX_VISION_QUANT_EXACT);
  m.merger_exact(false);
  const Outcome rows_mq = run("cuda", m, im, FLYX_VISION_QUANT_Q8, "gemm=rows");
  m.merger_exact(true);
  struct Row {
    const char* what;
    const Outcome *got, *want;
    double self, ref;  // tolerances: two images in one encode against each alone; against cpu_ref
    bool tokens;       // cpu_ref's greedy tokens
  };
  const Row table[] = {
      {"gemm=rows exact", &rows, &ref, 0, 2e-5, true},
      {"gemm=rows,fusion=0 exact", &rows_unfused, &ref, 0, 2e-5, true},
      {"gemm=rows q8", &rows_q8, &ref_q8, 1e-5, 3e-2, false},
      {"gemm=rows nvfp4", &rows_fp4, &ref_fp4, 1e-5, 3e-2, false},
      {"gemm=rows Q8_0 file", &rows_pre, &ref_pre, 1e-5, 3e-2, false},
      {"gemm=rows q8, the merger too", &rows_mq, &ref_mq, 1e-5, 3e-2, false},
      {"exact", &gpu, &ref, 3e-2, 3e-2, false},
      {"fusion=0 exact", &gpu_unfused, &ref, 3e-2, 3e-2, false},
      {"q8", &gpu_q8, &ref_q8, 3e-2, 3e-2, false},
      {"nvfp4", &gpu_fp4, &ref_fp4, 3e-2, 3e-2, false},
      {"Q8_0 file", &gpu_pre, &ref_pre, 3e-2, 3e-2, false},
  };
  for (const Row& row : table) {
    const std::string what = std::string("cuda ") + row.what;
    const double self = consistent(*row.got, what, row.self);
    const double off = agree(*row.got, *row.want, what, row.ref, row.tokens);
    std::printf("  ok   %-33s vs cpu_ref %.2e (a %.2e, b %.2e, c %.2e), two in one encode vs alone %.2e\n",
                what.c_str(), off, rel(row.got->a, row.want->a), rel(row.got->b, row.want->b),
                rel(row.got->c, row.want->c), self);
  }
  check(rows_unfused.a == rows.a && rows_unfused.b == rows.b && rows_unfused.c == rows.c &&
            gpu_unfused.a == gpu.a && gpu_unfused.b == gpu.b && gpu_unfused.c == gpu.c,
        "cuda fusion=0: the fused embeddings, bit for bit");
  check(rows_unfused.plain == rows.plain && gpu_unfused.plain == gpu.plain && gpu_unfused.mtp == gpu.mtp,
        "cuda fusion=0: the fused tokens");

  // The weights in host memory or on the disk: the bits of those on the GPU, whether the file's or quantized here.
  const struct {
    const char* what;
    const Model* model;
    int32_t quant;
    const Outcome* on_gpu;
  } held_as[] = {{"exact", &m, FLYX_VISION_QUANT_EXACT, &gpu},
                 {"q8", &m, FLYX_VISION_QUANT_Q8, &gpu_q8},
                 {"nvfp4", &m, FLYX_VISION_QUANT_NVFP4, &gpu_fp4},
                 {"Q8_0 file", &mq, FLYX_VISION_QUANT_EXACT, &gpu_pre}};
  for (const auto& h : held_as)
    for (const int32_t device : {FLYX_VISION_DEV_HOST, FLYX_VISION_DEV_DISK}) {
      const Embeds got = encode_each("cuda", *h.model, im, h.quant, "", device);
      check(got.a == h.on_gpu->a && got.b == h.on_gpu->b && got.c == h.on_gpu->c,
            std::string("cuda ") + h.what + (device == FLYX_VISION_DEV_HOST ? " in host memory" : " on the disk") +
                ": the embeddings of the weights on the GPU, bit for bit");
    }
  std::printf("  ok   cuda: the weights in host memory and on the disk give the bits of those on the GPU\n");

  // The merge blocks' exact_weights on CUDA, on the stem, the merger and the adapter alone (no other linear): both
  // merge blocks exact under q8, no GEMM takes 8-bit inputs, and CUDA's row path is cpu_ref's within float32 rounding
  // (a merger quantized all the same would be 1e-2 off); the merger quantized, within its inputs' flips of cpu_ref's.
  const std::vector<flyx_node> program = m.tower.program;
  const int adapter = program.back().block;
  m.tower.program = {program.front(), program[program.size() - 2], program.back()};
  m.tables.blocks[size_t(adapter)].vision_merge.exact_weights = 1;
  const Embeds ref_held = encode_each("cpu_ref", m, im, FLYX_VISION_QUANT_Q8);
  const Embeds rows_held = encode_each("cuda", m, im, FLYX_VISION_QUANT_Q8, "gemm=rows");
  m.merger_exact(false);
  const Embeds ref_quantized = encode_each("cpu_ref", m, im, FLYX_VISION_QUANT_Q8);
  const Embeds rows_quantized = encode_each("cuda", m, im, FLYX_VISION_QUANT_Q8, "gemm=rows");
  m.merger_exact(true);
  m.tables.blocks[size_t(adapter)].vision_merge.exact_weights = 0;
  m.tower.program = program;
  const double held = apart(rows_held, ref_held), quantized = apart(rows_quantized, ref_quantized);
  const double effect = apart(ref_quantized, ref_held);
  check(held < 2e-5, "cuda q8, the merge blocks exact: cpu_ref's within float32 rounding (" + std::to_string(held) +
                         ")");
  check(effect > 1e-3, "q8, the merger quantized: not the exact merger's embeddings (" + std::to_string(effect) + ")");
  check(quantized < 5e-3, "cuda q8, the merger quantized: cpu_ref's quantized merger (" + std::to_string(quantized) +
                              ")");
  std::printf("  ok   cuda q8, stem + merger + adapter: the merge blocks held exact %.2e from cpu_ref, the merger "
              "quantized %.2e (%.2e from the exact merger)\n",
              held, quantized, effect);
}

std::vector<uint8_t> read_bytes(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  require(f.good(), "cannot read " + path.string());
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

void write_floats(const std::filesystem::path& path, const std::vector<float>& v) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
  require(f.good(), "cannot write " + path.string());
}

// --oracle DIR: DIR/oracle.json {"images": [{"rgb": FILE, "width": W, "height": H}, ...]}, FILE RGB888 rows.  Writes
// DIR/flyx.json (each image's tokens, embed_offsets, grid; the runs made), DIR/patches_I.f32, and each run's
// embeddings, exact weights: DIR/RUN_I.f32 (image I alone) and DIR/RUN_all.f32 (all of them in one encode); the runs
// cpu_ref, and where this build has CUDA, cuda (its default kernels) and cuda_rows (every GEMM on the row path).
int oracle(const std::string& dir) {
  const std::filesystem::path root = os::to_path(dir);
  const json spec = json::parse(read_bytes(root / "oracle.json"));
  const std::vector<uint8_t> file = read_bytes(root / "mmproj.gguf");
  ModelFile::Contents contents;
  std::string err;
  const bool read = modelfile::read_gguf(file.data(), file.size(), (root / "mmproj.gguf").string(), &contents, &err,
                                         false);
  require(read, "mmproj.gguf: " + err);
  require(vision::is_pixtral_mmproj(contents.header), "mmproj.gguf: not a Pixtral mmproj");
  std::map<std::string, flyx_tensor_view> views;
  for (const auto& [name, i] : contents.index) views[name] = contents.tensors[i];
  const Model m(contents.header, contents.names, views);

  std::vector<PreparedMedia> images;
  std::vector<const PreparedMedia*> all;
  json out = {{"images", json::array()}, {"backends", json::array()}};
  for (const json& entry : spec.at("images")) {
    interfaces::RgbImage img;
    img.width = entry.at("width").get<int>();
    img.height = entry.at("height").get<int>();
    img.rgb = read_bytes(root / entry.at("rgb").get<std::string>());
    require(img.rgb.size() == size_t(img.width) * size_t(img.height) * 3, "an image's bytes are not its size's");
    PreparedMedia& pm = images.emplace_back();
    const bool prepared = m.adapter().preprocess(img, 0, &pm, &err);
    require(prepared, err);
    write_floats(root / ("patches_" + std::to_string(images.size() - 1) + ".f32"), pm.patches);
    out["images"].push_back({{"tokens", pm.tokens},
                             {"embed_offsets", pm.embed_offsets},
                             {"grid_thw", pm.grid_thw},
                             {"n_patches", pm.n_patches},
                             {"patch_dim", pm.patch_dim},
                             {"n_embeds", pm.n_embeds}});
  }
  for (const PreparedMedia& pm : images) all.push_back(&pm);
  int32_t patches = 0;
  for (const PreparedMedia& pm : images) patches += pm.n_patches;
  struct Backend {
    const char *label, *name, *options;
  };
  std::vector<Backend> backends = {{"cpu_ref", "cpu_ref", ""}};
  if (cuda_here()) backends.insert(backends.end(), {{"cuda", "cuda", ""}, {"cuda_rows", "cuda", "gemm=rows"}});
  for (const Backend& b : backends) {
    const auto r = open_run(b.name, m, FLYX_VISION_QUANT_EXACT, b.options, std::max(patches, 128));
    for (size_t i = 0; i < images.size(); ++i)
      write_floats(root / (std::string(b.label) + "_" + std::to_string(i) + ".f32"), encode(*r, {&images[i]}));
    write_floats(root / (std::string(b.label) + "_all.f32"), encode(*r, all));
    out["backends"].push_back(b.label);
  }
  out["out_hidden"] = m.adapter().out_hidden();
  std::ofstream(root / "flyx.json") << out.dump(1) << "\n";
  std::printf("pixtral_vision_test --oracle: %zu images, %zu runs\n", images.size(), backends.size());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string(argv[1]) == "--oracle") return oracle(argv[2]);
    if (argc != 1) {
      std::fprintf(stderr, "usage: pixtral_vision_test [--oracle DIR]\n");
      return 2;
    }
    std::printf("pixtral_vision_test\n");
    tower();
  } catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
  }
  return flyx::test::finish("pixtral_vision_test");
}
