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

#include "models/drafters/registry.h"
#include "models/dv.h"
#include "models/gguf.h"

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
  interfaces::LayerWork layer_work(const interfaces::LayerWorkInput& in) const override {
    return llama_layer_work(in, work_dims_);
  }

 private:
  void add_layers(std::vector<flyx_node>* p) const;

  LlamaLayerDims work_dims_;
  int embed_ = -1, head_ = -1;
  std::vector<int> layers_;  // per layer: attention block, MLP block
  int dv_block_ = -1;        // DV, when it drafts
  drafters::DrafterRegistry drafters_reg_;
};

bool Llama::build(const ModelFile& file, const ModelOptions& o, std::string* err) {
  const bool qwen3 = file.arch() == "qwen3", qk_norm = qwen3;  // Qwen3 normalises each head's q and k
  const char* family = qwen3 ? "Qwen3" : "Llama";
  // DV: in a Llama .flyx file of its own (python/convert --dv).
  const bool has_dv = dv::in_file(file);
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
  work_dims_.hidden = c.hidden;
  work_dims_.inter = c.inter;
  work_dims_.n_heads = c.n_heads;
  work_dims_.n_kv = c.n_kv;
  work_dims_.head_dim = c.head_dim;
  work_dims_.sliding_window = 0;  // Llama/Qwen3: full causal context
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
    } else {
      DrafterReach reach;
      const int blk = drafters_reg_.attach(kind, file, T, target, /*mtp=*/nullptr, &reach);
      add_drafter(kind, blk, reach);
    }
  }
  finish(H, V);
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
  if (!given && d >= 0 && drafters_.at(size_t(d)).kind == Drafter::kDv) {
    std::vector<flyx_node> verify;
    verify.push_back({FLYX_NODE_RUN, embed_, 0, 0});
    for (int b : layers_) verify.push_back({FLYX_NODE_RUN, b, 0, 0});
    verify.push_back({FLYX_NODE_RUN, head_, 0, 0});
    return dv::round_program(drafters_.at(size_t(d)).block, width, verify);
  }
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

// Plain GQA (+ optional sliding window) attention + dense FFN work.
//
// Attention pairs (FLOPs): full causal r*p + r*(r+1)/2, or, with a window,
// the pairs inside the window only. Split by the CPU segment [cpu_kv_begin,
// cpu_kv_end): gpu_attention_pairs and cpu_attention_pairs are disjoint and
// sum to the exact total. VRAM traffic is NOT pairs times a logical pair
// size: it is the kernel's tiled reads (ceil(r / q_tile) tiles over the
// distinct KV positions the tile reuses) plus Q/O reads/writes plus the
// projection weights. The CPU stage holds CPU compute only; query delivery,
// partial-result return, and the merge are separate dependent stages.
// Newly produced KV (r rows) is emitted ONCE as kv_writeback.
interfaces::LayerWork llama_layer_work(const interfaces::LayerWorkInput& in, const LlamaLayerDims& dims) {
  using interfaces::WorkStage;
  interfaces::LayerWork out;
  out.layer_index = in.layer_index;
  const int r = in.shape.rows;
  const int p = in.shape.context_pos;
  if (r <= 0 || p < 0 || dims.hidden <= 0 || dims.inter <= 0 || dims.n_heads <= 0 || dims.n_kv <= 0 ||
      dims.head_dim <= 0 || dims.n_heads % dims.n_kv != 0) {
    return out;
  }
  auto elem_bytes = [](flyx_dtype dtype) -> double {
    // Block-quantized dtypes bill their logical per-element bytes from the
    // block geometry (include/flyx/backend_abi.h), matching SpeedTable::
    // dtype_bytes; dense dtypes use their element width.
    const int32_t values = flyx_block_values(int32_t(dtype));
    const int32_t bytes = flyx_block_bytes(int32_t(dtype));
    if (values > 0 && bytes > 0) return double(bytes) / double(values);
    switch (dtype) {
      case FLYX_DT_BF16:
      case FLYX_DT_F16:
        return 2.0;
      case FLYX_DT_F32:
      case FLYX_DT_I32:
      case FLYX_DT_U32:
        return 4.0;
      case FLYX_DT_F64:
      case FLYX_DT_I64:
        return 8.0;
      case FLYX_DT_U8:
      case FLYX_DT_F8E4M3:
        return 1.0;
      case FLYX_DT_NVFP4:
      case FLYX_DT_GGML_MXFP4:
        return 0.5625;  // 4.5 bits: value bits plus amortized scales
      default:
        break;
    }
    return 2.0;
  };
  const double wb = elem_bytes(in.shape.weight_dtype);
  const double cb = elem_bytes(in.shape.compute_dtype);
  const double kb = elem_bytes(in.shape.kv_dtype);
  const int H = dims.hidden, I = dims.inter, nh = dims.n_heads, nkv = dims.n_kv, hd = dims.head_dim;
  const int window = dims.sliding_window;
  const int cb_seg = std::max(0, in.placement.cpu_kv_begin);
  const int ce_seg = std::max(cb_seg, in.placement.cpu_kv_end);

  // Exact pair counts, split per row so GPU/CPU shares are disjoint.
  double total_pairs = 0, gpu_pairs = 0, cpu_pairs = 0;
  for (int i = 0; i < r; ++i) {
    const int pos = p + i;
    int span = pos + 1;  // causal positions read by this row
    if (window > 0) span = std::min(span, window);
    total_pairs += double(span);
    const int lo = window > 0 ? std::max(0, pos + 1 - window) : 0;
    const int hi = pos + 1;
    const int cpu_lo = std::max(lo, cb_seg);
    const int cpu_hi = std::min(hi, ce_seg);
    const int cpu_n = std::max(0, cpu_hi - cpu_lo);
    cpu_pairs += double(cpu_n);
    gpu_pairs += double(span - cpu_n);
  }
  out.gpu_attention_pairs = gpu_pairs;
  out.cpu_attention_pairs = cpu_pairs;

  const double kv_row = in.placement.kv_bytes_per_pos > 0
                            ? in.placement.kv_bytes_per_pos
                            : 2.0 * double(nkv) * double(hd) * kb;
  // Distinct KV positions this pass reads: [max(0, p+1-span0), p+r).
  const int first_span = window > 0 ? std::min(p + 1, window) : p + 1;
  const int read_lo = window > 0 ? std::max(0, p + 1 - window) : 0;
  const int read_hi = p + r;
  const int distinct = std::max(0, read_hi - read_lo);
  const int cpu_pos = std::max(0, std::min(read_hi, ce_seg) - std::max(read_lo, cb_seg));
  const int gpu_pos = distinct - cpu_pos;
  (void)first_span;
  const int q_tile = in.shape.attention_q_tile_rows > 0 ? in.shape.attention_q_tile_rows : r;
  const double tiles = double((r + q_tile - 1) / q_tile);
  const double tiled_gpu_kv = tiles * double(gpu_pos) * kv_row;

  const double qkv_params = double(H) * double(hd) * double(nh + 2 * nkv);
  const double o_params = double(H) * double(nh) * double(hd);
  const double ffn_params = 3.0 * double(H) * double(I);
  const double attn_w_bytes = (qkv_params + o_params) * wb;
  const double ffn_w_bytes = ffn_params * wb;
  const double layer_w_bytes = attn_w_bytes + ffn_w_bytes;
  const double kv_new_bytes = double(r) * kv_row;
  out.kv_writeback_bytes = kv_new_bytes;

  auto add_stage = [&](const char* id, WorkStage::Device dev, double bytes, double flops, flyx_dtype prec) -> int {
    WorkStage s;
    s.stage_id = id;
    s.device = dev;
    s.precision = prec;
    s.bytes = bytes;
    s.flops = flops;
    const int idx = int(out.stages.size());
    out.stages.push_back(std::move(s));
    return idx;
  };

  // Disk -> pageable host -> upload hops for disk-resident weights.
  int upload_idx = -1;
  if (in.placement.stream_weights) {
    if (in.placement.weight_on_disk) {
      const double disk_bytes =
          in.placement.disk_read_bytes > 0 ? in.placement.disk_read_bytes : layer_w_bytes;
      const int disk = add_stage("weight_disk", WorkStage::Device::disk, disk_bytes, 0, in.shape.weight_dtype);
      const double staging_bytes =
          in.placement.host_staging_bytes > 0 ? in.placement.host_staging_bytes : layer_w_bytes;
      const int staging =
          add_stage("weight_host_stage", WorkStage::Device::host_ram_stage, staging_bytes, 0, in.shape.weight_dtype);
      out.stages[size_t(staging)].depends_on.push_back(disk);
      const double up_bytes =
          in.placement.weight_upload_bytes > 0 ? in.placement.weight_upload_bytes : layer_w_bytes;
      upload_idx = add_stage("weight_upload", WorkStage::Device::pcie_h2d, up_bytes, 0, in.shape.weight_dtype);
      out.stages[size_t(upload_idx)].pinned_host = !in.placement.weight_pageable_host;
      out.stages[size_t(upload_idx)].needs_copy_start = up_bytes > 0;
      out.stages[size_t(upload_idx)].waits_for_weight_buffer = true;
      out.stages[size_t(upload_idx)].depends_on.push_back(staging);
    } else {
      const double up_bytes =
          in.placement.weight_upload_bytes > 0 ? in.placement.weight_upload_bytes : layer_w_bytes;
      upload_idx = add_stage("weight_upload", WorkStage::Device::pcie_h2d, up_bytes, 0, in.shape.weight_dtype);
      out.stages[size_t(upload_idx)].pinned_host = !in.placement.weight_pageable_host;
      out.stages[size_t(upload_idx)].needs_copy_start = up_bytes > 0;
      out.stages[size_t(upload_idx)].waits_for_weight_buffer = true;
    }
  }

  // Attention front: QKV projections on the GPU.
  int front = add_stage("attn_qkv", WorkStage::Device::gpu, qkv_params * wb + 2.0 * double(r) * double(H) * cb,
                        2.0 * double(r) * qkv_params, in.shape.compute_dtype);
  out.stages[size_t(front)].waits_for_prev_layer_gpu = true;
  if (upload_idx >= 0) out.stages[size_t(front)].depends_on.push_back(upload_idx);

  // Query delivery to the CPU segment.
  int d2h = -1;
  if (cpu_pairs > 0) {
    d2h = add_stage("attn_d2h", WorkStage::Device::pcie_d2h, double(r) * double(H) * cb, 0,
                    in.shape.compute_dtype);
    out.stages[size_t(d2h)].needs_copy_start = true;
    out.stages[size_t(d2h)].depends_on.push_back(front);
  }
  // CPU attention segment: CPU compute ONLY (no transfers, no merge here).
  int cpu = -1;
  if (cpu_pairs > 0) {
    cpu = add_stage("attn_cpu", WorkStage::Device::cpu, double(cpu_pos) * kv_row,
                    4.0 * cpu_pairs * double(nh) * double(hd), in.shape.compute_dtype);
    out.stages[size_t(cpu)].needs_sync = true;
    if (d2h >= 0) out.stages[size_t(cpu)].depends_on.push_back(d2h);
  }
  // GPU attention segment over the tiled KV (scores and context; the output
  // projection is its own stage below so 100% CPU attention never drops it).
  int gpu = -1;
  if (gpu_pairs > 0 || cpu_pairs == 0) {
    gpu = add_stage("attn_gpu", WorkStage::Device::gpu, tiled_gpu_kv + 2.0 * double(r) * double(H) * cb,
                    4.0 * gpu_pairs * double(nh) * double(hd), in.shape.compute_dtype);
    out.stages[size_t(gpu)].depends_on.push_back(front);
  }
  // Partial-result return and GPU merge of the two segments.
  int h2d = -1, merge = -1;
  if (cpu_pairs > 0) {
    h2d = add_stage("attn_h2d", WorkStage::Device::pcie_h2d, double(r) * double(H) * cb, 0,
                    in.shape.compute_dtype);
    out.stages[size_t(h2d)].needs_copy_start = true;
    if (cpu >= 0) out.stages[size_t(h2d)].depends_on.push_back(cpu);
    merge = add_stage("attn_merge", WorkStage::Device::gpu, 2.0 * double(r) * double(H) * cb,
                      8.0 * double(r) * double(nh), in.shape.compute_dtype);
    out.stages[size_t(merge)].needs_sync = true;
    if (h2d >= 0) out.stages[size_t(merge)].depends_on.push_back(h2d);
    if (gpu >= 0) out.stages[size_t(merge)].depends_on.push_back(gpu);
  }
  // Output projection after the merge (or directly after the GPU segment):
  // the GPU follow-up that the attention merge feeds.
  int attn_o = add_stage("attn_o", WorkStage::Device::gpu, o_params * wb + 2.0 * double(r) * double(H) * cb,
                         2.0 * double(r) * o_params, in.shape.compute_dtype);
  if (merge >= 0) {
    out.stages[size_t(attn_o)].depends_on.push_back(merge);
  } else if (gpu >= 0) {
    out.stages[size_t(attn_o)].depends_on.push_back(gpu);
  } else {
    out.stages[size_t(attn_o)].depends_on.push_back(front);
  }
  const int attn_done = attn_o;

  // Newly produced KV write-back, emitted ONCE.
  int wback = add_stage("kv_writeback", WorkStage::Device::gpu, kv_new_bytes, 0, in.shape.kv_dtype);
  if (in.placement.write_kv_to_host) {
    out.stages[size_t(wback)].device = WorkStage::Device::pcie_d2h;
    out.stages[size_t(wback)].needs_copy_start = kv_new_bytes > 0;
  }
  out.stages[size_t(wback)].depends_on.push_back(attn_done);

  // Dense FFN: weights plus the r rows' GEMMs.
  int ffn = add_stage("ffn", WorkStage::Device::gpu, ffn_w_bytes + 2.0 * double(r) * double(H) * cb +
                                                        double(r) * double(I) * cb,
                      6.0 * double(r) * double(H) * double(I), in.shape.compute_dtype);
  out.stages[size_t(ffn)].depends_on.push_back(attn_done);
  if (in.placement.stream_weights) out.stages[size_t(ffn)].releases_weight_buffer = true;
  return out;
}

}  // namespace flyx::models::llama
