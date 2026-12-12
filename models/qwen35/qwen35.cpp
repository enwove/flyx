// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Qwen3.5 from its model file: the layer math as block flags (attention with
// an output gate, (1 + w) norms and partial rotary; GDN with a plain-weight
// output norm; the DFlash2 and DSpine drafters with plain norms), and the two ways a file
// stores the same model:
//   .flyx  the config in the header, tensors under the names
//             python/convert writes ("target.L3.attn.q"), laid out for the
//             engine (the gate's rows after q's, value heads grouped by key
//             head, norm weights w, the decay as A_log)
//   GGUF      llama.cpp's metadata keys and tensor names ("blk.3.attn_q.weight"),
//             laid out as its converter writes them: norm weights as 1 + w,
//             each head's gate rows after its q rows, value heads tiled over
//             the key heads, the decay as -exp(A_log).  The description says
//             so in its flags (backend_abi.h); no tensor is rewritten.
#include "models/qwen35/qwen35.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <mutex>
#include <stdexcept>

#include "models/common/decoder_tree.h"
#include "models/common/model_tree_builder.h"
#include "models/drafters/registry.h"
#include "models/gguf.h"
#include "models/layer_work.h"
#include "models/vision/qwen3vl.h"

namespace flyx::models::qwen35 {
namespace {

using nlohmann::json;

struct Config {
  int hidden, layers, vocab, inter;
  int n_heads, n_kv, head_dim, rot_dim;
  int nk, nv, dk, dv, conv;
  double theta, eps;
  std::vector<bool> is_attn;
  int mrope_section[3] = {0, 0, 0};
  bool mrope_interleaved = false;
  int trained_ctx = 0;  // the context the model was made for (0: the file does not say)
  bool gguf = false;    // the file's names and layout (above)
  bool mtp = false;     // the model file itself holds an MTP layer
  vision::Qwen3VlConfig vision;  // optional Qwen3.5/3.8 vision encoder (from mmproj companion or .flyx)
};

// A tensor's name in a GGUF file, from the name python/convert gives it; the
// MTP layer's in companion `companion` when >= 0.
std::string gguf_name(const std::string& name, int layers, int companion) {
  if (const char* top = gguf_top_name(name)) return top;
  static const std::map<std::string, std::string> mtp = {
      {"mtp.fc", "nextn.eh_proj.weight"}, {"mtp.norm_emb", "nextn.enorm.weight"},
      {"mtp.norm_hidden", "nextn.hnorm.weight"}, {"mtp.norm", "nextn.shared_head_norm.weight"}};
  static const std::map<std::string, std::string> gdn_layer = {
      {"gdn.qkv", "attn_qkv.weight"}, {"gdn.z", "attn_gate.weight"}, {"gdn.a", "ssm_alpha.weight"},
      {"gdn.b", "ssm_beta.weight"}, {"gdn.out", "ssm_out.weight"}, {"gdn.conv", "ssm_conv1d.weight"},
      {"gdn.A_log", "ssm_a"}, {"gdn.dt_bias", "ssm_dt.bias"}, {"gdn.norm", "ssm_norm.weight"}};
  // The MTP layer is the block after the target's.
  const std::string blk = "blk." + std::to_string(layers) + ".";
  const std::string mtp_block = companion >= 0 ? ModelFile::companion_name(companion, blk) : blk;
  if (auto m = mtp.find(name); m != mtp.end()) return mtp_block + m->second;
  const bool in_mtp = name.starts_with("mtp.L0.");
  const size_t dot = in_mtp ? 6 : name.find('.', 8);  // "target.L<i>."
  const std::string block = in_mtp ? mtp_block : "blk." + name.substr(8, dot - 8) + ".";
  const std::string suffix = name.substr(dot + 1);
  if (const char* mapped = gguf_dense_layer_name(suffix, "post_attention_norm.weight")) return block + mapped;
  return block + gdn_layer.at(suffix);
}

void validate_config(const Config& f) {
  if (f.hidden <= 0 || f.layers <= 0 || f.vocab <= 0 || f.inter <= 0 || f.n_heads <= 0 || f.n_kv <= 0 ||
      f.head_dim <= 0 || f.rot_dim <= 0 || f.rot_dim > f.head_dim || f.rot_dim % 2 != 0 || f.n_heads % f.n_kv != 0 ||
      f.nk <= 0 || f.nv <= 0 || f.dk <= 0 || f.dv <= 0 || f.nv % f.nk != 0 || f.conv <= 0 || !(f.eps > 0) ||
      !(f.theta > 0) || f.hidden > kMaxWidth || f.inter > kMaxWidth || f.vocab > kMaxVocab || f.layers > kMaxLayers ||
      f.n_heads > kMaxHeads || f.head_dim > kMaxHeadDim || f.nk > kMaxHeads || f.nv > kMaxHeads ||
      f.dk > kMaxHeadDim || f.dv > kMaxHeadDim || f.conv > kMaxHeadDim)
    throw std::runtime_error("invalid Qwen3.5 model config dimensions");
}

Config read_gguf_config(const ModelFile& file) {
  const GgufDecoderBase b = read_gguf_decoder_base(file, /*allow_partial_rotary=*/true);
  const GgufMeta m(file);
  Config f{};
  f.gguf = true;
  f.vocab = b.vocab;
  f.hidden = b.hidden;
  const int blocks = b.blocks, mtp = m.count_or("nextn_predict_layers", 0, 0);
  if (mtp > 1 || mtp >= blocks) throw std::runtime_error("GGUF with more than one MTP layer");
  f.mtp = mtp == 1;
  f.layers = blocks - mtp;
  f.inter = b.inter;
  f.n_heads = b.n_heads;
  f.n_kv = b.n_kv;
  f.head_dim = b.head_dim;
  f.rot_dim = b.rot_dim;
  f.theta = b.theta;
  f.eps = b.eps;
  f.trained_ctx = b.trained_ctx;
  f.nk = m.count("ssm.group_count");
  f.nv = m.count("ssm.time_step_rank");
  f.dk = m.count("ssm.state_size");
  const int inner = m.count("ssm.inner_size");
  if (f.nv % f.nk || inner % f.nv) throw std::runtime_error("GGUF gated delta net head dimensions do not divide");
  f.dv = inner / f.nv;
  f.conv = m.count("ssm.conv_kernel");
  if (m.has("attention.recurrent_layers")) {  // one flag per block, the MTP layer's too
    const auto& flags = m.at("attention.recurrent_layers");
    if (!flags.is_array() || int(flags.size()) != blocks)
      throw std::runtime_error("GGUF recurrent layer flags do not match block_count");
    for (int i = 0; i < f.layers; ++i) f.is_attn.push_back(!flags[size_t(i)].get<bool>());
  } else {
    const int interval = m.count("full_attention_interval");
    for (int i = 0; i < f.layers; ++i) f.is_attn.push_back((i + 1) % interval == 0);
  }
  if (m.has("rope.dimension_sections")) {
    const auto& sec = m.at("rope.dimension_sections");
    if (sec.is_array() && sec.size() >= 3 && sec[0].is_number_integer() && sec[1].is_number_integer() &&
        sec[2].is_number_integer()) {
      const int s0 = sec[0].get<int>(), s1 = sec[1].get<int>(), s2 = sec[2].get<int>();
      if (s0 > 0 && s1 > 0 && s2 > 0 && s0 + s1 + s2 == f.rot_dim / 2) {
        f.mrope_section[0] = s0;
        f.mrope_section[1] = s1;
        f.mrope_section[2] = s2;
        f.mrope_interleaved = true;
      }
    }
  }
  validate_config(f);
  return f;
}

// Non-drafter companions (after DrafterRegistry claims MTP and block drafter files):
//   a clip/mmproj GGUF holding the Qwen3.5/3.8 vision encoder (mmproj-BF16.gguf).
void take_vision_companions(const ModelFile& file, const std::vector<int>& unclaimed, Config* f, bool load_vision) {
  for (int i : unclaimed) {
    const json& h = file.header().at("companions").at(size_t(i));
    const std::string what = "companion file " + std::to_string(i + 1) + ": ";
    if (is_lora_companion(file, i)) continue;  // a PEFT adapter (--lora): find_lora
    if (vision::is_mmproj_header(h)) {
      if (!load_vision) continue;
      if (f->vision.enabled) throw std::runtime_error(what + "the model already has a vision encoder");
      vision::read_qwen3vl_mmproj(h, i, f->hidden, &f->vision, what);
    } else {
      throw std::runtime_error(what + "holds no drafter or vision encoder this model takes");
    }
  }
}

Config read_config(const json& h) {
  const json& c = h.at("config");
  Config f{};
  f.mtp = h.contains("mtp") && !h["mtp"].is_null();
  f.hidden = c.at("hidden");
  f.layers = c.at("layers");
  f.vocab = c.at("vocab");
  f.inter = c.at("inter");
  f.n_heads = c.at("n_heads");
  f.n_kv = c.at("n_kv");
  f.head_dim = c.at("head_dim");
  f.rot_dim = c.at("rot_dim");
  f.nk = c.at("lin_nk");
  f.nv = c.at("lin_nv");
  f.dk = c.at("lin_dk");
  f.dv = c.at("lin_dv");
  f.conv = c.at("conv_k");
  f.theta = c.at("rope_theta");
  f.eps = c.at("eps");
  f.trained_ctx = c.value("max_pos", 0);
  const auto lt = c.at("layer_types").get<std::vector<std::string>>();
  if (int(lt.size()) != f.layers) throw std::runtime_error("layer_types does not match layers");
  for (const auto& t : lt) {
    if (t != "attn" && t != "gdn") throw std::runtime_error("unknown layer_types entry: " + t);
    f.is_attn.push_back(t == "attn");
  }
  if (c.contains("mrope_section") && c["mrope_section"].is_array() && c["mrope_section"].size() >= 3 &&
      c["mrope_section"][0].is_number_integer() && c["mrope_section"][1].is_number_integer() &&
      c["mrope_section"][2].is_number_integer()) {
    const int s0 = c["mrope_section"][0].get<int>();
    const int s1 = c["mrope_section"][1].get<int>();
    const int s2 = c["mrope_section"][2].get<int>();
    if (s0 > 0 && s1 > 0 && s2 > 0 && s0 + s1 + s2 == f.rot_dim / 2) {
      f.mrope_section[0] = s0;
      f.mrope_section[1] = s1;
      f.mrope_section[2] = s2;
      f.mrope_interleaved = true;
    }
  }
  validate_config(f);
  return f;
}

class Qwen35 final : public Model {
 public:
  explicit Qwen35(const ModelFile& file) : Model(file) {}
  bool build(const ModelFile& file, const ModelOptions& o, std::string* err);
  std::vector<flyx_node> prefill_program() const override;
  std::vector<flyx_node> round_program(int width, int d, bool given) const override;
  interfaces::LayerWork layer_work(const interfaces::LayerWorkInput& in) const override;
  interfaces::ModelPassLayers pass_layers() const override;
  const interfaces::ModuleNode* model_tree() const override;
  interfaces::GeneratedManifest generate_tree_manifest(
      const interfaces::ManifestRequest& request, const interfaces::ManifestGenOptions& opts = {},
      const interfaces::TreePlacementSpec* placement = nullptr) const override;
  interfaces::ResourceManifest resource_manifest(const interfaces::ManifestRequest& request) const override;

 private:
  interfaces::ModuleNode build_model_tree(bool force_q8) const;
  void ensure_model_tree() const;
  int attention(const std::string& p, const Config& c, bool draft);
  int gdn(const std::string& p, const Config& c);
  int mlp(const std::string& p, const Config& c);
  void build_vision(const ModelFile& file, const Config& c);
  void add_layers(std::vector<flyx_node>* p) const;
  void add_contexts(std::vector<flyx_node>* p) const;  // every drafter takes the pass's rows
  void classify_weight_storage() const;

  // The file's name for a tensor, and the offset of its (offset + w) norms.
  std::string n(const std::string& name) const { return gguf_ ? gguf_name(name, layers_, mtp_companion_) : name; }
  Tables::NameFn name_fn() const { return [this](const std::string& name) { return n(name); }; }
  double one() const { return gguf_ ? 0.0 : 1.0; }

  bool gguf_ = false;
  int mtp_companion_ = -1;
  int layers_ = 0;
  int embed_ = -1, head_ = -1;
  std::vector<int> mixer_, mlp_;
  mutable std::once_flag weight_storage_once_;
  struct StageStorageReps {
    int full = -1;
    int qkv = -1;
    int out = -1;
    int attn_gpu = -1;
    int gdn_conv = -1;
    int gdn_recur = -1;
    int gdn_round = -1;
  };
  mutable std::vector<StageStorageReps> weight_storage_reps_;
  drafters::DrafterRegistry drafters_reg_;
  mutable std::once_flag tree_once_;
  mutable interfaces::ModuleNode cached_tree_;
  mutable std::once_flag tree_q8_once_;
  mutable interfaces::ModuleNode cached_tree_q8_;
};

// "<p>attn.*" (p = "target.L3." or "mtp.L0."): q carries the output gate.
int Qwen35::attention(const std::string& p, const Config& c, bool draft) {
  AttnBlockSpec spec{c.hidden, c.n_heads, c.n_kv, c.head_dim, c.rot_dim,
                     gguf_ ? FLYX_GATE_PER_HEAD : FLYX_GATE_AFTER_Q, c.theta, one(), c.eps, draft};
  for (int i = 0; i < 3; ++i) spec.mrope_section[i] = c.mrope_section[i];
  spec.mrope_interleaved = c.mrope_interleaved;
  return tables_.attn_block(p, spec, name_fn());
}

int Qwen35::gdn(const std::string& p, const Config& c) {
  Tables& T = tables_;
  const int H = c.hidden, C = 2 * c.nk * c.dk + c.nv * c.dv;
  if (gguf_) {
    const std::string qkv = n(p + "gdn.qkv");
    const std::string bp = qkv.substr(0, qkv.size() - std::string("attn_qkv.weight").size());
    T.split_merged(bp, "attn_qkv_gate.weight", "attn_qkv.weight", C, "attn_gate.weight", c.nv * c.dv);
    T.split_merged(bp, "ssm_beta_alpha.weight", "ssm_beta.weight", c.nv, "ssm_alpha.weight", c.nv);
  }
  flyx_state st{};
  st.kind = FLYX_STATE_GDN;
  st.nk = c.nk;
  st.nv = c.nv;
  st.dk = c.dk;
  st.dv = c.dv;
  st.conv = c.conv;
  st.head_order = gguf_ ? FLYX_GDN_HEADS_TILED : FLYX_GDN_HEADS_GROUPED;
  flyx_block b{};
  b.kind = FLYX_BLOCK_GDN;
  auto& g = b.gdn;
  g.hidden = H;
  g.nk = c.nk;
  g.nv = c.nv;
  g.dk = c.dk;
  g.dv = c.dv;
  g.conv = c.conv;
  g.head_order = st.head_order;
  g.decay = gguf_ ? FLYX_GDN_DECAY_NEG_EXP : FLYX_GDN_DECAY_LOG;
  g.norm = T.norm(n(p + "in_norm"), H, one(), c.eps);
  g.qkv = T.weight(n(p + "gdn.qkv"), {C, H});
  g.z = T.weight(n(p + "gdn.z"), {c.nv * c.dv, H});
  g.b = T.weight(n(p + "gdn.b"), {c.nv, H});
  g.a = T.weight(n(p + "gdn.a"), {c.nv, H});
  g.out = T.weight(n(p + "gdn.out"), {H, c.nv * c.dv});
  g.conv_w = T.weight(n(p + "gdn.conv"), {C, c.conv});
  g.A_log = T.weight(n(p + "gdn.A_log"), {c.nv});
  g.dt_bias = T.weight(n(p + "gdn.dt_bias"), {c.nv});
  g.out_norm = T.norm(n(p + "gdn.norm"), c.dv, 0.0, c.eps);
  g.state = T.state(st);
  return T.block(b);
}

int Qwen35::mlp(const std::string& p, const Config& c) {
  if (gguf_) {
    const std::string gate = n(p + "mlp.gate");
    const std::string bp = gate.substr(0, gate.size() - std::string("ffn_gate.weight").size());
    tables_.split_merged(bp, "ffn_gate_up.weight", "ffn_gate.weight", c.inter, "ffn_up.weight", c.inter);
  }
  return tables_.mlp_block(p, c.hidden, c.inter, one(), c.eps, name_fn());
}

void Qwen35::build_vision(const ModelFile& file, const Config& c) {
  if (!c.vision.enabled) return;
  auto built = vision::build_qwen3vl_vision(file, tables_, c.vision, c.vocab);
  set_vision(std::move(built.adapter), std::move(built.program));
}

bool Qwen35::build(const ModelFile& file, const ModelOptions& o, std::string* err) {
  const json& h = file.header();
  Config c = GgufMeta::is(file) ? read_gguf_config(file) : read_config(h);
  trained_ctx_ = c.trained_ctx;
  gguf_ = c.gguf;
  layers_ = c.layers;

  drafters::TargetSpec target{};
  target.arch = file.arch();
  target.hidden = c.hidden;
  target.vocab = c.vocab;
  target.layers = c.layers;
  target.gguf = c.gguf;

  drafters::MtpHooks mtp_hooks{};
  mtp_hooks.embedded = c.mtp;
  mtp_hooks.norm_offset = one();
  mtp_hooks.eps = c.eps;
  mtp_hooks.tensor_name = [this](const std::string& canonical, int comp) {
    return gguf_ ? gguf_name(canonical, layers_, comp) : canonical;
  };
  // The layer's tensors are named through n(), which reads mtp_companion_ (set below, before any block is built).
  mtp_hooks.build_layer = [this, &c](int) -> std::pair<int, int> {
    return {attention("mtp.L0.", c, true), mlp("mtp.L0.", c)};
  };

  std::vector<int> unclaimed;
  drafters_reg_.scan(file, target, &mtp_hooks, /*has_dv=*/false, &unclaimed);
  take_vision_companions(file, unclaimed, &c, o.vision);
  if (c.vision.enabled && !c.mrope_interleaved) {
    // Qwen3.5 / Qwen3.8 checkpoints converted to .flyx before mrope_section was serialized use rot_dim=64 [11, 11, 10].
    if (!c.gguf && c.rot_dim == 64) {
      c.mrope_section[0] = 11;
      c.mrope_section[1] = 11;
      c.mrope_section[2] = 10;
      c.mrope_interleaved = true;
    } else {
      return *err = "vision encoder requires 3D MRoPE sections (rope.dimension_sections / mrope_section)", false;
    }
  }
  mtp_companion_ = drafters_reg_.mtp_companion();
  std::vector<Drafter> drafters;
  if (!choose_drafters(o, drafters_reg_.sources(), &drafters, err, &passed_over_)) return false;
  drafters_reg_.validate_selected(file, drafters, target);
  // Gated delta nets: a tree's rows run their tree recurrence, so only a drafter whose trees pay there too drafts them
  // by default (EAGLE-4's, where it is chosen), and under --kv-method auto only where the target's switch leaves the
  // whole context exact (Engine::load): the file locks no exact reads.
  draft_trees_by_default_ = std::any_of(drafters.begin(), drafters.end(),
                                        [](Drafter d) { return drafts_trees_by_default(d, true); });
  if (!tables_.set_activations(o.activations, declared_activations(file), o.fp4_inputs, err)) return false;
  Tables& T = tables_;
  const auto nf = name_fn();
  embed_ = T.embed_block(c.hidden, c.vocab, nf);
  head_ = T.head_block(c.hidden, c.vocab, embed_, one(), c.eps, nf);
  target.embed = embed_;
  target.head = head_;
  // A PEFT adapter given beside the model (--lora): Hugging Face's rows (each head's gate rows after its q rows, a
  // key head's value heads side by side), which the blocks say for the backend to read as it reads the weights.
  const CompanionLora peft = find_lora(file,
                                       {"attn.q", "attn.k", "attn.v", "attn.o", "mlp.gate", "mlp.up", "mlp.down",
                                        "gdn.qkv", "gdn.z", "gdn.b", "gdn.a", "gdn.out"},
                                       c.layers);
  const int H = c.hidden, qw = c.n_heads * c.head_dim, kvw = c.n_kv * c.head_dim, vw = c.nv * c.dv;
  for (int i = 0; i < c.layers; ++i) {
    const std::string p = "target.L" + std::to_string(i) + ".";
    const bool attn = c.is_attn[size_t(i)];
    mixer_.push_back(attn ? attention(p, c, false) : gdn(p, c));
    mlp_.push_back(mlp(p, c));
    if (!peft) continue;
    // An adapter on a linear this layer does not have (a GDN's on an attention layer): refused, never left unread.
    for (const char* l : {"attn.q", "attn.k", "attn.v", "attn.o", "gdn.qkv", "gdn.z", "gdn.b", "gdn.a", "gdn.out"})
      if ((std::string(l).rfind("attn.", 0) == 0) != attn &&
          T.has(ModelFile::companion_name(peft.companion, p + l + ".lora_a")))
        throw std::runtime_error("lora: an adapter on " + p + l + ", which this layer (" + (attn ? "attention" : "GDN") +
                                 ") does not have");
    if (attn) {
      flyx_attn_block& a = T.at(mixer_.back()).attn;
      a.lora[FLYX_LIN_Q] = T.lora(peft, p + "attn.q", 2 * qw, H);  // q and the gate's rows
      a.lora[FLYX_LIN_K] = T.lora(peft, p + "attn.k", kvw, H);
      a.lora[FLYX_LIN_V] = T.lora(peft, p + "attn.v", kvw, H);
      a.lora[FLYX_LIN_O] = T.lora(peft, p + "attn.o", H, qw);
      a.lora_gate = FLYX_GATE_PER_HEAD;
    } else {
      flyx_gdn_block& g = T.at(mixer_.back()).gdn;
      g.lora[FLYX_GDN_LIN_QKV] = T.lora(peft, p + "gdn.qkv", 2 * c.nk * c.dk + vw, H);
      g.lora[FLYX_GDN_LIN_Z] = T.lora(peft, p + "gdn.z", vw, H);
      g.lora[FLYX_GDN_LIN_B] = T.lora(peft, p + "gdn.b", c.nv, H);
      g.lora[FLYX_GDN_LIN_A] = T.lora(peft, p + "gdn.a", c.nv, H);
      g.lora[FLYX_GDN_LIN_OUT] = T.lora(peft, p + "gdn.out", H, vw);
      g.lora_head_order = FLYX_GDN_HEADS_GROUPED;
    }
    flyx_mlp_block& f = T.at(mlp_.back()).mlp;
    f.lora[0] = T.lora(peft, p + "mlp.gate", c.inter, H);
    f.lora[1] = T.lora(peft, p + "mlp.up", c.inter, H);
    f.lora[2] = T.lora(peft, p + "mlp.down", H, c.inter);
  }
  for (Drafter kind : drafters) {
    DrafterReach reach;
    const int blk = drafters_reg_.attach(kind, file, T, target, &mtp_hooks, &reach);
    add_drafter(kind, blk, reach);
  }
  build_vision(file, c);
  finish(c.hidden, c.vocab);
  return true;
}

void Qwen35::classify_weight_storage() const {
  const auto& d = desc();
  // Compare the ordered descriptor fields, never a sum of bytes or a hash.
  auto storage = [&](std::initializer_list<int> weights, std::span<const flyx_lora> adapters) {
    std::vector<uint64_t> key;
    auto tensor = [&](const flyx_tensor_view* t) {
      key.push_back(t ? uint64_t(t->dtype) + 1 : 0);
      if (!t) return;
      key.push_back(t->nbytes);
      key.push_back(uint64_t(t->ndim));
      for (int i = 0; i < t->ndim; ++i) key.push_back(uint64_t(t->shape[i]));
    };
    auto weight = [&](int wi) {
      if (wi < 0) {
        key.push_back(0);
        return;
      }
      const auto& w = d.weights[wi];
      key.push_back(uint64_t(w.activations) + 1);
      tensor(w.t);
      tensor(w.scale);
      tensor(w.scale2);
    };
    for (int wi : weights) weight(wi);
    for (const auto& adapter : adapters) {
      key.push_back(uint64_t(adapter.rank));
      if (adapter.rank > 0) {
        weight(adapter.a);
        weight(adapter.b);
      }
    }
    return key;
  };
  struct Representative {
    int block;
    std::vector<uint64_t> storage;
  };
  weight_storage_reps_.assign(size_t(d.n_blocks), StageStorageReps{});
  auto classify_into = [&](std::vector<Representative>& classes, int bi, std::vector<uint64_t> key) -> int {
    const auto same = std::find_if(classes.begin(), classes.end(), [&](const auto& c) {
      return d.blocks[c.block].kind == d.blocks[bi].kind && c.storage == key;
    });
    if (same == classes.end()) {
      classes.push_back({bi, std::move(key)});
      return bi;
    }
    return same->block;
  };
  // Classify each stage by ONLY the weight tensors that stage actually reads:
  // attn_gpu reads only KV (+ optional sinks), gdn_conv/recur/round read only their
  // FP32 state/conv tensors, qkv and out projections read their own weights, and MLP
  // reads norm/gate/up/down. Secondary stages prefer already-chosen qkv representatives
  // so startup probes the minimal covering set of real blocks with 100% exact tensor dtypes.
  std::vector<Representative> full_classes, qkv_classes, out_classes, attn_gpu_classes;
  std::vector<Representative> gdn_conv_classes, gdn_recur_classes, gdn_round_classes, mlp_classes;
  std::vector<bool> chosen_qkv(size_t(d.n_blocks), false);
  for (int bi : mixer_) {
    const auto& b = d.blocks[bi];
    auto& reps = weight_storage_reps_[size_t(bi)];
    if (b.kind == FLYX_BLOCK_GDN) {
      const auto& g = b.gdn;
      reps.full = classify_into(full_classes, bi,
                                storage({g.norm.w, g.qkv, g.z, g.b, g.a, g.out, g.conv_w, g.A_log, g.dt_bias,
                                         g.out_norm.w}, g.lora));
      reps.qkv = classify_into(qkv_classes, bi, storage({g.norm.w, g.qkv, g.z, g.b, g.a}, g.lora));
      if (reps.qkv == bi) chosen_qkv[size_t(bi)] = true;
      reps.gdn_conv = classify_into(gdn_conv_classes, bi, storage({g.conv_w}, {}));
      reps.gdn_recur = classify_into(gdn_recur_classes, bi, storage({g.A_log, g.dt_bias, g.out_norm.w}, {}));
      reps.gdn_round = classify_into(gdn_round_classes, bi,
                                     storage({g.conv_w, g.A_log, g.dt_bias, g.out_norm.w}, {}));
    } else {
      const auto& a = b.attn;
      reps.full = classify_into(full_classes, bi,
                                storage({a.norm.w, a.q, a.k, a.v, a.o, a.q_norm.w, a.k_norm.w, a.q_b, a.k_b, a.v_b,
                                         a.o_b, a.sinks}, a.lora));
      reps.qkv = classify_into(qkv_classes, bi,
                               storage({a.norm.w, a.q, a.k, a.v, a.q_norm.w, a.k_norm.w, a.q_b, a.k_b, a.v_b}, a.lora));
      if (reps.qkv == bi) chosen_qkv[size_t(bi)] = true;
      reps.attn_gpu = classify_into(attn_gpu_classes, bi, storage({a.sinks}, {}));
    }
  }
  // Seed output-projection classes from already-selected qkv representative blocks first,
  // then assign all remaining mixer blocks to minimize the union of probed blocks.
  for (int pass = 0; pass < 2; ++pass) {
    for (int bi : mixer_) {
      if ((pass == 0) != chosen_qkv[size_t(bi)]) continue;
      const auto& b = d.blocks[bi];
      auto& reps = weight_storage_reps_[size_t(bi)];
      if (b.kind == FLYX_BLOCK_GDN) {
        const auto& g = b.gdn;
        reps.out = classify_into(out_classes, bi, storage({g.out}, g.lora));
      } else {
        const auto& a = b.attn;
        reps.out = classify_into(out_classes, bi, storage({a.o, a.o_b}, a.lora));
      }
    }
  }
  for (int bi : mlp_) {
    const auto& f = d.blocks[bi].mlp;
    weight_storage_reps_[size_t(bi)].full =
        classify_into(mlp_classes, bi, storage({f.norm.w, f.gate, f.up, f.down}, f.lora));
  }
}

void Qwen35::add_layers(std::vector<flyx_node>* p) const {
  for (size_t i = 0; i < mixer_.size(); ++i) {
    p->push_back({FLYX_NODE_RUN, mixer_[i], 0, 0});
    p->push_back({FLYX_NODE_RUN, mlp_[i], 0, 0});
    drafters_reg_.emit_taps(p, int(i) + 1);
  }
}

void Qwen35::add_contexts(std::vector<flyx_node>* p) const { drafters_reg_.emit_contexts(p); }

std::vector<flyx_node> Qwen35::prefill_program() const {
  std::vector<flyx_node> p;
  p.push_back({FLYX_NODE_RUN, embed_, 0, 0});
  add_layers(&p);
  add_contexts(&p);
  p.push_back({FLYX_NODE_RUN, head_, 1, 0});
  return p;
}

std::vector<flyx_node> Qwen35::round_program(int width, int d, bool given) const {
  std::vector<flyx_node> p;
  if (width > 0) p.push_back(given ? flyx_node{FLYX_NODE_GIVEN, -1, width, 0}
                                   : flyx_node{FLYX_NODE_DRAFT, drafters_.at(size_t(d)).block, width, 0});
  p.push_back({FLYX_NODE_RUN, embed_, 0, 0});
  add_layers(&p);
  p.push_back({FLYX_NODE_RUN, head_, 0, 0});
  p.push_back({FLYX_NODE_ACCEPT, -1, width, 0});
  p.push_back({FLYX_NODE_COMMIT, -1, 0, 0});
  add_contexts(&p);
  return p;
}

interfaces::ModelPassLayers Qwen35::pass_layers() const {
  const auto& d = desc();
  const auto& embed = d.blocks[embed_].embed;
  const auto& head = d.blocks[head_].head;
  return {embed_, head_, d.weights[embed.table].t->nbytes, d.weights[head.w].t->nbytes, head.w == embed.table};
}

interfaces::LayerWork Qwen35::layer_work(const interfaces::LayerWorkInput& in) const {
  if (in.kind != interfaces::LayerKind::transformer) return build_pass_layer_work(in, desc(), embed_, head_);
  interfaces::LayerWork out;
  out.layer_index = in.layer_index;
  out.rows = in.shape.rows;
  out.context_pos = in.shape.context_pos;
  if (in.layer_index < 0 || size_t(in.layer_index) >= mixer_.size() ||
      size_t(in.layer_index) >= mlp_.size()) {
    out.valid = false;
    out.error = "layer " + std::to_string(in.layer_index) + " out of range";
    return out;
  }
  const flyx_block& mixer = desc().blocks[mixer_[size_t(in.layer_index)]];
  const flyx_block& ffn = desc().blocks[mlp_[size_t(in.layer_index)]];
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
  interfaces::LayerDims dims;
  if (mixer.kind == FLYX_BLOCK_GDN) {
    const flyx_gdn_block& g = mixer.gdn;
    dims.hidden = g.hidden;
    dims.recurrent = true;
    dims.n_heads = 1;
    dims.n_kv = 1;
    dims.head_dim = g.dv;
    dims.gdn_nk = g.nk;
    dims.gdn_nv = g.nv;
    dims.gdn_dk = g.dk;
    dims.gdn_dv = g.dv;
    dims.gdn_conv = g.conv;
    dims.gdn_proj_bytes = sum({g.qkv, g.z, g.b, g.a, g.norm.w});
    dims.gdn_conv_bytes = sum({g.conv_w});
    dims.gdn_out_bytes = sum({g.out, g.out_norm.w});
    if (dims.gdn_proj_bytes < 0.0 || dims.gdn_conv_bytes < 0.0 || dims.gdn_out_bytes < 0.0) {
      out.valid = false;
      out.error = "layer " + std::to_string(in.layer_index) + " has unresolved GDN weights";
      return out;
    }
  } else if (mixer.kind == FLYX_BLOCK_ATTN) {
    const flyx_attn_block& a = mixer.attn;
    dims.hidden = a.hidden;
    dims.recurrent = false;
    dims.n_heads = a.n_heads;
    dims.n_kv = a.n_kv;
    dims.head_dim = a.head_dim;
    dims.sliding_window = a.window;
    dims.attn_gate = a.gate;
    dims.attn_qkv_bytes = sum({a.q, a.k, a.v});
    dims.attn_o_bytes = sum({a.o});
    if (dims.attn_qkv_bytes < 0.0 || dims.attn_o_bytes < 0.0) {
      out.valid = false;
      out.error = "layer " + std::to_string(in.layer_index) + " has unresolved ATTN weights";
      return out;
    }
  } else {
    out.valid = false;
    out.error = "layer " + std::to_string(in.layer_index) + " has unsupported mixer kind";
    return out;
  }
  if (ffn.kind == FLYX_BLOCK_MLP) {
    const flyx_mlp_block& f = ffn.mlp;
    dims.inter = f.inter;
    dims.n_experts = 0;
    dims.dense_ffn_bytes = sum({f.gate, f.up, f.down});
    if (dims.dense_ffn_bytes < 0.0) {
      out.valid = false;
      out.error = "layer " + std::to_string(in.layer_index) + " has unresolved MLP weights";
      return out;
    }
  } else {
    out.valid = false;
    out.error = "layer " + std::to_string(in.layer_index) + " has unsupported FFN kind";
    return out;
  }
  out = build_layer_work(in, dims);
  std::call_once(weight_storage_once_, [this] { classify_weight_storage(); });
  for (auto& stage : out.stages) {
    if (stage.stage_id == "ffn") {
      stage.dims.weight_storage_block = weight_storage_reps_[size_t(mlp_[size_t(in.layer_index)])].full;
    } else {
      const auto& reps = weight_storage_reps_[size_t(mixer_[size_t(in.layer_index)])];
      if (stage.stage_id == "attn_qkv" || stage.stage_id == "gdn_qkv") {
        stage.dims.weight_storage_block = reps.qkv;
      } else if (stage.stage_id == "attn_o" || stage.stage_id == "gdn_o") {
        stage.dims.weight_storage_block = reps.out;
      } else if (stage.stage_id == "attn_gpu") {
        stage.dims.weight_storage_block = reps.attn_gpu;
      } else if (stage.stage_id == "gdn_conv") {
        stage.dims.weight_storage_block = reps.gdn_conv;
      } else if (stage.stage_id == "gdn_recur") {
        stage.dims.weight_storage_block = reps.gdn_recur;
      } else if (stage.stage_id == "gdn_round") {
        stage.dims.weight_storage_block = reps.gdn_round;
      } else {
        stage.dims.weight_storage_block = reps.full;
      }
    }
  }
  return out;
}

interfaces::ModuleNode Qwen35::build_model_tree(bool force_q8) const {
  return common::build_decoder_tree(
      desc(), {.name = "qwen35", .mixers = mixer_, .ffns = mlp_, .pass = pass_layers(), .force_q8 = force_q8});
}

void Qwen35::ensure_model_tree() const {
  std::call_once(tree_once_, [this] { cached_tree_ = build_model_tree(/*force_q8=*/false); });
}

const interfaces::ModuleNode* Qwen35::model_tree() const {
  ensure_model_tree();
  return &cached_tree_;
}

interfaces::GeneratedManifest Qwen35::generate_tree_manifest(const interfaces::ManifestRequest& request,
                                                             const interfaces::ManifestGenOptions& opts,
                                                             const interfaces::TreePlacementSpec* placement) const {
  interfaces::ManifestGenOptions o = opts;
  o.drafter_context_before_head = true;
  if (o.force_q8_workspace) {
    std::call_once(tree_q8_once_, [this] { cached_tree_q8_ = build_model_tree(/*force_q8=*/true); });
    return common::generate_tree_manifest(cached_tree_q8_, request, o, placement, /*hooks=*/nullptr);
  }
  ensure_model_tree();
  return common::generate_tree_manifest(cached_tree_, request, o, placement, /*hooks=*/nullptr);
}

interfaces::ResourceManifest Qwen35::resource_manifest(const interfaces::ManifestRequest& request) const {
  return generate_tree_manifest(request).manifest;
}

}  // namespace

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err) {
  auto m = std::make_unique<Qwen35>(file);
  return m->build(file, o, err) ? std::move(m) : nullptr;
}

}  // namespace flyx::models::qwen35
