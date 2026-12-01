// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Direct reader for Hugging Face .safetensors main-model directories (single model.safetensors or sharded
// model.safetensors.index.json, BF16/F16/F32 and NVIDIA ModelOpt / compressed-tensors NVFP4).
//
// Produces the canonical .flyx schema in ModelFile::Contents so models/<arch> and backends consume it with zero
// architecture or backend changes. Most tensors are exposed as zero-copy mmap views; only Qwen3.5 attention query
// weights (and their NVFP4 scales) are row-reordered into owned host buffers to match FLYX_GATE_AFTER_Q, and
// compressed-tensors reciprocal global scales are inverted into 4-byte owned F32 buffers.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/interfaces/json_depth.h"
#include "core/modelfile/hf_tokenizer.h"
#include "core/modelfile/readers.h"
#include "core/modelfile/safetensors.h"
#include "core/os/path.h"

namespace flyx::modelfile {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

using os::from_path;
using os::to_path;

std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

bool get_pos_int(const json& obj, const char* key, int64_t* out, std::string* err, const std::string& ctx) {
  const auto it = obj.find(key);
  if (it == obj.end() || !it->is_number_integer())
    return *err = ctx + ": missing or non-integer config field '" + key + "'", false;
  const int64_t v = it->get<int64_t>();
  if (v <= 0) return *err = ctx + ": config field '" + key + "' must be positive", false;
  *out = v;
  return true;
}

bool get_pos_double(const json& obj, const char* key, double* out, std::string* err, const std::string& ctx) {
  const auto it = obj.find(key);
  if (it == obj.end() || !it->is_number())
    return *err = ctx + ": missing or non-numeric config field '" + key + "'", false;
  const double v = it->get<double>();
  if (!std::isfinite(v) || !(v > 0.0))
    return *err = ctx + ": config field '" + key + "' must be a positive finite number", false;
  *out = v;
  return true;
}

bool check_plain_rope(const json& tc, const json** out_rp, std::string* err, const std::string& ctx) {
  *out_rp = nullptr;
  for (const char* field : {"rope_parameters", "rope_scaling"}) {
    const auto it = tc.find(field);
    if (it == tc.end() || it->is_null()) continue;
    if (!it->is_object()) return *err = ctx + ": " + field + " must be null or a JSON object", false;
    std::string kind = "default";
    if (it->contains("rope_type") && (*it)["rope_type"].is_string())
      kind = (*it)["rope_type"].get<std::string>();
    else if (it->contains("type") && (*it)["type"].is_string())
      kind = (*it)["type"].get<std::string>();
    if (kind != "default") return *err = ctx + ": unsupported rope type '" + shown_name(kind) + "'", false;
    if (it->contains("factor") && !(*it)["factor"].is_null()) {
      if (!(*it)["factor"].is_number() || (*it)["factor"].get<double>() != 1.0)
        return *err = ctx + ": scaled rotary (factor " + (*it)["factor"].dump() + ") is not supported", false;
    }
    if (!*out_rp) *out_rp = &*it;
  }
  return true;
}

bool has_nonzero_scale(const json& tc, const char* key) {
  const auto it = tc.find(key);
  if (it == tc.end() || it->is_null()) return false;
  if (it->is_number() && it->get<double>() == 1.0) return false;
  return true;
}

enum class QuantKind { kNone, kModelOptNvfp4, kCompressedTensorsNvfp4 };

bool parse_quant_config(const fs::path& root, const std::string& dir, const json& hf_cfg, const json& tc,
                        const PathAllowFn& allow_path, QuantKind* out_kind, json* out_quant, std::string* err) {
  *out_kind = QuantKind::kNone;
  *out_quant = nullptr;
  json q;
  bool has_q = false;
  if (hf_cfg.contains("quantization_config") && !hf_cfg["quantization_config"].is_null()) {
    q = hf_cfg["quantization_config"];
    has_q = true;
  } else if (tc.contains("quantization_config") && !tc["quantization_config"].is_null()) {
    q = tc["quantization_config"];
    has_q = true;
  } else {
    const fs::path qpath = root / "hf_quant_config.json";
    const std::string qstr = from_path(qpath);
    if (allow_path && !allow_path(qstr))
      return *err = qstr + ": path is not allowed by remote path policy", false;
    std::error_code ec;
    if (fs::exists(qpath, ec)) {
      if (!verify_path_contained(root, qpath, dir + ": hf_quant_config.json", err)) return false;
      if (!fs::is_regular_file(qpath, ec))
        return *err = dir + ": hf_quant_config.json is not a regular file", false;
      json hqc;
      if (!read_bounded_json_file(qpath, dir + ": hf_quant_config.json", interfaces::kMaxConfigBytes, &hqc, err))
        return false;
      if (!hqc.is_object()) return *err = dir + ": hf_quant_config.json is not a JSON object", false;
      if (hqc.contains("quantization") && !hqc["quantization"].is_null()) {
        q = hqc["quantization"];
        has_q = true;
      }
    }
  }
  if (!has_q) return true;
  if (!q.is_object()) return *err = dir + ": quantization config must be a JSON object", false;

  const std::string method =
      q.contains("quant_method") && q["quant_method"].is_string() ? to_lower_ascii(q["quant_method"].get<std::string>()) : "";
  if (method == "compressed-tensors") {
    const std::string fmt = q.contains("format") && q["format"].is_string() ? q["format"].get<std::string>() : "";
    const auto cg_it = q.find("config_groups");
    if (fmt != "nvfp4-pack-quantized" || cg_it == q.end() || !cg_it->is_object() || cg_it->empty()) {
      return *err = dir + ": compressed-tensors format '" + shown_name(fmt) +
                    "' is not supported (only nvfp4-pack-quantized is supported)",
             false;
    }
    bool all_a4 = true;
    for (auto it = cg_it->begin(); it != cg_it->end(); ++it) {
      if (!it.value().is_object())
        return *err = dir + ": malformed compressed-tensors config_groups entry", false;
      const auto w_it = it.value().find("weights");
      if (w_it == it.value().end() || !w_it->is_object() || w_it->value("num_bits", 0) != 4 ||
          w_it->value("type", "") != "float" || w_it->value("group_size", 0) != 16) {
        return *err = dir + ": compressed-tensors weights must be 4-bit float with group_size 16", false;
      }
      const auto a_it = it.value().find("input_activations");
      if (a_it == it.value().end() || !a_it->is_object() || a_it->value("num_bits", 0) != 4) all_a4 = false;
    }
    *out_kind = QuantKind::kCompressedTensorsNvfp4;
    *out_quant = {{"format", "nvfp4"}, {"activations", all_a4 ? "nvfp4" : "bf16"}, {"producer", "compressed-tensors"}};
    return true;
  }

  const std::string algo =
      q.contains("quant_algo") && q["quant_algo"].is_string() ? to_lower_ascii(q["quant_algo"].get<std::string>()) : "";
  if (algo == "nvfp4") {
    std::string producer = "modelopt";
    if (q.contains("producer") && q["producer"].is_object() && q["producer"].contains("name") &&
        q["producer"]["name"].is_string()) {
      producer = q["producer"]["name"].get<std::string>();
    }
    *out_kind = QuantKind::kModelOptNvfp4;
    *out_quant = {{"format", "nvfp4"}, {"activations", "nvfp4"}, {"producer", producer}};
    return true;
  }

  const std::string label = !algo.empty() ? algo : !method.empty() ? method : q.value("format", "unknown");
  return *err = dir + ": quantization '" + shown_name(label) +
                "' is not supported (only NVFP4 from ModelOpt or compressed-tensors is supported)",
         false;
}

bool parse_layer_index(std::string_view s, size_t* next_pos, int* layer) {
  if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
  size_t i = 0;
  int val = 0;
  while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
    if (i >= 5) return false;
    val = val * 10 + (s[i] - '0');
    ++i;
  }
  if (i >= s.size() || s[i] != '.') return false;
  *layer = val;
  *next_pos = i + 1;
  return true;
}

bool map_layer_suffix(std::string_view rest, bool allow_gdn, std::string* out) {
  if (rest == "input_layernorm.weight") return *out = "in_norm", true;
  if (rest == "post_attention_layernorm.weight") return *out = "post_norm", true;
  if (rest == "self_attn.q_proj.weight") return *out = "attn.q", true;
  if (rest == "self_attn.k_proj.weight") return *out = "attn.k", true;
  if (rest == "self_attn.v_proj.weight") return *out = "attn.v", true;
  if (rest == "self_attn.o_proj.weight") return *out = "attn.o", true;
  if (rest == "self_attn.q_norm.weight") return *out = "attn.q_norm", true;
  if (rest == "self_attn.k_norm.weight") return *out = "attn.k_norm", true;
  if (rest == "mlp.gate_proj.weight") return *out = "mlp.gate", true;
  if (rest == "mlp.up_proj.weight") return *out = "mlp.up", true;
  if (rest == "mlp.down_proj.weight") return *out = "mlp.down", true;
  if (allow_gdn) {
    if (rest == "linear_attn.in_proj_qkv.weight") return *out = "gdn.qkv", true;
    if (rest == "linear_attn.in_proj_z.weight") return *out = "gdn.z", true;
    if (rest == "linear_attn.in_proj_b.weight") return *out = "gdn.b", true;
    if (rest == "linear_attn.in_proj_a.weight") return *out = "gdn.a", true;
    if (rest == "linear_attn.conv1d.weight") return *out = "gdn.conv", true;
    if (rest == "linear_attn.A_log") return *out = "gdn.A_log", true;
    if (rest == "linear_attn.dt_bias") return *out = "gdn.dt_bias", true;
    if (rest == "linear_attn.norm.weight") return *out = "gdn.norm", true;
    if (rest == "linear_attn.out_proj.weight") return *out = "gdn.out", true;
  }
  return false;
}

bool map_target_inner(std::string_view inner, bool allow_gdn, std::string* out) {
  if (inner == "embed_tokens.weight") return *out = "embed", true;
  if (inner == "norm.weight") return *out = "norm", true;
  constexpr std::string_view kLayers = "layers.";
  if (inner.starts_with(kLayers)) {
    const std::string_view after = inner.substr(kLayers.size());
    size_t pos = 0;
    int layer = 0;
    std::string suffix;
    if (parse_layer_index(after, &pos, &layer) && map_layer_suffix(after.substr(pos), allow_gdn, &suffix)) {
      *out = "L" + std::to_string(layer) + "." + suffix;
      return true;
    }
  }
  return false;
}

bool map_mtp_inner(std::string_view inner, std::string* out) {
  if (inner == "fc.weight") return *out = "fc", true;
  if (inner == "pre_fc_norm_embedding.weight") return *out = "norm_emb", true;
  if (inner == "pre_fc_norm_hidden.weight") return *out = "norm_hidden", true;
  if (inner == "norm.weight") return *out = "norm", true;
  constexpr std::string_view kLayers = "layers.";
  if (inner.starts_with(kLayers)) {
    const std::string_view after = inner.substr(kLayers.size());
    size_t pos = 0;
    int layer = 0;
    std::string suffix;
    if (parse_layer_index(after, &pos, &layer) && map_layer_suffix(after.substr(pos), /*allow_gdn=*/false, &suffix)) {
      *out = "L" + std::to_string(layer) + "." + suffix;
      return true;
    }
  }
  return false;
}

bool strip_target_prefix(std::string_view name, std::string_view* out) {
  for (std::string_view p : {"model.language_model.", "language_model.model.", "model."}) {
    if (name.starts_with(p)) {
      *out = name.substr(p.size());
      return true;
    }
  }
  return false;
}

bool is_quant_sidecar(std::string_view name, std::string_view* base_out, std::string_view* suffix_out) {
  for (std::string_view suf :
       {".weight_scale_2", ".weight_scale", ".input_scale", ".weight_global_scale", ".input_global_scale"}) {
    if (name.size() > suf.size() && name.ends_with(suf)) {
      *base_out = name.substr(0, name.size() - suf.size());
      *suffix_out = suf;
      return true;
    }
  }
  return false;
}

// Reorders Qwen3.5 attention q_proj rows from HF's [h0: q(d), gate(d) | h1: ...] (FLYX_GATE_PER_HEAD)
// to FLYX's [all q | all gates] (FLYX_GATE_AFTER_Q) for a 2D row-major tensor of shape [2*n_heads*head_dim, cols].
bool reorder_q_rows(const flyx_tensor_view& src, int64_t n_heads, int64_t head_dim, std::vector<uint8_t>* dst,
                    std::string* err, const std::string& label) {
  if (src.ndim != 2 || src.shape[0] != 2 * n_heads * head_dim || src.shape[1] <= 0) {
    return *err = label + ": unexpected attn.q shape for Qwen3.5 row reorder", false;
  }
  const uint64_t elem_bytes = plain_dtype_bytes(src.dtype);
  if (elem_bytes == 0) return *err = label + ": unsupported dtype for Qwen3.5 row reorder", false;
  const uint64_t row_bytes = static_cast<uint64_t>(src.shape[1]) * elem_bytes;
  const uint64_t head_bytes = static_cast<uint64_t>(head_dim) * row_bytes;
  const uint64_t total_bytes = static_cast<uint64_t>(src.shape[0]) * row_bytes;
  if (total_bytes != src.nbytes) return *err = label + ": attn.q byte size mismatch", false;

  dst->resize(static_cast<size_t>(total_bytes));
  const auto* in_bytes = static_cast<const uint8_t*>(src.data);
  const uint64_t half_bytes = static_cast<uint64_t>(n_heads) * head_bytes;
  for (int64_t h = 0; h < n_heads; ++h) {
    const uint64_t src_q = static_cast<uint64_t>(2 * h) * head_bytes;
    const uint64_t src_g = static_cast<uint64_t>(2 * h + 1) * head_bytes;
    const uint64_t dst_q = static_cast<uint64_t>(h) * head_bytes;
    const uint64_t dst_g = half_bytes + dst_q;
    std::memcpy(dst->data() + dst_q, in_bytes + src_q, static_cast<size_t>(head_bytes));
    std::memcpy(dst->data() + dst_g, in_bytes + src_g, static_cast<size_t>(head_bytes));
  }
  return true;
}

bool read_f32_scalar(const flyx_tensor_view& v, float* out, std::string* err, const std::string& label) {
  if (v.dtype != FLYX_DT_F32 || !(v.ndim == 0 || (v.ndim == 1 && v.shape[0] == 1)) || v.nbytes != 4)
    return *err = label + ": expected scalar or [1] F32 scale", false;
  float val = 0.0f;
  std::memcpy(&val, v.data, 4);
  if (!std::isfinite(val) || !(val > 0.0f))
    return *err = label + ": NVFP4 global scale must be positive and finite", false;
  *out = val;
  return true;
}

void push_tensor(ModelFile::Contents* out, std::string name, flyx_tensor_view view) {
  out->index[name] = out->tensors.size();
  out->names.push_back(std::move(name));
  out->tensors.push_back(view);
}

bool check_required_set(const std::string& dir, const char* kind, const std::set<std::string>& need,
                        const std::set<std::string>& seen, std::string* err) {
  std::vector<std::string> missing;
  for (const std::string& k : need) {
    if (!seen.count(k)) {
      missing.push_back(k);
      if (missing.size() >= 6) break;
    }
  }
  if (!missing.empty()) {
    std::string list;
    for (size_t i = 0; i < missing.size(); ++i) list += (i ? ", " : "") + missing[i];
    return *err = dir + ": missing " + kind + " tensor(s): " + list, false;
  }
  return true;
}

}  // namespace

bool is_hf_dir(const std::string& path, const PathAllowFn& allow_path) {
  const fs::path root = to_path(path);
  const fs::path cfg = root / "config.json";
  if (allow_path && (!allow_path(path) || !allow_path(from_path(cfg)))) return false;
  std::error_code ec;
  return fs::is_directory(root, ec) && fs::is_regular_file(cfg, ec);
}

bool read_hf_dir(const std::string& dir, std::vector<std::unique_ptr<os::MappedFile>>* maps, ModelFile::Contents* out,
                 std::string* err, bool need_tokenizer, const PathAllowFn& allow_path) {
  const fs::path root = to_path(dir);
  const fs::path cfg_path = root / "config.json";
  if (allow_path && !allow_path(dir))
    return *err = dir + ": path is not allowed by remote path policy", false;
  if (allow_path && !allow_path(from_path(cfg_path)))
    return *err = from_path(cfg_path) + ": path is not allowed by remote path policy", false;
  if (!verify_path_contained(root, cfg_path, dir + ": config.json", err)) return false;

  json hf_cfg;
  if (!read_bounded_json_file(cfg_path, dir + ": config.json", interfaces::kMaxConfigBytes, &hf_cfg, err)) return false;
  if (!hf_cfg.is_object()) return *err = dir + ": config.json is not a JSON object", false;

  const json& tc = (hf_cfg.contains("text_config") && hf_cfg["text_config"].is_object()) ? hf_cfg["text_config"] : hf_cfg;
  std::string model_type;
  if (tc.contains("model_type") && tc["model_type"].is_string())
    model_type = tc["model_type"].get<std::string>();
  else if (hf_cfg.contains("model_type") && hf_cfg["model_type"].is_string())
    model_type = hf_cfg["model_type"].get<std::string>();
  const std::string mt_low = to_lower_ascii(model_type);

  const bool has_experts =
      (tc.contains("num_experts") && tc["num_experts"].is_number_integer() && tc["num_experts"].get<int64_t>() > 0) ||
      (tc.contains("num_local_experts") && tc["num_local_experts"].is_number_integer() &&
       tc["num_local_experts"].get<int64_t>() > 0);
  if (has_experts || mt_low.find("moe") != std::string::npos) {
    return *err = dir + ": model_type '" + shown_name(model_type) +
                  "' (MoE) is not supported for direct Hugging Face safetensors loading; convert to GGUF",
           false;
  }
  if (mt_low == "qwen4" || mt_low == "qwen4exp" || mt_low == "qwen4_exp" || mt_low == "qwen4_dense" ||
      mt_low == "qwen4dense" || mt_low == "inkling2" || mt_low == "inkling2_loop") {
    return *err = dir + ": model_type '" + shown_name(model_type) +
                  "' requires GGUF format (direct Hugging Face safetensors loading supports llama, minicpm5, "
                  "bias-free qwen2, qwen3, and dense qwen3_5)",
           false;
  }

  std::string arch;
  bool qk_norm = false;
  bool reorder_q = false;
  if (mt_low == "llama" || mt_low == "minicpm5" || mt_low == "qwen2") {
    arch = "llama";
    qk_norm = false;
    reorder_q = false;
  } else if (mt_low == "qwen3") {
    arch = "qwen3";
    qk_norm = true;
    reorder_q = false;
  } else if (mt_low.starts_with("qwen3_5") || mt_low.starts_with("qwen3_next")) {
    arch = "qwen35";
    qk_norm = true;
    reorder_q = true;
  } else {
    return *err = dir + ": unsupported model_type '" + shown_name(model_type) +
                  "' (supported: llama, minicpm5, bias-free qwen2, qwen3, dense qwen3_5)",
           false;
  }

  const json* rp = nullptr;
  if (!check_plain_rope(tc, &rp, err, dir)) return false;

  int64_t hidden = 0, layers = 0, vocab = 0, inter = 0, n_heads = 0, n_kv = 0, head_dim = 0;
  double eps = 0.0;
  if (!get_pos_int(tc, "hidden_size", &hidden, err, dir)) return false;
  if (!get_pos_int(tc, "num_hidden_layers", &layers, err, dir)) return false;
  if (!get_pos_int(tc, "vocab_size", &vocab, err, dir)) return false;
  if (!get_pos_int(tc, "intermediate_size", &inter, err, dir)) return false;
  if (!get_pos_int(tc, "num_attention_heads", &n_heads, err, dir)) return false;
  if (tc.contains("num_key_value_heads") && !tc["num_key_value_heads"].is_null()) {
    if (!get_pos_int(tc, "num_key_value_heads", &n_kv, err, dir)) return false;
  } else {
    n_kv = n_heads;
  }
  if (tc.contains("head_dim") && !tc["head_dim"].is_null()) {
    if (!get_pos_int(tc, "head_dim", &head_dim, err, dir)) return false;
  } else {
    if (hidden % n_heads != 0)
      return *err = dir + ": hidden_size is not divisible by num_attention_heads", false;
    head_dim = hidden / n_heads;
  }
  if (!get_pos_double(tc, "rms_norm_eps", &eps, err, dir)) return false;

  double rope_theta = 10000.0;
  if (rp && rp->contains("rope_theta") && !(*rp)["rope_theta"].is_null()) {
    if (!get_pos_double(*rp, "rope_theta", &rope_theta, err, dir)) return false;
  } else if (tc.contains("rope_theta") && !tc["rope_theta"].is_null()) {
    if (!get_pos_double(tc, "rope_theta", &rope_theta, err, dir)) return false;
  }

  if (tc.contains("attention_bias") && tc["attention_bias"].is_boolean() && tc["attention_bias"].get<bool>())
    return *err = dir + ": attention bias is not supported", false;
  if (tc.contains("mlp_bias") && tc["mlp_bias"].is_boolean() && tc["mlp_bias"].get<bool>())
    return *err = dir + ": MLP bias is not supported", false;
  if (tc.contains("use_sliding_window") && tc["use_sliding_window"].is_boolean() &&
      tc["use_sliding_window"].get<bool>())
    return *err = dir + ": sliding-window attention is not supported", false;
  const std::string act =
      tc.contains("hidden_act") && tc["hidden_act"].is_string() ? tc["hidden_act"].get<std::string>() : "silu";
  if (act != "silu") return *err = dir + ": activation '" + shown_name(act) + "' is not supported (silu)", false;

  const bool is_qwen35 = arch == "qwen35";
  bool tie_embed = is_qwen35;
  if (tc.contains("tie_word_embeddings") && tc["tie_word_embeddings"].is_boolean())
    tie_embed = tc["tie_word_embeddings"].get<bool>();
  else if (hf_cfg.contains("tie_word_embeddings") && hf_cfg["tie_word_embeddings"].is_boolean())
    tie_embed = hf_cfg["tie_word_embeddings"].get<bool>();

  int64_t max_pos = is_qwen35 ? 262144 : 40960;
  if (tc.contains("max_position_embeddings") && tc["max_position_embeddings"].is_number_integer() &&
      tc["max_position_embeddings"].get<int64_t>() > 0) {
    max_pos = tc["max_position_embeddings"].get<int64_t>();
  }

  json cfg = {{"hidden", hidden},
              {"layers", layers},
              {"vocab", vocab},
              {"inter", inter},
              {"n_heads", n_heads},
              {"n_kv", n_kv},
              {"head_dim", head_dim},
              {"rope_theta", rope_theta},
              {"eps", eps},
              {"tie_embed", tie_embed},
              {"max_pos", max_pos}};
  std::vector<std::string> layer_types;
  layer_types.reserve(static_cast<size_t>(layers));

  if (!is_qwen35) {
    static constexpr const char* kScales[] = {"scale_emb",           "scale_depth",         "dim_model_base",
                                              "embedding_multiplier", "residual_multiplier", "logits_scaling",
                                              "attention_multiplier"};
    for (const char* k : kScales) {
      if (has_nonzero_scale(tc, k))
        return *err = dir + ": scaled embeddings, residuals or logits are not supported (" + k + ")", false;
    }
    layer_types.assign(static_cast<size_t>(layers), "attn");
    cfg["layer_types"] = layer_types;
    cfg["rot_dim"] = head_dim;
  } else {
    if (tc.contains("attn_output_gate") && tc["attn_output_gate"].is_boolean() && !tc["attn_output_gate"].get<bool>())
      return *err = dir + ": models without the attention output gate are not supported", false;
    int64_t lin_nk = 0, lin_nv = 0, lin_dk = 0, lin_dv = 0, conv_k = 0;
    if (!get_pos_int(tc, "linear_num_key_heads", &lin_nk, err, dir)) return false;
    if (!get_pos_int(tc, "linear_num_value_heads", &lin_nv, err, dir)) return false;
    if (!get_pos_int(tc, "linear_key_head_dim", &lin_dk, err, dir)) return false;
    if (!get_pos_int(tc, "linear_value_head_dim", &lin_dv, err, dir)) return false;
    if (!get_pos_int(tc, "linear_conv_kernel_dim", &conv_k, err, dir)) return false;

    double prf = 1.0;
    if (rp && rp->contains("partial_rotary_factor") && !(*rp)["partial_rotary_factor"].is_null()) {
      if (!get_pos_double(*rp, "partial_rotary_factor", &prf, err, dir)) return false;
    } else if (tc.contains("partial_rotary_factor") && !tc["partial_rotary_factor"].is_null()) {
      if (!get_pos_double(tc, "partial_rotary_factor", &prf, err, dir)) return false;
    }
    const int64_t rot_dim = static_cast<int64_t>(static_cast<double>(head_dim) * prf);
    if (rot_dim <= 0 || rot_dim > head_dim || rot_dim % 2 != 0)
      return *err = dir + ": invalid partial rotary dimension", false;

    if (tc.contains("layer_types") && tc["layer_types"].is_array() && !tc["layer_types"].empty()) {
      const json& lt = tc["layer_types"];
      if (static_cast<int64_t>(lt.size()) != layers)
        return *err = dir + ": layer_types length does not match num_hidden_layers", false;
      for (const json& item : lt) {
        if (!item.is_string()) return *err = dir + ": non-string entry in layer_types", false;
        const std::string& t = item.get_ref<const std::string&>();
        if (t == "full_attention") layer_types.push_back("attn");
        else if (t == "linear_attention") layer_types.push_back("gdn");
        else return *err = dir + ": unsupported layer_types entry '" + shown_name(t) + "'", false;
      }
    } else {
      int64_t interval = 4;
      if (tc.contains("full_attention_interval") && !tc["full_attention_interval"].is_null()) {
        if (!get_pos_int(tc, "full_attention_interval", &interval, err, dir)) return false;
      }
      for (int64_t i = 0; i < layers; ++i)
        layer_types.push_back((i + 1) % interval == 0 ? "attn" : "gdn");
    }

    cfg["layer_types"] = layer_types;
    cfg["rot_dim"] = rot_dim;
    cfg["lin_nk"] = lin_nk;
    cfg["lin_nv"] = lin_nv;
    cfg["lin_dk"] = lin_dk;
    cfg["lin_dv"] = lin_dv;
    cfg["conv_k"] = conv_k;

    const json* mrope_it = nullptr;
    if (rp && rp->contains("mrope_section") && (*rp)["mrope_section"].is_array()) mrope_it = &(*rp)["mrope_section"];
    else if (tc.contains("mrope_section") && tc["mrope_section"].is_array()) mrope_it = &tc["mrope_section"];
    if (mrope_it && mrope_it->size() >= 3 && (*mrope_it)[0].is_number_integer() && (*mrope_it)[1].is_number_integer() &&
        (*mrope_it)[2].is_number_integer()) {
      const int64_t s0 = (*mrope_it)[0].get<int64_t>();
      const int64_t s1 = (*mrope_it)[1].get<int64_t>();
      const int64_t s2 = (*mrope_it)[2].get<int64_t>();
      if (s0 > 0 && s1 > 0 && s2 > 0 && s0 + s1 + s2 == rot_dim / 2) cfg["mrope_section"] = {s0, s1, s2};
    }
  }

  QuantKind quant_kind = QuantKind::kNone;
  json quant_meta = nullptr;
  if (!parse_quant_config(root, dir, hf_cfg, tc, allow_path, &quant_kind, &quant_meta, err)) return false;

  // Discover and safely map safetensors shards (index.json -> model.safetensors -> *.safetensors).
  maps->clear();
  std::vector<std::string> raw_order;
  std::unordered_map<std::string, flyx_tensor_view> raw_tensors;
  std::unordered_map<std::string, std::string> raw_shard;

  const fs::path index_path = root / "model.safetensors.index.json";
  const fs::path single_path = root / "model.safetensors";
  if (allow_path && !allow_path(from_path(index_path)))
    return *err = from_path(index_path) + ": path is not allowed by remote path policy", false;

  std::error_code ec;
  if (fs::exists(index_path, ec)) {
    if (!verify_path_contained(root, index_path, dir + ": model.safetensors.index.json", err)) return false;
    if (!fs::is_regular_file(index_path, ec))
      return *err = dir + ": model.safetensors.index.json is not a regular file", false;
    json idx;
    if (!read_bounded_json_file(index_path, dir + ": model.safetensors.index.json", interfaces::kMaxConfigBytes, &idx,
                                err)) {
      return false;
    }
    if (!idx.is_object() || !idx.contains("weight_map") || !idx["weight_map"].is_object() ||
        idx["weight_map"].empty()) {
      return *err = dir + ": model.safetensors.index.json missing non-empty weight_map", false;
    }
    const json& wm = idx["weight_map"];
    std::vector<std::string> shard_rel_names;
    std::unordered_set<std::string> seen_rel;
    std::unordered_map<std::string, std::string> expected_shard;
    expected_shard.reserve(wm.size() * 2);
    for (auto it = wm.begin(); it != wm.end(); ++it) {
      if (!it.value().is_string())
        return *err = dir + ": model.safetensors.index.json: non-string shard path for " + shown_name(it.key()), false;
      const std::string& rel = it.value().get_ref<const std::string&>();
      expected_shard.emplace(it.key(), rel);
      if (seen_rel.insert(rel).second) shard_rel_names.push_back(rel);
    }
    for (const std::string& rel : shard_rel_names) {
      fs::path shard_path;
      if (!resolve_safe_dir_file(root, dir, rel, allow_path, &shard_path, err)) return false;
      auto map = std::make_unique<os::MappedFile>();
      const std::string shard_str = from_path(shard_path);
      if (!map->open(shard_str, err)) return false;
      std::vector<SafetensorsEntry> entries;
      if (!read_safetensors_shard(*map, shard_str, &entries, err, /*reject_overlap=*/true)) return false;
      for (auto& e : entries) {
        if (!raw_tensors.emplace(e.name, e.view).second)
          return *err = dir + ": duplicate tensor " + shown_name(e.name) + " across shards", false;
        raw_shard.emplace(e.name, rel);
        raw_order.push_back(std::move(e.name));
      }
      maps->push_back(std::move(map));
    }
    for (const auto& [tname, want_rel] : expected_shard) {
      const auto it = raw_shard.find(tname);
      if (it == raw_shard.end()) {
        return *err = dir + ": tensor " + shown_name(tname) + " listed in weight_map is missing from shard " +
                      shown_name(want_rel),
               false;
      }
      if (it->second != want_rel) {
        return *err = dir + ": tensor " + shown_name(tname) + " found in shard " + shown_name(it->second) +
                      ", weight_map says " + shown_name(want_rel),
               false;
      }
    }
  } else {
    std::vector<fs::path> shard_paths;
    if (allow_path && !allow_path(from_path(single_path)))
      return *err = from_path(single_path) + ": path is not allowed by remote path policy", false;
    if (fs::is_regular_file(single_path, ec)) {
      shard_paths.push_back(single_path);
    } else {
      for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().extension() == ".safetensors") shard_paths.push_back(it->path());
      }
      std::sort(shard_paths.begin(), shard_paths.end());
    }
    if (shard_paths.empty()) {
      for (const char* pkl : {"pytorch_model.bin", "pytorch_model.bin.index.json"}) {
        const fs::path pp = root / pkl;
        if ((!allow_path || allow_path(from_path(pp))) && fs::is_regular_file(pp, ec)) {
          return *err = dir + ": PyTorch pickle checkpoints (" + pkl +
                        ") are not supported; provide .safetensors weights",
                 false;
        }
      }
      return *err = dir + ": no *.safetensors weights found beside config.json", false;
    }
    for (const fs::path& sp : shard_paths) {
      const std::string sp_str = from_path(sp);
      if (allow_path && !allow_path(sp_str))
        return *err = sp_str + ": path is not allowed by remote path policy", false;
      if (!verify_path_contained(root, sp, sp_str, err)) return false;
      auto map = std::make_unique<os::MappedFile>();
      if (!map->open(sp_str, err)) return false;
      std::vector<SafetensorsEntry> entries;
      if (!read_safetensors_shard(*map, sp_str, &entries, err, /*reject_overlap=*/true)) return false;
      for (auto& e : entries) {
        if (!raw_tensors.emplace(e.name, e.view).second)
          return *err = dir + ": duplicate tensor " + shown_name(e.name) + " across shards", false;
        raw_order.push_back(std::move(e.name));
      }
      maps->push_back(std::move(map));
    }
  }

  *out = {};

  // Track all quantization sidecars so none are silently orphaned or ignored.
  std::unordered_set<std::string> all_sidecars;
  std::unordered_set<std::string> consumed_sidecars;
  bool saw_modelopt_scale2 = false;
  bool saw_ct_global_scale = false;
  for (const std::string& name : raw_order) {
    if (name.starts_with("model.visual.") || name.starts_with("visual.")) continue;
    std::string_view base, suf;
    if (is_quant_sidecar(name, &base, &suf)) {
      all_sidecars.insert(name);
      if (suf == ".weight_scale_2") saw_modelopt_scale2 = true;
      if (suf == ".weight_global_scale") saw_ct_global_scale = true;
    }
  }

  // Allow inferring ModelOpt NVFP4 directly from clean *.weight + *.weight_scale + *.weight_scale_2 triplets
  // when neither config.json nor hf_quant_config.json specifies a quantization_config.
  if (quant_kind == QuantKind::kNone && !all_sidecars.empty()) {
    if (saw_modelopt_scale2 && !saw_ct_global_scale) {
      quant_kind = QuantKind::kModelOptNvfp4;
      quant_meta = {{"format", "nvfp4"}, {"activations", "nvfp4"}, {"producer", "modelopt"}};
    } else {
      return *err = dir + ": quantization scale tensors found without a supported NVFP4 quantization config", false;
    }
  }

  std::set<std::string> seen_target;
  std::set<std::string> seen_mtp;

  auto emit_tensor = [&](const std::string& raw_name, const std::string& full_canon, bool is_mtp) -> bool {
    const flyx_tensor_view& raw_v = raw_tensors.at(raw_name);
    constexpr std::string_view kPacked = ".weight_packed";
    constexpr std::string_view kWeight = ".weight";
    const bool packed = raw_name.ends_with(kPacked);
    std::string base;
    if (packed) base = raw_name.substr(0, raw_name.size() - kPacked.size());
    else if (raw_name.ends_with(kWeight)) base = raw_name.substr(0, raw_name.size() - kWeight.size());

    const auto scale_it = base.empty() ? raw_tensors.end() : raw_tensors.find(base + ".weight_scale");
    const bool has_scale = scale_it != raw_tensors.end();
    const bool quantized = packed || has_scale;

    if (quantized) {
      if (quant_kind == QuantKind::kNone) {
        return *err = dir + ": " + shown_name(raw_name) + ": quantized weight without NVFP4 quantization config", false;
      }
      if (raw_v.dtype != FLYX_DT_U8) {
        return *err = dir + ": " + shown_name(raw_name) +
                      ": unsupported quantized weight dtype (only NVFP4 U8 is supported)",
               false;
      }
      if (!has_scale) {
        return *err = dir + ": " + shown_name(raw_name) + ": NVFP4 weight missing " + shown_name(base + ".weight_scale"),
               false;
      }
      if (raw_v.ndim != 2 || raw_v.shape[0] <= 0 || raw_v.shape[1] <= 0 || raw_v.shape[1] % 8 != 0) {
        return *err = dir + ": " + shown_name(raw_name) +
                      ": NVFP4 packed weight must be 2D [N, K/2] with K divisible by 16",
               false;
      }
      const flyx_tensor_view& sc_v = scale_it->second;
      if (sc_v.dtype != FLYX_DT_F8E4M3 || sc_v.ndim != 2 || sc_v.shape[0] != raw_v.shape[0] ||
          sc_v.shape[1] * 8 != raw_v.shape[1]) {
        return *err = dir + ": " + shown_name(raw_name) + ": NVFP4 weight_scale must be F8_E4M3 [N, K/16]", false;
      }
      consumed_sidecars.insert(base + ".weight_scale");

      flyx_tensor_view s2_view{};
      s2_view.dtype = FLYX_DT_F32;
      s2_view.ndim = 1;
      s2_view.shape[0] = 1;
      s2_view.nbytes = 4;

      if (packed) {
        const std::string gs_name = base + ".weight_global_scale";
        const auto gs_it = raw_tensors.find(gs_name);
        if (gs_it == raw_tensors.end())
          return *err = dir + ": " + shown_name(raw_name) + ": missing " + shown_name(gs_name), false;
        float gs = 0.0f;
        if (!read_f32_scalar(gs_it->second, &gs, err, dir + ": " + shown_name(gs_name))) return false;
        const float s2 = static_cast<float>(1.0 / static_cast<double>(gs));
        if (!std::isfinite(s2) || !(s2 > 0.0f))
          return *err = dir + ": " + shown_name(gs_name) + ": reciprocal scale is not positive finite", false;
        auto& buf = out->owned[full_canon + ".scale2"];
        buf.resize(4);
        std::memcpy(buf.data(), &s2, 4);
        s2_view.data = buf.data();
        consumed_sidecars.insert(gs_name);
        if (raw_tensors.count(base + ".input_global_scale")) consumed_sidecars.insert(base + ".input_global_scale");
      } else {
        const std::string s2_name = base + ".weight_scale_2";
        const auto s2_it = raw_tensors.find(s2_name);
        if (s2_it == raw_tensors.end())
          return *err = dir + ": " + shown_name(raw_name) + ": missing " + shown_name(s2_name), false;
        float s2 = 0.0f;
        if (!read_f32_scalar(s2_it->second, &s2, err, dir + ": " + shown_name(s2_name))) return false;
        s2_view = s2_it->second;
        s2_view.ndim = 1;
        s2_view.shape[0] = 1;
        s2_view.shape[1] = 0;
        s2_view.shape[2] = 0;
        s2_view.shape[3] = 0;
        consumed_sidecars.insert(s2_name);
        if (raw_tensors.count(base + ".input_scale")) consumed_sidecars.insert(base + ".input_scale");
      }

      flyx_tensor_view w_out = raw_v;
      flyx_tensor_view sc_out = sc_v;
      const bool do_reorder = (reorder_q || is_mtp) && full_canon.ends_with("attn.q");
      if (do_reorder) {
        auto& w_buf = out->owned[full_canon];
        if (!reorder_q_rows(raw_v, n_heads, head_dim, &w_buf, err, dir + ": " + shown_name(raw_name))) return false;
        w_out.data = w_buf.data();
        w_out.file = nullptr;
        w_out.file_offset = 0;
        w_out.read_at = nullptr;

        auto& sc_buf = out->owned[full_canon + ".scale"];
        if (!reorder_q_rows(sc_v, n_heads, head_dim, &sc_buf, err, dir + ": " + shown_name(base + ".weight_scale")))
          return false;
        sc_out.data = sc_buf.data();
        sc_out.file = nullptr;
        sc_out.file_offset = 0;
        sc_out.read_at = nullptr;
      }

      w_out.dtype = FLYX_DT_NVFP4;
      w_out.shape[1] = raw_v.shape[1] * 2;  // logical K from packed K/2
      push_tensor(out, full_canon, w_out);
      push_tensor(out, full_canon + ".scale", sc_out);
      push_tensor(out, full_canon + ".scale2", s2_view);
      return true;
    }

    // Unquantized tensor (BF16 / F16 / F32).
    if (raw_v.dtype != FLYX_DT_BF16 && raw_v.dtype != FLYX_DT_F16 && raw_v.dtype != FLYX_DT_F32) {
      return *err = dir + ": " + shown_name(raw_name) + ": unsupported tensor dtype (expected BF16, F16, F32, or NVFP4)",
             false;
    }
    flyx_tensor_view v_out = raw_v;
    if (full_canon.ends_with("gdn.conv")) {
      if (v_out.ndim == 3 && v_out.shape[1] == 1) {
        v_out.ndim = 2;
        v_out.shape[1] = v_out.shape[2];
        v_out.shape[2] = 0;
      } else if (v_out.ndim != 2) {
        return *err = dir + ": " + shown_name(raw_name) + ": expected conv1d weight shape [C, 1, K] or [C, K]", false;
      }
    }
    const bool do_reorder = (reorder_q || is_mtp) && full_canon.ends_with("attn.q");
    if (do_reorder) {
      auto& w_buf = out->owned[full_canon];
      if (!reorder_q_rows(raw_v, n_heads, head_dim, &w_buf, err, dir + ": " + shown_name(raw_name))) return false;
      v_out.data = w_buf.data();
      v_out.file = nullptr;
      v_out.file_offset = 0;
      v_out.read_at = nullptr;
    }
    push_tensor(out, full_canon, v_out);
    return true;
  };

  for (const std::string& raw_name : raw_order) {
    if (raw_name.starts_with("model.visual.") || raw_name.starts_with("visual.")) continue;
    std::string_view sb, ss;
    if (is_quant_sidecar(raw_name, &sb, &ss)) continue;

    constexpr std::string_view kPacked = ".weight_packed";
    const std::string mapped =
        raw_name.ends_with(kPacked) ? raw_name.substr(0, raw_name.size() - kPacked.size()) + ".weight" : raw_name;

    if (is_qwen35 && (mapped.starts_with("mtp.") || mapped.starts_with("model.mtp."))) {
      const std::string_view inner =
          mapped.starts_with("model.mtp.") ? std::string_view(mapped).substr(10) : std::string_view(mapped).substr(4);
      std::string canon;
      if (!map_mtp_inner(inner, &canon))
        return *err = dir + ": unknown MTP tensor " + shown_name(raw_name), false;
      if (!seen_mtp.insert(canon).second)
        return *err = dir + ": duplicate mapped MTP tensor " + canon, false;
      if (!emit_tensor(raw_name, "mtp." + canon, /*is_mtp=*/true)) return false;
      continue;
    }

    if (mapped == "lm_head.weight") {
      if (tie_embed) {
        // Consume optional sidecars on an unused tied lm_head if present.
        const std::string base = "lm_head";
        for (const char* s : {".weight_scale", ".weight_scale_2", ".input_scale", ".weight_global_scale",
                              ".input_global_scale"}) {
          if (all_sidecars.count(base + s)) consumed_sidecars.insert(base + s);
        }
        continue;
      }
      if (!seen_target.insert("lm_head").second)
        return *err = dir + ": duplicate mapped tensor lm_head", false;
      if (!emit_tensor(raw_name, "target.lm_head", /*is_mtp=*/false)) return false;
      continue;
    }

    std::string_view inner;
    if (strip_target_prefix(mapped, &inner)) {
      if (inner.ends_with(".bias")) {
        if (inner.find("self_attn.") != std::string_view::npos)
          return *err = dir + ": " + shown_name(raw_name) + ": attention bias is not supported", false;
        if (inner.find("mlp.") != std::string_view::npos)
          return *err = dir + ": " + shown_name(raw_name) + ": MLP bias is not supported", false;
      }
      std::string canon;
      if (map_target_inner(inner, /*allow_gdn=*/is_qwen35, &canon)) {
        if (!seen_target.insert(canon).second)
          return *err = dir + ": duplicate mapped target tensor " + canon, false;
        if (!emit_tensor(raw_name, "target." + canon, /*is_mtp=*/false)) return false;
        continue;
      }
    }
    return *err = dir + ": unknown tensor " + shown_name(raw_name), false;
  }

  for (const std::string& sidecar : all_sidecars) {
    if (!consumed_sidecars.count(sidecar)) {
      return *err = dir + ": orphaned quantization tensor " + shown_name(sidecar) + " without a paired NVFP4 weight",
             false;
    }
  }

  // Validate required target tensors (and forbid q/k norms on models without them).
  static constexpr const char* kAttnKeys[] = {"in_norm",  "post_norm", "attn.q",     "attn.k",
                                              "attn.v",   "attn.o",    "attn.q_norm", "attn.k_norm",
                                              "mlp.gate", "mlp.up",    "mlp.down"};
  static constexpr const char* kGdnKeys[] = {"in_norm",   "post_norm", "gdn.qkv", "gdn.z",   "gdn.b",
                                             "gdn.a",     "gdn.conv",  "gdn.A_log", "gdn.dt_bias", "gdn.norm",
                                             "gdn.out",   "mlp.gate",  "mlp.up",  "mlp.down"};
  std::set<std::string> need_target = {"embed", "norm"};
  if (!tie_embed) need_target.insert("lm_head");
  for (int64_t i = 0; i < layers; ++i) {
    const std::string lp = "L" + std::to_string(i) + ".";
    if (layer_types[static_cast<size_t>(i)] == "attn") {
      for (const char* k : kAttnKeys) {
        if (!qk_norm && (std::string_view(k) == "attn.q_norm" || std::string_view(k) == "attn.k_norm")) continue;
        need_target.insert(lp + k);
      }
    } else {
      for (const char* k : kGdnKeys) need_target.insert(lp + k);
    }
  }
  if (!check_required_set(dir, "target", need_target, seen_target, err)) return false;
  for (const std::string& k : seen_target) {
    if (!need_target.count(k)) {
      if (!qk_norm && (k.ends_with("q_norm") || k.ends_with("k_norm")))
        return *err = dir + ": q/k norm tensor '" + k + "' in a model without q/k norms", false;
      return *err = dir + ": unexpected target tensor '" + k + "' for configured layers", false;
    }
  }

  json mtp_meta = nullptr;
  if (!seen_mtp.empty()) {
    int64_t n_mtp = 1;
    if (tc.contains("mtp_num_hidden_layers") && tc["mtp_num_hidden_layers"].is_number_integer()) {
      n_mtp = tc["mtp_num_hidden_layers"].get<int64_t>();
      if (n_mtp <= 0) return *err = dir + ": mtp_num_hidden_layers must be positive", false;
    }
    std::set<std::string> need_mtp = {"fc", "norm_emb", "norm_hidden", "norm"};
    for (int64_t j = 0; j < n_mtp; ++j) {
      const std::string lp = "L" + std::to_string(j) + ".";
      for (const char* k : kAttnKeys) need_mtp.insert(lp + k);
    }
    if (!check_required_set(dir, "MTP", need_mtp, seen_mtp, err)) return false;
    for (const std::string& k : seen_mtp) {
      if (!need_mtp.count(k))
        return *err = dir + ": unexpected MTP tensor '" + k + "' for configured MTP layers", false;
    }
    mtp_meta = {{"layers", n_mtp}};
  }

  // Finalize tensor name pointers after all pushes have completed.
  for (size_t i = 0; i < out->tensors.size(); ++i) out->tensors[i].name = out->names[i].c_str();

  const std::string dir_name = from_path(root.filename().empty() ? root.parent_path().filename() : root.filename());
  out->arch = arch;
  out->header = {{"arch", arch},
                 {"config", std::move(cfg)},
                 {"draft", nullptr},
                 {"mtp", std::move(mtp_meta)},
                 {"dv", nullptr},
                 {"lora", nullptr},
                 {"quant", std::move(quant_meta)},
                 {"source", {{"format", "safetensors"}, {"model", dir_name}, {"shards", static_cast<int>(maps->size())}}}};
  out->directory_config = std::move(hf_cfg);

  if (need_tokenizer) {
    if (!read_hf_tokenizer(root, dir, tc, out, err, allow_path)) return false;
  }

  return true;
}

}  // namespace flyx::modelfile
