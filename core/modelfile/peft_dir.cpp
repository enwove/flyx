// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A LoRA adapter as Hugging Face PEFT saves it: adapter_config.json and adapter_model.safetensors in a directory.
// Read as a companion of the model it adapts (ModelFile::add): a "lora" description (rank, scale, optional per-module
// rank/scale overrides from rank_pattern / alpha_pattern, the linears it sits beside) and its tensors under the names
// a .flyx file gives a target's own adapters (target.L{l}.{attn,mlp,gdn,rel,moe}.<linear>.lora_{a,b},
// target.head.lora_{a,b}; python/convert/flyx_convert/lora.py), their bytes read in place in the file's own dtype
// (F32, BF16 or F16) and in the Hugging Face model's row order ("layout": "hf"): models/<arch> knows how its weights'
// rows sit against those, and which linears it runs one beside.
//
// Only what the engine can run as y = W x + scale b (a x) is read: plain LoRA on the linears of the decoder layers and
// on the head, and on a sparse MoE's routed experts as Tinker packs an adapter it trains (moe.gate / moe.up: one
// lora_A the experts share, a lora_B each; moe.down: a lora_A each, one lora_B they share), with optional per-module
// rank_pattern and alpha_pattern matching Hugging Face PEFT's first-match get_pattern_key order.  Anything else in the
// file (DoRA magnitudes, embedding adapters, modules saved whole, a vision tower's adapters) is refused by name, never
// left out: a model without it would decode another model.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/interfaces/json_depth.h"
#include "core/modelfile/module_pattern.h"
#include "core/modelfile/readers.h"
#include "core/os/path.h"

namespace flyx::modelfile {

namespace fs = std::filesystem;
using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

namespace {

using os::from_path;
using os::to_path;

constexpr const char* kConfig = "adapter_config.json";
constexpr const char* kWeights = "adapter_model.safetensors";
constexpr size_t kMaxPatternEntries = 16384;
constexpr size_t kMaxPatternKeyBytes = 256;
constexpr int kMaxRank = 4096;

// A string of a file as an error message or a listing shows it: at most its first 117 bytes and "...", cut between
// two UTF-8 characters (JSON's strings are UTF-8: a character cut in two would not dump).
std::string shown(const std::string& s) {
  if (s.size() <= 120) return s;
  size_t n = 117;
  while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
  return s.substr(0, n) + "...";
}

int lora_dtype_of(std::string_view s) {
  const int dt = safetensors_dtype_of(s);
  return (dt == FLYX_DT_BF16 || dt == FLYX_DT_F16 || dt == FLYX_DT_F32) ? dt : -1;
}

bool given(const ojson& c, const char* key) {
  if (!c.contains(key) || c[key].is_null()) return false;
  const ojson& v = c[key];
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_array() || v.is_object() || v.is_string()) return !v.empty();
  return true;
}

bool read_bounded_int(const ojson& v, int64_t lo, int64_t hi, int64_t* out) {
  if (!v.is_number_integer()) return false;
  if (v.is_number_unsigned()) {
    const uint64_t u = v.get<uint64_t>();
    if (hi < 0 || u > static_cast<uint64_t>(hi)) return false;
    const int64_t s = static_cast<int64_t>(u);
    if (s < lo) return false;
    *out = s;
    return true;
  }
  const int64_t s = v.get<int64_t>();
  if (s < lo || s > hi) return false;
  *out = s;
  return true;
}

// What an adapter's product is multiplied by (LoRA's alpha / r, rank-stabilized LoRA's alpha / sqrt(r)), and whether a
// float32 holds it: a scale of 0 adds nothing.
double lora_scale(double alpha, int rank, bool rslora) {
  return rslora ? alpha / std::sqrt(double(rank)) : alpha / double(rank);
}
bool usable_scale(double s) { return std::isfinite(float(s)) && float(s) != 0.f; }

// A module's rank and alpha: its first pattern's in the config's tables, else the adapter's.
class ModuleRanks {
 public:
  explicit ModuleRanks(const PeftConfig& c) : all_(c), ranks_(c.rank_pattern), alphas_(c.alpha_pattern) {}
  int rank(std::string_view module) const {
    const int* r = ranks_.find(module);
    return r ? *r : all_.rank;
  }
  double scale(std::string_view module, int rank) const {
    const double* a = alphas_.find(module);
    return lora_scale(a ? *a : all_.alpha, rank, all_.rslora);
  }

 private:
  const PeftConfig& all_;
  const PatternTable<int> ranks_;
  const PatternTable<double> alphas_;
};

// Reads one of the config's pattern tables, in the file's order: read(pattern, value, at) for each entry, `at` what a
// refusal of its value starts with.
template <typename Read>
void read_patterns(const ojson& c, const std::string& name, Read read) {
  if (!c.contains(name) || c[name].is_null()) return;
  const ojson& patterns = c[name];
  if (!patterns.is_object()) throw std::runtime_error(name + " must be a JSON object");
  if (patterns.size() > kMaxPatternEntries)
    throw std::runtime_error(name + " has more than " + std::to_string(kMaxPatternEntries) + " entries");
  for (auto it = patterns.begin(); it != patterns.end(); ++it) {
    const std::string& k = it.key();
    if (k.empty() || k.size() > kMaxPatternKeyBytes)
      throw std::runtime_error(name + " key must be 1 to 256 bytes");
    const std::string at = name + "[\"" + shown(k) + "\"]: ";
    read(k, it.value(), at);
    try {
      ModulePattern{k};
    } catch (const std::runtime_error& e) {
      throw std::runtime_error(at + e.what());
    }
  }
}

// Parses adapter_config.json (ordered_json to preserve JSON insertion order for rank_pattern / alpha_pattern).
// Fills *out (including base and targets when JSON is an object, even if later validation throws).
void parse_peft_config(const ojson& c, PeftConfig* out) {
  if (!c.is_object()) throw std::runtime_error("not a JSON object");
  if (c.contains("base_model_name_or_path") && c["base_model_name_or_path"].is_string())
    out->base = shown(c["base_model_name_or_path"].get<std::string>());
  if (c.contains("target_modules") && c["target_modules"].is_string())
    out->targets = {shown(c["target_modules"].get<std::string>())};
  else if (c.contains("target_modules") && c["target_modules"].is_array())
    for (const ojson& t : c["target_modules"])
      if (t.is_string() && out->targets.size() < 64) out->targets.push_back(shown(t.get<std::string>()));

  const std::string type = c.value("peft_type", ojson()).is_string() ? c["peft_type"].get<std::string>() : "";
  if (type != "LORA") throw std::runtime_error("peft_type " + c.value("peft_type", ojson()).dump() + ": LORA is supported");
  if (given(c, "use_dora")) throw std::runtime_error("use_dora: DoRA adapters are not supported");
  if (given(c, "modules_to_save"))
    throw std::runtime_error("modules_to_save " + c["modules_to_save"].dump() + ": modules saved whole are not supported");
  if (given(c, "layer_replication")) throw std::runtime_error("layer_replication is not supported");
  if (given(c, "lora_bias")) throw std::runtime_error("lora_bias: adapters with a bias are not supported");
  if (given(c, "fan_in_fan_out")) throw std::runtime_error("fan_in_fan_out: Conv1D-style weights are not supported");
  // Plain LoRA tensors that mean something else: run on every token as plain LoRA, they would give other outputs.
  if (given(c, "alora_invocation_tokens"))
    throw std::runtime_error("alora_invocation_tokens: an activated LoRA (from its invocation tokens on) is not supported");
  if (given(c, "trainable_token_indices"))
    throw std::runtime_error("trainable_token_indices: adapters that retrain token embeddings are not supported");
  // Initializations that change the base's weights too (PiSSA, OLoRA, CorDA: the base less the adapter's start; LoftQ:
  // a quantized base): the adapter runs only beside that base, unless it was converted on saving (PEFT then writes
  // init_lora_weights true, with twice the rank).
  if (c.contains("init_lora_weights") && c["init_lora_weights"].is_string()) {
    const std::string init = c["init_lora_weights"].get<std::string>();
    for (const char* changed : {"pissa", "olora", "corda", "loftq"})
      if (init.starts_with(changed))
        throw std::runtime_error("init_lora_weights " + init + ": made for a base its initialization changed; " +
                                 "save it converted (path_initial_model_for_weight_conversion) to run it on the model");
  }

  std::vector<std::pair<std::string, int>> rank_pattern;
  int pat_min_rank = 0, pat_max_rank = 0;
  read_patterns(c, "rank_pattern", [&](const std::string& k, const ojson& v, const std::string& at) {
    int64_t rv = 0;
    if (!read_bounded_int(v, 0, kMaxRank, &rv)) throw std::runtime_error(at + "a rank of 0 to 4096");
    if (rv > 0) {
      pat_min_rank = pat_min_rank == 0 ? int(rv) : std::min(pat_min_rank, int(rv));
      pat_max_rank = std::max(pat_max_rank, int(rv));
    }
    rank_pattern.emplace_back(k, int(rv));
  });
  std::vector<std::pair<std::string, double>> alpha_pattern;
  bool any_nonzero_pat_alpha = false;
  read_patterns(c, "alpha_pattern", [&](const std::string& k, const ojson& v, const std::string& at) {
    const double av = v.is_number() ? v.get<double>() : NAN;
    if (!std::isfinite(av)) throw std::runtime_error(at + "must be a finite number");
    if (av != 0.0) any_nonzero_pat_alpha = true;
    alpha_pattern.emplace_back(k, av);
  });

  // Global r: in [1, 4096], or 0 when rank_pattern provides at least one positive rank.
  int64_t r = -1;
  const bool r_valid = c.contains("r") && read_bounded_int(c["r"], 0, kMaxRank, &r);
  if (!r_valid || (r == 0 && pat_max_rank == 0))
    throw std::runtime_error("r " + c.value("r", ojson()).dump() + ": a rank of 1 to 4096");

  // PEFT's default lora_alpha is 8.
  if (c.contains("lora_alpha") && !c["lora_alpha"].is_number())
    throw std::runtime_error("lora_alpha must be a number");
  const double alpha = c.contains("lora_alpha") ? c["lora_alpha"].get<double>() : 8.0;
  if (!std::isfinite(alpha)) throw std::runtime_error("lora_alpha must be a finite number");
  const ojson use_rslora = c.value("use_rslora", ojson());
  if (!use_rslora.is_null() && !use_rslora.is_boolean())
    throw std::runtime_error("use_rslora must be a boolean or null");
  const bool rslora = use_rslora == true;

  const int min_rank = r > 0 ? (pat_min_rank > 0 ? std::min(int(r), pat_min_rank) : int(r)) : pat_min_rank;
  const int max_rank = std::max(int(r), pat_max_rank);
  // (the least and the most rank: the adapter's own where no pattern gives another)
  if (alpha_pattern.empty()) {
    if (!usable_scale(lora_scale(alpha, min_rank, rslora)) && !usable_scale(lora_scale(alpha, max_rank, rslora)))
      throw std::runtime_error("lora_alpha must give a finite nonzero float scale");
  } else if (alpha == 0.0 && !any_nonzero_pat_alpha) {
    throw std::runtime_error("lora_alpha / alpha_pattern must give a finite nonzero float scale");
  }

  out->rank = int(r);
  out->scale = r > 0 ? lora_scale(alpha, int(r), rslora) : 0.0;
  out->alpha = alpha;
  out->rslora = rslora;
  out->rank_pattern = std::move(rank_pattern);
  out->alpha_pattern = std::move(alpha_pattern);
  out->min_rank = min_rank;
  out->max_rank = max_rank;
}

// A PEFT tensor name's layer (-1: the head), linear (as a .flyx file names it, "attn.q", "head"), side ('A' or 'B'),
// and module_key (with only optional leading "base_model.model." and trailing lora suffix stripped, matching HF PEFT's
// get_pattern_key input); false with `why` for a name the engine cannot run.
//   base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight                      (Qwen3, Llama)
//   base_model.model.model.language_model.layers.3.linear_attn.in_proj_qkv.lora_B.weight (Qwen3.5 / 3.8)
//   model.language_model.layers.3.linear_attn.in_proj_qkv.weight.lora_B.default          (the same, as some tools
//                                                                                        that extract a LoRA by SVD
//                                                                                        name it)
//   language_model.layers.3.attn.wq_du.lora_A.weight, ...mlp.experts.w1.lora_B.weight    (Inkling-2 as Tinker names
//                                                                                        its checkpoint's linears)
//   base_model.model.lm_head.lora_A.weight, language_model.lm_head.lora_B.weight         (the head)
bool is_word_char(char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
}

bool is_word(std::string_view s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), is_word_char);
}

// Matches `(?:lora_(A|B)(?:\.\w+)?\.weight|weight\.lora_(A|B)(?:\.\w+)?)$`.
bool parse_lora_suffix(std::string_view suf, char* side) {
  if (suf.starts_with("lora_") && suf.size() >= 6 && (suf[5] == 'A' || suf[5] == 'B')) {
    const char sd = suf[5];
    suf.remove_prefix(6);
    if (suf == ".weight" ||
        (suf.size() > 8 && suf.front() == '.' && suf.ends_with(".weight") && is_word(suf.substr(1, suf.size() - 8)))) {
      *side = sd;
      return true;
    }
    return false;
  }
  if (suf.starts_with("weight.lora_") && suf.size() >= 13 && (suf[12] == 'A' || suf[12] == 'B')) {
    const char sd = suf[12];
    suf.remove_prefix(13);
    if (suf.empty() || (suf.front() == '.' && is_word(suf.substr(1)))) {
      *side = sd;
      return true;
    }
  }
  return false;
}

const std::map<std::string, std::string>& lora_linear_map() {
  static const std::map<std::string, std::string> linears = {
      {"self_attn.q_proj", "attn.q"},        {"self_attn.gate_proj", "attn.gate"}, {"self_attn.k_proj", "attn.k"},
      {"self_attn.v_proj", "attn.v"},        {"self_attn.o_proj", "attn.o"},       {"mlp.gate_proj", "mlp.gate"},
      {"mlp.up_proj", "mlp.up"},             {"mlp.down_proj", "mlp.down"},        {"linear_attn.in_proj_qkv", "gdn.qkv"},
      {"linear_attn.in_proj_z", "gdn.z"},    {"linear_attn.in_proj_b", "gdn.b"},   {"linear_attn.in_proj_a", "gdn.a"},
      {"linear_attn.out_proj", "gdn.out"},
      // Inkling-2's relative attention (flyx_rel_attn_block) and routed experts (flyx_moe_block).
      {"attn.wq_du", "rel.q"},               {"attn.wk_dv", "rel.k"},              {"attn.wv_dv", "rel.v"},
      {"attn.wo_ud", "rel.o"},               {"attn.gate_attn", "rel.gate"},       {"attn.wr_du", "rel.rel"},
      {"mlp.experts.w1", "moe.gate"},        {"mlp.experts.w3", "moe.up"},         {"mlp.experts.w2", "moe.down"}};
  return linears;
}

bool parse_name(const std::string& name, int* layer, std::string* linear, char* side, std::string* module_key,
                std::string* why) {
  // Longer than any model's (the longest above is 85 bytes).
  if (name.size() > 256)
    return *why = "a name of " + std::to_string(name.size()) + " bytes, not a decoder layer's LoRA", false;
  const auto& linears = lora_linear_map();
  std::string_view sv = name;
  auto strip = [&](std::string_view pfx) {
    if (sv.starts_with(pfx)) sv.remove_prefix(pfx.size());
  };
  strip("base_model.model.");
  const std::string_view after_base = sv;
  strip("model.");
  strip("language_model.");
  strip("model.");
  bool matched = false;
  bool is_head = false;
  size_t suffix_with_dot_len = 0;
  std::string_view digits, mod, proj;
  if (sv.starts_with("lm_head.")) {
    const std::string_view suf = sv.substr(8);
    if (parse_lora_suffix(suf, side)) {
      matched = is_head = true;
      suffix_with_dot_len = suf.size() + 1;
    }
  } else if (sv.starts_with("layers.")) {
    std::string_view rest = sv.substr(7);
    size_t d = 0;
    while (d < rest.size() && rest[d] >= '0' && rest[d] <= '9') ++d;
    if (d > 0 && d < rest.size() && rest[d] == '.') {
      digits = rest.substr(0, d);
      rest.remove_prefix(d + 1);
      const size_t dot = rest.find('.');
      if (dot != std::string_view::npos) {
        mod = rest.substr(0, dot);
        if (mod == "self_attn" || mod == "attn" || mod == "mlp" || mod == "linear_attn") {
          rest.remove_prefix(dot + 1);
          auto try_proj = [&](size_t start) {
            const size_t dot2 = rest.find('.', start);
            if (dot2 == std::string_view::npos) return false;
            if (!is_word(rest.substr(start, dot2 - start))) return false;
            const std::string_view suf = rest.substr(dot2 + 1);
            if (!parse_lora_suffix(suf, side)) return false;
            proj = rest.substr(0, dot2);
            suffix_with_dot_len = suf.size() + 1;
            return true;
          };
          matched = (rest.starts_with("experts.") && try_proj(8)) || try_proj(0);
        }
      }
    }
  }
  if (!matched) {
    if (name.find("lora_magnitude_vector") != std::string::npos) *why = "a DoRA magnitude";
    else if (name.find("lora_embedding_") != std::string::npos) *why = "an embedding's adapter";
    else if (name.find("visual") != std::string::npos || name.find("vision") != std::string::npos)
      *why = "a vision tower's adapter";
    else if (name.find("embed_tokens") != std::string::npos) *why = "the embedding's adapter";
    else *why = "not a decoder layer's or the head's LoRA";
    return false;
  }
  *module_key = std::string(after_base.substr(0, after_base.size() - suffix_with_dot_len));
  if (is_head) return *layer = -1, *linear = "head", true;
  const std::string key = std::string(mod) + "." + std::string(proj);
  const auto it = linears.find(key);
  if (it == linears.end()) return *why = "an adapter on " + key + ", a linear flyx does not adapt", false;
  if (digits.size() > 5) return *why = "a layer past any model's", false;
  *layer = std::stoi(std::string(digits));
  *linear = it->second;
  return true;
}

std::string dims(const std::vector<int64_t>& shape) {
  std::string s;
  for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "[") + std::to_string(shape[i]);
  return s + "]";
}

// One tensor of the safetensors header as read_peft_dir reads it: a decoder layer's linear or the head, F32, BF16 or
// F16, lora_A [r_m, in] and lora_B [out, r_m]; a routed expert stack's in Tinker's packing, where the side the experts
// share is [1, r_m, in] or [1, out, r_m] (read as the matrix it holds) and the other one [E, r_m, in] or [E, out, r_m].
// false with `why` (its name first).
struct Tensor {
  int layer = 0, dtype = -1;  // layer -1: the head
  std::string linear;
  std::string module_key;
  char side = 0;
  int rank = 0;
  double scale = 0.0;
  std::vector<int64_t> shape;  // as read: the shared side of an expert stack without its leading 1
};

bool check_tensor(const std::string& key, const json& r, const ModuleRanks& ranks, Tensor* t, std::string* why) {
  const std::string name = shown(key);
  std::string no;
  if (!parse_name(key, &t->layer, &t->linear, &t->side, &t->module_key, &no)) return *why = name + ": " + no, false;
  if (!r.is_object() || !r.contains("dtype") || !r["dtype"].is_string())
    return *why = name + ": tensor entry missing string dtype", false;
  const std::string dtype = shown(r["dtype"].get<std::string>());
  t->dtype = lora_dtype_of(dtype);
  if (t->dtype < 0) return *why = name + ": dtype " + dtype + " (F32, BF16 or F16)", false;
  if (!read_safetensors_shape(r, &t->shape, &no)) return *why = name + ": " + no, false;
  const std::vector<int64_t> raw_shape = t->shape;
  for (int64_t d : t->shape)
    if (d <= 0) return *why = name + ": shape " + dims(t->shape) + " has an empty dimension", false;
  if (t->linear.starts_with("moe.")) {
    // gate and up: one lora_A shared, a lora_B per expert; down: a lora_A per expert, one lora_B shared.
    const bool shared = (t->side == 'A') == (t->linear != "moe.down");
    if (t->shape.size() != 3 || (shared && t->shape[0] != 1))
      return *why = name + ": shape " + dims(t->shape) + "; a routed expert stack's lora_" + t->side + " is " +
                    (shared ? "[1, " : "[experts, ") + (t->side == 'A' ? "r, in]" : "out, r]") +
                    " (gate and up share their lora_A, down its lora_B)",
             false;
    if (shared) t->shape.erase(t->shape.begin());
  } else if (t->shape.size() != 2) {
    return *why = name + ": shape " + dims(t->shape) + ", not a matrix", false;
  }
  const int r_m = ranks.rank(t->module_key);
  if (r_m == 0)
    return *why = name + ": resolved rank is 0 (module \"" + shown(t->module_key) + "\" is disabled by rank_pattern)",
           false;
  if (r_m < 1 || r_m > kMaxRank)
    return *why = name + ": resolved rank " + std::to_string(r_m) + " is not in 1 to 4096", false;
  const double scale_m = ranks.scale(t->module_key, r_m);
  if (!usable_scale(scale_m))
    return *why = name + ": resolved lora_alpha gives a non-finite or zero float scale", false;
  if ((t->side == 'A' ? t->shape[t->shape.size() - 2] : t->shape.back()) != r_m)
    return *why = name + ": shape " + dims(raw_shape) + " is not of rank r = " + std::to_string(r_m) +
                  " (lora_A [r, in], lora_B [out, r])",
           false;
  t->rank = r_m;
  t->scale = scale_m;
  return true;
}

// A safetensors header's tensors as the adapter's: each one checked (check_tensor), and every decoder layer's linear
// with one lora_A and one lora_B of identical resolved (rank, scale), never a second of either (two spellings of one
// name) nor one alone.  The listing of a repository's adapters (peft_header_ok) and the load (read_peft_dir) both take
// this, so that one a listing calls loadable loads.  false with `why`.
struct ModuleRankScale {
  int rank = 0;
  double scale = 0.0;
};
struct Paired {
  std::vector<std::pair<std::string, Tensor>> tensors;  // the header's key and its tensor, in the header's order
  std::set<std::string> linears;                         // those it sits beside ("attn.q", "gdn.qkv", "head", ...)
  std::map<std::string, ModuleRankScale> modules;        // place(t) -> resolved (rank, scale)
  int layers = 0;                                        // one past its last layer (the head is none)
  int min_rank = 0;
  int max_rank = 0;
};

// Where a tensor sits: "L3.attn.q", "head".
std::string place(const Tensor& t) {
  return t.layer < 0 ? t.linear : "L" + std::to_string(t.layer) + "." + t.linear;
}

bool pair_tensors(const json& h, const ModuleRanks& ranks, Paired* out, std::string* why) {
  if (!h.is_object()) return *why = "not a JSON object", false;
  struct SideState {
    bool a = false;
    bool b = false;
    int rank = 0;
    double scale = 0.0;
  };
  std::map<std::string, SideState> sides;  // "L3.attn.q" -> lora_A/B presence and resolved (rank, scale)
  for (auto it = h.begin(); it != h.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    Tensor t;
    if (!check_tensor(it.key(), it.value(), ranks, &t, why)) return false;
    const std::string key = place(t);
    auto [sit, inserted] = sides.try_emplace(key);
    SideState& st = sit->second;
    bool& seen = t.side == 'A' ? st.a : st.b;
    if (seen) return *why = shown(it.key()) + ": a second lora_" + t.side + " on " + key, false;
    if (inserted) {
      st.rank = t.rank;
      st.scale = t.scale;
    } else if (st.rank != t.rank || st.scale != t.scale) {
      return *why = shown(it.key()) + ": lora_A and lora_B on " + key + " resolved to different rank or scale", false;
    }
    seen = true;
    out->linears.insert(t.linear);
    out->layers = std::max(out->layers, t.layer + 1);
    out->min_rank = out->min_rank == 0 ? t.rank : std::min(out->min_rank, t.rank);
    out->max_rank = std::max(out->max_rank, t.rank);
    out->tensors.emplace_back(it.key(), std::move(t));
  }
  if (sides.empty()) return *why = std::string("no LoRA tensors in ") + kWeights, false;
  for (const auto& [key, s] : sides) {
    if (!s.a || !s.b) return *why = key + " has lora_" + (s.a ? "A" : "B") + " alone", false;
    out->modules.emplace(key, ModuleRankScale{s.rank, s.scale});
  }
  return true;
}

}  // namespace

bool peft_config_ok(const std::string& text, PeftConfig* out, std::string* why) {
  try {
    if (!interfaces::json_depth_within(text)) throw std::runtime_error("nested too deeply");
    const ojson c = ojson::parse(text);
    parse_peft_config(c, out);
    return true;
  } catch (const std::exception& e) {
    *why = e.what();
    return false;
  }
}

bool peft_header_ok(const std::string& header, const PeftConfig& cfg, std::string* why,
                    std::vector<std::string>* linears, int* layers) {
  try {
    if (header.size() > kSafetensorsHeaderMaxBytes) throw std::runtime_error("a header of more than 16 MiB");
    if (!interfaces::json_depth_within(header)) throw std::runtime_error("nested too deeply");
    Paired p;
    if (!pair_tensors(json::parse(header), ModuleRanks(cfg), &p, why)) return false;
    if (linears) linears->assign(p.linears.begin(), p.linears.end());
    if (layers) *layers = p.layers;
    return true;
  } catch (const std::exception& e) {
    *why = e.what();
    return false;
  }
}

bool is_peft_dir(const std::string& path, const PathAllowFn& allow_path) {
  return is_config_dir(path, kConfig, allow_path);
}

bool read_peft_dir(const std::string& dir, std::vector<std::unique_ptr<os::MappedFile>>* maps,
                   ModelFile::Contents* out, std::string* err, const PathAllowFn& allow_path) {
  const fs::path root = to_path(dir);
  const fs::path weights = root / kWeights;
  const fs::path cfg_path = root / kConfig;
  const fs::path bin_path = root / "adapter_model.bin";
  if (!require_allowed_path(allow_path, dir, err) ||
      !require_allowed_path(allow_path, from_path(weights), err))
    return false;
  std::error_code ec;
  if (!fs::is_regular_file(weights, ec)) {
    if ((!allow_path || allow_path(from_path(bin_path))) && fs::is_regular_file(bin_path, ec))
      return *err = dir + ": adapter_model.bin (a pickle) is not read; save the adapter as safetensors", false;
    return *err = dir + ": no " + kWeights + " beside its " + kConfig, false;
  }
  if (!require_allowed_path(allow_path, from_path(cfg_path), err)) return false;
  try {
    std::string cfg_text, why;
    if (!read_bounded_text_file(cfg_path, kPeftConfigMaxBytes, kConfig,
                                "more than an adapter's config holds (16 MiB)", &cfg_text, &why))
      return *err = dir + ": " + why, false;
    if (!interfaces::json_depth_within(cfg_text))
      return *err = dir + ": " + kConfig + " nested too deeply", false;
    const ojson cfg_json = ojson::parse(cfg_text);
    PeftConfig cfg;
    parse_peft_config(cfg_json, &cfg);

    SafetensorsFile sf;
    if (!open_safetensors(from_path(weights), &sf, err)) return false;
    Paired paired;
    if (!pair_tensors(sf.header, ModuleRanks(cfg), &paired, &why)) return *err = dir + ": " + why, false;

    *out = {};
    for (const auto& [key, t] : paired.tensors) {
      flyx_tensor_view v{};
      if (!fill_safetensors_view(sf, sf.header.at(key), t.dtype, t.shape, &v, &why))
        return *err = dir + ": " + shown(key) + ": " + why, false;
      const std::string name = "target." + place(t) + (t.side == 'A' ? ".lora_a" : ".lora_b");
      out->index[name] = out->tensors.size();
      out->names.push_back(name);
      out->tensors.push_back(v);
    }
    for (size_t i = 0; i < out->tensors.size(); ++i) out->tensors[i].name = out->names[i].c_str();
    json lora = {{"rank", cfg.rank},
                 {"scale", cfg.scale},
                 {"alpha", cfg.alpha},
                 {"rslora", cfg.rslora},
                 {"layout", "hf"},
                 {"layers", paired.layers},
                 {"linears", std::vector<std::string>(paired.linears.begin(), paired.linears.end())}};
    bool any_differs = cfg.rank == 0;
    for (const auto& [pl, info] : paired.modules) {
      if (info.rank != cfg.rank || float(info.scale) != float(cfg.scale)) {
        any_differs = true;
        break;
      }
    }
    if (any_differs) {
      json mods = json::object();
      for (const auto& [pl, info] : paired.modules)
        mods["target." + pl] = {{"rank", info.rank}, {"scale", info.scale}};
      lora["modules"] = std::move(mods);
      lora["min_rank"] = paired.min_rank;
      lora["max_rank"] = paired.max_rank;
    }
    out->arch = "lora";
    json source = {{"lora", from_path(root.filename().empty() ? root.parent_path().filename() : root.filename())}};
    if (cfg_json.contains("base_model_name_or_path") && cfg_json["base_model_name_or_path"].is_string())
      source["base_model"] = cfg_json["base_model_name_or_path"].get<std::string>();
    out->header = {{"arch", "lora"}, {"kind", "lora"}, {"lora", lora}, {"source", source}};
    maps->push_back(std::move(sf.map));
  } catch (const std::exception& e) {
    *err = dir + ": " + e.what();
    return false;
  }
  return true;
}

namespace {

bool has_safetensors_ext(const fs::path& p) {
  std::string ext = from_path(p.extension());
  for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return ext == ".safetensors";
}

bool peek_packed_lora_format(const fs::path& file, std::string* fmt_out) {
  std::ifstream f(file, std::ios::binary | std::ios::ate);
  const std::streamoff fsz = f.tellg();
  if (!f || fsz < 10) return false;
  f.seekg(0);
  uint64_t hlen = 0;
  if (!f.read(reinterpret_cast<char*>(&hlen), 8)) return false;
  if (hlen < 2 || hlen > kSafetensorsHeaderMaxBytes || hlen > uint64_t(fsz) - 8) return false;
  std::string hdr(size_t(hlen), '\0');
  if (!f.read(hdr.data(), std::streamsize(hlen))) return false;
  if (!interfaces::json_depth_within(hdr)) return false;
  const json h = json::parse(hdr, nullptr, false);
  if (h.is_discarded() || !h.is_object()) return false;
  const auto mit = h.find("__metadata__");
  if (mit == h.end() || !mit->is_object()) return false;
  const auto fit = mit->find("format");
  if (fit == mit->end() || !fit->is_string()) return false;
  const std::string& fmt = fit->get_ref<const std::string&>();
  if (!fmt.starts_with("patch-packed-")) return false;
  if (fmt_out) *fmt_out = fmt;
  return true;
}

void find_packed_lora_files(const fs::path& dir, const PathAllowFn& allow_path, std::vector<fs::path>* out,
                            bool* any_denied) {
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    std::error_code fe;
    if (!entry.is_regular_file(fe)) continue;
    const fs::path p = entry.path();
    if (!has_safetensors_ext(p)) continue;
    if (allow_path && !allow_path(from_path(p))) {
      if (any_denied) *any_denied = true;
      continue;
    }
    if (peek_packed_lora_format(p, nullptr)) out->push_back(p);
  }
  std::sort(out->begin(), out->end());
}

bool parse_packed_module(const std::string& name, int* layer, std::string* linear, std::string* why) {
  if (name.size() > 256)
    return *why = "a module name of " + std::to_string(name.size()) + " bytes, not a decoder linear", false;
  std::string_view sv = name;
  auto strip = [&](std::string_view pfx) {
    if (sv.starts_with(pfx)) sv.remove_prefix(pfx.size());
  };
  strip("base_model.model.");
  strip("model.");
  strip("language_model.");
  strip("model.");
  if (sv == "lm_head") {
    *layer = -1;
    *linear = "head";
    return true;
  }
  if (sv.starts_with("layers.")) {
    std::string_view rest = sv.substr(7);
    size_t d = 0;
    while (d < rest.size() && rest[d] >= '0' && rest[d] <= '9') ++d;
    if (d > 0 && d < rest.size() && rest[d] == '.') {
      const std::string_view digits = rest.substr(0, d);
      rest.remove_prefix(d + 1);
      const size_t dot = rest.find('.');
      if (dot != std::string_view::npos) {
        const std::string_view mod = rest.substr(0, dot);
        const std::string_view proj = rest.substr(dot + 1);
        if ((mod == "self_attn" || mod == "attn" || mod == "mlp" || mod == "linear_attn") &&
            (is_word(proj) || (proj.starts_with("experts.") && is_word(proj.substr(8))))) {
          const std::string key = std::string(mod) + "." + std::string(proj);
          const auto& linears = lora_linear_map();
          const auto it = linears.find(key);
          if (it == linears.end()) return *why = "an adapter on " + key + ", a linear flyx does not adapt", false;
          if (it->second.starts_with("moe."))
            return *why = "routed expert stack adapters (" + key + ") are not supported in patch-packed-1", false;
          if (digits.size() > 5) return *why = "a layer past any model's", false;
          *layer = std::stoi(std::string(digits));
          *linear = it->second;
          return true;
        }
      }
    }
  }
  if (name.find("visual") != std::string::npos || name.find("vision") != std::string::npos)
    *why = "a vision tower's adapter";
  else if (name.find("embed_tokens") != std::string::npos)
    *why = "the embedding's adapter";
  else
    *why = "not a decoder layer's or the head's linear";
  return false;
}

bool read_json_positive_dim(const json& v, int64_t hi, int64_t* out) {
  if (!v.is_number_integer()) return false;
  if (v.is_number_unsigned()) {
    const uint64_t u = v.get<uint64_t>();
    if (u == 0 || u > uint64_t(hi)) return false;
    *out = int64_t(u);
    return true;
  }
  const int64_t s = v.get<int64_t>();
  if (s <= 0 || s > hi) return false;
  *out = s;
  return true;
}

bool parse_packed_offsets(const SafetensorsFile& sf, const json& entry, uint64_t want_bytes,
                          const void** data_out, std::string* why) {
  const auto off_it = entry.find("data_offsets");
  if (off_it == entry.end() || !off_it->is_array() || off_it->size() != 2)
    return *why = "data_offsets must be two non-negative integers", false;
  uint64_t offsets[2];
  for (size_t i = 0; i < 2; ++i) {
    const auto& el = (*off_it)[i];
    if (el.is_number_unsigned()) offsets[i] = el.get<uint64_t>();
    else if (el.is_number_integer() && el.get<int64_t>() >= 0) offsets[i] = uint64_t(el.get<int64_t>());
    else return *why = "data_offsets must be two non-negative integers", false;
  }
  if (offsets[0] > offsets[1] || offsets[1] > sf.data_size)
    return *why = "data_offsets outside the file (truncated download?)", false;
  if (offsets[1] - offsets[0] != want_bytes)
    return *why = "byte size does not match packed shape", false;
  *data_out = sf.map->data() + sf.data_start + offsets[0];
  return true;
}

}  // namespace

bool is_packed_lora(const std::string& path, const PathAllowFn& allow_path) {
  if (allow_path && !allow_path(path)) return false;
  const fs::path p = to_path(path);
  std::error_code ec;
  if (fs::is_regular_file(p, ec)) return peek_packed_lora_format(p, nullptr);
  if (fs::is_directory(p, ec)) {
    if (fs::is_regular_file(p / kConfig, ec)) return false;
    std::vector<fs::path> files;
    find_packed_lora_files(p, allow_path, &files, nullptr);
    return !files.empty();
  }
  return false;
}

bool read_packed_lora(const std::string& path, std::vector<std::unique_ptr<os::MappedFile>>* maps,
                      ModelFile::Contents* out, std::string* err, const PathAllowFn& allow_path) {
  if (!require_allowed_path(allow_path, path, err)) return false;
  fs::path file_path = to_path(path);
  std::error_code ec;
  if (fs::is_directory(file_path, ec)) {
    std::vector<fs::path> files;
    bool denied = false;
    find_packed_lora_files(file_path, allow_path, &files, &denied);
    if (files.empty())
      return *err = path + (denied ? ": path is not allowed by remote path policy"
                                   : ": no patch-packed-1 .safetensors file in directory"),
             false;
    if (files.size() > 1)
      return *err = path + ": directory contains " + std::to_string(files.size()) +
                    " patch-packed-1 .safetensors files; pass one file path directly",
             false;
    file_path = files[0];
  }
  const std::string fpath = from_path(file_path);
  if (!require_allowed_path(allow_path, fpath, err)) return false;
  try {
    SafetensorsFile sf;
    if (!open_safetensors(fpath, &sf, err)) return false;
    const auto mit = sf.header.find("__metadata__");
    if (mit == sf.header.end() || !mit->is_object())
      return *err = fpath + ": missing __metadata__ object for patch-packed-1", false;
    const json& meta = *mit;
    const std::string fmt =
        meta.contains("format") && meta["format"].is_string() ? meta["format"].get<std::string>() : "";
    if (fmt != "patch-packed-1")
      return *err = fpath + ": format \"" + shown(fmt) + "\" is not supported (expected \"patch-packed-1\")", false;
    const std::string blk =
        meta.contains("block") && meta["block"].is_string() ? meta["block"].get<std::string>() : "";
    if (blk != "64")
      return *err = fpath + ": block \"" + shown(blk) + "\" is not supported (expected \"64\")", false;
    if (!meta.contains("shapes") || !meta["shapes"].is_string())
      return *err = fpath + ": __metadata__.shapes must be a JSON object string", false;
    const std::string& shapes_str = meta["shapes"].get_ref<const std::string&>();
    if (!interfaces::json_depth_within(shapes_str))
      return *err = fpath + ": __metadata__.shapes nested too deeply", false;
    const json shapes = json::parse(shapes_str);
    if (!shapes.is_object() || shapes.empty())
      return *err = fpath + ": __metadata__.shapes must be a non-empty JSON object", false;

    struct PackedMod {
      std::string pl;
      int layer = 0;
      std::string linear;
      int64_t out_dim = 0, in_dim = 0;
      double scale = 1.0;
      bool has_a4 = false, has_b4 = false, has_a8 = false, has_b8 = false;
      flyx_tensor_view a4{}, b4{}, a8{}, b8{};
    };
    std::map<std::string, PackedMod> mods;
    std::set<std::string> seen_places;
    for (auto it = shapes.begin(); it != shapes.end(); ++it) {
      const std::string& m = it.key();
      const json& dims_j = it.value();
      int layer = 0;
      std::string linear, why;
      if (!parse_packed_module(m, &layer, &linear, &why))
        return *err = fpath + ": " + shown(m) + ": " + why, false;
      if (!dims_j.is_array() || dims_j.size() != 2)
        return *err = fpath + ": shapes[\"" + shown(m) + "\"] must be [out, in]", false;
      int64_t out_dim = 0, in_dim = 0;
      if (!read_json_positive_dim(dims_j[0], 1LL << 24, &out_dim) ||
          !read_json_positive_dim(dims_j[1], 1LL << 20, &in_dim))
        return *err = fpath + ": shapes[\"" + shown(m) + "\"] has invalid dimensions", false;
      const std::string pl = layer < 0 ? linear : "L" + std::to_string(layer) + "." + linear;
      if (!seen_places.insert(pl).second)
        return *err = fpath + ": duplicate linear " + pl + " in __metadata__.shapes", false;
      PackedMod pm;
      pm.pl = pl;
      pm.layer = layer;
      pm.linear = std::move(linear);
      pm.out_dim = out_dim;
      pm.in_dim = in_dim;
      mods.emplace(m, std::move(pm));
    }

    if (meta.contains("scales") && !meta["scales"].is_null()) {
      if (!meta["scales"].is_string())
        return *err = fpath + ": __metadata__.scales must be a JSON object string", false;
      const std::string& scales_str = meta["scales"].get_ref<const std::string&>();
      if (!interfaces::json_depth_within(scales_str))
        return *err = fpath + ": __metadata__.scales nested too deeply", false;
      const json scales = json::parse(scales_str);
      if (!scales.is_object())
        return *err = fpath + ": __metadata__.scales must be a JSON object", false;
      for (auto it = scales.begin(); it != scales.end(); ++it) {
        const auto mit2 = mods.find(it.key());
        if (mit2 == mods.end())
          return *err = fpath + ": scales[\"" + shown(it.key()) + "\"] names a linear not in shapes", false;
        if (!it.value().is_number())
          return *err = fpath + ": scales[\"" + shown(it.key()) + "\"] must be a finite nonzero number", false;
        const double sc = it.value().get<double>();
        if (!usable_scale(sc))
          return *err = fpath + ": scales[\"" + shown(it.key()) + "\"] must give a finite nonzero float scale", false;
        mit2->second.scale = sc;
      }
    }

    for (auto it = sf.header.begin(); it != sf.header.end(); ++it) {
      if (it.key() == "__metadata__") continue;
      const std::string& key = it.key();
      const size_t dot = key.rfind('.');
      if (dot == std::string::npos || dot == 0)
        return *err = fpath + ": " + shown(key) + ": expected <module>.{A4,B4,A8,B8}", false;
      const std::string raw_mod = key.substr(0, dot);
      const std::string_view suf = std::string_view(key).substr(dot + 1);
      if (suf != "A4" && suf != "B4" && suf != "A8" && suf != "B8")
        return *err = fpath + ": " + shown(key) + ": unsupported tensor suffix (expected A4, B4, A8 or B8)", false;
      const auto mit2 = mods.find(raw_mod);
      if (mit2 == mods.end())
        return *err = fpath + ": " + shown(key) + ": module \"" + shown(raw_mod) + "\" missing from __metadata__.shapes",
               false;
      PackedMod& pm = mit2->second;
      const json& entry = it.value();
      if (!entry.is_object() || !entry.contains("dtype") || !entry["dtype"].is_string() ||
          entry["dtype"].get<std::string>() != "U8")
        return *err = fpath + ": " + shown(key) + ": packed tensor dtype must be U8", false;
      std::vector<int64_t> sh;
      std::string why;
      if (!read_safetensors_shape(entry, &sh, &why))
        return *err = fpath + ": " + shown(key) + ": " + why, false;
      if (sh.size() != 2 || sh[0] < 1 || sh[0] > kMaxRank || sh[1] <= 0)
        return *err = fpath + ": " + shown(key) + ": shape " + dims(sh) + " must be [1..4096, row_bytes]", false;
      const bool is_a = suf[0] == 'A';
      const bool is_4 = suf[1] == '4';
      const int32_t dt = is_4 ? FLYX_DT_LORA_Q4_64 : FLYX_DT_LORA_Q8_64;
      const int64_t dim = is_a ? pm.in_dim : pm.out_dim;
      const int64_t want_w = flyx_lora_packed_row_bytes(dt, dim);
      if (sh[1] != want_w)
        return *err = fpath + ": " + shown(key) + ": byte width " + std::to_string(sh[1]) + ", expected " +
                      std::to_string(want_w) + " for dim " + std::to_string(dim),
               false;
      const uint64_t want_bytes = uint64_t(sh[0]) * uint64_t(want_w);
      const void* ptr = nullptr;
      if (!parse_packed_offsets(sf, entry, want_bytes, &ptr, &why))
        return *err = fpath + ": " + shown(key) + ": " + why, false;
      flyx_tensor_view v{};
      v.dtype = dt;
      v.ndim = 2;
      v.shape[0] = sh[0];
      v.shape[1] = dim;
      v.data = ptr;
      v.nbytes = want_bytes;
      bool* seen = is_a ? (is_4 ? &pm.has_a4 : &pm.has_a8) : (is_4 ? &pm.has_b4 : &pm.has_b8);
      flyx_tensor_view* slot = is_a ? (is_4 ? &pm.a4 : &pm.a8) : (is_4 ? &pm.b4 : &pm.b8);
      if (*seen) return *err = fpath + ": duplicate tensor " + shown(key), false;
      *seen = true;
      *slot = v;
    }

    *out = {};
    std::set<std::string> linears;
    json mods_json = json::object();
    int layers = 0, min_rank = 0, max_rank = 0;
    auto push_view = [&](const std::string& name, const flyx_tensor_view& v) {
      out->index[name] = out->tensors.size();
      out->names.push_back(name);
      out->tensors.push_back(v);
    };
    for (const auto& [raw_mod, pm] : mods) {
      if (pm.has_a4 != pm.has_b4)
        return *err = fpath + ": " + shown(raw_mod) + " has " + (pm.has_a4 ? "A4" : "B4") + " alone", false;
      if (pm.has_a8 != pm.has_b8)
        return *err = fpath + ": " + shown(raw_mod) + " has " + (pm.has_a8 ? "A8" : "B8") + " alone", false;
      if (pm.has_a4 && pm.a4.shape[0] != pm.b4.shape[0])
        return *err = fpath + ": " + shown(raw_mod) + ": A4 rank " + std::to_string(pm.a4.shape[0]) +
                      " != B4 rank " + std::to_string(pm.b4.shape[0]),
               false;
      if (pm.has_a8 && pm.a8.shape[0] != pm.b8.shape[0])
        return *err = fpath + ": " + shown(raw_mod) + ": A8 rank " + std::to_string(pm.a8.shape[0]) +
                      " != B8 rank " + std::to_string(pm.b8.shape[0]),
               false;
      const int r4 = pm.has_a4 ? int(pm.a4.shape[0]) : 0;
      const int r8 = pm.has_a8 ? int(pm.a8.shape[0]) : 0;
      const int total_r = r4 + r8;
      if (total_r <= 0 || total_r > kMaxRank)
        return *err = fpath + ": " + shown(raw_mod) + ": combined rank " + std::to_string(total_r) +
                      " must be in 1..4096",
               false;
      const std::string base = "target." + pm.pl;
      if (r4 > 0) {
        push_view(base + ".lora_a", pm.a4);
        push_view(base + ".lora_b", pm.b4);
        if (r8 > 0) {
          push_view(base + ".lora_a8", pm.a8);
          push_view(base + ".lora_b8", pm.b8);
        }
        mods_json[base] = {{"rank", r4}, {"rank8", r8}, {"scale", pm.scale}};
      } else {
        // 8-bit-only linear: bind in primary (lora_a, lora_b, rank) with FLYX_DT_LORA_Q8_64 so a >= 0 always holds.
        push_view(base + ".lora_a", pm.a8);
        push_view(base + ".lora_b", pm.b8);
        mods_json[base] = {{"rank", r8}, {"rank8", 0}, {"scale", pm.scale}};
      }
      linears.insert(pm.linear);
      layers = std::max(layers, pm.layer + 1);
      min_rank = min_rank == 0 ? total_r : std::min(min_rank, total_r);
      max_rank = std::max(max_rank, total_r);
    }
    for (size_t i = 0; i < out->tensors.size(); ++i) out->tensors[i].name = out->names[i].c_str();
    json lora = {{"rank", 0},
                 {"scale", 1.0},
                 {"alpha", 1.0},
                 {"rslora", false},
                 {"layout", "hf"},
                 {"packed", true},
                 {"layers", layers},
                 {"linears", std::vector<std::string>(linears.begin(), linears.end())},
                 {"min_rank", min_rank},
                 {"max_rank", max_rank},
                 {"modules", std::move(mods_json)}};
    out->arch = "lora";
    json source = {{"lora", from_path(file_path.filename())}};
    out->header = {{"arch", "lora"}, {"kind", "lora"}, {"lora", std::move(lora)}, {"source", std::move(source)}};
    maps->push_back(std::move(sf.map));
  } catch (const std::exception& e) {
    *err = fpath + ": " + e.what();
    return false;
  }
  return true;
}

}  // namespace flyx::modelfile
