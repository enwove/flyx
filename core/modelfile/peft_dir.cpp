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
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "core/interfaces/json_depth.h"
#include "core/modelfile/lora_adapter.h"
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

bool given(const ojson& c, const char* key) {
  if (!c.contains(key) || c[key].is_null()) return false;
  const ojson& v = c[key];
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_array() || v.is_object() || v.is_string()) return !v.empty();
  return true;
}

// What an adapter's product is multiplied by: LoRA's alpha / r, rank-stabilized LoRA's alpha / sqrt(r).
double lora_scale(double alpha, int rank, bool rslora) {
  return rslora ? alpha / std::sqrt(double(rank)) : alpha / double(rank);
}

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

// Reads one of the config's pattern tables, in the file's order: read(pattern, value) for each entry.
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
    reading(name + "[\"" + shown(k) + "\"]", [&] {
      read(k, it.value());
      ModulePattern{k};
    });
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
  read_patterns(c, "rank_pattern", [&](const std::string& k, const ojson& v) {
    int64_t rv = 0;
    if (!read_bounded_int(v, 0, kMaxLoraRank, &rv)) throw std::runtime_error("a rank of 0 to 4096");
    if (rv > 0) {
      pat_min_rank = pat_min_rank == 0 ? int(rv) : std::min(pat_min_rank, int(rv));
      pat_max_rank = std::max(pat_max_rank, int(rv));
    }
    rank_pattern.emplace_back(k, int(rv));
  });
  std::vector<std::pair<std::string, double>> alpha_pattern;
  bool any_nonzero_pat_alpha = false;
  read_patterns(c, "alpha_pattern", [&](const std::string& k, const ojson& v) {
    const double av = v.is_number() ? v.get<double>() : NAN;
    if (!std::isfinite(av)) throw std::runtime_error("must be a finite number");
    if (av != 0.0) any_nonzero_pat_alpha = true;
    alpha_pattern.emplace_back(k, av);
  });

  // Global r: in [1, 4096], or 0 when rank_pattern provides at least one positive rank.
  int64_t r = -1;
  const bool r_valid = c.contains("r") && read_bounded_int(c["r"], 0, kMaxLoraRank, &r);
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

// A tensor's name in two: the module it adapts and the side of the adapter it holds.
//   <module>.lora_A.weight, <module>.lora_B.<adapter>.weight
//   <module>.weight.lora_A, <module>.weight.lora_B.<adapter>    (as some tools that extract a LoRA by SVD name it)
struct TensorName {
  std::string_view module;  // empty: the name is neither
  char side = 0;
};

TensorName split_name(std::string_view name) {
  constexpr std::string_view kSide = ".lora_", kWeight = ".weight";
  const size_t at = name.find(kSide);
  if (at == std::string_view::npos) return {};
  std::string_view module = name.substr(0, at), rest = name.substr(at + kSide.size());
  if (!rest.starts_with('A') && !rest.starts_with('B')) return {};
  const char side = rest.front();
  rest.remove_prefix(1);
  if (module.ends_with(kWeight)) module.remove_suffix(kWeight.size());
  else if (rest.ends_with(kWeight)) rest.remove_suffix(kWeight.size());
  else return {};
  const auto in_word = [](unsigned char c) { return c < 128 && (std::isalnum(c) || c == '_'); };
  const bool adapter = rest.size() > 1 && rest.front() == '.' && std::all_of(rest.begin() + 1, rest.end(), in_word);
  if (!rest.empty() && !adapter) return {};
  return {module, side};
}

// One tensor of the safetensors header: F32, BF16 or F16, lora_A [r, in] or lora_B [out, r] of a decoder layer's
// linear or of the head, r its module's rank.  A routed expert stack's are packed as Tinker packs them: the side the
// experts share [1, r, in] or [1, out, r] (read as the matrix it holds), the other one [experts, r, in] or
// [experts, out, r].
struct Tensor {
  AdaptedLinear at;
  char side = 0;
  int dtype = -1;
  int rank = 0;
  double scale = 0.0;
  std::vector<int64_t> shape;  // as read: the shared side of an expert stack without its leading 1
};

// The matrix a tensor of the header's shape holds: an expert stack's shared side without its leading 1.
std::vector<int64_t> matrix_shape(const std::vector<int64_t>& shape, const AdaptedLinear& at, char side) {
  if (std::any_of(shape.begin(), shape.end(), [](int64_t d) { return d <= 0; }))
    throw std::runtime_error("shape " + shown(shape) + " has an empty dimension");
  if (!at.expert_stack()) {
    if (shape.size() != 2) throw std::runtime_error("shape " + shown(shape) + ", not a matrix");
    return shape;
  }
  // gate and up: one lora_A shared, a lora_B per expert; down: a lora_A per expert, one lora_B shared.
  const bool shared = (side == 'A') == (at.linear != "moe.down");
  if (shape.size() != 3 || (shared && shape[0] != 1))
    throw std::runtime_error("shape " + shown(shape) + "; a routed expert stack's lora_" + side + " is " +
                             (shared ? "[1, " : "[experts, ") + (side == 'A' ? "r, in]" : "out, r]") +
                             " (gate and up share their lora_A, down its lora_B)");
  return {shape.begin() + (shared ? 1 : 0), shape.end()};
}

Tensor read_tensor(const std::string& name, const json& entry, const ModuleRanks& ranks) {
  const auto [module, side] = split_name(name);
  Tensor t;
  t.at = adapted_linear(module, name);
  t.side = side;
  const std::string dtype = dtype_name(entry);
  t.dtype = safetensors_dtype_of(dtype);
  if (t.dtype != FLYX_DT_F32 && t.dtype != FLYX_DT_BF16 && t.dtype != FLYX_DT_F16)
    throw std::runtime_error("dtype " + shown(dtype) + " (F32, BF16 or F16)");
  const std::vector<int64_t> shape = tensor_shape(entry);
  t.shape = matrix_shape(shape, t.at, side);
  // PEFT looks a module up in the patterns by its name in the model it wrapped.
  constexpr std::string_view kWrapper = "base_model.model.";
  const std::string_view key = module.starts_with(kWrapper) ? module.substr(kWrapper.size()) : module;
  t.rank = ranks.rank(key);
  if (t.rank == 0)
    throw std::runtime_error("resolved rank is 0 (module \"" + shown(std::string(key)) +
                             "\" is disabled by rank_pattern)");
  t.scale = ranks.scale(key, t.rank);
  if (!usable_scale(t.scale)) throw std::runtime_error("resolved lora_alpha gives a non-finite or zero float scale");
  if ((side == 'A' ? t.shape[t.shape.size() - 2] : t.shape.back()) != t.rank)
    throw std::runtime_error("shape " + shown(shape) + " is not of rank r = " + std::to_string(t.rank) +
                             " (lora_A [r, in], lora_B [out, r])");
  return t;
}

// A safetensors header's tensors as the adapter's: every linear with one lora_A and one lora_B of one rank and scale,
// never a second of either (two spellings of one name) nor one alone.  The listing of a repository's adapters
// (peft_header_ok) and the load (read_peft_dir) both take this, so that one a listing calls loadable loads.
struct Adapter {
  std::vector<std::pair<std::string, Tensor>> tensors;  // the header's key and its tensor, in the header's order
  AdaptedLinears linears;
};

Adapter read_adapter(const json& header, const ModuleRanks& ranks) {
  if (!header.is_object()) throw std::runtime_error("not a JSON object");
  Adapter adapter;
  std::map<std::string, std::string> sides;  // those read of each linear: "A", "B" or both
  for (auto it = header.begin(); it != header.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    reading(shown(it.key()), [&] {
      Tensor t = read_tensor(it.key(), it.value(), ranks);
      const std::string place = t.at.place();
      std::string& read = sides[place];
      if (read.find(t.side) != std::string::npos)
        throw std::runtime_error(std::string("a second lora_") + t.side + " on " + place);
      if (read.empty()) adapter.linears.add(t.at, {t.rank, 0, t.scale});
      const AdaptedLinears::Module& m = adapter.linears.modules.at(place);
      if (m.rank != t.rank || m.scale != t.scale)
        throw std::runtime_error("lora_A and lora_B on " + place + " resolved to different rank or scale");
      read += t.side;
      adapter.tensors.emplace_back(it.key(), std::move(t));
    });
  }
  if (sides.empty()) throw std::runtime_error(std::string("no LoRA tensors in ") + kWeights);
  for (const auto& [place, read] : sides)
    if (read.size() != 2) throw std::runtime_error(place + " has lora_" + read + " alone");
  return adapter;
}

ojson parse_config(const std::string& text) {
  if (!interfaces::json_depth_within(text)) throw std::runtime_error("nested too deeply");
  return ojson::parse(text);
}

// The adapter as a companion, its tensors in the file's mapping.
void fill_contents(const SafetensorsFile& sf, const ojson& config, const std::string& dir_name,
                   ModelFile::Contents* out) {
  PeftConfig c;
  parse_peft_config(config, &c);
  const Adapter adapter = read_adapter(sf.header, ModuleRanks(c));
  *out = {};
  for (const auto& [key, t] : adapter.tensors) {
    flyx_tensor_view v{};
    std::string why;
    if (!fill_safetensors_view(sf, sf.header.at(key), t.dtype, t.shape, &v, &why))
      throw std::runtime_error(shown(key) + ": " + why);
    out->add("target." + t.at.place() + (t.side == 'A' ? ".lora_a" : ".lora_b"), v);
  }
  out->name_tensors();
  const auto& modules = adapter.linears.modules;
  const bool each = c.rank == 0 || std::any_of(modules.begin(), modules.end(), [&](const auto& m) {
    return m.second.rank != c.rank || float(m.second.scale) != float(c.scale);
  });
  json source = {{"lora", dir_name}};
  const auto base = config.find("base_model_name_or_path");
  if (base != config.end() && base->is_string()) source["base_model"] = base->get<std::string>();
  adapter.linears.describe({{"rank", c.rank}, {"scale", c.scale}, {"alpha", c.alpha}, {"rslora", c.rslora}}, each,
                           std::move(source), out);
}

}  // namespace

bool peft_config_ok(const std::string& text, PeftConfig* out, std::string* why) {
  try {
    parse_peft_config(parse_config(text), out);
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
    const AdaptedLinears read = read_adapter(json::parse(header), ModuleRanks(cfg)).linears;
    if (linears) linears->assign(read.kinds.begin(), read.kinds.end());
    if (layers) *layers = read.layers;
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
  const fs::path config = root / kConfig, weights = root / kWeights, pickle = root / "adapter_model.bin";
  if (!require_allowed_path(allow_path, dir, err) || !require_allowed_path(allow_path, from_path(weights), err))
    return false;
  std::error_code ec;
  if (!fs::is_regular_file(weights, ec)) {
    if ((!allow_path || allow_path(from_path(pickle))) && fs::is_regular_file(pickle, ec))
      return *err = dir + ": adapter_model.bin (a pickle) is not read; save the adapter as safetensors", false;
    return *err = dir + ": no " + kWeights + " beside its " + kConfig, false;
  }
  if (!require_allowed_path(allow_path, from_path(config), err)) return false;
  std::string text, why;
  if (!read_bounded_text_file(config, kPeftConfigMaxBytes, kConfig, "more than an adapter's config holds (16 MiB)",
                              &text, &why))
    return *err = dir + ": " + why, false;
  SafetensorsFile sf;
  if (!open_safetensors(from_path(weights), &sf, err)) return false;
  const fs::path name = root.filename().empty() ? root.parent_path().filename() : root.filename();
  try {
    fill_contents(sf, parse_config(text), from_path(name), out);
  } catch (const std::exception& e) {
    return *err = dir + ": " + e.what(), false;
  }
  maps->push_back(std::move(sf.map));
  return true;
}

}  // namespace flyx::modelfile
