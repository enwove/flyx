// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A drafter as published: what its config.json says it is (its directory's, or the one a .flyx file keeps), and its
// directory's bounded safetensors views. The selected drafter interprets their names and shapes.
#include <algorithm>
#include <filesystem>

#include "core/interfaces/json_depth.h"
#include "core/modelfile/readers.h"
#include "core/os/path.h"

namespace flyx::modelfile {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

using os::from_path;
using os::to_path;

// The drafters a config.json names by its architecture: the block drafters and an architecture's own MTP drafter
// (Gemma 4's assistant).  kind: what its draft description says it is (read_drafter_dir's header, which the drafter
// that claims it reads); word: --drafter's word that selects it, the kind itself but for an MTP drafter's "mtp".
struct DrafterArchitecture {
  std::string_view architecture, kind, word;
};
constexpr DrafterArchitecture kDrafterArchitectures[] = {
    {"DFlash2DraftModel", "dflash2", "dflash2"},
    {"DFlashDraftModel", "dflash", "dflash"},
    {"Qwen3DSparkModel", "dspark", "dspark"},
    {"DSparkDraftModel", "dspark", "dspark"},
    {"DSpineDraftModel", "dspine", "dspine"},
    {"LlamaForCausalLMEagle4", "eagle4", "eagle4"},
    {"Gemma4AssistantForCausalLM", "gemma4_mtp", "mtp"},
    {"Gemma4UnifiedAssistantForCausalLM", "gemma4_mtp", "mtp"},
};

// The table's row for the first of `architectures` it names, or nullptr.
const DrafterArchitecture* drafter_architecture(const std::vector<std::string>& architectures) {
  for (const std::string& a : architectures)
    for (const DrafterArchitecture& d : kDrafterArchitectures)
      if (a == d.architecture) return &d;
  return nullptr;
}

// The drafter a config.json is: by its architecture, else speculators' type (DFlash2's); nullptr for none.
const DrafterArchitecture* config_drafter(const json& sc) {
  if (!sc.is_object()) return nullptr;
  static constexpr DrafterArchitecture kSpeculatorsDFlash2 = {"", "dflash2", "dflash2"};
  std::vector<std::string> archs;
  if (const auto a = sc.find("architectures"); a != sc.end() && a->is_array())
    for (const auto& x : *a)
      if (x.is_string()) archs.push_back(x.get<std::string>());
  if (const DrafterArchitecture* d = drafter_architecture(archs)) return d;
  return sc.value("speculators_model_type", json()) == "dflash2" ? &kSpeculatorsDFlash2 : nullptr;
}

}  // namespace

std::string config_drafter_kind(const json& config) {
  const DrafterArchitecture* d = config_drafter(config);
  return d ? std::string(d->word) : "";
}

bool describe_drafter(json config, ModelFile::Contents* out, std::string* err) {
  const DrafterArchitecture* drafter = config_drafter(config);
  if (!drafter) return *err = "unsupported drafter architecture", false;
  const json& sc = config;
  const std::string kind(drafter->kind);
  const bool speculators = sc.contains("transformer_layer_config") && !sc.contains("dflash_config");
  const json& dims = speculators ? sc.at("transformer_layer_config") : sc;
  json target = {{"layers", sc.value("num_target_layers", json())}};
  for (const auto [key, field] : {std::pair{"hidden_size", "hidden"}, {"vocab_size", "vocab"}})
    if (dims.contains(key)) target[field] = dims[key];
  if (speculators) {
    for (const auto [key, field] : {std::pair{"target_hidden_size", "hidden"}, {"draft_vocab_size", "vocab"}})
      if (sc.contains(key) && sc[key].is_number_integer() && sc[key] != 0) target[field] = sc[key];
  }
  if (kind == "gemma4_mtp") {  // Gemma 4's assistant: its target's width and vocabulary
    target = json::object();
    if (sc.contains("backbone_hidden_size")) target["hidden"] = sc["backbone_hidden_size"];
    const json& tc = sc.value("text_config", json::object());
    if (tc.is_object() && tc.contains("vocab_size")) target["vocab"] = tc["vocab_size"];
  }
  out->arch = "drafter";
  out->header["arch"] = out->header["kind"] = "drafter";
  out->header["draft"] = {{"kind", kind}, {"target", target}};
  out->directory_config = std::move(config);
  return true;
}

std::string drafter_dir_kind(const std::string& dir, const PathAllowFn& allow_path) {
  const fs::path root = to_path(dir);
  if (allow_path && (!allow_path(dir) || !allow_path(from_path(root / "config.json")))) return "";
  json sc;
  std::string err;
  const bool ok = read_bounded_json_file(root / "config.json", interfaces::kMaxConfigBytes, "config.json",
                                         "larger than 16 MiB", &sc, &err);
  return ok ? config_drafter_kind(sc) : "";
}

bool is_drafter_dir(const std::string& path, const PathAllowFn& allow_path) {
  return is_config_dir(path, "config.json", allow_path);
}

bool read_drafter_dir(const std::string& dir, std::vector<std::unique_ptr<os::MappedFile>>* maps,
                      ModelFile::Contents* out, std::string* err, const PathAllowFn& allow_path) {
  const fs::path root = to_path(dir);
  if (!require_allowed_path(allow_path, dir, err) ||
      !require_allowed_path(allow_path, from_path(root / "config.json"), err))
    return false;
  std::vector<fs::path> shards;
  std::error_code ec;
  for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec))
    if (it->path().extension() == ".safetensors") shards.push_back(it->path());
  std::sort(shards.begin(), shards.end());
  if (shards.empty()) return *err = dir + ": no *.safetensors beside its config.json", false;
  for (const fs::path& shard : shards)
    if (!require_allowed_path(allow_path, from_path(shard), err)) return false;
  try {
    json sc;
    std::string why;
    if (!read_bounded_json_file(root / "config.json", interfaces::kMaxConfigBytes, "config.json",
                                "larger than 16 MiB", &sc, &why))
      return *err = dir + ": " + why, false;
    *out = {};
    if (!describe_drafter(std::move(sc), out, &why)) return *err = dir + ": " + why, false;
    out->header["source"]["draft"] =
        from_path(root.filename().empty() ? root.parent_path().filename() : root.filename());
    for (const fs::path& shard : shards) {
      SafetensorsFile sf;
      if (!open_safetensors(from_path(shard), &sf, err)) return false;
      for (auto it = sf.header.begin(); it != sf.header.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const json& r = it.value();
        std::vector<int64_t> shape;
        if (!read_safetensors_shape(r, &shape, &why)) return *err = it.key() + ": " + why, false;
        flyx_tensor_view v{};
        if (!fill_safetensors_view(sf, r, safetensors_dtype_of(r.at("dtype").get<std::string>()), shape, &v, &why))
          return *err = it.key() + ": " + why, false;
        if (!out->index.emplace(it.key(), out->tensors.size()).second)
          return *err = dir + ": duplicate tensor " + it.key(), false;
        out->names.push_back(it.key());
        out->tensors.push_back(v);
      }
      maps->push_back(std::move(sf.map));
    }
    for (size_t i = 0; i < out->tensors.size(); ++i) out->tensors[i].name = out->names[i].c_str();
  } catch (const std::exception& e) {
    *err = dir + ": " + e.what();
    return false;
  }
  return true;
}

}  // namespace flyx::modelfile

namespace flyx {

std::string drafter_kind_of(const std::vector<std::string>& architectures) {
  const modelfile::DrafterArchitecture* d = modelfile::drafter_architecture(architectures);
  return d ? std::string(d->word) : "";
}

}  // namespace flyx
