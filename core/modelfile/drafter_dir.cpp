// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Read directory metadata and bounded safetensors views. The selected drafter interprets their names and shapes.
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <string>
#include <vector>

#include "core/interfaces/json_depth.h"
#include "core/modelfile/readers.h"
#include "core/modelfile/safetensors.h"
#include "core/os/path.h"

namespace flyx::modelfile {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

using os::from_path;
using os::to_path;

// The block drafters a config.json names by its architecture, and the kind each reads as (draft_config).
constexpr std::pair<std::string_view, std::string_view> kDrafterArchitectures[] = {
    {"DFlash2DraftModel", "dflash2"},
    {"DFlashDraftModel", "dflash"},
    {"Qwen3DSparkModel", "dspark"},
    {"DSparkDraftModel", "dspark"},
    {"DSpineDraftModel", "dspine"},
    {"LlamaForCausalLMEagle4", "eagle4"},
};

std::string architectures_kind(const std::vector<std::string>& architectures) {
  for (const std::string& a : architectures)
    for (const auto& [architecture, kind] : kDrafterArchitectures)
      if (a == architecture) return std::string(kind);
  return "";
}

// The block drafter a config.json is: by its architecture, else speculators' type ("dflash2"); "" for none.
std::string drafter_config_kind(const json& sc) {
  if (!sc.is_object()) return "";
  std::vector<std::string> archs;
  const auto it = sc.find("architectures");
  if (it != sc.end() && it->is_array()) {
    for (const auto& a : *it)
      if (a.is_string()) archs.push_back(a.get<std::string>());
  }
  const std::string kind = architectures_kind(archs);
  return !kind.empty() ? kind : sc.value("speculators_model_type", "") == "dflash2" ? "dflash2" : "";
}

// A drafter directory's config.json (at most 16 MiB, nested within json_depth_within).
bool read_config_json(const fs::path& root, const std::string& dir, json* sc, std::string* err) {
  return read_bounded_json_file(root / "config.json", dir + ": config.json", interfaces::kMaxConfigBytes, sc, err);
}

}  // namespace

std::string drafter_dir_kind(const std::string& dir, const PathAllowFn& allow_path) {
  try {
    const fs::path root = to_path(dir);
    if (allow_path && (!allow_path(dir) || !allow_path(from_path(root / "config.json")))) return "";
    json sc;
    std::string err;
    return read_config_json(root, dir, &sc, &err) ? drafter_config_kind(sc) : "";
  } catch (const std::exception&) {  // a config.json that is no JSON
    return "";
  }
}

bool is_drafter_dir(const std::string& path, const PathAllowFn& allow_path) {
  const fs::path root = to_path(path);
  const fs::path cfg = root / "config.json";
  if (allow_path && (!allow_path(path) || !allow_path(from_path(cfg)))) return false;
  std::error_code ec;
  return fs::is_directory(root, ec) && fs::is_regular_file(cfg, ec);
}

bool read_drafter_dir(const std::string& dir, std::vector<std::unique_ptr<os::MappedFile>>* maps,
                      ModelFile::Contents* out, std::string* err, const PathAllowFn& allow_path) {
  const fs::path root = to_path(dir);
  if (allow_path && !allow_path(dir))
    return *err = dir + ": path is not allowed by remote path policy", false;
  if (allow_path && !allow_path(from_path(root / "config.json")))
    return *err = from_path(root / "config.json") + ": path is not allowed by remote path policy", false;
  if (!verify_path_contained(root, root / "config.json", dir + ": config.json", err)) return false;
  std::vector<fs::path> shards;
  std::error_code ec;
  for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec))
    if (it->path().extension() == ".safetensors") shards.push_back(it->path());
  std::sort(shards.begin(), shards.end());
  if (shards.empty()) return *err = dir + ": no *.safetensors beside its config.json", false;
  for (const fs::path& shard : shards) {
    if (allow_path && !allow_path(from_path(shard)))
      return *err = from_path(shard) + ": path is not allowed by remote path policy", false;
    if (!verify_path_contained(root, shard, from_path(shard), err)) return false;
  }
  try {
    json sc;
    if (!read_config_json(root, dir, &sc, err)) return false;
    const std::string kind = drafter_config_kind(sc);
    if (kind.empty()) return *err = dir + ": unsupported drafter architecture", false;
    const bool speculators = sc.contains("transformer_layer_config") && !sc.contains("dflash_config");
    const json& dims = speculators ? sc.at("transformer_layer_config") : sc;
    json target = {{"layers", sc.value("num_target_layers", json())}};
    for (const auto [key, field] : {std::pair{"hidden_size", "hidden"}, {"vocab_size", "vocab"}})
      if (dims.contains(key)) target[field] = dims[key];
    if (speculators) {
      for (const auto [key, field] : {std::pair{"target_hidden_size", "hidden"}, {"draft_vocab_size", "vocab"}})
        if (sc.contains(key) && sc[key].is_number_integer() && sc[key] != 0) target[field] = sc[key];
    }
    *out = {};
    out->arch = "drafter";
    out->header = {{"arch", "drafter"}, {"kind", "drafter"}, {"draft", {{"kind", kind}, {"target", target}}},
                   {"source", {{"draft", from_path(root.filename().empty() ? root.parent_path().filename() : root.filename())}}}};
    out->directory_config = std::move(sc);
    for (const fs::path& shard : shards) {
      auto map = std::make_unique<os::MappedFile>();
      const std::string shard_path = from_path(shard);
      if (!map->open(shard_path, err)) return false;
      std::vector<SafetensorsEntry> entries;
      if (!read_safetensors_shard(*map, shard_path, &entries, err)) return false;
      for (auto& e : entries) {
        if (!out->index.emplace(e.name, out->tensors.size()).second)
          return *err = dir + ": duplicate tensor " + shown_name(e.name), false;
        out->names.push_back(std::move(e.name));
        out->tensors.push_back(e.view);
      }
      maps->push_back(std::move(map));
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
  return modelfile::architectures_kind(architectures);
}

}  // namespace flyx
