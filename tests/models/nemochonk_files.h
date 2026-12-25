// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The tiny NemoChonk fixtures tests/e2e/make_nemochonk.py makes, as the model-layer tests open them: each flavour's
// per-block arrays and shapes, the file sets a flavour's golden file lists, and a model opened from its files.
#pragma once

#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "nlohmann/json.hpp"

namespace flyx::test::nemochonk {

// The fixture's flavours: each block's kind as make_nemochonk.py writes it ("M": a gated delta product, "*":
// attention; then "-": a dense FFN, "E": experts, nothing: no FFN).
struct Flavour {
  const char* name;
  std::vector<std::string> blocks;
  int ssm_heads, n_heads, index_heads, experts, experts_used, latent, expert_inter, dense_inter;
  bool bias_on_logits, mtp_side;
  double decay_min;
};
inline const Flavour kFlavours[] = {
    {"nano", {"M-", "M", "*E", "ME", "M", "*E", "ME", "M-"}, 2, 16, 4, 16, 4, 64, 128, 192, false, true, 0.0},
    {"flash", {"M-", "M", "*E", "ME", "ME", "M", "*E", "ME", "M-"}, 4, 32, 8, 24, 6, 96, 160, 224, true, false, -20.0},
};

// A model and the file it maps (declared first: it outlives the model).
struct Opened {
  std::unique_ptr<ModelFile> file = std::make_unique<ModelFile>();
  std::unique_ptr<interfaces::Model> model;
  std::string error;
};

// path's model with its drafter sidecars and its vision projectors beside it.
inline Opened open_files(const std::string& path, const std::vector<std::string>& sidecars = {},
                         const interfaces::ModelOptions& o = {}, const std::vector<std::string>& projectors = {}) {
  Opened r;
  if (!r.file->open(path, &r.error)) return r;
  for (const std::string& s : sidecars)
    if (!r.file->add(s, &r.error, {}, ModelFile::CompanionRole::Drafter)) return r;
  for (const std::string& s : projectors)
    if (!r.file->add(s, &r.error, {}, ModelFile::CompanionRole::Projector)) return r;
  r.model = interfaces::open_model(*r.file, o, &r.error);
  return r;
}

// The files of every set of a flavour's golden file (dir/golden_nemochonk_<flavour>.json): the model's, then its
// sidecars'.
inline std::vector<std::pair<std::string, std::vector<std::string>>> file_sets(const std::string& dir,
                                                                               const Flavour& f) {
  const auto golden = nlohmann::json::parse(std::ifstream(dir + "/golden_nemochonk_" + f.name + ".json"));
  std::vector<std::pair<std::string, std::vector<std::string>>> sets;
  for (const auto& [set, names] : golden.at("files").items()) {
    std::vector<std::string> paths;
    for (const auto& name : names) paths.push_back(dir + "/" + name.get<std::string>());
    sets.emplace_back(set, std::move(paths));
  }
  return sets;
}

}  // namespace flyx::test::nemochonk
