// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A model opened from its files, as the model-layer tests open one.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"

namespace flyx::test {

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

}  // namespace flyx::test
