// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "models/model.h"

namespace flyx::models::inkling2 {

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err);

// Lookup for Inkling-2's bundled per-expert routing count prior by router+bias FNV-1a fingerprint.
std::span<const uint16_t> default_expert_scores(uint64_t router, size_t experts);

}  // namespace flyx::models::inkling2
