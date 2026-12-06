// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "core/interfaces/layer_work.h"
#include "models/model.h"

namespace flyx::models::qwen4exp {
inline constexpr char kPleTable[] = "per_layer_token_embd.weight";
std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& options, std::string* err);

// Lookup for the bundled per-expert routing count priors (Qwen3.8-Flash-Next, Qwen4-35B-A3B) by router FNV-1a
// fingerprint and expert count.
std::span<const uint16_t> default_expert_scores(uint64_t router, size_t experts);
}  // namespace flyx::models::qwen4exp
