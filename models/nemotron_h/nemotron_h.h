// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NVIDIA's Nemotron-H with routed experts (GGUF arch "nemotron_h_moe": Nemotron-3 Nano, Nemotron-Cascade) from its
// GGUF file: each of the file's layers is one sublayer with its own norm, a Mamba-2 mixer, an attention without a
// rotary or a sparse mixture of gateless experts (flyx_moe_act FLYX_MOE_RELU2) beside a shared one, in the order its
// per-layer counts say.  One drafter: prompt lookup (the engine's).
#pragma once

#include <memory>
#include <string>

#include "models/model.h"

namespace flyx::models::nemotron_h {

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err);

}  // namespace flyx::models::nemotron_h
