// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk (Mistral 5: Nano and Flash) from llama.cpp's GGUF layout: a wide residual of a few streams read and
// written by static weights, gated delta products and NoPE MQA attention with DeepSeek's lightning indexer as mixers,
// dense squared-ReLU FFNs and latent experts routed from a side read, and its MTP layer (in the model file, or an
// mtp-*.gguf beside it), as blocks and programs.  No device code here; backends decide how each block runs.
#pragma once

#include <memory>
#include <string>

#include "models/model.h"

namespace flyx::models::nemochonk {

// The model in `file` (and its MTP layer, where `o` asks for it).
std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err);

}  // namespace flyx::models::nemochonk
