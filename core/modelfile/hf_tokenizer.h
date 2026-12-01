// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-C++ Hugging Face tokenizer.json (+ tokenizer_config.json, chat_template.jinja, generation_config.json)
// loader for direct HF safetensors model directories.
#pragma once

#include <filesystem>
#include <string>

#include "core/modelfile/modelfile.h"
#include "nlohmann/json.hpp"

namespace flyx::modelfile {

// Loads tokenizer tables, chat template, and generation metadata from a Hugging Face model directory into `out`.
// Validates the exact normalizer, pre-tokenizer, BPE model, and post-processor pipeline so unsupported tokenizers
// fail cleanly rather than silently mis-tokenizing.
bool read_hf_tokenizer(const std::filesystem::path& root, const std::string& dir, const nlohmann::json& text_cfg,
                       ModelFile::Contents* out, std::string* err, const PathAllowFn& allow_path = {});

}  // namespace flyx::modelfile
