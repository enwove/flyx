// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared Qwen3-VL / Qwen3.5 / Qwen4 (`qwen3vl_merger`) mmproj GGUF parser and vision block builder.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/interfaces/vision.h"
#include "core/modelfile/modelfile.h"
#include "flyx/backend_abi.h"
#include "models/model.h"

namespace flyx::models::vision {

struct Qwen3VlConfig {
  bool enabled = false;
  int companion = -1;  // companion index holding mmproj GGUF (-1 = embedded)
  int depth = 0;
  int hidden = 0;
  int inter = 0;
  int n_heads = 0;
  int head_dim = 0;
  int patch_size = 16;
  int temporal_patch_size = 2;
  int merge_size = 2;
  int out_hidden = 0;
  double eps = 1e-6;
  double rope_theta = 10000.0;
  float mean[3] = {0.5f, 0.5f, 0.5f};
  float std[3] = {0.5f, 0.5f, 0.5f};
  int64_t min_pixels = 65536;
  int64_t max_pixels = 16777216;
  int32_t image_token_id = -1;
};

struct Qwen3VlBuilt {
  std::unique_ptr<interfaces::VisionAdapter> adapter;
  std::vector<flyx_node> program;
};

bool is_mmproj_header(const nlohmann::json& header);

// The model's vision projector among the files beside it that no drafter claimed (DrafterRegistry::scan), -1: none.
// `takes`: whether a header is a projector this model reads; any other file, or a second projector, is refused.
int find_projector(const ModelFile& file, const std::vector<int>& unclaimed,
                   bool (*takes)(const nlohmann::json& header) = is_mmproj_header);

void read_qwen3vl_mmproj(const nlohmann::json& header, int companion_idx, int target_hidden, Qwen3VlConfig* out,
                         const std::string& what);

Qwen3VlBuilt build_qwen3vl_vision(const ModelFile& file, Tables& T, const Qwen3VlConfig& v, int target_vocab);

}  // namespace flyx::models::vision
