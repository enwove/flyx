// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gemma 4's assistant (google/gemma-4-*-it-assistant: transformers' Gemma4AssistantForCausalLM and
// Gemma4UnifiedAssistantForCausalLM) beside its target, as the target's MTP drafter (backend_abi.h
// flyx_kv_shared_mtp_block): a drafter directory, its config.json and safetensors (core/modelfile/drafter_dir.cpp), or
// llama.cpp's GGUF of it (arch "gemma4-assistant": unsloth ships them as MTP/mtp-*.gguf beside the model's).
#pragma once
#include <nlohmann/json.hpp>

#include "core/modelfile/modelfile.h"
#include "models/drafters/target.h"
#include "models/model.h"

namespace flyx::models::gemma4 {

// The K/V a layer of the assistant reads: its target's last layer of that kind's, and the heads and rotary that
// layer wrote it with.
struct TargetKv {
  int state = -1;  // -1: the target has no layer of the kind
  int n_kv = 0, head_dim = 0, rot_dim = 0;
  double theta = 0;
};

// What the assistant reads of its target beside drafters::TargetSpec's width, vocabulary, embedding and head.
struct AssistantTarget {
  TargetKv sliding, full;
  int window = 0;  // the target's sliding window
};

// Whether a companion file is a Gemma 4 assistant; throws on one made for a target of another width or vocabulary.
bool is_assistant(const nlohmann::json& companion_header, int target_hidden, int target_vocab);

// The drafter block, its layers and its ring's state in T from the companion's config and tensors; throws on an
// assistant that does not read this target's K/V.
int build_assistant(Tables& T, const ModelFile& file, int companion, const drafters::TargetSpec& target,
                    const AssistantTarget& t);

}  // namespace flyx::models::gemma4
