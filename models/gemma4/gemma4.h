// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Google's Gemma 4 (arch "gemma4") from llama.cpp's GGUF file or a .flyx file of python/convert's: the dense
// gemma-4-31B and gemma-4-12B; 26B-A4B, with experts beside every layer's MLP; E2B and E4B, with an input of their
// own for every layer and their last layers reading an earlier layer's K/V.  Every layer is attention and a GELU
// (tanh) MLP, each between RMSNorms on either side ("sandwich" norms), and its output times a learned scalar.  Most
// layers slide over a window; the others attend to the whole context with heads of their own width and
// proportional rotary, v k's projection where the model has none (attention_k_eq_v; E2B and E4B project it).  Each
// kind's rotary dims and theta are as the file gives them.  q and k RMS-normed per head with weights, v without,
// q.k unscaled; the embedding times sqrt(hidden), tied to the head, whose logits are softcapped.  What each file
// holds: gemma4.cpp.  Its drafters: its assistant beside it (models/gemma4/assistant.h, --drafter mtp), and prompt
// lookup (the engine's).
#pragma once

#include <memory>
#include <string>

#include "models/model.h"

namespace flyx::models::gemma4 {

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err);

}  // namespace flyx::models::gemma4
