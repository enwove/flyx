// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Meta's Muse Glimmer 1.5 (arch "muse-glimmer") from llama.cpp's GGUF file, its vision encoder from the mmproj GGUF
// beside it (projector type "muse-glimmer-1.5", --mmproj).  Every layer is attention and a SiLU GLU MLP, each between
// RMSNorms on either side ("sandwich" norms).  Three of every four layers slide over a window with rotary; the fourth
// attends to the whole context with no rotary at all (NoPE).  q and k RMS-normed per head without a weight, q then
// scaled; attention's output gated by the sigmoid of a projection of its own (gate_proj).  The embedding RMS-normed
// without a weight, the head untied, its logits scaled, then softcapped.  The vision encoder: a ViT of windowed and
// global layers, its patches' features merged 2 x 2 and projected by three linears into the model's width.  What each
// file holds: muse_glimmer.cpp.  Its drafters: a DFlash2 GGUF beside it (llama.cpp's arch "dflash"), else prompt
// lookup (the engine's).
#pragma once

#include <memory>
#include <string>

#include "models/model.h"

namespace flyx::models::muse_glimmer {

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err);

}  // namespace flyx::models::muse_glimmer
