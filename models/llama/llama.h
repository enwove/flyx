// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The Llama family's dense decoders (attention layers, SwiGLU MLPs) as blocks
// and programs: Llama itself (arch "llama": MiniCPM5) and Qwen3 (arch "qwen3"),
// which adds per-head q/k norms.  Written only from block kinds the backends
// already run: Qwen3 changed no backend (stage 3); Llama's
// attention names no q/k norm, which the backends take as none.  One drafter:
// DV, in a Llama .flyx file (models/dv.h).
#pragma once

#include <memory>
#include <string>

#include "core/interfaces/layer_work.h"
#include "models/model.h"

namespace flyx::models::llama {

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err);

// One dense decoder layer's dimensions for layer_work below.
struct LlamaLayerDims {
  int hidden = 0;
  int inter = 0;
  int n_heads = 0;
  int n_kv = 0;
  int head_dim = 0;
  int sliding_window = 0;  // 0: full causal context
};

// Plain GQA (+ optional sliding window) attention + dense FFN work for r rows
// from position p: exact full-causal pairs r*p + r*(r+1)/2 for FLOPs (windowed
// pairs inside the window only), tiled VRAM reads from the kernel's q tile
// (never pairs times logical pair bytes), disjoint GPU/CPU pair splits, and a
// single newly-produced-KV write-back.
interfaces::LayerWork llama_layer_work(const interfaces::LayerWorkInput& in, const LlamaLayerDims& dims);

}  // namespace flyx::models::llama
