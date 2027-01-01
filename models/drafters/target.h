// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Target model contract and optional MTP hooks handed to models/drafters/ so any model architecture
// can attach arbitrary speculative drafters without duplicating companion parsing or block builders.
#pragma once

#include <functional>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

#include "flyx/backend_abi.h"
#include "models/model.h"

namespace flyx::models::drafters {

// Target model dimensions and block handles shared by all speculative drafters.
struct TargetSpec {
  std::string arch;        // target architecture name as the file reports it ("qwen35", "qwen3", "llama", ...)
  int hidden = 0;          // residual stream width
  int vocab = 0;           // effective (unpadded) vocabulary size
  int vocab_padded = 0;    // storage vocabulary size (0 means same as vocab)
  int layers = 0;          // logical layer / visit count (1..layers are valid tap indices)
  int embed = -1;          // target FLYX_BLOCK_EMBED index (populated before attach)
  int head = -1;           // target FLYX_BLOCK_HEAD index (populated before attach)
  float softcap = 0.0f;    // target logit softcap (default fallback for drafters without explicit key)
  bool gguf = false;       // true when the target model was opened from GGUF
  bool has_post_norm_tap = false;  // architecture calls emit_post_norm_taps() after its own final residual mix
  bool dspark_taps = false;        // architecture's programs give a DSpark drafter its taps: emit_pre_visit_taps()
                                   // before every layer and emit_post_norm_taps(); without them it drafts from
                                   // rows nothing wrote, so its file is refused
  bool block_taps = true;          // architecture's programs give a drafter of the target's taps (DFlash2's block,
                                   // DFlash's, DSpine's, EAGLE-4) its taps: emit_taps() after the layers; without
                                   // them its drafter, in the model file or beside it, is refused
  bool hc_taps = false;            // architecture carries multi-stream Hyper-Connection state across layers: DSpark's
                                   // pre-layer taps read the mean across streams (FLYX_TAP_HC_MEAN), and the tapped
                                   // drafter's (DFlash2's block, DSpine, EAGLE-4) are the next layer's block input,
                                   // emitted by the architecture's emit_block_input_taps() after that layer's read
                                   // (the attention's MIX: its mixed rows), what SGLang's Qwen4 capture trains them on

  int padded_vocab() const { return vocab_padded > 0 ? vocab_padded : vocab; }
};

// Block handles returned by an architecture's MTP layer builder (MtpHooks::build_blocks).
struct MtpLayerBlocks {
  int attn = -1;
  int mlp = -1;      // FLYX_BLOCK_MLP or FLYX_BLOCK_MOE
  int embed = -1;    // -1 borrows target.embed
  int head = -1;     // -1 borrows target.head
  int hc_attn = -1;  // >= 0 when MtpHooks::has_hc
  int hc_ffn = -1;   // >= 0 when MtpHooks::has_hc
  int hc_head = -1;  // >= 0 when MtpHooks::has_hc
  // Without hyper-connections: the side rows its MoE routes from (routed_from_side), side_norm(x0), x0 the layer's
  // rows after its fc (flyx_mtp_block::has_side, NemoChonk Nano's MTP).
  bool has_side = false;
  flyx_norm side_norm = kNoNorm;
  // Its MoE's routed experts an expert layer of their own (flyx_mtp_block::expert_layer; the models' choice:
  // drafter_tree.h mtp_experts_apart).
  bool expert_layer = false;
};

// Optional architecture callbacks for targets that can host an embedded or sidecar-GGUF MTP layer.
struct MtpHooks {
  bool embedded = false;   // target model file itself contains an MTP layer
  bool has_hc = false;     // MTP layer carries multi-stream HC state (streams * hidden ring width, hc_attn/ffn/head)
  int streams = 1;         // Hyper-Connection stream count when has_hc is true
  bool has_norm = true;    // false when hc_head replaces mtp.norm
  double norm_offset = 0.0;
  double eps = 1e-6;
  // Maps canonical MTP top-level names ("mtp.fc", "mtp.norm_emb", "mtp.norm_hidden", "mtp.norm")
  // to file or companion tensor names (`companion == -1` for embedded MTP).
  std::function<std::string(const std::string& canonical, int companion)> tensor_name;
  // Builds the MTP layer's blocks in Tables (its attention and FFN; HC / dedicated embed and head where it has them).
  std::function<MtpLayerBlocks(int companion)> build_blocks;
  // An architecture whose MTP drafter is a block of its own (Gemma 4's assistant) sets these instead of tensor_name
  // and a builder above: whether a companion file's header is its drafter (throwing on one made for another model),
  // and the drafter block built from that companion.
  std::function<bool(const nlohmann::json& companion_header)> claims;
  std::function<int(int companion)> build;
};

}  // namespace flyx::models::drafters
