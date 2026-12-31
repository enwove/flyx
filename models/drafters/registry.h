// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unified speculative drafter discovery, attachment, and program-node emission shared across
// all target model architectures. Any architecture supplies a TargetSpec (and optional MtpHooks)
// to automatically support its block drafter (DFlash2: .flyx / HF safetensors / arch="dflash" GGUF; DSpark: DeepSpec's
// safetensors or .flyx as DFlash2's block, llama.cpp's DSpark GGUF as its own; DSpine: .flyx / HF safetensors) and MTP.
// EAGLE-4 (.flyx / HF safetensors) drafts a step a draft from the same taps.  A model holds one drafter of the
// target's taps (DFlash2's block, DSpine's or EAGLE-4) at most, and llama.cpp's DSpark GGUF beside it (one DSpark of
// either).
#pragma once

#include <optional>
#include <vector>

#include "core/modelfile/modelfile.h"
#include "flyx/backend_abi.h"
#include "models/drafters/dflash2.h"
#include "models/drafters/directory.h"
#include "models/drafters/dspark.h"
#include "models/drafters/dspine.h"
#include "models/drafters/eagle4.h"
#include "models/drafters/target.h"
#include "models/model.h"

namespace flyx::models::drafters {

class DrafterRegistry {
 public:
  // Inspect embedded drafters in `file` and claim any drafter companions: a companion made for another model is
  // refused here, chosen or not; what a claimed drafter's own config says is read when it is chosen (below).
  // `unclaimed` gets the companions that are neither a drafter nor a LoRA adapter (find_lora reads it): a vision
  // projector (vision::find_projector), or a file the model does not take.  Null: the family reads nothing else, and
  // such a file is refused here.
  void scan(const ModelFile& file, const TargetSpec& target, const MtpHooks* mtp, std::vector<int>* unclaimed);

  const DrafterSources& sources() const { return sources_; }
  int mtp_companion() const { return mtp_companion_; }

  // Validate specs of chosen drafters before target tensor binding (refuses bad configs early).
  void validate_selected(const ModelFile& file, const std::vector<Drafter>& selected, const TargetSpec& target);

  // Build blocks for `kind` (kMtp, or the block drafter's) in `T`, returning the drafter block index and what it
  // drafts a round (DrafterReach).
  int attach(Drafter kind, const ModelFile& file, Tables& T, const TargetSpec& target, const MtpHooks* mtp,
             DrafterReach* reach);

  // Emit FLYX_NODE_TAP nodes for drafters that tap the pre-layer input (0-based visit index, e.g., DSpark).
  void emit_pre_visit_taps(std::vector<flyx_node>* p, int visit_0based) const;

  // Emit FLYX_NODE_TAP nodes for drafters that tap after 1-based layer `layer_1based` (DFlash2).
  // When `target.has_post_norm_tap` is false, `layer_1based == target.layers` emits post-output_norm taps (FLYX_TAP_NORMED);
  // architectures with a final residual mix set `has_post_norm_tap = true` and call emit_post_norm_taps() after it.
  // On a target with hyper-connections (`target.hc_taps`) the tapped drafter's taps of the layers before the last
  // are emit_block_input_taps()'s instead.
  void emit_taps(std::vector<flyx_node>* p, int layer_1based) const;

  // Hyper-connections (`target.hc_taps`): after 0-based layer `layer_0based`'s read (its attention's MIX phase), emit
  // the tapped drafter's taps of the layers before it, a plain copy of the read's mixed rows, the layer's block input
  // (the tap after layer layer_0based - 1, as SGLang's Qwen4 capture gives a DFlash2 drafter it trains).
  void emit_block_input_taps(std::vector<flyx_node>* p, int layer_0based) const;

  // Emit FLYX_NODE_TAP nodes (FLYX_TAP_NORMED: post output_norm) for taps equal to `n_layers` (DFlash2 and DSpark).
  void emit_post_norm_taps(std::vector<flyx_node>* p, int n_layers) const;

  // Emit FLYX_NODE_CONTEXT nodes for all attached drafters managed by this registry (MTP, the block drafter).
  void emit_contexts(std::vector<flyx_node>* p) const;

 private:
  // Each drafter's spec, read once: the block slot's (DFlash2's block: DFlash2, DSpark; or DSpine's) and llama.cpp's
  // DSpark GGUF beside it.
  const DFlash2Spec& ensure_dflash2_spec(const ModelFile& file, const TargetSpec& target);
  const DSpineSpec& ensure_dspine_spec(const ModelFile& file, const TargetSpec& target);
  const Eagle4Spec& ensure_eagle4_spec(const ModelFile& file, const TargetSpec& target);
  const DSparkSpec& ensure_dspark_spec(const ModelFile& file, const TargetSpec& target);

  std::optional<DirectoryDraft> directory_;
  DrafterSources sources_{};
  int mtp_companion_ = -1;
  int block_companion_ = -1;   // the companion holding the tapped drafter (DFlash2's block, DSpine, EAGLE-4), -1: the
                               // model file
  int dspark_companion_ = -1;  // the companion holding llama.cpp's DSpark GGUF
  std::optional<DFlash2Spec> dflash2_spec_;
  std::optional<DSpineSpec> dspine_spec_;
  std::optional<Eagle4Spec> eagle4_spec_;
  std::optional<DSparkSpec> dspark_spec_;

  int target_layers_ = 0;
  bool explicit_post_norm_ = false;
  bool hc_taps_ = false;
  struct BlockTaps {
    int block = -1;
    std::vector<int> taps;
    void emit(std::vector<flyx_node>* p, int position, int flags) const;
  };
  BlockTaps block_, dspark_;  // the tapped drafter's (DFlash2's block, DSpine's, EAGLE-4's), llama.cpp's DSpark GGUF
  std::vector<int> context_blocks_;
};

}  // namespace flyx::models::drafters
