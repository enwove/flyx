// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Mistral 3's Pixtral vision tower (NemoChonk, Mistral 5's) as llama.cpp's mmproj GGUF files hold it
// (clip.projector_type "pixtral"): its description and program (docs/models.md) and the adapter that feeds it
// as mistral_common does (models/vision/mistral_image.h).  The text model whose checkpoints come with this tower
// (NemoChonk's) claims the mmproj among its companions in its open(), as Inkling-2 claims its projector:
//
//   std::vector<int> unclaimed;
//   drafters_reg_.scan(file, target, nullptr, &unclaimed);  // its drafters' files first
//   int projector = -1;
//   for (int i : unclaimed) {
//     if (is_lora_companion(file, i)) continue;  // find_lora's
//     if (!vision::is_pixtral_mmproj(file.header().at("companions").at(size_t(i))))
//       return *err = "companion file " + std::to_string(i + 1) + ": not a drafter or vision projector it takes", false;
//     if (projector >= 0) return *err = "a second vision projector", false;
//     projector = i;
//   }
//   ...  // its own blocks, after tables_.set_activations
//   if (o.vision && projector >= 0) {  // ModelOptions::vision: --no-vision leaves a given projector unread
//     auto v = vision::build_pixtral_vision(file, tables_, projector, {hidden, vocab});  // throws with the reason
//     set_vision(std::move(v.adapter), std::move(v.program));
//   }
//   finish(hidden, vocab);
//
// with its entry in models/model.cpp's kArchitectures marked vision, so a Hub repository's mmproj is fetched beside it.
// [IMG_BREAK] and [IMG_END] are prompt tokens the text model embeds itself (its own token_embd rows; the mmproj's
// v.token_embd.img_break, a copy of the row, is not read); only the [IMG] tokens take the tower's embeddings, at the
// prepared image's embed_offsets.  Positions stay the text model's 1D ones.
#pragma once

#include <array>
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

// What the text model gives its tower: its embedding width (the projector's output must be it), its vocabulary, and
// the ids of [IMG], [IMG_BREAK] and [IMG_END] (Tekken's 10, 12 and 13).
struct PixtralTarget {
  int hidden = 0;
  int vocab = 0;
  int32_t image_token = 10, break_token = 12, end_token = 13;
};

// Whether a companion file's header is an mmproj of the Pixtral family (clip.projector_type "pixtral"), which
// read_pixtral_mmproj then takes or refuses.
bool is_pixtral_mmproj(const nlohmann::json& header);

// The tower an mmproj describes.
struct PixtralConfig {
  int layers = 0, hidden = 0, inter = 0, heads = 0, head_dim = 0;
  int patch_size = 0, merge_size = 0;
  int max_image_size = 0;  // the longest edge an image keeps (clip.vision.preproc_image_size, else image_size)
  int out_hidden = 0;      // clip.vision.projection_dim
  double eps = 1e-5, theta = 10000;
  std::array<float, 3> mean{}, std{};
};

// Its config, throwing with the reason for a file this tower does not run: another projector, a Pixtral without
// Mistral 3's patch merger and its RMSNorm (Pixtral-12B's), a merge other than 2 x 2, a feed-forward that is not
// gated SiLU, a projection to another width than the text model's (another model's projector, Mistral Small 3.x's),
// dimensions out of range.  `names`: the file's tensors, by its own names.
PixtralConfig read_pixtral_mmproj(const nlohmann::json& header, const std::vector<std::string>& names,
                                  const PixtralTarget& target);

struct PixtralVision {
  std::unique_ptr<interfaces::VisionAdapter> adapter;
  std::vector<flyx_node> program;
};

// The tower's blocks in T, its program and its adapter, from an mmproj's header and its tensors' names (`names`, every
// one of which the tower reads, or it throws: no tensor of the file is passed over but the img_break row), the
// tensors in T under name(their name).
PixtralVision build_pixtral_vision(const nlohmann::json& header, const std::vector<std::string>& names, Tables& T,
                                   const Tables::NameFn& name, const PixtralTarget& target);
// The same for companion `companion` of `file` (its header, its tensors under ModelFile::companion_name).
PixtralVision build_pixtral_vision(const ModelFile& file, Tables& T, int companion, const PixtralTarget& target);

}  // namespace flyx::models::vision
