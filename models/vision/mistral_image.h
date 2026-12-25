// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Mistral's image preprocessing for Pixtral-family vision towers (mistral_common's image encoder, the reference
// NemoChonk's checkpoints were trained and are served with): the size rule, an area resize with the arithmetic of
// OpenCV's INTER_AREA on float32 pixels, the CLIP normalization in float32, and the token layout of an image,
// [IMG] x cols + [IMG_BREAK] a merged row, the last token [IMG_END].  Plain C++, zero CUDA.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "core/interfaces/vision.h"

namespace flyx::models::vision {

// An RGB888 image [sh, sw, 3] as float32 pixels [dh, dw, 3], resized the way cv::resize(image as float32, (dw, dh),
// INTER_AREA) resizes it, value for value: the same image when the sizes agree; else, where neither axis grows, each
// destination cell the mean of the source cells it covers (integer factors: a plain block sum times 1 / area; others:
// OpenCV's table of fractional overlaps), else two taps an axis whose weights are the cells' overlaps (its linear path
// in area mode).  Every product and sum rounds to float32 in OpenCV's order, so the values are its bits.
std::vector<float> resize_area_rgb(const uint8_t* src, int sw, int sh, int dw, int dh);

// The token grid of a w x h image under Mistral's rule at long edge `long_edge`: an image whose longer side passes it
// is scaled to it (each side w / ratio rounded half to even, at least 1, ratio = max(w, h) / long_edge in double), then
// each side takes whole tiles (tile = patch_size * merge_size pixels) to cover it.
struct MistralGrid {
  int cols = 0, rows = 0;  // merged tokens across and down: the image is resized to cols * tile x rows * tile
};
MistralGrid mistral_image_grid(int w, int h, int long_edge, int tile);

struct MistralVisionParams {
  int patch_size = 14;
  int merge_size = 2;
  int max_image_size = 1540;  // the longest edge an image keeps (mistral_common's max_image_size)
  int out_hidden = 0;         // the text model's embedding width
  int32_t image_token = 10;   // [IMG]: a merged patch's embedding
  int32_t break_token = 12;   // [IMG_BREAK]: ends a row of them
  int32_t end_token = 13;     // [IMG_END]: ends the image (in place of its last row's break)
  std::array<float, 3> mean{}, std{};  // per RGB channel, applied to v / 255 in float32
};

// The VisionAdapter of a Pixtral-family vision tower fed as mistral_common feeds it.  An image becomes rows x cols
// merged tokens, [IMG] each, with an [IMG_BREAK] after every row but the last, which ends with [IMG_END]: rows *
// (cols + 1) prompt tokens, rows * cols embeddings (embed_offsets name the [IMG] tokens; the markers keep the text
// model's own embeddings).  Its patches go in spatial-merge block order, each patch's values (channel, y, x).
// Positions are the text model's 1D ones.  A budget counts the image's prompt tokens, markers included: an image
// over it is encoded at the longest long edge (at most max_image_size, Mistral's rule at it) whose grid fits, else
// at one merged token.
class MistralVisionAdapter final : public interfaces::VisionAdapter {
 public:
  explicit MistralVisionAdapter(const MistralVisionParams& params) : p_(params) {}
  const char* name() const override { return "pixtral"; }
  int32_t placeholder_token() const override { return p_.image_token; }
  int32_t out_hidden() const override { return p_.out_hidden; }
  // An image of max_image_size on both sides: the most rows and columns the size rule gives.  A budget counts prompt
  // tokens, so max_tokens does too, the markers included.
  int32_t max_tokens() const override;
  int32_t max_patches() const override;
  bool preprocess(const interfaces::RgbImage& img, int max_tokens_budget, interfaces::PreparedMedia* out,
                  std::string* err) const override;
  interfaces::PromptPositions build_positions(std::span<const int32_t>, std::span<const interfaces::MediaSpan>)
      const override {
    return {};
  }
  // The grid preprocess gives a w x h image under budget (0: none), and the prompt tokens of a grid.
  MistralGrid grid(int w, int h, int max_tokens_budget) const;
  static int64_t tokens_of(MistralGrid g) { return int64_t(g.rows) * (int64_t(g.cols) + 1); }
  const MistralVisionParams& params() const { return p_; }

 private:
  MistralVisionParams p_;
};

}  // namespace flyx::models::vision
