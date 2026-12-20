// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Reusable image preprocessing utilities and VisionAdapter implementations
// shared across multimodal architectures under models/.  Plain C++, zero CUDA.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/vision.h"

namespace flyx::models::vision {

// Separable bicubic resize (Keys cubic a = -0.5 with antialiasing filter support
// when downsampling, matching PIL/PyTorch BICUBIC resampling) on RGB888 images.
// Returns float32 RGB in [0, 255] of size [dst_h * dst_w * 3].
std::vector<float> resize_bicubic_rgb(const uint8_t* src, int sw, int sh, int dw, int dh, bool byte_output = false);
// The same with the Lanczos kernel of three lobes (PIL's LANCZOS: sinc(x) sinc(x / 3) for |x| < 3).
std::vector<float> resize_lanczos_rgb(const uint8_t* src, int sw, int sh, int dw, int dh, bool byte_output = false);

// Muse Glimmer's grid of factor x factor pixel cells for an h x w image (Hugging Face's MuseGlimmerImageProcessor
// smart_resize, factor = patch_size * merge_size), at most max_tokens cells: the image's size in cells, scaled down to
// max_tokens where it is more at the same aspect ratio; each side rounded down or up, of the four grids the one of at
// most max_tokens cells whose aspect ratio is nearest the image's.  Two as near (a nearly square image between two
// square grids): the first in the order smart_resize meets them (CPython's set order of the candidate pairs), as it
// keeps.
bool muse_glimmer_grid(int h, int w, int factor, int max_tokens, int* cells_h, int* cells_w, std::string* err);

// Qwen-VL / Qwen3.5 / Qwen3.8 aspect-preserving smart resize: rounds dimensions
// to multiples of `factor` (= patch_size * merge_size) while keeping total pixels
// within [min_pixels, max_pixels] and aspect ratio <= 200.
bool smart_resize_dims(int h, int w, int factor, int64_t min_pixels, int64_t max_pixels,
                       int* out_h, int* out_w, std::string* err);

// Configuration for Qwen3-VL / Qwen3.5 / Qwen3.8 VisionAdapter.
struct Qwen35VisionParams {
  int patch_size = 16;
  int temporal_patch_size = 2;
  int merge_size = 2;
  int out_hidden = 0;
  int32_t placeholder_token = -1;
  int64_t min_pixels = 65536;     // 256 x 256 (shortest_edge in preprocessor_config.json)
  int64_t max_pixels = 16777216;  // 4096 x 4096 (longest_edge in preprocessor_config.json)
  float image_mean[3] = {0.5f, 0.5f, 0.5f};
  float image_std[3] = {0.5f, 0.5f, 0.5f};
};

// VisionAdapter for the Qwen3-VL / Qwen3.5 / Qwen3.8 family:
//   - Smart resize (multiple of patch_size * merge_size = 32) + bicubic resample
//   - Spatial-merge block patch packing [t=0: c,ph,pw | t=1: c,ph,pw]
//   - 3D MRoPE coordinate construction (T, H, W) + decode scalar rope_delta
class Qwen35VisionAdapter final : public interfaces::VisionAdapter {
 public:
  explicit Qwen35VisionAdapter(const Qwen35VisionParams& params) : p_(params) {}
  const char* name() const override { return "qwen35_vit"; }
  int32_t placeholder_token() const override { return p_.placeholder_token; }
  int32_t out_hidden() const override { return p_.out_hidden; }
  // max_pixels in merged patches and in patches: smart_resize_dims keeps every image within it.
  int32_t max_tokens() const override;
  int32_t max_patches() const override;
  bool preprocess(const interfaces::RgbImage& img, int max_tokens_budget,
                  interfaces::PreparedMedia* out, std::string* err) const override;
  interfaces::PromptPositions build_positions(std::span<const int32_t> tokens,
                                              std::span<const interfaces::MediaSpan> spans) const override;

 private:
  Qwen35VisionParams p_;
};

struct MuseGlimmerVisionParams {
  int patch_size = 14, merge_size = 2, out_hidden = 0;
  int max_tokens = 4096;  // the most image tokens (merged patches) an image takes
  int32_t patch_token = -1, start_token = -1, end_token = -1;  // <|patch|>, <|image_start|>, <|image_end|>
  std::array<float, 3> mean{0.5f, 0.5f, 0.5f}, std{0.5f, 0.5f, 0.5f};
};

// VisionAdapter for Muse Glimmer: the grid muse_glimmer_grid picks, a Lanczos resample to it (8-bit), patches in
// spatial-merge order, each its two frames [t=0: c, ph, pw | t=1: the same]; the template's <|patch|> becomes
// <|image_start|>, a <|patch|> for each merged patch (its embedding) and <|image_end|>; 1D positions.
class MuseGlimmerVisionAdapter final : public interfaces::VisionAdapter {
 public:
  explicit MuseGlimmerVisionAdapter(MuseGlimmerVisionParams params) : p_(params) {}
  const char* name() const override { return "muse_glimmer_vit"; }
  int32_t placeholder_token() const override { return p_.patch_token; }
  int32_t out_hidden() const override { return p_.out_hidden; }
  int32_t max_tokens() const override { return p_.max_tokens; }  // its grid's cells, merged patches
  int32_t max_patches() const override;
  bool preprocess(const interfaces::RgbImage& img, int max_tokens_budget, interfaces::PreparedMedia* out,
                  std::string* err) const override;
  interfaces::PromptPositions build_positions(std::span<const int32_t>, std::span<const interfaces::MediaSpan>)
      const override { return {}; }

 private:
  MuseGlimmerVisionParams p_;
};

struct Inkling2VisionParams {
  int patch_size, merge_size, out_hidden, placeholder_token;
  std::array<float, 3> mean, std;
};

class Inkling2VisionAdapter final : public interfaces::VisionAdapter {
 public:
  // The most tiles (merged patches) an image takes at a budget of 0, the model's default.
  static constexpr int kMaxTokens = 4096;
  explicit Inkling2VisionAdapter(Inkling2VisionParams params) : p_(params) {}
  const char* name() const override { return "inkling2v"; }
  interfaces::AlphaBackground alpha_background() const override { return {204, 153, 8}; }
  int32_t placeholder_token() const override { return p_.placeholder_token; }
  int32_t out_hidden() const override { return p_.out_hidden; }
  int32_t max_tokens() const override { return kMaxTokens; }
  int32_t max_patches() const override;
  bool preprocess(const interfaces::RgbImage& img, int max_tokens_budget, interfaces::PreparedMedia* out,
                  std::string* err) const override;
  interfaces::PromptPositions build_positions(std::span<const int32_t>, std::span<const interfaces::MediaSpan>)
      const override { return {}; }

 private:
  Inkling2VisionParams p_;
};

}  // namespace flyx::models::vision
