// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// An image cut into its encoder's patches, as every VisionAdapter here lays them out: merged patches row by row, each
// its merge x merge patches row by row, a patch its frames, a frame its R, G and B planes.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>

#include "core/interfaces/vision.h"

namespace flyx::models::vision {

// Empties `out` for the image; false with *err where its buffer does not hold the size it says.
inline bool begin_image(const interfaces::RgbImage& img, interfaces::PreparedMedia* out, std::string* err) {
  *out = {};
  if (img.width > 0 && img.height > 0 && img.rgb.size() / 3 >= size_t(img.width) * size_t(img.height)) return true;
  if (err) *err = "invalid RGB image buffer";
  return false;
}

struct PatchGrid {
  int rows = 0, cols = 0;  // merged patches down and across: an embedding each
  int merge = 1;           // patches a side of a merged one
  int patch = 1;           // pixels a side of a patch
  int frames = 1;          // the frames of a patch, all the same image
};

// Writes the grid's patches and what the encoder is told of them: one image, whose patches attend to one another.
// row(y, x, r, g, b): the `patch` pixels from (y, x) on, a value a plane.
template <class Row>
void write_patches(const PatchGrid& g, interfaces::PreparedMedia* out, Row&& row) {
  const int P = g.patch, M = g.merge;
  const size_t plane = size_t(P) * size_t(P), frame = 3 * plane;
  out->n_embeds = g.rows * g.cols;
  out->n_patches = out->n_embeds * M * M;
  out->patch_dim = int32_t(frame) * g.frames;
  out->grid_thw = {1, g.rows * M, g.cols * M};
  out->cu_seqlens = {0, out->n_patches};
  out->patches.resize(size_t(out->n_patches) * size_t(out->patch_dim));
  float* dst = out->patches.data();
  for (int by = 0; by < g.rows; ++by)
    for (int bx = 0; bx < g.cols; ++bx)
      for (int my = 0; my < M; ++my)
        for (int mx = 0; mx < M; ++mx, dst += out->patch_dim) {
          const int y0 = (by * M + my) * P, x0 = (bx * M + mx) * P;
          for (int py = 0; py < P; ++py) {
            float* r = dst + size_t(py) * size_t(P);
            row(y0 + py, x0, r, r + plane, r + 2 * plane);
          }
          for (int t = 1; t < g.frames; ++t) std::memcpy(dst + size_t(t) * frame, dst, frame * sizeof(float));
        }
}

}  // namespace flyx::models::vision
