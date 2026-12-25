// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Float64 reference ops for vision encoder blocks (pos_embed bilinear interpolation,
// 2D axial coordinate ordering, windows of patches, bias addition, 2D average pooling, channel-interleaved merges).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::ops {

// Add bias vector b [cols] to each row of y [rows, ld].
inline void add_bias(double* y, int ld, const double* b, int rows, int cols) {
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) y[size_t(r) * ld + c] += b[c];
}

// Patch (h, w) coordinates for all grids in spatial-merge block order:
// for each grid (T, H, W): for t in [0, T), bh in [0, H/m), bw in [0, W/m), mh in [0, m), mw in [0, m):
//   coord = (bh * m + mh, bw * m + mw).
inline void vision_spatial_coords(const int32_t* grid_thw, int n_grids, int merge_size,
                                  std::vector<int32_t>* h_out, std::vector<int32_t>* w_out, bool class_row = false) {
  h_out->clear();
  w_out->clear();
  const int m = std::max(1, merge_size);
  for (int g = 0; g < n_grids; ++g) {
    if (class_row) {
      h_out->push_back(-1);
      w_out->push_back(-1);
    }
    const int T = grid_thw[g * 3 + 0];
    const int H = grid_thw[g * 3 + 1];
    const int W = grid_thw[g * 3 + 2];
    const int bh_n = H / m, bw_n = W / m;
    for (int t = 0; t < T; ++t)
      for (int bh = 0; bh < bh_n; ++bh)
        for (int bw = 0; bw < bw_n; ++bw)
          for (int mh = 0; mh < m; ++mh)
            for (int mw = 0; mw < m; ++mw) {
              h_out->push_back(bh * m + mh);
              w_out->push_back(bw * m + mw);
            }
  }
}

inline bool vision_pos_supported(int mode, bool has_class) {
  return mode == FLYX_VPOS_NONE || mode == FLYX_VPOS_BILINEAR_HALF_PIXEL ||
         (!has_class && (mode == FLYX_VPOS_ADD_FIXED || mode == FLYX_VPOS_BILINEAR_2D ||
                         mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO));
}

// The rows of a windowed ViT attention (flyx_vit_attn_block::window > 0) grouped by window: for each grid in turn,
// its window x window tiles of the patch grid from the top-left corner (partial ones at the right and bottom edges)
// in raster order, each tile's rows in the order the patches are in (spatial-merge order, vision_spatial_coords).
// order[i]: the row at place i of that grouping; bounds: where each tile's rows start in it, and their end.
inline void vision_window_order(const int32_t* grid_thw, int n_grids, int merge_size, int window,
                                std::vector<int32_t>* order, std::vector<int32_t>* bounds) {
  if (window <= 0) throw std::runtime_error("vision windows of no patches");
  order->clear();
  bounds->assign(1, 0);
  const int m = std::max(1, merge_size);
  int first = 0;  // the grid's first row
  for (int g = 0; g < n_grids; ++g) {
    const int T = grid_thw[g * 3 + 0], H = grid_thw[g * 3 + 1], W = grid_thw[g * 3 + 2];
    const int tiles_h = (H + window - 1) / window, tiles_w = (W + window - 1) / window;
    std::vector<std::vector<int32_t>> tiles(size_t(tiles_h) * size_t(tiles_w));
    int row = first;
    for (int t = 0; t < T; ++t) {
      for (auto& tile : tiles) tile.clear();
      for (int bh = 0; bh < H / m; ++bh)
        for (int bw = 0; bw < W / m; ++bw)
          for (int mh = 0; mh < m; ++mh)
            for (int mw = 0; mw < m; ++mw, ++row) {
              const int h = bh * m + mh, w = bw * m + mw;
              tiles[size_t(h / window) * size_t(tiles_w) + size_t(w / window)].push_back(row);
            }
      for (const auto& tile : tiles) {
        order->insert(order->end(), tile.begin(), tile.end());
        bounds->push_back(int32_t(order->size()));
      }
    }
    first = row;
  }
}

// merge_size^2 consecutive rows (a spatial-merge block) as one row of their channels interleaved
// (FLYX_VMERGE_SPATIAL_INTERLEAVE): out[b][c * group + j] = x[b * group + j][c].
inline void vision_interleave_blocks(const double* x, int n_blocks, int group, int hidden, double* out) {
  for (int b = 0; b < n_blocks; ++b)
    for (int j = 0; j < group; ++j)
      for (int c = 0; c < hidden; ++c)
        out[(size_t(b) * hidden + c) * group + j] = x[(size_t(b) * group + j) * hidden + c];
}

// A class row (coordinate -1) turns only where its mode places it: PAIRWISE_WH's one-based coordinates give it zero.
inline bool vision_rope_supported(int mode, bool has_class) {
  return mode == FLYX_VROPE_NONE || mode == FLYX_VROPE_PAIRWISE_WH ||
         (!has_class && (mode == FLYX_VROPE_AXIAL_2D || mode == FLYX_VROPE_PAIRWISE_HW_INTERLEAVED));
}

inline bool vision_merge_supported(int mode) {
  return mode == FLYX_VMERGE_NONE || mode == FLYX_VMERGE_SPATIAL_CONCAT || mode == FLYX_VMERGE_AVG_POOL_2D ||
         mode == FLYX_VMERGE_SPATIAL_INTERLEAVE;
}

// Encoder row boundaries including one class token per image. Input segments count only patches.
inline std::vector<int32_t> vision_class_segments(const flyx_vision_input& in) {
  if (in.n_grids > std::numeric_limits<int32_t>::max() - in.n_patches ||
      (in.n_segs && (in.n_segs != in.n_grids || !in.cu_seqlens || in.cu_seqlens[0] != 0)))
    throw std::runtime_error("vision class tokens require one attention segment per image");
  std::vector<int32_t> bounds{0};
  int patches = 0;
  for (int g = 0; g < in.n_grids; ++g) {
    const int32_t* grid = in.grid_thw + 3 * g;
    if (grid[0] != 1 || grid[1] <= 0 || grid[2] <= 0 || grid[1] > (in.n_patches - patches) / grid[2])
      throw std::runtime_error("invalid image grid for class token");
    patches += grid[1] * grid[2];
    if (in.n_segs && in.cu_seqlens[g + 1] != patches)
      throw std::runtime_error("vision segment does not match image grid");
    bounds.push_back(patches + g + 1);
  }
  if (patches != in.n_patches) throw std::runtime_error("image grid patch count mismatch");
  return bounds;
}

// Bilinearly interpolate learned 2D pos_table [pos_h * pos_w, hidden] (align corners or half-pixel centers)
// to each grid's (H, W) in spatial-merge block order and add into x [n_patches, hidden].  Half-pixel centers past the
// table's edge read its border (clamped) or, zero_pad, nothing there (a tap outside the table weighs 0:
// FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO, torch's grid_sample with padding_mode "zeros").
inline void vision_pos_embed_bilinear_add(double* x, const double* pos_table, int pos_h, int pos_w, int hidden,
                                          const int32_t* grid_thw, int n_grids, int merge_size, bool half_pixel = false,
                                          bool zero_pad = false) {
  const int m = std::max(1, merge_size);
  int row = 0;
  for (int g = 0; g < n_grids; ++g) {
    const int T = grid_thw[g * 3 + 0];
    const int H = grid_thw[g * 3 + 1];
    const int W = grid_thw[g * 3 + 2];
    const int bh_n = H / m, bw_n = W / m;
    const double sy = H > 1 ? double(pos_h - 1) / double(H - 1) : 0.0;
    const double sx = W > 1 ? double(pos_w - 1) / double(W - 1) : 0.0;
    for (int t = 0; t < T; ++t) {
      for (int bh = 0; bh < bh_n; ++bh) {
        for (int bw = 0; bw < bw_n; ++bw) {
          for (int mh = 0; mh < m; ++mh) {
            for (int mw = 0; mw < m; ++mw) {
              const int h = bh * m + mh;
              const int w = bw * m + mw;
              double* dst = x + size_t(row) * hidden;
              if (zero_pad) {
                const double yf = (h + 0.5) * pos_h / H - 0.5, xf = (w + 0.5) * pos_w / W - 0.5;
                const int y0 = int(std::floor(yf)), x0 = int(std::floor(xf));
                const double dy = yf - y0, dx = xf - x0;
                for (int ty = 0; ty < 2; ++ty)
                  for (int tx = 0; tx < 2; ++tx) {
                    const int py = y0 + ty, px = x0 + tx;
                    if (py < 0 || py >= pos_h || px < 0 || px >= pos_w) continue;
                    const double wt = (ty ? dy : 1.0 - dy) * (tx ? dx : 1.0 - dx);
                    const double* p = pos_table + (size_t(py) * pos_w + px) * hidden;
                    for (int c = 0; c < hidden; ++c) dst[c] += wt * p[c];
                  }
                ++row;
                continue;
              }
              const double yf = half_pixel
                  ? std::clamp((h + 0.5) * pos_h / H - 0.5, 0.0, double(pos_h - 1)) : h * sy;
              const double xf = half_pixel
                  ? std::clamp((w + 0.5) * pos_w / W - 0.5, 0.0, double(pos_w - 1)) : w * sx;
              const int y0 = std::min(pos_h - 1, std::max(0, int(std::floor(yf))));
              const int x0 = std::min(pos_w - 1, std::max(0, int(std::floor(xf))));
              const int y1 = std::min(pos_h - 1, y0 + 1);
              const int x1 = std::min(pos_w - 1, x0 + 1);
              const double dy = yf - y0;
              const double dx = xf - x0;
              const double w00 = (1.0 - dy) * (1.0 - dx);
              const double w01 = (1.0 - dy) * dx;
              const double w10 = dy * (1.0 - dx);
              const double w11 = dy * dx;
              const double* p00 = pos_table + (size_t(y0) * pos_w + x0) * hidden;
              const double* p01 = pos_table + (size_t(y0) * pos_w + x1) * hidden;
              const double* p10 = pos_table + (size_t(y1) * pos_w + x0) * hidden;
              const double* p11 = pos_table + (size_t(y1) * pos_w + x1) * hidden;
              for (int c = 0; c < hidden; ++c)
                dst[c] += w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
              ++row;
            }
          }
        }
      }
    }
  }
}

// 2D average pool over spatial_merge_size x spatial_merge_size blocks (input in spatial-merge order:
// each consecutive merge_size^2 rows form one spatial block).
inline void vision_avg_pool_blocks(const double* x, int n_blocks, int group, int hidden, double* out) {
  const double inv = 1.0 / double(group);
  for (int b = 0; b < n_blocks; ++b) {
    double* dst = out + size_t(b) * hidden;
    for (int c = 0; c < hidden; ++c) dst[c] = 0.0;
    for (int g = 0; g < group; ++g) {
      const double* src = x + (size_t(b) * group + g) * hidden;
      for (int c = 0; c < hidden; ++c) dst[c] += src[c];
    }
    for (int c = 0; c < hidden; ++c) dst[c] *= inv;
  }
}

}  // namespace flyx::ops
