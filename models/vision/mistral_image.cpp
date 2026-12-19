// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The resize follows OpenCV's INTER_AREA as its semantics are described (docs/prior-art.md): every product and sum a
// float32 rounding in its order, so mistral_common's pixels come out bit for bit.  Built without fused multiply-adds
// (CMakeLists.txt), which would round once where OpenCV rounds twice.
#include "models/vision/mistral_image.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>

namespace flyx::models::vision {
namespace {

constexpr int kChannels = 3;

// OpenCV's saturate_cast<int>(double): to nearest, ties to even.
int round_even(double v) { return int(std::nearbyint(v)); }

// One tap of an axis's area table: the destination and source index (channels counted) and its weight.
struct AreaTap {
  int di, si;
  float alpha;
};

// The area table of an axis of ssize source cells shrinking to dsize: each destination cell (scale source cells wide,
// the last one cut at the image's edge) with each source cell it overlaps and the overlap as a fraction of the cell's
// width; a sliver of a thousandth of a cell or less at either end counts for nothing.
std::vector<AreaTap> area_taps(int ssize, int dsize, int cn, double scale) {
  std::vector<AreaTap> tab;
  tab.reserve(size_t(ssize) * 2);
  for (int d = 0; d < dsize; ++d) {
    const double f1 = d * scale, f2 = f1 + scale;
    const double cell = std::min(scale, ssize - f1);
    int s1 = int(std::ceil(f1)), s2 = int(std::floor(f2));
    s2 = std::min(s2, ssize - 1);
    s1 = std::min(s1, s2);
    if (s1 - f1 > 1e-3) tab.push_back({d * cn, (s1 - 1) * cn, float((s1 - f1) / cell)});
    for (int s = s1; s < s2; ++s) tab.push_back({d * cn, s * cn, float(1.0 / cell)});
    if (f2 - s2 > 1e-3) tab.push_back({d * cn, s2 * cn, float(std::min(std::min(f2 - s2, 1.), cell) / cell)});
  }
  return tab;
}

// Integer factors on both axes: a destination value is the sum of its iy x ix source values (their rows in turn, each
// row's columns in turn, four at a time added to the sum as ((a + b) + c) + d), times 1 / area in float32.
void area_blocks(const uint8_t* src, int sw, int dw, int dh, int ix, int iy, float* out) {
  const int area = ix * iy;
  const float scale = 1.f / float(area);
  std::vector<size_t> ofs(static_cast<size_t>(area));
  for (int sy = 0, k = 0; sy < iy; ++sy)
    for (int sx = 0; sx < ix; ++sx) ofs[size_t(k++)] = (size_t(sy) * size_t(sw) + size_t(sx)) * kChannels;
  for (int dy = 0; dy < dh; ++dy) {
    const uint8_t* row = src + size_t(dy) * size_t(iy) * size_t(sw) * kChannels;
    float* d = out + size_t(dy) * size_t(dw) * kChannels;
    for (int dx = 0; dx < dw; ++dx)
      for (int c = 0; c < kChannels; ++c) {
        const uint8_t* s = row + size_t(dx) * size_t(ix) * kChannels + size_t(c);
        float sum = 0.f;
        int k = 0;
        for (; k <= area - 4; k += 4)
          sum += ((float(s[ofs[size_t(k)]]) + float(s[ofs[size_t(k) + 1]])) + float(s[ofs[size_t(k) + 2]])) +
                 float(s[ofs[size_t(k) + 3]]);
        for (; k < area; ++k) sum += float(s[ofs[size_t(k)]]);
        d[size_t(dx) * kChannels + size_t(c)] = sum * scale;
      }
  }
}

// Other shrinking factors: each source row's weighted sums over the x table (buf += value * alpha in table order),
// then each destination row the y table's weighted sum of those rows (beta * buf, then sum + beta * buf).
void area_tables(const uint8_t* src, int sw, int sh, int dw, int dh, double scale_x, double scale_y, float* out) {
  const std::vector<AreaTap> xtab = area_taps(sw, dw, kChannels, scale_x);
  const std::vector<AreaTap> ytab = area_taps(sh, dh, 1, scale_y);
  const size_t width = size_t(dw) * kChannels;
  std::vector<float> buf(width), sum(width);
  int buf_row = -1;  // the source row buf holds (a row two destination rows share is summed once)
  for (size_t j = 0; j < ytab.size();) {
    const int dy = ytab[j].di;
    for (bool first = true; j < ytab.size() && ytab[j].di == dy; ++j, first = false) {
      const int sy = ytab[j].si;
      const float beta = ytab[j].alpha;
      if (sy != buf_row) {
        std::fill(buf.begin(), buf.end(), 0.f);
        const uint8_t* s = src + size_t(sy) * size_t(sw) * kChannels;
        for (const AreaTap& t : xtab)
          for (int c = 0; c < kChannels; ++c) buf[size_t(t.di + c)] = buf[size_t(t.di + c)] + float(s[t.si + c]) * t.alpha;
        buf_row = sy;
      }
      if (first)
        for (size_t x = 0; x < width; ++x) sum[x] = beta * buf[x];
      else
        for (size_t x = 0; x < width; ++x) sum[x] = sum[x] + beta * buf[x];
    }
    std::copy(sum.begin(), sum.end(), out + size_t(dy) * width);
  }
}

// An axis that grows (and then the other one too, whichever way it goes): two taps an axis, the source cell under the
// destination cell's start and the next, weighted 1 - f and f with f the part of the destination cell past the first
// source cell's end (OpenCV's linear path in area mode); past the last source cell a single tap.
struct LinearTaps {
  std::vector<int> s;      // the first source cell
  std::vector<float> f;    // the second's weight
  int two = 0;             // the cells before this one take two taps (x only: the rows clamp the second instead)
};

LinearTaps linear_taps(int ssize, int dsize, double scale, double inv_scale, bool x_axis) {
  LinearTaps t;
  t.s.resize(size_t(dsize));
  t.f.resize(size_t(dsize));
  t.two = dsize;
  for (int d = 0; d < dsize; ++d) {
    int s = int(std::floor(d * scale));
    float f = float((d + 1) - (s + 1) * inv_scale);
    f = f <= 0 ? 0.f : f - float(int(std::floor(f)));
    if (x_axis && s + 1 >= ssize) {
      t.two = std::min(t.two, d);
      if (s >= ssize - 1) f = 0.f, s = ssize - 1;
    }
    t.s[size_t(d)] = s;
    t.f[size_t(d)] = f;
  }
  return t;
}

void area_linear(const uint8_t* src, int sw, int sh, int dw, int dh, double scale_x, double scale_y, double inv_x,
                 double inv_y, float* out) {
  const LinearTaps xt = linear_taps(sw, dw, scale_x, inv_x, true);
  const LinearTaps yt = linear_taps(sh, dh, scale_y, inv_y, false);
  const size_t width = size_t(dw) * kChannels;
  std::vector<float> rows[2] = {std::vector<float>(width), std::vector<float>(width)};
  int held[2] = {-1, -1};  // the source row each buffer holds
  auto horizontal = [&](int sy, std::vector<float>* h) {
    const uint8_t* s = src + size_t(sy) * size_t(sw) * kChannels;
    for (int dx = 0; dx < dw; ++dx) {
      const size_t sx = size_t(xt.s[size_t(dx)]) * kChannels;
      float* d = h->data() + size_t(dx) * kChannels;
      if (dx < xt.two) {
        const float a1 = xt.f[size_t(dx)], a0 = 1.f - a1;
        for (int c = 0; c < kChannels; ++c) d[c] = float(s[sx + size_t(c)]) * a0 + float(s[sx + kChannels + size_t(c)]) * a1;
      } else {
        for (int c = 0; c < kChannels; ++c) d[c] = float(s[sx + size_t(c)]);
      }
    }
  };
  auto row = [&](int sy) -> const float* {
    for (int i = 0; i < 2; ++i)
      if (held[i] == sy) return rows[i].data();
    const int slot = held[0] < held[1] ? 0 : 1;  // the rows go down: the older one is free
    horizontal(sy, &rows[slot]);
    held[slot] = sy;
    return rows[slot].data();
  };
  for (int dy = 0; dy < dh; ++dy) {
    const int sy = yt.s[size_t(dy)];
    const float b1 = yt.f[size_t(dy)], b0 = 1.f - b1;
    const int y0 = std::clamp(sy, 0, sh - 1), y1 = std::clamp(sy + 1, 0, sh - 1);
    const float* r1 = row(y1);
    const float* r0 = row(y0);
    float* d = out + size_t(dy) * width;
    for (size_t x = 0; x < width; ++x) d[x] = r0[x] * b0 + r1[x] * b1;
  }
}

}  // namespace

std::vector<float> resize_area_rgb(const uint8_t* src, int sw, int sh, int dw, int dh) {
  std::vector<float> out(size_t(dw) * size_t(dh) * kChannels);
  if (sw == dw && sh == dh) {
    for (size_t i = 0; i < out.size(); ++i) out[i] = float(src[i]);
    return out;
  }
  const double inv_x = double(dw) / sw, inv_y = double(dh) / sh;
  const double scale_x = 1. / inv_x, scale_y = 1. / inv_y;
  if (scale_x >= 1 && scale_y >= 1) {
    const int ix = round_even(scale_x), iy = round_even(scale_y);
    if (std::abs(scale_x - ix) < DBL_EPSILON && std::abs(scale_y - iy) < DBL_EPSILON)
      area_blocks(src, sw, dw, dh, ix, iy, out.data());
    else
      area_tables(src, sw, sh, dw, dh, scale_x, scale_y, out.data());
  } else {
    area_linear(src, sw, sh, dw, dh, scale_x, scale_y, inv_x, inv_y, out.data());
  }
  return out;
}

MistralGrid mistral_image_grid(int w, int h, int long_edge, int tile) {
  int64_t W = w, H = h;
  const double ratio = std::max(double(h) / long_edge, double(w) / long_edge);
  if (ratio > 1) {  // Python's round(): to nearest, ties to even
    W = std::max<int64_t>(int64_t(std::nearbyint(double(w) / ratio)), 1);
    H = std::max<int64_t>(int64_t(std::nearbyint(double(h) / ratio)), 1);
  }
  return {int((W - 1) / tile + 1), int((H - 1) / tile + 1)};
}

int32_t MistralVisionAdapter::max_tokens() const {
  return int32_t(tokens_of(grid(p_.max_image_size, p_.max_image_size, 0)));
}

int32_t MistralVisionAdapter::max_patches() const {
  const MistralGrid g = grid(p_.max_image_size, p_.max_image_size, 0);
  return g.rows * g.cols * p_.merge_size * p_.merge_size;
}

MistralGrid MistralVisionAdapter::grid(int w, int h, int max_tokens_budget) const {
  const int tile = p_.patch_size * p_.merge_size;
  const MistralGrid native = mistral_image_grid(w, h, p_.max_image_size, tile);
  if (max_tokens_budget <= 0 || tokens_of(native) <= max_tokens_budget) return native;
  // The tokens never fall as the long edge grows: the longest edge whose grid fits, by bisection; none (a budget
  // under an image's two tokens) gives the one-token grid of edge 1.
  auto fits = [&](int edge) { return tokens_of(mistral_image_grid(w, h, edge, tile)) <= max_tokens_budget; };
  int lo = 1, hi = p_.max_image_size - 1;
  if (!fits(lo)) return mistral_image_grid(w, h, 1, tile);
  while (lo < hi) {
    const int mid = lo + (hi - lo + 1) / 2;
    if (fits(mid))
      lo = mid;
    else
      hi = mid - 1;
  }
  return mistral_image_grid(w, h, lo, tile);
}

bool MistralVisionAdapter::preprocess(const interfaces::RgbImage& img, int max_tokens_budget,
                                      interfaces::PreparedMedia* out, std::string* err) const {
  *out = {};
  if (img.width <= 0 || img.height <= 0 || img.rgb.size() / 3 < size_t(img.width) * size_t(img.height)) {
    if (err) *err = "invalid RGB image buffer";
    return false;
  }
  const int P = p_.patch_size, M = p_.merge_size, tile = P * M;
  const MistralGrid g = grid(img.width, img.height, max_tokens_budget);
  if (g.cols <= 0 || g.rows <= 0 || int64_t(g.cols) * tile > INT_MAX / kChannels ||
      int64_t(g.rows) * tile > INT_MAX / kChannels || int64_t(g.cols) * g.rows > INT_MAX / (M * M)) {
    if (err) *err = "image token grid overflows";
    return false;
  }
  const int dw = g.cols * tile, dh = g.rows * tile;
  const std::vector<float> pixels = resize_area_rgb(img.rgb.data(), img.width, img.height, dw, dh);

  const int n_embeds = g.rows * g.cols;
  const int patch_dim = kChannels * P * P;
  out->n_embeds = n_embeds;
  out->n_patches = n_embeds * M * M;
  out->patch_dim = patch_dim;
  out->patches.resize(size_t(out->n_patches) * size_t(patch_dim));
  // mistral_common's normalize in float32: v / 255, minus the mean, divided by the std (not times its inverse).
  float* dst = out->patches.data();
  for (int by = 0; by < g.rows; ++by)
    for (int bx = 0; bx < g.cols; ++bx)
      for (int my = 0; my < M; ++my)
        for (int mx = 0; mx < M; ++mx, dst += patch_dim) {
          const int y0 = (by * M + my) * P, x0 = (bx * M + mx) * P;
          for (int c = 0; c < kChannels; ++c)
            for (int ky = 0; ky < P; ++ky) {
              const float* src = pixels.data() + (size_t(y0 + ky) * size_t(dw) + size_t(x0)) * kChannels + size_t(c);
              float* d = dst + (size_t(c) * P + size_t(ky)) * P;
              for (int kx = 0; kx < P; ++kx) {
                const float v = src[size_t(kx) * kChannels] / 255.f;
                d[kx] = (v - p_.mean[size_t(c)]) / p_.std[size_t(c)];
              }
            }
        }
  out->grid_thw = {1, g.rows * M, g.cols * M};
  out->cu_seqlens = {0, out->n_patches};
  out->tokens.reserve(size_t(g.rows) * size_t(g.cols + 1));
  out->embed_offsets.reserve(size_t(n_embeds));
  for (int r = 0; r < g.rows; ++r) {
    for (int c = 0; c < g.cols; ++c) {
      out->embed_offsets.push_back(int32_t(out->tokens.size()));
      out->tokens.push_back(p_.image_token);
    }
    out->tokens.push_back(r + 1 < g.rows ? p_.break_token : p_.end_token);
  }
  return true;
}

}  // namespace flyx::models::vision
