// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/vision/preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#define FLYX_VISION_SSE2 1
#endif

#include "models/vision/patches.h"

namespace flyx::models::vision {
namespace {

// Catmull-Rom / Keys cubic kernel with a = -0.5 (PIL Image.BICUBIC / PyTorch bicubic), support 2.
double cubic_weight(double x) {
  x = std::abs(x);
  if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
  if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  return 0.0;
}

double sinc(double x) {
  if (x == 0.0) return 1.0;
  x *= 3.14159265358979323846;
  return std::sin(x) / x;
}

// Lanczos kernel of three lobes, support 3.
double lanczos3_weight(double x) { return x > -3.0 && x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0; }

struct TapSpan {
  int start = 0;
  int count = 0;
  int offset = 0;
};

struct ResampleTaps {
  std::vector<TapSpan> spans;
  std::vector<double> weights;
};

// Each output pixel's taps of `kernel` (zero past `radius`), stretched over the source when downsampling.
ResampleTaps build_taps(int src_len, int dst_len, bool byte_output, double (*kernel)(double), double radius) {
  ResampleTaps out;
  out.spans.resize(static_cast<size_t>(dst_len));
  const double scale = double(src_len) / double(dst_len);
  const double filter_scale = scale > 1.0 ? scale : 1.0;  // antialias when downsampling
  const double support = radius * filter_scale;
  out.weights.reserve(static_cast<size_t>(dst_len) * static_cast<size_t>(std::ceil(2.0 * support) + 2));
  for (int o = 0; o < dst_len; ++o) {
    const double center = (double(o) + 0.5) * scale - 0.5;
    const int left = std::max(0, int(std::ceil(center - support - 1e-9)));
    const int right = std::min(src_len - 1, int(std::floor(center + support + 1e-9)));
    const int count = std::max(1, right - left + 1);
    const int offset = int(out.weights.size());
    out.spans[size_t(o)] = {left, count, offset};
    out.weights.resize(size_t(offset + count));
    double* w = out.weights.data() + offset;
    double sum = 0.0;
    for (int i = 0; i < count; ++i) {
      const int idx = std::min(src_len - 1, left + i);
      const double wi = kernel((double(idx) - center) / filter_scale);
      w[i] = wi;
      sum += wi;
    }
    if (sum != 0.0) {
      for (int i = 0; i < count; ++i) {
        w[i] /= sum;
        if (byte_output) w[i] = std::round(w[i] * (1 << 22)) / (1 << 22);
      }
    } else {
      w[0] = 1.0;
    }
  }
  return out;
}

inline float round_clamp_u8(double v) noexcept {
  const double u = v + 0.5;
  if (u <= 0.0) return 0.0f;
  if (u >= 255.0) return 255.0f;
  return float(int(u));
}

template <bool ByteOut>
void horiz_pass(const uint8_t* src, int sw, int sh, int dw, const TapSpan* xspans, const double* xw_all,
                        float* tmp) {
  const size_t sstride = size_t(sw) * 3;
  const size_t dstride = size_t(dw) * 3;
  int y = 0;
#if defined(FLYX_VISION_SSE2)
  // Process 4 rows at a time (two SSE2 pairs) while >= 1 trailing row remains so 4-byte loads stay strictly in-bounds.
  const __m128i zero_i = _mm_setzero_si128();
  auto store_pair = [](float* d0, float* d1, size_t off, __m128d c0, __m128d c1, __m128d c2) {
    alignas(16) double r0[2], r1[2], r2[2];
    _mm_store_pd(r0, c0);
    _mm_store_pd(r1, c1);
    _mm_store_pd(r2, c2);
    if constexpr (ByteOut) {
      d0[off + 0] = round_clamp_u8(r0[0]);
      d0[off + 1] = round_clamp_u8(r1[0]);
      d0[off + 2] = round_clamp_u8(r2[0]);
      d1[off + 0] = round_clamp_u8(r0[1]);
      d1[off + 1] = round_clamp_u8(r1[1]);
      d1[off + 2] = round_clamp_u8(r2[1]);
    } else {
      d0[off + 0] = float(r0[0]);
      d0[off + 1] = float(r1[0]);
      d0[off + 2] = float(r2[0]);
      d1[off + 0] = float(r0[1]);
      d1[off + 1] = float(r1[1]);
      d1[off + 2] = float(r2[1]);
    }
  };
  for (; y + 4 < sh; y += 4) {
    const uint8_t* s0 = src + size_t(y) * sstride;
    const uint8_t* s1 = s0 + sstride;
    const uint8_t* s2 = s1 + sstride;
    const uint8_t* s3 = s2 + sstride;
    float* d0 = tmp + size_t(y) * dstride;
    float* d1 = d0 + dstride;
    float* d2 = d1 + dstride;
    float* d3 = d2 + dstride;
    for (int x = 0; x < dw; ++x) {
      const TapSpan t = xspans[x];
      const double* tw = xw_all + t.offset;
      const size_t soff = size_t(t.start) * 3;
      const uint8_t *p0 = s0 + soff, *p1 = s1 + soff, *p2 = s2 + soff, *p3 = s3 + soff;
      __m128d c0a = _mm_setzero_pd(), c1a = _mm_setzero_pd(), c2a = _mm_setzero_pd();
      __m128d c0b = _mm_setzero_pd(), c1b = _mm_setzero_pd(), c2b = _mm_setzero_pd();
      for (int i = 0; i < t.count; ++i, p0 += 3, p1 += 3, p2 += 3, p3 += 3) {
        int32_t u0, u1, u2, u3;
        std::memcpy(&u0, p0, 4);
        std::memcpy(&u1, p1, 4);
        std::memcpy(&u2, p2, 4);
        std::memcpy(&u3, p3, 4);
        const __m128d wv = _mm_set1_pd(tw[i]);
        const __m128i u16a = _mm_unpacklo_epi8(_mm_unpacklo_epi8(_mm_cvtsi32_si128(u0), _mm_cvtsi32_si128(u1)), zero_i);
        const __m128i rg32a = _mm_unpacklo_epi16(u16a, zero_i);
        const __m128i b32a = _mm_unpackhi_epi16(u16a, zero_i);
        c0a = _mm_add_pd(c0a, _mm_mul_pd(wv, _mm_cvtepi32_pd(rg32a)));
        c1a = _mm_add_pd(c1a, _mm_mul_pd(wv, _mm_cvtepi32_pd(_mm_srli_si128(rg32a, 8))));
        c2a = _mm_add_pd(c2a, _mm_mul_pd(wv, _mm_cvtepi32_pd(b32a)));
        const __m128i u16b = _mm_unpacklo_epi8(_mm_unpacklo_epi8(_mm_cvtsi32_si128(u2), _mm_cvtsi32_si128(u3)), zero_i);
        const __m128i rg32b = _mm_unpacklo_epi16(u16b, zero_i);
        const __m128i b32b = _mm_unpackhi_epi16(u16b, zero_i);
        c0b = _mm_add_pd(c0b, _mm_mul_pd(wv, _mm_cvtepi32_pd(rg32b)));
        c1b = _mm_add_pd(c1b, _mm_mul_pd(wv, _mm_cvtepi32_pd(_mm_srli_si128(rg32b, 8))));
        c2b = _mm_add_pd(c2b, _mm_mul_pd(wv, _mm_cvtepi32_pd(b32b)));
      }
      const size_t off = size_t(x) * 3;
      store_pair(d0, d1, off, c0a, c1a, c2a);
      store_pair(d2, d3, off, c0b, c1b, c2b);
    }
  }
#endif
  for (; y < sh; ++y) {
    const uint8_t* srow = src + size_t(y) * sstride;
    float* drow = tmp + size_t(y) * dstride;
    for (int x = 0; x < dw; ++x) {
      const TapSpan t = xspans[x];
      const double* tw = xw_all + t.offset;
      const uint8_t* p = srow + size_t(t.start) * 3;
      double a0 = 0.0, a1 = 0.0, a2 = 0.0;
      for (int i = 0; i < t.count; ++i, p += 3) {
        const double w = tw[i];
        a0 += w * double(p[0]);
        a1 += w * double(p[1]);
        a2 += w * double(p[2]);
      }
      const size_t off = size_t(x) * 3;
      if constexpr (ByteOut) {
        drow[off + 0] = round_clamp_u8(a0);
        drow[off + 1] = round_clamp_u8(a1);
        drow[off + 2] = round_clamp_u8(a2);
      } else {
        drow[off + 0] = float(a0);
        drow[off + 1] = float(a1);
        drow[off + 2] = float(a2);
      }
    }
  }
}

void vert_tile(const float* tmp, size_t row_floats, size_t col_off, const TapSpan& t, const double* tw, int n3,
                       double* acc) {
  const float* p0 = tmp + size_t(t.start) * row_floats + col_off;
  const double w0 = tw[0];
  int k = 0;
#if defined(FLYX_VISION_SSE2)
  const __m128d wv0 = _mm_set1_pd(w0);
  const __m128d zero = _mm_setzero_pd();
  for (; k + 4 <= n3; k += 4) {
    const __m128 f4 = _mm_loadu_ps(p0 + k);
    _mm_store_pd(acc + k, _mm_add_pd(zero, _mm_mul_pd(wv0, _mm_cvtps_pd(f4))));
    _mm_store_pd(acc + k + 2, _mm_add_pd(zero, _mm_mul_pd(wv0, _mm_cvtps_pd(_mm_movehl_ps(f4, f4)))));
  }
#endif
  for (; k < n3; ++k) acc[k] = 0.0 + w0 * double(p0[k]);
  for (int i = 1; i < t.count; ++i) {
    const double w = tw[i];
    const float* pi = tmp + size_t(t.start + i) * row_floats + col_off;
    int j = 0;
#if defined(FLYX_VISION_SSE2)
    const __m128d wv = _mm_set1_pd(w);
    for (; j + 4 <= n3; j += 4) {
      const __m128 f4 = _mm_loadu_ps(pi + j);
      const __m128d lo = _mm_add_pd(_mm_load_pd(acc + j), _mm_mul_pd(wv, _mm_cvtps_pd(f4)));
      const __m128d hi = _mm_add_pd(_mm_load_pd(acc + j + 2), _mm_mul_pd(wv, _mm_cvtps_pd(_mm_movehl_ps(f4, f4))));
      _mm_store_pd(acc + j, lo);
      _mm_store_pd(acc + j + 2, hi);
    }
#endif
    for (; j < n3; ++j) acc[j] += w * double(pi[j]);
  }
}

// A row of n RGB pixels in [0, 255], (v / 255 - mean) / std a channel, into its planes.
inline void norm_rgb_row(const float* src, int n, const float mean[3], const float inv_std[3], float* r, float* g,
                         float* b) noexcept {
  constexpr float inv255 = 1.0f / 255.0f;
  int px = 0;
#if defined(FLYX_VISION_SSE2)
  const __m128 v_inv255 = _mm_set1_ps(inv255);
  const __m128 vm0 = _mm_set1_ps(mean[0]), vm1 = _mm_set1_ps(mean[1]), vm2 = _mm_set1_ps(mean[2]);
  const __m128 vs0 = _mm_set1_ps(inv_std[0]), vs1 = _mm_set1_ps(inv_std[1]), vs2 = _mm_set1_ps(inv_std[2]);
  for (; px + 4 <= n; px += 4) {
    const float* p = src + size_t(px) * 3;
    const __m128 v0 = _mm_loadu_ps(p + 0);  // [r0, g0, b0, r1]
    const __m128 v1 = _mm_loadu_ps(p + 4);  // [g1, b1, r2, g2]
    const __m128 v2 = _mm_loadu_ps(p + 8);  // [b2, r3, g3, b3]
    const __m128 r23 = _mm_shuffle_ps(v1, v2, _MM_SHUFFLE(1, 1, 2, 2));
    const __m128 vr = _mm_shuffle_ps(v0, r23, _MM_SHUFFLE(2, 0, 3, 0));
    const __m128 g01 = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(0, 0, 1, 1));
    const __m128 g23 = _mm_shuffle_ps(v1, v2, _MM_SHUFFLE(2, 2, 3, 3));
    const __m128 vg = _mm_shuffle_ps(g01, g23, _MM_SHUFFLE(2, 0, 2, 0));
    const __m128 b01 = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(1, 1, 2, 2));
    const __m128 vb = _mm_shuffle_ps(b01, v2, _MM_SHUFFLE(3, 0, 2, 0));
    _mm_storeu_ps(r + px, _mm_mul_ps(_mm_sub_ps(_mm_mul_ps(vr, v_inv255), vm0), vs0));
    _mm_storeu_ps(g + px, _mm_mul_ps(_mm_sub_ps(_mm_mul_ps(vg, v_inv255), vm1), vs1));
    _mm_storeu_ps(b + px, _mm_mul_ps(_mm_sub_ps(_mm_mul_ps(vb, v_inv255), vm2), vs2));
  }
#endif
  for (; px < n; ++px) {
    const float* p = src + size_t(px) * 3;
    r[px] = (p[0] * inv255 - mean[0]) * inv_std[0];
    g[px] = (p[1] * inv255 - mean[1]) * inv_std[1];
    b[px] = (p[2] * inv255 - mean[2]) * inv_std[2];
  }
}

// The value each of a channel's 256 levels normalizes to.
struct LevelTable {
  float at[3][256];
  // A row of n RGB pixels, bytes or a byte resize's whole floats, into its planes.
  template <class Px>
  void row(const Px* src, int n, float* r, float* g, float* b) const noexcept {
    for (int px = 0; px < n; ++px, src += 3) {
      r[px] = at[0][int(src[0])];
      g[px] = at[1][int(src[1])];
      b[px] = at[2][int(src[2])];
    }
  }
};

}  // namespace

namespace {

std::vector<float> resize_rgb(const uint8_t* src, int sw, int sh, int dw, int dh, bool byte_output,
                              double (*kernel)(double), double radius) {
  if (sw == dw && sh == dh) {
    std::vector<float> out(size_t(dw) * size_t(dh) * 3);
    for (size_t i = 0; i < out.size(); ++i) out[i] = float(src[i]);
    return out;
  }
  // Horizontal pass: [sh, sw, 3] -> [sh, dw, 3].
  const ResampleTaps x_taps = build_taps(sw, dw, byte_output, kernel, radius);
  std::vector<float> tmp(size_t(sh) * size_t(dw) * 3);
  if (byte_output) {
    horiz_pass<true>(src, sw, sh, dw, x_taps.spans.data(), x_taps.weights.data(), tmp.data());
  } else {
    horiz_pass<false>(src, sw, sh, dw, x_taps.spans.data(), x_taps.weights.data(), tmp.data());
  }
  // Vertical pass: [sh, dw, 3] -> [dh, dw, 3], tiled along x so the accumulator stays in L1 and row reads are stride-1.
  const ResampleTaps y_taps = build_taps(sh, dh, byte_output, kernel, radius);
  std::vector<float> out(size_t(dh) * size_t(dw) * 3);
  const TapSpan* yspans = y_taps.spans.data();
  const double* yw_all = y_taps.weights.data();
  const size_t row_floats = size_t(dw) * 3;
  constexpr int kTile = 64;
  alignas(64) double acc[kTile * 3];
  for (int y = 0; y < dh; ++y) {
    const TapSpan t = yspans[y];
    const double* tw = yw_all + t.offset;
    float* drow = out.data() + size_t(y) * row_floats;
    for (int x0 = 0; x0 < dw; x0 += kTile) {
      const int n3 = std::min(kTile, dw - x0) * 3;
      const size_t col_off = size_t(x0) * 3;
      vert_tile(tmp.data(), row_floats, col_off, t, tw, n3, acc);
      float* dst = drow + col_off;
      if (byte_output) {
        for (int k = 0; k < n3; ++k) dst[k] = round_clamp_u8(acc[k]);
      } else {
        for (int k = 0; k < n3; ++k) dst[k] = float(std::clamp(acc[k], 0.0, 255.0));
      }
    }
  }
  return out;
}

}  // namespace

std::vector<float> resize_bicubic_rgb(const uint8_t* src, int sw, int sh, int dw, int dh, bool byte_output) {
  return resize_rgb(src, sw, sh, dw, dh, byte_output, cubic_weight, 2.0);
}

std::vector<float> resize_lanczos_rgb(const uint8_t* src, int sw, int sh, int dw, int dh, bool byte_output) {
  return resize_rgb(src, sw, sh, dw, dh, byte_output, lanczos3_weight, 3.0);
}

bool smart_resize_dims(int h, int w, int factor, int64_t min_pixels, int64_t max_pixels,
                       int* out_h, int* out_w, std::string* err) {
  if (h <= 0 || w <= 0 || factor <= 0) {
    if (err) *err = "invalid image dimensions";
    return false;
  }
  if (double(std::max(h, w)) / double(std::min(h, w)) > 200.0) {
    if (err) *err = "image aspect ratio exceeds 200:1";
    return false;
  }
  const int64_t min_tile = int64_t(factor) * factor;
  if (max_pixels < min_tile) max_pixels = min_tile;
  if (min_pixels > max_pixels) min_pixels = max_pixels;
  int64_t h_bar = std::max<int64_t>(factor, int64_t(std::llround(double(h) / factor)) * factor);
  int64_t w_bar = std::max<int64_t>(factor, int64_t(std::llround(double(w) / factor)) * factor);
  if (h_bar * w_bar > max_pixels) {
    const double beta = std::sqrt(double(h) * double(w) / double(max_pixels));
    h_bar = std::max<int64_t>(factor, int64_t(std::floor(double(h) / beta / factor)) * factor);
    w_bar = std::max<int64_t>(factor, int64_t(std::floor(double(w) / beta / factor)) * factor);
  } else if (h_bar * w_bar < min_pixels) {
    const double beta = std::sqrt(double(min_pixels) / (double(h) * double(w)));
    h_bar = std::max<int64_t>(factor, int64_t(std::ceil(double(h) * beta / factor)) * factor);
    w_bar = std::max<int64_t>(factor, int64_t(std::ceil(double(w) * beta / factor)) * factor);
  }
  // Enforce max_pixels strictly (extreme aspect ratio floor-clamp or upscale ceil overshoot).
  if (h_bar * w_bar > max_pixels) {
    if (h_bar >= w_bar) {
      h_bar = std::max<int64_t>(factor, (max_pixels / w_bar / factor) * factor);
      if (h_bar * w_bar > max_pixels) w_bar = std::max<int64_t>(factor, (max_pixels / h_bar / factor) * factor);
    } else {
      w_bar = std::max<int64_t>(factor, (max_pixels / h_bar / factor) * factor);
      if (h_bar * w_bar > max_pixels) h_bar = std::max<int64_t>(factor, (max_pixels / w_bar / factor) * factor);
    }
  }
  if (h_bar > INT32_MAX || w_bar > INT32_MAX) {
    if (err) *err = "resized image dimensions overflow";
    return false;
  }
  *out_h = int(h_bar);
  *out_w = int(w_bar);
  return true;
}

namespace {
// `tokens` merged patches of merge_size x merge_size patches each, within an int32.
int32_t merged_patches(int64_t tokens, int merge_size) {
  const int64_t m = std::max(1, merge_size);
  return int32_t(std::min<int64_t>(tokens * m * m, std::numeric_limits<int32_t>::max()));
}
}  // namespace

int32_t Qwen35VisionAdapter::max_tokens() const {
  const int64_t factor = int64_t(p_.patch_size) * p_.merge_size, cell = factor * factor;
  if (cell <= 0) return 0;
  // smart_resize_dims: sides multiples of factor, within max_pixels (at least one merged patch's) whatever the budget
  return int32_t(std::min<int64_t>(std::max(p_.max_pixels, cell) / cell, std::numeric_limits<int32_t>::max()));
}

int32_t Qwen35VisionAdapter::max_patches() const { return merged_patches(max_tokens(), p_.merge_size); }

int32_t MuseGlimmerVisionAdapter::max_patches() const { return merged_patches(max_tokens(), p_.merge_size); }

int32_t Inkling2VisionAdapter::max_patches() const { return merged_patches(max_tokens(), p_.merge_size); }

bool Qwen35VisionAdapter::preprocess(const interfaces::RgbImage& img, int max_tokens_budget,
                                     interfaces::PreparedMedia* out, std::string* err) const {
  if (!begin_image(img, out, err)) return false;
  const int P = p_.patch_size;
  const int M = p_.merge_size;
  const int T_p = p_.temporal_patch_size;
  const int factor = P * M;
  int64_t max_px = p_.max_pixels;
  if (max_tokens_budget > 0) {
    const int64_t budget_px = int64_t(max_tokens_budget) * int64_t(factor) * int64_t(factor);
    if (budget_px < max_px) max_px = budget_px;
  }
  int rh = 0, rw = 0;
  if (!smart_resize_dims(img.height, img.width, factor, p_.min_pixels, max_px, &rh, &rw, err)) return false;

  // Each patch its temporal_patch_size frames, the image again (Conv3d of v.patch_embd.weight and .weight.1).
  const PatchGrid grid{.rows = rh / factor, .cols = rw / factor, .merge = M, .patch = P, .frames = T_p};
  const float mean[3] = {p_.image_mean[0], p_.image_mean[1], p_.image_mean[2]};
  const float inv_std[3] = {1.0f / p_.image_std[0], 1.0f / p_.image_std[1], 1.0f / p_.image_std[2]};
  if (img.width == rw && img.height == rh) {
    LevelTable levels;
    constexpr float inv255 = 1.0f / 255.0f;
    for (int c = 0; c < 3; ++c)
      for (int v = 0; v < 256; ++v) levels.at[c][v] = (float(v) * inv255 - mean[c]) * inv_std[c];
    write_patches(grid, out, [&](int y, int x, float* r, float* g, float* b) {
      levels.row(img.rgb.data() + (size_t(y) * size_t(rw) + size_t(x)) * 3, P, r, g, b);
    });
  } else {
    const std::vector<float> resized = resize_bicubic_rgb(img.rgb.data(), img.width, img.height, rw, rh);
    write_patches(grid, out, [&](int y, int x, float* r, float* g, float* b) {
      norm_rgb_row(resized.data() + (size_t(y) * size_t(rw) + size_t(x)) * 3, P, mean, inv_std, r, g, b);
    });
  }
  out->tokens.assign(size_t(out->n_embeds), p_.placeholder_token);  // each receives an embedding
  return true;
}

interfaces::PromptPositions Qwen35VisionAdapter::build_positions(
    std::span<const int32_t> tokens, std::span<const interfaces::MediaSpan> spans) const {
  interfaces::PromptPositions res{};
  const int32_t L = int32_t(tokens.size());
  if (spans.empty()) {
    res.is_3d = false;
    res.rope_delta = 0;
    return res;
  }
  res.is_3d = true;
  res.pos_3d.resize(size_t(L) * 3, 0);
  res.pos_rope_deltas.resize(size_t(L) + 1, 0);
  const int M = std::max(1, p_.merge_size);
  int32_t cur = 0;
  int32_t tok_i = 0;
  size_t sp_i = 0;
  res.pos_rope_deltas[0] = 0;
  while (tok_i < L) {
    if (sp_i < spans.size() && spans[sp_i].token_pos == tok_i) {
      const auto& sp = spans[sp_i++];
      const int32_t llm_t = std::max<int32_t>(1, sp.grid_thw[0]);
      const int32_t llm_h = std::max<int32_t>(1, sp.grid_thw[1] / M);
      const int32_t llm_w = std::max<int32_t>(1, sp.grid_thw[2] / M);
      int32_t k = 0;
      for (int32_t t = 0; t < llm_t && k < sp.n_tokens; ++t)
        for (int32_t h = 0; h < llm_h && k < sp.n_tokens; ++h)
          for (int32_t w = 0; w < llm_w && k < sp.n_tokens; ++w, ++k) {
            const size_t idx = size_t(tok_i + k) * 3;
            res.pos_3d[idx + 0] = cur + t;
            res.pos_3d[idx + 1] = cur + h;
            res.pos_3d[idx + 2] = cur + w;
            res.pos_rope_deltas[size_t(tok_i + k) + 1] = cur - (tok_i + k + 1);
          }
      tok_i += sp.n_tokens;
      cur += std::max({llm_t, llm_h, llm_w});
      if (tok_i <= L) res.pos_rope_deltas[size_t(tok_i)] = cur - tok_i;
    } else {
      const size_t idx = size_t(tok_i) * 3;
      res.pos_3d[idx + 0] = cur;
      res.pos_3d[idx + 1] = cur;
      res.pos_3d[idx + 2] = cur;
      ++cur;
      ++tok_i;
      res.pos_rope_deltas[size_t(tok_i)] = cur - tok_i;
    }
  }
  res.rope_delta = cur - L;
  return res;
}

bool Inkling2VisionAdapter::preprocess(const interfaces::RgbImage& img, int max_tokens_budget,
                                      interfaces::PreparedMedia* out, std::string* err) const {
  if (!begin_image(img, out, err)) return false;
  const int P = p_.patch_size, M = p_.merge_size, tile = P * M;
  const int budget = max_tokens_budget > 0 ? max_tokens_budget : kMaxTokens;
  int w = img.width, h = img.height;
  int cols = (w - 1) / tile + 1, rows = (h - 1) / tile + 1;
  std::vector<float> resized;
  if (int64_t(cols) * rows > budget) {
    // Match mtmd's aspect-preserving, tile-aligned resize when the padded grid exceeds the cap.
    cols = std::max(1, int(std::round(float(w) / tile)));
    rows = std::max(1, int(std::round(float(h) / tile)));
    if (int64_t(cols) * rows > budget) {
      const float pixel_budget = float(budget) * tile * tile;
      const float beta = std::sqrt(float(h) * w / pixel_budget);
      cols = std::clamp(int(std::floor(w / beta / tile)), 1, budget);
      rows = std::clamp(int(std::floor(h / beta / tile)), 1, budget / cols);
    }
    if (cols > INT32_MAX / tile || rows > INT32_MAX / tile) {
      if (err) *err = "resized image dimensions overflow";
      return false;
    }
    w = cols * tile;
    h = rows * tile;
    resized = resize_bicubic_rgb(img.rgb.data(), img.width, img.height, w, h, true);
  }
  const int64_t tokens = int64_t(rows) * cols;
  if (tokens > INT32_MAX / M / M || rows > INT32_MAX / tile || cols > INT32_MAX / tile) {
    if (err) *err = "image patch grid overflows";
    return false;
  }
  LevelTable levels;
  float pad[3];
  for (int c = 0; c < 3; ++c) {
    const float m255 = 255.f * p_.mean[c];
    const float s255 = 255.f * p_.std[c];
    for (int v = 0; v < 256; ++v) levels.at[c][v] = (float(v) - m255) / s255;
    pad[c] = (-1.f - m255) / s255;
  }
  const PatchGrid grid{.rows = rows, .cols = cols, .merge = M, .patch = P};
  // The w x h image at the grid's top left, `pad` past its edges.
  auto padded = [&](const auto* rgb) {
    write_patches(grid, out, [&, rgb](int y, int x, float* r, float* g, float* b) {
      const int n = y < h ? std::clamp(w - x, 0, P) : 0;
      if (n) levels.row(rgb + (size_t(y) * size_t(w) + size_t(x)) * 3, n, r, g, b);
      if (n == P) return;
      std::fill(r + n, r + P, pad[0]);
      std::fill(g + n, g + P, pad[1]);
      std::fill(b + n, b + P, pad[2]);
    });
  };
  if (resized.empty())
    padded(img.rgb.data());
  else
    padded(resized.data());
  out->tokens.assign(size_t(out->n_embeds), p_.placeholder_token);
  return true;
}

namespace {

// The order Hugging Face's smart_resize meets its candidate grids in: list(set(product(...))) of 2-tuples of small
// ints, CPython's (3.8+, 64-bit): each tuple's xxHash-based hash places it in a set of 8 slots (no resize at 4
// entries), probing i = 5i + 1 + perturb with perturb shifted by 5; the set is read slot by slot.  Candidates equally
// near the image's aspect ratio keep the first in this order, so the grid an image gets depends on it.
class PySetOfPairs {
 public:
  void add(int64_t a, int64_t b) {
    const uint64_t hash = pair_hash(uint64_t(a), uint64_t(b));
    uint64_t perturb = hash;
    size_t i = size_t(hash & 7u);
    while (used_[i]) {
      if (slots_[i][0] == a && slots_[i][1] == b) return;
      perturb >>= 5;
      i = size_t((i * 5 + 1 + perturb) & 7u);
    }
    used_[i] = true;
    slots_[i] = {a, b};
  }
  template <class F>
  void each(F f) const {
    for (size_t i = 0; i < 8; ++i)
      if (used_[i]) f(slots_[i][0], slots_[i][1]);
  }

 private:
  static uint64_t rotl31(uint64_t x) { return (x << 31) | (x >> 33); }
  static uint64_t pair_hash(uint64_t a, uint64_t b) {  // CPython's tuplehash; a small int hashes to itself
    constexpr uint64_t p1 = 11400714785074694791ull, p2 = 14029467366897019727ull, p5 = 2870177450012600261ull;
    uint64_t acc = p5;
    for (uint64_t lane : {a, b}) acc = rotl31(acc + lane * p2) * p1;
    acc += 2u ^ (p5 ^ 3527539ull);
    return acc == ~uint64_t(0) ? 1546275796ull : acc;
  }
  bool used_[8] = {};
  std::array<int64_t, 2> slots_[8] = {};
};

}  // namespace

bool muse_glimmer_grid(int h, int w, int factor, int max_tokens, int* cells_h, int* cells_w, std::string* err) {
  if (h <= 0 || w <= 0 || factor <= 0 || max_tokens <= 0) {
    if (err) *err = "invalid image dimensions";
    return false;
  }
  double ideal_h = double(h) / factor, ideal_w = double(w) / factor;
  const double ratio = ideal_w / ideal_h;
  if (ideal_h * ideal_w > max_tokens) {
    ideal_h = std::pow(max_tokens / ratio, 0.5);
    ideal_w = ideal_h * ratio;
  }
  const double aspect = double(h) / double(w);
  PySetOfPairs candidates;
  for (double ch : {std::floor(ideal_h), std::ceil(ideal_h)})
    for (double cw : {std::floor(ideal_w), std::ceil(ideal_w)}) candidates.add(int64_t(ch), int64_t(cw));
  bool found = false;
  int64_t best_h = 0, best_w = 0;
  double best_off = 0;
  candidates.each([&](int64_t ch, int64_t cw) {
    if (ch < 1 || cw < 1 || ch * cw > max_tokens) return;
    const double off = std::abs(double(ch) / double(cw) - aspect);
    if (!found || off < best_off) found = true, best_h = ch, best_w = cw, best_off = off;
  });
  if (!found) {  // none of at least one cell a side within max_tokens: the nearest, at least one cell a side
    best_h = std::max<int64_t>(1, int64_t(std::nearbyint(ideal_h)));
    best_w = std::max<int64_t>(1, int64_t(std::nearbyint(ideal_w)));
  }
  if (best_h > INT32_MAX / factor || best_w > INT32_MAX / factor || best_h * best_w > max_tokens) {
    if (err) *err = "image too long and thin for its grid of patches";
    return false;
  }
  *cells_h = int(best_h);
  *cells_w = int(best_w);
  return true;
}

bool MuseGlimmerVisionAdapter::preprocess(const interfaces::RgbImage& img, int max_tokens_budget,
                                          interfaces::PreparedMedia* out, std::string* err) const {
  if (!begin_image(img, out, err)) return false;
  const int P = p_.patch_size, M = p_.merge_size, cell = P * M;
  const int budget = max_tokens_budget > 0 ? std::min(max_tokens_budget, p_.max_tokens) : p_.max_tokens;
  int cells_h = 0, cells_w = 0;
  if (!muse_glimmer_grid(img.height, img.width, cell, budget, &cells_h, &cells_w, err)) return false;
  const int rh = cells_h * cell, rw = cells_w * cell;
  LevelTable levels;
  for (int c = 0; c < 3; ++c)
    for (int v = 0; v < 256; ++v) levels.at[c][v] = (float(v) / 255.f - p_.mean[size_t(c)]) / p_.std[size_t(c)];
  const PatchGrid grid{.rows = cells_h, .cols = cells_w, .merge = M, .patch = P, .frames = 2};
  auto pack = [&](const auto* rgb) {
    write_patches(grid, out, [&, rgb](int y, int x, float* r, float* g, float* b) {
      levels.row(rgb + (size_t(y) * size_t(rw) + size_t(x)) * 3, P, r, g, b);
    });
  };
  if (rh == img.height && rw == img.width)
    pack(img.rgb.data());
  else
    pack(resize_lanczos_rgb(img.rgb.data(), img.width, img.height, rw, rh, /*byte_output=*/true).data());
  const int n_embeds = out->n_embeds;
  out->tokens.reserve(size_t(n_embeds) + 2);
  out->tokens.push_back(p_.start_token);
  out->tokens.insert(out->tokens.end(), size_t(n_embeds), p_.patch_token);
  out->tokens.push_back(p_.end_token);
  out->embed_offsets.resize(size_t(n_embeds));
  for (int i = 0; i < n_embeds; ++i) out->embed_offsets[size_t(i)] = i + 1;
  return true;
}

}  // namespace flyx::models::vision
