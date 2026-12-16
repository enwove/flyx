// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/vision/preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#define FLYX_VISION_SSE2 1
#endif

namespace flyx::models::vision {
namespace {

// Catmull-Rom / Keys cubic kernel with a = -0.5 (PIL Image.BICUBIC / PyTorch bicubic).
double cubic_weight(double x) {
  x = std::abs(x);
  if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
  if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  return 0.0;
}

struct TapSpan {
  int start = 0;
  int count = 0;
  int offset = 0;
};

struct BicubicTaps {
  std::vector<TapSpan> spans;
  std::vector<double> weights;
};

BicubicTaps build_bicubic_taps(int src_len, int dst_len, bool byte_output) {
  BicubicTaps out;
  out.spans.resize(static_cast<size_t>(dst_len));
  const double scale = double(src_len) / double(dst_len);
  const double filter_scale = scale > 1.0 ? scale : 1.0;  // antialias when downsampling
  const double support = 2.0 * filter_scale;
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
      const double wi = cubic_weight((double(idx) - center) / filter_scale);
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
void bicubic_horiz_pass(const uint8_t* src, int sw, int sh, int dw, const TapSpan* xspans, const double* xw_all,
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

void bicubic_vert_tile(const float* tmp, size_t row_floats, size_t col_off, const TapSpan& t, const double* tw, int n3,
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

}  // namespace

std::vector<float> resize_bicubic_rgb(const uint8_t* src, int sw, int sh, int dw, int dh, bool byte_output) {
  if (sw == dw && sh == dh) {
    std::vector<float> out(size_t(dw) * size_t(dh) * 3);
    for (size_t i = 0; i < out.size(); ++i) out[i] = float(src[i]);
    return out;
  }
  // Horizontal pass: [sh, sw, 3] -> [sh, dw, 3].
  const BicubicTaps x_taps = build_bicubic_taps(sw, dw, byte_output);
  std::vector<float> tmp(size_t(sh) * size_t(dw) * 3);
  if (byte_output) {
    bicubic_horiz_pass<true>(src, sw, sh, dw, x_taps.spans.data(), x_taps.weights.data(), tmp.data());
  } else {
    bicubic_horiz_pass<false>(src, sw, sh, dw, x_taps.spans.data(), x_taps.weights.data(), tmp.data());
  }
  // Vertical pass: [sh, dw, 3] -> [dh, dw, 3], tiled along x so the accumulator stays in L1 and row reads are stride-1.
  const BicubicTaps y_taps = build_bicubic_taps(sh, dh, byte_output);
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
      bicubic_vert_tile(tmp.data(), row_floats, col_off, t, tw, n3, acc);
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

bool Qwen35VisionAdapter::preprocess(const interfaces::RgbImage& img, int max_tokens_budget,
                                     interfaces::PreparedMedia* out, std::string* err) const {
  *out = {};
  if (img.width <= 0 || img.height <= 0 ||
      img.rgb.size() < size_t(img.width) * size_t(img.height) * 3) {
    if (err) *err = "invalid RGB image buffer";
    return false;
  }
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

  const std::vector<float> resized = resize_bicubic_rgb(img.rgb.data(), img.width, img.height, rw, rh);
  const int grid_h = rh / P;
  const int grid_w = rw / P;
  const int n_patches = grid_h * grid_w;
  const int slice_dim = 3 * P * P;
  const int patch_dim = T_p * slice_dim;

  // Pack patches in spatial-merge order: (bh, bw, mh, mw).
  // Inside each patch: temporal slice t=0 [3, P, P], then temporal slice t=1 [3, P, P]
  // (for static images, t=1 duplicates t=0, matching Conv3d with v.patch_embd.weight + v.patch_embd.weight.1).
  out->patches.resize(size_t(n_patches) * size_t(patch_dim));
  const float inv255 = 1.0f / 255.0f;
  const int bh_n = grid_h / M, bw_n = grid_w / M;
  int p_idx = 0;
  for (int bh = 0; bh < bh_n; ++bh) {
    for (int bw = 0; bw < bw_n; ++bw) {
      for (int mh = 0; mh < M; ++mh) {
        for (int mw = 0; mw < M; ++mw) {
          const int y0 = (bh * M + mh) * P;
          const int x0 = (bw * M + mw) * P;
          float* dst = out->patches.data() + size_t(p_idx) * size_t(patch_dim);
          for (int c = 0; c < 3; ++c) {
            const float mean = p_.image_mean[c];
            const float inv_std = 1.0f / p_.image_std[c];
            for (int py = 0; py < P; ++py) {
              const float* srow = resized.data() + (size_t(y0 + py) * size_t(rw) + size_t(x0)) * 3;
              float* d0 = dst + (size_t(c) * P + size_t(py)) * P;
              for (int px = 0; px < P; ++px) {
                const float v = (srow[size_t(px) * 3 + c] * inv255 - mean) * inv_std;
                d0[px] = v;
                if (T_p == 2) d0[slice_dim + px] = v;
              }
            }
          }
          for (int t = 2; t < T_p; ++t)
            std::copy_n(dst, slice_dim, dst + size_t(t) * slice_dim);
          ++p_idx;
        }
      }
    }
  }

  const int n_embeds = bh_n * bw_n;
  out->n_patches = n_patches;
  out->patch_dim = patch_dim;
  out->grid_thw = {1, grid_h, grid_w};
  out->cu_seqlens = {0, n_patches};
  out->n_embeds = n_embeds;
  out->tokens.assign(size_t(n_embeds), p_.placeholder_token);
  out->embed_offsets.clear();  // empty = every token in [0, n_embeds) receives a vision embedding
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
  *out = {};
  if (img.width <= 0 || img.height <= 0 || img.rgb.size() / 3 < size_t(img.width) * img.height) {
    if (err) *err = "invalid RGB image buffer";
    return false;
  }
  const int P = p_.patch_size, M = p_.merge_size, tile = P * M;
  const int budget = max_tokens_budget > 0 ? max_tokens_budget : 4096;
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
  out->n_embeds = int(tokens);
  out->n_patches = out->n_embeds * M * M;
  out->patch_dim = 3 * P * P;
  out->patches.resize(size_t(out->n_patches) * out->patch_dim);
  auto dst = out->patches.begin();
  for (int by = 0; by < rows; ++by)
    for (int bx = 0; bx < cols; ++bx)
      for (int my = 0; my < M; ++my)
        for (int mx = 0; mx < M; ++mx)
          for (int c = 0; c < 3; ++c)
            for (int py = 0; py < P; ++py)
              for (int px = 0; px < P; ++px) {
                const int y = by * tile + my * P + py, x = bx * tile + mx * P + px;
                float pixel = -1.f;
                if (x < w && y < h) {
                  const size_t index = (size_t(y) * w + x) * 3 + c;
                  pixel = resized.empty() ? img.rgb[index] : resized[index];
                }
                *dst++ = (pixel - 255.f * p_.mean[c]) / (255.f * p_.std[c]);
              }
  out->grid_thw = {1, rows * M, cols * M};
  out->cu_seqlens = {0, out->n_patches};
  out->tokens.assign(out->n_embeds, p_.placeholder_token);
  return true;
}

}  // namespace flyx::models::vision
