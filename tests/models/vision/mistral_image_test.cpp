// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Mistral's image preprocessing (models/vision/mistral_image.h), without a backend:
//  * the size rule on mistral_common's cases (a side scaled to the long edge, the other rounded half to even), the
//    tokens of an image (a row of [IMG] and its [IMG_BREAK], [IMG_END] last) and which of them take embeddings;
//  * a budget: the longest long edge whose grid fits, never more tokens than it, none of a longer edge that fits;
//    the native 1540 x 1540 image whole under the engine's default budgets where the context has room;
//  * the patches: block order, each (channel, row, column), v / 255 minus the mean over the std in float32;
//  * the resize's bits against OpenCV's: cv2.resize(image as float32, INTER_AREA) as mistral_common 2.0.0rc1 calls it
//    (OpenCV 5.1.0), on images of a fixed generator, by the FNV-1a hash of the float32 values: the same size, integer
//    factors, fractional shrinks, and the enlarging path on one axis or both.
// tests/models/vision/check_mistral_image.py checks more against cv2 and mistral_common through two modes here:
//   mistral_image_test --resize IN.rgb SW SH DW DH OUT.f32   the float32 resize of a raw RGB888 image
//   mistral_image_test --prepare IMAGE BUDGET OUT.bin        an image file decoded and prepared as the engine does
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/engine.h"
#include "core/vision/image.h"
#include "models/vision/mistral_image.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::models::vision::MistralGrid;
using flyx::models::vision::MistralVisionAdapter;
using flyx::models::vision::MistralVisionParams;
using flyx::test::check;

namespace {

MistralVisionParams pixtral_params() {
  MistralVisionParams p;
  p.out_hidden = 3072;
  p.mean = {0.48145466f, 0.4578275f, 0.40821073f};
  p.std = {0.26862954f, 0.26130258f, 0.27577711f};
  return p;
}

// The test's images: an LCG's bytes (s = s * 1103515245 + 12345, a byte its bits 16..23).
std::vector<uint8_t> lcg_image(uint32_t seed, int w, int h) {
  std::vector<uint8_t> out(size_t(w) * size_t(h) * 3);
  uint32_t s = seed;
  for (uint8_t& b : out) {
    s = s * 1103515245u + 12345u;
    b = uint8_t(s >> 16);
  }
  return out;
}

uint64_t fnv1a64(const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
  return h;
}

void grid_rule() {
  auto grid = [](int w, int h) { return models::vision::mistral_image_grid(w, h, 1540, 28); };
  auto is = [](MistralGrid g, int cols, int rows) { return g.cols == cols && g.rows == rows; };
  check(is(grid(1540, 1540), 55, 55), "1540 x 1540: 55 x 55 tokens");
  check(is(grid(1541, 1000), 55, 36), "1541 x 1000 scaled to 1540 x 999: 55 x 36");
  check(is(grid(3080, 561), 55, 10), "3080 x 561: the short side 280.5 rounds to even (280), 10 rows, not 11");
  check(is(grid(3080, 563), 55, 11), "3080 x 563: 281.5 rounds to even (282), 11 rows");
  check(is(grid(10000, 3), 55, 1), "10000 x 3: the short side at least one pixel");
  check(is(grid(1, 1), 1, 1) && is(grid(28, 28), 1, 1), "a tile or less: one token");
  check(is(grid(29, 28), 2, 1), "29 x 28: a second column");
  check(is(grid(100, 50), 4, 2), "100 x 50 (not scaled): 4 x 2");
  check(is(grid(700, 3000), 13, 55), "700 x 3000 scaled to 359 x 1540");
}

void budget() {
  const MistralVisionAdapter a(pixtral_params());
  check(a.max_tokens() == 3080, "the most tokens: 55 rows of 55 [IMG] and a marker");
  check(a.max_patches() == 12100, "the most patches: 110 x 110");
  auto is = [](MistralGrid g, int cols, int rows) { return g.cols == cols && g.rows == rows; };
  check(is(a.grid(1540, 1540, 0), 55, 55) && is(a.grid(1540, 1540, 3080), 55, 55), "a budget of 3080 keeps it whole");
  check(is(a.grid(1540, 1540, 3079), 54, 54), "3079: 54 x 54 (2970 tokens), the longest edge that fits");
  check(is(a.grid(4000, 3000, 1), 1, 1) && is(a.grid(4000, 3000, 2), 1, 1), "a budget under two tokens: one token");
  // The grid is the longest edge's whose tokens fit: no edge up to 1540 fits with more.
  bool fits = true, longest = true;
  const std::pair<int, int> images[] = {{1540, 1540}, {4000, 3000}, {3000, 4000}, {1541, 1000},
                                        {10000, 3},   {640, 480},   {57, 1700}};
  for (const auto& [w, h] : images)
    for (int b : {2, 3, 17, 100, 500, 1000, 1500, 2047, 2500, 3079}) {
      const int64_t got = MistralVisionAdapter::tokens_of(a.grid(w, h, b));
      fits = fits && got <= b;
      for (int edge = 1; edge <= 1540; ++edge) {
        const int64_t t = MistralVisionAdapter::tokens_of(models::vision::mistral_image_grid(w, h, edge, 28));
        longest = longest && (t > b || t <= got);
      }
    }
  check(fits, "a shrunk image's tokens fit its budget");
  check(longest, "no long edge up to 1540 fits with more tokens");

  // The engine's budgets: the largest image whole by default where the context leaves room (auto at most half of it).
  auto asked = [&](int ctx, int cap, const char* detail) {
    return Engine::image_token_budget_for(ctx, cap, a.max_tokens(), detail);
  };
  check(asked(32768, 0, "auto") == 3080 && asked(32768, 0, "high") == 3080, "auto and high, 32K context: 3080");
  check(asked(32768, 0, "low") == 256, "low: 256");
  check(asked(32768, 1000, "auto") == 1000, "--vision-max-tokens caps it");
  check(asked(6400, 0, "auto") == 3064, "auto, 6400 context: half of what is left");
  check(asked(8192, 0, "auto") == 3080,
        "auto, 8192 context (tests/e2e/check_nemochonk.py's vision step, llama-server's -c there): 3080");
  check(asked(2048, 0, "auto") == 888, "auto, 2048 context (kld's default): 888");
}

void layout_and_patches() {
  const MistralVisionParams p = pixtral_params();
  const MistralVisionAdapter a(p);
  interfaces::PreparedMedia pm;
  std::string err;
  interfaces::RgbImage img;
  img.width = 60;
  img.height = 30;
  img.rgb = lcg_image(7, 60, 30);
  const bool prepared = a.preprocess(img, 0, &pm, &err);
  check(prepared, "60 x 30 prepared: " + err);
  check(pm.tokens == std::vector<int32_t>{10, 10, 10, 12, 10, 10, 10, 13}, "two rows of three, a break, then the end");
  check(pm.embed_offsets == std::vector<int32_t>{0, 1, 2, 4, 5, 6} && pm.n_embeds == 6, "the [IMG] tokens embed");
  check(pm.n_patches == 24 && pm.patch_dim == 588 && pm.patches.size() == 24u * 588u, "24 patches of 3 x 14 x 14");
  check(pm.grid_thw == std::vector<int32_t>{1, 4, 6} && pm.cu_seqlens == std::vector<int32_t>{0, 24},
        "one image of 4 x 6 patches");

  // An image of whole tiles keeps its pixels: each patch value from its own, in block order (row of 2 x 2 blocks,
  // block, row and column in it), each patch (channel, y, x).
  img.width = 84;
  img.height = 56;
  img.rgb = lcg_image(11, 84, 56);
  const bool tiled = a.preprocess(img, 0, &pm, &err);
  check(tiled, "84 x 56 prepared: " + err);
  bool same = pm.n_patches == 24;
  for (int n = 0; same && n < pm.n_patches; ++n) {
    const int block = n / 4, by = block / 3, bx = block % 3, my = (n / 2) % 2, mx = n % 2;
    const int y0 = (by * 2 + my) * 14, x0 = (bx * 2 + mx) * 14;
    for (int c = 0; c < 3; ++c)
      for (int ky = 0; ky < 14; ++ky)
        for (int kx = 0; kx < 14; ++kx) {
          const uint8_t v = img.rgb[(size_t(y0 + ky) * 84 + size_t(x0 + kx)) * 3 + size_t(c)];
          const float want = (float(v) / 255.f - p.mean[size_t(c)]) / p.std[size_t(c)];
          const float got = pm.patches[size_t(n) * 588 + size_t(c * 196 + ky * 14 + kx)];
          same = same && std::memcmp(&want, &got, sizeof(float)) == 0;
        }
  }
  check(same, "patches in block order, (channel, y, x), normalized in float32");

  img.width = 0;
  check(!a.preprocess(img, 0, &pm, &err), "an empty image is refused");
}

// cv2.resize(image as float32, (dw, dh), interpolation=cv2.INTER_AREA) on OpenCV 5.1.0 (numpy 2.5.5), FNV-1a 64 of the
// result's float32 bytes; the images lcg_image(seed, sw, sh).
struct ResizeCase {
  uint32_t seed;
  int sw, sh, dw, dh;
  uint64_t hash;
};
constexpr ResizeCase kOpenCv[] = {
    {1, 28, 28, 28, 28, 0x6e575e7f7eac9fddull},          // the same size
    {2, 112, 56, 28, 28, 0x8fe009cc2fff4ff9ull},         // integer factors 4 x 2
    {3, 84, 84, 28, 28, 0x112842d46d1e0df9ull},          // 3 x 3: a block of 9
    {4, 100, 75, 56, 28, 0xc7d69934bb1ca2aaull},         // fractional shrinks
    {5, 57, 57, 28, 28, 0xd5cee45ded8c86b2ull},          // just over 2
    {6, 640, 480, 448, 336, 0xc772c6bb90e4433bull},      // 1.43
    {7, 30, 20, 56, 28, 0x1deac690a994d655ull},          // both grow
    {8, 100, 20, 56, 28, 0xdb2821f797c41022ull},         // x shrinks, y grows
    {9, 20, 100, 28, 56, 0x38677fc0b915cdc7ull},         // x grows, y shrinks
    {10, 1, 1, 28, 28, 0x32c87175ef8f1865ull},           // one pixel
    {11, 3, 70, 28, 112, 0x333094b498e64c4bull},         // a sliver grown
    {12, 1541, 100, 1540, 112, 0x753d8db61a91be95ull},  // a pixel too wide (Mistral's rule), y grows
};

void resize_bits() {
  for (const ResizeCase& c : kOpenCv) {
    const std::vector<uint8_t> src = lcg_image(c.seed, c.sw, c.sh);
    const std::vector<float> out = models::vision::resize_area_rgb(src.data(), c.sw, c.sh, c.dw, c.dh);
    const uint64_t h = fnv1a64(out.data(), out.size() * sizeof(float));
    char what[160];
    std::snprintf(what, sizeof what, "%d x %d to %d x %d: OpenCV's bits (hash %016llx, OpenCV %016llx)", c.sw, c.sh,
                  c.dw, c.dh, static_cast<unsigned long long>(h), static_cast<unsigned long long>(c.hash));
    check(out.size() == size_t(c.dw) * size_t(c.dh) * 3 && h == c.hash, what);
  }
}

bool read_file(const char* path, std::vector<uint8_t>* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return true;
}

bool write_file(const char* path, const void* data, size_t n) {
  std::ofstream f(path, std::ios::binary);
  f.write(static_cast<const char*>(data), std::streamsize(n));
  return bool(f);
}

int resize_mode(int argc, char** argv) {
  if (argc != 8) return std::fprintf(stderr, "usage: --resize IN.rgb SW SH DW DH OUT.f32\n"), 2;
  const int sw = std::atoi(argv[3]), sh = std::atoi(argv[4]), dw = std::atoi(argv[5]), dh = std::atoi(argv[6]);
  std::vector<uint8_t> src;
  if (!read_file(argv[2], &src) || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 || src.size() != size_t(sw) * sh * 3)
    return std::fprintf(stderr, "bad input %s\n", argv[2]), 2;
  const std::vector<float> out = models::vision::resize_area_rgb(src.data(), sw, sh, dw, dh);
  return write_file(argv[7], out.data(), out.size() * sizeof(float)) ? 0 : 2;
}

// OUT.bin: int32 cols, rows, n_tokens, n_patches, patch_dim, then the tokens and the patches (float32).
int prepare_mode(int argc, char** argv) {
  if (argc != 5) return std::fprintf(stderr, "usage: --prepare IMAGE BUDGET OUT.bin\n"), 2;
  std::vector<uint8_t> bytes;
  if (!read_file(argv[2], &bytes)) return std::fprintf(stderr, "cannot read %s\n", argv[2]), 2;
  const MistralVisionAdapter a(pixtral_params());
  interfaces::RgbImage rgb;
  interfaces::PreparedMedia pm;
  std::string err;
  if (!vision::decode_image_bytes(bytes.data(), bytes.size(), &rgb, &err, a.alpha_background()) ||
      !a.preprocess(rgb, std::atoi(argv[3]), &pm, &err))
    return std::fprintf(stderr, "%s: %s\n", argv[2], err.c_str()), 2;
  const int32_t head[5] = {pm.grid_thw[2] / 2, pm.grid_thw[1] / 2, int32_t(pm.tokens.size()), pm.n_patches,
                           pm.patch_dim};
  std::vector<uint8_t> out(sizeof head + pm.tokens.size() * 4 + pm.patches.size() * 4);
  std::memcpy(out.data(), head, sizeof head);
  std::memcpy(out.data() + sizeof head, pm.tokens.data(), pm.tokens.size() * 4);
  std::memcpy(out.data() + sizeof head + pm.tokens.size() * 4, pm.patches.data(), pm.patches.size() * 4);
  return write_file(argv[4], out.data(), out.size()) ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--resize") == 0) return resize_mode(argc, argv);
  if (argc > 1 && std::strcmp(argv[1], "--prepare") == 0) return prepare_mode(argc, argv);
  grid_rule();
  budget();
  layout_and_patches();
  resize_bits();
  return flyx::test::finish("mistral_image_test");
}
