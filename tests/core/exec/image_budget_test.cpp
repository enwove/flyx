// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// An image's visual token budget (Engine::image_token_budget_for) and the most tokens and patches a model's image
// processor gives one image (VisionAdapter::max_tokens, max_patches): "low" a compact 256; "high" the model's own most
// within the prompt's room and "auto" the same within half of it, with no cap of core's own (2,048 and 4,096 before);
// a model with no limit of its own bounded by the context alone; vision_max_tokens capping each.  At the contexts those
// caps did not reach, every budget is what it was.  The adapters keep an image within their most at every budget core
// asks, and Qwen3.5 / Qwen4's reaches 65,536 patches (16,384 tokens), past the 16,384 patches the encoder was lowered
// for before.  No model, no GPU: what the GPU's memory holds of an image is the encode's (Engine::encode_image's
// vision_room cap, qwen4exp_test's test_vision_room and cuda_vision_room).
#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "models/vision/preprocess.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

int budget(int ctx, const char* detail, int model_most, int cap = 0) {
  return Engine::image_token_budget_for(ctx, cap, model_most, detail);
}

// The prompt's room an image's budget is taken from.
int room(int ctx) { return std::max(256, prompt_limit(ctx) - 256); }

// The budgets before the model's own most took the place of core's caps: 4,096 for "high", 2,048 for "auto".
int old_budget(int ctx, const std::string& detail) {
  const int avail = room(ctx);
  if (detail == "low") return std::max(16, std::min(256, avail));
  if (detail == "high") return std::max(16, std::min(4096, avail));
  return std::max(16, std::min(2048, std::max(256, avail / 2)));
}

interfaces::RgbImage image(int w, int h) {
  interfaces::RgbImage img;
  img.width = w;
  img.height = h;
  img.rgb.resize(size_t(w) * size_t(h) * 3);
  for (size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = uint8_t(i * 37 + i / 3);
  return img;
}

// preprocess at `b`, or a media of no patches where it fails.
interfaces::PreparedMedia prepared(const interfaces::VisionAdapter& a, const interfaces::RgbImage& img, int b) {
  interfaces::PreparedMedia pm;
  std::string err;
  if (!a.preprocess(img, b, &pm, &err)) {
    check(false, std::string(a.name()) + " preprocess: " + err);
    return {};
  }
  return pm;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  // The models' own: Qwen3.5 / Qwen3.8 / Qwen4 (patches of 16 merged 2 x 2, at most 4096 x 4096 pixels), Muse
  // Glimmer (a grid of at most 4,096 cells of 2 x 2 patches), Inkling-2 (at most 4,096 tiles of 2 x 2 patches).
  const models::vision::Qwen35VisionAdapter qwen({});
  const models::vision::MuseGlimmerVisionAdapter muse({});
  const models::vision::Inkling2VisionAdapter inkling({14, 2, 64, 7, {.5f, .5f, .5f}, {.5f, .5f, .5f}});
  check(qwen.max_tokens() == 16384 && qwen.max_patches() == 65536,
        "Qwen's image processor: 4096 x 4096 pixels, 16,384 tokens of 65,536 patches");
  check(muse.max_tokens() == 4096 && muse.max_patches() == 16384, "Muse Glimmer's: 4,096 cells of 16,384 patches");
  check(inkling.max_tokens() == 4096 && inkling.max_patches() == 16384, "Inkling-2's: 4,096 tiles of 16,384 patches");
  {
    models::vision::Qwen35VisionParams tiny;
    tiny.max_pixels = 100;  // under one merged patch of 32 x 32 pixels: smart_resize gives it one all the same
    const models::vision::Qwen35VisionAdapter one(tiny);
    check(one.max_tokens() == 1 && one.max_patches() == 4, "max_pixels under one merged patch: one, of 4 patches");
  }

  // A roomy GPU's context (an 80 to 192 GB card): "high" and "auto" the model's own most, past core's old caps.
  constexpr int kRoomy = 262144;
  check(budget(kRoomy, "high", qwen.max_tokens()) == 16384 && budget(kRoomy, "auto", qwen.max_tokens()) == 16384,
        "Qwen at 256K: high and auto its 16,384 tokens (past the old 4,096 and 2,048)");
  check(budget(kRoomy, "", qwen.max_tokens()) == 16384 && budget(kRoomy, "AUTO", qwen.max_tokens()) == 16384,
        "  no detail, or auto in capitals, is auto");
  check(budget(kRoomy, "low", qwen.max_tokens()) == 256, "  low stays a compact 256");
  for (const interfaces::VisionAdapter* a : {static_cast<const interfaces::VisionAdapter*>(&muse),
                                             static_cast<const interfaces::VisionAdapter*>(&inkling)})
    check(budget(kRoomy, "high", a->max_tokens()) == 4096 && budget(kRoomy, "auto", a->max_tokens()) == 4096 &&
              budget(kRoomy, "low", a->max_tokens()) == 256,
          std::string(a->name()) + " at 256K: high and auto its own 4,096 (auto past the old 2,048), low 256");
  check(budget(kRoomy, "high", 0) == room(kRoomy) && budget(kRoomy, "auto", 0) == room(kRoomy) / 2,
        "a model with no limit of its own: high the prompt's room, auto half of it");
  check(budget(kRoomy, "high", qwen.max_tokens(), 2048) == 2048 && budget(kRoomy, "auto", qwen.max_tokens(), 2048) == 2048 &&
            budget(kRoomy, "low", qwen.max_tokens(), 2048) == 256,
        "--vision-max-tokens 2048 caps high and auto there (the old auto), low under it as it was");
  check(budget(kRoomy, "high", qwen.max_tokens(), 16) == 16, "  the least cap, 16, gives 16");
  check(budget(kRoomy, "low", 100) == 100 && budget(kRoomy, "high", 100) == 100 && budget(kRoomy, "auto", 100) == 100,
        "a model whose own most is under 256: every detail at most that");

  // Where the old caps did not reach (short contexts), every budget is what it was; each grows with the context, never
  // past the prompt's room nor the model's own most.
  for (int most : {qwen.max_tokens(), muse.max_tokens(), 0}) {
    int last_high = 0, last_auto = 0;
    for (int ctx : {64, 256, 300, 512, 600, 1024, 2048, 4096, 4352, 4400, 6000, 8192, 8800, 16384, 32768, 65536,
                    131072, 262144, 1048576}) {
      const std::string at = "most " + std::to_string(most) + ", ctx " + std::to_string(ctx);
      const int avail = room(ctx), low = budget(ctx, "low", most), high = budget(ctx, "high", most),
                autod = budget(ctx, "auto", most);
      check(low == old_budget(ctx, "low"), at + ": low as before (" + std::to_string(low) + ")");
      if (avail <= 4096)
        check(high == old_budget(ctx, "high"), at + ": high as before, under the old cap (" + std::to_string(high) + ")");
      if (std::max(256, avail / 2) <= 2048)
        check(autod == old_budget(ctx, "auto"), at + ": auto as before, under the old cap (" + std::to_string(autod) + ")");
      check(high >= old_budget(ctx, "high") && autod >= old_budget(ctx, "auto"), at + ": no less than before");
      check(high <= avail && autod <= high && (most == 0 || high <= most),
            at + ": within the prompt's room and the model's own most, auto no more than high");
      check(high >= last_high && autod >= last_auto, at + ": no less than at a shorter context");
      last_high = high;
      last_auto = autod;
    }
  }

  // The adapters keep an image within their most at every budget core asks (none past max_tokens), a budget of 0
  // (the model's default) that most.  A Qwen-style processor of patches of 2 merged 2 x 2 and 512 x 512 pixels at most
  // has Qwen's own most in tokens and patches (a small image of it, rather than 4096 x 4096 pixels).
  {
    models::vision::Qwen35VisionParams small;
    small.patch_size = 2;
    small.max_pixels = 512 * 512;
    const models::vision::Qwen35VisionAdapter q(small);
    check(q.max_tokens() == qwen.max_tokens() && q.max_patches() == qwen.max_patches(),
          "the small Qwen processor's most: Qwen's 16,384 tokens and 65,536 patches");
    const interfaces::RgbImage page = image(512, 512);
    const int roomy = budget(kRoomy, "auto", q.max_tokens());
    const interfaces::PreparedMedia full = prepared(q, page, roomy);
    check(full.n_embeds == 16384 && full.n_patches == 65536 && full.n_patches > 16384,
          "a page at a roomy context's auto budget: 16,384 tokens of 65,536 patches, past the old 16,384 (" +
              std::to_string(full.n_patches) + ")");
    const interfaces::PreparedMedia capped = prepared(q, page, 4096);
    check(capped.n_embeds == 4096 && capped.n_patches == 16384, "  at the old high's 4,096: 16,384 patches");
    for (int w : {900, 37, 2000}) {
      const interfaces::RgbImage img = image(w, 700);
      const interfaces::PreparedMedia def = prepared(q, img, 0), most = prepared(q, img, q.max_tokens());
      check(def.n_embeds <= q.max_tokens() && def.n_patches <= q.max_patches() && def.grid_thw == most.grid_thw,
            "Qwen " + std::to_string(w) + " x 700: within its most, at a budget of 0 as at its most");
    }
  }
  {
    models::vision::MuseGlimmerVisionParams small;
    small.patch_size = 2;
    small.max_tokens = 64;
    const models::vision::MuseGlimmerVisionAdapter m(small);
    check(m.max_tokens() == 64 && m.max_patches() == 256, "a small Muse Glimmer processor: 64 cells of 256 patches");
    for (int w : {100, 13, 400}) {
      const interfaces::RgbImage img = image(w, 60);
      const interfaces::PreparedMedia def = prepared(m, img, 0), most = prepared(m, img, m.max_tokens());
      check(def.n_embeds <= m.max_tokens() && def.n_patches <= m.max_patches() && def.grid_thw == most.grid_thw,
            "Muse Glimmer " + std::to_string(w) + " x 60: within its most, at a budget of 0 as at its most");
    }
  }
  {
    const models::vision::Inkling2VisionAdapter k({2, 2, 64, 7, {.5f, .5f, .5f}, {.5f, .5f, .5f}});
    for (int w : {400, 90, 1000}) {
      const interfaces::RgbImage img = image(w, 300);
      const interfaces::PreparedMedia def = prepared(k, img, 0), most = prepared(k, img, k.max_tokens());
      check(def.n_embeds <= k.max_tokens() && def.n_patches <= k.max_patches() && def.grid_thw == most.grid_thw,
            "Inkling-2 " + std::to_string(w) + " x 300: within its most, at a budget of 0 as at its most (" +
                std::to_string(def.n_embeds) + " tiles)");
    }
  }
  return flyx::test::finish("image_budget_test");
}
