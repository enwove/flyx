// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The engine's images: how many tokens each may take, and its embeddings from the cache or the backend.
#include "core/exec/engine.h"

#include <algorithm>
#include <string>
#include <utility>

#include "core/exec/generation.h"
#include "core/exec/input_prep.h"
#include "core/interfaces/options.h"
#include "core/os/log.h"
#include "core/os/os.h"

namespace flyx {

int Engine::image_token_budget_for(int max_ctx, int vision_max_tokens, int model_max_tokens,
                                   const std::string& detail) {
  const int avail = std::max(256, prompt_limit(max_ctx) - 256);
  // The most the model's image processor gives an image (its own resolution), within the prompt's room.
  const int most = model_max_tokens > 0 ? std::min(model_max_tokens, avail) : avail;
  std::string norm;
  if (!interfaces::normalize_image_detail(detail, &norm, nullptr)) norm = "auto";
  int budget = 0;
  if (norm == "low") {
    budget = std::min(256, most);
  } else if (norm == "high") {
    budget = most;
  } else {
    // Within half the prompt's room.  Kept per image, independent of the conversation's image count, so adding an
    // image on a later turn never changes earlier turns' VisionCache keys or invalidates their KV/GDN prefix cache.
    budget = std::min(most, std::max(256, avail / 2));
  }
  if (vision_max_tokens > 0) budget = std::min(budget, vision_max_tokens);
  return std::max(16, budget);
}

int Engine::image_token_budget(const std::string& detail, size_t /*n_images*/) const {
  const interfaces::VisionAdapter* adapter = model_ ? model_->vision() : nullptr;
  return image_token_budget_for(opt_.max_ctx, opt_.vision_max_tokens, adapter ? adapter->max_tokens() : 0, detail);
}

int32_t Engine::image_full_embeds(const interfaces::ImageInput& img, int max_tokens, int32_t n_embeds) const {
  std::string detail;
  if (!interfaces::normalize_image_detail(img.detail, &detail, nullptr)) return n_embeds;
  vision::VisionGrant grant;
  if (!vision_cache_.granted({img.sha256, detail, max_tokens}, &grant) || grant.budget >= max_tokens) return n_embeds;
  return std::max(grant.full_embeds, n_embeds);
}

bool Engine::encode_image(const interfaces::ImageInput& img, int max_tokens,
                          std::shared_ptr<const vision::CachedVision>* out, std::string* err,
                          bool* client_error) const {
  auto fail_client = [&](const std::string& msg) {
    if (client_error) *client_error = true;
    *err = msg;
    return false;
  };
  auto fail_internal = [&](const std::string& msg) {
    if (client_error) *client_error = false;
    *err = msg;
    return false;
  };
  if (!has_vision()) return fail_client("this model has no vision encoder loaded (pass --mmproj <mmproj.gguf>)");
  std::string norm_detail;
  if (!interfaces::normalize_image_detail(img.detail, &norm_detail, err)) {
    if (client_error) *client_error = true;
    return false;
  }
  const vision::VisionCacheKey key{img.sha256, norm_detail, max_tokens};
  if (vision_cache_.get(key, out)) return true;

  // Beat 0 of input preparation (core/exec/input_prep.h): the encoder's weights read ahead where the backend keeps them
  // off the device (vision=disk), beside the CPU's decode and preprocessing of the image below.
  input_prep::prefetch_vision(api_, bm_);
  const double t_enc0 = os::now_ms();
  interfaces::RgbImage rgb;
  if (!vision::decode_image_bytes(img.bytes.data(), img.bytes.size(), &rgb, err, model_->vision()->alpha_background())) {
    if (client_error) *client_error = true;
    return false;
  }
  rgb.sha256 = img.sha256;

  interfaces::PreparedMedia pm;
  int budget = max_tokens;  // the budget pm was preprocessed at
  auto prepare = [&](int b) {
    if (!model_->vision()->preprocess(rgb, b, &pm, err)) return false;
    if (pm.n_patches <= 0 || pm.patch_dim <= 0 || pm.tokens.empty() || pm.n_embeds <= 0) {
      *err = "vision preprocess produced empty output";
      return false;
    }
    budget = b;
    return true;
  };
  // An image the GPU's memory capped before is encoded again (its embeddings evicted) at no more than the budget it
  // got then, so a conversation that holds it keeps its tokens while the memory holds that many patches.
  vision::VisionGrant grant;
  const bool granted = vision_cache_.granted(key, &grant) && grant.budget < max_tokens;
  if (!prepare(granted ? grant.budget : max_tokens)) {
    if (client_error) *client_error = true;
    return false;
  }
  const int full_embeds = granted ? grant.full_embeds : pm.n_embeds;
  // The image takes no more patches than the encoder's buffers hold now (vision_room: the prefill workspace it borrows
  // and the device's free memory), so a long context's load encodes it at fewer tokens instead of failing the request.
  // The patches follow the tokens (the adapters keep both to the budget), so the budget that leaves `room` patches is
  // the tokens in that proportion, one fewer at least: each pass takes fewer, and it stops where the adapter gives no
  // fewer (a floor of its own).
  auto room_now = [&]() -> int64_t {
    int32_t room = 0;
    return api_->vision_room && api_->vision_room(plans_.vision, &room) == 0 ? room : INT64_MAX;
  };
  auto fit_to = [&](int64_t room) {
    while (pm.n_patches > room && pm.n_embeds > 1) {
      const int before = pm.n_embeds;
      const int64_t b = std::min<int64_t>(before - 1, int64_t(before) * room / pm.n_patches);
      if (!prepare(int(std::max<int64_t>(1, b)))) return false;
      if (pm.n_embeds >= before) break;
    }
    return true;
  };
  int64_t room = room_now();  // the encoder's room as last measured
  int64_t cap = INT64_MAX;    // after an encode refused for memory: 7/8 of its patches
  int refused = 0;
  if (!fit_to(room)) return fail_internal(*err);
  const double t_pre = os::now_ms();

  const int out_h = model_->vision()->out_hidden() > 0 ? model_->vision()->out_hidden() : model_->desc().hidden;
  auto cv = std::make_shared<vision::CachedVision>();
  int32_t got_rows = 0;
  for (;;) {
    flyx_vision_input vi{};
    vi.patches = pm.patches.data();
    vi.n_patches = pm.n_patches;
    vi.patch_dim = pm.patch_dim;
    vi.grid_thw = pm.grid_thw.empty() ? nullptr : pm.grid_thw.data();
    vi.n_grids = static_cast<int32_t>(pm.grid_thw.size() / 3);
    vi.cu_seqlens = pm.cu_seqlens.size() >= 2 ? pm.cu_seqlens.data() : nullptr;
    vi.n_segs = pm.cu_seqlens.size() >= 2 ? static_cast<int32_t>(pm.cu_seqlens.size() - 1) : 0;
    cv->embeds.assign(size_t(pm.n_embeds) * size_t(out_h), 0.0f);
    const int rc = api_->encode_vision(plans_.vision, &vi, cv->embeds.data(), pm.n_embeds, &got_rows);
    if (rc == 0) break;
    // Refused for memory all the same: taken since it was measured, or an allocation the measure does not count.  The
    // refusal comes before any of the encoder's work, so another try costs a preprocess: measured again, and at most
    // 7/8 of the patches refused (the measure may not have moved).
    const std::string why = api_->last_error();
    const int before = pm.n_embeds;
    if (rc != FLYX_ERR_OOM || before <= 1) return fail_internal("encode_vision: " + why);
    ++refused;
    room = room_now();
    cap = pm.n_patches - std::max<int64_t>(1, pm.n_patches / 8);
    if (!fit_to(std::min(room, cap))) return fail_internal(*err);
    if (pm.n_embeds >= before) return fail_internal("encode_vision: " + why);
  }
  if (got_rows != pm.n_embeds)
    return fail_internal("encode_vision: produced " + std::to_string(got_rows) + " rows, expected " +
                         std::to_string(pm.n_embeds));
  if (pm.n_embeds < full_embeds) {
    // Its budget is kept: an encode after the cache evicts it asks no more (granted above).
    vision_cache_.grant(key, {budget, full_embeds});
    std::string held;
    if (room != INT64_MAX)
      held = "the vision encoder's buffers hold " + std::to_string(room) +
             " patches now (the prefill workspace and free GPU memory)";
    if (refused)
      held += std::string(held.empty() ? "" : "; ") + std::to_string(refused) + " encode" +
              (refused > 1 ? "s" : "") + " refused for memory all the same, the last tried again at " +
              std::to_string(cap) + " patches at most";
    if (held.empty() || (granted && budget == grant.budget && !refused && pm.n_patches <= room))
      held = "as it was when the GPU's memory first capped it (kept for this image while the model stays loaded)";
    log::warn("flyx: image %dx%d encoded at %d of %d tokens (%d patches)%s: %s", rgb.width, rgb.height, pm.n_embeds,
              full_embeds, pm.n_patches, pm.n_embeds <= 1 ? ", so the model all but does not see it" : "",
              held.c_str());
  }
  if (opt_.verbose) {
    const double t_end = os::now_ms();
    log::info("flyx: vision encode %dx%d -> %d patches -> %d tokens: %.1f ms (preprocess %.1f ms, ViT %.1f ms)",
              rgb.width, rgb.height, pm.n_patches, got_rows, t_end - t_enc0, t_pre - t_enc0, t_end - t_pre);
  }
  cv->tokens = std::move(pm.tokens);
  cv->embed_offsets = std::move(pm.embed_offsets);
  cv->n_embeds = pm.n_embeds;
  cv->full_embeds = full_embeds;
  cv->grid_thw = std::move(pm.grid_thw);
  cv->out_hidden = out_h;
  vision_cache_.put(key, cv);
  *out = std::move(cv);
  return true;
}

}  // namespace flyx
