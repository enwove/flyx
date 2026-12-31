// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A request before its first pass: checked, its state reused and room taken for it, its held images encoded again.
#include "core/exec/generation.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>

#include "core/os/os.h"
#include "core/vision/media_span.h"

namespace flyx {

namespace {

int output_limit(const Engine& engine, const GenerateRequest& request) {
  const int limit = request.max_new_tokens > 0 ? request.max_new_tokens : engine.default_max_new_tokens();
  return limit > 0 ? limit : engine.options().max_ctx;
}

}  // namespace

int request_kv_end(const Engine& engine, const GenerateRequest& request) {
  const int ctx = engine.options().max_ctx;
  const int prompt = int(std::min(request.prompt.size(), size_t(ctx)));
  if (request.score) {
    int max_extra = 0;
    for (const auto& c : request.score->continuations)
      max_extra = std::max(max_extra, static_cast<int>(c.size()) - 1);
    return prompt + std::min(ctx - prompt, max_extra);
  }
  if (request.prefill_only) return prompt;
  return prompt + std::min(ctx - prompt, output_limit(engine, request));
}

int request_capacity(const Engine& engine, const GenerateRequest& request) {
  const int ctx = engine.options().max_ctx;
  if (request.prompt.size() >= size_t(ctx)) return ctx;
  // A prewarm reserves the same logical output envelope as its follow-up. Bucket that envelope before
  // adding physical guard rows, so a request right at a tier boundary still gets that tier.
  int64_t extra = output_limit(engine, request);
  if (request.score) {
    extra = 0;
    for (const auto& c : request.score->continuations)
      extra = std::max<int64_t>(extra, static_cast<int64_t>(c.size()));
  }
  const int64_t logical = int64_t(request.prompt.size()) + extra;
  if (logical >= ctx) return ctx;
  int64_t base = 4096;
  while (base + base / 2 < logical) base *= 2;
  const int64_t tier = logical <= base ? base : base + base / 2;

  // The verifier may roll back a wide round with another already submitted. Keep flyx_room's guard
  // beyond both and round the extra positions up to one allocation unit.
  constexpr int64_t guard = FLYX_MAX_IN_FLIGHT * FLYX_MAX_WIDE_ROWS + FLYX_MAX_ROWS;
  constexpr int64_t alignment = 1024;
  constexpr int64_t headroom = (guard + alignment - 1) / alignment * alignment;
  return int(std::min<int64_t>(ctx, tier + headroom));
}

std::string prompt_too_long(size_t tokens, int max_ctx) {
  // A context under FLYX_MAX_ROWS holds no prompt at all: 0, not the negative figure the subtraction gives.
  return "prompt does not fit the context (" + std::to_string(tokens) + " tokens, at most " +
         std::to_string(std::max(0, prompt_limit(max_ctx))) + " in a context of " + std::to_string(max_ctx) + ")";
}

bool prompt_runs(const Engine& e, const std::vector<int32_t>& prompt, std::string* why) {
  const int n = static_cast<int>(prompt.size()), max_ctx = e.options().max_ctx;
  if (n == 0) return *why = "empty prompt", false;
  if (prompt.size() > size_t(std::max(0, prompt_limit(max_ctx)))) return *why = prompt_too_long(prompt.size(), max_ctx), false;
  for (int32_t t : prompt) {
    if (t < 0 || t >= e.model().desc().vocab) {
      *why = "token id " + std::to_string(t) + " is outside the vocabulary";
      return false;
    }
  }
  return true;
}

bool Generation::start() {
  s_->clear_cancel();
  // A session the engine refused has no sequence to run on: nothing goes to the backend.
  if (!s_->seq())
    return fail("the session has no sequence (" +
                    (s_->init_error().empty() ? std::string("Session::init was not called") : s_->init_error()) + ")",
                false);
  const auto& prompt = req_.prompt;
  n_ = static_cast<int>(prompt.size());
  const int max_ctx = e_->options().max_ctx;
  std::string why;
  if (!prompt_runs(*e_, prompt, &why)) return fail(why, false);
  if (req_.top_logprobs < 0 || req_.top_logprobs > FLYX_MAX_TOP_LOGPROBS)
    return fail("top_logprobs must be between 0 and " + std::to_string(FLYX_MAX_TOP_LOGPROBS), false);
  if (req_.top_logprobs > 0 && !req_.logprobs) return fail("top_logprobs requires logprobs=true", false);
  if (req_.score && !validate_score_spec(*req_.score, e_->model().desc().vocab, n_, max_ctx, &why))
    return fail(why, false);
  // A thinking budget of 0 in a GenerateRequest given to generate() directly (a chat Request's is refused by
  // prepare_request, the request's fault, before it comes here): the first token, which the prompt's last pass
  // chooses, is never the budget's to refuse.
  if (req_.thinking_budget == 0) return fail(kZeroThinkingBudget, false);
  if (s_->capacity() < request_capacity(*e_, req_)) return fail("request exceeds the allocated sequence capacity", false);
  const int rows = req_.prefill_chunk_override;
  if (rows > 0 && rows != e_->prefill_chunk()) {
    // A failed lowering can already have changed the workspace. Save the width before trying it.
    saved_prefill_chunk_ = e_->prefill_chunk();
    if (!e_->apply_per_request_prefill_chunk(rows, &why)) return fail(why, false);
  }

  const bool no_decode = req_.prefill_only || req_.score != nullptr;
  auto finite = [](float v, float fallback = 0.f) { return std::isfinite(v) ? v : fallback; };
  g_ = {};
  const float temp = finite(req_.sampling.temperature);
  const float top_p = finite(req_.sampling.top_p, 1.f);
  g_.temperature = temp > 0 ? temp : 0.f;
  g_.top_p = (top_p > 0 && top_p < 1) ? top_p : 1.f;
  g_.top_k = std::max(0, req_.sampling.top_k);
  g_.seed = req_.sampling.seed;
  g_.presence_penalty = finite(req_.sampling.presence_penalty);
  g_.frequency_penalty = finite(req_.sampling.frequency_penalty);
  g_.accept_min_p = std::max(0.f, finite(req_.sampling.accept_min_p));
  g_.accept_typical = std::max(0.f, finite(req_.sampling.accept_typical));
  if (!no_decode && req_.logprobs && (g_.accept_min_p > 0.f || g_.accept_typical > 0.f))
    return fail("logprobs cannot be combined with accept_min_p or accept_typical", false);
  g_.want_logprobs = (!no_decode && req_.logprobs) ? 1 : 0;
  g_.top_logprobs = (!no_decode && req_.logprobs) ? req_.top_logprobs : 0;
  if (req_.on_logprobs) reply_.set_logprob_sink(req_.on_logprobs);
  if (!no_decode && g_.temperature > 0 && g_.seed == 0)
    g_.seed = (uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
  auto add_stop = [&](int32_t id) {
    for (int i = 0; i < g_.n_stop_ids; ++i)
      if (g_.stop_ids[i] == id) return;
    if (g_.n_stop_ids < FLYX_MAX_STOP_IDS) g_.stop_ids[g_.n_stop_ids++] = id;
  };
  if (!req_.ignore_eos)
    for (int32_t id : e_->eos()) add_stop(id);
  for (int32_t id : req_.stop_tokens) add_stop(id);
  // A request naming no limit takes the engine's (serve --max-tokens, the model's own), else the context's end.
  max_new_ = output_limit(*e_, req_);
  g_.limit = static_cast<int32_t>(std::min<long long>(static_cast<long long>(n_) + max_new_ - 1, max_ctx));
  std::vector<int32_t> stops(g_.stop_ids, g_.stop_ids + g_.n_stop_ids);
  std::sort(stops.begin(), stops.end());
  thinking_ = ThinkingBudget(req_.thinking_open, req_.thinking_close, req_.thinking_refusals, req_.thinking_budget,
                             req_.thinking_inside, prompt, std::move(stops));
  // A grammar: the first token is chosen under its mask (nothing to undo before it); later tokens are checked after
  // each round.  A thinking budget, at least 1, is not spent before the first token: it has no say in it.
  if (!no_decode && constrained()) {
    mask_.resize(size_t((e_->model().desc().vocab + 31) / 32));
    if (req_.grammar) {
      fill_mask(false);
      g_.mask = mask_.data();
    }
  }

  // Park and restore in one scheduler step. Time the incoming prefill from its own preparation.
  const auto* media = req_.media_spans.empty() ? nullptr : &req_.media_spans;
  if (req_.park_previous) s_->park_for(prompt, &result_.parked, media);
  started_ms_ = os::now_ms();
  std::string err;
  fresh_ = fresh_passes();
  const int max_reuse = req_.capture ? (req_.capture->no_prefix_reuse ? 0 : req_.capture->min_position()) : INT_MAX;
  const bool allow_reuse = req_.prefix_reuse && (!req_.capture || !req_.capture->no_prefix_reuse) &&
                           (!req_.score || !req_.score->no_prefix_reuse);
  int reused = s_->prepare(prompt, &result_.reuse, &err, media, /*allow_replay=*/!req_.capture, fresh_, allow_reuse,
                           req_.divergence_checkpoints, max_reuse);
  if (reused < 0) return fail(err, true, flyx_is_oom(reused));
  if (!encode_held(reused)) return false;
  result_.plan = e_->plan_facts(s_->plan());
  pos_ = reused;
  phase_ = Phase::kAdmission;
  return true;
}

bool Generation::admit(bool wait) {
  const auto opened = e_->open_request(*s_, wait);
  if (!opened) {
    if (wait) os::sleep_us(1000);
    return false;
  }
  if (*opened != 0) {
    const char* detail = api_->last_error();
    return fail(detail && *detail ? detail : "open_request failed", false, flyx_is_oom(*opened));
  }
  request_started_ = api_->request_boundary != nullptr;
  int reused = pos_;
  const auto& prompt = req_.prompt;
  const bool no_decode = req_.prefill_only || req_.score != nullptr;
  // Penalties count the reply's tokens, and a reply starts here with none.
  if (!no_decode && penalized()) {
    if (const int rc = api_->set_reply(s_->seq(), nullptr, 0); rc != 0)
      return fail(std::string("set_reply: ") + api_->last_error(), true, flyx_is_oom(rc));
  }

  // The rest of the prompt goes in passes cut at the checkpoint positions
  // (the last two message boundaries past the reused part); the last pass
  // chooses the first token when a reply is requested. Cuts and pass ends sit on multiples of the
  // backend's prefill alignment, so every pass after the first starts where a
  // fresh prefill would reproduce it bit for bit (numerics.md: K); a
  // checkpoint at a message boundary keeps the boundary before it.
  const int align = e_->prefill_align();
  ckpts_.reused = reused;
  ckpts_.n = n_;
  ckpts_.align = align;
  ckpts_.keeps_inside = api_->prefill_snapshot != nullptr;
  ckpts_.replays_head = api_->replay_head != nullptr;
  ckpts_.keep = req_.keep_checkpoint >= 0 ? req_.keep_checkpoint / align * align : -1;
  if (ckpts_.keep >= 0 && vision::inside_media_span(req_.media_spans, ckpts_.keep)) ckpts_.keep = -1;
  ckpts_.system_end = req_.system_end;
  ckpts_.share_system_prefix = req_.share_system_prefix;
  ckpts_.cache_prefixes = req_.cache_prefixes;
  ckpts_.media = &req_.media_spans;
  ckpts_.disk_cache = s_->disk_cache();
  // A boundary at the prompt's very end: a template that opens the reply with nothing of its own (Inkling-2's), so
  // that the conversation ends where the prompt does.  No pass is cut there.
  ckpts_.keeps_last_start =
      no_decode || std::find(req_.checkpoints.begin(), req_.checkpoints.end(), n_) != req_.checkpoints.end();
  if (reused == n_) {
    bool replay_ok = true;
    // The whole prompt is reused: no pass runs, so nothing below would publish this session's plan before the replayed
    // head, the read, the prompt-end checkpoint and the first round.  The backend's bound plan is whatever the last
    // request published, possibly another session's.  Bind this session and settle its own decode_layout(n_) first:
    // the allocator keys its bound state by the binding's geometry and capacity, so the same session's replay again is
    // its fast path (no publish), and finish_prefill's own ensure_decode_home then is too.
    // (No replay_head: the request falls back to a prefill below, whose passes bind and publish as any other.)
    if ((no_decode || api_->replay_head) && e_->unified_loop_available()) {
      unified_bind_session(n_);
      if (!require_decode_home("the replayed prompt's decode resource plan failed")) return false;
    }
    if (req_.score) {
      const int rc = api_->score_head(e_->prefill_plan(), s_->seq(), req_.score->continuations[0][0],
                                      req_.score->top_logprobs, &score_first_lp_);
      if (rc < 0) {
        const char* detail = api_->last_error();
        return fail(std::string("score_head: ") + (detail && *detail ? detail : "failed"), true, flyx_is_oom(rc));
      }
      if (rc == 0) {
        score_first_ready_ = true;
      } else {
        replay_ok = false;
      }
    } else if (!req_.prefill_only) {
      if (!api_->replay_head) {
        replay_ok = false;
      } else {
        const int rc = api_->replay_head(e_->prefill_plan(), s_->seq(), &g_);
        if (rc < 0) {
          const char* detail = api_->last_error();
          return fail(std::string("replay_head: ") + (detail && *detail ? detail : "failed"), true, flyx_is_oom(rc));
        }
        if (rc == 0) {
          g_.mask = nullptr;
        } else {
          // ABI 58: rc == 1 means no valid pre-head vector matches the current position (state untouched).
          replay_ok = false;
        }
      }
    }
    if (replay_ok) {
      s_->set_prompt_boundaries(req_.checkpoints, req_.system_end);
      result_.usage.prompt_tokens = n_;
      result_.usage.reused_tokens = n_;
      if (req_.on_prefill) req_.on_prefill(n_, n_);
      pos_ = n_;
      if (e_->options().lookup && !e_->lookup_widths().empty() && !no_decode &&
          !(req_.grammar && req_.grammar_reference) && e_->options().cycle.empty())
        s_->rounds().warm_lookup(s_->tokens());
      phase_ = Phase::kFinishPrefill;
      return true;
    }
    std::string err;
    const int max_reuse = req_.capture ? (req_.capture->no_prefix_reuse ? 0 : req_.capture->min_position()) : INT_MAX;
    const bool allow_reuse = req_.prefix_reuse && (!req_.capture || !req_.capture->no_prefix_reuse) &&
                             (!req_.score || !req_.score->no_prefix_reuse);
    reused = s_->prepare(prompt, &result_.reuse, &err, media(), /*allow_replay=*/false, fresh_, allow_reuse,
                         /*allow_divergence=*/false, max_reuse);
    if (reused < 0) return fail(err, true, flyx_is_oom(reused));
    if (!encode_held(reused)) return false;
    if (!no_decode && penalized()) {
      if (const int rc = api_->set_reply(s_->seq(), nullptr, 0); rc != 0)
        return fail(std::string("set_reply: ") + api_->last_error(), true, flyx_is_oom(rc));
    }
  }
  s_->set_prompt_boundaries(req_.checkpoints, req_.system_end);
  result_.usage.prompt_tokens = n_;
  result_.usage.reused_tokens = reused;
  // From here on: the request owns its slot (request_boundary(0) ends the reads on every way out), and they run beside
  // the session's binding, the cuts below and the prompt's planning.
  read_ahead(reused);
  if (e_->unified_loop_available()) unified_bind_session(reused);
  if (req_.on_prefill) req_.on_prefill(reused, n_);
  ckpts_.reused = reused;
  std::vector<int>& cuts = ckpts_.cuts;
  cuts = message_cuts(req_.checkpoints, reused, n_, align, req_.media_spans);
  // A fresh prefill that ends in a pass of a round's rows keeps that pass (Session::round_tail): no learned cut moves
  // its start.
  if (fresh_.round_tail() < 0 && req_.prefix_reuse && req_.divergence_checkpoints &&
      !s_->divergence_signatures().empty()) {
    const auto matches = s_->divergence_signatures().find_last_matches(prompt, reused, n_);
    if (!matches.empty()) {
      const int floor = !s_->disk_cache() ? prefill_limits().checkpoint_floor : 0;
      ckpts_.divergences =
          divergence_cuts(matches, cuts, reused, n_, align, e_->prefill_base(), floor, req_.media_spans);
      cuts.insert(cuts.end(), ckpts_.divergences.begin(), ckpts_.divergences.end());
      std::sort(cuts.begin(), cuts.end());
    }
  }
  // Only aligned passes can remove a cut without changing the recurrence. A local checkpoint whose
  // backing expires within this prompt cannot serve the next request. A shared or disk snapshot can.
  if (align > 1 && !cuts.empty() && !s_->disk_cache()) {
    const int floor = prefill_limits().checkpoint_floor;
    std::erase_if(cuts, [&](int at) {
      return at < floor && at != ckpts_.keep && at > req_.share_system_prefix;
    });
  }
  pos_ = reused;
  phase_ = Phase::kPrefill;
  return true;
}

bool Generation::encode_held(int from) {
  const auto& held = req_.held_images;
  const size_t done = std::min(held_from_, held.size());
  size_t first = done;
  for (; first > 0; --first) {
    const auto& ms = req_.media_spans[held[first - 1].span];
    if (ms.token_pos + ms.n_tokens <= from) break;
  }
  if (first == done) return true;
  std::vector<int32_t> rows;
  std::vector<float> embeds;
  for (size_t i = first; i < done; ++i) {
    const auto& ms = req_.media_spans[held[i].span];
    std::shared_ptr<const vision::CachedVision> cv;
    std::string err;
    // An image the cache no longer holds reads the encoder's weights ahead of its CPU decode there (input_prep's
    // beat 0), each in turn: nothing to ask before the loop.
    if (!e_->encode_image(*held[i].image, held[i].budget, &cv, &err))
      return fail("image " + std::to_string(held[i].span + 1) + " of the conversation: " + err, true);
    // The session's history holds its span as the image was encoded then: encoded again at other tokens (the GPU's
    // memory capped it otherwise), the prompt is not the history's, and the session's state goes with the request.
    int32_t grid[3] = {0, 0, 0};
    for (size_t g = 0; g < 3 && g < cv->grid_thw.size(); ++g) grid[g] = cv->grid_thw[g];
    if (cv->n_embeds != ms.n_embeds || cv->embed_offsets != ms.embed_offsets ||
        cv->tokens.size() != size_t(ms.n_tokens) ||
        !std::equal(cv->tokens.begin(), cv->tokens.end(), req_.prompt.begin() + ms.token_pos) ||
        !std::equal(grid, grid + 3, ms.grid_thw))
      return fail("image " + std::to_string(held[i].span + 1) + " of the conversation encodes to " +
                      std::to_string(cv->n_embeds) + " rows now, " + std::to_string(ms.n_embeds) +
                      " in its session (the GPU's memory): send the request again",
                  true);
    embeds.insert(embeds.end(), cv->embeds.begin(), cv->embeds.end());
    if (ms.embed_offsets.empty()) {
      for (int32_t j = 0; j < ms.n_embeds; ++j) rows.push_back(ms.token_pos + j);
    } else {
      for (int32_t off : ms.embed_offsets) rows.push_back(ms.token_pos + off);
    }
  }
  // Merged with the rows the request has by position (an image the request encoded can sit between held ones).
  const bool first_time = held_from_ == SIZE_MAX;
  const auto& was_rows = first_time ? req_.prompt_embed_rows : held_rows_;
  const auto& was_embeds = first_time ? req_.prompt_embeds : held_embeds_;
  const size_t hidden = size_t(e_->model().desc().hidden);
  std::vector<int32_t> all_rows;
  std::vector<float> all_embeds;
  all_rows.reserve(rows.size() + was_rows.size());
  all_embeds.reserve(embeds.size() + was_embeds.size());
  for (size_t a = 0, b = 0; a < rows.size() || b < was_rows.size();) {
    const bool take_new = b == was_rows.size() || (a < rows.size() && rows[a] < was_rows[b]);
    const float* src = take_new ? embeds.data() + a * hidden : was_embeds.data() + b * hidden;
    all_rows.push_back(take_new ? rows[a++] : was_rows[b++]);
    all_embeds.insert(all_embeds.end(), src, src + hidden);
  }
  held_rows_ = std::move(all_rows);
  held_embeds_ = std::move(all_embeds);
  held_from_ = first;
  return true;
}

}  // namespace flyx
