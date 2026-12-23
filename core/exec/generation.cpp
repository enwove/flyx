// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include "core/exec/generation.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <random>
#include <utility>

#include "core/exec/fused_batch_launch.h"
#include "core/exec/input_prep.h"
#include "core/exec/unified_session_capacity.h"
#include "core/grammar/grammar.h"
#include "core/interfaces/options.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/vision/media_span.h"

namespace flyx {

namespace {

int output_limit(const Engine& engine, const GenerateRequest& request) {
  const int limit = request.max_new_tokens > 0 ? request.max_new_tokens : engine.default_max_new_tokens();
  return limit > 0 ? limit : engine.options().max_ctx;
}

bool is_oom_rc(int rc) noexcept { return rc == FLYX_ERR_OOM || rc == FLYX_ERR_HOST_OOM; }
}

Generation::Generation(Session* s, const GenerateRequest& req, TextSink sink)
    : s_(s), e_(s->engine()), api_(s->engine()->api()), req_(req),
      reply_(s->engine()->tokenizer(), req.stop, std::move(sink)) {
  s_->set_in_use(true);
  e_->generation_began();
}

Generation::~Generation() {
  restore_forced_width();
  if (request_started_ && s_->seq()) api_->request_boundary(s_->seq(), 0);
  decoded_.tokens = double(emitted_);
  decoded_.lookup_tokens = std::min(decoded_.lookup_tokens, decoded_.tokens);
  decoded_.round_tokens = std::min(decoded_.round_tokens, decoded_.tokens - decoded_.lookup_tokens);
  e_->note_decoded(decoded_);
  e_->generation_ended();
  s_->set_in_use(false);
}

bool Generation::device_ready() const {
  return api_->ready(s_->seq()) != 0;  // an error counts: the call that follows reports it
}

Generation::Progress Generation::advance(bool wait) {
  bool busy = false;
  switch (phase_) {
    case Phase::kStart:
      if (start()) busy = !admit(wait);
      break;
    case Phase::kAdmission:
      busy = !admit(wait);
      break;
    case Phase::kPrefill:  // the pass before must have run: prefill() and checkpoint() wait for it
    case Phase::kFinishPrefill:
      if (!wait && !device_ready()) return Progress::kBusy;
      if (phase_ == Phase::kPrefill) prefill();
      else finish_prefill();
      break;
    case Phase::kRounds:
      round(wait, &busy);
      break;
    case Phase::kDone:
      break;
  }
  return phase_ == Phase::kDone ? Progress::kDone : busy ? Progress::kBusy : Progress::kWorked;
}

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

bool Generation::fail(std::string msg, bool reset, bool oom) {
  if (unified_active_) e_->clear_active_decode_heat();
  restore_forced_width();
  error_ = std::move(msg);
  failed_ = true;
  oom_ = oom;
  if (reset && s_->seq()) s_->reset_after_error();
  phase_ = Phase::kDone;
  return false;
}

void Generation::restore_forced_width() {
  const int rows = std::exchange(saved_prefill_chunk_, 0);
  if (!rows) return;
  std::string err;
  if (!e_->restore_prefill_chunk(rows, &err))
    log::warn("flyx: restoring prefill passes of %d rows after a per-request override: %s", rows, err.c_str());
}

bool Generation::cancelled() const {
  return s_->cancel_requested() || (req_.cancel && req_.cancel->load());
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
  if (reused < 0) return fail(err, true, is_oom_rc(reused));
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
    return fail(detail && *detail ? detail : "open_request failed", false, is_oom_rc(*opened));
  }
  request_started_ = api_->request_boundary != nullptr;
  int reused = pos_;
  const auto& prompt = req_.prompt;
  const bool no_decode = req_.prefill_only || req_.score != nullptr;
  // Penalties count the reply's tokens, and a reply starts here with none.
  if (!no_decode && penalized()) {
    if (const int rc = api_->set_reply(s_->seq(), nullptr, 0); rc != 0)
      return fail(std::string("set_reply: ") + api_->last_error(), true, is_oom_rc(rc));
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
      std::string home_err;
      bool home_oom = false;
      if (!ensure_decode_home(&home_err, &home_oom))
        return fail(home_err.empty() ? "the replayed prompt's decode resource plan failed" : home_err, false, home_oom);
    }
    if (req_.score) {
      const int rc = api_->score_head(e_->prefill_plan(), s_->seq(), req_.score->continuations[0][0],
                                      req_.score->top_logprobs, &score_first_lp_);
      if (rc < 0) {
        const char* detail = api_->last_error();
        return fail(std::string("score_head: ") + (detail && *detail ? detail : "failed"), true, is_oom_rc(rc));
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
          return fail(std::string("replay_head: ") + (detail && *detail ? detail : "failed"), true, is_oom_rc(rc));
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
    if (reused < 0) return fail(err, true, is_oom_rc(reused));
    if (!encode_held(reused)) return false;
    if (!no_decode && penalized()) {
      if (const int rc = api_->set_reply(s_->seq(), nullptr, 0); rc != 0)
        return fail(std::string("set_reply: ") + api_->last_error(), true, is_oom_rc(rc));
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

const flyx_seq_limits& Generation::prefill_limits() {
  if (!prefill_limits_) prefill_limits_ = e_->pass_limits(*s_, n_);
  return *prefill_limits_;
}

plan::FreshPasses Generation::fresh_passes() const {
  plan::FreshPasses fresh;
  fresh.n = n_;
  // The load's own passes (prefill_base), of which wider ones join whole ones, or the session's where they are
  // narrower: which rows a fresh prefill computes as a round's does not depend on how wide its passes join, and the
  // passes the session runs can follow it.
  const int width = std::min(e_->prefill_base(), s_->pass_rows());
  if (e_->prefill_align() != 1 || width <= FLYX_MAX_ROWS) return fresh;
  fresh.width = width;
  // A backend that keeps the state at a cut inside a pass restarts its passes at none; one that keeps none at each of a
  // fresh request's cuts (prefill()).
  const int lag = api_->prefill_snapshot ? e_->pass_limits(*s_, n_).max_snap_lag : 0;
  if (lag <= 0)
    for (const int at : message_cuts(req_.checkpoints, 0, n_, e_->prefill_align(), req_.media_spans))
      fresh.add_restart(at);
  return fresh;
}

int Generation::explicit_chunk() const {
  // The bench override belongs to this generation: lowering the engine's row buffers does not change its load options.
  const int asked = req_.prefill_chunk_override > 0 ? req_.prefill_chunk_override : e_->options().prefill_chunk;
  const int align = e_->prefill_align();
  return asked > 0 ? std::max(align, asked / align * align) : 0;
}

void Generation::read_ahead(int pos) {
  if (std::exchange(read_ahead_pos_, pos) == pos) return;  // asked as the request was admitted
  input_prep::prefetch_prompt_tables(api_, e_->bmodel(), s_->seq(), req_.prompt, pos, explicit_chunk());
}

flyx_prefill_input Generation::prefill_input(const plan::PrefillPass& pass, int kept_at,
                                             std::vector<int32_t>* embed_rows) const {
  const int pos = int(pass.pos), end = int(pass.end());
  flyx_prefill_input in{};
  in.tokens = req_.prompt.data() + pos;
  in.n = pass.rows;
  // The plan goes back to the decode layout right after this pass, so the backend may preload decode weights during it.
  // Only the prompt's last pass: finish_prefill publishes the decode home after it, prefill_only's too (its end
  // checkpoint reads that layout), whether the pass samples or not.  An earlier pass is followed by another prefill
  // pass, or by none where the request is cancelled before it.
  in.return_to_decode = pass.last ? 1 : 0;
  // The tokens just before the pass, so that a backend knows every n-gram row (PLE) the pass reads before it runs and
  // can fetch the ones on disk ahead of it.
  in.n_prev_tokens = std::min(pos, input_prep::kMaxPrevTokens);
  if (in.n_prev_tokens > 0) in.prev_tokens = in.tokens - in.n_prev_tokens;
  in.capture = req_.capture ? &req_.capture->abi : nullptr;

  const auto& rows = held_from_ == SIZE_MAX ? req_.prompt_embed_rows : held_rows_;
  const auto& embeds = held_from_ == SIZE_MAX ? req_.prompt_embeds : held_embeds_;
  const auto lo = std::lower_bound(rows.begin(), rows.end(), pos), hi = std::lower_bound(lo, rows.end(), end);
  if (lo != hi) {
    embed_rows->clear();
    for (auto it = lo; it != hi; ++it) embed_rows->push_back(*it - pos);
    in.embeds = embeds.data() + size_t(lo - rows.begin()) * size_t(e_->model().desc().hidden);
    in.embed_rows = embed_rows->data();
    in.n_embeds = static_cast<int32_t>(embed_rows->size());
  }
  if (!req_.pos_3d.empty()) in.pos_3d = req_.pos_3d.data() + size_t(pos) * 3;
  if (!req_.has_mrope) return in;

  auto delta_at = [&](int at, int32_t* delta) {
    if (at < 0 || vision::inside_media_span(req_.media_spans, at)) return false;
    if (size_t(at) < req_.pos_rope_deltas.size()) return *delta = req_.pos_rope_deltas[size_t(at)], true;
    if (at == n_) return *delta = req_.rope_delta, true;
    return false;
  };
  in.set_rope_delta = delta_at(end, &in.rope_delta) ? 1 : 0;
  in.has_snap_rope_delta = delta_at(kept_at, &in.snap_rope_delta) ? 1 : 0;
  return in;
}

bool Generation::prefill() {
  const auto& prompt = req_.prompt;
  if (cancelled()) {  // between passes: only expose live state if it does not split a MediaSpan
    if (ckpts_.in_media(pos_)) {
      s_->reset_after_error();
    } else {
      s_->advanced(prompt, pos_, media());
      if (ran_) take_checkpoints(ckpts_.before(*ran_, nullptr, -1));
    }
    result_.usage.prefill_ms = os::now_ms() - started_ms_;
    result_.usage.finish_reason = FLYX_FINISH_CANCEL;
    phase_ = Phase::kDone;
    return false;
  }
  read_ahead(pos_);
  // Held until the pass is submitted: no other session's resource plan comes between this pass's and the pass.
  std::unique_lock<std::recursive_mutex> resource_lock(e_->resource_plan_mu(), std::defer_lock);
  if (unified_active_) resource_lock.lock();
  end_prefill_timing();
  plan::PrefillPass pass;
  flyx_plan* pass_plan = nullptr;
  if (!next_prefill_pass(&pass, &pass_plan)) return false;

  // A last pass of a round's rows or fewer, where the engine's passes are longer, computes as a round (numerics.md:
  // K): the state after it is not what a fresh prefill of a longer prompt reproduces, which runs these rows in a
  // longer pass.  Where the state it starts from is one a fresh prefill reproduces (Session::canonical()), or the end
  // of such a tail of an earlier request, its rows are a round tail from there (Session::round_tail): a longer prompt
  // prefills them again from that start, and the end's checkpoint serves only the same prompt again.  The start gets
  // a checkpoint where it can hold one (PrefillCheckpoints::before): the pass's own start past the reused state, else
  // whatever restore point the session has there or before it.  Live state with a reply's rows keeps the checkpoint at
  // the prompt's end, as before.  With an alignment above 1 the backend's checkpoint already is such a pass's start
  // where that is aligned (the multiple it crosses), and a pass starting elsewhere is no restore point.
  if (pass.last && pass.rows <= FLYX_MAX_ROWS && ckpts_.align == 1 && s_->pass_rows() > FLYX_MAX_ROWS)
    tail_start_ = s_->canonical() == pos_ ? pos_ : s_->tail_to() == pos_ ? s_->tail_from() : -1;
  if (ran_) {
    const auto takes = ckpts_.before(*ran_, &pass, tail_start_);
    if (!takes.empty() && !ckpts_.in_media(pos_)) s_->advanced(prompt, pos_, media());
    take_checkpoints(takes);
  }
  if (tail_start_ > 0 && ckpts_.keep == n_) s_->touch_checkpoint(prompt, tail_start_, true, false, media());

  const PassSnapshot kept = ckpts_.inside(pass, [this] { return prefill_limits().max_snap_lag; });
  if (kept.tell && api_->prefill_snapshot) {
    if (const int snap_rc = api_->prefill_snapshot(s_->seq(), *kept.tell); snap_rc != 0)
      return fail(std::string("prefill_snapshot: ") + api_->last_error(), true, is_oom_rc(snap_rc));
  }
  if (unified_active_) {
    unified_prefill_pass_t0_ = os::now_ms();
    unified_prefill_pass_rows_ = pass.rows;
    unified_prefill_pass_pos_ = pos_;
    unified_prefill_timing_pending_ = true;
  }
  std::vector<int32_t> embed_rows;
  flyx_prefill_input in = prefill_input(pass, kept.at, &embed_rows);
  std::vector<int32_t> score_targets;
  std::vector<flyx_token_logprob> score_out;
  flyx_score_spec score_spec{};
  if (pass.last && req_.score) {
    score_targets.assign(size_t(pass.rows), -1);
    score_targets.back() = req_.score->continuations[0][0];
    score_out.resize(size_t(pass.rows));
    score_spec = {score_targets.data(), req_.score->top_logprobs, score_out.data()};
    in.score = &score_spec;
  }
  const bool sample = pass.last && !req_.prefill_only && !req_.score;
  if (unified_active_ && !pass.last) compile_next_pass_ahead();
  const int rc = api_->prefill_ex(pass_plan, s_->seq(), &in, sample ? &g_ : nullptr);
  if (unified_active_) unified_loop_.join_ahead();
  if (resource_lock.owns_lock()) resource_lock.unlock();
  if (rc != 0) return fail(std::string("prefill_ex: ") + api_->last_error(), true, is_oom_rc(rc));
  if (pass.last && req_.score) {
    score_first_lp_ = score_out.back();
    score_first_ready_ = true;
  }
  ran_ = pass;
  s_->prefilled(pos_, int(pass.end()));
  pos_ = int(pass.end());
  if (req_.on_prefill) req_.on_prefill(pos_, n_);
  if (!pass.last) return true;

  s_->advanced(prompt, n_, media());
  if (tail_start_ >= 0) s_->round_tail(tail_start_, n_);
  if (e_->options().lookup && !e_->lookup_widths().empty() && !req_.prefill_only && !req_.score &&
      !(req_.grammar && req_.grammar_reference) && e_->options().cycle.empty())
    s_->rounds().warm_lookup(s_->tokens());
  g_.mask = nullptr;  // rounds run unmasked unless a token has to be chosen again
  phase_ = Phase::kFinishPrefill;
  return true;
}

void Generation::fill_mask(bool again) {
  const size_t words = mask_.size();
  if (req_.grammar) req_.grammar->allowed(mask_.data());
  else std::fill(mask_.begin(), mask_.end(), ~0u);
  if (again && thinking_.refusing()) {
    const std::vector<uint32_t> grammar = mask_;  // the grammar's mask, kept for where the budget gives way
    thinking_.refuse(mask_.data(), words);
    if (std::any_of(mask_.begin(), mask_.end(), [](uint32_t w) { return w != 0; })) return;
    // The grammar takes only tokens the budget refuses here: holding to both would leave no token to choose.  The
    // reply goes on unbudgeted.
    log::info("flyx: the reply's grammar takes only what its thinking budget refuses here: its thinking budget is not "
              "kept");
    mask_ = grammar;
    thinking_ = ThinkingBudget();
    return;
  }
  const int32_t f = again || thinking_.imposed() ? thinking_.forced() : -1;
  if (f < 0 || size_t(f) / 32 >= words) return;
  const uint32_t bit = 1u << (f % 32);
  const bool allowed = (mask_[size_t(f) / 32] & bit) != 0;
  if (!allowed) {
    // The grammar takes no end of the thinking here: the budget cannot end it, and holding to it would leave no
    // token to choose.  The reply goes on unbudgeted.
    log::info("flyx: the reply's grammar does not let its thinking end here: its thinking budget is not kept");
    thinking_ = ThinkingBudget();
    return;
  }
  std::fill(mask_.begin(), mask_.end(), 0u);
  mask_[size_t(f) / 32] = bit;
}

int Generation::rejected(const flyx_round_result& r, bool again) {
  if (finish_ || !constrained()) return -1;
  for (int i = 0; i < r.n_tokens; ++i) {
    if (!thinking_.allows(r.tokens[i])) return i;
    if (req_.grammar && !req_.grammar->accept(r.tokens[i])) return i;
    thinking_.take(r.tokens[i], again && i == 0);
    // A stop token the request goes on past (ignore_eos: a measurement's fixed number of tokens) is where the reply
    // the grammar holds ends.  What follows is no reply's, so nothing holds it; the matcher, which has ended, is not
    // asked again (it takes no token after a stop token, and has no mask to give).
    const std::vector<int32_t>& eos = e_->eos();
    if (req_.ignore_eos && std::find(eos.begin(), eos.end(), r.tokens[i]) != eos.end()) {
      grammar_over_ = true;
      return -1;
    }
  }
  return -1;
}

bool Generation::read_round_logprobs(const flyx_round_result& r, flyx_token_logprob* lps) {
  if (!req_.logprobs || r.n_tokens <= 0) return true;
  const int n = api_->read_logprobs(s_->seq(), r.seq_no, lps, FLYX_MAX_WIDE_ROWS);
  if (n < r.n_tokens) {
    const char* detail = api_->last_error();
    return fail(std::string("read_logprobs: ") +
                    (detail && *detail ? detail : "returned fewer logprobs than emitted tokens"),
                true, is_oom_rc(n));
  }
  return true;
}

bool Generation::deliver(const flyx_round_result& r, const flyx_token_logprob* lps) {
  auto is_stop = [&](int32_t t) {
    for (int i = 0; i < g_.n_stop_ids; ++i)
      if (g_.stop_ids[i] == t) return true;
    return false;
  };
  int32_t shown[FLYX_MAX_WIDE_ROWS];
  flyx_token_logprob shown_lp[FLYX_MAX_WIDE_ROWS];
  int n_shown = 0;
  for (int i = 0; i < r.n_tokens && !finish_; ++i) {
    const int32_t t = r.tokens[i];
    if (is_stop(t)) {
      finish_ = FLYX_FINISH_STOP;
      result_.stop_token = t;
      break;
    }
    if (lps) shown_lp[n_shown] = lps[i];
    shown[n_shown++] = t;
    if (++emitted_ >= max_new_) finish_ = FLYX_FINISH_LENGTH;
  }
  if (n_shown > 0) {
    reply_.push(shown, n_shown, lps ? shown_lp : nullptr);
    // A stop string inside these tokens ends the reply, whatever else did, at the token completing it: the tokens
    // after that one (a speculative round's) are no reply's, as a stop token's are not, so a reply's count is plain
    // decoding's whatever its rounds accepted.
    if (!reply_.stop_string().empty()) {
      finish_ = FLYX_FINISH_STOP;
      emitted_ -= static_cast<int>(reply_.tokens().size() - reply_.generated());
    }
    if (reply_.refused()) s_->cancel();
  }
  if (!finish_ && cancelled()) finish_ = FLYX_FINISH_CANCEL;
  if (!finish_ && r.stopped) finish_ = FLYX_FINISH_LENGTH;  // limit or context end
  return !finish_;
}

bool Generation::take_checkpoints(const std::vector<CheckpointTake>& takes, bool* oom) {
  if (oom) *oom = false;
  bool ok = true;
  for (const CheckpointTake& t : takes) {
    if (t.inside >= 0 && (!api_->prefill_snapshot || api_->prefill_snapshot(s_->seq(), t.inside) != 0))
      continue;  // the backend holds it no more
    bool ckpt_oom = false;
    if (!s_->take_checkpoint(req_.prompt, pos_, t.keep, t.anchor, t.share, media(), t.kind, &ckpt_oom) && !t.optional) {
      ok = false;
      if (oom && ckpt_oom) *oom = true;
    }
  }
  return ok;
}

bool Generation::checkpoint_prompt_end(bool* oom) {
  if (oom) *oom = false;
  // A checkpoint at the end of the prompt (nothing in flight now): a retry
  // with an edited reply, or a client that rewrites the reply, starts here. The backend keeps the last multiple of
  // its alignment the prompt reaches; when the last pass crossed the kept cut, that is it.
  // A follow-up can reuse a long decoded tail. Its end-of-prefill checkpoint can now own those staged
  // KV pages and a restorable recurrent state. Short continuations keep their usual cheap checkpoint.
  if (ran_) {
    // The cuts' states first, then the prompt end's below, with its pre-head vector (backend_abi.h: checkpoint).
    if (!take_checkpoints(ckpts_.crossed(*ran_), oom)) return false;
  } else {  // the whole prompt was reused: the checkpoint it came from, where one holds its head too
    if (s_->touch_checkpoint(req_.prompt, n_, ckpts_.keep == n_, /*require_head=*/true, media())) return true;
    if (n_ % ckpts_.align != 0) return true;
  }
  return take_checkpoints(ckpts_.at_end(ran_ ? &*ran_ : nullptr, tail_start_, s_->system_checkpoint()), oom);
}

bool Generation::run_score_prompt_tail(int start_pos, int32_t target_id, int top_k, flyx_token_logprob* out_lp) {
  int cur = start_pos;
  while (cur < n_) {
    if (cancelled()) {
      if (cur > start_pos) {
        if (ckpts_.in_media(cur)) s_->reset_after_error();
        else s_->advanced(req_.prompt, cur, media());
      }
      return false;
    }
    std::unique_lock<std::recursive_mutex> resource_lock(e_->resource_plan_mu(), std::defer_lock);
    flyx_plan* pass_plan = nullptr;
    int chunk_rows = 0;
    if (!unified_active_) {
      int max_w = std::max(1, std::min(s_->pass_rows(), prefill_limits().max_rows));
      if (const int ec = explicit_chunk(); ec > 0) max_w = std::min(max_w, ec);
      const int align = e_->prefill_align();
      if (align > 1 && max_w > align) max_w = max_w / align * align;
      chunk_rows = std::min(n_ - cur, max_w);
      pass_plan = e_->prefill_plan();
      if (!pass_plan) return fail("score refused: no lowered prefill plan handle", true);
    } else {
      resource_lock.lock();
      plan::PrefillPassInputs ppi;
      ppi.begin = cur;
      ppi.end = n_;
      ppi.align = e_->prefill_align();
      ppi.explicit_chunk = explicit_chunk();
      ppi.base_chunk = e_->prefill_base();
      ppi.prefill_snapshot = false;
      ppi.keeps_any = false;
      plan::WorkBatch work = unified_work_batch(n_ - cur, cur, false);
      work.prefill_passes = ppi;
      const exec::PreparedStep prep = unified_loop_.prepare_step(work, pass_limits_reader());
      if (!prep.ok || !prep.passes)
        return fail(prep.error.empty() ? "unified score prompt-tail plan failed" : prep.error, true,
                    exec::is_backend_oom(prep.failure));
      e_->note_resource_phase(prep.allocated.phase);
      std::string low_err;
      bool low_oom = false;
      pass_plan = e_->acquire_unified_prefill_plan(prep.allocated.shape, &low_err, &low_oom);
      if (!pass_plan) return fail(low_err.empty() ? "unified score plan lowering failed" : low_err, true, low_oom);
      chunk_rows = std::min(n_ - cur, prep.passes->first().rows);
    }
    plan::PrefillPass pass;
    pass.pos = cur;
    pass.rows = chunk_rows;
    pass.last = (cur + chunk_rows == n_);
    std::vector<int32_t> embed_rows;
    flyx_prefill_input in = prefill_input(pass, -1, &embed_rows);
    std::vector<int32_t> targets;
    std::vector<flyx_token_logprob> lp_buf;
    flyx_score_spec sc{};
    if (pass.last) {
      targets.assign(size_t(chunk_rows), -1);
      targets.back() = target_id;
      lp_buf.resize(size_t(chunk_rows));
      sc = {targets.data(), top_k, lp_buf.data()};
      in.score = &sc;
    }
    const int rc = api_->prefill_ex(pass_plan, s_->seq(), &in, nullptr);
    if (resource_lock.owns_lock()) resource_lock.unlock();
    if (rc != 0) return fail(std::string("prefill_ex (score prompt tail): ") + api_->last_error(), true, is_oom_rc(rc));
    s_->prefilled(cur, cur + chunk_rows);
    cur += chunk_rows;
    if (pass.last) *out_lp = lp_buf.back();
  }
  s_->advanced(req_.prompt, n_, media());
  return true;
}

bool Generation::run_score_continuation(const std::vector<int32_t>& cont, int top_k, flyx_token_logprob* out_lps,
                                        bool return_to_decode) {
  const int total = static_cast<int>(cont.size()) - 1;
  if (total <= 0) return true;
  int off = 0;
  while (off < total) {
    if (cancelled()) {
      if (off > 0) {
        std::vector<int32_t> partial = req_.prompt;
        partial.insert(partial.end(), cont.begin(), cont.begin() + off);
        s_->advanced(partial, static_cast<int>(partial.size()), media());
      }
      return false;
    }
    std::unique_lock<std::recursive_mutex> resource_lock(e_->resource_plan_mu(), std::defer_lock);
    flyx_plan* pass_plan = nullptr;
    int chunk_rows = 0;
    const int seq_pos = n_ + off;
    if (!unified_active_) {
      int max_w = std::max(1, std::min(s_->pass_rows(), prefill_limits().max_rows));
      if (const int ec = explicit_chunk(); ec > 0) max_w = std::min(max_w, ec);
      const int align = e_->prefill_align();
      if (align > 1 && max_w > align) max_w = max_w / align * align;
      chunk_rows = std::min(total - off, max_w);
      pass_plan = e_->prefill_plan();
      if (!pass_plan) return fail("score refused: no lowered prefill plan handle", true);
    } else {
      resource_lock.lock();
      plan::PrefillPassInputs ppi;
      ppi.begin = seq_pos;
      ppi.end = n_ + total;
      ppi.align = e_->prefill_align();
      ppi.explicit_chunk = explicit_chunk();
      ppi.base_chunk = e_->prefill_base();
      ppi.prefill_snapshot = false;
      ppi.keeps_any = false;
      plan::WorkBatch work = unified_work_batch(total - off, seq_pos, false);
      work.prefill_passes = ppi;
      const exec::PreparedStep prep = unified_loop_.prepare_step(work, pass_limits_reader());
      if (!prep.ok || !prep.passes)
        return fail(prep.error.empty() ? "unified score continuation plan failed" : prep.error, true,
                    exec::is_backend_oom(prep.failure));
      e_->note_resource_phase(prep.allocated.phase);
      std::string low_err;
      bool low_oom = false;
      pass_plan = e_->acquire_unified_prefill_plan(prep.allocated.shape, &low_err, &low_oom);
      if (!pass_plan) return fail(low_err.empty() ? "unified score plan lowering failed" : low_err, true, low_oom);
      chunk_rows = std::min(total - off, prep.passes->first().rows);
    }
    flyx_prefill_input in{};
    in.tokens = cont.data() + off;
    in.n = chunk_rows;
    in.return_to_decode = (return_to_decode && off + chunk_rows == total) ? 1 : 0;
    int32_t prev_buf[input_prep::kMaxPrevTokens];
    const int n_prev = std::min(seq_pos, input_prep::kMaxPrevTokens);
    for (int i = 0; i < n_prev; ++i) {
      const int idx = seq_pos - n_prev + i;
      prev_buf[i] = idx < n_ ? req_.prompt[size_t(idx)] : cont[size_t(idx - n_)];
    }
    if (n_prev > 0) {
      in.prev_tokens = prev_buf;
      in.n_prev_tokens = n_prev;
    }
    flyx_score_spec sc{cont.data() + off + 1, top_k, out_lps + off + 1};
    in.score = &sc;
    const int rc = api_->prefill_ex(pass_plan, s_->seq(), &in, nullptr);
    if (resource_lock.owns_lock()) resource_lock.unlock();
    if (rc != 0) return fail(std::string("prefill_ex (score): ") + api_->last_error(), true, is_oom_rc(rc));
    s_->prefilled(seq_pos, seq_pos + chunk_rows);
    off += chunk_rows;
  }
  std::vector<int32_t> full = req_.prompt;
  full.insert(full.end(), cont.begin(), cont.begin() + total);
  s_->advanced(full, static_cast<int>(full.size()), media());
  return true;
}

bool Generation::run_score() {
  struct UnifiedScoreReplyGuard {
    Generation* g = nullptr;
    ~UnifiedScoreReplyGuard() {
      if (g && g->unified_active_) {
        std::lock_guard<std::recursive_mutex> rlock(g->e_->resource_plan_mu());
        g->unified_loop_.reply_ended();
      }
    }
  } reply_guard{this};
  auto cancel_score = [&]() -> bool {
    result_.usage.prefill_ms = os::now_ms() - started_ms_;
    result_.usage.finish_reason = FLYX_FINISH_CANCEL;
    restore_forced_width();
    phase_ = Phase::kDone;
    return false;
  };

  const ScoreSpec& spec = *req_.score;
  const int top_k = spec.top_logprobs;
  if (result_.usage.reused_tokens < n_) {
    const int new_rows = n_ - result_.usage.reused_tokens;
    if (unified_active_ && new_rows > 0)
      e_->ingest_router_hits(/*is_decode=*/false, /*mid_decode=*/false, ran_ && ran_->rows == new_rows ? new_rows : 0);
    std::string dec_err;
    bool dec_oom = false;
    if (!ensure_decode_home(&dec_err, &dec_oom)) return fail(dec_err, false, dec_oom);
  }
  bool ckpt_oom = false;
  if (!checkpoint_prompt_end(&ckpt_oom)) return fail("could not checkpoint the prefilled prompt", true, ckpt_oom);

  ScoreResult out;
  out.prompt_tokens = n_;
  out.cached_tokens = result_.usage.reused_tokens;
  out.results.resize(spec.continuations.size());

  const size_t M = spec.continuations.size();
  for (size_t k = 0; k < M; ++k) {
    if (cancelled()) return cancel_score();
    const std::vector<int32_t>& cont = spec.continuations[k];
    const size_t C = cont.size();
    std::vector<flyx_token_logprob> lps(C);
    if (k == 0) {
      if (!score_first_ready_) return fail("score: prompt-end logprob was not computed", true);
      lps[0] = score_first_lp_;
    } else {
      bool first_done = false;
      if (s_->state_pos() == n_) {
        std::string dec_err;
        bool dec_oom = false;
        if (!ensure_decode_home(&dec_err, &dec_oom)) return fail(dec_err, false, dec_oom);
        const int rc = api_->score_head(e_->prefill_plan(), s_->seq(), cont[0], top_k, &lps[0]);
        if (rc < 0) {
          const char* detail = api_->last_error();
          return fail(std::string("score_head: ") + (detail && *detail ? detail : "failed"), true, is_oom_rc(rc));
        }
        first_done = (rc == 0);
      }
      if (!first_done) {
        if (unified_active_) {
          std::string dec_err;
          bool dec_oom = false;
          if (!ensure_decode_home(&dec_err, &dec_oom)) return fail(dec_err, false, dec_oom);
        }
        std::string how, err;
        int rpos = s_->prepare(req_.prompt, &how, &err, media(), /*allow_replay=*/true, fresh_, /*allow_reuse=*/true,
                               /*allow_divergence=*/false, INT_MAX);
        if (rpos < 0) return fail(err, true, is_oom_rc(rpos));
        if (rpos == n_) {
          std::string dec_err;
          bool dec_oom = false;
          if (!ensure_decode_home(&dec_err, &dec_oom)) return fail(dec_err, false, dec_oom);
          const int rc = api_->score_head(e_->prefill_plan(), s_->seq(), cont[0], top_k, &lps[0]);
          if (rc < 0) {
            const char* detail = api_->last_error();
            return fail(std::string("score_head: ") + (detail && *detail ? detail : "failed"), true, is_oom_rc(rc));
          }
          if (rc == 0) {
            first_done = true;
          } else {
            rpos = s_->prepare(req_.prompt, &how, &err, media(), /*allow_replay=*/false, fresh_, /*allow_reuse=*/true,
                               /*allow_divergence=*/false, INT_MAX);
            if (rpos < 0) return fail(err, true, is_oom_rc(rpos));
          }
        }
        if (!first_done) {
          if (!encode_held(rpos)) return false;
          if (!run_score_prompt_tail(rpos, cont[0], top_k, &lps[0])) {
            if (failed_) return false;
            return cancel_score();
          }
        }
      }
    }
    if (C > 1) {
      if (!run_score_continuation(cont, top_k, lps.data(), /*return_to_decode=*/k + 1 == M)) {
        if (failed_) return false;
        return cancel_score();
      }
    }
    ScoreContinuationResult cr;
    cr.tokens.reserve(C);
    double sum = 0.0;
    for (size_t j = 0; j < C; ++j) {
      sum += static_cast<double>(lps[j].logprob);
      cr.tokens.push_back({cont[j], lps[j]});
    }
    cr.sum_logprob = sum;
    cr.mean_logprob = C > 0 ? sum / static_cast<double>(C) : 0.0;
    if (C > static_cast<size_t>(INT32_MAX - out.scored_tokens))
      return fail("score: total scored token count overflow", false);
    out.scored_tokens += static_cast<int>(C);
    out.results[k] = std::move(cr);
  }

  // Ensure decode KV/ShortConv pins are resident BEFORE restoring to prompt end on paged backends.
  if (unified_active_) {
    std::string dec_err;
    bool dec_oom = false;
    if (!ensure_decode_home(&dec_err, &dec_oom)) return fail(dec_err, false, dec_oom);
  }
  // Leave the session cleanly positioned at prompt end so follow-up score requests reuse 100% of the prompt.
  if (s_->state_pos() > n_) {
    std::string how, err;
    const int rpos = s_->prepare(req_.prompt, &how, &err, media(), /*allow_replay=*/true, fresh_, /*allow_reuse=*/true,
                                 /*allow_divergence=*/false, INT_MAX);
    if (rpos < 0) return fail(err, true, is_oom_rc(rpos));
  }
  result_.score = std::move(out);
  result_.usage.prefill_ms = os::now_ms() - started_ms_;
  result_.usage.finish_reason = cancelled() ? FLYX_FINISH_CANCEL : FLYX_FINISH_STOP;
  s_->publish(req_.prompt, {}, 0, -1, req_.media_spans.empty() ? nullptr : &req_.media_spans,
              req_.rendered_text.empty() ? nullptr : &req_.rendered_text,
              req_.rendered_images.empty() ? nullptr : &req_.rendered_images, &req_.prompt_encoding);
  restore_forced_width();
  phase_ = Phase::kDone;
  return false;
}

bool Generation::finish_prefill() {
  if (req_.capture) {
    req_.capture->canonicalize(e_->model().desc());
    result_.capture = req_.capture;
  }
  if (req_.score) return run_score();
  if (req_.prefill_only) {
    // No ring entry was requested. Capturing the end checkpoint waits for the last prefill pass.
    // The checkpoint copies the prompt's K/V and ShortConv state, which the paged prefill released
    // per visit: publish the decode plan (resident pins filled from the write-backs) first. A fully
    // reused prompt ran no prefill (its pins are already resident with the live state).
    if (result_.usage.reused_tokens < n_) {
      std::string dec_err;
      bool dec_oom = false;
      if (!ensure_decode_home(&dec_err, &dec_oom)) return fail(dec_err, false, dec_oom);
    }
    bool ckpt_oom = false;
    if (!checkpoint_prompt_end(&ckpt_oom)) return fail("could not checkpoint the prefilled prompt", true, ckpt_oom);
    result_.usage.prefill_ms = os::now_ms() - started_ms_;
    result_.usage.finish_reason = cancelled() ? FLYX_FINISH_CANCEL : FLYX_FINISH_LENGTH;
    s_->publish(req_.prompt, {}, 0, -1, req_.media_spans.empty() ? nullptr : &req_.media_spans,
                req_.rendered_text.empty() ? nullptr : &req_.rendered_text,
                req_.rendered_images.empty() ? nullptr : &req_.rendered_images, &req_.prompt_encoding);
    phase_ = Phase::kDone;
    return false;
  }
  flyx_round_result r{};
  if (const int rc = api_->read(s_->seq(), &r); rc != 0)
    return fail(std::string("read: ") + api_->last_error(), true, is_oom_rc(rc));
  flyx_token_logprob lps[FLYX_MAX_WIDE_ROWS]{};
  if (!read_round_logprobs(r, lps)) return false;
  end_prefill_timing();
  s_->record(r, -2);
  if (rejected(r, false) >= 0) return fail("the first token does not fit the reply's grammar", true);
  // The first token goes out before the decode home and the checkpoint: nothing is in flight until the rounds below, so
  // both find the same state after it, and their copies (the weights the prefill displaced; a slot's first use pins its
  // host memory, ~30 ms on the 27B) stay off the time to the first token.
  const bool more = deliver(r, req_.logprobs ? lps : nullptr);
  {
    std::string dec_err;
    bool dec_oom = false;
    // Prefill released each visit's K/V after its visit; the checkpoint below and every round read
    // them again. Transition to the canonical steady decode layout(n_) via the unified loop so its cost rides in
    // prefill_ms (off the unified loop there is no resource plan to publish).
    // The touch table keeps what one pass of a size touched: a prompt that ran in several passes is no observation.
    const int new_rows = n_ - result_.usage.reused_tokens;
    if (unified_active_ && new_rows > 0)
      e_->ingest_router_hits(/*is_decode=*/false, /*mid_decode=*/false, ran_ && ran_->rows == new_rows ? new_rows : 0);
    if (!ensure_decode_home(&dec_err, &dec_oom)) return fail(dec_err, false, dec_oom);
  }
  result_.usage.prefill_ms = os::now_ms() - started_ms_;
  checkpoint_prompt_end();
  decoding_ms_ = os::now_ms();
  decode_alone_ = e_->generations() == 1;
  decode_generation_epoch_ = e_->generation_epoch();
  decode_prices_epoch_ = e_->round_prices_epoch();

  // Rounds.  Which one to launch, and how many may be in flight, is the
  // session's RoundChooser's to say (core/speculation/chooser.h).
  RoundChooser& rounds = s_->rounds();
  // Bit-exact output hides a chooser running on stand-in costs (all widths 1.0 ms: every round the widest), so fail
  // loudly in debug builds where the load did not time the rounds it may choose (Engine::time_load_rounds).
  assert(e_->round_costs_timed() && "speculation chooser entered with untimed round costs");
  if (!rounds.configured()) {
    // Each drafter's trained chain, where its runs start (RoundChooser: a round that kept nearly all of it widens).
    std::vector<int> trained_chains(size_t(std::max(e_->model().drafters(), 0)));
    for (size_t d = 0; d < trained_chains.size(); ++d) trained_chains[d] = e_->model().block_drafts(int(d));
    rounds.configure(&e_->widths(), &e_->round_drafters(), &e_->round_ms(), &e_->lookup_widths(), &e_->round_trunks(),
                     &e_->lookup_ms(), &e_->adaptive_checkpoints(), &e_->round_ms_per_token(), e_->round_ms_at(),
                     e_->round_tokens(), e_->round_costs(), e_->lookup_costs(), &trained_chains);
  }
  // The reference for grammar tests masks every round's first token, one round at a time.
  every_ = req_.grammar && req_.grammar_reference;
  const std::vector<size_t>& cycle = e_->options().cycle;
  if (!cycle.empty()) rounds.cycle(cycle);  // a measurement's rounds, from the reply's first on
  // Wide lookup rounds only without penalties, relaxed acceptance or a grammar: their head chooses plain rows.
  const bool wide = !req_.grammar && g_.presence_penalty == 0.f && g_.frequency_penalty == 0.f &&
                    g_.accept_min_p <= 0.f && g_.accept_typical <= 0.f;
  const bool adaptive = e_->options().adaptive && !every_ && g_.accept_min_p <= 0.f && g_.accept_typical <= 0.f;
  rounds.begin(e_->options().lookup && !every_ && cycle.empty(), wide, adaptive);
  sync_device_stops();
  in_flight_ = 0;
  read_ms_ = 0;
  trace_read_ms_ = 0;
  launching_ = more;
  if (s_->disk_cache()) next_disk_stage_ = (int64_t(n_) / kAnchorTokens + 1) * kAnchorTokens;
  phase_ = Phase::kRounds;
  return true;
}

static bool single_allowed_token(const std::vector<uint32_t>& mask, int32_t vocab) {
  if (vocab <= 0 || mask.empty()) return false;
  const size_t full = size_t(vocab / 32);
  const int rem = vocab & 31;
  const uint32_t tail = rem ? ((1u << rem) - 1u) : 0u;
  int found = 0;
  for (size_t i = 0; i < mask.size() && i <= full; ++i) {
    uint32_t w = mask[i];
    if (i == full) w &= tail;
    if (!w) continue;
    if ((w & (w - 1)) != 0 || ++found > 1) return false;
  }
  return found == 1;
}

void Generation::sync_device_stops() {
  RoundChooser& rounds = s_->rounds();
  const size_t drafters = e_->adaptive_checkpoints().size();
  for (size_t d = 0; d < drafters; ++d)
    rounds.stops_on_device(static_cast<int>(d), e_->drafter_stops_on_device(s_->seq(), static_cast<int>(d)));
}

void Generation::prepare_round(RoundChoice* chosen, bool masked, bool again, flyx_gen_params* params,
                               flyx_plan** plan) {
  const RoundChoice& round = *chosen;
  *params = g_;
  // A token the thinking budget writes whatever the model would choose (ThinkingBudget::imposed) is chosen under the
  // mask from the start, not chosen again after: where no round is in flight, so that the budget's state is the
  // reply's.  Behind one in flight it may be stale (that round may write the forced token, or the marker's last), and
  // a mask from it would force the token again: such a round goes unmasked, rejected() checks it when it is read.
  // Where the budget is just spent the round goes unmasked too: the model's own choice first, a close it writes there
  // its own, another token chosen again (choose_again).  No mask once the reply the grammar holds has ended
  // (rejected()): its matcher has none to give.  On the reply's opening round with none in flight, also mask when the
  // grammar allows exactly one token (e.g. a required role/content marker right after prefill), avoiding an unmasked
  // rejection, rollback, and discarded in-flight round.
  masked = (masked || (thinking_.imposed() && in_flight_ == 0)) && constrained();
  if (masked) {
    fill_mask(again);
    params->mask = mask_.data();
  } else if (result_.usage.rounds == 0 && in_flight_ == 0 && constrained() && req_.grammar) {
    req_.grammar->allowed(mask_.data());
    if (single_allowed_token(mask_, e_->model().desc().vocab)) {
      masked = true;
      params->mask = mask_.data();
    }
  }
  if (round.lookup) {
    params->drafts = s_->rounds().drafts().data();
    params->n_drafts = round.width;
    params->drafts_at = static_cast<int32_t>(s_->tokens().size());
    *plan = e_->lookup_plan(round.index);
    return;
  }
  if (round.adaptive) {
    flyx_plan* ap = masked ? nullptr : e_->adaptive_plan(round.drafter);
    if (ap && e_->seq_stops_on_device(s_->seq(), ap)) {
      if (const flyx_stop_policy* sp =
              s_->rounds().stop_policy_at(round.drafter, static_cast<int>(s_->tokens().size()))) {
        params->stop_policy = sp;
        *plan = ap;
        return;
      }
    }
    // Nothing stops it on the device: the fixed round the choice names, and the round read as that round.
    chosen->adaptive = false;
    chosen->width = e_->widths()[round.index];
  }
  if (e_->round_trees()[round.index]) {  // its edges rated as the drafter's verified rounds taught (TreeCalibration)
    e_->tree_calibration()->get(round.drafter, g_.temperature > 0.f, &tree_cal_);
    params->tree_calibration = &tree_cal_;
  }
  *plan = e_->round_plan(round.index);
}

bool Generation::launch(RoundChoice round, bool masked, bool again) {
  flyx_gen_params params{};
  flyx_plan* plan = nullptr;
  prepare_round(&round, masked, again, &params, &plan);
  auto graph_captures = [&]() -> uint64_t {
    if (!api_->graph_stats || !s_->seq()) return 0;
    flyx_graph_stats gs{};
    return api_->graph_stats(s_->seq(), &gs) == 0 ? gs.captured : 0;
  };
  const uint64_t captures_before = graph_captures();
  const double launching = os::now_ms();  // the launch's own time is the round's (a backend may run it there)
  int launch_rc = 0;
  {
    std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());
    if (unified_active_) {
      // Steady rounds borrow the active decode home (UnifiedExecutionLoop::prepare_decode_launch): no solve, no copy,
      // no publish.  Bucket-crossing replans are drained in Generation::round() when in_flight_ == 0.
      const int64_t dec_pos =
          unified_decode_bucket_pos_ > 0 ? unified_decode_bucket_pos_ : static_cast<int64_t>(s_->tokens().size());
      // Always the canonical decode rows=1, so speculative width changes (DSpark 1..7, lookup 3..15) keep the same
      // home: zero weight moves, no Gate 4 drift.
      const exec::PreparedExecution prep = unified_loop_.prepare_decode_launch(unified_work_batch(1, dec_pos, true));
      if (!prep.ok) {
        fail(prep.error.empty() ? "unified decode resource plan failed" : prep.error, false,
             exec::is_backend_oom(prep.failure));
        return false;
      }
      e_->note_resource_phase(prep.phase);
    }
    launch_epoch_[in_flight_] = e_->generation_epoch();
    launch_rc = api_->launch(plan, s_->seq(), &params);
  }
  if (launch_rc != 0) {
    fail(std::string("launch: ") + api_->last_error(), true, is_oom_rc(launch_rc));
    return false;
  }
  // A launch that captured its round's graph held the host while the round in flight ran out (that one is not timed);
  // its own round starts on the device as the launch returns, the capture done.
  const bool captured_graph = graph_captures() != captures_before;
  if (captured_graph && in_flight_ > 0) read_ms_ = 0;
  launch_ms_[in_flight_] = alone_ && !batched_ ? (captured_graph ? os::now_ms() : launching) : kUntimed;
  launch_at_[in_flight_] = static_cast<int>(s_->tokens().size());
  launch_idle_[in_flight_] = in_flight_ == 0;
  launched_[in_flight_++] = round;
  result_.adaptive_rounds += params.stop_policy != nullptr;  // as launched(): the adaptive plan's rounds
  return true;
}

// The plan whose work a round's result is: its own; an adaptive round's, its drafter's chain of the drafts it verified
// (-1: none such, or none verified: a block drafter's stop at checkpoint 0 paid its block as well as plain decoding's
// round, so it teaches neither plan's cost).
long Generation::ran_as(const RoundChoice& was, const flyx_round_result& r) const {
  if (!was.adaptive) return long(was.index);
  const auto& ws = e_->widths();
  const auto& ds = e_->round_drafters();
  const auto& tr = e_->round_trees();
  for (size_t i = 0; r.n_drafts > 0 && i < ws.size(); ++i)
    if (ds[i] == was.drafter && ws[i] == r.n_drafts && !tr[i]) return long(i);
  return -1;
}

bool Generation::shown() const { return req_.shown ? req_.shown() : reply_.published() > 0; }

// The chooser's (RoundChooser::in_flight_limit), and one where every round's first token is masked
// (GenerateRequest::grammar_reference), and one before the client has been shown the reply's first output where the
// decode layout carries a dense ring (PlanAllocator::decode_ring).  A round's launch there keeps pace with the device's
// progress through the round ahead, so the round ahead is read only once the one behind it has been issued, a round
// late: until the reply's first output, that read is what the client waits for.  Past it the second round in flight
// keeps the device busy through the host's turn between two rounds.
int Generation::in_flight_limit() const {
  if (every_ || (!shown() && e_->plan_allocator().decode_ring())) return 1;
  return s_->rounds().in_flight_limit();
}

bool Generation::round_ready() const {
  return in_rounds() && !stage_due_ && !unified_replan_due_ && int64_t(emitted_) + in_flight_ < max_new_ &&
         in_flight_ < in_flight_limit();
}

bool Generation::round_candidates(std::vector<RoundCandidate>* out) {
  if (!round_ready()) return false;
  sync_device_stops();
  s_->rounds().candidates(s_->tokens(), in_flight_, out);
  if (g_.accept_min_p > 0.f || g_.accept_typical > 0.f)
    for (auto& c : *out) c.batchable = false;  // relaxed acceptance runs alone (launch_batch)
  return !out->empty();
}

void Generation::commit_round(const RoundChoice& choice, NextRound* out, int room) {
  s_->rounds().commit(choice, in_flight_, room);
  RoundChoice round = choice;
  prepare_round(&round, every_, false, &out->g, &out->plan);
  out->round = round;
  out->rows = round.width + 1;
}

bool Generation::round(bool wait, bool* busy) {
  RoundChooser& rounds = s_->rounds();
  if (stage_due_ && !in_flight_) {
    // All the device's rows have now been read and checked against the grammar. Only published tokens
    // enter the staged prefix, excluding output held for a stop string and rounds after the reply ended.
    const int pos = s_->state_pos();
    if (launching_ && !cancelled() && pos >= next_disk_stage_ && size_t(pos) <= size_t(n_) + reply_.published())
      s_->take_checkpoint(s_->tokens(), pos, false, Session::Anchor::Staging, false,
                          req_.media_spans.empty() ? nullptr : &req_.media_spans);
    next_disk_stage_ = s_->disk_cache() ? (int64_t(pos) / kAnchorTokens + 1) * kAnchorTokens : 0;
    stage_due_ = false;
  }
  if (unified_active_ && unified_replan_due_ && !in_flight_) {
    std::lock_guard<std::recursive_mutex> lock(e_->resource_plan_mu());
    if (pending_rebalance_transfer_ms_) {
      // Refit on all completed routes only after the policy has paid for itself out of sample.
      if (previous_routes_.generation_epoch == e_->generation_epoch() &&
          previous_routes_.layout_epoch == e_->plan_allocator().epoch())
        (void)e_->ingest_router_hits(/*is_decode=*/true, /*mid_decode=*/true);
      else
        pending_rebalance_transfer_ms_.reset();
    }
    previous_routes_ = {};
    std::string dec_err;
    bool dec_oom = false;
    if (!ensure_decode_home(&dec_err, &dec_oom)) return fail(dec_err, false, dec_oom);
  }
  // Rounds in flight (up to in_flight_limit()): the device runs round k + 1 while the host handles round k.
  bool launched = false;
  if (!batched_ && round_ready()) sync_device_stops();
  while (!batched_ && round_ready()) {
    if (!launch(rounds.next(s_->tokens(), in_flight_), every_, false)) return false;
    launched = true;
  }
  if (in_flight_ == 0 && batched_ && launching_) {
    *busy = true;  // waiting for the scheduler to launch its next batched round
    return true;
  }
  if (in_flight_ == 0) return finish_up();
  if (!wait && !device_ready()) {  // the oldest round is still running
    *busy = !launched;
    return true;
  }

  // What the round cost, where the clock tells it (RoundCosts::observe), the device this generation's alone from its
  // launch on: launched behind the round read last (two in flight), the time since that read, its share of the
  // reply's time with the host's part; launched with none in flight (one in flight: a lookup round, every round while
  // lookup drafts, and a layout with a dense ring's rounds before the reply's first output), the time from its launch.
  // Not the first round read since the rounds began or the device was shared (read_ms_ 0): what ran before may still
  // have been on the device; nor where another generation of the engine's began or ended since its launch, or runs now
  // (sessions generating at once through the C API).
  const double launched_at = launch_ms_[0];
  const bool behind = read_ms_ > 0 && launched_at < read_ms_;
  const bool idle = read_ms_ > 0 && launch_idle_[0] && launched_at < kUntimed;
  const bool timed = alone_ && !batched_ && (behind || idle);
  const uint64_t epoch_at_launch = launch_epoch_[0];
  flyx_round_result r{};
  if (const int rc = api_->read(s_->seq(), &r); rc != 0)
    return fail(std::string("read: ") + api_->last_error(), true, is_oom_rc(rc));
  flyx_token_logprob lps[FLYX_MAX_WIDE_ROWS]{};
  if (!read_round_logprobs(r, lps)) return false;
  const double read_at = os::now_ms();
  const bool again = again_;
  again_ = false;
  const RoundChoice was = launched_[0];
  const int ran_at = launch_at_[0];
  std::copy(launched_ + 1, launched_ + in_flight_, launched_);
  std::copy(launch_ms_ + 1, launch_ms_ + in_flight_, launch_ms_);
  std::copy(launch_at_ + 1, launch_at_ + in_flight_, launch_at_);
  std::copy(launch_idle_ + 1, launch_idle_ + in_flight_, launch_idle_);
  std::copy(launch_epoch_ + 1, launch_epoch_ + in_flight_, launch_epoch_);
  const bool unshared = e_->generations() == 1 && e_->generation_epoch() == epoch_at_launch;
  --in_flight_;
  const long ran = was.lookup ? long(was.index) : ran_as(was, r);
  // The clock's time for the round (0: it tells none): the fixed rounds' costs learn it, and the chooser holds a
  // drafter's adaptive rounds to plain decoding by it (RoundChooser::result).
  const double took = timed && unshared && r.n_tokens > 0 ? read_at - (behind ? read_ms_ : launched_at) : 0.0;
  bool costs_learned = false;  // the time taught the engine's costs the plan it ran as (RoundChooser::result)
  if (took > 0 && ran >= 0 && was.measures_fixed_cost(e_->model(), r.n_drafts))
    if (RoundCosts* costs = was.lookup ? e_->lookup_costs() : e_->round_costs()) {
      costs->observe(size_t(ran), ran_at, took);
      costs_learned = true;
    }
  const double previous_read_ms = trace_read_ms_ > 0 ? trace_read_ms_ : decoding_ms_;
  read_ms_ = read_at;
  trace_read_ms_ = read_at;
  if (r.n_tokens > 0) {
    s_->record(r, was.lookup ? -1 : static_cast<int>(was.index));
    flyx_usage& u = result_.usage;
    ++u.rounds;
    u.accepted_drafts += r.n_accepted;
    const int drafted = was.adaptive ? std::max(0, r.n_drafts) : was.width;  // an adaptive round's: its checkpoint
    u.drafted += drafted;
    const int obs_rows = 1 + std::max(0, drafted);
    if (unified_active_ && took > 0.0) {
      unified_record_decode_metrics(obs_rows, ran_at, took);
    }
    if (req_.on_round) req_.on_round(drafted, r.n_accepted);
    if (req_.on_round_detail)
      req_.on_round_detail({drafted + 1, drafted, r.n_accepted, r.n_tokens,
                            was.lookup ? -1 : static_cast<int>(was.index), took, read_at - previous_read_ms});
    if (was.lookup) {
      ++result_.lookup_rounds;
      result_.lookup_accepted += r.n_accepted;
      if (decoded_.lookup_rounds.size() <= was.index) decoded_.lookup_rounds.resize(was.index + 1, 0.0);
      ++decoded_.lookup_rounds[was.index];
      decoded_.lookup_tokens += r.n_tokens;
    } else {
      if (was.drafter >= 0) {
        if (result_.drafter_rounds.size() <= size_t(was.drafter)) result_.drafter_rounds.resize(size_t(was.drafter) + 1);
        ++result_.drafter_rounds[size_t(was.drafter)];
      }
      const size_t choice_idx = ran >= 0 ? size_t(ran) : was.index;
      if (result_.round_choices.size() <= choice_idx) {
        result_.round_choices.resize(choice_idx + 1);
        result_.round_accepted.resize(choice_idx + 1);
      }
      ++result_.round_choices[choice_idx];
      result_.round_accepted[choice_idx] += r.n_accepted;
      if (decoded_.rounds.size() <= choice_idx) decoded_.rounds.resize(choice_idx + 1, 0.0);
      ++decoded_.rounds[choice_idx];
      decoded_.round_tokens += r.n_tokens;
    }
  }
  // A tree's trunk (its first drafts that are the drafter's chain: tree_chain_rows) accepted the accepted tokens it
  // starts with.
  int trunk = -1, trunk_accepted = 0;
  if (!was.lookup && e_->round_trunks()[was.index] > 0) {
    trunk = tree_chain_rows(r.parents, r.n_drafts, e_->round_trunks()[was.index]);
    while (trunk_accepted < r.n_accepted && trunk_accepted < trunk &&
           r.drafts[trunk_accepted] == r.tokens[trunk_accepted])
      ++trunk_accepted;
  }
  rounds.result(was, r.n_tokens > 0, r.n_accepted, s_->tokens(), in_flight_, !finish_, trunk_accepted,
                was.adaptive ? r.n_drafts : -1, r.draft_prob, r.draft_margin, took, costs_learned, trunk);
  // What the round's drafts were accepted for teaches its drafter's trees (TreeCalibration): its own tree's edges, or
  // its chain's (each draft its walk's best candidate: a tree's chain).  Not a round its stop or limit ended (its
  // drafts past the stop went untested), nor relaxed acceptance (a draft accepted that is not the target's choice).
  if (r.n_tokens > 0 && !finish_ && !r.stopped && !was.lookup && was.drafter >= 0 && g_.accept_min_p <= 0.f &&
      g_.accept_typical <= 0.f && e_->drafts_trees(was.drafter))
    e_->tree_calibration()->observe(was.drafter, g_.temperature > 0.f, r.drafts, r.parents, r.draft_prob, r.n_drafts,
                                    r.tokens, r.n_accepted);
  if (finish_) return true;  // the reply has ended: the rounds still in flight are read, nothing more is shown
  const int bad = rejected(r, again);
  if (bad >= 0) return choose_again(r, bad, req_.logprobs ? lps : nullptr);
  if (!deliver(r, req_.logprobs ? lps : nullptr) || r.stopped) launching_ = false;
  if (launching_ && next_disk_stage_ && s_->state_pos() >= next_disk_stage_) stage_due_ = true;
  if (unified_active_ && launching_) {
    const int64_t live_pos = std::max<int64_t>(int64_t(s_->state_pos()), int64_t(s_->tokens().size()));
    if (unified_decode_replan_at_ > 0 && live_pos >= unified_decode_replan_at_) {
      unified_replan_due_ = true;
    } else if (!batched_ && !unified_replan_due_ && emitted_ >= unified_next_heat_check_tok_) {
      unified_next_heat_check_tok_ = emitted_ + std::clamp((emitted_ * 2) / 5, 64, 256);
      unified_check_mid_decode_heat_rebalance();
    }
  }
  return true;
}

bool Generation::choose_again(const flyx_round_result& r, int bad, const flyx_token_logprob* lps) {
  // Token `bad` was chosen by the row that read the token before it, at position `at`.
  const int at = r.position - r.n_tokens + bad;
  flyx_round_result head = r;
  head.n_tokens = bad;
  head.stopped = 0;
  const bool more = deliver(head, lps);
  for (int k = 0; k < in_flight_; ++k) {  // the rounds behind it ran on what is now undone
    flyx_round_result behind{};
    if (const int rc = api_->read(s_->seq(), &behind); rc != 0)
      return fail(std::string("read: ") + api_->last_error(), true, is_oom_rc(rc));
    s_->record(behind, launched_[k].lookup ? -1 : static_cast<int>(launched_[k].index));
  }
  in_flight_ = 0;
  if (const int rc = api_->rewind(s_->seq(), at, s_->tokens()[size_t(at)]); rc != 1)
    return fail(std::string("grammar rollback: ") + (api_->last_error() ? api_->last_error() : "outside the window"),
                true, is_oom_rc(rc));
  s_->rolled_back(at);
  // The reply is shorter now: what the penalties count is its tokens up to the one at `at`.
  if (penalized()) {
    if (const int rc = api_->set_reply(s_->seq(), s_->tokens().data() + n_, at + 1 - n_); rc != 0)
      return fail(std::string("set_reply: ") + api_->last_error(), true, is_oom_rc(rc));
  }
  ++(thinking_.allows(r.tokens[bad]) ? result_.grammar_fixes : result_.thinking_fixes);  // which refused it (rejected)
  if (!more || !flyx_room(at, e_->options().max_ctx)) return finish_up();
  if (!launch(s_->rounds().next_drafted(static_cast<int>(s_->tokens().size())), true, true)) return false;
  again_ = true;
  launching_ = true;
  return true;
}

bool Generation::finish_up() {
  if (!finish_) finish_ = FLYX_FINISH_LENGTH;
  if (finish_ != FLYX_FINISH_CANCEL) {
    reply_.end();  // the text still held back; it can complete a stop string
    if (!reply_.stop_string().empty()) finish_ = FLYX_FINISH_STOP;
  }
  if (req_.logprobs) {
    const auto& toks = reply_.tokens();
    const auto& lps = reply_.logprobs();
    const size_t pub = std::min({reply_.published(), toks.size(), lps.size()});
    result_.token_logprobs.clear();
    result_.token_logprobs.reserve(pub);
    for (size_t i = 0; i < pub; ++i) result_.token_logprobs.push_back({toks[i], lps[i]});
  }
  result_.stop_string = reply_.stop_string();
  flyx_usage& u = result_.usage;
  u.decode_ms = os::now_ms() - decoding_ms_;
  // The rounds' wall time where this generation decoded them alone (no other began or ended meanwhile) in the layout it
  // began them in: what they took there, all of them, the clock's untimed rounds too.
  if (decode_alone_ && u.rounds > 0 && e_->generation_epoch() == decode_generation_epoch_ &&
      e_->round_prices_epoch() == decode_prices_epoch_)
    decoded_.ms = u.decode_ms;
  u.new_tokens = emitted_;
  u.finish_reason = finish_;
  if (unified_active_ && result_.usage.rounds > 0) {
    e_->ingest_router_hits(/*is_decode=*/true);
  }
  if (unified_active_) {
    std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());
    unified_loop_.reply_ended();
  }
  e_->host_keep().first_request_done(s_->snapshot_store_reserved());
  s_->publish(req_.prompt, reply_.tokens(), reply_.published(), result_.stop_token,
              req_.media_spans.empty() ? nullptr : &req_.media_spans,
              req_.rendered_text.empty() ? nullptr : &req_.rendered_text,
              req_.rendered_images.empty() ? nullptr : &req_.rendered_images, &req_.prompt_encoding);
  restore_forced_width();
  phase_ = Phase::kDone;
  return false;
}

plan::WorkBatch Generation::unified_work_batch(int rows, int64_t pos_begin, bool is_decode_round) const {
  // The bound geometry is the loop's (sync_session never replaces it), so the gate is the binding's own; the capacity
  // is the session's actual layout, read from the session (no backend ask).
  return unified_session_work_batch(
      e_->make_unified_work_batch(rows, pos_begin, is_decode_round, s_->plan_session_id()),
      unified_loop_.bound_model().session.kv_geometry.get(), s_->capacity());
}

interfaces::SessionBinding unified_session_binding(Engine& e, const Session& s, int pos_begin) {
  interfaces::SessionBinding sb;
  sb.session_id = s.plan_session_id();
  sb.pos_begin = pos_begin;
  sb.kv_format = e.options().kv_format();
  sb.kv_draft = e.uses_kv_indexer();
  sb.speculation = e.has_drafter();
  sb.expert_group_size = e.default_expert_group_size();
  // The geometry the session's sequence was made with, frozen there (null: the static sizing); never asked again
  // here.  Bound only on the unified manifest load, whose manifests are sized from it: any other load keeps the
  // static sizing (its sessions carry no geometry), even where the unified loop runs on it.
  sb.kv_geometry = e.unified_manifest_load() ? s.kv_geometry() : nullptr;
  // A bound geometry sizes every manifest from the session's own layout, so the binding asks for that layout's
  // capacity (Session::capacity()), not the engine's; no geometry keeps the engine's (the static sizing).
  sb.context_cap = unified_session_context_cap(sb.kv_geometry.get(), s.capacity(), e.options().max_ctx);
  return sb;
}

void Generation::unified_bind_session(int pos_begin) {
  unified_loop_.bind(e_->make_unified_loop_context(s_->plan_session_id(), n_),
                     unified_session_binding(*e_, *s_, pos_begin));
  unified_active_ = true;
  unified_prefill_pass_shape_ = {};
  prefill_schedule_.clear();
  unified_prefill_timing_pending_ = false;
  unified_prefill_predicted_pos_ = -1;
  unified_prefill_predicted_rows_ = 0;
  unified_prefill_host_read_bytes_ = 0.0;
  unified_decode_replan_at_ = -1;
  unified_decode_bucket_pos_ = 0;
  unified_replan_due_ = false;
  unified_prefill_on_bound_ = false;
  previous_routes_ = {};
  pending_rebalance_transfer_ms_.reset();
}

bool Generation::ensure_batch_decode_home(std::string* err, bool* oom) {
  if (oom) *oom = false;
  if (!unified_active_) return true;
  std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());
  const int64_t live_pos =
      std::max<int64_t>({int64_t(pos_), int64_t(s_->state_pos()), int64_t(s_->tokens().size()), 1});
  if (unified_decode_bucket_pos_ > 0 && !unified_replan_due_ && !pending_rebalance_transfer_ms_ &&
      unified_decode_replan_at_ > 0 && live_pos < unified_decode_replan_at_ &&
      e_->plan_allocator().active_phase() == 1 &&
      e_->plan_allocator().has_active_decode_session(s_->plan_session_id())) {
    if (const auto prep = unified_loop_.try_steady_decode_launch(
            unified_work_batch(1, unified_decode_bucket_pos_, true));
        prep && prep->ok && prep->already_active) {
      e_->note_resource_phase(prep->phase);
      return true;
    }
  }
  return ensure_decode_home(err, oom);
}

bool Generation::ensure_decode_home(std::string* err, bool* oom) {
  if (oom) *oom = false;
  if (!unified_active_) return true;  // no resource plans to publish: rounds run under the load's plan
  std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());
  const int64_t live_pos =
      std::max<int64_t>({int64_t(pos_), int64_t(s_->state_pos()), int64_t(s_->tokens().size()), 1});
  // Alone on the engine, the session may move to another decode layout (Engine::weigh_decode_layouts: the one for the
  // sessions decoding together, the drafters' weights' other one); the work below is then solved for it, never taken
  // from the bound layout's, which the bound launch knows by its rounds' width alone.
  const bool moved =
      e_->generations() <= 1 &&
      e_->weigh_decode_layouts([&] { return unified_loop_.plan_request(unified_work_batch(1, live_pos, true)); },
                               std::max(0, max_new_ - emitted_));
  const plan::WorkBatch dec_work = unified_work_batch(1, live_pos, true);
  if (std::exchange(unified_prefill_on_bound_, false) && !moved) {
    if (const auto kept = unified_loop_.try_bound_decode_launch(dec_work); kept && kept->ok && kept->already_active) {
      e_->note_resource_phase(kept->phase);
      unified_decode_bucket_pos_ = live_pos;
      unified_decode_replan_at_ = dec_work.decode_replan_at();
      unified_replan_due_ = false;
      return true;
    }
  }
  if (e_->generations() <= 1) e_->release_unified_prefill_plans();
  // A home already active is the allocator's fast path (no publish).
  const exec::PreparedStep prep = unified_loop_.prepare_step(dec_work);
  if (!prep.ok) {
    if (err) *err = prep.error;
    if (oom) *oom = exec::is_backend_oom(prep.failure);
    return false;
  }
  e_->note_resource_phase(prep.allocated.phase);
  unified_decode_bucket_pos_ = live_pos;
  unified_decode_replan_at_ = dec_work.decode_replan_at();
  unified_replan_due_ = false;
  if (pending_rebalance_transfer_ms_) {
    unified_loop_.observe_rebalance(*pending_rebalance_transfer_ms_, prep);
    pending_rebalance_transfer_ms_.reset();
  }
  if (!prep.allocated.already_active) {
    // A real layout publish (e.g. mid-decode expert rebalance) stalled the stream and invalidated CUDA graphs; never
    // bill the next round across it, and drop stale pre-rebalance observations so every width re-measures cleanly,
    // each keeping the context growth its rounds measured (RoundCosts::layout_changed): a tree read slow at a long
    // context is not priced at its short-context load again.
    read_ms_ = 0;
    if (e_->generations() <= 1 && result_.usage.rounds > 0) {
      if (RoundCosts* costs = e_->round_costs()) costs->layout_changed();
      if (RoundCosts* lcosts = e_->lookup_costs()) lcosts->layout_changed();
      s_->rounds().clear_stopper_costs();
    }
  }
  if (e_->options().verbose && !prep.allocated.already_active) {
    int min_exp = INT32_MAX, max_exp = 0, dense_gpu = 0, n_layers = 0, cpu_cold_layers = 0;
    for (size_t li = 1; li + 1 < prep.plan.layers.size(); ++li) {
      ++n_layers;
      if (prep.plan.layers[li].dense_on_device) ++dense_gpu;
      if (prep.plan.layers[li].cold_on_cpu) ++cpu_cold_layers;
      min_exp = std::min(min_exp, prep.plan.layers[li].resident_experts);
      max_exp = std::max(max_exp, prep.plan.layers[li].resident_experts);
    }
    if (min_exp == INT32_MAX) min_exp = 0;
    const auto& lays = prep.plan.layers;
    log::info("flyx: unified decode layout (pos=%lld, kv=%s, cold=%s): %d/%d dense, embed %s, head %s, "
              "experts/layer %d..%d, held=%.1f MiB (sessions' graph room %.1f MiB of it), plan=%.1f ms, alloc=%.1f ms",
              (long long)live_pos,
              unified_decode_kv_label(prep.plan.kv_indexed,
                                      unified_loop_.bound_model().session.kv_geometry.get()),
              cpu_cold_layers > 0 ? "cpu" : "gpu_host_read", dense_gpu, n_layers,
              lays.size() > 1 && lays.front().dense_on_device ? "GPU" : "host",
              lays.size() > 1 && lays.back().dense_on_device ? "GPU" : "host", min_exp, max_exp,
              double(prep.plan.held_peak_bytes) / double(1ull << 20),
              double(prep.plan.lent_graph_bytes) / double(1ull << 20), prep.plan_ms, prep.allocate_ms);
  }
  return true;
}

void Generation::unified_check_mid_decode_heat_rebalance() {
  if (!unified_active_ || !launching_ || batched_ || unified_replan_due_) return;
  const int64_t remaining_tok = (max_new_ > 0) ? std::max<int64_t>(0, max_new_ - int64_t(emitted_)) : 0;
  if (max_new_ > 0 && remaining_tok < 64) return;
  std::lock_guard<std::recursive_mutex> lock(e_->resource_plan_mu());
  if (unified_loop_.expert_cache_takes_every_miss()) return;  // (no router reads)
  // A layout with every expert on the device has none to bring in: no route counts read (a copy and a wait each layer)
  // and no candidate layout solved (some 20 ms of host time on a 40-layer MoE) between its rounds.
  if (e_->plan_allocator().keeps_every_expert()) return;
  const int total_rounds = result_.usage.rounds;
  const auto prefix = std::exchange(previous_routes_, e_->sample_decode_routes(total_rounds));
  if (prefix.hits.empty() || previous_routes_.hits.empty()) return;
  const double elapsed_rounds = double(total_rounds - prefix.rounds);
  const double tok_per_round = std::max(1.0, double(emitted_) / double(total_rounds));
  const double rem_rounds_cap = (max_new_ > 0) ? (double(remaining_tok) / tok_per_round) : 0.0;
  const int64_t live_pos =
      std::max<int64_t>({int64_t(pos_), int64_t(s_->state_pos()), int64_t(s_->tokens().size()), 1});
  const plan::WorkBatch dec_work = unified_work_batch(1, live_pos, true);
  const plan::RebalanceEval ev =
      unified_loop_.evaluate_mid_decode_rebalance(dec_work, prefix, previous_routes_, rem_rounds_cap);
  if (ev.worth_swapping) {
    unified_replan_due_ = true;
    pending_rebalance_transfer_ms_ = ev.transfer_ms;
  } else {
    previous_routes_.validated_ms = ev.validated_ms;
  }
  if (e_->options().verbose && ev.added_experts >= 8) {
    log::info("flyx: ski-rental mid-decode %s at tok=%d (round=%d, +%d/-%d experts, %.1f MiB, "
              "hit %.2f%%->%.2f%%, save=%.2f ms/round vs swap=%.1f ms, elapsed=%.0f r, rem<=%.0f r, validated=%.1f ms)",
              ev.worth_swapping ? "rebalance triggered" : "check skipped", emitted_, total_rounds,
              ev.added_experts, ev.evicted_experts, double(ev.added_bytes) / double(1ull << 20),
              100.0 * ev.cur_hit_rate, 100.0 * ev.new_hit_rate, ev.saving_per_round_ms,
              ev.swap_cost_ms, elapsed_rounds, rem_rounds_cap, ev.validated_ms);
  }
}

plan::PrefillPassInputs Generation::prefill_pass_inputs() const {
  plan::PrefillPassInputs in;
  in.begin = pos_;
  in.end = n_;
  in.align = e_->prefill_align();
  in.explicit_chunk = explicit_chunk();
  in.base_chunk = e_->prefill_base();
  in.prefill_snapshot = api_->prefill_snapshot != nullptr;
  // K/V by position alone: a state behind the pass's end is still there after it, unless the decode positions of the
  // prompt moved off its tokens' (prefill_snapshot names one with the offset at the pass's end).
  in.keeps_any = in.prefill_snapshot && in.align == 1 && req_.rope_delta == 0;
  in.fresh = fresh_;
  // admit() keeps the last kMaxCuts cuts, ascending: one more is refused by the split, never dropped here.
  for (const int at : ckpts_.cuts)
    if (at > pos_ && !in.add_cut(at)) in.cut_count = plan::PrefillPassInputs::kMaxCuts + 1;
  return in;
}

exec::PreparedStep Generation::preview_prefill(Engine& engine, int rows, exec::PrefillPreview& preview) {
  exec::PreparedStep rejected;
  rejected.failure = exec::PrepareFailure::rejected;
  if (rows <= 0 || rows > engine.options().max_ctx) {
    rejected.error = "prefill rows outside the loaded context";
    return rejected;
  }
  if (!engine.unified_loop_available()) {
    rejected.error = "solve-plan requires the unified execution loop";
    return rejected;
  }
  Session session(&engine);
  if (!session.init(&rejected.error)) return rejected;
  GenerateRequest request;
  Generation gen(&session, request, {});
  gen.n_ = rows;
  gen.fresh_ = gen.fresh_passes();
  std::lock_guard<std::recursive_mutex> lock(engine.resource_plan_mu());
  gen.unified_bind_session(0);
  return gen.plan_remaining_prefill(&preview);
}

plan::PrefillPassLimitsReader Generation::pass_limits_reader() {
  // The same limits filtered the checkpoints (admit).
  return [this] { return plan::PrefillPassLimits{prefill_limits().max_rows, prefill_limits().max_snap_lag}; };
}

exec::PreparedStep Generation::plan_remaining_prefill(exec::PrefillPreview* preview) {
  plan::WorkBatch work = unified_work_batch(std::max(1, n_ - pos_), pos_, false);
  work.prefill_passes = prefill_pass_inputs();
  return unified_loop_.prepare_step(work, pass_limits_reader(), preview);
}

bool Generation::next_prefill_pass(plan::PrefillPass* out, flyx_plan** pass_plan) {
  // Pass 1 has not moved device state yet, so failing it preserves prior idle session state; Pass 2+ already advanced
  // the device sequence, so any failure resets the session to avoid desyncing state_pos_ from device position.
  const bool reset = ran_.has_value();
  plan::PrefillPassSchedule& sched = prefill_schedule_;
  if (!unified_active_) {
    // The load published no resource plan, so there is nothing to solve or publish: passes of the session's own width,
    // split by the rules a solved width is, on the load's plan.
    if (!sched.split) {
      plan::HandPlanShape shape;
      shape.rows = n_ - pos_;
      shape.pass_rows = s_->pass_rows();
      plan::PrefillPassSplit split;
      std::string err;
      if (plan::PrefillPassSplit::make(prefill_pass_inputs(), shape, pass_limits_reader(), &split, &err) !=
          plan::PrefillSplitStatus::ok)
        return fail(err, reset);
      sched.begin(std::move(split));
    }
    *pass_plan = e_->prefill_plan();
    if (!*pass_plan) return fail("prefill refused: no lowered prefill plan handle", reset);
    return sched.next(out) || fail("prefill pass schedule exhausted", reset);
  }

  const exec::PlanAllocator* alloc = unified_loop_.context().allocator;
  auto live_epoch = [alloc] { return alloc ? alloc->epoch() : uint64_t(0); };
  // Records the bound state's epoch and lowers the pass's prefill plan with the shape it was bound with.
  auto adopt = [&](const exec::PreparedExecution& prep) -> bool {
    e_->note_resource_phase(prep.phase);
    sched.epoch = live_epoch();
    unified_prefill_pass_shape_ = prep.shape;
    std::string low_err;
    bool low_oom = false;
    *pass_plan = e_->acquire_unified_prefill_plan(prep.shape, &low_err, &low_oom);
    if (!*pass_plan) {
      return fail(low_err.empty() ? "unified prefill plan lowering failed" : low_err, reset, low_oom);
    }
    return true;
  };

  // At most one recompute a pass, always of the whole remaining prompt from pos_ (its split replaces the later
  // passes; one pass is never re-solved alone under the old split): for a solve another session's publish made stale
  // (allocator epoch), or a pass the allocator refused before touching the backend (rejected, e.g. a projection over
  // the pass's live budget).  A failed set_resource_plan leaves the residency unknown and is never retried.
  bool recomputed = false;
  if (sched.split && !sched.serves(pos_, live_epoch())) {
    sched.clear();
    recomputed = true;
  }
  if (!sched.split && unified_bound_prefill_pass(out, pass_plan)) return true;
  if (failed_) return false;
  for (;;) {
    if (sched.split) {
      if (!sched.next(out)) return fail("unified prefill pass schedule exhausted", reset);
      const double t_publish0 = os::now_ms();
      const auto prep = unified_loop_.prepare_prefill_pass(unified_work_batch(out->rows, pos_, false),
                                                           unified_prefill_plan_, *out, *sched.split);
      if (prep.ok) {
        if (!adopt(prep)) return false;
        // A later pass that published its own bind: its host time, the lowering of its plan included, is what the GPU
        // waited for.  Not one riding a bind it already has, nor one bound on its prompt's shared manifest, which maps
        // the K/V of the passes after it as well (not the granules its plan priced for it).
        const std::vector<uint64_t>& granules = unified_prefill_plan_.pass_publish_granules;
        const bool own_publish = !prep.already_active && !prep.shared_bind;
        unified_prefill_publish_ms_ = own_publish ? std::max(0.0, os::now_ms() - t_publish0) : 0.0;
        unified_prefill_publish_granules_ = size_t(out->index) < granules.size() ? granules[size_t(out->index)] : 0;
        return true;
      }
      if (prep.failure != exec::PrepareFailure::rejected || recomputed)
        return fail(prep.error, reset, exec::is_backend_oom(prep.failure));
      recomputed = true;
      sched.clear();
      continue;
    }

    // Plan once across the whole remaining prompt (e.g. 32K or 128K) so multi-pass chunked prefill never
    // ping-pongs back to decode layout between chunks.  The solve binds its real first pass (prefill_passes.h), checked with
    // the whole cover first: a first pass narrower than the plan's (a cut, the backend's limit or --prefill-chunk)
    // is bound alone, never the plan's width first and the pass's again.
    const int remaining = std::max(1, n_ - pos_);
    // Verbose only, and only this generation's first prefill solve (unified_prefill_plan_ still unset): the planner's
    // home-cache counters around the call, so the log below can say whether the decode layout seeded at load was hit. This
    // runs in the caller's resource_plan_mu_ critical section, as every solve does, so the plain counters cannot
    // move under the reads and no other solve interleaves the delta; nothing is read on any other step.
    const plan::UnifiedPlanner* const home_planner =
        (e_->options().verbose && !unified_prefill_plan_.ok) ? unified_loop_.context().planner : nullptr;
    const uint64_t home_hits_before = home_planner ? home_planner->decode_layout_cache_hits() : 0;
    const uint64_t home_misses_before = home_planner ? home_planner->decode_layout_cache_misses() : 0;
    auto prep = plan_remaining_prefill();
    result_.plan_ms += prep.plan_ms;
    if (!prep.ok) {
      // Re-solve once before failing when a narrowed first pass, a live-budget drift between plan() and prepare(),
      // or a backend device/host OOM (after backend emergency reclaim updated live host tiers) refused the bind.
      const bool narrowed = prep.passes && prep.passes->first().narrowed;
      const bool budget_drift = prep.plan.ok && !prep.allocated.ok && prep.allocated.budget_checked;
      const bool oom_reclaimed = prep.plan.ok && !prep.allocated.ok && exec::is_backend_oom(prep.failure);
      if (recomputed ||
          (prep.failure == exec::PrepareFailure::rejected && !narrowed && !budget_drift) ||
          (prep.failure != exec::PrepareFailure::rejected && !oom_reclaimed))
        return fail(prep.error, reset, exec::is_backend_oom(prep.failure));
      recomputed = true;
      continue;
    }
    if (!prep.passes) return fail("unified prefill: the solve came back without its passes", reset);
    if (e_->options().verbose) {
      const auto& sh = prep.plan.shape;
      const std::string home_tail =
          home_planner ? (" | decode_cache_hit=" + std::to_string(home_planner->decode_layout_cache_hits() - home_hits_before) +
                          " decode_cache_miss=" +
                          std::to_string(home_planner->decode_layout_cache_misses() - home_misses_before) + " wide_hit=" +
                          std::to_string(prep.plan.cache_hit ? 1 : 0))
                       : std::string{};
      log::info("flyx: unified plan (rows=%d, pos=%lld): pass_rows=%d order=%s sub_rows=%d cache_hit=%d | "
                "plan=%.1f ms alloc=%.1f ms | est move_in=%.1f exec=%.1f move_to_decode=%.1f ms | held=%.1f MiB | "
                "passes=%d width=%d first=%d | walk_pull=%d walk_stage=%d solver_walks=%zu "
                "probe_pull=%d probe_stage=%d probe_walks=%zu probe_truncated=%d probe_won_in_solver=%d%s",
                remaining, (long long)pos_, prep.passes->planned_pass(),
                sh.order == interfaces::ManifestOrder::layer_by_layer ? "lbl" : "pbp", sh.sub_rows,
                prep.plan.cache_hit ? 1 : 0, prep.plan_ms, prep.allocate_ms, prep.plan.move_in_ms, prep.plan.exec_ms,
                prep.plan.move_to_decode_ms, double(prep.plan.held_peak_bytes) / double(1ull << 20),
                prep.passes->passes(), prep.passes->width(), prep.passes->first().rows,
                prep.plan.walk_plan.pull_ahead, prep.plan.walk_plan.stage_ahead,
                prep.plan.prefill_solver_walks_evaluated, prep.plan.prefill_depth_probe_pull,
                prep.plan.prefill_depth_probe_stage, prep.plan.prefill_depth_probe_walks,
                prep.plan.prefill_depth_probe_truncated ? 1 : 0, prep.plan.prefill_depth_probe_won ? 1 : 0,
                home_tail.c_str());
    }
    // A one-pass solve prices exactly the pass it binds: its walk's in-place reads are that pass's when it is timed.
    const bool one_pass = prep.passes->passes() == 1 && !prep.passes->first().narrowed;
    unified_prefill_predicted_pos_ = one_pass ? int64_t(pos_) : -1;
    unified_prefill_predicted_rows_ = one_pass ? prep.passes->first().rows : 0;
    unified_prefill_host_read_bytes_ =
        one_pass ? plan::mapped_equivalent_host_read_bytes(*prep.plan.manifest, prep.plan.walk_result,
                                                           *unified_loop_.context().speeds)
                 : 0.0;
    unified_prefill_publish_ms_ = 0.0;  // a solve's first pass: its bind is the plan's allocation
    unified_prefill_publish_granules_ = 0;
    unified_prefill_plan_ = std::move(prep.plan);
    sched.begin(*prep.passes);
    if (!sched.next(out)) return fail("unified prefill pass schedule exhausted", reset);
    return adopt(prep.allocated);
  }
}

void Generation::compile_next_pass_ahead() {
  const plan::PrefillPassSchedule& sched = prefill_schedule_;
  plan::PrefillPassCursor at = sched.cursor;
  plan::PrefillPass next;
  if (!sched.split || !sched.split->next(&at, &next)) return;
  unified_loop_.compile_prefill_pass_ahead(unified_work_batch(next.rows, next.pos, false), unified_prefill_plan_, next,
                                           *sched.split);
}

void Generation::end_prefill_timing() {
  if (!std::exchange(unified_prefill_timing_pending_, false)) return;
  unified_record_prefill_metrics(unified_prefill_pass_rows_, unified_prefill_pass_pos_,
                                 std::max(0.0, os::now_ms() - unified_prefill_pass_t0_));
}

bool Generation::unified_bound_prefill_pass(plan::PrefillPass* out, flyx_plan** pass_plan) {
  const int64_t rows = int64_t(n_) - pos_;
  // The planner (which snapshots the runtime's state) is asked only where the session's decode layout is bound and the
  // sequence keeps room for the pass (flyx_seq_limits::bound_rows; none at EngineOptions::bound_pass_rows 0), and the
  // rest of the prompt is one pass of the split its own layout would take.  A pass wider than the load's own runs the
  // bound plan, in the row buffers the sequence keeps for it.
  const plan::WorkBatch work = unified_work_batch(int(rows), pos_, false);
  if (rows <= 0 || !unified_loop_.decode_layout_published(work)) return false;
  const flyx_seq_limits& lim = prefill_limits();
  const bool wide = rows > e_->prefill_chunk();
  if (rows > lim.bound_rows || (wide && !e_->bound_prefill_plan())) return false;
  plan::HandPlanShape shape;
  shape.rows = shape.pass_rows = int(rows);
  shape.order = interfaces::ManifestOrder::pass_by_pass;
  // The rest of the prompt as one pass, cut by the rules every pass is (its checkpoints, the session's limits, an
  // explicit prefill_chunk, a fresh prefill's passes): where they cut it, it is solved as any prompt.
  plan::PrefillPassSplit split;
  std::string split_err;
  if (plan::PrefillPassSplit::make(prefill_pass_inputs(), shape, pass_limits_reader(), &split, &split_err) !=
          plan::PrefillSplitStatus::ok ||
      split.passes() != 1)
    return false;
  // The plan its rows run on, before the session joins the layout: one refused fails the request, as any pass's does.
  std::string low_err;
  bool low_oom = false;
  flyx_plan* const handle =
      wide ? e_->bound_prefill_plan() : e_->acquire_unified_prefill_plan(shape, &low_err, &low_oom);
  if (!handle)
    return fail(low_err.empty() ? "unified prefill plan lowering failed" : low_err, ran_.has_value(), low_oom);
  // A session the layout was not walked for joins it as the decode home of the round after the prompt.
  const plan::WorkBatch first_round = unified_work_batch(1, std::max<int64_t>(n_, 1), true);
  if (!unified_loop_.prompt_on_bound_decode(work, &first_round)) return false;
  plan::PrefillPassSchedule& sched = prefill_schedule_;
  sched.begin(std::move(split));
  const exec::PlanAllocator* alloc = unified_loop_.context().allocator;
  sched.epoch = alloc ? alloc->epoch() : uint64_t(0);
  sched.next(out);  // its one pass
  unified_prefill_pass_shape_ = shape;
  // No solve priced it: no sample (the bound layout's in-place reads are in its kernels).
  unified_prefill_predicted_pos_ = -1;
  unified_prefill_predicted_rows_ = 0;
  unified_prefill_host_read_bytes_ = 0.0;
  unified_prefill_on_bound_ = true;
  if (e_->options().verbose) {
    // Its pageable expert groups (bound_pass_stage.h): the routed ones staged layer by layer, as priced.
    const plan::BoundPassStagePrice& st = e_->unified_planner().last_bound_pass_stage();
    char staged[256] = "";
    if (st.layers > 0)
      std::snprintf(staged, sizeof(staged),
                    "; pageable experts in %d layers: %.0f of %.0f MiB expected routed, priced %.1f ms against %.1f ms "
                    "for the prompt's own layout",
                    st.layers, st.routed_bytes / 1048576.0, double(st.all_bytes) / 1048576.0, st.routed_ms,
                    st.own_layout_ms);
    const double join_ms = unified_loop_.prompt_join_ms();
    char joined[96] = "nothing solved or published";
    if (join_ms >= 0.0)
      std::snprintf(joined, sizeof(joined),
                    "nothing solved, the session's objects published onto it (%.1f ms)", join_ms);
    log::info("flyx: prompt pass (rows=%lld, pos=%lld) on the bound decode layout: %s%s", (long long)rows,
              (long long)pos_, joined, staged);
  }
  *pass_plan = handle;
  return true;
}

void Generation::unified_record_prefill_metrics(int rows, int64_t pos_begin, double elapsed_ms) {
  if (!unified_active_ || unified_prefill_on_bound_ || rows <= 0 || !(elapsed_ms > 0.0)) return;
  // A sample is this pass's alone: another generation's kernels and copies would run inside its windows (and could
  // replace the backend's last-pass telemetry), so a shared device gives none.  The host clock (elapsed_ms) is never
  // taken for device time: without the backend's separated event windows nothing here is identifiable.
  const flyx_backend_api* api = e_->api();
  if (e_->generations() != 1 || !api || !api->last_pass_telemetry || !e_->bmodel()) return;
  std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());  // as passes and solves hold it
  flyx_pass_telemetry pt{};
  if (api->last_pass_telemetry(e_->bmodel(), &pt) != 0 || pt.valid == 0) return;

  // The kernel width is the slice the pass was lowered with (a layer-major pass's sub-batch); the placement is the
  // solve it ran under.  Mapped reads or CPU cold experts put PCIe/CPU time inside the kernels' window.
  const plan::HandPlanShape& shape =
      unified_prefill_pass_shape_.rows > 0 ? unified_prefill_pass_shape_ : unified_prefill_plan_.shape;
  const int slice = (shape.order == interfaces::ManifestOrder::layer_by_layer && shape.sub_rows > 0)
                        ? std::min(rows, shape.sub_rows)
                        : rows;
  const plan::UnifiedPlan& placed = unified_prefill_plan_;
  bool host_in_kernels = placed.walk_result.host_read_total > 0 || !placed.host_compute_keys.empty();
  for (const interfaces::ObjectLocation loc : placed.object_locations) {
    host_in_kernels = host_in_kernels || loc == interfaces::ObjectLocation::host_read ||
                      loc == interfaces::ObjectLocation::host_compute;
  }

  bool cpu_in_kernels = !placed.host_compute_keys.empty();
  for (const interfaces::ObjectLocation loc : placed.object_locations) {
    cpu_in_kernels = cpu_in_kernels || loc == interfaces::ObjectLocation::host_compute;
  }
  plan::ExecutionMetrics m;
  m.rows = slice;
  m.ctx_pos = pos_begin;
  m.is_decode_round = false;
  m.step_count = pt.steps_executed;
  m.host_in_kernels = host_in_kernels;
  m.cpu_in_kernels = cpu_in_kernels;
  // The one pass a one-pass solve priced: its walk's in-place reads are this pass's own, taken once.
  if (pos_begin == unified_prefill_predicted_pos_ && rows == unified_prefill_predicted_rows_)
    m.host_read_bytes = std::exchange(unified_prefill_host_read_bytes_, 0.0);
  // Every window as the backend separated it; HardwareSpeeds::ingest decides which ran their resource alone.
  m.h2d_bytes = pt.h2d_bytes;
  m.h2d_ms = pt.h2d_ms;
  m.d2h_bytes = pt.d2h_bytes;
  m.d2h_ms = pt.d2h_ms;
  m.stage_bytes = pt.stage_bytes;
  m.stage_ms = pt.stage_ms;  // a sum over stage workers, beside the copies: never stage_exclusive
  m.compute_ms = pt.compute_ms;
  m.compute_events = pt.compute_ms > 0.0;
  m.publish_ms = std::exchange(unified_prefill_publish_ms_, 0.0);
  m.publish_granules = std::exchange(unified_prefill_publish_granules_, 0);
  if (const plan::ExactStepWorkModel* sw = e_->step_work_model(); sw && m.compute_events) {
    const plan::PrefillPassWork w = sw->prefill_pass_work(rows, pos_begin, slice);
    m.total_flops = w.gemm_flops + w.attn_flops;
    m.attn_flops = w.attn_flops;
    m.held_hbm_bytes = w.held_bytes;
    m.tail_rows = w.tail_rows;
    m.tail_flops = w.tail_gemm_flops;
  }
  unified_loop_.observe_step(m);
}

void Generation::unified_record_decode_metrics(int rows, int64_t pos_begin, double elapsed_ms) {
  if (!unified_active_ || rows <= 0 || !(elapsed_ms > 0.0)) return;
  // Sampling is decided first, once per round: the rounds not sampled (>= 99%) pay nothing below.
  if (!unified_loop_.sample_decode_round(elapsed_ms)) return;
  plan::ExecutionMetrics m;
  m.rows = rows;
  m.ctx_pos = pos_begin;
  m.is_decode_round = true;
  m.compute_ms = elapsed_ms;
  // The round's reads by where they happen, from the step work model over the active decode placement: resident,
  // offloaded (weights or K/V read in place from host memory), CPU-cold and multi-row (speculative) rounds alike, for
  // HardwareSpeeds' round regression (which fits only the rates the samples identify).  None where the reads are not
  // the model's to say: a K/V indexer's partial reads or a low-bit K/V copy.
  const plan::ExactStepWorkModel* sw = e_->step_work_model();
  const flyx_seq_size& seq = s_->bytes();
  {
    std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());  // the allocator's state, as solves hold it
    const exec::PlanAllocator* alloc = unified_loop_.context().allocator;
    if (sw && seq.copies == 0 && alloc && alloc->active_phase() == 1 && !alloc->active_kv_indexed() &&
        !alloc->active_layers().empty()) {
      const int64_t kv_device_positions = seq.host_mapped != 0 ? int64_t(std::max(seq.device_positions, 0)) : -1;
      const plan::DecodeRoundReads reads = sw->decode_round_reads(rows, pos_begin, alloc->active_layers(),
                                                                 unified_loop_.context().expert_heat,
                                                                 kv_device_positions);
      m.decode_features = true;
      m.hbm_bytes = reads.hbm_bytes;
      m.host_read_bytes = reads.host_read_bytes;
      m.cpu_cold_bytes = reads.cpu_cold_bytes;
      m.host_in_kernels = reads.host_read_bytes > 0.0 || reads.cpu_cold_bytes > 0.0;
      m.cpu_in_kernels = reads.cpu_cold_bytes > 0.0;
    }
  }
  unified_loop_.push_decode_sample(m);  // the round sample_decode_round granted above, counted once
}

int generate(Session& s, const GenerateRequest& req, const TextSink& sink, GenerateResult* result, std::string* err) {
  Generation g(&s, req, sink);
  while (g.advance(true) != Generation::Progress::kDone) {
  }
  if (result) *result = g.result();
  if (g.failed()) {
    *err = g.error();
    return -1;
  }
  return 0;
}

}  // namespace flyx
