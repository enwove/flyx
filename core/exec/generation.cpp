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
      if (phase_ == Phase::kPrefill) prefill(wait);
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
  if (request.prefill_only) return prompt;
  return prompt + std::min(ctx - prompt, output_limit(engine, request));
}

int request_capacity(const Engine& engine, const GenerateRequest& request) {
  const int ctx = engine.options().max_ctx;
  if (request.prompt.size() >= size_t(ctx)) return ctx;
  // A prewarm reserves the same logical output envelope as its follow-up. Bucket that envelope before
  // adding physical guard rows, so a request right at a tier boundary still gets that tier.
  const int64_t logical = int64_t(request.prompt.size()) + output_limit(engine, request);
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

bool Generation::fail(std::string msg, bool reset) {
  if (unified_active_) e_->clear_active_decode_heat();
  restore_forced_width();
  error_ = std::move(msg);
  failed_ = true;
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
  if (!req_.prefill_only && g_.temperature > 0 && g_.seed == 0)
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
  if (!req_.prefill_only && constrained()) {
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
  int reused = s_->prepare(prompt, &result_.reuse, &err, media, true, fresh_, req_.prefix_reuse,
                           req_.divergence_checkpoints);
  if (reused < 0) return fail(err, true);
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
    return fail(detail && *detail ? detail : "open_request failed", false);
  }
  request_started_ = api_->request_boundary != nullptr;
  int reused = pos_;
  const auto& prompt = req_.prompt;
  const auto* media = req_.media_spans.empty() ? nullptr : &req_.media_spans;
  // Penalties count the reply's tokens, and a reply starts here with none.
  if (!req_.prefill_only && penalized() && api_->set_reply(s_->seq(), nullptr, 0) != 0)
    return fail(std::string("set_reply: ") + api_->last_error(), true);

  // The rest of the prompt goes in passes cut at the checkpoint positions
  // (the last two message boundaries past the reused part); the last pass
  // chooses the first token when a reply is requested. Cuts and pass ends sit on multiples of the
  // backend's prefill alignment, so every pass after the first starts where a
  // fresh prefill would reproduce it bit for bit (numerics.md: K); a
  // checkpoint at a message boundary keeps the boundary before it.
  const int align = e_->prefill_align();
  keep_ = req_.keep_checkpoint >= 0 ? req_.keep_checkpoint / align * align : -1;
  if (keep_ >= 0 && vision::inside_media_span(req_.media_spans, keep_)) keep_ = -1;
  if (reused == n_) {
    bool replay_ok = true;
    // The whole prompt is reused: no pass runs, so nothing below would publish this session's plan before the replayed
    // head, the read, the prompt-end checkpoint and the first round.  The backend's bound plan is whatever the last
    // request published, possibly another session's.  Bind this session and settle its own decode_layout(n_) first:
    // the allocator keys its bound state by the binding's geometry and capacity, so the same session's replay again is
    // its fast path (no publish), and finish_prefill's own ensure_decode_home then is too.
    // (No replay_head: the request falls back to a prefill below, whose passes bind and publish as any other.)
    if ((req_.prefill_only || api_->replay_head) && e_->unified_loop_available()) {
      unified_bind_session(n_);
      std::string home_err;
      if (!ensure_decode_home(&home_err))
        return fail(home_err.empty() ? "the replayed prompt's decode resource plan failed" : home_err, false);
    }
    if (!req_.prefill_only) {
      if (!api_->replay_head) {
        replay_ok = false;
      } else {
        const int rc = api_->replay_head(e_->prefill_plan(), s_->seq(), &g_);
        if (rc < 0) {
          const char* detail = api_->last_error();
          return fail(std::string("replay_head: ") + (detail && *detail ? detail : "failed"), true);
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
      end_keep_ = keep_ == n_;
      replayed_first_ = true;
      pos_ = n_;
      if (e_->options().lookup && !e_->lookup_widths().empty() && !req_.prefill_only &&
          !(req_.grammar && req_.grammar_reference) && e_->options().cycle.empty())
        s_->rounds().warm_lookup(s_->tokens());
      phase_ = Phase::kFinishPrefill;
      return true;
    }
    std::string err;
    reused = s_->prepare(prompt, &result_.reuse, &err, media, /*allow_replay=*/false, fresh_, req_.prefix_reuse,
                         /*allow_divergence=*/false);
    if (reused < 0) return fail(err, true);
    if (!encode_held(reused)) return false;
    if (!req_.prefill_only && penalized() && api_->set_reply(s_->seq(), nullptr, 0) != 0)
      return fail(std::string("set_reply: ") + api_->last_error(), true);
  }
  s_->set_prompt_boundaries(req_.checkpoints, req_.system_end);
  result_.usage.prompt_tokens = n_;
  result_.usage.reused_tokens = reused;
  if (e_->unified_loop_available()) unified_bind_session(reused);
  if (req_.on_prefill) req_.on_prefill(reused, n_);
  // A boundary at the prompt's very end: a template that opens the reply with nothing of its own (Inkling-2's), so
  // that the conversation ends where the prompt does.  No pass is cut there; prefill() keeps the last pass's start.
  ends_at_boundary_ = std::find(req_.checkpoints.begin(), req_.checkpoints.end(), n_) != req_.checkpoints.end();
  cuts_ = message_cuts(reused);
  // Inject dynamic checkpoint cuts at the last occurrence of any learned mid-prompt divergence signature,
  // preserving alignment, checkpoint_floor, media-span boundaries, round-tail semantics, and Class K long-pass
  // invariants.  When a fresh prefill on align == 1 already ends in a <= FLYX_MAX_ROWS round tail, skip dynamic
  // cuts so the trailing pass keeps its round-kernel bits and Session::round_tail contract.
  const bool fresh_round_tail = align == 1 && fresh_.last >= 0 && n_ - fresh_.last <= FLYX_MAX_ROWS;
  if (!fresh_round_tail && req_.prefix_reuse && req_.divergence_checkpoints &&
      !s_->divergence_signatures().empty()) {
    const auto matches = s_->divergence_signatures().find_last_matches(prompt, reused, n_);
    if (!matches.empty()) {
      const int base = e_->prefill_base();
      const int floor = !s_->disk_cache() ? prefill_limits().checkpoint_floor : 0;
      const size_t room = size_t(plan::PrefillPassInputs::kMaxCuts) > cuts_.size()
                              ? size_t(plan::PrefillPassInputs::kMaxCuts) - cuts_.size()
                              : 0;
      std::vector<int> candidates;
      candidates.reserve(matches.size());
      for (int raw : matches) {
        int at = raw;
        if (base > FLYX_MAX_ROWS && n_ - at <= FLYX_MAX_ROWS) at = n_ - FLYX_MAX_ROWS - 1;
        at = at / align * align;
        if (at <= reused || at >= n_ || at < floor) continue;
        if (vision::inside_media_span(req_.media_spans, at)) continue;
        if (std::find(cuts_.begin(), cuts_.end(), at) != cuts_.end()) continue;
        if (align <= FLYX_MAX_ROWS && base > FLYX_MAX_ROWS) {
          int prev_b = reused, next_b = n_;
          for (int c : cuts_) {
            if (c < at && c > prev_b) prev_b = c;
            if (c > at && c < next_b) next_b = c;
          }
          if (at - prev_b > base) {
            const int rem = (at - prev_b) % base;
            if (rem > 0 && rem <= FLYX_MAX_ROWS) {
              const int snapped = (at - rem) / align * align;
              if (snapped > prev_b && snapped >= floor && !vision::inside_media_span(req_.media_spans, snapped))
                at = snapped;
            }
          }
          if (at - prev_b <= FLYX_MAX_ROWS || next_b - at <= FLYX_MAX_ROWS) continue;
          if (next_b < n_ && next_b - at > base) {
            const int after_rem = (next_b - at) % base;
            if (after_rem > 0 && after_rem <= FLYX_MAX_ROWS) continue;
          }
          if (std::find(cuts_.begin(), cuts_.end(), at) != cuts_.end()) continue;
        }
        candidates.push_back(at);
      }
      std::sort(candidates.begin(), candidates.end());
      candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
      if (align <= FLYX_MAX_ROWS && base > FLYX_MAX_ROWS && candidates.size() > 1) {
        std::vector<int> spaced;
        for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
          if (spaced.empty()) {
            spaced.push_back(*it);
            continue;
          }
          const int gap = spaced.back() - *it;
          const int rem = gap > base ? gap % base : 0;
          if (gap > FLYX_MAX_ROWS && !(rem > 0 && rem <= FLYX_MAX_ROWS)) spaced.push_back(*it);
        }
        std::reverse(spaced.begin(), spaced.end());
        candidates = std::move(spaced);
      }
      if (candidates.size() > room)
        candidates.erase(candidates.begin(), candidates.end() - static_cast<std::ptrdiff_t>(room));
      dynamic_cuts_ = std::move(candidates);
      if (!dynamic_cuts_.empty()) {
        cuts_.insert(cuts_.end(), dynamic_cuts_.begin(), dynamic_cuts_.end());
        std::sort(cuts_.begin(), cuts_.end());
        cuts_.erase(std::unique(cuts_.begin(), cuts_.end()), cuts_.end());
      }
    }
  }
  // Only aligned passes can remove a cut without changing the recurrence. A local checkpoint whose
  // backing expires within this prompt cannot serve the next request. A shared or disk snapshot can.
  if (align > 1 && !cuts_.empty() && !s_->disk_cache()) {
    const int floor = prefill_limits().checkpoint_floor;
    std::erase_if(cuts_, [&](int at) {
      return at < floor && at != keep_ && at > req_.share_system_prefix;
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

std::vector<int> Generation::message_cuts(int from) const {
  const int align = e_->prefill_align();
  std::vector<int> cuts;
  for (int32_t at : req_.checkpoints) {
    at = at / align * align;
    if (at > from && at < n_ && !vision::inside_media_span(req_.media_spans, at)) cuts.push_back(at);
  }
  std::sort(cuts.begin(), cuts.end());
  cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
  if (cuts.size() > 2) cuts.erase(cuts.begin(), cuts.end() - 2);
  return cuts;
}

FreshPasses Generation::fresh_passes() const {
  FreshPasses fresh;
  const std::vector<int> cuts = message_cuts(0);
  if (!cuts.empty()) fresh.cut = cuts.back();  // a fresh request's last cut: its passes restart there (prefill())
  // On the load's own grid (prefill_base): passes joined wider keep its last pass of a round's rows or fewer, so a
  // fresh prefill ends in a long pass, or not, as at the load's size (a 2,049-token prompt in passes of 1,024 joined to
  // 4,096: a pass of 2,048 rows and the last row's round; on the joined grid it was one pass of 2,049).
  const int chunk = e_->prefill_base();
  if (e_->prefill_align() != 1 || chunk <= FLYX_MAX_ROWS) return fresh;
  const int lag = api_->prefill_snapshot ? e_->pass_limits(*s_, n_).max_snap_lag : 0;
  if (lag <= 0) {
    fresh.last = fresh.cut + (n_ - 1 - fresh.cut) / chunk * chunk;
    return fresh;
  }
  // The backend keeps the state at a cut inside a pass: the passes restart at none, and every pass of a prompt longer
  // than a round's rows is longer than those too where the chunk lets them be (end_prefill_pass), so that a prompt that
  // goes back to any position (Session::rewind_target) gives a fresh one's bits.
  fresh.cut = 0;
  fresh.last = Session::first_long_pass(n_, chunk) > 0 ? n_ - FLYX_MAX_ROWS - 1 : (n_ - 1) / chunk * chunk;
  return fresh;
}

bool Generation::prefill(bool wait) {
  const auto& prompt = req_.prompt;
  const auto* media = req_.media_spans.empty() ? nullptr : &req_.media_spans;
  const int align = e_->prefill_align();
  if (cancelled()) {  // between passes: only expose live state if it does not split a MediaSpan
    if (vision::inside_media_span(req_.media_spans, pos_)) {
      s_->reset_after_error();
    } else {
      s_->advanced(prompt, pos_, media);
      if (align == 1) checkpoint_crossed();
      if (checkpoint_due_)
        s_->take_checkpoint(prompt, pos_, due_keep_, Session::Anchor::None, false, media, due_kind_);
    }
    result_.usage.prefill_ms = os::now_ms() - started_ms_;
    result_.usage.finish_reason = FLYX_FINISH_CANCEL;
    phase_ = Phase::kDone;
    return false;
  }
  while (cut_ < cuts_.size() && cuts_[cut_] <= pos_) ++cut_;
  int end = 0;
  plan::PrefillCuts crossed;
  const bool use_unified_prefill = unified_active_;
  if (api_->prefetch_inputs && s_->seq() && pos_ < n_) {
    // Beat 2 of input preparation (core/exec/input_prep.h): the coming passes' token-table rows (PLE n-gram rows,
    // embedding rows) read ahead before resource_lock, UnifiedPlanner::plan() and enter_prefill, so that the backend's
    // reads of what it keeps off the device overlap the planning, the publish and the passes before them.  A prompt
    // with images too: its placeholder tokens are the tokens prefill_ex gives the pass.
    input_prep::PassWindow w;
    w.pos = pos_;
    w.n = n_;
    w.align = align;
    w.explicit_chunk = req_.prefill_chunk_override > 0 ? req_.prefill_chunk_override : e_->options().prefill_chunk;
    w.unified = use_unified_prefill;
    if (!use_unified_prefill) w.active_chunk = e_->active_prefill_chunk(*s_);
    if (use_unified_prefill && unified_prefill_schedule_.split && unified_prefill_schedule_.cursor.pos == pos_) {
      plan::PrefillPassCursor cur = unified_prefill_schedule_.cursor;
      plan::PrefillPass planned_next;
      if (unified_prefill_schedule_.split->next(&cur, &planned_next) && planned_next.rows > 0)
        w.planned_next_rows = planned_next.rows;
    }
    w.cuts = cuts_;
    w.cut = cut_;
    input_prep::prefetch_prompt_tables(api_, e_->bmodel(), s_->seq(), prompt, pos_, input_prep::lookahead_rows(w));
  }
  flyx_plan* unified_handle = nullptr;
  std::unique_lock<std::recursive_mutex> resource_lock(e_->resource_plan_mu(), std::defer_lock);
  if (use_unified_prefill) {
    resource_lock.lock();
    if (unified_prefill_timing_pending_ && unified_prefill_pass_rows_ > 0) {
      unified_record_prefill_metrics(unified_prefill_pass_rows_, unified_prefill_pass_pos_,
                                     std::max(0.0, os::now_ms() - unified_prefill_pass_t0_));
      unified_prefill_timing_pending_ = false;
    }
    if (!unified_prepare_prefill_pass(align, &end, &crossed, &unified_handle)) return false;
  } else {
    end = e_->active_prefill_end(*s_, pos_, n_, cut_ < cuts_.size() ? cuts_[cut_] : n_);
    // A cut the pass crosses needs no pass of its own where the backend keeps the state there (checkpoint() gives it,
    // the bits a pass ending there gives): ending the pass there would take another, which reads every weight again.
    plan::PrefillPassInputs in = prefill_pass_inputs(align);
    int64_t to = end;
    while (plan::end_prefill_pass(in, pos_, e_->active_prefill_chunk(*s_), &to, &crossed) ==
           plan::PrefillSplitStatus::needs_limits)
      in.limits = plan::PrefillPassLimits{prefill_limits().max_rows, prefill_limits().max_snap_lag};
    end = static_cast<int>(to);
  }
  // Inspect, but never split, the passes chosen above. A checkpoint just before the client's boundary is
  // usable even when the following message changes; inserting a short pass here could change the math.
  Session::Anchor anchor = Session::Anchor::None;
  // Where a checkpoint taken now is: with an alignment above 1, at the cut the pass before crossed.
  const int kept_at = align > 1 && crossed_.count > 0 ? int(crossed_.at[0]) : -1;
  const int ckpt_at = kept_at >= 0 ? kept_at : pos_;
  if (pos_ > result_.usage.reused_tokens) {
    const auto mark = std::lower_bound(req_.cache_prefixes.begin(), req_.cache_prefixes.end(), ckpt_at);
    if (ckpt_at <= req_.system_end && req_.system_end < end) anchor = Session::Anchor::System;
    else if ((mark != req_.cache_prefixes.end() && *mark < end) ||
             ((s_->disk_cache() || !req_.cache_prefixes.empty()) && (pos_ - 1) / kAnchorTokens != (end - 1) / kAnchorTokens))
      anchor = Session::Anchor::Prefix;
  }
  // Keep the preceding prefill pass boundary for prefill-only prompts and prompts whose conversation ends where they
  // do (ends_at_boundary_): with replay_head, exact repeats replay directly from the prompt-end checkpoint, while
  // prompts edited near the end (or backends without replay_head) still resume from this pass boundary instead of
  // recomputing from scratch. Before the first pass, the reused state can come directly from decode and must not
  // become a restorable prefill checkpoint.
  const bool last = end == n_;
  // A last pass of a round's rows or fewer, where the engine's passes are longer, computes as a round (numerics.md:
  // K): the state after it is not what a fresh prefill of a longer prompt reproduces, which runs these rows in a
  // longer pass.  Where the state it starts from is one a fresh prefill reproduces (Session::canonical()), or the end
  // of such a tail of an earlier request, its rows are a round tail from there (Session::round_tail): a longer prompt
  // prefills them again from that start, and the end's checkpoint serves only the same prompt again
  // (checkpoint_prompt_end()).  The start gets a checkpoint where it can hold one: the pass's own start past the
  // reused state (also the kept one where the prompt's end would be, and the disk anchor), else whatever restore point
  // the session has there or before it.  Live state with a reply's rows keeps the checkpoint at the prompt's end, as
  // before.  With an alignment above 1 the backend's checkpoint already is such a pass's start where that is aligned
  // (the multiple it crosses), and a pass starting elsewhere is no restore point.
  if (last && end - pos_ <= FLYX_MAX_ROWS && align == 1 && e_->active_prefill_chunk(*s_) > FLYX_MAX_ROWS)
    tail_start_ = s_->canonical() == pos_ ? pos_ : s_->tail_to() == pos_ ? s_->tail_from() : -1;
  const bool tail_here = tail_start_ >= 0 && tail_start_ == pos_ && pos_ > result_.usage.reused_tokens;
  const bool tail_keep = tail_start_ >= 0 && keep_ == n_;
  if (tail_here && anchor == Session::Anchor::None && s_->disk_cache() &&
      n_ / kAnchorTokens > result_.usage.reused_tokens / kAnchorTokens)
    anchor = Session::Anchor::Prefix;  // the disk anchor the prompt's end would have been
  const bool before_last = (((req_.prefill_only || ends_at_boundary_) && n_ % align == 0) || tail_here) && last &&
                           pos_ > result_.usage.reused_tokens;
  if (align == 1 && crossed_.count > 0) {
    if (!vision::inside_media_span(req_.media_spans, pos_)) s_->advanced(prompt, pos_, media);
    checkpoint_crossed();
  }
  if (checkpoint_due_ || anchor != Session::Anchor::None || before_last) {
    const CkptKind ck_kind = anchor == Session::Anchor::System ? CkptKind::kSystem
                             : checkpoint_due_                 ? due_kind_
                             : anchor == Session::Anchor::Prefix ? CkptKind::kMessage
                                                               : CkptKind::kPromptEnd;
    if (!vision::inside_media_span(req_.media_spans, pos_)) {
      s_->advanced(prompt, pos_, media);
      const bool share = ckpt_at <= req_.share_system_prefix && req_.share_system_prefix < end;
      s_->take_checkpoint(prompt, pos_, (checkpoint_due_ && due_keep_) || (tail_keep && tail_here), anchor, share,
                          media, ck_kind);
    } else if (checkpoint_due_ && kept_at >= 0) {
      // Pass ended inside a MediaSpan, but its intra-pass snapshot sits at the cut it crossed (outside any span).
      s_->take_checkpoint(prompt, pos_, due_keep_, anchor, false, media, ck_kind);
    }
    checkpoint_due_ = false;
    crossed_ = {};
  }
  if (tail_keep && tail_start_ > 0) s_->touch_checkpoint(prompt, tail_start_, true, false, media);
  const bool sample = last && !req_.prefill_only;
  // Never let the backend's implicit intra-pass snapshot land inside a MediaSpan: walk backward to an aligned
  // position outside all spans, or suppress intra-pass snapshotting so checkpoint_prompt_end() captures `end`.
  int snap_pos = crossed.count == 1 ? int(crossed.at[0]) : -1;  // several are named once the pass has run
  if (align > 1 && api_->prefill_snapshot && snap_pos < 0 && !req_.media_spans.empty()) {
    const int nat = end / align * align;
    if (nat >= pos_ && nat < end && vision::inside_media_span(req_.media_spans, nat)) {
      int b = nat - align;
      while (b >= pos_ && vision::inside_media_span(req_.media_spans, b)) b -= align;
      // (no further back than the session's rings keep a snapshot's window: seq_limits)
      snap_pos = (b > 0 && b >= pos_ && end - b <= prefill_limits().max_snap_lag) ? b : FLYX_PREFILL_SNAP_NONE;
    }
  }
  if ((align > 1 || snap_pos >= 0) && api_->prefill_snapshot && api_->prefill_snapshot(s_->seq(), snap_pos) != 0)
    return fail(std::string("prefill_snapshot: ") + api_->last_error(), true);
  const bool multimodal = !req_.media_spans.empty() || !req_.prompt_embed_rows.empty() || req_.has_mrope;
  flyx_plan* active_pf_plan = use_unified_prefill ? unified_handle : e_->active_prefill_plan(*s_);
  if (!active_pf_plan) return fail("prefill refused: no lowered prefill plan handle", false);
  if (use_unified_prefill) {
    unified_prefill_pass_t0_ = os::now_ms();
    unified_prefill_pass_rows_ = end - pos_;
    unified_prefill_pass_pos_ = pos_;
    unified_prefill_timing_pending_ = true;
  }
  // ABI 112: the plan goes back to the decode layout right after this pass, so the backend may preload decode weights
  // during it.  Only the prompt's last pass: finish_prefill publishes the decode home after it, prefill_only's too
  // (its end checkpoint reads that layout), whether the pass samples or not.  An earlier pass is followed by another
  // prefill pass, or by none where the request is cancelled before it.
  const bool return_to_decode = last;
  // ABI 122: the tokens just before a pass that starts past 0, so that a backend knows every n-gram row (PLE) the pass
  // reads before it runs and can fetch the ones on disk ahead of it.  kMaxPrev covers the n-gram orders models use.
  constexpr int kMaxPrev = 8;
  const int n_prev = std::min(pos_, kMaxPrev);
  auto set_prev = [&](flyx_prefill_input* in) {
    if (n_prev <= 0) return;
    in->prev_tokens = prompt.data() + pos_ - n_prev;
    in->n_prev_tokens = n_prev;
  };
  if (!multimodal) {
    // The unified path's text passes say it through prefill_ex, and so does a pass past 0 (its prev_tokens); other text
    // passes keep prefill() (no preload), as on a text-only backend (no prefill_ex).
    const bool text_ex = api_->prefill_ex && (use_unified_prefill || n_prev > 0);
    int prefill_rc = 0;
    if (text_ex) {
      flyx_prefill_input in{};
      in.tokens = prompt.data() + pos_;
      in.n = end - pos_;
      in.return_to_decode = use_unified_prefill && return_to_decode ? 1 : 0;
      set_prev(&in);
      prefill_rc = api_->prefill_ex(active_pf_plan, s_->seq(), &in, sample ? &g_ : nullptr);
    } else {
      prefill_rc =
          api_->prefill(active_pf_plan, s_->seq(), prompt.data() + pos_, end - pos_, sample ? &g_ : nullptr);
    }
    if (resource_lock.owns_lock()) resource_lock.unlock();
    if (prefill_rc != 0)
      return fail(std::string(text_ex ? "prefill_ex: " : "prefill: ") + api_->last_error(), true);
  } else {
    if (!api_->prefill_ex) return fail("backend does not support multimodal prefill", true);
    flyx_prefill_input in{};
    in.tokens = prompt.data() + pos_;
    in.n = end - pos_;
    set_prev(&in);
    std::vector<int32_t> local_rows;
    const auto& embed_rows = held_from_ == SIZE_MAX ? req_.prompt_embed_rows : held_rows_;
    const auto& embeds = held_from_ == SIZE_MAX ? req_.prompt_embeds : held_embeds_;
    if (!embed_rows.empty()) {
      const auto lo = std::lower_bound(embed_rows.begin(), embed_rows.end(), pos_);
      const auto hi = std::lower_bound(lo, embed_rows.end(), end);
      if (lo != hi) {
        const size_t first_idx = size_t(lo - embed_rows.begin());
        local_rows.reserve(size_t(hi - lo));
        for (auto it = lo; it != hi; ++it) local_rows.push_back(*it - pos_);
        in.embeds = embeds.data() + first_idx * size_t(e_->model().desc().hidden);
        in.embed_rows = local_rows.data();
        in.n_embeds = static_cast<int32_t>(local_rows.size());
      }
    }
    if (!req_.pos_3d.empty()) in.pos_3d = req_.pos_3d.data() + size_t(pos_) * 3;
    if (req_.has_mrope) {
      auto delta_at = [&](int at, int32_t* out_delta) -> bool {
        if (at >= 0 && size_t(at) < req_.pos_rope_deltas.size()) {
          *out_delta = req_.pos_rope_deltas[size_t(at)];
          return true;
        }
        if (at == n_) {
          *out_delta = req_.rope_delta;
          return true;
        }
        return false;
      };
      int32_t end_delta = 0;
      if (!vision::inside_media_span(req_.media_spans, end) && delta_at(end, &end_delta)) {
        in.set_rope_delta = 1;
        in.rope_delta = end_delta;
      }
      const int eff_snap =
          snap_pos == FLYX_PREFILL_SNAP_NONE
              ? -1
              : (snap_pos >= pos_ && snap_pos < end && snap_pos % align == 0)
                    ? snap_pos
                    : ((end / align * align >= pos_ && end / align * align < end) ? end / align * align : -1);
      int32_t snap_delta = 0;
      if (eff_snap >= 0 && !vision::inside_media_span(req_.media_spans, eff_snap) &&
          delta_at(eff_snap, &snap_delta)) {
        in.has_snap_rope_delta = 1;
        in.snap_rope_delta = snap_delta;
      }
    }
    in.return_to_decode = return_to_decode ? 1 : 0;
    const int prefill_rc = api_->prefill_ex(active_pf_plan, s_->seq(), &in, sample ? &g_ : nullptr);
    if (resource_lock.owns_lock()) resource_lock.unlock();
    if (prefill_rc != 0)
      return fail(std::string("prefill_ex: ") + api_->last_error(), true);
  }
  s_->prefilled(pos_, end);
  pos_ = end;
  if (req_.on_prefill) req_.on_prefill(pos_, n_);
  crossed_ = crossed;
  if (!last) {
    const int due_at = align > 1 && crossed.count > 0 ? int(crossed.at[0]) : pos_;
    checkpoint_due_ = due_at != pos_ || std::binary_search(cuts_.begin(), cuts_.end(), pos_);
    due_keep_ = due_at == keep_;
    due_kind_ = is_dynamic_cut(due_at) ? CkptKind::kDivergence : CkptKind::kMessage;
    return true;
  }
  // The question's checkpoint, kept through the tool calls that follow it, is the one taken at the prompt's end where
  // the last pass crossed the question's end, or where the question ends with the prompt (no generation prompt after
  // it: the next question's prompt differs from this conversation right there).
  const int end_at = align > 1 && crossed.count > 0 ? int(crossed.at[0]) : n_;
  end_keep_ = keep_ == end_at || keep_ == n_;
  end_dynamic_ = is_dynamic_cut(end_at);
  s_->advanced(prompt, n_, media);
  if (tail_start_ >= 0) s_->round_tail(tail_start_, n_);
  if (e_->options().lookup && !e_->lookup_widths().empty() && !req_.prefill_only &&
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

bool Generation::deliver(const flyx_round_result& r) {
  auto is_stop = [&](int32_t t) {
    for (int i = 0; i < g_.n_stop_ids; ++i)
      if (g_.stop_ids[i] == t) return true;
    return false;
  };
  int32_t shown[FLYX_MAX_WIDE_ROWS];
  int n_shown = 0;
  for (int i = 0; i < r.n_tokens && !finish_; ++i) {
    const int32_t t = r.tokens[i];
    if (is_stop(t)) {
      finish_ = FLYX_FINISH_STOP;
      result_.stop_token = t;
      break;
    }
    shown[n_shown++] = t;
    if (++emitted_ >= max_new_) finish_ = FLYX_FINISH_LENGTH;
  }
  if (n_shown > 0) {
    reply_.push(shown, n_shown);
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

bool Generation::is_dynamic_cut(int at) const {
  return std::find(dynamic_cuts_.begin(), dynamic_cuts_.end(), at) != dynamic_cuts_.end();
}

bool Generation::checkpoint_crossed() {
  const auto* media = req_.media_spans.empty() ? nullptr : &req_.media_spans;
  const plan::PrefillCuts crossed = std::exchange(crossed_, {});
  const auto cuts = crossed.all();
  for (size_t i = 0; i < cuts.size(); ++i) {
    const int at = static_cast<int>(cuts[i]);
    if (cuts.size() > 1 && api_->prefill_snapshot(s_->seq(), at) != 0) continue;  // (one was named before the pass)
    const bool system = at == req_.system_end;
    // The last state kept before a cache mark of the client's serves it, as a pass's start does (prefill()).
    const int64_t next = i + 1 < cuts.size() ? cuts[i + 1] : pos_;
    const auto mark = std::lower_bound(req_.cache_prefixes.begin(), req_.cache_prefixes.end(), at);
    const bool marked = mark != req_.cache_prefixes.end() && *mark < next;
    if (!s_->take_checkpoint(req_.prompt, pos_, at == keep_,
                             system   ? Session::Anchor::System
                             : marked ? Session::Anchor::Prefix
                                      : Session::Anchor::None,
                             at == req_.share_system_prefix, media,
                             is_dynamic_cut(at) ? CkptKind::kDivergence
                             : system           ? CkptKind::kSystem
                                                : CkptKind::kMessage))
      return false;
  }
  return true;
}

bool Generation::checkpoint_prompt_end() {
  // A checkpoint at the end of the prompt (nothing in flight now): a retry
  // with an edited reply, or a client that rewrites the reply, starts here. The backend keeps the last multiple of
  // its alignment the prompt reaches; when the last pass crossed the kept cut, that is it.
  // A follow-up can reuse a long decoded tail. Its end-of-prefill checkpoint can now own those staged
  // KV pages and a restorable recurrent state. Short continuations keep their usual cheap checkpoint.
  const auto* media = req_.media_spans.empty() ? nullptr : &req_.media_spans;
  // The cuts' states first, then the prompt end's below, with its pre-head vector (backend_abi.h: checkpoint).
  if (e_->prefill_align() == 1 && !checkpoint_crossed()) return false;
  // With an alignment above 1, where the last pass crossed the kept cut, the checkpoint here is at it: the last state
  // kept before a client's cache mark after it serves that mark, as a pass's start does (prefill()).
  const int kept_at = e_->prefill_align() > 1 && crossed_.count > 0 ? int(crossed_.at[0]) : n_;
  const bool marked = std::lower_bound(req_.cache_prefixes.begin(), req_.cache_prefixes.end(), kept_at) !=
                      std::lower_bound(req_.cache_prefixes.begin(), req_.cache_prefixes.end(), n_);
  crossed_ = {};
  // What the template opens every conversation with, for the next one (Session::share_system_checkpoint): the state a
  // round's rows short of its end, so that whatever follows it runs in a pass longer than a round's rows, as a fresh
  // prefill's does (numerics.md: K).  The passes ran on past it, so only where the backend still holds it, and none of
  // them took one at its start.
  const int preamble = req_.system_end - FLYX_MAX_ROWS, reused = result_.usage.reused_tokens;
  if (preamble > reused && s_->system_checkpoint() <= reused && e_->prefill_align() == 1 && api_->prefill_snapshot &&
      !vision::inside_media_span(req_.media_spans, preamble) && api_->prefill_snapshot(s_->seq(), preamble) == 0)
    s_->take_checkpoint(req_.prompt, n_, false, Session::Anchor::System, false, media, CkptKind::kSystem);
  // The last pass computed as a round: its start is the prompt's restore point (prefill()).  The checkpoint at the
  // end, its pre-head vector for the same prompt again (Session::round_tail), only where the backend replays a head;
  // one that fails fails as any other.
  const CkptKind end_kind = end_dynamic_ ? CkptKind::kDivergence
                            : end_keep_  ? CkptKind::kMessage
                                         : CkptKind::kPromptEnd;
  if (tail_start_ >= 0)
    return !api_->replay_head ||
           s_->take_checkpoint(req_.prompt, n_, end_keep_, Session::Anchor::None, false, media, CkptKind::kPromptEnd);
  if (replayed_first_) {
    if (s_->touch_checkpoint(req_.prompt, n_, end_keep_, /*require_head=*/true, media)) return true;
    if (n_ % e_->prefill_align() != 0) return true;
  }
  const bool crossed_interval = n_ / kAnchorTokens > result_.usage.reused_tokens / kAnchorTokens;
  return s_->take_checkpoint(req_.prompt, n_, end_keep_,
                             marked || (s_->disk_cache() && crossed_interval) ? Session::Anchor::Prefix
                                                                              : Session::Anchor::None,
                             false, media, end_kind);
}

bool Generation::finish_prefill() {
  if (req_.prefill_only) {
    // No ring entry was requested. Capturing the end checkpoint waits for the last prefill pass.
    // The checkpoint copies the prompt's K/V and ShortConv state, which the paged prefill released
    // per visit: publish the decode plan (resident pins filled from the write-backs) first. A fully
    // reused prompt ran no prefill (its pins are already resident with the live state).
    if (result_.usage.reused_tokens < n_) {
      std::string dec_err;
      if (!ensure_decode_home(&dec_err)) return fail(dec_err, false);
    }
    if (!checkpoint_prompt_end()) return fail("could not checkpoint the prefilled prompt", true);
    result_.usage.prefill_ms = os::now_ms() - started_ms_;
    result_.usage.finish_reason = cancelled() ? FLYX_FINISH_CANCEL : FLYX_FINISH_LENGTH;
    s_->publish(req_.prompt, {}, 0, -1, req_.media_spans.empty() ? nullptr : &req_.media_spans,
                req_.rendered_text.empty() ? nullptr : &req_.rendered_text,
                req_.rendered_images.empty() ? nullptr : &req_.rendered_images, &req_.prompt_encoding);
    phase_ = Phase::kDone;
    return false;
  }
  flyx_round_result r{};
  if (api_->read(s_->seq(), &r) != 0) return fail(std::string("read: ") + api_->last_error(), true);
  if (unified_active_ && unified_prefill_timing_pending_ && unified_prefill_pass_rows_ > 0) {
    unified_record_prefill_metrics(unified_prefill_pass_rows_, unified_prefill_pass_pos_,
                                   std::max(0.0, os::now_ms() - unified_prefill_pass_t0_));
    unified_prefill_timing_pending_ = false;
  }
  s_->record(r, -2);
  if (rejected(r, false) >= 0) return fail("the first token does not fit the reply's grammar", true);
  // The first token goes out before the decode home and the checkpoint: nothing is in flight until the rounds below, so
  // both find the same state after it, and their copies (the weights the prefill displaced; a slot's first use pins its
  // host memory, ~30 ms on the 27B) stay off the time to the first token.
  const bool more = deliver(r);
  {
    std::string dec_err;
    // Prefill released each visit's K/V after its visit; the checkpoint below and every round read
    // them again. Transition to the canonical steady decode layout(n_) via the unified loop so its cost rides in
    // prefill_ms (off the unified loop there is no resource plan to publish).
    if (unified_active_ && result_.usage.reused_tokens < n_) e_->ingest_router_hits(/*is_decode=*/false);
    if (!ensure_decode_home(&dec_err)) return fail(dec_err, false);
  }
  result_.usage.prefill_ms = os::now_ms() - started_ms_;
  checkpoint_prompt_end();
  decoding_ms_ = os::now_ms();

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
        fail(prep.error.empty() ? "unified decode resource plan failed" : prep.error, false);
        return false;
      }
      e_->note_resource_phase(prep.phase);
    }
    launch_epoch_[in_flight_] = e_->generation_epoch();
    launch_rc = api_->launch(plan, s_->seq(), &params);
  }
  if (launch_rc != 0) {
    fail(std::string("launch: ") + api_->last_error(), true);
    return false;
  }
  const bool captured_graph = graph_captures() != captures_before;
  if (captured_graph) read_ms_ = 0;  // capture stalled this launch: neither the in-flight round nor this one is timed
  launch_ms_[in_flight_] = alone_ && !batched_ && !captured_graph ? launching : kUntimed;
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

bool Generation::round_ready() const {
  return in_rounds() && !stage_due_ && !unified_replan_due_ && int64_t(emitted_) + in_flight_ < max_new_ &&
         in_flight_ < (every_ ? 1 : s_->rounds().in_flight_limit());
}

bool Generation::next_round(NextRound* out) {
  if (!round_ready()) return false;
  (void)ensure_decode_home();
  sync_device_stops();
  RoundChoice round = s_->rounds().next(s_->tokens(), in_flight_);
  prepare_round(&round, every_, false, &out->g, &out->plan);
  out->round = round;
  out->rows = round.width + 1;
  return true;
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
    if (!ensure_decode_home(&dec_err)) return fail(dec_err, false);
  }
  // Rounds in flight (two, FLYX_MAX_IN_FLIGHT): the device runs round k + 1 while the host handles round k.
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
  // reply's time with the host's part; launched with none in flight (a lookup round, and every round while lookup
  // drafts: one in flight), the time from its launch.  Not the first round read since the rounds began or the device
  // was shared (read_ms_ 0): what ran before may still have been on the device; nor where another generation of the
  // engine's began or ended since its launch, or runs now (sessions generating at once through the C API).
  const double launched_at = launch_ms_[0];
  const bool behind = read_ms_ > 0 && launched_at < read_ms_;
  const bool idle = read_ms_ > 0 && launch_idle_[0] && launched_at < kUntimed;
  const bool timed = alone_ && !batched_ && (behind || idle);
  const uint64_t epoch_at_launch = launch_epoch_[0];
  flyx_round_result r{};
  if (api_->read(s_->seq(), &r) != 0) return fail(std::string("read: ") + api_->last_error(), true);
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
  if (bad >= 0) return choose_again(r, bad);
  if (!deliver(r) || r.stopped) launching_ = false;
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

bool Generation::choose_again(const flyx_round_result& r, int bad) {
  // Token `bad` was chosen by the row that read the token before it, at position `at`.
  const int at = r.position - r.n_tokens + bad;
  flyx_round_result head = r;
  head.n_tokens = bad;
  head.stopped = 0;
  const bool more = deliver(head);
  for (int k = 0; k < in_flight_; ++k) {  // the rounds behind it ran on what is now undone
    flyx_round_result behind{};
    if (api_->read(s_->seq(), &behind) != 0) return fail(std::string("read: ") + api_->last_error(), true);
    s_->record(behind, launched_[k].lookup ? -1 : static_cast<int>(launched_[k].index));
  }
  in_flight_ = 0;
  if (api_->rewind(s_->seq(), at, s_->tokens()[size_t(at)]) != 1)
    return fail(std::string("grammar rollback: ") + (api_->last_error() ? api_->last_error() : "outside the window"),
                true);
  s_->rolled_back(at);
  // The reply is shorter now: what the penalties count is its tokens up to the one at `at`.
  if (penalized() && api_->set_reply(s_->seq(), s_->tokens().data() + n_, at + 1 - n_) != 0)
    return fail(std::string("set_reply: ") + api_->last_error(), true);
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
  result_.stop_string = reply_.stop_string();
  flyx_usage& u = result_.usage;
  u.decode_ms = os::now_ms() - decoding_ms_;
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

namespace {

// A step of `s`'s on `loop` (bound to `s`): the bound geometry is the loop's (sync_session never replaces it), so the
// gate is the binding's own; the capacity is the session's actual layout, read from the session (no backend ask).
plan::WorkBatch session_work_batch(Engine& e, const exec::UnifiedExecutionLoop& loop, const Session& s, int rows,
                                   int64_t pos_begin, bool is_decode_round) {
  return unified_session_work_batch(e.make_unified_work_batch(rows, pos_begin, is_decode_round, s.plan_session_id()),
                                    loop.bound_model().session.kv_geometry.get(), s.capacity());
}

// The decode home of `work`'s position through `loop`: the one decode-home prepare, of a request
// (Generation::ensure_decode_home) and of a caller outside one (publish_session_decode_home).  A home already active is
// the allocator's fast path (no publish).  The caller holds resource_plan_mu().
exec::PreparedStep prepare_decode_home(Engine& e, exec::UnifiedExecutionLoop& loop, const plan::WorkBatch& work) {
  if (e.generations() <= 1) e.release_unified_prefill_plans();
  exec::PreparedStep prep = loop.prepare_step(work);
  if (prep.ok) e.note_resource_phase(prep.allocated.phase);
  return prep;
}

}  // namespace

plan::WorkBatch Generation::unified_work_batch(int rows, int64_t pos_begin, bool is_decode_round) const {
  return session_work_batch(*e_, unified_loop_, *s_, rows, pos_begin, is_decode_round);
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

bool publish_session_decode_home(Session& s, std::string* err) {
  Engine* e = s.engine();
  if (!s.seq()) {
    if (err) *err = "decode home: the session has no sequence";
    return false;
  }
  if (!e->unified_loop_available()) return true;  // no resource plans to publish: rounds run under the load's plan
  std::lock_guard<std::recursive_mutex> rlock(e->resource_plan_mu());
  // Generation::ensure_decode_home at the session's live position, outside any request: the same binding, work batch
  // and engine-owned planner/allocator.
  const int64_t live_pos = std::max<int64_t>({int64_t(s.state_pos()), int64_t(s.tokens().size()), 1});
  exec::UnifiedExecutionLoop loop;
  loop.bind(e->make_unified_loop_context(s.plan_session_id()), unified_session_binding(*e, s, int(live_pos)));
  const exec::PreparedStep prep = prepare_decode_home(*e, loop, session_work_batch(*e, loop, s, 1, live_pos, true));
  if (!prep.ok) {
    if (err) *err = prep.error.empty() ? "decode home: unified decode resource plan failed" : prep.error;
    return false;
  }
  return true;
}

bool publish_batch_decode_home(Session* const* sessions, size_t n, std::string* err) {
  if (n == 0 || !sessions) {
    if (err) *err = "decode home: an empty batch";
    return false;
  }
  for (size_t i = 0; i < n; ++i)
    if (!sessions[i] || sessions[i]->engine() != sessions[0]->engine()) {
      if (err) *err = "decode home: a batch's sessions on more than one engine, or none";
      return false;
    }
  // Each publication maps only this member's new ranges. Earlier members retain their pages.
  std::lock_guard<std::recursive_mutex> lock(sessions[0]->engine()->resource_plan_mu());
  for (size_t i = 0; i < n; ++i)
    if (!publish_session_decode_home(*sessions[i], err)) return false;
  return true;
}

void Generation::unified_bind_session(int pos_begin) {
  unified_loop_.bind(e_->make_unified_loop_context(s_->plan_session_id(), n_),
                     unified_session_binding(*e_, *s_, pos_begin));
  unified_active_ = true;
  unified_prefill_pass_shape_ = {};
  unified_prefill_schedule_.clear();
  unified_prefill_handle_ = nullptr;
  unified_prefill_timing_pending_ = false;
  unified_prefill_predicted_ms_ = 0.0;
  unified_prefill_predicted_pos_ = -1;
  unified_prefill_predicted_rows_ = 0;
  unified_prefill_host_read_bytes_ = 0;
  unified_decode_predicted_ms_ = 0.0;
  unified_decode_predicted_rows_ = 0;
  unified_decode_replan_at_ = -1;
  unified_decode_bucket_pos_ = 0;
  unified_replan_due_ = false;
  previous_routes_ = {};
  pending_rebalance_transfer_ms_.reset();
}

bool Generation::ensure_batch_decode_home(std::string* err) {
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
  return ensure_decode_home(err);
}

bool Generation::ensure_decode_home(std::string* err) {
  if (!unified_active_) return true;  // no resource plans to publish: rounds run under the load's plan
  std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());
  const int64_t live_pos =
      std::max<int64_t>({int64_t(pos_), int64_t(s_->state_pos()), int64_t(s_->tokens().size()), 1});
  const plan::WorkBatch dec_work = unified_work_batch(1, live_pos, true);
  const exec::PreparedStep prep = prepare_decode_home(*e_, unified_loop_, dec_work);
  if (!prep.ok) {
    if (err) *err = prep.error;
    return false;
  }
  unified_decode_bucket_pos_ = live_pos;
  unified_decode_replan_at_ = dec_work.decode_replan_at();
  unified_replan_due_ = false;
  // The home's round price (UnifiedPlan::exec_ms, at 1 + round_width rows): sampled rounds of that width reconcile it.
  unified_decode_predicted_ms_ = prep.plan.exec_ms;
  unified_decode_predicted_rows_ = 1 + std::max(0, dec_work.round_width);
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
              "experts/layer %d..%d, held=%.1f MiB, plan=%.1f ms, alloc=%.1f ms",
              (long long)live_pos,
              unified_decode_kv_label(prep.plan.kv_indexed,
                                      unified_loop_.bound_model().session.kv_geometry.get()),
              cpu_cold_layers > 0 ? "cpu" : "gpu_host_read", dense_gpu, n_layers,
              lays.size() > 1 && lays.front().dense_on_device ? "GPU" : "host",
              lays.size() > 1 && lays.back().dense_on_device ? "GPU" : "host", min_exp, max_exp,
              double(prep.plan.held_peak_bytes) / double(1ull << 20), prep.plan_ms, prep.allocate_ms);
  }
  return true;
}

void Generation::unified_check_mid_decode_heat_rebalance() {
  if (!unified_active_ || !launching_ || batched_ || unified_replan_due_) return;
  const int64_t remaining_tok = (max_new_ > 0) ? std::max<int64_t>(0, max_new_ - int64_t(emitted_)) : 0;
  if (max_new_ > 0 && remaining_tok < 64) return;
  std::lock_guard<std::recursive_mutex> lock(e_->resource_plan_mu());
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

plan::PrefillPassInputs Generation::prefill_pass_inputs(int align) const {
  plan::PrefillPassInputs in;
  in.begin = pos_;
  in.end = n_;
  in.align = std::max(align, 1);
  // The bench override belongs to this generation. Lowering the engine's row buffers does not change
  // its load options, and the unified planner prices and binds the passes from these inputs.
  const int raw_explicit = req_.prefill_chunk_override > 0 ? req_.prefill_chunk_override : e_->options().prefill_chunk;
  in.explicit_chunk = raw_explicit > 0 ? std::max(in.align, raw_explicit / in.align * in.align) : 0;
  in.base_chunk = e_->prefill_base();
  in.prefill_snapshot = api_->prefill_snapshot != nullptr;
  // K/V by position alone: a state behind the pass's end is still there after it, unless the decode positions of the
  // prompt moved off its tokens' (prefill_snapshot names one with the offset at the pass's end).
  in.keeps_any = in.prefill_snapshot && in.align == 1 && req_.rope_delta == 0;
  in.fresh_cut = fresh_.cut;
  in.fresh_last = fresh_.last;
  for (size_t i = cut_; i < cuts_.size(); ++i) {
    // admit() keeps the last kMaxCuts cuts, ascending: one more is refused by the split, never dropped here.
    if (cuts_[i] > pos_ && !in.add_cut(cuts_[i])) in.cut_count = plan::PrefillPassInputs::kMaxCuts + 1;
  }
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
  return gen.plan_remaining_prefill(engine.prefill_align(), &preview);
}

exec::PreparedStep Generation::plan_remaining_prefill(int align, exec::PrefillPreview* preview) {
  // The split uses the same session limits that filtered the checkpoints.
  const plan::PrefillPassLimitsReader read_limits = [this] {
    const flyx_seq_limits lim = prefill_limits();
    return plan::PrefillPassLimits{lim.max_rows, lim.max_snap_lag};
  };
  plan::WorkBatch work = unified_work_batch(std::max(1, n_ - pos_), pos_, false);
  work.prefill_passes = prefill_pass_inputs(align);
  return unified_loop_.prepare_step(work, read_limits, preview);
}

bool Generation::unified_prepare_prefill_pass(int align, int* end_out, plan::PrefillCuts* crossed_out,
                                              flyx_plan** handle_out) {
  const exec::PlanAllocator* alloc = unified_loop_.context().allocator;
  auto live_epoch = [alloc] { return alloc ? alloc->epoch() : uint64_t(0); };
  plan::PrefillPassSchedule& sched = unified_prefill_schedule_;

  // Records the bound state's epoch and lowers the pass's prefill plan with the shape it was bound with.
  auto adopt = [&](const exec::PreparedExecution& prep) -> bool {
    e_->note_resource_phase(prep.phase);
    sched.epoch = live_epoch();
    unified_prefill_pass_shape_ = prep.shape;
    std::string low_err;
    unified_prefill_handle_ = e_->acquire_unified_prefill_plan(prep.shape, &low_err);
    if (!unified_prefill_handle_) {
      return fail(low_err.empty() ? "unified prefill plan lowering failed" : low_err, false);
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
  plan::PrefillPass pass;
  for (;;) {
    if (sched.split) {
      if (!sched.next(&pass)) return fail("unified prefill pass schedule exhausted", false);
      const auto prep = unified_loop_.prepare_prefill_pass(unified_work_batch(pass.rows, pos_, false),
                                                           unified_prefill_plan_, pass);
      if (prep.ok) {
        if (!adopt(prep)) return false;
        break;
      }
      if (prep.failure != exec::PrepareFailure::rejected || recomputed) return fail(prep.error, false);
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
    auto prep = plan_remaining_prefill(align);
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
        return fail(prep.error, false);
      recomputed = true;
      continue;
    }
    if (!prep.passes) return fail("unified prefill: the solve came back without its passes", false);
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
    // A one-pass solve prices exactly the pass it binds (its walk is the pass's): reconciled when that pass is timed.
    const bool one_pass = prep.passes->passes() == 1 && !prep.passes->first().narrowed;
    unified_prefill_predicted_ms_ = one_pass ? prep.plan.exec_ms : 0.0;
    unified_prefill_predicted_pos_ = one_pass ? int64_t(pos_) : -1;
    unified_prefill_predicted_rows_ = one_pass ? prep.passes->first().rows : 0;
    unified_prefill_host_read_bytes_ = one_pass ? prep.plan.walk_result.host_read_total : 0;
    unified_prefill_plan_ = std::move(prep.plan);
    sched.begin(*prep.passes);
    if (!sched.next(&pass)) return fail("unified prefill pass schedule exhausted", false);
    if (!adopt(prep.allocated)) return false;
    break;
  }

  *end_out = int(pass.end());
  *crossed_out = pass.crossed;
  *handle_out = unified_prefill_handle_;
  return true;
}

void Generation::unified_record_prefill_metrics(int rows, int64_t pos_begin, double elapsed_ms) {
  if (!unified_active_ || rows <= 0 || !(elapsed_ms > 0.0)) return;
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
  // The one pass a one-pass solve priced: its price and its walk's in-place reads are this pass's own.
  const bool predicted = unified_prefill_predicted_ms_ > 0.0 && pos_begin == unified_prefill_predicted_pos_ &&
                         rows == unified_prefill_predicted_rows_;

  plan::ExecutionMetrics m;
  m.rows = slice;
  m.ctx_pos = pos_begin;
  m.is_decode_round = false;
  m.step_count = pt.steps_executed;
  m.host_in_kernels = host_in_kernels;
  m.cpu_in_kernels = cpu_in_kernels;
  if (predicted) {
    m.predicted_ms = unified_prefill_predicted_ms_;
    m.actual_ms = elapsed_ms;
    m.host_read_bytes = double(unified_prefill_host_read_bytes_);
    unified_prefill_predicted_ms_ = 0.0;  // reconciled once
  }
  // Every window as the backend separated it; HardwareSpeeds::ingest decides which ran their resource alone.
  m.h2d_bytes = pt.h2d_bytes;
  m.h2d_ms = pt.h2d_ms;
  m.d2h_bytes = pt.d2h_bytes;
  m.d2h_ms = pt.d2h_ms;
  m.stage_bytes = pt.stage_bytes;
  m.stage_ms = pt.stage_ms;  // a sum over stage workers, beside the copies: never stage_exclusive
  m.compute_ms = pt.compute_ms;
  m.compute_events = pt.compute_ms > 0.0;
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
  // The home's price at the width it priced (a round of another width ran other work).
  if (rows == unified_decode_predicted_rows_ && unified_decode_predicted_ms_ > 0.0) {
    m.predicted_ms = unified_decode_predicted_ms_;
    m.actual_ms = elapsed_ms;
  }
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
