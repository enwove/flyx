// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include "core/exec/generation.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <random>

#include "nlohmann/json.hpp"

#include "core/grammar/grammar.h"
#include "core/interfaces/options.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/plan/memory_table.h"
#include "core/plan/split_passes.h"
#include "core/vision/media_span.h"

namespace flyx {

namespace {

int output_limit(const Engine& engine, const GenerateRequest& request) {
  const int limit = request.max_new_tokens > 0 ? request.max_new_tokens : engine.default_max_new_tokens();
  return limit > 0 ? limit : engine.options().max_ctx;
}

int64_t unified_ctx_bucket(int64_t ctx) {
  return ctx <= 4096 ? 4096 : ((ctx + 4095) / 4096) * 4096;
}
}

Generation::Generation(Session* s, const GenerateRequest& req, TextSink sink)
    : s_(s), e_(s->engine()), api_(s->engine()->api()), req_(req),
      reply_(s->engine()->tokenizer(), req.stop, std::move(sink)) {
  s_->set_in_use(true);
  e_->generation_began();
  if (plan::use_new_planner() && e_->new_planner_active()) {
    step4_gen_id_ = e_->step4_next_generation_id();
  }
}

Generation::~Generation() {
  clear_pending_shadow_pass();
  step4_finish_prefill_return();
  step4_flush_decode_cache();
  restore_forced_width();
  const bool clean_end = e_->end_prefill_borrow(*s_, request_started_);
  if (request_started_ && s_->seq()) api_->request_boundary(s_->seq(), 0);
  const bool clean_settle = e_->settle_borrow_return();  // a borrow's return the backend refused while this request was open
  if (!clean_end || !clean_settle) {
    std::string iso_why;
    if (e_->borrow_isolated(&iso_why)) s_->discard_after_isolation(iso_why);
  }
  shadow_end();
  e_->generation_ended();
  s_->set_in_use(false);
}

void Generation::shadow_begin(int reused) {
  PlanShadow* sh = e_->plan_shadow();
  if (!sh || req_.prefill_only) return;
  shadow_ = sh->begin(api_, e_->bmodel(), reused, n_ - reused, req_.ignore_eos ? max_new_ : 0, &s_->plan());
  shadowed_ = shadow_.ok;
  if (plan::use_new_planner()) {
    shadow_.prefill_borrowed = prefill_borrowed_;
  }
  // A live plan only while this request has the model to itself (no other generation's rounds in flight, and none
  // begins on another thread while the plan is applied).
  const uint64_t shadow_gen_before = sh->shadow_version();
  e_->while_sole_generation([&] { sh->apply_live(api_, e_->bmodel(), &shadow_); });
  if (sh->shadow_version() != shadow_gen_before) {
    e_->note_live_plan_applied();
  }
  shadow_epoch_ = e_->generation_epoch();
}

// After the backend's request boundary (the mapped path counts the request's routes there): the record, unless
// another request shared the device meanwhile (the counters would mix them).
void Generation::complete_pending_shadow_pass() {
  if (!pending_shadow_pass_.active) return;
  const PendingShadowPass pending = std::exchange(pending_shadow_pass_, {});
  if (!plan::use_new_planner() || !shadowed_ || failed_) return;
  const int ready = api_->ready ? api_->ready(s_->seq()) : 1;
  if (ready <= 0) return;
  const double elapsed = os::now_ms() - pending.submitted_ms;
  if (auto pt = e_->finish_shadow_pass_timing(pending.sub, elapsed)) {
    shadow_.pass_timings.push_back(std::move(*pt));
  }
}

void Generation::shadow_end() {
  PlanShadow* sh = e_->plan_shadow();
  if (!sh || !shadowed_ || failed_ || e_->generation_epoch() != shadow_epoch_) return;
  shadowed_ = false;
  const flyx_usage& u = result_.usage;
  if (finish_ == FLYX_FINISH_CANCEL || u.new_tokens <= 0) return;
  sh->end(api_, e_->bmodel(), shadow_, u.reused_tokens, u.prompt_tokens - u.reused_tokens, shadow_passes_,
          u.prefill_ms, u.rounds, emitted_, u.rounds + u.drafted, u.decode_ms);
}

bool Generation::device_ready() const {
  return api_->ready(s_->seq()) != 0;  // an error counts: the call that follows reports it
}

Generation::Progress Generation::advance(bool wait) {
  bool busy = false;
  switch (phase_) {
    case Phase::kStart:
      // Another session's generation holds a prefill borrow: it ends the
      // borrow at its next pass boundary (its wide workspace freed, its experts
      // returned at the sole request's barrier), and this request starts after that.
      if (e_->borrow_held_elsewhere(*s_)) {
        e_->request_borrow_yield();
        if (wait) os::sleep_us(1000);
        busy = true;
        break;
      }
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
  clear_pending_shadow_pass();
  const bool clean_loan = step4_finish_prefill_return();
  restore_forced_width();
  const bool clean_end = e_->end_prefill_borrow(*s_, request_started_);
  error_ = std::move(msg);
  failed_ = true;
  if (!clean_loan || !clean_end || e_->borrow_isolated()) {
    if (request_started_ && s_->seq()) {
      api_->request_boundary(s_->seq(), 0);
      request_started_ = false;
    }
    s_->discard_after_isolation(error_);
  } else if (reset && s_->seq()) {
    s_->reset_after_error();
  }
  phase_ = Phase::kDone;
  return false;
}

void Generation::restore_forced_width() {
  if (!applied_forced_width_) return;
  applied_forced_width_ = false;
  std::string err;
  // Back through the same lowering (set_pass_rows -> plan::lower_prefill); a failure is logged and the engine stays
  // at the forced width, so the next request re-forces or reports rather than silently running wide.
  if (!e_->restore_prefill_chunk(saved_prefill_chunk_, &err))
    log::warn("flyx: restoring prefill passes of %d rows after a per-request override: %s", saved_prefill_chunk_,
              err.c_str());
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
  if (std::string iso_why; e_->borrow_isolated(&iso_why)) {
    s_->discard_after_isolation(iso_why);
    return fail(iso_why, false);
  }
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
  // Bench per-request forced width: the single forced-width path shared with --prefill-chunk
  // (Engine::apply_per_request_prefill_chunk -> set_pass_rows -> plan::lower_prefill).  Applied before fresh
  // passes and the plan boundary so both see the forced width; restored in finish_up/fail/destructor.
  if (req_.prefill_chunk_override > 0) {
    if (req_.prefill_chunk_override < 1 || req_.prefill_chunk_override > INT_MAX)
      return fail("prefill_chunk_override must be in 1..INT_MAX", false);
    saved_prefill_chunk_ = e_->prefill_chunk();
    // The new planner holds the width at its pick even where it equals the load's (it may price others); the default
    // planner has nothing to lower at the load's own width.  The flag is set before the apply: a refused lowering
    // leaves the engine's forced width set, and fail() restores it.
    if (req_.prefill_chunk_override != saved_prefill_chunk_ || e_->per_request_width_deferred()) {
      std::string err2;
      applied_forced_width_ = true;
      if (!e_->apply_per_request_prefill_chunk(req_.prefill_chunk_override, &err2)) return fail(err2, false);
    }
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
  int reused = s_->prepare(prompt, &result_.reuse, &err, media, true, fresh_, req_.prefix_reuse);
  if (reused < 0) return fail(err, true);
  // The request's plan (Engine::plan_boundary), its prefix reuse known: before its request boundary opens, as the
  // backend moves expert residency at quiescence alone.  Its time counts in the request's, the first token's too.
  const bool moved = e_->plan_boundary(*s_, req_, reused, &result_.plan_note);
  if (std::string iso_why; e_->borrow_isolated(&iso_why)) {
    s_->discard_after_isolation(iso_why);
    return fail(iso_why, false);
  }
  if (moved) {
    if (!s_->seq()) return fail("the request's plan left the session no sequence (" + s_->init_error() + ")", false);
    reused = s_->prepare(prompt, &result_.reuse, &err, media, true, fresh_, req_.prefix_reuse);
    if (reused < 0) return fail(err, true);
  }
  result_.plan = e_->plan_facts(s_->plan());
  pos_ = reused;
  phase_ = Phase::kAdmission;
  return true;
}

bool Generation::admit(bool wait) {
  std::string borrow_note;
  const auto opened = e_->open_request(*s_, pos_, n_, wait, &prefill_borrowed_, &borrow_note);
  if (!opened) {
    if (wait) os::sleep_us(1000);
    return false;
  }
  if (*opened != 0) {
    if (std::string iso_why; e_->borrow_isolated(&iso_why)) {
      s_->discard_after_isolation(iso_why);
      return fail(iso_why, false);
    }
    const char* detail = api_->last_error();
    return fail(!borrow_note.empty() ? borrow_note : (detail && *detail ? detail : "open_request failed"), false);
  }
  request_started_ = api_->request_boundary != nullptr;
  if (!borrow_note.empty()) {
    if (!result_.plan_note.empty()) result_.plan_note += "; ";
    result_.plan_note += borrow_note;
  }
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
      result_.usage.prompt_tokens = n_;
      result_.usage.reused_tokens = n_;
      shadow_begin(n_);
      if (req_.on_prefill) req_.on_prefill(n_, n_);
      end_keep_ = keep_ == n_;
      replayed_first_ = true;
      pos_ = n_;
      phase_ = Phase::kFinishPrefill;
      return true;
    }
    std::string err;
    reused = s_->prepare(prompt, &result_.reuse, &err, media, /*allow_replay=*/false, fresh_, req_.prefix_reuse);
    if (reused < 0) return fail(err, true);
    if (!req_.prefill_only && penalized() && api_->set_reply(s_->seq(), nullptr, 0) != 0)
      return fail(std::string("set_reply: ") + api_->last_error(), true);
  }
  result_.usage.prompt_tokens = n_;
  result_.usage.reused_tokens = reused;
  if (e_->unified_loop_available() && !e_->owns_forced_shape(*s_) && !plan::use_new_planner()) {
    interfaces::SessionBinding sb;
    sb.session_id = 0;  // primary paged KV slot; multi-session binding enabled in CUDA paged runtime (Step 5)
    sb.pos_begin = reused;
    sb.context_cap = e_->options().max_ctx;
    sb.kv_fp8 = (e_->options().kv == FLYX_KV_FP8);
    std::optional<bool> unused_force_idx;
    e_->fill_kv_indexer_policy(&sb.kv_draft, &unused_force_idx);
    sb.speculation = (e_->drafter() != "none" && e_->model().drafters() > 0);
    sb.expert_group_size = e_->default_expert_group_size();
    unified_loop_.bind(e_->make_unified_loop_context(), sb);
    unified_active_ = true;
    unified_prefill_planned_ = false;
    unified_prefill_passes_.clear();
    unified_prefill_pass_idx_ = 0;
    unified_prefill_handle_ = nullptr;
    unified_prefill_timing_pending_ = false;
    unified_decode_ctx_bucket_ = -1;
    unified_decode_bucket_pos_ = 0;
    unified_replan_due_ = false;
  }
  shadow_begin(reused);
  if (req_.on_prefill) req_.on_prefill(reused, n_);
  for (int32_t at : req_.checkpoints) {
    // A boundary at the prompt's very end: a template that opens the reply with nothing of its own (Inkling-2's), so
    // that the conversation ends where the prompt does.  No pass is cut there; prefill() keeps the last pass's start.
    if (at == n_) ends_at_boundary_ = true;
    at = at / align * align;
    if (at > reused && at < n_ && !vision::inside_media_span(req_.media_spans, at)) cuts_.push_back(at);
  }
  std::sort(cuts_.begin(), cuts_.end());
  cuts_.erase(std::unique(cuts_.begin(), cuts_.end()), cuts_.end());
  if (cuts_.size() > 2) cuts_.erase(cuts_.begin(), cuts_.end() - 2);
  pos_ = reused;
  phase_ = Phase::kPrefill;
  return true;
}

FreshPasses Generation::fresh_passes() const {
  FreshPasses fresh;
  for (int32_t at : req_.checkpoints)  // a fresh request's last cut: its passes restart there (prefill())
    if (at > 0 && at < n_ && !vision::inside_media_span(req_.media_spans, at)) fresh.cut = std::max(fresh.cut, int(at));
  // On the load's own grid (prefill_base): passes joined wider keep its last pass of a round's rows or fewer, so a
  // fresh prefill ends in a long pass, or not, as at the load's size (a 2,049-token prompt in passes of 1,024 joined to
  // 4,096: a pass of 2,048 rows and the last row's round; on the joined grid it was one pass of 2,049).
  const int chunk = e_->prefill_base();
  if (e_->prefill_align() == 1 && chunk > FLYX_MAX_ROWS) fresh.last = fresh.cut + (n_ - 1 - fresh.cut) / chunk * chunk;
  return fresh;
}

bool Generation::prefill(bool wait) {
  if (std::string iso_why; e_->borrow_isolated(&iso_why)) {
    if (request_started_ && s_->seq()) {
      api_->request_boundary(s_->seq(), 0);
      request_started_ = false;
    }
    s_->discard_after_isolation(iso_why);
    return fail(iso_why, false);
  }
  const auto& prompt = req_.prompt;
  const auto* media = req_.media_spans.empty() ? nullptr : &req_.media_spans;
  if (cancelled()) {  // between passes: only expose live state if it does not split a MediaSpan
    clear_pending_shadow_pass();
    const bool clean_loan = step4_finish_prefill_return();
    const bool clean = e_->end_prefill_borrow(*s_, request_started_);
    if (!clean_loan || !clean) {
      std::string iso_why;
      (void)e_->borrow_isolated(&iso_why);
      if (request_started_ && s_->seq()) {
        api_->request_boundary(s_->seq(), 0);
        request_started_ = false;
      }
      s_->discard_after_isolation(iso_why);
      error_ = iso_why;
      failed_ = true;
      phase_ = Phase::kDone;
      return false;
    }
    if (vision::inside_media_span(req_.media_spans, pos_)) {
      s_->reset_after_error();
    } else {
      s_->advanced(prompt, pos_, media);
      if (checkpoint_due_)
        s_->take_checkpoint(prompt, pos_, due_keep_, Session::Anchor::None, false, media);
    }
    result_.usage.prefill_ms = os::now_ms() - started_ms_;
    result_.usage.finish_reason = FLYX_FINISH_CANCEL;
    phase_ = Phase::kDone;
    return false;
  }
  complete_pending_shadow_pass();
  // Between-pass preemption return: when another request arrived while a prefill borrow is active,
  // free the temporary wide workspace, return borrowed experts at the sole barrier, and yield
  // so waiting requests are admitted immediately before remaining passes continue on the base plan.
  if (e_->borrow_yield_due(*s_)) {
    if (!e_->end_prefill_borrow(*s_, request_started_)) {
      std::string iso_why;
      (void)e_->borrow_isolated(&iso_why);
      if (request_started_ && s_->seq()) {
        api_->request_boundary(s_->seq(), 0);
        request_started_ = false;
      }
      s_->discard_after_isolation(iso_why);
      return fail(iso_why, false);
    }
    return true;
  }
  const int align = e_->prefill_align();
  while (cut_ < cuts_.size() && cuts_[cut_] <= pos_) ++cut_;
  int end = 0;
  int crossed = -1;
  const bool use_request_prefill_plan = plan::use_new_planner() && !e_->owns_forced_shape(*s_);
  const bool use_unified_prefill = unified_active_ && !use_request_prefill_plan && !e_->owns_forced_shape(*s_);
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
  } else if (use_request_prefill_plan) {
    const flyx_seq_limits lim = e_->pass_limits(*s_);
    if (!step4_prefill_picked_) {
      if (!step4_prepare_prefill_once(align, lim)) return false;
    }
    if (step4_prefill_pass_idx_ >= step4_prefill_passes_.size() || !step4_prefill_handle_) {
      return fail("new planner prefill refused: winner_split pass schedule exhausted", false);
    }
    const int pass_rows = step4_prefill_passes_[step4_prefill_pass_idx_++];
    end = pos_ + pass_rows;
    if (end <= pos_ || end > n_) {
      return fail("new planner prefill refused: invalid winner_split pass bounds", false);
    }
    if (cut_ < cuts_.size() && cuts_[cut_] < end) {
      const int c = cuts_[cut_];
      const bool alone = cut_ + 1 >= cuts_.size() || cuts_[cut_ + 1] >= end;
      const bool kept = align > 1 && (c == end / align * align || (api_->prefill_snapshot && alone));
      if (kept && end - c <= lim.max_snap_lag) crossed = c;
    }
  } else {
    end = e_->active_prefill_end(*s_, pos_, n_, cut_ < cuts_.size() ? cuts_[cut_] : n_);
    // A cut the pass crosses needs no pass of its own: the backend keeps the state there (checkpoint() gives it, the
    // bits a pass ending there gives), and the pass goes on to its end; the last multiple of the alignment it crosses,
    // or any one where the backend takes prefill_snapshot.  A short prompt cut at its last message boundary took two
    // passes, each reading every weight (the 27B: 52 ms for 44 tokens against 28 in one); a 3.6K-token chat whose
    // boundary fell 37 tokens before its end, 261 ms against 217.  A second cut in the same pass still ends it at the
    // first (one kept state a pass).
    // The backend keeps a crossed cut's state only as far back from the pass end as the session's rings hold its window
    // (seq_limits' max_snap_lag; a wide prefill borrow's pass may run further): a cut further back ends the pass there.
    if (cut_ < cuts_.size() && cuts_[cut_] < end) {
      const int c = cuts_[cut_];
      const bool alone = cut_ + 1 >= cuts_.size() || cuts_[cut_ + 1] >= end;
      const bool kept = align > 1 && (c == end / align * align || (api_->prefill_snapshot && alone));
      if (kept && end - c <= e_->pass_limits(*s_).max_snap_lag) crossed = c;
      else end = c;
    }
    // Where a fresh prefill of the prompt ends in a pass longer than a round's rows, so do the passes from a state past
    // its last cut: each longer than a round's rows too, the first as long as the rest allow (Session::first_long_pass;
    // numerics.md: K, the same bits in any pass longer than that).  From a state on the fresh prefill's grid they are
    // its own passes; Session::prepare restarts a round tail only where they can be such passes (restart_serves).
    if (fresh_.last >= 0 && n_ - fresh_.last > FLYX_MAX_ROWS && pos_ >= fresh_.cut)
      if (const int rows = Session::first_long_pass(n_ - pos_, e_->active_prefill_chunk(*s_))) end = pos_ + rows;
  }
  // Inspect, but never split, the passes chosen above. A checkpoint just before the client's boundary is
  // usable even when the following message changes; inserting a short pass here could change the math.
  Session::Anchor anchor = Session::Anchor::None;
  if (pos_ > result_.usage.reused_tokens) {
    const auto mark = std::lower_bound(req_.cache_prefixes.begin(), req_.cache_prefixes.end(), pos_);
    if (pos_ <= req_.system_end && req_.system_end < end) anchor = Session::Anchor::System;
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
  if (checkpoint_due_ || anchor != Session::Anchor::None || before_last) {
    if (!vision::inside_media_span(req_.media_spans, pos_)) {
      s_->advanced(prompt, pos_, media);
      const bool share = pos_ <= req_.share_system_prefix && req_.share_system_prefix < end;
      s_->take_checkpoint(prompt, pos_, (checkpoint_due_ && due_keep_) || (tail_keep && tail_here), anchor, share,
                          media);
    } else if (checkpoint_due_ && crossed_cut_ >= 0) {
      // Pass ended inside a MediaSpan, but its intra-pass snapshot sits at crossed_cut_ (outside any span).
      s_->take_checkpoint(prompt, pos_, due_keep_, anchor, false, media);
    }
    checkpoint_due_ = false;
    crossed_cut_ = -1;
  }
  if (tail_keep && tail_start_ > 0) s_->touch_checkpoint(prompt, tail_start_, true, false, media);
  const bool sample = last && !req_.prefill_only;
  // Never let the backend's implicit intra-pass snapshot land inside a MediaSpan: walk backward to an aligned
  // position outside all spans, or suppress intra-pass snapshotting so checkpoint_prompt_end() captures `end`.
  int snap_pos = crossed;
  if (align > 1 && api_->prefill_snapshot && snap_pos < 0 && !req_.media_spans.empty()) {
    const int nat = end / align * align;
    if (nat >= pos_ && nat < end && vision::inside_media_span(req_.media_spans, nat)) {
      int b = nat - align;
      while (b >= pos_ && vision::inside_media_span(req_.media_spans, b)) b -= align;
      // (no further back than the session's rings keep a snapshot's window: seq_limits)
      snap_pos = (b > 0 && b >= pos_ && end - b <= e_->pass_limits(*s_).max_snap_lag) ? b : FLYX_PREFILL_SNAP_NONE;
    }
  }
  if (align > 1 && api_->prefill_snapshot && api_->prefill_snapshot(s_->seq(), snap_pos) != 0)
    return fail(std::string("prefill_snapshot: ") + api_->last_error(), true);
  const bool multimodal = !req_.media_spans.empty() || !req_.prompt_embed_rows.empty() || req_.has_mrope;
  // Time a fresh prompt's first full-width pass before reporting progress or yielding to the scheduler.
  std::optional<uint64_t> epoch;
  if (wait && pos_ == 0 && !multimodal && api_->ready && end == e_->active_prefill_chunk(*s_)) {
    e_->while_sole_generation([&] {
      if (e_->can_time_borrow_pass(*s_, end)) epoch = e_->generation_epoch();
    });
  }
  std::optional<ShadowPassStart> shadow_sub;
  if (plan::use_new_planner() && shadowed_ && !multimodal && end > pos_) {
    shadow_sub =
        e_->begin_shadow_pass_timing(*s_, pos_, end - pos_, prefill_borrowed_, shadow_.shadow_version);
  }
  const bool trace_prefill_pass = use_request_prefill_plan && step4_prefill_trace_active_;
  const double step4_pass_t0 = trace_prefill_pass ? os::now_ms() : 0.0;
  const double submitted = (epoch || shadow_sub) ? os::now_ms() : 0;
  flyx_plan* active_pf_plan = use_unified_prefill ? unified_handle
                              : use_request_prefill_plan ? step4_prefill_handle_
                                                         : e_->active_prefill_plan(*s_);
  if (!active_pf_plan) return fail("prefill refused: no lowered prefill plan handle", false);
  if (!use_unified_prefill) {
    resource_lock.lock();
    std::string publish_err;
    if (!e_->publish_prefill_resource_plan(*s_, end - pos_, pos_, use_request_prefill_plan ? &step4_prefill_plan_ : nullptr,
                                           &publish_err, n_))
      return fail(publish_err, false);  // F-12: a refused resource plan fails the request, never stale lists
  }
  if (use_unified_prefill) {
    unified_prefill_pass_t0_ = os::now_ms();
    unified_prefill_pass_rows_ = end - pos_;
    unified_prefill_pass_pos_ = pos_;
    unified_prefill_timing_pending_ = true;
  }
  bool waited_for_pass = false;
  if (!multimodal) {
    ++shadow_passes_;
    const int prefill_rc =
        api_->prefill(active_pf_plan, s_->seq(), prompt.data() + pos_, end - pos_, sample ? &g_ : nullptr);
    if (resource_lock.owns_lock()) resource_lock.unlock();
    if (prefill_rc != 0)
      return fail(std::string("prefill: ") + api_->last_error(), true);
    if (epoch) {
      int ready = 0;
      while ((ready = api_->ready(s_->seq())) == 0) os::sleep_us(50);
      waited_for_pass = true;
      const double elapsed = os::now_ms() - submitted;
      if (ready > 0) e_->while_sole_generation([&] {
        if (e_->generation_epoch() == *epoch) e_->note_pass_time(end - pos_, elapsed);
      });
      if (shadow_sub && ready > 0) {
        if (auto pt = e_->finish_shadow_pass_timing(*shadow_sub, elapsed)) {
          shadow_.pass_timings.push_back(std::move(*pt));
        }
      }
    } else if (shadow_sub) {
      if (wait || !api_->ready) {
        int ready = 1;
        if (api_->ready) {
          while ((ready = api_->ready(s_->seq())) == 0) os::sleep_us(50);
          waited_for_pass = true;
        }
        const double elapsed = os::now_ms() - submitted;
        if (ready > 0) {
          if (auto pt = e_->finish_shadow_pass_timing(*shadow_sub, elapsed)) {
            shadow_.pass_timings.push_back(std::move(*pt));
          }
        }
      } else {
        pending_shadow_pass_.sub = std::move(*shadow_sub);
        pending_shadow_pass_.submitted_ms = submitted;
        pending_shadow_pass_.active = true;
      }
    }
  } else {
    if (!api_->prefill_ex) return fail("backend does not support multimodal prefill", true);
    flyx_prefill_input in{};
    in.tokens = prompt.data() + pos_;
    in.n = end - pos_;
    std::vector<int32_t> local_rows;
    if (!req_.prompt_embed_rows.empty()) {
      const auto lo = std::lower_bound(req_.prompt_embed_rows.begin(), req_.prompt_embed_rows.end(), pos_);
      const auto hi = std::lower_bound(lo, req_.prompt_embed_rows.end(), end);
      if (lo != hi) {
        const size_t first_idx = size_t(lo - req_.prompt_embed_rows.begin());
        local_rows.reserve(size_t(hi - lo));
        for (auto it = lo; it != hi; ++it) local_rows.push_back(*it - pos_);
        in.embeds = req_.prompt_embeds.data() + first_idx * size_t(e_->model().desc().hidden);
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
          (align <= 1 || snap_pos == FLYX_PREFILL_SNAP_NONE)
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
    ++shadow_passes_;
    const int prefill_rc = api_->prefill_ex(active_pf_plan, s_->seq(), &in, sample ? &g_ : nullptr);
    if (resource_lock.owns_lock()) resource_lock.unlock();
    if (prefill_rc != 0)
      return fail(std::string("prefill_ex: ") + api_->last_error(), true);
  }
  if (trace_prefill_pass) {
    step4_trace_prefill_pick();
    const size_t pass_index = step4_prefill_pass_idx_ - 1;
    const auto& prices = step4_prefill_trace_.priced_pass_ms_list;
    const double step4_pass_priced_ms = pass_index < prices.size() ? prices[pass_index] : 0.0;
    const char* call_name = multimodal ? "prefill_ex" : "prefill";
    if (!last) {
      if (!waited_for_pass && api_->ready) {
        while (api_->ready(s_->seq()) == 0) os::sleep_us(50);
      }
      const double pass_ms = std::max(0.0, os::now_ms() - step4_pass_t0);
      exec::ExecutorPassOutcome po;
      po.context_pos = pos_;
      po.rows = end - pos_;
      po.width = step4_prefill_plan_.rows_per_pass;
      po.cold_path = plan::plan_cold_path(step4_prefill_plan_);
      po.order = step4_prefill_plan_.order;
      po.backend_call = call_name;
      po.actual_ms = pass_ms;
      po.priced_ms = step4_pass_priced_ms;
      step4_prefill_trace_.pass_outcomes.push_back(std::move(po));
    } else {
      step4_last_pass_pending_ = true;
      step4_last_pass_start_ms_ = step4_pass_t0;
      step4_last_pass_pos_ = pos_;
      step4_last_pass_rows_ = end - pos_;
      step4_last_pass_priced_ms_ = step4_pass_priced_ms;
      step4_last_pass_call_ = call_name;
    }
  }
  const int pass_rows = end - pos_;
  s_->prefilled(pos_, end);
  pos_ = end;
  if (req_.on_prefill) req_.on_prefill(pos_, n_);
  if (!last) {
    checkpoint_due_ = crossed >= 0 || (cut_ < cuts_.size() && cuts_[cut_] == pos_);
    crossed_cut_ = crossed;
    due_keep_ = (crossed >= 0 ? crossed : pos_) == keep_;
    return true;
  }
  // The question's checkpoint, kept through the tool calls that follow it, is the one taken at the prompt's end where
  // the last pass crossed the question's end, or where the question ends with the prompt (no generation prompt after
  // it: the next question's prompt differs from this conversation right there).
  end_keep_ = (crossed >= 0 && crossed == keep_) || keep_ == n_;
  s_->advanced(prompt, n_, media);
  if (tail_start_ >= 0) s_->round_tail(tail_start_, n_);
  // The prompt's n-grams go into the lookup drafter's index while the device runs this pass, so that the reply's
  // first round does not wait for the index.  Not behind a pass of a round's rows, which is over sooner than a long
  // prompt is indexed, nor behind a pass that is over already (a backend whose prompt passes end with the host
  // waiting for them): there it would hold the first token back, and the first round indexes the prompt instead.
  if (!req_.prefill_only && pass_rows > FLYX_MAX_ROWS && api_->ready) {
    const int pass_over = api_->ready(s_->seq());
    // (ready() hands over the pass's failure, a cold expert's too, only once: the first read would not see it again.)
    if (pass_over < 0) return fail(std::string("prefill: ") + api_->last_error(), true);
    if (pass_over == 0) rounds_configured().index(s_->tokens(), lookup_rounds());
  }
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
    // A stop string inside these tokens ends the reply, whatever else did.
    if (!reply_.stop_string().empty()) finish_ = FLYX_FINISH_STOP;
    if (reply_.refused()) s_->cancel();
  }
  if (!finish_ && cancelled()) finish_ = FLYX_FINISH_CANCEL;
  if (!finish_ && r.stopped) finish_ = FLYX_FINISH_LENGTH;  // limit or context end
  return !finish_;
}

bool Generation::checkpoint_prompt_end() {
  // A checkpoint at the end of the prompt (nothing in flight now): a retry
  // with an edited reply, or a client that rewrites the reply, starts here. The backend keeps the last multiple of
  // its alignment the prompt reaches; when the last pass crossed the kept cut, that is it.
  // A follow-up can reuse a long decoded tail. Its end-of-prefill checkpoint can now own those staged
  // KV pages and a restorable recurrent state. Short continuations keep their usual cheap checkpoint.
  const auto* media = req_.media_spans.empty() ? nullptr : &req_.media_spans;
  // The last pass computed as a round: its start is the prompt's restore point (prefill()).  The checkpoint at the
  // end, its pre-head vector for the same prompt again (Session::round_tail), only where the backend replays a head;
  // one that fails fails as any other.
  if (tail_start_ >= 0)
    return !api_->replay_head || s_->take_checkpoint(req_.prompt, n_, end_keep_, Session::Anchor::None, false, media);
  if (replayed_first_) {
    if (s_->touch_checkpoint(req_.prompt, n_, end_keep_, /*require_head=*/true, media)) return true;
    if (n_ % e_->prefill_align() != 0) return true;
  }
  const bool crossed_interval = n_ / kAnchorTokens > result_.usage.reused_tokens / kAnchorTokens;
  return s_->take_checkpoint(req_.prompt, n_, end_keep_,
                             s_->disk_cache() && crossed_interval ? Session::Anchor::Prefix : Session::Anchor::None,
                             false, media);
}

RoundChooser& Generation::rounds_configured() {
  RoundChooser& rounds = s_->rounds();
  if (!rounds.configured())
    rounds.configure(&e_->widths(), &e_->round_drafters(), &e_->round_ms(), &e_->lookup_widths(), &e_->round_trunks(),
                     &e_->lookup_ms(), &e_->adaptive_checkpoints(), &e_->round_ms_per_token(), e_->round_ms_at(),
                     e_->round_tokens(), e_->round_costs(), e_->lookup_costs());
  return rounds;
}

// Not for the reference of grammar tests (it masks every round's first token, one round at a time) nor in a
// measurement's fixed cycle of rounds.
bool Generation::lookup_rounds() const {
  return e_->options().lookup && !(req_.grammar && req_.grammar_reference) && e_->options().cycle.empty();
}

bool Generation::finish_prefill() {
  if (cancelled()) clear_pending_shadow_pass();
  else complete_pending_shadow_pass();
  if (req_.prefill_only) {
    // No ring entry was requested. Capturing the end checkpoint waits for the last prefill pass.
    // The checkpoint copies the prompt's K/V and ShortConv state, which the paged prefill released
    // per visit: publish the decode plan (resident pins filled from the write-backs) first. A fully
    // reused prompt ran no prefill (its pins are already resident with the live state).
    if (result_.usage.reused_tokens < n_) {
      std::string dec_err;
      if (unified_active_) {
        if (!unified_ensure_decode_home(&dec_err)) return fail(dec_err, false);
      } else if (!e_->ensure_decode_resource_plan(&dec_err)) {
        return fail(dec_err, false);
      }
    }
    if (!checkpoint_prompt_end()) return fail("could not checkpoint the prefilled prompt", true);
    step4_complete_pending_last_pass();
    if (!step4_finish_prefill_return() || !e_->end_prefill_borrow(*s_, request_started_)) {
      std::string iso_why;
      (void)e_->borrow_isolated(&iso_why);
      if (request_started_ && s_->seq()) {
        api_->request_boundary(s_->seq(), 0);
        request_started_ = false;
      }
      s_->discard_after_isolation(iso_why);
      return fail(iso_why, false);
    }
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
  step4_complete_pending_last_pass();
  s_->record(r, -2);
  if (rejected(r, false) >= 0) return fail("the first token does not fit the reply's grammar", true);
  // Free the temporary wide workspace and restore borrowed expert pages before decode begins so decode runs at full
  // base residency; include the return time honestly in prefill_ms rather than decode_ms.
  if (e_->owns_prefill_borrow(*s_) || e_->owns_forced_shape(*s_)) {
    if (!e_->end_prefill_borrow(*s_, request_started_)) {
      std::string iso_why;
      (void)e_->borrow_isolated(&iso_why);
      if (request_started_ && s_->seq()) {
        api_->request_boundary(s_->seq(), 0);
        request_started_ = false;
      }
      s_->discard_after_isolation(iso_why);
      return fail(iso_why, false);
    }
    result_.plan.experts = e_->plan_facts(s_->plan()).experts;
  }
  const bool observe_prefill = step4_prefill_picked_;
  if (!step4_finish_prefill_return(/*publish_now=*/false)) {
    std::string iso_why;
    (void)e_->borrow_isolated(&iso_why);
    if (request_started_ && s_->seq()) {
      api_->request_boundary(s_->seq(), 0);
      request_started_ = false;
    }
    s_->discard_after_isolation(iso_why);
    return fail(iso_why, false);
  }
  {
    std::string dec_err;
    // Prefill released each visit's K/V after its visit; the checkpoint below and every round read
    // them again. Transition to the canonical steady decode layout R_home(n_) via the unified loop
    // (or legacy ensure_decode_resource_plan when unified loop is inactive) so its cost rides in prefill_ms.
    if (unified_active_) {
      if (result_.usage.reused_tokens < n_) {
        e_->ingest_router_hits(/*is_decode=*/false);
      }
      if (!unified_ensure_decode_home(&dec_err)) return fail(dec_err, false);
    } else if (!e_->ensure_decode_resource_plan(&dec_err)) {
      return fail(dec_err, false);
    }
  }
  result_.plan.experts = e_->plan_facts(s_->plan()).experts;
  result_.usage.prefill_ms = os::now_ms() - started_ms_;
  const bool multimodal = !req_.media_spans.empty() || !req_.prompt_embed_rows.empty() || req_.has_mrope;
  if (!multimodal && !prefill_borrowed_ && result_.usage.reused_tokens == 0 && !replayed_first_ && tail_start_ < 0 &&
      n_ <= s_->plan().layout.device_positions) {
    e_->observe_prefill_compute(n_, result_.usage.prefill_ms);
  }
  // The first token goes out before the checkpoint: nothing is in flight until the rounds below, so the checkpoint
  // takes the same state after it, and its copies (and a slot's first use: pinning its host memory, ~30 ms on the
  // 27B) stay off the time to the first token.
  const bool more = deliver(r);
  step4_publish_prefill_result(observe_prefill);
  checkpoint_prompt_end();
  decoding_ms_ = os::now_ms();

  // Rounds.  Which one to launch, and how many may be in flight, is the
  // session's RoundChooser's to say (core/speculation/chooser.h).
  // Bit-exact output hides a chooser running on stand-in costs (all widths 1.0 ms: every round the widest), so fail
  // loudly in debug builds where the load did not time the rounds it may choose (Engine::time_load_rounds).
  assert(e_->round_costs_timed() && "speculation chooser entered with untimed round costs");
  RoundChooser& rounds = rounds_configured();
  // The reference for grammar tests masks every round's first token, one round at a time.
  every_ = req_.grammar && req_.grammar_reference;
  const std::vector<size_t>& cycle = e_->options().cycle;
  if (!cycle.empty()) rounds.cycle(cycle);  // a measurement's rounds, from the reply's first on
  // Wide lookup rounds only without penalties, relaxed acceptance or a grammar: their head chooses plain rows.
  const bool wide = !req_.grammar && g_.presence_penalty == 0.f && g_.frequency_penalty == 0.f &&
                    g_.accept_min_p <= 0.f && g_.accept_typical <= 0.f;
  const bool adaptive = e_->options().adaptive && !every_ && g_.accept_min_p <= 0.f && g_.accept_typical <= 0.f;
  rounds.begin(lookup_rounds(), wide, adaptive);
  in_flight_ = 0;
  read_ms_ = 0;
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

void Generation::prepare_round(const RoundChoice& round, bool masked, bool again, flyx_gen_params* params,
                               flyx_plan** plan) {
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
  if (round.adaptive && !masked) {
    if (flyx_plan* ap = e_->adaptive_plan(round.drafter)) {
      if (const flyx_stop_policy* sp = s_->rounds().stop_policy(round.drafter)) {
        params->stop_policy = sp;
        *plan = ap;
        return;
      }
    }
  }
  *plan = e_->round_plan(round.index);
}

bool Generation::step4_prepare_prefill_once(int align, const flyx_seq_limits& lim) {
  const int remaining_rows = std::max(1, n_ - pos_);
  const plan::WorkKey key = plan::make_single_key(remaining_rows, s_->plan_session_id());
  const plan::SessionKv kv[] = {{key.session, pos_}};
  plan::SplitInput split_in;
  split_in.rules.max_rows = lim.max_rows;
  split_in.rules.max_snap_lag = lim.max_snap_lag;
  split_in.rules.align = align;
  split_in.rules.base_chunk = e_->prefill_base();
  split_in.rules.fresh_cut = fresh_.cut;
  split_in.rules.fresh_last = fresh_.last;
  if (cut_ < cuts_.size()) {
    split_in.cuts = std::span<const int>(cuts_.data() + cut_, cuts_.size() - cut_);
  }
  split_in.has_prefill_snapshot = (api_->prefill_snapshot != nullptr);
  // Rounds after the prefill's token: g_.limit is the last position (n_ + max_new_ - 1), and each of the
  // max_new_ - 1 later tokens takes one round (255 for -n 256, as the bench's rounds count shows).
  split_in.expected_decode_tokens = req_.prefill_only ? 0 : std::max(0, g_.limit - n_);
  split_in.uniform_decode_experts = req_.uniform_decode_experts;

  step4_prefill_trace_active_ = false;
  step4_prefill_trace_ = exec::UnitTraceRecord{};
  step4_last_pass_pending_ = false;
  step4_prefill_owns_handle_ = false;
  const bool trace_on = e_->plan_trace_writer() && e_->plan_trace_writer()->enabled();
  const uint64_t unit_id = e_->step4_next_unit_id();
  const double plan_start = os::now_ms();
  const auto res = e_->pick_step4_unit_plan(key, step4_pick_scratch_, unit_id, 0, &split_in,
                                            nullptr, /*trace_success=*/false, /*plain_decode_graph=*/false, {kv}, s_->seq());
  const double plan_ms = os::now_ms() - plan_start;
  result_.plan_ms += plan_ms;
  if (!res.picked.plan) {
    std::string why = std::string("new planner prefill refused: ") + plan::no_plan_reason_name(res.picked.no_plan);
    for (const auto& ev : step4_pick_scratch_.evaluated) {
      if (!ev.ok && !ev.missing.empty()) {
        why += ": " + ev.missing;
        break;
      }
    }
    return fail(why, false);
  }
  if (req_.uniform_decode_experts && res.picked.plan->decode_layers.empty())
    return fail("new planner prefill could not price a uniform decode placement", false);
  if (trace_on) {
    step4_prefill_trace_active_ = true;
    step4_prefill_trace_.unit_id = unit_id;
    step4_prefill_trace_.plan_ms = plan_ms;
    step4_prefill_trace_pick_.emplace(PrefillTracePick{res, key, kv[0], split_in});
  }
  step4_prefill_plan_ = *res.picked.plan;

  // Materialize exact winner_split pass widths (never silently revert to session width).
  step4_prefill_passes_.clear();
  step4_prefill_pass_idx_ = 0;
  int split_sum = 0;
  for (const auto& run : step4_pick_scratch_.winner_split.runs) {
    if (run.width <= 0 || run.count <= 0) {
      return fail("new planner prefill refused: winner_split contains non-positive pass", false);
    }
    for (int k = 0; k < run.count; ++k) {
      step4_prefill_passes_.push_back(run.width);
      split_sum += run.width;
    }
  }
  if (step4_prefill_passes_.empty() || split_sum != remaining_rows) {
    return fail("new planner prefill refused: winner_split rows (" + std::to_string(split_sum) +
                    ") != prompt rows (" + std::to_string(remaining_rows) + ")",
                false);
  }

  if (step4_prefill_plan_.sub_rows > 0) {
    ShapeMoveReport move;
    std::string why;
    const double start = os::now_ms();
    if (!e_->begin_planned_shape(*s_, step4_prefill_plan_, &step4_prefill_handle_, &move, &why)) {
      return fail("new planner could not apply the selected shape: " + why, false);
    }
    step4_prefill_explicit_ = true;
    step4_prefill_picked_ = true;
    step4_prefill_trace_.actual_move_out_ms = os::now_ms() - start;
    step4_prefill_trace_.actual_weight_bytes_out = move.bytes_to_host();
    step4_prefill_trace_.move_out_by_kind = move;
    return true;
  }

  const auto active_cand = e_->new_planner_active_candidate();
  const int cur_experts = plan::plan_min_resident_experts(active_cand.placement);
  step4_prefill_handle_ = nullptr;
  step4_prefill_loan_ = false;
  // The scalar names the most experts any layer keeps (as the backend's observation does); the per-layer counts below
  // say each layer's own.
  const int prefill_tgt_experts = plan::plan_max_resident_experts(step4_prefill_plan_);
  const bool prefill_has_residency_moves = std::any_of(
      step4_prefill_plan_.moves_before.steps.begin(), step4_prefill_plan_.moves_before.steps.end(),
      [](const plan::MoveStep& st) {
        return st.action == plan::MoveStep::Action::drop_experts ||
               st.action == plan::MoveStep::Action::bring_in_experts ||
               st.action == plan::MoveStep::Action::drop_dense_layer ||
               st.action == plan::MoveStep::Action::bring_in_dense_layer;
      });
  if (prefill_has_residency_moves) {
    // Drain submitted work and enter the sole-request prefill quiescence barrier before moving.
    if (s_->seq() && api_->ready) {
      while (api_->ready(s_->seq()) == 0) os::sleep_us(50);
    }
    const bool another_open =
        (e_->generations() > 1) ||
        (request_started_ && api_->request_boundary && s_->seq() && api_->request_boundary(s_->seq(), 2) != 0);
    const bool is_loan = std::any_of(
        step4_prefill_plan_.moves_before.steps.begin(), step4_prefill_plan_.moves_before.steps.end(),
        [](const plan::MoveStep& st) {
          return st.action == plan::MoveStep::Action::drop_experts ||
                 st.action == plan::MoveStep::Action::drop_dense_layer;
        });
    step4_prefill_r0_experts_ = cur_experts;
    step4_prefill_r0_rows_ =
        active_cand.placement.rows_per_pass > 0 ? active_cand.placement.rows_per_pass : e_->prefill_base();
    Engine::NewPlannerReplaceRequest rreq;
    rreq.gpu_experts_per_layer = prefill_tgt_experts;
    rreq.layer_residency = e_->new_planner_residency_of_plan(step4_prefill_plan_);
    rreq.rows_per_pass = step4_prefill_plan_.rows_per_pass;
    rreq.own_row_buffers = step4_prefill_plan_.own_row_buffers;
    rreq.in_place = true;
    rreq.move_requested = true;
    rreq.another_request_open = another_open;
    rreq.return_bytes = res.picked.return_fence_bytes;
    if (is_loan) {
      rreq.borrow_target = std::string("borrow");
      if (step4_prefill_plan_.own_row_buffers) rreq.loan_exec_plan = step4_prefill_plan_;
      rreq.why = "step4 prefill loan";
    } else {
      rreq.why = "step4 prefill";
    }
    flyx_memory_info before_move{};
    const bool observe_move = step4_prefill_trace_active_ && api_->memory &&
                              api_->memory(e_->bmodel(), &before_move) == 0;
    const double mv_t0 = step4_prefill_trace_active_ ? os::now_ms() : 0.0;
    const auto rres = e_->plan_replace(*s_, rreq);
    if (step4_prefill_trace_active_) {
      const double mv_ms = std::max(0.0, os::now_ms() - mv_t0);
      step4_prefill_trace_.actual_move_out_ms += mv_ms;
      if (flyx_memory_info after_move{}; observe_move && api_->memory(e_->bmodel(), &after_move) == 0) {
        step4_prefill_trace_.actual_weight_bytes_out = before_move.weights > after_move.weights
            ? before_move.weights - after_move.weights : after_move.weights - before_move.weights;
      }
      step4_prefill_trace_.residency_calls.push_back(exec::ExecutorResidencyCall{
          prefill_tgt_experts, rres.relayout_bytes, 0, mv_ms,
          rres.status == plan::ApplyStatus::applied ? 0 : 1, rres.published_quote_id, rres.status});
    }
    if (rres.status == plan::ApplyStatus::isolated) {
      if (request_started_ && s_->seq()) {
        api_->request_boundary(s_->seq(), 0);
        request_started_ = false;
      }
      s_->discard_after_isolation(rres.reason);
      return fail("new planner prefill replace isolated: " + rres.reason, false);
    }
    if (rres.status != plan::ApplyStatus::applied) {
      return fail("new planner prefill replace refused: " + rres.reason, false);
    }
    step4_prefill_moved_ = rres.moved;
    step4_prefill_loan_ = is_loan;
    if (rres.loan_plan) step4_prefill_handle_ = rres.loan_plan;
  }
  if (!step4_prefill_handle_) {
    std::string low_err;
    const double low_t0 = (step4_prefill_trace_active_ && step4_prefill_plan_.own_row_buffers) ? os::now_ms() : 0.0;
    step4_prefill_handle_ =
        e_->step4_get_or_lower_prefill_plan(step4_prefill_plan_, step4_prefill_plan_.rows_per_pass, &low_err);
    if (!step4_prefill_handle_) {
      if (step4_prefill_moved_ || step4_prefill_loan_) (void)step4_finish_prefill_return();
      return fail(low_err.empty() ? "new planner prefill lowering failed" : low_err, false);
    }
    if (step4_prefill_plan_.own_row_buffers) {
      step4_prefill_owns_handle_ = true;
      if (step4_prefill_trace_active_) {
        step4_prefill_trace_.actual_move_out_ms += std::max(0.0, os::now_ms() - low_t0);
      }
    }
  }
  step4_prefill_picked_ = true;
  return true;
}

void Generation::step4_trace_prefill_pick() {
  if (!step4_prefill_trace_pick_) return;
  // Retain the lookup's price snapshot and use its scratch before the first
  // decode lookup. Format the record while the submitted prefill runs.
  const auto& pick = *step4_prefill_trace_pick_;
  e_->step4_trace_unit_pick(pick.result, pick.key, pick.split, step4_pick_scratch_, step4_prefill_trace_,
                            {std::span<const plan::SessionKv>(&pick.kv, 1)});
  step4_prefill_trace_pick_.reset();
}

void Generation::step4_complete_pending_last_pass() {
  if (!step4_prefill_trace_active_ || !step4_last_pass_pending_) return;
  const double pass_ms = std::max(0.0, os::now_ms() - step4_last_pass_start_ms_);
  exec::ExecutorPassOutcome po;
  po.context_pos = step4_last_pass_pos_;
  po.rows = step4_last_pass_rows_;
  po.width = step4_prefill_plan_.rows_per_pass;
  po.cold_path = plan::plan_cold_path(step4_prefill_plan_);
  po.order = step4_prefill_plan_.order;
  po.backend_call = step4_last_pass_call_;
  po.actual_ms = pass_ms;
  po.priced_ms = step4_last_pass_priced_ms_;
  step4_prefill_trace_.pass_outcomes.push_back(std::move(po));
  step4_last_pass_pending_ = false;
}

bool Generation::step4_finish_prefill_return(bool publish_now) {
  bool ok = true;
  flyx_memory_info before_return{};
  const bool observe_return = step4_prefill_trace_active_ && (step4_prefill_loan_ || step4_prefill_moved_) &&
                              api_->memory && api_->memory(e_->bmodel(), &before_return) == 0;
  const double ret_t0 = step4_prefill_trace_active_ ? os::now_ms() : 0.0;
  bool did_return = false;
  if (step4_prefill_explicit_) {
    step4_prefill_explicit_ = false;
    did_return = true;
    if (step4_last_pass_pending_) {
      while (api_->ready && api_->ready(s_->seq()) == 0) os::sleep_us(50);
      step4_complete_pending_last_pass();
    }
    ShapeMoveReport move;
    std::string why;
    const auto decode_layers = publish_now ? std::span<const plan::LayerPlan>{}
                                           : std::span<const plan::LayerPlan>(step4_prefill_plan_.decode_layers);
    ok = e_->end_planned_shape(*s_, step4_prefill_handle_, decode_layers, &move, &why);
    step4_planned_decode_ = ok && !decode_layers.empty();
    step4_prefill_trace_.move_back_by_kind = move;
    step4_prefill_trace_.actual_weight_bytes_back = move.bytes_to_device();
    if (!ok) log::error("flyx: planned shape return refused: %s", why.c_str());
    step4_prefill_handle_ = nullptr;
  } else if (step4_planned_decode_) {
    step4_planned_decode_ = false;
    ShapeMoveReport move;
    std::string why;
    ok = e_->end_planned_shape(*s_, nullptr, {}, &move, &why);
    if (auto* trace = e_->plan_trace_writer(); trace && trace->enabled()) {
      constexpr const char* kinds[] = {"dense_layer", "embed", "head", "routed_expert"};
      nlohmann::json by_kind = nlohmann::json::object();
      for (int k = 0; k < FLYX_WEIGHT_KINDS; ++k) {
        by_kind[kinds[k]] = {{"to_host_bytes", move.to_host[k].bytes}, {"to_host_ms", move.to_host[k].ms},
                             {"to_device_bytes", move.to_device[k].bytes}, {"to_device_ms", move.to_device[k].ms}};
      }
      trace->write_raw_line(nlohmann::json{{"type", "post_decode_restore"}, {"generation_id", step4_gen_id_},
                                          {"ok", ok}, {"wall_ms", move.wall_ms}, {"call_ms", move.call_ms},
                                          {"by_kind", by_kind}}.dump());
    }
    if (!ok) log::error("flyx: post-decode placement restore refused: %s", why.c_str());
  } else if (step4_prefill_loan_) {
    did_return = true;
    step4_prefill_loan_ = false;
    step4_prefill_moved_ = false;
    step4_prefill_owns_handle_ = false;
    step4_prefill_handle_ = nullptr;
    if (s_ && s_->seq() && api_->ready) {
      while (api_->ready(s_->seq()) == 0) os::sleep_us(50);
    }
    const bool another_open =
        (e_->generations() > 1) ||
        (request_started_ && api_->request_boundary && s_ && s_->seq() && api_->request_boundary(s_->seq(), 2) != 0);
    const auto sres = e_->settle_replace_return(another_open);
    if (sres.status == plan::ApplyStatus::isolated) ok = false;
  } else if (step4_prefill_moved_) {
    did_return = true;
    step4_prefill_moved_ = false;
    if (step4_prefill_owns_handle_ && step4_prefill_handle_) {
      if (s_ && s_->seq() && api_->ready) {
        while (api_->ready(s_->seq()) == 0) os::sleep_us(50);
      }
      if (api_ && api_->plan_free) api_->plan_free(step4_prefill_handle_);
      step4_prefill_owns_handle_ = false;
      step4_prefill_handle_ = nullptr;
    }
    if (s_ && s_->seq()) {
      if (api_->ready) {
        while (api_->ready(s_->seq()) == 0) os::sleep_us(50);
      }
      const bool another_open =
          (e_->generations() > 1) ||
          (request_started_ && api_->request_boundary && api_->request_boundary(s_->seq(), 2) != 0);
      Engine::NewPlannerReplaceRequest back_req;
      back_req.gpu_experts_per_layer = step4_prefill_r0_experts_;
      back_req.rows_per_pass = step4_prefill_r0_rows_;
      back_req.in_place = true;
      back_req.move_requested = false;
      back_req.another_request_open = another_open;
      back_req.why = "step4 prefill return to R0";
      const auto bres = e_->plan_replace(*s_, back_req);
      if (bres.status == plan::ApplyStatus::isolated) {
        ok = false;
      } else if (bres.status == plan::ApplyStatus::return_later && !another_open) {
        const auto sres = e_->settle_replace_return(false);
        if (sres.status == plan::ApplyStatus::isolated) ok = false;
      }
    } else {
      const auto sres = e_->settle_replace_return(e_->generations() > 1);
      if (sres.status == plan::ApplyStatus::isolated) ok = false;
    }
  } else if (step4_prefill_owns_handle_ && step4_prefill_handle_) {
    did_return = true;
    if (s_ && s_->seq() && api_->ready) {
      while (api_->ready(s_->seq()) == 0) os::sleep_us(50);
    }
    if (api_ && api_->plan_free) api_->plan_free(step4_prefill_handle_);
    step4_prefill_owns_handle_ = false;
    step4_prefill_handle_ = nullptr;
  }
  if (step4_prefill_trace_active_) {
    ResidencyFacts observed;
    if (ok && !publish_now && e_->shape_executor().residency_facts(&observed, nullptr)) {
      step4_prefill_trace_.decode_residency = std::move(observed.current);
      step4_prefill_trace_.decode_pinned_process_bytes = observed.pinned_process_bytes;
    }
    if (flyx_memory_info after_return{}; observe_return && api_->memory(e_->bmodel(), &after_return) == 0) {
      step4_prefill_trace_.actual_weight_bytes_back = after_return.weights > before_return.weights
          ? after_return.weights - before_return.weights : before_return.weights - after_return.weights;
    }
    if (step4_last_pass_pending_) {
      if (s_ && s_->seq() && api_->ready) {
        while (api_->ready(s_->seq()) == 0) os::sleep_us(50);
      }
      step4_complete_pending_last_pass();
    }
    if (did_return) {
      step4_prefill_trace_.actual_move_back_ms += std::max(0.0, os::now_ms() - ret_t0);
    }
    double pass_sum = 0.0;
    for (const auto& po : step4_prefill_trace_.pass_outcomes) pass_sum += po.actual_ms;
    if (pass_sum <= 0.0 && result_.usage.prefill_ms > 0.0) {
      pass_sum = std::max(
          0.0, result_.usage.prefill_ms - result_.plan_ms - step4_prefill_trace_.actual_move_out_ms -
                   step4_prefill_trace_.actual_move_back_ms);
    }
    step4_prefill_trace_.actual_pass_ms = pass_sum;
    step4_prefill_trace_.actual_total_ms =
        step4_prefill_trace_.actual_move_out_ms + pass_sum + step4_prefill_trace_.actual_move_back_ms;
  }
  if (publish_now || !ok) step4_publish_prefill_result(step4_prefill_picked_);
  if (step4_prefill_picked_) {
    step4_prefill_picked_ = false;
    step4_prefill_passes_.clear();
    step4_prefill_pass_idx_ = 0;
    step4_prefill_handle_ = nullptr;
    step4_prefill_owns_handle_ = false;
  }
  return ok;
}

void Generation::step4_publish_prefill_result(bool observe) {
  step4_write_prefill_trace();
  if (observe) {
    const int rows = std::max(0, n_ - result_.usage.reused_tokens);
    e_->step4_record_prefill_observation(rows, result_.usage.prefill_ms, step4_prefill_plan_);
  }
}

void Generation::step4_write_prefill_trace() {
  if (!step4_prefill_trace_active_) return;
  step4_trace_prefill_pick();
  e_->step4_write_unit_trace(step4_prefill_trace_);
  step4_prefill_trace_active_ = false;
  step4_prefill_trace_ = exec::UnitTraceRecord{};
}

void Generation::step4_flush_decode_cache() {
  for (int i = 0; i < FLYX_MAX_IN_FLIGHT; ++i) {
    if (step4_launched_has_trace_[i]) {
      step4_launched_has_trace_[i] = false;
      e_->step4_write_unit_trace(step4_launched_trace_[i]);
      step4_launched_trace_[i] = exec::UnitTraceRecord{};
    }
  }
  e_->step4_flush_round_distribution();
  if (step4_decode_cache_.empty()) return;
  if (auto* tw = e_->plan_trace_writer(); tw && tw->enabled()) {
    for (const auto& entry : step4_decode_cache_) {
      exec::DecodeReuseTraceRecord rec;
      rec.generation_id = step4_gen_id_;
      rec.first_lookup_unit_id = entry.first_lookup_unit_id;
      rec.prices_generation = entry.prices_generation;
      rec.rows = entry.rows;
      rec.reuse_count = entry.reuse_count;
      rec.chosen_plan = entry.plan;
      rec.priced_total_ms = entry.priced_total_ms;
      rec.actual_total_ms_sum = entry.actual_ms_sum;
      rec.actual_min_ms = entry.actual_min_ms;
      rec.actual_max_ms = entry.actual_max_ms;
      tw->write_decode_reuse(rec);
    }
  }
  step4_decode_cache_.clear();
}

bool Generation::step4_pick_decode_plan(const RoundChoice& round, bool plain_decode_graph, plan::OffloadPlan* out_plan,
                                        exec::UnitTraceRecord* trace_out, bool* has_trace_out) {
  if (has_trace_out) *has_trace_out = false;
  const int rows = 1 + std::max(0, round.width);
  const uint64_t cur_gen = e_->step4_prices_generation();
  if (cur_gen != step4_decode_cache_gen_) {
    // A PlanPrices rebuild clears the per-generation decode-width reuse cache.
    step4_flush_decode_cache();
    step4_decode_cache_gen_ = cur_gen;
  }
  for (auto& entry : step4_decode_cache_) {
    if (entry.rows == rows && entry.plain_decode_graph == plain_decode_graph) {
      ++entry.reuse_count;
      *out_plan = entry.plan;
      return true;
    }
  }
  // First time this decode width occurs in this generation (under this PlanPrices generation):
  // run lookup once, trace it, and cache the pick for every later round of the same width.
  const int ctx = static_cast<int>(s_->tokens().size());
  const plan::WorkKey key = plan::make_single_key(rows, s_->plan_session_id());
  const plan::SessionKv kv[] = {{key.session, ctx}};
  const uint64_t unit_id = e_->step4_next_unit_id();
  const bool trace_on = trace_out != nullptr && e_->plan_trace_writer() && e_->plan_trace_writer()->enabled();
  const auto res =
      e_->pick_step4_unit_plan(key, step4_pick_scratch_, unit_id, round.width, nullptr, trace_on ? trace_out : nullptr,
                               /*trace_success=*/true, plain_decode_graph, {kv});
  if (!res.picked.plan) {
    std::string why = std::string("new planner decode refused: ") + plan::no_plan_reason_name(res.picked.no_plan);
    for (const auto& ev : step4_pick_scratch_.evaluated) {
      if (!ev.ok && !ev.missing.empty()) {
        why += ": " + ev.missing;
        break;
      }
    }
    fail(why, false);
    return false;
  }
  if (trace_on && has_trace_out) *has_trace_out = true;
  Step4DecodeWidthEntry entry;
  entry.rows = rows;
  entry.plain_decode_graph = plain_decode_graph;
  entry.prices_generation = cur_gen;
  entry.first_lookup_unit_id = unit_id;
  entry.plan = *res.picked.plan;
  entry.priced_total_ms = step4_pick_scratch_.picked_total_ms;
  entry.reuse_count = 0;
  step4_decode_cache_.push_back(entry);
  *out_plan = entry.plan;
  return true;
}

bool Generation::launch(const RoundChoice& round, bool masked, bool again) {
  flyx_gen_params params{};
  flyx_plan* plan = nullptr;
  prepare_round(round, masked, again, &params, &plan);
  plan::OffloadPlan chosen_plan{};
  bool has_step4_plan = false;
  bool has_decode_trace = false;
  bool plain_decode_graph = false;
  exec::UnitTraceRecord decode_trace{};
  if (plan::use_new_planner() && !batched_ && !step4_planned_decode_ && !e_->forced_shape_active()) {
    const auto& seq_size = s_->bytes();
    plain_decode_graph = round.width == 0 && round.drafter < 0 && !round.lookup && !round.adaptive &&
                         params.temperature <= 0.f && !params.mask &&
                         params.presence_penalty == 0.f && params.frequency_penalty == 0.f &&
                         params.accept_min_p <= 0.f && params.accept_typical <= 0.f &&
                         seq_size.host_mapped == 0 && seq_size.copies == 0;
    if (!step4_pick_decode_plan(round, plain_decode_graph, &chosen_plan, &decode_trace, &has_decode_trace)) return false;
    has_step4_plan = true;
    const int decode_tgt_experts = plan::plan_max_resident_experts(chosen_plan);
    const bool decode_has_residency_moves = std::any_of(
        chosen_plan.moves_before.steps.begin(), chosen_plan.moves_before.steps.end(),
        [](const plan::MoveStep& st) {
          return st.action == plan::MoveStep::Action::drop_experts ||
                 st.action == plan::MoveStep::Action::bring_in_experts ||
                 st.action == plan::MoveStep::Action::drop_dense_layer ||
                 st.action == plan::MoveStep::Action::bring_in_dense_layer;
        });
    if (decode_has_residency_moves && e_->new_planner_plan_changes_residency(chosen_plan)) {
      if (in_flight_ > 0) {
        if (has_decode_trace) e_->step4_write_unit_trace(decode_trace);
        fail("new planner decode replace refused: residency change requested while rounds are in flight", false);
        return false;
      }
      Engine::NewPlannerReplaceRequest rreq;
      rreq.gpu_experts_per_layer = decode_tgt_experts;
      rreq.layer_residency = e_->new_planner_residency_of_plan(chosen_plan);
      rreq.rows_per_pass = e_->prefill_base();
      rreq.own_row_buffers = chosen_plan.own_row_buffers;
      rreq.in_place = true;
      rreq.move_requested = true;
      rreq.why = "step4 decode";
      const double mv_t0 = has_decode_trace ? os::now_ms() : 0.0;
      const auto rres = e_->plan_replace(*s_, rreq);
      if (has_decode_trace) {
        const double mv_ms = std::max(0.0, os::now_ms() - mv_t0);
        decode_trace.actual_move_out_ms += mv_ms;
        decode_trace.residency_calls.push_back(exec::ExecutorResidencyCall{
            decode_tgt_experts, rres.relayout_bytes, 0, mv_ms,
            rres.status == plan::ApplyStatus::applied ? 0 : 1, rres.published_quote_id, rres.status});
      }
      if (rres.status != plan::ApplyStatus::applied) {
        if (has_decode_trace) e_->step4_write_unit_trace(decode_trace);
        fail("new planner decode replace refused: " + rres.reason, false);
        return false;
      }
    }
    const bool is_adaptive = (params.stop_policy != nullptr);
    const bool is_tree = !round.lookup && !is_adaptive && round.index < e_->round_trees().size() &&
                         e_->round_trees()[round.index];
    std::string low_err;
    flyx_plan* explicit_plan = e_->step4_get_or_lower_round_plan(round.width, round.drafter, round.lookup, is_tree,
                                                                 is_adaptive, plan::plan_cold_path(chosen_plan), plan,
                                                                 &low_err);
    if (!explicit_plan) {
      if (has_decode_trace) e_->step4_write_unit_trace(decode_trace);
      fail(low_err.empty() ? "new planner round lowering failed" : low_err, false);
      return false;
    }
    plan = explicit_plan;
  }
  const double launching = os::now_ms();  // the launch's own time is the round's (a backend may run it there)
  int launch_rc = 0;
  {
    std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());
    std::string dec_err;
    if (unified_active_) {
      // Unified loop stage 1-3 for decode/speculative round:
      // Steady rounds #2..#N hit UnifiedPlanner + PlanAllocator fast-path cache in microseconds (0 moves, 0 VMM).
      // Bucket-crossing replans are drained cleanly in Generation::round() when in_flight_ == 0.
      const int64_t dec_pos =
          unified_decode_bucket_pos_ > 0 ? unified_decode_bucket_pos_ : static_cast<int64_t>(s_->tokens().size());
      const plan::WorkBatch dec_work = e_->make_unified_work_batch(1 + std::max(0, round.width), dec_pos, true);
      const exec::PreparedStep prep = unified_loop_.prepare_step(dec_work);
      if (!prep.ok) {
        if (has_decode_trace) e_->step4_write_unit_trace(decode_trace);
        fail(prep.error.empty() ? "unified decode resource plan failed" : prep.error, false);
        return false;
      }
      e_->note_resource_phase(prep.allocated.phase);
    } else if (!e_->ensure_decode_resource_plan(&dec_err)) {
      if (has_decode_trace) e_->step4_write_unit_trace(decode_trace);
      fail(dec_err.empty() ? "decode resource plan is not active before round launch" : dec_err, false);
      return false;
    }
    launch_epoch_[in_flight_] = e_->generation_epoch();
    launch_rc = api_->launch(plan, s_->seq(), &params);
  }
  if (launch_rc != 0) {
    if (has_decode_trace) e_->step4_write_unit_trace(decode_trace);
    fail(std::string("launch: ") + api_->last_error(), true);
    return false;
  }
  launch_ms_[in_flight_] = alone_ && !batched_ ? launching : kUntimed;
  launch_at_[in_flight_] = static_cast<int>(s_->tokens().size());
  launch_idle_[in_flight_] = in_flight_ == 0;
  step4_launched_plan_[in_flight_] = chosen_plan;
  step4_launched_valid_[in_flight_] = has_step4_plan;
  step4_launched_plain_graph_[in_flight_] = plain_decode_graph;
  step4_launched_has_trace_[in_flight_] = has_decode_trace;
  if (has_decode_trace) step4_launched_trace_[in_flight_] = std::move(decode_trace);
  step4_launched_at_ms_[in_flight_] = launching;
  launched_[in_flight_++] = round;
  result_.adaptive_rounds += params.stop_policy != nullptr;  // as launched(): the adaptive plan's rounds
  return true;
}

// The plan whose work a round's result is: its own; an adaptive round's, its drafter's chain of the drafts it drafted
// before it stopped (-1: none such, or none drafted).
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
  (void)ensure_decode_resource_plan();
  const RoundChoice round = s_->rounds().next(s_->tokens(), in_flight_);
  prepare_round(round, every_, false, &out->g, &out->plan);
  out->round = round;
  out->rows = round.width + 1;
  return true;
}

bool Generation::ensure_decode_resource_plan(std::string* err) {
  std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());
  if (unified_active_) return unified_ensure_decode_home(err);
  return e_->ensure_decode_resource_plan(err);
}

bool Generation::round_candidates(std::vector<RoundCandidate>* out) {
  if (!round_ready()) return false;
  s_->rounds().candidates(s_->tokens(), in_flight_, out);
  if (g_.accept_min_p > 0.f || g_.accept_typical > 0.f)
    for (auto& c : *out) c.batchable = false;  // relaxed acceptance runs alone (launch_batch)
  return !out->empty();
}

void Generation::commit_round(const RoundChoice& choice, NextRound* out, int room) {
  s_->rounds().commit(choice, in_flight_, room);
  prepare_round(choice, every_, false, &out->g, &out->plan);
  out->round = choice;
  out->rows = choice.width + 1;
}

bool Generation::round(bool wait, bool* busy) {
  if (std::string iso_why; e_->borrow_isolated(&iso_why)) {
    if (request_started_ && s_->seq()) {
      api_->request_boundary(s_->seq(), 0);
      request_started_ = false;
    }
    s_->discard_after_isolation(iso_why);
    return fail(iso_why, false);
  }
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
    std::string dec_err;
    if (!unified_ensure_decode_home(&dec_err)) return fail(dec_err, false);
  }
  // Rounds in flight (two, FLYX_MAX_IN_FLIGHT): the device runs round k + 1 while the host handles round k.
  bool launched = false;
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
  const plan::OffloadPlan was_step4_plan = step4_launched_plan_[0];
  const bool was_step4_valid = step4_launched_valid_[0];
  const bool was_plain_graph = step4_launched_plain_graph_[0];
  const bool was_step4_has_trace = step4_launched_has_trace_[0];
  exec::UnitTraceRecord was_step4_trace{};
  if (was_step4_has_trace) was_step4_trace = std::move(step4_launched_trace_[0]);
  const double was_step4_launched_at = step4_launched_at_ms_[0];
  std::copy(launched_ + 1, launched_ + in_flight_, launched_);
  std::copy(launch_ms_ + 1, launch_ms_ + in_flight_, launch_ms_);
  std::copy(launch_at_ + 1, launch_at_ + in_flight_, launch_at_);
  std::copy(launch_idle_ + 1, launch_idle_ + in_flight_, launch_idle_);
  std::copy(launch_epoch_ + 1, launch_epoch_ + in_flight_, launch_epoch_);
  std::copy(step4_launched_plan_ + 1, step4_launched_plan_ + in_flight_, step4_launched_plan_);
  std::copy(step4_launched_valid_ + 1, step4_launched_valid_ + in_flight_, step4_launched_valid_);
  std::copy(step4_launched_plain_graph_ + 1, step4_launched_plain_graph_ + in_flight_, step4_launched_plain_graph_);
  std::copy(step4_launched_has_trace_ + 1, step4_launched_has_trace_ + in_flight_, step4_launched_has_trace_);
  for (int k = 1; k < in_flight_; ++k) {
    step4_launched_trace_[k - 1] = std::move(step4_launched_trace_[k]);
  }
  step4_launched_has_trace_[in_flight_ - 1] = false;
  std::copy(step4_launched_at_ms_ + 1, step4_launched_at_ms_ + in_flight_, step4_launched_at_ms_);
  const bool unshared = e_->generations() == 1 && e_->generation_epoch() == epoch_at_launch;
  --in_flight_;
  const long ran = was.lookup ? long(was.index) : ran_as(was, r);
  // The clock's time for the round (0: it tells none): the fixed rounds' costs learn it, and the chooser holds a
  // drafter's adaptive rounds to plain decoding by it (RoundChooser::result).
  const double took = timed && unshared && r.n_tokens > 0 ? read_at - (behind ? read_ms_ : launched_at) : 0.0;
  if (took > 0 && ran >= 0 && was.measures_fixed_cost(e_->model()))
    if (RoundCosts* costs = was.lookup ? e_->lookup_costs() : e_->round_costs())
      costs->observe(size_t(ran), ran_at, took);
  const double previous_read_ms = read_ms_ > 0 ? read_ms_ : decoding_ms_;
  const double prev_read_ms = read_ms_;
  read_ms_ = read_at;
  if (was_step4_has_trace) {
    const int obs_rows = 1 + std::max(0, (was.adaptive && r.n_drafts > 0) ? r.n_drafts : was.width);
    const double measured_ms =
        (took > 0.0)
            ? took
            : std::max(0.0, read_at - ((prev_read_ms > 0.0 && was_step4_launched_at < prev_read_ms)
                                           ? prev_read_ms
                                           : was_step4_launched_at));
    exec::ExecutorPassOutcome po;
    po.context_pos = ran_at;
    po.rows = obs_rows;
    po.width = obs_rows;
    po.cold_path = plan::plan_cold_path(was_step4_plan);
    po.order = was_step4_plan.order;
    po.backend_call = "launch";
    po.actual_ms = measured_ms;
    po.priced_ms = was_step4_trace.priced_pass_ms;
    was_step4_trace.pass_outcomes.push_back(std::move(po));
    was_step4_trace.actual_pass_ms = measured_ms;
    was_step4_trace.actual_total_ms =
        was_step4_trace.actual_move_out_ms + measured_ms + was_step4_trace.actual_move_back_ms;
    e_->step4_write_unit_trace(was_step4_trace);
  }
  if (r.n_tokens > 0) {
    s_->record(r, was.lookup ? -1 : static_cast<int>(was.index));
    flyx_usage& u = result_.usage;
    ++u.rounds;
    u.accepted_drafts += r.n_accepted;
    const int drafted = was.adaptive && r.n_drafts > 0 ? r.n_drafts : was.width;
    u.drafted += drafted;
    const int obs_rows = 1 + std::max(0, drafted);
    if (unified_active_ && took > 0.0) {
      unified_record_decode_metrics(obs_rows, ran_at, took);
    }
    if (step4_planned_decode_) {
      e_->step4_record_decode_timing(obs_rows, ran_at, r.n_tokens, took, step4_prefill_plan_.decode_layers);
    } else if (was_step4_valid) {
      e_->step4_record_decode_timing(obs_rows, ran_at, r.n_tokens, took, was_step4_plan.layers);
      if (took > 0.0) {
        for (auto& entry : step4_decode_cache_) {
          if (entry.rows == obs_rows && entry.plain_decode_graph == was_plain_graph) {
            entry.actual_ms_sum += took;
            entry.actual_min_ms = (entry.actual_min_ms <= 0.0) ? took : std::min(entry.actual_min_ms, took);
            entry.actual_max_ms = std::max(entry.actual_max_ms, took);
            break;
          }
        }
      }
      e_->step4_record_round_observation(obs_rows, was_step4_plan);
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
  // A tree's trunk (its first drafts, the drafter's chain) accepted the accepted tokens it starts with.
  int trunk_accepted = 0;
  if (!was.lookup && e_->round_trunks()[was.index] > 0)
    while (trunk_accepted < r.n_accepted && trunk_accepted < e_->round_trunks()[was.index] &&
           r.drafts[trunk_accepted] == r.tokens[trunk_accepted])
      ++trunk_accepted;
  const int observed_width = 1 + r.n_drafts;
  if (observed_width > 0 && observed_width < int(step4_round_widths_.size()) && r.n_tokens > 0)
    ++step4_round_widths_[size_t(observed_width)];
  rounds.result(was, r.n_tokens > 0, r.n_accepted, s_->tokens(), in_flight_, !finish_, trunk_accepted,
                was.adaptive ? r.n_drafts : -1, r.draft_prob, r.draft_margin, took);
  if (finish_) return true;  // the reply has ended: the rounds still in flight are read, nothing more is shown
  const int bad = rejected(r, again);
  if (bad >= 0) return choose_again(r, bad);
  if (!deliver(r) || r.stopped) launching_ = false;
  if (launching_ && next_disk_stage_ && s_->state_pos() >= next_disk_stage_) stage_due_ = true;
  if (unified_active_ && launching_) {
    const int64_t live_pos = std::max<int64_t>(int64_t(s_->state_pos()), int64_t(s_->tokens().size()));
    if (unified_decode_ctx_bucket_ > 0 && unified_ctx_bucket(live_pos) != unified_decode_ctx_bucket_) {
      unified_replan_due_ = true;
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
    if (step4_launched_has_trace_[k]) {
      step4_launched_has_trace_[k] = false;
      e_->step4_write_unit_trace(step4_launched_trace_[k]);
      step4_launched_trace_[k] = exec::UnitTraceRecord{};
    }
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
  if (auto* trace = e_->plan_trace_writer(); trace && trace->enabled() && step4_gen_id_) {
    nlohmann::json histogram = nlohmann::json::object();
    for (size_t w = 1; w < step4_round_widths_.size(); ++w) {
      if (step4_round_widths_[w]) histogram[std::to_string(w)] = step4_round_widths_[w];
    }
    trace->write_raw_line(nlohmann::json{{"type", "decode_round_widths"}, {"generation_id", step4_gen_id_},
                                        {"rounds_by_rows", histogram}, {"new_tokens", u.new_tokens}}.dump());
  }
  if (step4_planned_decode_ && !step4_finish_prefill_return()) return fail("post-decode placement restore failed", false);
  step4_flush_decode_cache();
  if (unified_active_ && result_.usage.rounds > 0) {
    e_->ingest_router_hits(/*is_decode=*/true);
  }
  e_->plan_observe(result_.plan, u.reused_tokens, n_, result_.output_tokens(), u);
  e_->observe_first_request(s_->snapshot_store_reserved());
  s_->publish(req_.prompt, reply_.tokens(), reply_.published(), result_.stop_token,
              req_.media_spans.empty() ? nullptr : &req_.media_spans,
              req_.rendered_text.empty() ? nullptr : &req_.rendered_text,
              req_.rendered_images.empty() ? nullptr : &req_.rendered_images, &req_.prompt_encoding);
  restore_forced_width();
  phase_ = Phase::kDone;
  return false;
}

bool Generation::unified_ensure_decode_home(std::string* err) {
  if (!unified_active_) return true;
  std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());
  const int64_t live_pos =
      std::max<int64_t>({int64_t(pos_), int64_t(s_->state_pos()), int64_t(s_->tokens().size()), 1});
  const plan::WorkBatch dec_work = e_->make_unified_work_batch(1, live_pos, true);
  const exec::PreparedStep prep = unified_loop_.prepare_step(dec_work);
  if (!prep.ok) {
    if (err) *err = prep.error;
    return false;
  }
  e_->note_resource_phase(prep.allocated.phase);
  unified_decode_bucket_pos_ = live_pos;
  unified_decode_ctx_bucket_ = unified_ctx_bucket(live_pos);
  unified_replan_due_ = false;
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
    log::info("flyx: unified decode R_home (pos=%lld, kv=%s, cold=%s): %d/%d dense, experts/layer %d..%d, "
              "held=%.1f MiB, alloc=%.1f ms",
              (long long)live_pos, prep.plan.kv_indexed ? "strata" : "exact",
              cpu_cold_layers > 0 ? "cpu" : "gpu_host_read", dense_gpu, n_layers, min_exp, max_exp,
              double(prep.plan.held_peak_bytes) / double(1ull << 20), prep.allocate_ms);
  }
  return true;
}

bool Generation::unified_prepare_prefill_pass(int align, int* end_out, int* crossed_out, flyx_plan** handle_out) {
  const int remaining = std::max(1, n_ - pos_);
  const int next_cut = cut_ < cuts_.size() ? cuts_[cut_] : n_;
  bool has_lim = false;
  flyx_seq_limits lim{};
  auto get_limits = [&]() -> const flyx_seq_limits& {
    if (!has_lim) {
      lim = e_->pass_limits(*s_);
      has_lim = true;
    }
    return lim;
  };

  auto build_wide_work = [&](int rows) { return e_->make_unified_work_batch(rows, pos_, false); };

  if (!unified_prefill_planned_) {
    // Plan once across the whole remaining prompt (e.g. 32K or 128K) so multi-pass chunked prefill never
    // ping-pongs back to R_home between chunks!
    const plan::WorkBatch full_work = build_wide_work(remaining);
    const exec::PreparedStep prep = unified_loop_.prepare_step(full_work);
    if (!prep.ok) return fail(prep.error, false);
    e_->note_resource_phase(prep.allocated.phase);
    result_.plan_ms += prep.plan_ms;
    unified_prefill_plan_ = prep.plan;
    if (e_->options().verbose) {
      const auto& sh = prep.plan.shape;
      const int pr = (sh.pass_rows > 0 && sh.pass_rows < sh.rows) ? sh.pass_rows : sh.rows;
      log::info("flyx: unified plan (rows=%d, pos=%lld): pass_rows=%d order=%s sub_rows=%d cache_hit=%d | "
                "plan=%.1f ms alloc=%.1f ms | est move_in=%.1f exec=%.1f move_home=%.1f ms | held=%.1f MiB",
                remaining, (long long)pos_, pr,
                sh.order == interfaces::ManifestOrder::layer_by_layer ? "lbl" : "pbp", sh.sub_rows,
                prep.plan.cache_hit ? 1 : 0, prep.plan_ms, prep.allocate_ms, prep.plan.move_in_ms, prep.plan.exec_ms,
                prep.plan.move_home_ms, double(prep.plan.held_peak_bytes) / double(1ull << 20));
    }

    const int planned_pass = (prep.plan.shape.pass_rows > 0 && prep.plan.shape.pass_rows < remaining)
                                 ? prep.plan.shape.pass_rows
                                 : remaining;
    const int explicit_chunk = e_->options().prefill_chunk;
    const int base_cap = e_->prefill_base() > 0 ? e_->prefill_base() : explicit_chunk;
    int capped_pass = std::max(1, planned_pass);
    if (explicit_chunk > 0) capped_pass = std::min(capped_pass, explicit_chunk);
    // Only query seq_limits.max_rows when widening past the session's already-admitted base chunk
    // (ABI 75: normal passes within base_cap use the session's pass_cap without polling seq_limits).
    if (base_cap > 0 && capped_pass > base_cap) {
      const int max_r = get_limits().max_rows;
      if (max_r > 0) capped_pass = std::max(base_cap, std::min(capped_pass, max_r));
    }

    // Materialize exact pass widths respecting checkpoint cuts, explicit prefill_chunk, and backend alignment.
    unified_prefill_passes_.clear();
    unified_prefill_pass_idx_ = 0;
    int cur = pos_;
    size_t cidx = cut_;
    while (cur < n_) {
      int step_end = std::min(n_, cur + capped_pass);
      while (cidx < cuts_.size() && cuts_[cidx] <= cur) ++cidx;
      if (cidx < cuts_.size() && cuts_[cidx] < step_end) {
        const int c = cuts_[cidx];
        const bool alone = cidx + 1 >= cuts_.size() || cuts_[cidx + 1] >= step_end;
        const bool kept = align > 1 && (c == step_end / align * align || (api_->prefill_snapshot && alone));
        if (!(kept && step_end - c <= get_limits().max_snap_lag)) step_end = c;
      }
      if (fresh_.last >= 0 && n_ - fresh_.last > FLYX_MAX_ROWS && cur >= fresh_.cut) {
        if (const int rows = Session::first_long_pass(n_ - cur, capped_pass)) {
          step_end = std::min(step_end, cur + rows);
        }
      }
      if (step_end <= cur) step_end = std::min(n_, cur + std::max(align, 1));
      unified_prefill_passes_.push_back(step_end - cur);
      cur = step_end;
    }
    unified_prefill_planned_ = true;

    // Helper: project the already-solved multi-pass UnifiedPlan onto an individual chunk width without re-running
    // the multi-shape solver or changing resident weights between chunks.
    auto make_chunk_plan = [&](int chunk_rows) -> plan::UnifiedPlan {
      plan::UnifiedPlan cp = unified_prefill_plan_;
      cp.shape.rows = chunk_rows;
      cp.shape.pass_rows = chunk_rows;
      if (cp.shape.order == interfaces::ManifestOrder::layer_by_layer &&
          (cp.shape.sub_rows <= 0 || cp.shape.sub_rows >= chunk_rows)) {
        cp.shape.order = interfaces::ManifestOrder::pass_by_pass;
        cp.shape.sub_rows = 0;
      }
      const auto& bs = unified_prefill_plan_.shape;
      const bool shape_changed =
          (cp.shape.rows != bs.rows || cp.shape.pass_rows != bs.pass_rows || cp.shape.order != bs.order ||
           cp.shape.sub_rows != bs.sub_rows);
      if (shape_changed) {
        cp.walk_plan.keep.clear();  // force key-based projection in PlanAllocator for the chunk manifest
        uint64_t h = cp.layout_hash;
        h ^= uint64_t(cp.shape.rows) * 1099511628211ull;
        h ^= (uint64_t(int(cp.shape.order)) << 32) ^ uint64_t(cp.shape.sub_rows);
        cp.layout_hash = h;
      }
      return cp;
    };

    // If the first chunk was narrowed by a cut/limit/explicit_chunk relative to the full planned pass width,
    // publish the exact chunk width so StepExecutor's step lists and lowered plan match `end - pos_` 1-to-1.
    const int first_rows = unified_prefill_passes_.front();
    plan::HandPlanShape pass_shape = unified_prefill_plan_.shape;
    if (first_rows != planned_pass) {
      const plan::WorkBatch chunk_work = build_wide_work(first_rows);
      const plan::UnifiedPlan chunk_plan = make_chunk_plan(first_rows);
      exec::PreparedStep chunk_prep = unified_loop_.prepare_with_plan(chunk_work, chunk_plan);
      if (!chunk_prep.ok) {
        chunk_prep = unified_loop_.prepare_step(chunk_work);
        if (!chunk_prep.ok) return fail(chunk_prep.error, false);
        result_.plan_ms += chunk_prep.plan_ms;
      }
      e_->note_resource_phase(chunk_prep.allocated.phase);
      pass_shape = chunk_prep.plan.shape;
      const int eff_first = (pass_shape.pass_rows > 0 && pass_shape.pass_rows < first_rows)
                                ? pass_shape.pass_rows
                                : first_rows;
      if (eff_first < first_rows) {
        unified_prefill_passes_[0] = eff_first;
        unified_prefill_passes_.insert(unified_prefill_passes_.begin() + 1, first_rows - eff_first);
      }
    }
    std::string low_err;
    unified_prefill_handle_ = e_->acquire_unified_prefill_plan(pass_shape, &low_err);
    if (!unified_prefill_handle_) {
      return fail(low_err.empty() ? "unified prefill plan lowering failed" : low_err, false);
    }
  } else {
    if (unified_prefill_pass_idx_ >= unified_prefill_passes_.size()) {
      return fail("unified prefill pass schedule exhausted", false);
    }
    const int next_rows = unified_prefill_passes_[unified_prefill_pass_idx_];
    const plan::WorkBatch chunk_work = build_wide_work(next_rows);
    plan::UnifiedPlan chunk_plan = unified_prefill_plan_;
    chunk_plan.shape.rows = next_rows;
    chunk_plan.shape.pass_rows = next_rows;
    if (chunk_plan.shape.order == interfaces::ManifestOrder::layer_by_layer &&
        (chunk_plan.shape.sub_rows <= 0 || chunk_plan.shape.sub_rows >= next_rows)) {
      chunk_plan.shape.order = interfaces::ManifestOrder::pass_by_pass;
      chunk_plan.shape.sub_rows = 0;
    }
    const auto& bs = unified_prefill_plan_.shape;
    const bool shape_changed =
        (chunk_plan.shape.rows != bs.rows || chunk_plan.shape.pass_rows != bs.pass_rows ||
         chunk_plan.shape.order != bs.order || chunk_plan.shape.sub_rows != bs.sub_rows);
    if (shape_changed) {
      chunk_plan.walk_plan.keep.clear();
      uint64_t h = chunk_plan.layout_hash;
      h ^= uint64_t(chunk_plan.shape.rows) * 1099511628211ull;
      h ^= (uint64_t(int(chunk_plan.shape.order)) << 32) ^ uint64_t(chunk_plan.shape.sub_rows);
      chunk_plan.layout_hash = h;
    }
    exec::PreparedStep chunk_prep = unified_loop_.prepare_with_plan(chunk_work, chunk_plan);
    if (!chunk_prep.ok) {
      chunk_prep = unified_loop_.prepare_step(chunk_work);
      if (!chunk_prep.ok) return fail(chunk_prep.error, false);
      result_.plan_ms += chunk_prep.plan_ms;
    }
    e_->note_resource_phase(chunk_prep.allocated.phase);
    const plan::HandPlanShape pass_shape = chunk_prep.plan.shape;
    const int eff_next = (pass_shape.pass_rows > 0 && pass_shape.pass_rows < next_rows)
                             ? pass_shape.pass_rows
                             : next_rows;
    if (eff_next < next_rows) {
      unified_prefill_passes_[unified_prefill_pass_idx_] = eff_next;
      unified_prefill_passes_.insert(unified_prefill_passes_.begin() + int(unified_prefill_pass_idx_) + 1,
                                     next_rows - eff_next);
    }
    std::string low_err;
    unified_prefill_handle_ = e_->acquire_unified_prefill_plan(pass_shape, &low_err);
    if (!unified_prefill_handle_) {
      return fail(low_err.empty() ? "unified prefill chunk plan lowering failed" : low_err, false);
    }
  }

  const int pass_rows = unified_prefill_passes_[unified_prefill_pass_idx_++];
  const int end = pos_ + pass_rows;
  int crossed = -1;
  if (next_cut < end) {
    const bool alone = cut_ + 1 >= cuts_.size() || cuts_[cut_ + 1] >= end;
    const bool kept = align > 1 && (next_cut == end / align * align || (api_->prefill_snapshot && alone));
    if (kept && end - next_cut <= get_limits().max_snap_lag) crossed = next_cut;
  }
  *end_out = end;
  *crossed_out = crossed;
  *handle_out = unified_prefill_handle_;
  return true;
}

void Generation::unified_record_prefill_metrics(int rows, int64_t pos_begin, double elapsed_ms) {
  if (!unified_active_ || rows <= 0 || !(elapsed_ms > 0.0)) return;
  const auto& shape = unified_prefill_plan_.shape;
  const auto& wr = unified_prefill_plan_.walk_result;
  // Record the active kernel sub-batch width (not the full lbl pass width) so gemm_anchors reflect kernel occupancy.
  const int eff_rows = (shape.order == interfaces::ManifestOrder::layer_by_layer && shape.sub_rows > 0)
                           ? std::min(rows, shape.sub_rows)
                           : rows;
  plan::ExecutionMetrics m;
  m.rows = eff_rows;
  m.ctx_pos = pos_begin;
  m.is_decode_round = false;
  m.compute_ms = elapsed_ms;

  // Feed total_flops whenever the pass is genuinely compute-bound (either zero pageable streaming OR wall time clearly
  // exceeds the pipelined H2D / CPU-staging I/O floor), so models with pageable weights still calibrate live TFLOP/s.
  const auto& hw = e_->hardware_speeds();
  const double h2d_floor_ms =
      (hw.pcie_h2d_bytes_per_ms > 0.0) ? (double(wr.h2d_total) / hw.pcie_h2d_bytes_per_ms) : 0.0;
  const double stage_floor_ms =
      (wr.stage_ms_total > 0.0)
          ? wr.stage_ms_total
          : ((hw.stage_bytes_per_ms > 0.0) ? (double(wr.pageable_bytes) / hw.stage_bytes_per_ms) : 0.0);
  const double io_floor_ms = std::max(h2d_floor_ms, stage_floor_ms);
  const bool compute_bound = (wr.pageable_bytes == 0) || (elapsed_ms > io_floor_ms * 1.15);
  if (compute_bound) {
    // Count visits per physical block from prefill_program() so looped architectures (e.g. Inkling-2) account for
    // every visit, plus causal/windowed SDPA FLOPs.
    const flyx_model_desc& d = e_->model().desc();
    std::vector<int> block_visits(size_t(std::max(d.n_blocks, 0)), 0);
    const auto prog = e_->model().prefill_program();
    if (!prog.empty()) {
      for (const flyx_node& n : prog) {
        if (n.kind == FLYX_NODE_RUN && n.block >= 0 && n.block < d.n_blocks) {
          ++block_visits[size_t(n.block)];
        }
      }
    } else {
      std::fill(block_visits.begin(), block_visits.end(), 1);
    }
    const double avg_ctx = double(std::max<int64_t>(pos_begin, 0)) + 0.5 * double(rows);
    double flops_per_row = 0.0;
    double fixed_flops = 0.0;
    for (int32_t i = 0; i < d.n_blocks; ++i) {
      const int visits = block_visits[size_t(i)];
      if (visits <= 0) continue;
      const flyx_block& blk = d.blocks[i];
      double blk_flops = 0.0;
      if (blk.kind == FLYX_BLOCK_ATTN) {
        const auto& a = blk.attn;
        const double eff_ctx = a.window > 0 ? std::min(avg_ctx, double(a.window)) : avg_ctx;
        blk_flops = 2.0 * double(a.hidden) * (2.0 * double(a.n_heads + a.n_kv) * double(a.head_dim)) +
                    4.0 * double(a.n_heads) * double(a.head_dim) * eff_ctx;
      } else if (blk.kind == FLYX_BLOCK_REL_ATTN) {
        const auto& a = blk.rel_attn;
        const double eff_ctx = a.window > 0 ? std::min(avg_ctx, double(a.window)) : avg_ctx;
        blk_flops = 2.0 * double(a.hidden) *
                        (2.0 * double(a.n_heads + a.n_kv) * double(a.head_dim) + double(a.n_heads) * double(a.d_rel)) +
                    4.0 * double(a.n_heads) * double(a.head_dim) * eff_ctx;
      } else if (blk.kind == FLYX_BLOCK_GDN) {
        const auto& g = blk.gdn;
        const double c = double(2 * g.nk * g.dk + g.nv * g.dv);
        blk_flops = 2.0 * double(g.hidden) * (c + 2.0 * double(g.nv * g.dv));
      } else if (blk.kind == FLYX_BLOCK_MLP) {
        blk_flops = 6.0 * double(blk.mlp.hidden) * double(blk.mlp.inter);
      } else if (blk.kind == FLYX_BLOCK_MOE) {
        blk_flops = 6.0 * double(blk.moe.hidden) * double(blk.moe.inter) * double(std::max(blk.moe.top_k, 1)) +
                    (blk.moe.shared_inter > 0 ? 6.0 * double(blk.moe.hidden) * double(blk.moe.shared_inter) : 0.0);
      } else if (blk.kind == FLYX_BLOCK_HEAD) {
        fixed_flops += 2.0 * double(blk.head.hidden) * double(blk.head.vocab_out) * double(visits);
      }
      flops_per_row += blk_flops * double(visits);
    }
    m.total_flops = flops_per_row * double(rows) + fixed_flops;
  }
  unified_loop_.observe_step(m);
}

void Generation::unified_record_decode_metrics(int rows, int64_t pos_begin, double elapsed_ms) {
  if (!unified_active_ || rows <= 0 || !(elapsed_ms > 0.0)) return;
  plan::ExecutionMetrics m;
  m.rows = rows;
  m.ctx_pos = pos_begin;
  m.is_decode_round = true;
  m.compute_ms = elapsed_ms;
  // Only feed decode weight bytes into GPU HBM bandwidth when the active decode layout is 100% GPU-resident;
  // otherwise PCIe host_read / CPU host_compute stalls would drag gpu_hbm_bytes_per_ms downward and bust wide_cache_.
  bool all_gpu_resident = true;
  if (const auto* alloc = unified_loop_.context().allocator) {
    const auto& layers = alloc->active_layers();
    if (layers.empty()) all_gpu_resident = false;
    for (const auto& l : layers) {
      if (!l.dense_on_device || (l.total_experts > 0 && l.resident_experts < l.total_experts)) {
        all_gpu_resident = false;
        break;
      }
    }
  } else {
    all_gpu_resident = false;
  }
  if (all_gpu_resident) {
    const flyx_model_desc& d = e_->model().desc();
    std::vector<int> block_visits(size_t(std::max(d.n_blocks, 0)), 0);
    const auto prog = e_->model().prefill_program();
    if (!prog.empty()) {
      for (const flyx_node& n : prog) {
        if (n.kind == FLYX_NODE_RUN && n.block >= 0 && n.block < d.n_blocks) {
          ++block_visits[size_t(n.block)];
        }
      }
    } else {
      std::fill(block_visits.begin(), block_visits.end(), 1);
    }
    double dec_bytes = 0.0;
    auto wb = [&](int w) -> double {
      if (w < 0 || w >= d.n_weights || !d.weights[w].t) return 0.0;
      double b = double(d.weights[w].t->nbytes);
      if (d.weights[w].scale) b += double(d.weights[w].scale->nbytes);
      if (d.weights[w].scale2) b += double(d.weights[w].scale2->nbytes);
      return b;
    };
    for (int32_t i = 0; i < d.n_blocks; ++i) {
      const int visits = block_visits[size_t(i)];
      if (visits <= 0) continue;
      const flyx_block& blk = d.blocks[i];
      double blk_b = 0.0;
      if (blk.kind == FLYX_BLOCK_ATTN) {
        blk_b = wb(blk.attn.q) + wb(blk.attn.k) + wb(blk.attn.v) + wb(blk.attn.o);
      } else if (blk.kind == FLYX_BLOCK_REL_ATTN) {
        blk_b = wb(blk.rel_attn.q) + wb(blk.rel_attn.k) + wb(blk.rel_attn.v) + wb(blk.rel_attn.o) + wb(blk.rel_attn.rel);
      } else if (blk.kind == FLYX_BLOCK_GDN) {
        blk_b = wb(blk.gdn.qkv) + wb(blk.gdn.z) + wb(blk.gdn.out);
      } else if (blk.kind == FLYX_BLOCK_MLP) {
        blk_b = wb(blk.mlp.gate) + wb(blk.mlp.up) + wb(blk.mlp.down);
      } else if (blk.kind == FLYX_BLOCK_MOE && blk.moe.n_experts > 0) {
        const double share =
            double(std::min(blk.moe.n_experts, rows * std::max(blk.moe.top_k, 1))) / double(blk.moe.n_experts);
        blk_b = (wb(blk.moe.gate_up) + wb(blk.moe.gate) + wb(blk.moe.up) + wb(blk.moe.down)) * share +
                wb(blk.moe.router);
      } else if (blk.kind == FLYX_BLOCK_HEAD) {
        blk_b = wb(blk.head.w);
      }
      dec_bytes += blk_b * double(visits);
    }
    m.total_weight_bytes = dec_bytes;
  }
  unified_loop_.observe_step(m);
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
