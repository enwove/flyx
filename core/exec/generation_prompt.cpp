// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt's passes: the split of the solve they follow, each pass's input and checkpoints, and what it teaches of the
// device's speeds.
#include "core/exec/generation.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <mutex>
#include <utility>

#include "core/exec/input_prep.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/vision/media_span.h"

namespace flyx {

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
      return fail(std::string("prefill_snapshot: ") + api_->last_error(), true, flyx_is_oom(snap_rc));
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
  int rc = 0;
  {
    // The next pass's bind compiles while this pass runs, reading this generation's plan and the allocator that
    // resource_plan_mu guards.  `compiling` joins it as this block ends, however the pass ends (a throw too), and so
    // before the lock is let go.
    const exec::PlanAllocator::CompilingAhead compiling =
        unified_active_ && !pass.last ? compile_next_pass_ahead() : exec::PlanAllocator::CompilingAhead{};
    rc = api_->prefill_ex(pass_plan, s_->seq(), &in, sample ? &g_ : nullptr);
  }
  if (resource_lock.owns_lock()) resource_lock.unlock();
  if (rc != 0) return fail(std::string("prefill_ex: ") + api_->last_error(), true, flyx_is_oom(rc));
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
    if (result_.usage.reused_tokens < n_ && !require_decode_home()) return false;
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
    return fail(std::string("read: ") + api_->last_error(), true, flyx_is_oom(rc));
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
    // Prefill released each visit's K/V after its visit; the checkpoint below and every round read
    // them again. Transition to the canonical steady decode layout(n_) via the unified loop so its cost rides in
    // prefill_ms (off the unified loop there is no resource plan to publish).
    // The touch table keeps what one pass of a size touched: a prompt that ran in several passes is no observation.
    const int new_rows = n_ - result_.usage.reused_tokens;
    if (unified_active_ && new_rows > 0)
      e_->ingest_router_hits(/*is_decode=*/false, /*mid_decode=*/false, ran_ && ran_->rows == new_rows ? new_rows : 0);
    if (!require_decode_home()) return false;
  }
  result_.usage.prefill_ms = os::now_ms() - started_ms_;
  checkpoint_prompt_end();
  decoding_ms_ = os::now_ms();
  decode_alone_ = e_->generations() == 1 && !memory_moved_;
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
                     &e_->lookup_ms(), &e_->adaptive_checkpoints(), e_->round_tokens(), e_->round_costs(),
                     e_->lookup_costs(), &trained_chains);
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
    if (e_->options().verbose && !prep.shared_bind_refusal.empty())
      log::info("flyx: the prompt's passes of %d rows each bind their own manifest: %s", out->rows,
                prep.shared_bind_refusal.c_str());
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
      const auto prep = unified_loop_.prepare_prefill_pass(unified_work_batch(out->rows, pos_, false),
                                                           unified_prefill_plan_, *out, *sched.split);
      if (prep.ok) return adopt(prep);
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
    unified_prefill_plan_ = std::move(prep.plan);
    sched.begin(*prep.passes);
    if (!sched.next(out)) return fail("unified prefill pass schedule exhausted", reset);
    return adopt(prep.allocated);
  }
}

exec::PlanAllocator::CompilingAhead Generation::compile_next_pass_ahead() {
  const plan::PrefillPassSchedule& sched = prefill_schedule_;
  plan::PrefillPassCursor at = sched.cursor;
  plan::PrefillPass next;
  if (!sched.split || !sched.split->next(&at, &next)) return {};
  return unified_loop_.compile_prefill_pass_ahead(unified_work_batch(next.rows, next.pos, false), unified_prefill_plan_,
                                                  next, *sched.split);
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

}  // namespace flyx
