// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A reply's rounds: chosen, launched and read, their tokens delivered.
#include "core/exec/generation.h"

#include <algorithm>
#include <cassert>
#include <mutex>
#include <utility>

#include "core/grammar/grammar.h"
#include "core/os/log.h"
#include "core/os/os.h"

namespace flyx {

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
  return n >= r.n_tokens || refused("read_logprobs", n, "returned fewer logprobs than emitted tokens");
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

namespace {

bool single_allowed_token(const std::vector<uint32_t>& mask, int32_t vocab) {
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

}  // namespace

void Generation::begin_rounds(bool more) {
  decoding_ms_ = os::now_ms();

  // Rounds.  Which one to launch is the session's RoundChooser's to say
  // (core/speculation/chooser.h); whether one goes out behind another, the
  // planner's (in_flight_limit).
  RoundChooser& rounds = s_->rounds();
  // Bit-exact output hides a chooser running on stand-in costs (all widths 1.0 ms: every round the widest), so fail
  // loudly in debug builds where the load did not time the rounds it may choose (Engine::time_load_rounds).
  assert(e_->round_costs_timed() && "speculation chooser entered with untimed round costs");
  if (!rounds.configured()) {
    // Each drafter's trained chain, where its runs start (RoundChooser: a round that kept nearly all of it widens).
    std::vector<int> trained_chains(size_t(std::max(e_->model().drafters(), 0)));
    for (size_t d = 0; d < trained_chains.size(); ++d) trained_chains[d] = e_->model().block_drafts(int(d));
    rounds.configure(&e_->widths(), &e_->round_drafters(), &e_->round_ms(), &e_->lookup_widths(), &e_->round_trunks(),
                     &e_->lookup_ms(), &e_->adaptive_checkpoints(), e_->round_tokens(), &e_->round_costs(),
                     &e_->lookup_costs(), &trained_chains, e_->eos());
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
  can_time_round_ = false;
  decide_anew();
  tokens_until_shown_ = e_->unified_planner().reply_estimates().tokens_until_shown;
  trace_read_ms_ = 0;
  trace_completed_ns_ = 0;
  longest_gap_ = {};
  launching_ = more;
  if (s_->disk_cache()) next_disk_stage_ = (int64_t(n_) / kAnchorTokens + 1) * kAnchorTokens;
  phase_ = Phase::kRounds;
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
              s_->rounds().stop_policy_at(*chosen, static_cast<int>(s_->tokens().size()))) {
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
    e_->tree_calibration()->get(round.drafter, &tree_cal_);
    params->tree_calibration = &tree_cal_;
  }
  *plan = e_->round_plan(round.index);
}

bool Generation::launch(RoundChoice round, bool masked, bool again) {
  flyx_gen_params params{};
  flyx_plan* plan = nullptr;
  prepare_round(&round, masked, again, &params, &plan);
  LaunchedRound went{round, {}, static_cast<int>(s_->tokens().size()), in_flight_ == 0};
  RoundLaunch call;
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
    went.epoch = e_->generation_epoch();
    flyx_seq* const seq = s_->seq();
    // A host turn can outlast the preceding round. Its publication would then
    // include an idle gap in this round's price, even if both reads are late.
    if (in_flight_ && alone_ && !batched_ && e_->generations() == 1) {
      LaunchedRound& ahead = launched_[0];
      went.idle = ahead.done_ms > 0 || device_ready();
      if (went.idle && ahead.done_ms == 0 && ahead.job.launched_ms >= turn_from_ms_) ahead.done_ms = os::now_ms();
    }
    call = launch_round_of(*e_, &seq, 1, [&] { return api_->launch(plan, seq, &params); });
  }
  if (call.rc != 0) return refused("launch", call.rc);
  // A capture hides the preceding round's end from the host, not from the backend clock.
  if (call.job.captured && in_flight_ > 0) launched_[0].held = true;
  if (!call.job.captured && alone_ && !batched_ && e_->generations() == 1) {
    const double launching = call.job.launched_ms;
    // With the device this generation's alone, the round begins now or as the round ahead ends by its price.
    if (went.idle)
      went.began_ms = launching;
    else if (launched_[0].began_ms > 0) {
      const LaunchedRound& ahead = launched_[0];
      went.began_ms = std::max(launching, ahead.began_ms + s_->rounds().price(ahead.round, ahead.at));
    }
    const plan::UnifiedPlanner& planner = e_->unified_planner();
    if (turn_from_ms_ > 0) planner.note_host_turn(launching - turn_from_ms_);
    // The read of the round ahead waits for this launch only where that round has ended by the time it returns, and
    // only from its end on.
    if (in_flight_ > 0) launched_[0].held = went.idle || device_ready();
    if (in_flight_ > 0 && went.began_ms > 0) {
      const double held_ms = launched_[0].held ? std::max(0.0, os::now_ms() - went.began_ms) : 0.0;
      planner.note_read_late(e_->plan_allocator().decode_ring(), round.drafter >= 0,
                             held_ms / s_->rounds().price(round, went.at));
    }
  }
  went.job = call.job;
  record_launch(went);
  return true;
}

void Generation::record_launch(const LaunchedRound& went) {
  if (in_flight_ > 0) e_->device_clock().kept_pace(&launched_[0].job, went.job);
  result_.rounds_behind += in_flight_ > 0;
  result_.adaptive_rounds += went.round.adaptive;
  launched_[in_flight_++] = went;
  decide_anew();
}

long Generation::chain_plan(int drafter, int drafts) const {
  const auto& ws = e_->widths();
  const auto& ds = e_->round_drafters();
  const auto& tr = e_->round_trees();
  for (size_t i = 0; i < ws.size(); ++i)
    if (ds[i] == drafter && ws[i] == drafts && !tr[i]) return long(i);
  return -1;
}

// The plan whose work a round's result is: its own; an adaptive round's, its drafter's chain of the drafts it verified
// (-1: none such, or none verified: a block drafter's stop at checkpoint 0 paid its block as well as plain decoding's
// round, so it teaches neither plan's cost).
long Generation::ran_as(const RoundChoice& was, const flyx_round_result& r) const {
  if (!was.adaptive) return long(was.index);
  return r.n_drafts > 0 ? chain_plan(was.drafter, r.n_drafts) : -1;
}

void Generation::note_shown() {
  if (!shown_noted_ && shown()) {
    shown_noted_ = true;
    e_->unified_planner().note_first_shown(emitted_);
  }
  if (unified_active_ && e_->unified_planner().weighing_due({.ended = ended(),
                                                             .replan_due = unified_replan_due_,
                                                             .move_waits = move_waits_,
                                                             .first_output_shown = shown_noted_}))
    unified_replan_due_ = rehome_for_move_ = true;
}

bool Generation::ended() const {
  return finish_ || emitted_ >= max_new_ || (phase_ == Phase::kRounds && !launching_);
}

int Generation::in_flight_limit() const {
  if (in_flight_ == 0) return 1;
  if (in_flight_ >= FLYX_MAX_IN_FLIGHT) return FLYX_MAX_IN_FLIGHT;
  if (behind_limit_ == 0) behind_limit_ = decide_behind();
  return behind_limit_;
}

// The planner's choice on this reply's facts.
int Generation::decide_behind() const {
  plan::LaunchState at{.masks_every_round = every_,
                       .first_output_shown = shown(),
                       .decode_ring = e_->plan_allocator().decode_ring(),
                       .objective = objective_,
                       .host_turn_ms = batched_ ? host_turn_ms_ : 0.0,
                       .in_step_weight = batched_ ? in_step_weight_ : 0.0};
  s_->rounds().quote_behind(launched_[0].round, first_output_wait(), &at);
  return e_->unified_planner().in_flight_limit(at).limit;
}

void weigh_in_step(const std::vector<Generation*>& in_step, const plan::HostTurn& turn) {
  double weight = 0;
  for (const Generation* g : in_step) weight += g->ms_weight();
  for (Generation* g : in_step) g->set_in_step(turn.timed() ? turn.ms() : 0.0, weight - g->ms_weight());
}

plan::FirstOutputWait Generation::first_output_wait() const {
  plan::FirstOutputWait wait{.left = std::max(1, max_new_ - emitted_)};
  if (shown()) return wait;
  wait.weight = objective_.first_output_weight;
  wait.tokens = plan::tokens_to_show(tokens_until_shown_, emitted_);
  const plan::InFlightTimes times = e_->unified_planner().in_flight_times(false, false);  // the turn alone: one for all
  wait.turn_ms = times.turn_among(batched_ ? host_turn_ms_ : 0.0);
  return wait;
}

bool Generation::round_ready() const {
  return in_rounds() && !stage_due_ && !unified_replan_due_ && int64_t(emitted_) + in_flight_ < max_new_ &&
         in_flight_ < in_flight_limit();
}

bool Generation::round_candidates(std::vector<RoundCandidate>* out) {
  if (!round_ready()) return false;
  sync_device_stops();
  s_->rounds().candidates(s_->tokens(), in_flight_, out, first_output_wait());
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
  if (stage_due_ && !in_flight_) stage_reply();
  if (unified_active_ && unified_replan_due_ && !in_flight_ && !settle_next_home()) return false;
  // Rounds in flight (up to in_flight_limit()): the device runs round k + 1 while the host handles round k.
  bool launched = false;
  if (!batched_ && round_ready()) sync_device_stops();
  while (!batched_ && round_ready()) {
    if (!launch(s_->rounds().next(s_->tokens(), in_flight_, first_output_wait()), every_, false)) return false;
    launched = true;
  }
  if (in_flight_ == 0 && batched_ && launching_) {
    *busy = true;  // waiting for the scheduler to launch its next batched round
    return true;
  }
  if (in_flight_ == 0) return finish_up();
  // Only spend the oldest round's unexpired time. A ready result, capture or another
  // request takes precedence. Never count the same launch twice on a polling worker.
  if (preparation_.active() && !preparation_.complete() && launched && alone_ && !batched_) {
    auto& first = launched_[0];
    if (!first.job.captured && !device_ready()) {
      // A queued round can have spent its full price waiting behind the previous one.
      const double deadline = std::max(first.job.launched_ms, first.began_ms) +
                              s_->rounds().price(first.round, first.at);
      const int rc = e_->prepare_growth(preparation_, deadline);
      if (rc < 0) return refused("prepare_decode_growth", rc);
      if (device_ready()) first.held = true;
    }
  }
  if (!wait && !device_ready()) {  // the oldest round is still running
    *busy = !launched;
    return true;
  }
  const bool again = std::exchange(again_, false);
  ReadRound read;
  if (!read_round(&read)) return false;
  // The time taught the engine's costs the plan the round ran as (RoundChooser::result).
  const bool costs_learned = learn_cost(read);
  if (read.r.n_tokens > 0) count_round(read);
  tell_chooser(read, costs_learned);
  if (finish_) return true;  // the reply has ended: the rounds still in flight are read, nothing more is shown
  const flyx_token_logprob* const lps = req_.logprobs ? read.logprobs : nullptr;
  const int bad = rejected(read.r, again);
  if (bad >= 0) return choose_again(read.r, bad, lps);
  const int before = emitted_;
  if (!deliver(read.r, lps) || read.r.stopped) launching_ = false;
  // The round that first showed output still ran while the reader was waiting.
  if (unified_active_) e_->note_growth_work(emitted_ - before, objective_.ms_weight(shown_noted_));
  note_shown();
  if (launching_ && next_disk_stage_ && s_->state_pos() >= next_disk_stage_) stage_due_ = true;
  if (launching_ && unified_active_) check_home();
  return true;
}

// All the device's rows have now been read and checked against the grammar. Only published tokens
// enter the staged prefix, excluding output held for a stop string and rounds after the reply ended.
void Generation::stage_reply() {
  decide_anew();
  const int pos = s_->state_pos();
  if (launching_ && !cancelled() && pos >= next_disk_stage_ && size_t(pos) <= size_t(n_) + reply_.published())
    s_->take_checkpoint(s_->tokens(), pos, false, Session::Anchor::Staging, false, media());
  next_disk_stage_ = s_->disk_cache() ? (int64_t(pos) / kAnchorTokens + 1) * kAnchorTokens : 0;
  stage_due_ = false;
}

// A queued launch can hold the reader past the preceding round's end. Measure consecutive
// publications on the backend clock, never across an idle gap between launches. The first read
// after sharing still tells no price: earlier work could have been running at launch.
bool Generation::read_round(ReadRound* out) {
  out->was = launched_[0];
  const LaunchedRound& was = out->was;
  const double asked_at = os::now_ms();
  if (const int rc = api_->read(s_->seq(), &out->r); rc != 0) return refused("read", rc);
  if (!read_round_logprobs(out->r, out->logprobs)) return false;
  const double read_at = os::now_ms();
  out->device_ms = e_->device_clock().found_done(was.job, asked_at, read_at);
  if (memory_moved_) out->device_ms.reset();  // time waiting on displaced pages is not the layout's
  out->ran = ran_as(was.round, out->r);
  std::copy(launched_ + 1, launched_ + in_flight_, launched_);
  --in_flight_;
  const bool unshared = e_->generations() == 1 && e_->generation_epoch() == was.epoch;
  if (alone_ && !batched_ && unshared) {
    double ms = 0.0;
    if (!was.job.captured) {
      const double since_launch = (was.done_ms > 0 ? was.done_ms : read_at) - was.job.launched_ms;
      if (was.previous_ns && out->r.completed_ns > was.previous_ns) {
        // The predecessor may already have finished when the host came back to launch this one.
        const double between = double(out->r.completed_ns - was.previous_ns) * 1e-6;
        ms = std::min(between, since_launch);
      } else if (was.idle && (!was.held || was.done_ms > 0)) {
        ms = since_launch;
      }
      // Keep DeviceClock's exclusions for the layout, including other work on the device.
      if (out->device_ms && ms > 0) out->device_ms = ms;
      else if (was.held) out->device_ms.reset();
      if (can_time_round_ && out->r.n_tokens > 0) out->took_ms = ms;
    }
    if (in_flight_) {
      LaunchedRound& next = launched_[0];
      if (!next.job.captured) {
        if (!next.idle) next.previous_ns = out->r.completed_ns;
        if (!was.held)
          next.began_ms = read_at;
        else if (was.began_ms > 0 && ms > 0)
          next.began_ms = std::clamp(was.began_ms + ms, next.job.launched_ms, read_at);
      }
      // A synchronous launch behind an already finished round is first observable
      // as the previous result leaves the queue. Observe it before delivering tokens.
      if (next.idle) {
        if (device_ready()) next.done_ms = read_at;
        else next.held = true;
      }
    }
  }
  out->interval_ms = read_at - (trace_read_ms_ > 0 ? trace_read_ms_ : decoding_ms_);
  if (e_->options().verbose) {
    // Unlike a round price this includes idle time. Compare publication intervals only on the backend clock.
    if (trace_read_ms_ > 0 && out->interval_ms > longest_gap_.interval_ms) {
      const auto done = out->r.completed_ns;
      longest_gap_ = {.interval_ms = out->interval_ms,
                      .read_ms = read_at - asked_at,
                      .launch_age_ms = read_at - was.job.launched_ms,
                      .publication_ms = trace_completed_ns_ && done > trace_completed_ns_
                                            ? double(done - trace_completed_ns_) * 1e-6
                                            : 0.0,
                      .emitted = emitted_,
                      .queued = in_flight_,
                      .captured = was.job.captured};
    }
    trace_completed_ns_ = out->r.completed_ns;
  }
  can_time_round_ = true;
  decide_anew();
  turn_from_ms_ = read_at;
  trace_read_ms_ = read_at;
  return true;
}

bool Generation::learn_cost(const ReadRound& read) {
  const RoundChoice& was = read.was.round;
  if (read.took_ms <= 0 || read.ran < 0 || !was.measures_fixed_cost(e_->model(), read.r.n_drafts)) return false;
  RoundCosts& costs = was.lookup ? e_->lookup_costs() : e_->round_costs();
  const size_t i = size_t(read.ran);
  if (!costs.observe(i, read.was.at, read.took_ms)) return false;
  if (read.device_ms && e_->unified_manifest_load() && !was.lookup && was.drafter >= 0 &&
      !e_->round_trees()[i] && !e_->lookup_widths().empty() &&
      e_->widths()[i] == e_->lookup_widths().front())
    e_->lookup_costs().observe_verifier(costs.load_ms(i), *read.device_ms);
  return true;
}

void Generation::count_round(const ReadRound& read) {
  const flyx_round_result& r = read.r;
  const RoundChoice& was = read.was.round;
  const int plan = was.lookup ? -1 : static_cast<int>(was.index);
  s_->record(r, plan);
  const int drafted = was.adaptive ? std::max(0, r.n_drafts) : was.width;  // an adaptive round's: its checkpoint
  flyx_usage& u = result_.usage;
  ++u.rounds;
  u.accepted_drafts += r.n_accepted;
  u.drafted += drafted;
  unified_record_decode_metrics(read, 1 + drafted);
  if (req_.on_round) req_.on_round(drafted, r.n_accepted);
  if (req_.on_round_detail)
    req_.on_round_detail({drafted + 1, drafted, r.n_accepted, r.n_tokens, plan, read.took_ms, read.interval_ms});
  const auto count = [](auto* of, size_t i, auto n) {
    if (of->size() <= i) of->resize(i + 1);
    (*of)[i] += n;
  };
  read_.keep(0.0);
  read_.tokens = r.n_tokens;
  read_.ms = read.device_ms.value_or(0.0);
  if (was.lookup) {
    ++result_.lookup_rounds;
    result_.lookup_accepted += r.n_accepted;
    count(&read_.lookup_rounds, was.index, 1.0);
    read_.lookup_tokens = r.n_tokens;
  } else {
    if (was.drafter >= 0) count(&result_.drafter_rounds, size_t(was.drafter), 1);
    const size_t ran = read.ran >= 0 ? size_t(read.ran) : was.index;
    count(&result_.round_choices, ran, 1);
    count(&result_.round_accepted, ran, r.n_accepted);
    // A round that verified none of its block is counted by the chain it drafted (its widest checkpoint).
    if (was.adaptive && r.n_drafts <= 0)
      count(&read_.stopped, size_t(chain_plan(was.drafter, was.width)), 1.0);
    else
      count(&read_.rounds, ran, 1.0);
    read_.round_tokens = r.n_tokens;
  }
  e_->unified_planner().round_read(read_, emitted_, read.device_ms.has_value());
}

void Generation::tell_chooser(const ReadRound& read, bool costs_learned) {
  const flyx_round_result& r = read.r;
  const RoundChoice& was = read.was.round;
  // A tree's trunk (its first drafts that are the drafter's chain: tree_chain_rows) accepted the accepted tokens it
  // starts with.
  int trunk = -1, trunk_accepted = 0;
  if (!was.lookup && e_->round_trunks()[was.index] > 0) {
    trunk = tree_chain_rows(r.parents, r.n_drafts, e_->round_trunks()[was.index]);
    while (trunk_accepted < r.n_accepted && trunk_accepted < trunk &&
           r.drafts[trunk_accepted] == r.tokens[trunk_accepted])
      ++trunk_accepted;
  }
  s_->rounds().result(was, r.n_tokens > 0, r.n_accepted, s_->tokens(), in_flight_, !finish_, trunk_accepted,
                      was.adaptive ? r.n_drafts : -1, r.draft_prob, r.draft_margin, read.took_ms, costs_learned, trunk);
  // What the round's drafts were accepted for teaches its drafter's trees (TreeCalibration): its own tree's edges, or
  // its chain's (each draft its walk's choice).  Not a round its stop or limit ended (its
  // drafts past the stop went untested), nor relaxed acceptance (a draft accepted that is not the target's choice).
  if (r.n_tokens > 0 && !finish_ && !r.stopped && !was.lookup && was.drafter >= 0 && g_.accept_min_p <= 0.f &&
      g_.accept_typical <= 0.f && e_->drafts_trees(was.drafter))
    e_->tree_calibration()->observe(was.drafter, r.drafts, r.parents, r.draft_prob, r.n_drafts, r.tokens, r.n_accepted);
}

bool Generation::choose_again(const flyx_round_result& r, int bad, const flyx_token_logprob* lps) {
  // Token `bad` was chosen by the row that read the token before it, at position `at`.
  const int at = r.position - r.n_tokens + bad;
  flyx_round_result head = r;
  head.n_tokens = bad;
  head.stopped = 0;
  const bool more = deliver(head, lps);
  note_shown();
  for (int k = 0; k < in_flight_; ++k) {  // the rounds behind it ran on what is now undone
    flyx_round_result behind{};
    const double asked_at = os::now_ms();
    if (const int rc = api_->read(s_->seq(), &behind); rc != 0) return refused("read", rc);
    e_->device_clock().found_done(launched_[k].job, asked_at, os::now_ms());
    s_->record(behind, launched_[k].round.lookup ? -1 : static_cast<int>(launched_[k].round.index));
  }
  in_flight_ = 0;
  decide_anew();
  if (const int rc = api_->rewind(s_->seq(), at, s_->tokens()[size_t(at)]); rc != 1)
    return refused("grammar rollback", rc, "outside the window");
  s_->rolled_back(at);
  // The reply is shorter now: what the penalties count is its tokens up to the one at `at`.
  if (!penalize(s_->tokens().data() + n_, at + 1 - n_)) return false;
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
  if (longest_gap_.interval_ms > 0) {
    const auto& g = longest_gap_;
    log::info("flyx: longest decode gap after %d tokens: %.2f ms (before read %.2f, read %.2f, since launch %.2f, "
              "between backend publications %.2f, queued %d, captured %d)",
              g.emitted, g.interval_ms, g.interval_ms - g.read_ms, g.read_ms, g.launch_age_ms, g.publication_ms,
              g.queued, int(g.captured));
  }
  if (memory_moved_) {  // rounds that waited for the pages Windows moved
    forget_round_times();
    s_->rounds().forget_ratios();
  }
  u.new_tokens = emitted_;
  if (unified_active_ && result_.usage.rounds > 0) {
    e_->ingest_router_hits(/*is_decode=*/true);
  }
  if (unified_active_) {
    std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());
    unified_loop_.reply_ended();
  }
  e_->host_keep().first_request_done(s_->snapshot_store_reserved());
  keep_conversation(reply_.tokens(), reply_.published(), result_.stop_token);
  return ended(finish_);
}

void Generation::unified_record_decode_metrics(const ReadRound& read, int rows) {
  const double elapsed_ms = read.took_ms;
  if (!unified_active_ || !(elapsed_ms > 0.0)) return;
  // Sampling is decided first, once per round: the rounds not sampled (>= 99%) pay nothing below.
  if (!unified_loop_.sample_decode_round(elapsed_ms)) return;
  plan::ExecutionMetrics m;
  m.rows = rows;
  m.ctx_pos = read.was.at;
  m.is_decode_round = true;
  m.compute_ms = elapsed_ms;
  // The old K/V tiers (--kv-gpu) and low-bit copies hold K/V where no layout says.
  if (const flyx_seq_size& seq = s_->bytes(); seq.copies == 0 && seq.host_mapped == 0) {
    std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());  // the allocator's state, as solves hold it
    const int drafter = read.was.round.drafter;
    // A lookup verifies several rows without a drafter. A block may run even if it verifies no drafts.
    int steps = 0;
    if (drafter >= 0) steps = e_->model().drafts_sequentially(drafter) ? std::max(1, rows - 1) : 1;
    m.round_reads = unified_loop_.round_reads(rows, read.was.at, steps);
  }
  unified_loop_.push_decode_sample(m);  // the round sample_decode_round granted above, counted once
}

}  // namespace flyx
