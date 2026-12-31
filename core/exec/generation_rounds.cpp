// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A reply's rounds: chosen, launched and read, their tokens delivered.
#include "core/exec/generation.h"

#include <algorithm>
#include <mutex>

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
  if (n < r.n_tokens) {
    const char* detail = api_->last_error();
    return fail(std::string("read_logprobs: ") +
                    (detail && *detail ? detail : "returned fewer logprobs than emitted tokens"),
                true, flyx_is_oom(n));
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
    fail(std::string("launch: ") + api_->last_error(), true, flyx_is_oom(launch_rc));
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
    if (!require_decode_home()) return false;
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
    return fail(std::string("read: ") + api_->last_error(), true, flyx_is_oom(rc));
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
  // its chain's (each draft its walk's choice).  Not a round its stop or limit ended (its
  // drafts past the stop went untested), nor relaxed acceptance (a draft accepted that is not the target's choice).
  if (r.n_tokens > 0 && !finish_ && !r.stopped && !was.lookup && was.drafter >= 0 && g_.accept_min_p <= 0.f &&
      g_.accept_typical <= 0.f && e_->drafts_trees(was.drafter))
    e_->tree_calibration()->observe(was.drafter, r.drafts, r.parents, r.draft_prob, r.n_drafts, r.tokens, r.n_accepted);
  if (finish_) return true;  // the reply has ended: the rounds still in flight are read, nothing more is shown
  const int bad = rejected(r, again);
  if (bad >= 0) return choose_again(r, bad, req_.logprobs ? lps : nullptr);
  if (!deliver(r, req_.logprobs ? lps : nullptr) || r.stopped) launching_ = false;
  if (launching_ && next_disk_stage_ && s_->state_pos() >= next_disk_stage_) stage_due_ = true;
  if (unified_active_ && launching_) {
    const int64_t live_pos = std::max<int64_t>(int64_t(s_->state_pos()), int64_t(s_->tokens().size()));
    if (unified_decode_replan_at_ > 0 && live_pos >= unified_decode_replan_at_) {
      unified_replan_due_ = true;
    } else if (e_->follow_device_memory()) {
      memory_moved_ = unified_replan_due_ = true;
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
      return fail(std::string("read: ") + api_->last_error(), true, flyx_is_oom(rc));
    s_->record(behind, launched_[k].lookup ? -1 : static_cast<int>(launched_[k].index));
  }
  in_flight_ = 0;
  if (const int rc = api_->rewind(s_->seq(), at, s_->tokens()[size_t(at)]); rc != 1)
    return fail(std::string("grammar rollback: ") + (api_->last_error() ? api_->last_error() : "outside the window"),
                true, flyx_is_oom(rc));
  s_->rolled_back(at);
  // The reply is shorter now: what the penalties count is its tokens up to the one at `at`.
  if (penalized()) {
    if (const int rc = api_->set_reply(s_->seq(), s_->tokens().data() + n_, at + 1 - n_); rc != 0)
      return fail(std::string("set_reply: ") + api_->last_error(), true, flyx_is_oom(rc));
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
  if (memory_moved_) {  // rounds that waited for the pages Windows moved
    forget_round_times();
    s_->rounds().forget_ratios();
  }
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

}  // namespace flyx
