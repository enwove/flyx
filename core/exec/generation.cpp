// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/generation.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <random>

#include "core/grammar/grammar.h"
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
  e_->end_prefill_loan(*s_, request_started_);
  if (request_started_) api_->request_boundary(s_->seq(), 0);
  e_->settle_loan_return();  // a loan's return the backend refused while this request was open
  shadow_end();
  e_->generation_ended();
  s_->set_in_use(false);
}

void Generation::shadow_begin(int reused) {
  PlanShadow* sh = e_->plan_shadow();
  if (!sh || req_.prefill_only) return;
  shadow_ = sh->begin(api_, e_->bmodel(), reused, n_ - reused, req_.ignore_eos ? max_new_ : 0, &s_->plan());
  shadowed_ = shadow_.ok;
  // A live plan only while this request has the model to itself (no other generation's rounds in flight, and none
  // begins on another thread while the plan is applied).
  e_->while_sole_generation([&] { sh->apply_live(api_, e_->bmodel(), &shadow_); });
  shadow_epoch_ = e_->generation_epoch();
}

// After the backend's request boundary (the mapped path counts the request's routes there): the record, unless
// another request shared the device meanwhile (the counters would mix them).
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
      // Another session's generation holds a prefill loan: it ends the loan at its next pass boundary (its wide
      // workspace freed, its experts returned at the sole request's barrier), and this request starts after that.
      if (e_->loan_held_elsewhere(*s_)) {
        e_->request_loan_yield();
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
  e_->end_prefill_loan(*s_, request_started_);
  error_ = std::move(msg);
  failed_ = true;
  if (reset) {
    // The rounds it launched and has not read go first, their results dropped (nothing reads them after this): a
    // backend may refuse to reset a sequence with one unread (the CUDA one waits for them at a rewind and drops them,
    // the state then unknown past the host's position), and the session's next request would find them.  The first
    // read that fails ends it, as one would again.
    flyx_round_result r{};
    while (in_flight_ > 0 && api_->read(s_->seq(), &r) == 0) --in_flight_;
    in_flight_ = 0;
    s_->reset_after_error();
  }
  phase_ = Phase::kDone;
  return false;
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
  if (s_->capacity() < request_capacity(*e_, req_)) return fail("request exceeds the allocated sequence capacity", false);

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
  thinking_ = ThinkingBudget(req_.thinking_open, req_.thinking_close, req_.thinking_budget, req_.thinking_inside);
  // A grammar or a spent thinking budget: the first token is chosen under the mask (nothing to undo before it);
  // later tokens are checked after each round.
  if (!req_.prefill_only && constrained()) {
    mask_.resize(size_t((e_->model().desc().vocab + 31) / 32));
    if (req_.grammar || thinking_.forced() >= 0) {
      fill_mask();
      g_.mask = mask_.data();
    }
  }

  // Park and restore in one scheduler step. Time the incoming prefill from its own preparation.
  const auto* media = req_.media_spans.empty() ? nullptr : &req_.media_spans;
  if (req_.park_previous) s_->park_for(prompt, &result_.parked, media);
  started_ms_ = os::now_ms();
  prefill_epoch_ = e_->generation_epoch();
  std::string err;
  fresh_ = fresh_passes();
  // A live state a prefill stopped between passes left serves the reads at or past Session::live_reads() only: this
  // prompt continues it where its own first read past it is one of those (one that ends at the live state reads it
  // there, as its head replayed from it would: Session::prepare).
  auto serves = [&] {
    const int live = s_->state_pos();
    return s_->live_reads() <= live || (live < n_ && plan(live) >= s_->live_reads());
  };
  live_ok_ = serves();
  int reused = s_->prepare(prompt, &result_.reuse, &err, media, live_ok_, true, fresh_);
  if (reused < 0) return fail(err, true);
  // The request's plan (Engine::plan_boundary), its prefix reuse known: before its request boundary opens, as the
  // backend moves expert residency at quiescence alone.  Its time counts in the request's, the first token's too.
  // The state it moved (Session::relayout) serves the reads it served where it is where it was, else every read.
  if (e_->plan_boundary(*s_, req_, reused, &result_.plan_note)) {
    if (!s_->seq()) return fail("the request's plan left the session no sequence (" + s_->init_error() + ")", false);
    live_ok_ = serves();
    reused = s_->prepare(prompt, &result_.reuse, &err, media, live_ok_, true, fresh_);
    if (reused < 0) return fail(err, true);
  }
  result_.plan = e_->plan_facts(s_->plan());
  pos_ = reused;
  phase_ = Phase::kAdmission;
  return true;
}

bool Generation::admit(bool wait) {
  std::string loan_note;
  // A live state a stopped prefill left, whose reads it limited (Session::live_reads: it continues where this prompt's
  // first read past it is at or past them, start()'s serves), runs the session's own passes, whose reads that was
  // judged by: a prefill loan's wider ones take their checkpoints elsewhere.
  const bool lend = s_->live_reads() <= pos_;
  const auto opened = e_->open_request(*s_, pos_, n_, lend, wait, &prefill_loaned_, &loan_note);
  if (!opened) {
    if (wait) os::sleep_us(1000);
    return false;
  }
  if (*opened != 0) return fail(api_->last_error(), false);
  request_started_ = api_->request_boundary != nullptr;
  if (!loan_note.empty()) {
    if (!result_.plan_note.empty()) result_.plan_note += "; ";
    result_.plan_note += loan_note;
  }
  int reused = pos_;
  const auto& prompt = req_.prompt;
  const auto* media = req_.media_spans.empty() ? nullptr : &req_.media_spans;
  // Penalties count the reply's tokens, and a reply starts here with none.
  if (!req_.prefill_only && penalized() && api_->set_reply(s_->seq(), nullptr, 0) != 0)
    return fail(std::string("set_reply: ") + api_->last_error(), true);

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
    reused = s_->prepare(prompt, &result_.reuse, &err, media, live_ok_, /*allow_replay=*/false, fresh_);
    if (reused < 0) return fail(err, true);
    if (!req_.prefill_only && penalized() && api_->set_reply(s_->seq(), nullptr, 0) != 0)
      return fail(std::string("set_reply: ") + api_->last_error(), true);
  }
  result_.usage.prompt_tokens = n_;
  result_.usage.reused_tokens = reused;
  shadow_begin(reused);
  if (req_.on_prefill) req_.on_prefill(reused, n_);
  plan(reused);
  pass_ = 0;
  pos_ = reused;
  phase_ = Phase::kPrefill;
  return true;
}

int Generation::plan(int from) {
  // The rest of the prompt goes in passes cut at the checkpoint positions
  // (the last two message boundaries past the reused part); the last pass
  // chooses the first token when a reply is requested. Cuts and pass ends sit on multiples of the
  // backend's prefill alignment, so every pass after the first starts where a
  // fresh prefill would reproduce it bit for bit (numerics.md: K); a
  // checkpoint at a message boundary keeps the boundary before it.  The passes: prefill_passes.h.
  from_ = from;
  const int align = e_->prefill_align();
  cuts_.clear();
  for (int32_t at : req_.checkpoints) {
    // A boundary at the prompt's very end: a template that opens the reply with nothing of its own (Inkling-2's), so
    // that the conversation ends where the prompt does.  No pass is cut there; prefill() keeps the last pass's start.
    if (at == n_) ends_at_boundary_ = true;
    at = at / align * align;
    if (at > from && at < n_ && !vision::inside_media_span(req_.media_spans, at)) cuts_.push_back(at);
  }
  std::sort(cuts_.begin(), cuts_.end());
  cuts_.erase(std::unique(cuts_.begin(), cuts_.end()), cuts_.end());
  if (cuts_.size() > 2) cuts_.erase(cuts_.begin(), cuts_.end() - 2);
  passes_ = prefill_passes(pass_cuts(from));
  plan_reads();
  return read_past(from);
}

int Generation::read_past(int at) const {
  const auto read = std::upper_bound(reads_.begin(), reads_.end(), at);
  assert(read != reads_.end());  // at < n_, the last read
  return *read;
}

PassCuts Generation::pass_cuts(int from) const {
  PassCuts pc;
  pc.from = from;
  pc.n = n_;
  pc.align = e_->prefill_align();
  // The engine's passes, no wider than the session's sequence was made for, or its prefill loan's, and the backend's
  // rows within them.
  pc.chunk = e_->active_prefill_chunk(*s_);
  pc.base = e_->prefill_base();
  pc.rows = e_->active_backend_rows(*s_);
  pc.snapshot = api_->prefill_snapshot != nullptr;
  for (const int at : cuts_)
    if (at > from) pc.cuts.push_back(at);
  // Where a fresh prefill of the prompt ends in a pass longer than a round's rows, so do the passes from a state past
  // its last cut: each longer than a round's rows too, the first as long as the rest allow (first_long_pass;
  // numerics.md: K, the same bits in any pass longer than that).  From a state on the fresh prefill's grid they are
  // its own passes; Session::prepare restarts a round tail only where they can be such passes (restart_serves).
  pc.long_from = fresh_.last >= 0 && n_ - fresh_.last > FLYX_MAX_ROWS ? fresh_.cut : -1;
  // The backend keeps a crossed cut's state only as far back from the pass end as the session's rings hold its window
  // (seq_limits' max_snap_lag; a wide prefill loan's pass may run further): a cut further back ends the pass there.
  pc.snap_lag = e_->pass_limits(*s_).max_snap_lag;
  return pc;
}

void Generation::plan_reads() {
  // Where a later step reads the state the passes leave (prefill_reads): the checkpoints they take (at the cuts, at a
  // pass's start for a cache's prefix, a prompt asked again or a round tail) and the prompt's end, where drafting
  // starts and its own checkpoint is (at the last multiple of the alignment it reaches).
  const int align = e_->prefill_align();
  reads_ = cuts_;
  for (const PrefillPass& p : passes_)
    if (anchor_at(p) != Session::Anchor::None || before_last(p) || tail_pass(p)) reads_.push_back(p.begin);
  reads_.push_back(n_ / align * align);
  reads_.push_back(n_);
  std::sort(reads_.begin(), reads_.end());
}

FreshPasses Generation::fresh_passes() const {
  FreshPasses fresh;
  for (int32_t at : req_.checkpoints)  // a fresh request's last cut: its passes restart there (prefill_passes.h)
    if (at > 0 && at < n_ && !vision::inside_media_span(req_.media_spans, at)) fresh.cut = std::max(fresh.cut, int(at));
  // Its last pass on the caller's split, on the load's own grid (prefill_base): passes joined wider keep its last pass
  // of a round's rows or fewer, so a fresh prefill ends in a long pass, or not, as at the load's size (a 2,049-token
  // prompt in passes of 1,024 joined to 4,096: a pass of 2,048 rows and the last row's round; on the joined grid it
  // was one pass of 2,049); the backend's rows cut only runs of longer passes, so a last pass of a round's rows
  // starts there in the passes run too.
  const int chunk = e_->prefill_base();
  if (e_->prefill_align() == 1 && chunk > FLYX_MAX_ROWS) fresh.last = fresh.cut + (n_ - 1 - fresh.cut) / chunk * chunk;
  return fresh;
}

// A checkpoint at a pass's start for a prefix a cache keeps (Session::Anchor): inspect, but never split, the passes
// chosen.  A checkpoint just before the client's boundary is usable even when the following message changes;
// inserting a short pass here could change the math.  Before the first pass, the reused state can come directly from
// decode and must not become a restorable prefill checkpoint.
Session::Anchor Generation::anchor_at(const PrefillPass& p) const {
  if (p.begin <= from_) return Session::Anchor::None;
  const auto mark = std::lower_bound(req_.cache_prefixes.begin(), req_.cache_prefixes.end(), p.begin);
  if (p.begin <= req_.system_end && req_.system_end < p.end) return Session::Anchor::System;
  if ((mark != req_.cache_prefixes.end() && *mark < p.end) ||
      ((s_->disk_cache() || !req_.cache_prefixes.empty()) &&
       (p.begin - 1) / kAnchorTokens != (p.end - 1) / kAnchorTokens))
    return Session::Anchor::Prefix;
  return Session::Anchor::None;
}

// Keep the preceding prefill pass boundary for prefill-only prompts and prompts whose conversation ends where they do
// (ends_at_boundary_): with replay_head, exact repeats replay directly from the prompt-end checkpoint, while prompts
// edited near the end (or backends without replay_head) still resume from this pass boundary instead of recomputing
// from scratch.  Before the first pass, the reused state can come directly from decode and must not become a
// restorable prefill checkpoint.
bool Generation::before_last(const PrefillPass& p) const {
  return (req_.prefill_only || ends_at_boundary_) && p.end == n_ && n_ % e_->prefill_align() == 0 &&
         p.begin > from_;
}

// The last pass of a round's rows or fewer where the engine's passes (or its prefill loan's) are longer (alignment
// 1): its start, past the reused state, may be its round tail's, which keeps a checkpoint there (prefill()).
bool Generation::tail_pass(const PrefillPass& p) const {
  return p.end == n_ && p.end - p.begin <= FLYX_MAX_ROWS && e_->prefill_align() == 1 &&
         e_->active_prefill_chunk(*s_) > FLYX_MAX_ROWS && p.begin > from_;
}

bool Generation::prefill(bool wait) {
  const auto& prompt = req_.prompt;
  const auto* media = req_.media_spans.empty() ? nullptr : &req_.media_spans;
  if (cancelled()) {  // between passes: only expose live state if it does not split a MediaSpan
    e_->end_prefill_loan(*s_, request_started_);
    if (vision::inside_media_span(req_.media_spans, pos_)) {
      s_->reset_after_error();
    } else {
      // A read before told_ that reaches back past pos_ (one before pos_ + reach_) may take in what the passes left
      // out (prefill_reads), and one before live_reads() what the state they continued lacks: a later prompt
      // continues this one from a read at or past both.
      const int reads = told_ > pos_ ? std::min(pos_ + reach_, told_) : 0;
      s_->advanced(prompt, pos_, media, std::max(s_->live_reads(), reads));
      if (checkpoint_due_)
        s_->take_checkpoint(prompt, pos_, due_keep_, Session::Anchor::None, false, media);
    }
    result_.usage.prefill_ms = os::now_ms() - started_ms_;
    result_.usage.finish_reason = FLYX_FINISH_CANCEL;
    phase_ = Phase::kDone;
    return false;
  }
  // Between-pass preemption return: when another request arrived while a prefill loan is active, synchronize the
  // completed pass, free the temporary wide workspace, return lent experts, and yield so the scheduler admits
  // waiting requests immediately before remaining passes continue on the base plan.  They go on in the session's own
  // rows, every row the bits the loan's passes gave it (numerics.md: K): where the backend ran the loan's passes as
  // they are, this pass ends one of them, on the grid of the whole base passes they join or at a cut, and the passes
  // from here are the session's own; where its rows cut them again, what is left of them is cut again by the
  // session's rows (cut_runs; at least min_prefill_rows where a loan's are cut: Engine::begin_prefill_loan).  The
  // passes that ran were told of the reads of the loan's passes (prefill_reads): those past here end the runs cut
  // again (PassCuts::reads), so no checkpoint from here comes before the read the last pass was told of.
  if (e_->loan_yield_due(*s_)) {
    const bool cut = e_->active_backend_rows(*s_) < e_->active_prefill_chunk(*s_);
    e_->end_prefill_loan(*s_, request_started_);
    const std::vector<PrefillPass> rest(passes_.begin() + std::ptrdiff_t(pass_), passes_.end());
    PassCuts pc = pass_cuts(pos_);
    pc.reads.assign(std::upper_bound(reads_.begin(), reads_.end(), pos_), reads_.end());
    passes_ = cut ? cut_runs(rest, pc) : prefill_passes(pc);
    pass_ = 0;
    plan_reads();
    return true;
  }
  const int align = e_->prefill_align();
  while (cut_ < cuts_.size() && cuts_[cut_] <= pos_) ++cut_;
  // A cut the pass crosses needs no pass of its own: the backend keeps the state there (checkpoint() gives it, the
  // bits a pass ending there gives), and the pass goes on to its end.  A short prompt cut at its last message
  // boundary took two passes, each reading every weight (the 27B: 52 ms for 44 tokens against 28 in one); a 3.6K-token
  // chat whose boundary fell 37 tokens before its end, 261 ms against 217.
  const PrefillPass& pass = passes_[pass_++];
  const int end = pass.end, crossed = pass.crossed;
  Session::Anchor anchor = anchor_at(pass);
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
  if (checkpoint_due_ || anchor != Session::Anchor::None || before_last(pass) || tail_here) {
    if (!vision::inside_media_span(req_.media_spans, pos_)) {
      s_->advanced(prompt, pos_, media, 0);  // at a read, or past a cut the pass before crossed: read anywhere past it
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
      if (e_->can_time_loan_pass(*s_, end)) epoch = e_->generation_epoch();
    });
  }
  const double submitted = epoch ? os::now_ms() : 0;
  if (!multimodal) {
    // A text prompt's checkpoints are where reads_ says (a media span moves the backend's own snapshot).
    const int read = read_past(pos_);
    if (api_->prefill_reads) {
      const int reach = api_->prefill_reads(s_->seq(), read);
      if (reach < 0) return fail(std::string("prefill_reads: ") + api_->last_error(), true);
      if (reach > 0) told_ = read, reach_ = reach;
    }
    ++shadow_passes_;
    if (api_->prefill(e_->active_prefill_plan(*s_), s_->seq(), prompt.data() + pos_, end - pos_, sample ? &g_ : nullptr) !=
        0)
      return fail(std::string("prefill: ") + api_->last_error(), true);
    if (epoch) {
      int ready = 0;
      while ((ready = api_->ready(s_->seq())) == 0) os::sleep_us(50);
      const double elapsed = os::now_ms() - submitted;
      if (ready > 0) e_->while_sole_generation([&] {
        if (e_->generation_epoch() == *epoch) e_->note_pass_time(end - pos_, elapsed);
      });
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
    if (api_->prefill_ex(e_->active_prefill_plan(*s_), s_->seq(), &in, sample ? &g_ : nullptr) != 0)
      return fail(std::string("prefill_ex: ") + api_->last_error(), true);
  }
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
  s_->advanced(prompt, n_, media, 0);
  if (tail_start_ >= 0) s_->round_tail(tail_start_, n_);
  g_.mask = nullptr;  // rounds run unmasked unless a token has to be chosen again
  phase_ = Phase::kFinishPrefill;
  return true;
}

void Generation::fill_mask() {
  const size_t words = mask_.size();
  if (req_.grammar) req_.grammar->allowed(mask_.data());
  else std::fill(mask_.begin(), mask_.end(), ~0u);
  const int32_t f = thinking_.forced();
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

int Generation::rejected(const flyx_round_result& r) {
  if (finish_ || !constrained()) return -1;
  for (int i = 0; i < r.n_tokens; ++i) {
    if (!thinking_.allows(r.tokens[i])) return i;
    if (req_.grammar && !req_.grammar->accept(r.tokens[i])) return i;
    thinking_.take(r.tokens[i]);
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

bool Generation::finish_prefill() {
  if (req_.prefill_only) {
    // No ring entry was requested. Capturing the end checkpoint waits for the last prefill pass.
    if (!checkpoint_prompt_end()) return fail("could not checkpoint the prefilled prompt", true);
    e_->end_prefill_loan(*s_, request_started_);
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
  s_->record(r, -2);
  if (rejected(r) >= 0) return fail("the first token does not fit the reply's grammar or thinking budget", true);
  // Free the temporary wide workspace and restore lent expert pages before decode begins so decode runs at full
  // base residency; include the return time honestly in prefill_ms rather than decode_ms.
  if (e_->owns_prefill_loan(*s_)) {
    e_->end_prefill_loan(*s_, request_started_);
    result_.plan.experts = e_->plan_facts(s_->plan()).experts;
  }
  result_.usage.prefill_ms = os::now_ms() - started_ms_;
  const bool multimodal = !req_.media_spans.empty() || !req_.prompt_embed_rows.empty() || req_.has_mrope;
  // The pass-compute curve is one session's passes with the device to themselves: a prefill that shared it (another
  // generation of the engine under way, the scheduler's other requests or a C API caller's on another thread, or
  // begun or ended since its start) took their work's time too, and tells nothing of the curve.
  const bool unshared = e_->generations() == 1 && e_->generation_epoch() == prefill_epoch_;
  if (!multimodal && unshared && !prefill_loaned_ && result_.usage.reused_tokens == 0 && !replayed_first_ &&
      tail_start_ < 0 && n_ <= s_->plan().layout.device_positions) {
    e_->observe_prefill_compute(n_, result_.usage.prefill_ms);
  }
  // The first token goes out before the checkpoint: nothing is in flight until the rounds below, so the checkpoint
  // takes the same state after it, and its copies (and a slot's first use: pinning its host memory, ~30 ms on the
  // 27B) stay off the time to the first token.
  const bool more = deliver(r);
  checkpoint_prompt_end();
  decoding_ms_ = os::now_ms();

  // Rounds.  Which one to launch, and how many may be in flight, is the
  // session's RoundChooser's to say (core/speculation/chooser.h).
  RoundChooser& rounds = s_->rounds();
  if (!rounds.configured())
    rounds.configure(&e_->widths(), &e_->round_drafters(), &e_->round_ms(), &e_->lookup_widths(), &e_->round_trunks(),
                     &e_->lookup_ms(), &e_->adaptive_checkpoints(), &e_->round_ms_per_token(), e_->round_ms_at(),
                     e_->round_tokens(), e_->round_costs(), e_->lookup_costs());
  // The reference for grammar tests masks every round's first token, one round at a time.
  every_ = req_.grammar && req_.grammar_reference;
  const std::vector<size_t>& cycle = e_->options().cycle;
  if (!cycle.empty()) rounds.cycle(cycle);  // a measurement's rounds, from the reply's first on
  // Wide lookup rounds only without penalties, relaxed acceptance or a grammar: their head chooses plain rows.
  const bool wide = !req_.grammar && g_.presence_penalty == 0.f && g_.frequency_penalty == 0.f &&
                    g_.accept_min_p <= 0.f && g_.accept_typical <= 0.f;
  const bool adaptive = e_->options().adaptive && !every_ && g_.accept_min_p <= 0.f && g_.accept_typical <= 0.f;
  rounds.begin(e_->options().lookup && !every_ && cycle.empty(), wide, adaptive);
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

void Generation::prepare_round(const RoundChoice& round, bool masked, flyx_gen_params* params, flyx_plan** plan) {
  *params = g_;
  // A token the thinking budget forces is chosen under the mask from the start, not chosen again after: where no round
  // is in flight, so that the budget's state is the reply's.  Behind one in flight it may be stale (that round may
  // write the forced token, or the marker's last), and a mask from it would force the token again: such a round goes
  // unmasked, rejected() checks it when it is read.  No mask once the reply the grammar holds has ended (rejected()):
  // its matcher has none to give.  On the reply's opening round with none in flight, also mask when the grammar allows
  // exactly one token (e.g. a required role/content marker right after prefill), avoiding an unmasked rejection,
  // rollback, and discarded in-flight round.
  masked = (masked || (thinking_.forced() >= 0 && in_flight_ == 0)) && constrained();
  if (masked) {
    fill_mask();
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

bool Generation::launch(const RoundChoice& round, bool masked) {
  flyx_gen_params params{};
  flyx_plan* plan = nullptr;
  prepare_round(round, masked, &params, &plan);
  launch_epoch_[in_flight_] = e_->generation_epoch();
  const double launching = os::now_ms();  // the launch's own time is the round's (a backend may run it there)
  if (api_->launch(plan, s_->seq(), &params) != 0) {
    fail(std::string("launch: ") + api_->last_error(), true);
    return false;
  }
  launch_ms_[in_flight_] = alone_ && !batched_ ? launching : kUntimed;
  launch_at_[in_flight_] = static_cast<int>(s_->tokens().size());
  launch_idle_[in_flight_] = in_flight_ == 0;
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
  return in_rounds() && !stage_due_ && int64_t(emitted_) + in_flight_ < max_new_ &&
         in_flight_ < (every_ ? 1 : s_->rounds().in_flight_limit());
}

bool Generation::next_round(NextRound* out) {
  if (!round_ready()) return false;
  const RoundChoice round = s_->rounds().next(s_->tokens(), in_flight_);
  prepare_round(round, every_, &out->g, &out->plan);
  out->round = round;
  out->rows = round.width + 1;
  return true;
}

bool Generation::round_candidates(std::vector<RoundCandidate>* out) {
  if (!round_ready()) return false;
  s_->rounds().candidates(s_->tokens(), in_flight_, out);
  if (g_.accept_min_p > 0.f || g_.accept_typical > 0.f)
    for (auto& c : *out) c.batchable = false;  // relaxed acceptance runs alone (launch_batch)
  return !out->empty();
}

void Generation::commit_round(const RoundChoice& choice, NextRound* out) {
  s_->rounds().commit(choice, in_flight_);
  prepare_round(choice, every_, &out->g, &out->plan);
  out->round = choice;
  out->rows = choice.width + 1;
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
  // Rounds in flight (two, FLYX_MAX_IN_FLIGHT): the device runs round k + 1 while the host handles round k.
  bool launched = false;
  while (!batched_ && round_ready()) {
    if (!launch(rounds.next(s_->tokens(), in_flight_), every_)) return false;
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
  ++rounds_read_;
  const double read_at = os::now_ms();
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
  if (took > 0 && ran >= 0 && was.measures_fixed_cost(e_->model()))
    if (RoundCosts* costs = was.lookup ? e_->lookup_costs() : e_->round_costs())
      costs->observe(size_t(ran), ran_at, took);
  read_ms_ = read_at;
  if (r.n_tokens > 0) {
    s_->record(r, was.lookup ? -1 : static_cast<int>(was.index));
    flyx_usage& u = result_.usage;
    ++u.rounds;
    u.accepted_drafts += r.n_accepted;
    const int drafted = was.adaptive && r.n_drafts > 0 ? r.n_drafts : was.width;
    u.drafted += drafted;
    if (req_.on_round) req_.on_round(drafted, r.n_accepted);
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
  rounds.result(was, r.n_tokens > 0, r.n_accepted, s_->tokens(), in_flight_, !finish_, trunk_accepted,
                was.adaptive ? r.n_drafts : -1, r.draft_prob, r.draft_margin, took);
  if (finish_) return true;  // the reply has ended: the rounds still in flight are read, nothing more is shown
  const int bad = rejected(r);
  if (bad >= 0) return choose_again(r, bad);
  if (!deliver(r) || r.stopped) launching_ = false;
  if (launching_ && next_disk_stage_ && s_->state_pos() >= next_disk_stage_) stage_due_ = true;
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
  ++result_.grammar_fixes;
  if (!more || !flyx_room(at, e_->options().max_ctx)) return finish_up();
  if (!launch(s_->rounds().next_drafted(static_cast<int>(s_->tokens().size())), true)) return false;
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
  e_->plan_observe(result_.plan, u.reused_tokens, n_, result_.output_tokens(), u);
  e_->observe_first_request(s_->snapshot_store_reserved());
  s_->publish(req_.prompt, reply_.tokens(), reply_.published(), result_.stop_token,
              req_.media_spans.empty() ? nullptr : &req_.media_spans,
              req_.rendered_text.empty() ? nullptr : &req_.rendered_text,
              req_.rendered_images.empty() ? nullptr : &req_.rendered_images, &req_.prompt_encoding);
  phase_ = Phase::kDone;
  return false;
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
