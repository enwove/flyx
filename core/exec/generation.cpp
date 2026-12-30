// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A request's life on its session: its phases in turn, its failure and its end.
#include "core/exec/generation.h"

#include <algorithm>
#include <utility>

#include "core/os/log.h"

namespace flyx {

RoundLaunch launch_round_of(const Engine& engine, flyx_seq* const* seqs, size_t n,
                            const std::function<int()>& launch) {
  const auto& api = *engine.api();
  const auto captures = [&] {
    uint64_t attempts = 0;
    if (api.graph_capture_attempts)
      for (size_t i = 0; i < n; ++i) attempts += api.graph_capture_attempts(seqs[i]);
    return attempts;
  };
  RoundLaunch out;
  const uint64_t before = captures();
  const double called_at = os::now_ms();
  out.rc = launch();
  const double returned_at = os::now_ms();
  if (out.rc != 0) return out;
  out.captured = captures() != before;
  // A backend can run the whole round in the call. A graph capture holds the host before the round runs.
  out.job = engine.device_clock().launched(out.captured ? returned_at : called_at, returned_at);
  out.paced_ms = out.captured ? 0.0 : returned_at - called_at;
  return out;
}

Generation::Generation(Session* s, const GenerateRequest& req, TextSink sink)
    : Generation(s, req, s->engine()->reply_objective(req), std::move(sink)) {}

Generation::Generation(Session* s, const GenerateRequest& req, const plan::ReplyObjective& objective, TextSink sink)
    : s_(s), e_(s->engine()), api_(s->engine()->api()), req_(req), objective_(objective),
      reply_(s->engine()->tokenizer(), req.stop, std::move(sink), req.stream_token_ids) {
  s_->set_in_use(true);
  e_->generation_began();
}

Generation::~Generation() {
  if (pass_.pending) e_->device_clock().abandon(&pass_, os::now_ms());
  restore_forced_width();
  if (request_started_ && s_->seq()) api_->request_boundary(s_->seq(), 0);
  e_->unified_planner().generation_decoded(emitted_, result_.usage.rounds);
  e_->generation_ended();
  s_->set_in_use(false);
}

bool Generation::device_ready() {
  const bool ready = api_->ready(s_->seq()) != 0;  // an error counts: the call that follows reports it
  if (!ready) (in_flight_ > 0 ? launched_[0].job : pass_).watched_ms = os::now_ms();
  return ready;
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
      if (!wait) {
        const double asked_at = os::now_ms();
        if (!device_ready()) return Progress::kBusy;
        if (ran_) e_->device_clock().found_done(pass_, asked_at, os::now_ms());
      }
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

bool Generation::refused(const char* call, int rc, const char* otherwise) {
  const char* detail = api_->last_error();
  return fail(std::string(call) + ": " + (detail && *detail ? detail : otherwise), true, flyx_is_oom(rc));
}

bool Generation::ended(int finish_reason) {
  result_.usage.finish_reason = finish_reason;
  restore_forced_width();
  phase_ = Phase::kDone;
  return false;
}

void Generation::keep_conversation(const std::vector<int32_t>& reply, size_t published, int32_t stop_token) {
  s_->publish(req_.prompt, reply, published, stop_token, media(),
              req_.rendered_text.empty() ? nullptr : &req_.rendered_text,
              req_.rendered_images.empty() ? nullptr : &req_.rendered_images, &req_.prompt_encoding);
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

bool Generation::shown() const { return req_.shown ? req_.shown() : reply_.published() > 0; }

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
