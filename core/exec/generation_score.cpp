// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Scored continuations of a prompt: each run from the prompt's end, its tokens' log-probabilities read.
#include "core/exec/generation.h"

#include <algorithm>
#include <mutex>
#include <utility>

#include "core/exec/input_prep.h"
#include "core/os/os.h"

namespace flyx {

bool Generation::prepare_score_chunk(int begin, int end, const char* unified_err,
                                     std::unique_lock<std::recursive_mutex>* resource_lock, flyx_plan** pass_plan,
                                     int* chunk_rows) {
  const int remaining = end - begin;
  if (!unified_active_) {
    int max_w = std::max(1, std::min(s_->pass_rows(), prefill_limits().max_rows));
    if (const int ec = explicit_chunk(); ec > 0) max_w = std::min(max_w, ec);
    const int align = e_->prefill_align();
    if (align > 1 && max_w > align) max_w = max_w / align * align;
    *chunk_rows = std::min(remaining, max_w);
    *pass_plan = e_->prefill_plan();
    if (!*pass_plan) return fail("score refused: no lowered prefill plan handle", true);
    return true;
  }
  resource_lock->lock();
  plan::PrefillPassInputs ppi;
  ppi.begin = begin;
  ppi.end = end;
  ppi.align = e_->prefill_align();
  ppi.explicit_chunk = explicit_chunk();
  ppi.base_chunk = e_->prefill_base();
  ppi.prefill_snapshot = false;
  ppi.keeps_any = false;
  plan::WorkBatch work = unified_work_batch(remaining, begin, false);
  work.prefill_passes = ppi;
  const exec::PreparedStep prep = unified_loop_.prepare_step(work, pass_limits_reader());
  if (!prep.ok || !prep.passes)
    return fail(prep.error.empty() ? unified_err : prep.error, true, exec::is_backend_oom(prep.failure));
  e_->note_resource_phase(prep.allocated.phase);
  std::string low_err;
  bool low_oom = false;
  *pass_plan = e_->acquire_unified_prefill_plan(prep.allocated.shape, &low_err, &low_oom);
  if (!*pass_plan) return fail(low_err.empty() ? "unified score plan lowering failed" : low_err, true, low_oom);
  *chunk_rows = std::min(remaining, prep.passes->first().rows);
  return true;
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
    if (!prepare_score_chunk(cur, n_, "unified score prompt-tail plan failed", &resource_lock, &pass_plan,
                             &chunk_rows))
      return false;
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
    if (rc != 0) return fail(std::string("prefill_ex (score prompt tail): ") + api_->last_error(), true, flyx_is_oom(rc));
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
    if (!prepare_score_chunk(seq_pos, n_ + total, "unified score continuation plan failed", &resource_lock,
                             &pass_plan, &chunk_rows))
      return false;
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
    if (rc != 0) return fail(std::string("prefill_ex (score): ") + api_->last_error(), true, flyx_is_oom(rc));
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
  // Returns true if scored (rc == 0), false if missed (rc > 0) or failed (failed_ == true).
  auto try_score_head = [&](int32_t target, flyx_token_logprob* out_lp) -> bool {
    if (!require_decode_home()) return false;
    const int rc = api_->score_head(e_->prefill_plan(), s_->seq(), target, top_k, out_lp);
    if (rc < 0) {
      const char* detail = api_->last_error();
      return fail(std::string("score_head: ") + (detail && *detail ? detail : "failed"), true, flyx_is_oom(rc));
    }
    return rc == 0;
  };
  auto rewind_prompt = [&](bool allow_replay, int* out_pos) -> bool {
    std::string how, err;
    const int rpos = s_->prepare(req_.prompt, &how, &err, media(), allow_replay, fresh_, /*allow_reuse=*/true,
                                 /*allow_divergence=*/false, INT_MAX);
    if (rpos < 0) return fail(err, true, flyx_is_oom(rpos));
    if (out_pos) *out_pos = rpos;
    return true;
  };

  if (result_.usage.reused_tokens < n_) {
    const int new_rows = n_ - result_.usage.reused_tokens;
    if (unified_active_ && new_rows > 0)
      e_->ingest_router_hits(/*is_decode=*/false, /*mid_decode=*/false, ran_ && ran_->rows == new_rows ? new_rows : 0);
    if (!require_decode_home()) return false;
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
        first_done = try_score_head(cont[0], &lps[0]);
        if (failed_) return false;
      }
      if (!first_done) {
        if (!require_decode_home()) return false;
        int rpos = 0;
        if (!rewind_prompt(/*allow_replay=*/true, &rpos)) return false;
        if (rpos == n_) {
          first_done = try_score_head(cont[0], &lps[0]);
          if (failed_) return false;
          if (!first_done && !rewind_prompt(/*allow_replay=*/false, &rpos)) return false;
        }
        if (!first_done) {
          if (!encode_held(rpos)) return false;
          if (!run_score_prompt_tail(rpos, cont[0], top_k, &lps[0])) return failed_ ? false : cancel_score();
        }
      }
    }
    if (C > 1 && !run_score_continuation(cont, top_k, lps.data(), /*return_to_decode=*/k + 1 == M))
      return failed_ ? false : cancel_score();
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
  if (!require_decode_home()) return false;
  // Leave the session cleanly positioned at prompt end so follow-up score requests reuse 100% of the prompt.
  if (s_->state_pos() > n_ && !rewind_prompt(/*allow_replay=*/true, nullptr)) return false;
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

}  // namespace flyx
