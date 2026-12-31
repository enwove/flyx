// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A pass over a prompt's rows: what it refuses, the buffers it borrows, what it sends, and what the sequence is after.
#include "backends/cuda/runtime/activation_capture.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/prompt_rows.h"
#include "backends/cuda/runtime/sequence_launch.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace flyx::cuda {

namespace {

// The pass's PLE rows off the device (including any read ahead by prefetch_inputs, FLYX_PREFETCH_PLE): released however
// the call ends, except where a clean intermediate pass keeps an early-prefetched tail for the prompt's next pass.
struct PleRows {
  flyx_seq* s;
  bool keep_tail = false;
  // The offer the pass took from the read-ahead (its rows' key, the positions they cover, their completion and host
  // lease), whose lease ends here with the rows or passes to the kept tail.
  PlePrefetcher::Offer taken{};

  explicit PleRows(flyx_seq* seq) : s(seq) {}
  PleRows(const PleRows&) = delete;
  PleRows& operator=(const PleRows&) = delete;
  ~PleRows() {
    if (s->m->verbose && taken.rows > 0)
      std::fprintf(stderr, "flyx-cuda: PLE offer [%d, +%d): cover %d, %d rows read ahead (io %d), %.1f KiB lease\n",
                   int(taken.pos0), int(taken.rows), int(taken.cover), int(taken.covered), int(taken.io),
                   double(taken.host_lease_bytes) / 1024.0);
    if (keep_tail) s->ple_prefetch.finish_prefill_pass(s->position);
    else s->ple_prefetch.end_prefill();
  }
};

// The vocabulary of the head the plan scores with.
int scored_vocab(const flyx_plan* p, const flyx_bmodel* m) {
  for (size_t i = 0; i < p->nodes.size(); ++i)
    if (p->nodes[i].kind == FLYX_NODE_RUN && p->nodes[i].arg0 && p->block[i])
      if (const auto* head = std::get_if<HeadBlock>(p->block[i])) return head->vocab;
  return m->vocab;
}

int refuse_score(const flyx_plan* p, const flyx_bmodel* m, const flyx_prefill_input& in) {
  const auto& score = *in.score;
  if (!score.targets || !score.out) return fail("prefill_ex: score requires non-null targets and out");
  if (score.top_logprobs < 0 || score.top_logprobs > FLYX_MAX_TOP_LOGPROBS)
    return fail("prefill_ex: score top_logprobs out of range");
  const int vocab = scored_vocab(p, m);
  for (int32_t r = 0; r < in.n; ++r)
    if (score.targets[r] < -1 || score.targets[r] >= vocab)
      return fail("prefill_ex: score target token out of range");
  return 0;
}

// Refuses, before the sequence changes, a pass its plan or its inputs do not allow (0: it may run).
int refuse_prompt(const flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in) {
  if (!in || !in->tokens) return fail("prefill_ex: missing tokens");
  const int32_t n = in->n;
  if (p->phase != FLYX_PHASE_PREFILL) return fail("not a prefill plan");
  if (n <= 0 || n > p->max_rows) return fail("prefill chunk size out of range");
  // A snapshot prefill_snapshot asked for further back than the session's rings keep its window (seq_limits'
  // max_snap_lag): refused, never dropped (its checkpoint would hold the pass end's state).
  const int asked = s->want_snap, end = s->position + n;
  if (snapshot_in_pass(asked, s->position, n, s->m->prefill_align) && end - asked > s->snap_lag()) {
    s->want_snap = -1;
    return fail("prefill: the snapshot asked for at " + std::to_string(asked) + " lies " + std::to_string(end - asked) +
                " rows before the pass end, past the session's " + std::to_string(s->snap_lag()) + " (seq_limits)");
  }
  if (in->n_embeds < 0 || in->n_embeds > n) return fail("prefill_ex: n_embeds out of range");
  if (in->n_embeds > 0 && (!in->embeds || !in->embed_rows)) return fail("prefill_ex: missing embeds or embed_rows");
  if (in->return_to_decode != 0 && in->return_to_decode != 1) return fail("prefill_ex: return_to_decode is not 0 or 1");
  std::string why;
  if (in->capture && !validate_capture(s->m, in->capture, &why)) return fail("prefill_ex: " + why);
  if (in->score)
    if (const int rc = refuse_score(p, s->m, *in)) return rc;
  return refuse_unknown_state(s, "prefill");
}

// The logprobs of given next tokens (flyx_prefill_input::score); the sequence's scratch holds them from begin() until
// this ends.
class PassScore {
 public:
  PassScore() = default;
  ~PassScore() {
    if (seq_) free_score_scratch(seq_);  // waits for the stream, which may still write host_
  }
  PassScore(const PassScore&) = delete;
  PassScore& operator=(const PassScore&) = delete;

  // Queues the targets of a pass's `n` rows.  Null: none asks for a score.
  const ScoreRun* begin(flyx_seq* s, const flyx_prefill_input& in) {
    if (!in.score) return nullptr;
    const int32_t* const targets = in.score->targets;
    if (std::none_of(targets, targets + in.n, [](int32_t t) { return t >= 0; })) return nullptr;
    ensure_score_scratch(s, size_t(in.n));
    seq_ = s;
    CK(cudaMemcpyAsync(s->score_targets_dev, targets, size_t(in.n) * sizeof(int32_t), cudaMemcpyHostToDevice, s->st));
    run_ = {targets, s->score_targets_dev, s->score_out_dev, in.n, in.score->top_logprobs};
    return &run_;
  }
  bool active() const { return seq_ != nullptr; }
  void read_back() {
    host_.resize(size_t(run_.rows));
    CK(cudaMemcpyAsync(host_.data(), seq_->score_out_dev, host_.size() * sizeof(flyx_token_logprob),
                       cudaMemcpyDeviceToHost, seq_->st));
  }
  // Once the stream has drained.
  void deliver(flyx_token_logprob* out) const {
    for (int r = 0; r < run_.rows; ++r)
      if (run_.targets_host[r] >= 0) out[r] = host_[size_t(r)];
  }

 private:
  std::vector<flyx_token_logprob> host_;
  ScoreRun run_{};
  flyx_seq* seq_ = nullptr;  // whose scratch is taken
};

class PromptPass {
 public:
  PromptPass(flyx_plan* p, flyx_seq* s, const flyx_prefill_input& in, const flyx_gen_params* sample, PleRows& ple)
      : p_(p),
        s_(s),
        m_(const_cast<flyx_bmodel*>(s->m)),
        in_(in),
        n_(in.n),
        sample_(sample),
        ple_(ple),
        lock_(m_->prefill_mu, std::defer_lock),
        ps_{p, s, in.n, false, sample != nullptr, sample && penalized(sample)} {}
  PromptPass(const PromptPass&) = delete;
  PromptPass& operator=(const PromptPass&) = delete;

  int run();

 private:
  int settle();
  int borrow_buffers();
  const std::vector<int>& bounds();
  void back_caches();
  int clear_buffers();
  int* token_stage();
  void send_tokens();
  void keep_snapshot();
  int send_embeds();
  void send_positions();
  void compute();
  void read_back();
  void note_positions();
  void choose_token();
  void advance();
  void deliver();

  flyx_plan* const p_;
  flyx_seq* const s_;
  flyx_bmodel* const m_;
  const flyx_prefill_input& in_;
  const int32_t n_;
  const flyx_gen_params* const sample_;
  PleRows& ple_;

  // prefill_mu, held by every pass from borrow_buffers to its end: it guards the model's row buffers and its token
  // stage (prefill_tok_host), which a wide pass in buffers of its own uses too.
  std::unique_lock<std::mutex> lock_;
  // The row buffers the pass runs in: its sequence's or its plan's own, else the model's.
  bool own_buffers_ = false;
  RowBufs* bufs_ = nullptr;
  int sub_rows_ = 0;         // a layer-major plan's sub-pass (LayerMajor); 0: the pass runs whole
  std::vector<int> bounds_;  // where its sub-passes begin, then its end

  // What the device reads, kept until the stream has read it.
  Pass ps_;
  PassScore score_;
  SubPassRows embed_rows_;
  bool pages_flushed_ = false;
  std::vector<int32_t> pos_3d_;
  PassCapture capture_;
};

int PromptPass::run() {
  if (const int rc = settle()) return rc;
  if (const int rc = borrow_buffers()) return rc;
  s_->kept_state = true;  // the pass writes the slots from here on, whatever becomes of it
  back_caches();
  if (const int rc = clear_buffers()) return rc;
  send_tokens();
  s_->meta[flyx_round_slot(s_->round)].valid = false;
  keep_snapshot();
  ps_.v = rows_of(s_, bufs_);
  ps_.return_to_decode = in_.return_to_decode == 1;
  ps_.want_logprobs = sample_ && sample_->want_logprobs != 0;
  ps_.score = score_.begin(s_, in_);
  if (in_.n_embeds > 0)
    if (const int rc = send_embeds()) return rc;
  ps_.pages_flushed = &pages_flushed_;
  if (in_.pos_3d) send_positions();
  if (in_.capture) ps_.capture = capture_.begin(s_, *in_.capture, bounds());
  compute();
  read_back();
  note_positions();
  choose_token();
  advance();
  deliver();
  return 0;
}

// The sequence idle, with what earlier launches left for the next one done.
int PromptPass::settle() {
  check_idle(s_);  // also guarantees the staging buffer is free
  leave_lead(s_);
  late_before(s_, n_, false);  // a checkpoint's rings this pass's rows would reach, ahead of it
  // The pass's context step writes its rows after every row before them.  A prefill plan's publish settled the rows
  // kept before it (layouts.cpp enter_plan: its weights may have no pages here); these were kept with none published
  // since.
  settle_kept(s_);
  settle_fold(s_);  // the pass's gated delta nets start from the last round's state
  if (!flyx_room(s_->position + n_, s_->max_ctx)) return fail("context is full");
  if (sample_) set_gen(s_, sample_);
  return 0;
}

// Takes the pass's row buffers, and the PLE rows read for it.
int PromptPass::borrow_buffers() {
  // A bound plan's pass runs in its sequence's own row buffers where it keeps them (flyx_seq::bound_bufs), no wider
  // than the sequence keeps room for on its bound decode layout.
  const bool seq_buffers = p_->bound && s_->bound_bufs_bytes > 0;
  if (p_->bound && n_ > s_->own.bound_pass_rows)
    return fail("prefill: a pass of " + std::to_string(n_) + " rows on the bound decode layout, past the " +
                std::to_string(s_->own.bound_pass_rows) + " its sequence keeps room for");
  own_buffers_ = p_->owned_prefill_alloc || seq_buffers;
  bufs_ = seq_buffers ? &s_->bound_bufs : p_->owned_prefill_alloc ? &p_->owned_prefill_bufs : &m_->prefill_bufs;
  // A layer-major pass's PLE rows are read sub-pass by sub-pass, cut where its sub-passes are: the plan's own layout
  // (fixed with the plan), or the shared buffers' (another session's plan may lay them out again, under prefill_mu),
  // read under the lock where it is free.  A pass that would wait for the lock begins its reads as one batch before
  // it waits, so that they run beside the wait.
  if (!own_buffers_) (void)lock_.try_lock();
  const bool layout_known = own_buffers_ || lock_.owns_lock();
  std::vector<int> cuts;
  if (layout_known && layer_major_rows_of(p_) > 0 && n_ > layer_major_rows_of(p_))
    cuts = layer_major_boundaries(n_, layer_major_of(p_), s_->position);
  ple_.taken = s_->ple_prefetch.begin_prefill(s_->m, s_->position, in_.tokens, n_, in_.prev_tokens, in_.n_prev_tokens,
                                              cuts.empty() ? nullptr : cuts.data(),
                                              cuts.empty() ? 0 : int(cuts.size()) - 1);
  if (!lock_.owns_lock()) lock_.lock();
  if (device_lost()) return fail_device_lost();  // the device was lost while this pass waited for prefill_mu
  bounds_ = std::move(cuts);
  sub_rows_ = layer_major_rows_of(p_);
  const int widest = own_buffers_ && sub_rows_ ? std::min(n_, sub_rows_) : n_;
  if (widest > (own_buffers_ ? s_->max_pass_rows : s_->pass_cap))
    return fail("prefill chunk size out of range for the session's cache rings");
  if (p_->pass_by_pass && !own_buffers_ && m_->layer_major.sub_rows > 0 && n_ > m_->layer_major.sub_rows)
    return fail("prefill: the shared buffers are laid out for smaller sub-passes");
  return 0;
}

const std::vector<int>& PromptPass::bounds() {
  if (bounds_.empty()) {
    if (sub_rows_ > 0 && n_ > sub_rows_) bounds_ = layer_major_boundaries(n_, layer_major_of(p_), s_->position);
    else bounds_ = {0, n_};
  }
  return bounds_;
}

// Memory behind the cache rows the pass writes.
void PromptPass::back_caches() {
  const int64_t end = int64_t(s_->position) + int64_t(n_);
  if (would_shrink_seq_demand_buffers(s_, end)) {
    sync_stream(s_);
    shrink_seq_demand_buffers(s_, end);
  }
  ensure_seq_demand_buffers(s_, end, s_->st);
  if (!m_->paged || !m_->paged->has_plan() || m_->paged->plan_phase() != 1u) return;
  if (s_->position == 0 && !m_->paged->executor().in_pass()) {
    sync_stream(s_);
    paged::trim_paged_kv_tail(m_, s_, end);
  }
  paged::ensure_active_paged_kv(m_, s_, end, s_->st, /*lock_prefill=*/false);
}

// The buffers as a pass needs them, once the last pass in them has ended.
int PromptPass::clear_buffers() {
  CK(cudaStreamWaitEvent(s_->st, m_->prefill_ev, 0));
  if (p_->owned_prefill_in_pool) {
    if (!m_->paged || !m_->paged->owns_carried_prefill_in_arena(p_->max_rows, p_->owned_layer_major.sub_rows))
      return fail("prefill_ex: pool-backed carried prefill plan does not match active phase-0 streaming arena");
    const size_t at = m_->paged->carried_prefill_offset();
    if (p_->owned_prefill_alloc != m_->paged->objects().stream_arena_ptr() + at)
      carve_pool_prefill(m_, p_, p_->max_rows);
    if (p_->owned_prefill_pool_bytes > 0) {
      m_->paged->wait_evict_fences_for_range(s_->st, at, at + p_->owned_prefill_pool_bytes);
      CK(cudaMemsetAsync(p_->owned_prefill_alloc, 0, p_->owned_prefill_pool_bytes, s_->st));
    }
  } else if (!own_buffers_ && m_->prefill_dirty && m_->prefill_zero_ptr && m_->prefill_zero_bytes > 0) {
    CK(cudaMemsetAsync(m_->prefill_zero_ptr, 0, m_->prefill_zero_bytes, s_->st));
    m_->prefill_dirty = false;
  }
  return 0;
}

// Page-locked room for the pass's tokens: the sequence's (pass_cap rows), else the model's.
int* PromptPass::token_stage() {
  if (n_ <= s_->pass_cap) return s_->tok_host;
  if (m_->prefill_ev) CK(cudaEventSynchronize(m_->prefill_ev));
  if (size_t(n_) > m_->prefill_tok_host_cap) {
    if (m_->prefill_tok_host) {
      CK(cudaFreeHost(m_->prefill_tok_host));
      m_->prefill_tok_host = nullptr;
      m_->prefill_tok_host_cap = 0;
    }
    CK(cuda_alloc_pinned(&m_->prefill_tok_host, size_t(n_) * sizeof(int), cudaHostAllocDefault));
    m_->prefill_tok_host_cap = size_t(n_);
  }
  return m_->prefill_tok_host;
}

void PromptPass::send_tokens() {
  const size_t bytes = sizeof(int) * size_t(n_);
  int* const stage = token_stage();
  std::memcpy(stage, in_.tokens, bytes);
  CK(cudaMemcpyAsync(bufs_->tokens, stage, bytes, cudaMemcpyHostToDevice, s_->st));
}

// A multiple of prefill_align inside the pass (the pass then ends past it): the last one, or prefill_snapshot's; its
// GDN state and window go to the round slot after the current one, for checkpoint() (the bits a pass ending there
// gives: numerics.md, K).  That slot held the oldest round's start; it is no longer a rollback source.  At alignment 1
// the last multiple is the pass end itself: only prefill_snapshot's, of a positional sequence.
void PromptPass::keep_snapshot() {
  const int asked = std::exchange(s_->want_snap, -1);
  s_->snap_pos = -1;
  s_->pass_snap = asked == FLYX_PREFILL_SNAP_NONE
                      ? -1
                      : pass_snapshot(asked, s_->position, n_, s_->m->prefill_align, s_->snap_lag());
  if (s_->pass_snap < 0) return;
  s_->snap_slot = flyx_round_slot(s_->round + 1);
  s_->meta[s_->snap_slot].valid = false;
  s_->snap_rope_delta = in_.has_snap_rope_delta ? in_.snap_rope_delta : s_->rope_delta;
}

// The rows the request embeds itself: an image's, or what the caller gives.
int PromptPass::send_embeds() {
  const int32_t* rows = in_.embed_rows;
  const int32_t n = in_.n_embeds;
  if (std::any_of(rows, rows + n, [&](int32_t r) { return r < 0 || r >= n_; }))
    return fail("prefill_ex: embed_row out of range");
  if (sub_rows_ > 0 && n_ > sub_rows_) {
    if (std::adjacent_find(rows, rows + n, [](int32_t a, int32_t b) { return b <= a; }) != rows + n)
      return fail("prefill_ex: a layer-major pass's embed rows must ascend");
    embed_rows_ = split_rows(rows, n, bounds());
    rows = embed_rows_.rows.data();
    ps_.embed_lo = embed_rows_.first.data();
  }
  // A vision model's plan carved them for its every row (RowBufs::in_embeds, priced with the row buffers); a model
  // without an encoder given embeds grows the model's own (reserve_prefill_inputs).
  float* embeds = bufs_->in_embeds;
  int32_t* embed_rows = bufs_->in_embed_rows;
  if (!embeds) {
    reserve_prefill_inputs(m_, n, 0);
    embeds = m_->prefill_embeds;
    embed_rows = m_->prefill_embed_rows;
  }
  const size_t values = size_t(n) * size_t(m_->hidden);
  CK(cudaMemcpyAsync(embeds, in_.embeds, values * sizeof(float), cudaMemcpyHostToDevice, s_->st));
  CK(cudaMemcpyAsync(embed_rows, rows, size_t(n) * sizeof(int32_t), cudaMemcpyHostToDevice, s_->st));
  ps_.embeds = embeds;
  ps_.embed_rows = embed_rows;
  ps_.n_embeds = n;
  return 0;
}

void PromptPass::send_positions() {
  int32_t* pos_3d = bufs_->in_pos3d;  // as the embeds
  if (!pos_3d) {
    reserve_prefill_inputs(m_, 0, n_);
    pos_3d = m_->prefill_pos3d;
  }
  const int before = s_->position - 1;
  std::array<int32_t, 3> last;
  if (s_->prev_pos3d_at == before) std::copy_n(s_->prev_pos3d, 3, last.begin());
  else last.fill(before + s_->rope_delta);
  pos_3d_ = with_drafter_positions(in_.pos_3d, n_, last);
  CK(cudaMemcpyAsync(pos_3d, pos_3d_.data(), pos_3d_.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s_->st));
  ps_.pos_3d = pos_3d;
  ps_.mtp_pos_3d = pos_3d + size_t(n_) * 3;
}

void PromptPass::compute() {
  // A prefill reads the caches through the stagings: the copy at home in host memory.
  s_->copy_home(false);
  s_->copy_written(s_->position);
  s_->staged(s_->position + n_);
  ring_wrote(s_, s_->position, s_->position + n_);  // its context rows, counted first: a pass that fails wrote some
  s_->head_pos = -1;
  s_->head_captured = false;
  if (!s_->qsa_layers.empty() && m_->qsa_stage_cap_bytes > 0 && n_ > FLYX_MAX_ROWS && !m_->qsa_stage_ready() &&
      std::any_of(s_->qsa_layers.begin(), s_->qsa_layers.end(),
                  [&](int layer) { return s_->position > s_->kv[size_t(layer)].qsa.sink; }))
    ensure_qsa_stage(m_, /*allow_oom=*/true);
  struct QsaJoin {  // the pass's QSA copies before what the stream does next, the pass thrown or not
    flyx_seq* s;
    ~QsaJoin() {
      s->qsa_stage_end(s->st);
      s->qsa_join();
    }
  } qsa_join{s_};
  paged::ExpertCacheTurn turn(m_, s_->st);
  forward(ps_);
}

void PromptPass::read_back() {
  if (capture_.active()) capture_.read_back();
  if (score_.active()) score_.read_back();
  if (s_->route_error) {
    int invalid = 0;
    CK(cudaMemcpyAsync(&invalid, s_->route_error, sizeof(invalid), cudaMemcpyDeviceToHost, s_->st));
    sync_stream(s_);
    if (invalid) throw std::runtime_error("invalid MoE router expert ID");
  }
  if (!pages_flushed_) s_->flush_page_prefill(s_->position, n_);
  s_->snap_pos = std::exchange(s_->pass_snap, -1);
}

// Where the pass's last row stands, for the rows after it.
void PromptPass::note_positions() {
  if (in_.pos_3d) {
    std::copy_n(in_.pos_3d + size_t(n_ - 1) * 3, 3, s_->prev_pos3d);
    s_->prev_pos3d_at = s_->position + n_ - 1;
  } else {
    s_->prev_pos3d_at = -1;
  }
  if (in_.set_rope_delta) {
    s_->rope_delta = in_.rope_delta;
    s_->params_host->rope_delta = s_->rope_delta;
    CK(cudaMemcpyAsync(&s_->P->rope_delta, &s_->params_host->rope_delta, sizeof(int), cudaMemcpyHostToDevice, s_->st));
  }
}

// The device's own state after the pass, with the token its last row chose where the request samples one.
void PromptPass::choose_token() {
  prefill_done(s_->P, n_, bufs_->choice, sample_ != nullptr, s_->ring_dev, s_->G, s_->reply, s_->st);
  if (ps_.want_logprobs)
    gather_accepted_logprobs(s_->P, s_->G, s_->ring_dev, nullptr, s_->lp_row_dev, s_->lp_ring_dev,
                             s_->lp_ring_host_dev, FLYX_MAX_WIDE_ROWS, true, s_->st);
  CK(cudaEventRecord(m_->prefill_ev, s_->st));
}

void PromptPass::advance() {
  s_->position += n_;
  if (s_->head_captured) s_->head_pos = s_->position;
  s_->ring_hi = std::max(s_->ring_hi, s_->position);
  if (sample_) {
    copy_ring(s_, s_->st, false);
    own_entry(s_, 'P', 0, ps_.want_logprobs);
  }
  s_->update_write_hi();
  // A pass moves the position on and not the round: the rounds before it stay rollback sources, their recurrent
  // state (gated delta nets, ShortConvs) in their own slots and replay rows, which a pass leaves as they are.  The
  // rings it writes do not keep the positions of those rounds once the passes have gone round (rewind_floor): a
  // round all of whose positions are before the floor is no source any more.
  const int rewind_from = s_->rewind_floor();
  for (auto& round : s_->meta)
    if (round.valid && round.start + round.rows < rewind_from) round.valid = false;
}

void PromptPass::deliver() {
  // The copies queued from this pass's own host memory, or to the caller's.
  if (in_.n_embeds > 0 || in_.pos_3d || in_.set_rope_delta || capture_.active() || score_.active()) sync_stream(s_);
  if (score_.active()) score_.deliver(in_.score->out);
  if (s_->ple_failed.load(std::memory_order_acquire)) {
    s_->position -= n_;  // restore may still use a checkpoint ending before this pass
    s_->head_pos = -1;
    check_ple_io(s_);
  }
  CK(cudaGetLastError());
  if (in_.return_to_decode == 0 && !sample_) ple_.keep_tail = true;
}

}  // namespace

int prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* sample) {
  if (!s) return no_sequence("prefill_ex");
  PleRows ple(s);
  std::shared_lock residency(s->m->residency_mu);
  s->m->residency_barrier.store(nullptr);
  if (const int rc = refuse_prompt(p, s, in)) return rc;
  return guarded([&] { return PromptPass(p, s, *in, sample, ple).run(); });
}

int prefill(flyx_plan* p, flyx_seq* s, const int32_t* tokens, int32_t n, const flyx_gen_params* sample) {
  flyx_prefill_input in{};
  in.tokens = tokens;
  in.n = n;
  return prefill_ex(p, s, &in, sample);
}

}  // namespace flyx::cuda
