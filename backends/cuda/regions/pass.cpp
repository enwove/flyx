// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A plan's nodes run on a sequence, a prefill pass or a round (forward): one after the other, or layer by layer over
// sub-passes, with what a node leaves for a later one landed or fused, and what runs beside them joined.
#include "backends/cuda/regions/layer_parts.h"
#include "backends/cuda/regions/pass_steps.h"
#include "backends/cuda/runtime/paged/bind_weights.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>

namespace flyx::cuda {

namespace {

// The allocation audit's name for the step a node starts (alloc_audit.h).
const char* audit_step_kind(const flyx_node& n, const Block* b) {
  if (n.kind == FLYX_NODE_RES_MIX) return "head";  // the final bank mix starts the head's step (every sub-pass's)
  if (n.kind != FLYX_NODE_RUN || !b) return nullptr;
  if (std::holds_alternative<RelAttnBlock>(*b)) return "attn";
  if (std::holds_alternative<MoeBlock>(*b)) return "moe";
  if (std::holds_alternative<EmbedBlock>(*b)) return "embed";
  if (std::holds_alternative<HeadBlock>(*b)) return "headrun";  // the last row's logits: inside the head's step
  return nullptr;
}

// Deferred-work predicates shared by forward_nodes and forward_layer_major.
bool node_takes_post_conv(const flyx_plan* p, size_t i) {
  const flyx_node& nd = p->nodes[i];
  const Block* blk = p->block[i];
  return nd.kind == FLYX_NODE_RUN && blk &&
         (std::holds_alternative<RelAttnBlock>(*blk) || std::holds_alternative<MoeBlock>(*blk));
}

bool node_takes_hc_scatter(const flyx_plan* p, size_t i) {
  const flyx_node& nd = p->nodes[i];
  const Block* blk = p->block[i];
  if (nd.kind != FLYX_NODE_RUN || !blk || p->impl[i] == &kGeneric) return false;
  if (const auto* hc = std::get_if<HcBlock>(blk))
    return hc->phase == FLYX_HC_MIX || hc->phase == FLYX_HC_COLLAPSE;
  return std::holds_alternative<PleBlock>(*blk);
}

bool node_takes_moe_sum(const flyx_plan* p, size_t i) {
  const flyx_node& nd = p->nodes[i];
  const Block* blk = p->block[i];
  if (nd.kind != FLYX_NODE_RUN || !blk || p->impl[i] == &kGeneric) return false;
  const auto* hc = std::get_if<HcBlock>(blk);
  return hc && (hc->phase == FLYX_HC_SCATTER || hc->phase == FLYX_HC_MIX || hc->phase == FLYX_HC_COLLAPSE);
}

// A fused HC READ can run a pending WRITE in its own launch.
bool node_takes_hc_write(const flyx_plan* p, size_t i) {
  const flyx_node& nd = p->nodes[i];
  const Block* blk = p->block[i];
  if (nd.kind != FLYX_NODE_RUN || !blk || p->impl[i] == &kGeneric) return false;
  const auto* hc = std::get_if<HcBlock>(blk);
  return hc && hc->phase == FLYX_HC_READ;
}

bool node_takes_staged_x(const flyx_plan* p, size_t i) {
  const flyx_node& nd = p->nodes[i];
  const Block* blk = p->block[i];
  return nd.kind == FLYX_NODE_RUN && blk &&
         (std::holds_alternative<GdnBlock>(*blk) || std::holds_alternative<AttnBlock>(*blk) ||
          std::holds_alternative<MlpBlock>(*blk) || std::holds_alternative<MoeBlock>(*blk));
}

bool node_is_hc_scatter(const flyx_plan* p, size_t i) {
  const flyx_node& nd = p->nodes[i];
  const Block* blk = p->block[i];
  if (nd.kind != FLYX_NODE_RUN || !blk) return false;
  const auto* hc = std::get_if<HcBlock>(blk);
  return hc && hc->phase == FLYX_HC_SCATTER;
}

// A round's HC READ with side rows at node i: the MoE of its layer that routes from them (MoeBlock::from_side), the
// first MoE after it before the next such READ and before `end` (the part of the round that runs), with its node's
// implementation; none where its weights are streamed in at its own node (bind_weights.h decode_dense_*), and none in
// an audited round (Pass::audit), whose bus bill charges a visit what it launches and fences each visit's edges: the
// MoE's copies launched at the READ would be billed to the READ's class and overlap nothing.
const MoeBlock* side_rows_moe(const Pass& ps, size_t i, size_t end, bool* fused) {
  const flyx_plan* p = ps.p;
  const flyx_bmodel* m = ps.s->m;
  const auto run_block = [&](size_t k) { return p->nodes[k].kind == FLYX_NODE_RUN ? p->block[k] : nullptr; };
  if (!ps.round || ps.audit || !hc_side_read(run_block(i))) return nullptr;
  for (size_t k = i + 1; k < end; ++k) {
    const Block* b = run_block(k);
    if (!b || hc_side_read(b)) return nullptr;
    const auto* f = std::get_if<MoeBlock>(b);
    if (!f) continue;
    if (!f->from_side ||
        (paged::has_paged_weights(m) && !paged::is_paged_block_dense_resident(m, p->nodes[k].block)))
      return nullptr;
    *fused = p->impl[k] != &kGeneric;
    return f;
  }
  return nullptr;
}

// Per-node CUDA event timing for forward_nodes and forward_layer_major when profiling is active (and not capturing).
struct PassProfiler {
  flyx_seq* s = nullptr;
  const Pass* ps = nullptr;
  size_t begin = 0, end = 0;
  bool active = false;

  PassProfiler(const Pass& p, size_t b, size_t e, bool allow = true) : s(p.s), ps(&p), begin(b), end(e) {
    if (!allow || !s->profile) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(s->st, &cs));
    active = cs == cudaStreamCaptureStatusNone;
    if (!active) return;
    const size_t nn = end - begin;
    while (s->prof_ev.size() < nn + 1) {
      cudaEvent_t ev;
      CK(cudaEventCreate(&ev));
      s->prof_ev.push_back(ev);
    }
    CK(cudaEventRecord(s->prof_ev[0], s->st));
  }

  void mark(size_t i) const {
    if (active) CK(cudaEventRecord(s->prof_ev[i - begin + 1], s->st));
  }

  void mark_range(size_t from, size_t to) const {
    if (!active) return;
    for (size_t k = from; k <= to; ++k) CK(cudaEventRecord(s->prof_ev[k - begin], s->st));
  }

  void finish() const {
    if (!active) return;
    CK(cudaEventSynchronize(s->prof_ev[end - begin]));
    const std::string phase = ps->round ? "round " + std::to_string(ps->width()) + ": " : "prefill: ";
    for (size_t i = begin; i < end; ++i) {
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, s->prof_ev[i - begin], s->prof_ev[i - begin + 1]));
      auto& entry = s->prof[phase + node_name(ps->p->nodes[i], ps->p->block[i])];
      entry.ms += ms;
      ++entry.calls;
    }
    ++s->prof[phase + "(passes)"].calls;
  }
};

// A static HC WRITE followed immediately by a fused READ can cross a layer step. The sub-pass
// keeps x and the wide streams, but the step releases its weights. Keep just the two vectors in
// the first two rows of this sub-pass's injection buffer (static streams never use injection).
ResState::PendingHcWrite carry_hc_write(const Pass& ps, size_t i) {
  const auto* p = ps.p;
  if (ps.rows < 2 || !ps.v.b.hc_inject || p->nodes[i].kind != FLYX_NODE_RUN ||
      p->impl[i] == &kGeneric || !node_takes_hc_write(p, i + 1))
    return {};
  const auto* w = std::get_if<HcBlock>(p->block[i]);
  if (!w || w->phase != FLYX_HC_WRITE) return {};
  const auto& read = std::get<HcBlock>(*p->block[i + 1]);
  if (read.streams != w->streams || read.hidden != w->hidden) return {};
  float* const saved = ps.v.b.hc_inject;
  const size_t bytes = size_t(w->streams) * sizeof(float);
  CK(cudaMemcpyAsync(saved, w->w_write, bytes, cudaMemcpyDefault, ps.v.L.st));
  CK(cudaMemcpyAsync(saved + w->streams, w->r_diag, bytes, cudaMemcpyDefault, ps.v.L.st));
  return {saved, saved + w->streams, w->streams, w->hidden};
}

void flush_step_pending(const Pass& ps, bool rows_active) {
  flush_pending_post_conv(ps, false);
  flush_pending_hc_write(ps);  // its weights are the step's layer's
  if (rows_active) {
    flush_pending_hc_scatter(ps);
    flush_pending_moe_sum(ps);
  } else if (ps.res && ps.res->pending_moe.active) {
    flush_pending_moe_sum(ps);  // prefill down16 pairs live in this step's workspace
  }
}

void flush_all_pending(const Pass& ps) {
  flush_pending_hc_scatter(ps);
  flush_pending_moe_sum(ps);
  flush_pending_hc_write(ps);
  flush_pending_post_conv(ps, true);
}

void exec_node(Pass& at, size_t i) {
  const flyx_node& nd = at.p->nodes[i];
  const Block* blk = at.p->block[i];
  at.cur_block = nd.block;
  if (at.capture && residual16_pass(at)) run_node(at, nd, blk);
  else at.p->impl[i]->fn(at, nd, blk);
  at.cur_block = -1;
}

}  // namespace

void before_node(Pass& cur, size_t i, size_t next, size_t mixer_end) {
  const flyx_plan* p = cur.p;
  const flyx_bmodel* m = cur.s->m;
  if (!node_takes_post_conv(p, i)) flush_pending_post_conv(cur, true);
  if (!node_takes_hc_scatter(p, i)) flush_pending_hc_scatter(cur);
  if (!node_takes_moe_sum(p, i)) flush_pending_moe_sum(cur);
  if (!node_takes_hc_write(p, i)) flush_pending_hc_write(cur);
  if (!node_takes_staged_x(p, i)) cur.res->x_staged = {};
  const Block* nb = next != kNoNode ? p->block[next] : nullptr;
  // (a block whose weights a decode plan streams in is read where it lands: nothing of it is asked for ahead)
  const bool streamed =
      nb && paged::has_paged_weights(m) && !paged::is_paged_block_dense_resident(m, p->nodes[next].block);
  const bool fused = nb && p->impl[next] != &kGeneric;
  cur.next_block = nb;
  cur.next_fused = fused;
  cur.next_moe = nb && !streamed ? std::get_if<MoeBlock>(nb) : nullptr;
  cur.next_attn = nb && !streamed ? std::get_if<RelAttnBlock>(nb) : nullptr;
  cur.next_fused_attn = fused && !streamed ? std::get_if<AttnBlock>(nb) : nullptr;
  // As a MoE block ends (node i the first after it): the input projection in GGML blocks of the gated delta net or
  // attention block after it asked of L2 (warm_mixer_in).  The kernels between the two (a hyper-connection's scatter
  // and mix, a norm) read little, so the weights travel on an idle bus and the projection finds them in L2.  On the
  // GPUs whose tuning table names the blocks to ask from (mixer_ahead_blocks: measured as its entry in
  // variants/sm120/tables/rtx5090.toml says; option mixer_ahead_blocks); none for a block a decode plan streams in.
  const int ahead = opts(cur.v.L).mixer_ahead_blocks;
  const size_t limit = mixer_end != kNoNode ? mixer_end : p->nodes.size();
  if (ahead > 0 && cur.round && i > 0 && p->nodes[i - 1].kind == FLYX_NODE_RUN && p->block[i - 1] &&
      std::holds_alternative<MoeBlock>(*p->block[i - 1]))
    for (size_t j = i; j < limit; ++j) {
      const Block* b = p->nodes[j].kind == FLYX_NODE_RUN ? p->block[j] : nullptr;
      if (!b || !(std::holds_alternative<GdnBlock>(*b) || std::holds_alternative<AttnBlock>(*b) ||
                  std::holds_alternative<MoeBlock>(*b)))
        continue;
      if (!std::holds_alternative<MoeBlock>(*b) &&
          (!paged::has_paged_weights(m) || paged::is_paged_block_dense_resident(m, p->nodes[j].block)))
        warm_mixer_in(cur, *b, ahead);
      break;
    }
}

size_t next_run(const Pass& ps, size_t i, size_t end) {
  const size_t k = i + 1;
  return k < end && ps.p->nodes[k].kind == FLYX_NODE_RUN && ps.p->block[k] && !skipped_node(ps, k) ? k : kNoNode;
}

namespace {

// The sequence's position, checkpoint and parameters on the device as the pass found them, back there however it ends:
// rows run apart from the pass's others (its last ones, a sub-pass's) have their own.
struct SequenceAt {
  flyx_seq* const s;
  const int position, snapshot;
  DevParams* const P;

  explicit SequenceAt(flyx_seq* q) : s(q), position(q->position), snapshot(q->pass_snap), P(q->P) {}
  SequenceAt(const SequenceAt&) = delete;
  SequenceAt& operator=(const SequenceAt&) = delete;
  ~SequenceAt() { back(); }
  void back() const {
    s->position = position;
    s->pass_snap = snapshot;
    s->P = P;
  }
};

// The K/V cache of the attention node i runs; -1: it runs none.
int attention_kv(const flyx_plan* p, size_t i) {
  const Block* b = p->nodes[i].kind == FLYX_NODE_RUN ? p->block[i] : nullptr;
  if (const auto* a = b ? std::get_if<AttnBlock>(b) : nullptr) return a->kv;
  if (const auto* r = b ? std::get_if<RelAttnBlock>(b) : nullptr) return r->kv;
  return -1;
}

void audit_node(const flyx_node& nd, const Block* blk, int rows) {
  if (!audit::on()) return;
  if (const char* kind = audit_step_kind(nd, blk)) audit::step(kind, nd.block, rows);
}

// ---- one node after the other --------------------------------------------------------------------------------------

// A prefill pass's steps, which of their needs the traversal opens (an idle span's weights are not read), and the
// pass's feature taps with the rows they hold (its admission's plan's, decided the same way ahead of it).
struct NodeSteps {
  PrefillSteps steps;
  std::vector<char> opens;
  PagedTapWindow taps;
};

NodeSteps steps_of_nodes(const Pass& ps, size_t begin, size_t end, const std::vector<char>& last_rows) {
  NodeSteps out;
  const flyx_bmodel* m = ps.s->m;
  out.taps = paged_tap_window(m, ps.s, ps.p, ps.rows,
                              paged::PagedPassScope::matching_plan_chunk(m, ps.rows, 0, /*layer_major=*/false,
                                                                         /*active=*/true, /*aligned_slices=*/true));
  std::vector<char> skips(end - begin, 0);
  for (size_t i = begin; i < end; ++i) skips[i - begin] = skipped_node(ps, i);
  out.steps = pass_prefill_steps(ps, begin, end, skips, last_rows, out.taps);
  out.opens.assign(out.steps.needs.size(), 1);
  for (size_t k = 0; k < out.steps.idle.size(); ++k)
    if (out.steps.idle[k])
      for (size_t j = 0; j < out.steps.need_count[k]; ++j) out.opens[out.steps.first_need[k] + j] = 0;
  return out;
}

// What the pass's attentions read through stagings, in order: the caches' views and the copies in host memory (0073);
// their copies to the stagings start ahead.  A prefill's windows of keys past the stagings take the two parities in
// turn, a small pass past them none (0074).
// A copy in host memory: its chunks (copy_plan, made for the round's prefix by copy_for), each to its place in the copy
// ring (stage_begin), by DMA up to `copy_prefix` (stage_dma) or by the stage kernel.  A wide round reads the copy 16
// rows at a time: a whole copy (one chunk: flyx_bmodel::wide_round) staged so once for all of them, else each 16 rows
// copying its chunks itself (flyx_seq::copy_chunks).
void stage_caches(const Pass& ps, size_t begin, size_t end, int copy_prefix) {
  flyx_seq* const s = ps.s;
  const int dma_end = s->m->opt.stage_dma ? copy_prefix : 0;
  if (s->copy_ring > 0) s->copy_plan.dma_end = dma_end;
  std::vector<flyx_seq::StageItem> staged;
  int parity = 0;
  for (size_t i = begin; i < end && !ps.audit; ++i) {
    const int kv = skipped_node(ps, i) ? -1 : attention_kv(ps.p, i);
    if (kv < 0) continue;
    const KvBuf& kb = s->kv[size_t(kv)];
    const int windows = kb.vk && ps.reads_cache(kb) && !ps.round ? s->windows(kb, ps.rows) : 0;
    const int from = s->window_from(kb), len = s->window_len(kb), end_pos = s->position + ps.rows;
    for (int w = 0; w < windows; ++w) {
      staged.push_back({kv, false, from + w * len, std::min(end_pos, from + (w + 1) * len), parity});
      parity = kb.wslot[1] >= 0 ? parity ^ 1 : 0;
    }
    if (!windows && kb.vk && ps.reads_cache(kb) && !s->reads_direct(kb, ps.rows, ps.round))
      staged.push_back({kv, false});
    if (kb.copy_hosted && ps.reads_copy_only(kb) && (ps.rows <= FLYX_MAX_ROWS || s->copy_plan.n == 1))
      for (int c = 0; c < s->copy_plan.n; ++c) staged.push_back({kv, true, dma_end, 0, -1, c});
  }
  s->stage_begin(std::move(staged), ps.v.L.st);
}

// The indexed attentions of a prefill pass whose K/V are in host memory, staged ahead of it likewise.
void stage_indexed(const Pass& ps, size_t begin, size_t end) {
  flyx_seq* const s = ps.s;
  const flyx_bmodel* m = s->m;
  const bool stages = !ps.round && !s->qsa_layers.empty() && m->qsa_stage_ready() && ps.rows > FLYX_MAX_ROWS;
  std::vector<int> staged;
  for (size_t i = begin; i < end && stages; ++i) {
    const Block* b = ps.p->nodes[i].kind == FLYX_NODE_RUN && !skipped_node(ps, i) ? ps.p->block[i] : nullptr;
    const auto* a = b ? std::get_if<AttnBlock>(b) : nullptr;
    if (!a || a->index_state < 0 || a->kv < 0) continue;
    const KvBuf& kb = s->kv[size_t(a->kv)];
    const QsaCache& c = kb.qsa;
    if (kb.qsa_host() && s->position > c.sink && s->position - c.sink <= m->qsa_stage_positions &&
        c.row == m->qsa_stage_row && c.nkv == m->qsa_stage_nkv && kb.fmt == m->qsa_stage_fmt)
      staged.push_back(a->kv);
  }
  s->qsa_stage_begin(std::move(staged), ps.v.L.st);
}

// The residual's state the nodes begin with: a segment's (carry) where it resumes another, that one's.  A round of its
// own begins its PLE reads (a segment begins none: the block's own segment does).
ResState start_state(const Pass& ps, size_t begin, const ResState* carry, bool resume) {
  ResState r{};
  if (carry && resume) r = *carry;
  if (!r.x_cur) r.x_cur = ps.v.b.x;
  if (!carry) r.ple_fetch = ps.round && !ps.s->ple_prefetch.empty();
  if (r.ple_fetch && begin < target_start(ps.p)) ps.s->ple_prefetch.ask_anchor(ps);
  return r;
}

// The nodes [begin, end) of a plan run one after the other: a prefill pass's between the ends of their steps, a round's
// beside its side streams' work and behind its dense ring.
class NodeRun {
 public:
  NodeRun(const Pass& ps, size_t begin, size_t end, const NodeSteps& steps, const std::vector<char>& last_rows,
          paged::PassAdmission admission, ResState* carry, bool resume)
      : ps_(ps),
        s_(ps.s),
        bm_(const_cast<flyx_bmodel*>(ps.s->m)),
        p_(ps.p),
        begin_(begin),
        end_(end),
        target_at_(target_start(ps.p)),
        carry_(carry),
        steps_(steps.steps),
        taps_(steps.taps),
        last_rows_(last_rows),
        state_(start_state(ps, begin, carry, resume)),
        cur_(ps),
        last_(ps),
        in_order_(opts(ps.v.L)),
        at_(ps.s),
        visits_(ps.audit ? ps.audit->visits(ps, begin, end) : std::vector<BusBill::Visit>{}),
        pass_(std::move(admission), ps.v.L.st, ps.p->temporary, ps.return_to_decode),
        rows_(bm_, &pass_),
        dense_ring_(ps.round && !carry && bm_->paged_streamed_dense_decode) {
    cur_.res = &state_;
    set_last_rows();
    rows_.set_tap_program(p_);
    rows_.attach(&state_, &kFirstRow, &ps.rows, 1, taps_);
    ring_.emplace(bm_, p_, begin, end, ps.v.L.st, dense_ring_);
  }

  void run(const PassProfiler& prof) {
    if (ps_.round && begin_ == 0) start_round();
    for (size_t i = begin_; i < end_; ++i) {
      reach(i);
      const StepSpan* const sp = open_step(i);
      const bool closes = sp && begin_ + sp->end == i + 1 && step_open_;
      if (skipped_node(ps_, i)) skipped_any_ = true;
      else run_one(i, sp, closes);
      if (closes) close_step();
      else if (p_->nodes[i].kind == FLYX_NODE_LOOP_NEXT) rows_.on_step_end(0);
      prof.mark(i);
    }
    finish();
  }

 private:
  static constexpr int kFirstRow = 0;

  // The pass's last rows as a sub-pass (last_rows_nodes): rows with a state of their own, on the buffers that hold a
  // row of the pass each from the first of them and a workspace carved for them, the attention's reduction the pass's
  // (enclosing_rows) and the sequence at their first position while a node of theirs runs, as a layer-major pass's
  // sub-passes.  Its nodes and the pass's others leave each other nothing to fuse with.  The position on the device
  // is written ahead of the first of its nodes in a row, and that node's launches are no programmatic dependents: an
  // attention kernel reads its rows' position before it waits for the kernel before.
  void set_last_rows() {
    last_.rows = kSampledRows;
    last_.res = &last_state_;
    last_.enclosing_rows = ps_.rows;
    last_.enclosing_position = s_->position;
    last_.n_embeds = 0;
    last_.embeds = nullptr;
    last_.embed_rows = nullptr;
    if (ps_.pos_3d) last_.pos_3d = ps_.pos_3d + size_t(last_first_) * 3;
    if (ps_.mtp_pos_3d) last_.mtp_pos_3d = ps_.mtp_pos_3d + size_t(last_first_) * 3;
    in_order_.pdl = false;
  }
  bool on_last_rows(size_t i) const { return i - begin_ < last_rows_.size() && last_rows_[i - begin_] != 0; }

  // A drafted round's start: the fold the round before it left, beside its drafting, joined ahead of its target's first
  // node (an adaptive round's: in its graph's root, adaptive_graph.cpp).
  void start_round() {
    if (ps_.fold_ahead && target_at_ < end_) {
      fork_side(s_->fold_side, ps_.v.L.st);
      fold_left(s_, s_->fold_side.st);
      end_side(s_->fold_side);
      fold_forked_ = true;
    }
    // ahead of the round's drafts or beside them (an adaptive round's: draft_step_range)
    kept_context(ps_, 0, opts(ps_.v.L).context_beside);
  }

  // Ahead of node i: what the target's first node needs joined, and the edges of the audit's visits.
  void reach(size_t i) {
    if (i == target_at_) {
      if (std::exchange(fold_forked_, false)) join_side(s_->fold_side, ps_.v.L.st);
      kept_context_join(ps_);  // its staging is the row buffers the target fills
    }
    if (visit_ < visits_.size() && i == visits_[visit_].end) charge_visit();
    if (visit_ < visits_.size() && i == visits_[visit_].begin) ps_.audit->mark(s_);
  }
  void charge_visit() {
    ps_.audit->charge(s_, visits_[visit_].kind, visits_[visit_].represents);
    ++visit_;
  }

  // The step node i is in, opened at its first node, run or skipped: a plan's step is consumed whatever the pass skips
  // of it.  Every node of a step runs between its begin_step and end_step (step_spans.h): its layer's weights, K/V and
  // workspace bound for each of them, whatever the program runs between the layer's blocks.  Null: in none.
  const StepSpan* open_step(size_t i) {
    const int span = ps_.round ? -1 : steps_.plan.span_of[i - begin_];
    if (span < 0) return nullptr;
    const StepSpan& sp = steps_.plan.spans[size_t(span)];
    if (begin_ + sp.begin != i) return &sp;
    const paged::StepNeed& need = take_need(steps_, &need_cursor_, sp, 0);
    if (steps_.idle[size_t(span)] && !pass_.plan_active()) return &sp;
    pass_.begin_step(need.kind, need.visit, need.slice, need.workspace_bytes);
    rows_.bind_step(need.kind, need.visit, need.slice, steps_.need_loop[size_t(span)] != 0, &cur_);
    step_open_ = true;
    return &sp;
  }
  void close_step() {
    pass_.issue_next_pull();
    flush_step_pending(cur_, rows_.rows_active());
    pass_.end_step();
    rows_.on_step_end(0);
    step_open_ = false;
  }

  void run_one(size_t i, const StepSpan* sp, bool closes) {
    const flyx_node& nd = p_->nodes[i];
    const Block* blk = p_->block[i];
    const bool lasts = on_last_rows(i);
    Pass& at = lasts ? last_ : cur_;
    if (!ps_.round) bind_workspace(i, sp, lasts, at);
    if (lasts != was_last_) {
      at.res->clear_staged();
      if (lasts) {
        params_at(at_.P, s_->P_shift, last_first_, cur_.v.L.st);
        last_.v.L.opt = &in_order_;
      }
    }
    audit_node(nd, blk, at.rows);
    look_ahead(i, sp, closes, lasts, at);
    if (dense_ring_ && nd.kind == FLYX_NODE_RUN && blk) turn_ring(nd.block);
    if (lasts) {
      s_->position = at_.position + last_first_;
      s_->P = s_->P_shift;
    }
    exec_node(at, i);
    if (blk && at.routed_ahead == std::get_if<MoeBlock>(blk)) at.routed_ahead = nullptr;
    bool fused = false;
    if (const MoeBlock* moe = side_rows_moe(at, i, end_, &fused); moe && moe_route_ahead(at, *moe, fused))
      at.routed_ahead = moe;
    if (lasts) at_.back();
    was_last_ = lasts;
  }

  void bind_workspace(size_t i, const StepSpan* sp, bool lasts, Pass& at) {
    const flyx_node& nd = p_->nodes[i];
    const Block* blk = p_->block[i];
    const int enclosing = lasts ? ps_.rows : ps_.enclosing_rows;
    const NodeOp op = node_op(s_->m, nd, blk, lasts ? kSampledRows : node_rows(taps_, nd, blk, 0, ps_.rows), enclosing);
    // In its step, which mapped what its widest node carves, a later node reads the rows the step bound.
    if (!sp && !op.leave) pass_.map_workspace_only(op.bytes);
    else if (rows_.rows_active() && !(sp && begin_ + sp->begin == i)) cur_.v.b.x = state_.x_cur;
    if (lasts) {
      last_.v = cur_.v;
      last_.v.b = layer_major_slot(s_->m, layer_major_of(p_), cur_.v.b, 0, last_first_);
      last_state_.x_cur = last_.v.b.x;
    }
    if (!op.leave)
      pass_.bind_op(s_->m, op.op_rows, enclosing, op.kind, op.is_global, op.has_loop, op.moe_experts, &at);
  }

  // The steps ahead of node i on `at` (before_node), told the node that runs next on the same rows with nothing
  // between.
  void look_ahead(size_t i, const StepSpan* sp, bool closes, bool lasts, Pass& at) {
    // (when Class 5 paged rows are active, end_step may release or rebind x_cur, so nothing is left for a node past
    // a step that closes)
    size_t ahead = closes && rows_.rows_active() ? kNoNode : next_run(ps_, i, end_);
    if (ahead != kNoNode && on_last_rows(ahead) != lasts) ahead = kNoNode;
    if (dense_ring_ && ahead != kNoNode &&
        paged::decode_dense_lands_at(bm_, p_->nodes[i].block, p_->nodes[ahead].block))
      ahead = kNoNode;
    before_node(at, i, ahead, carry_ ? end_ : kNoNode);
    // The next node in this node's step with no step boundary (and no paged rows' rebinding) between: what this node
    // leaves in the step's workspace is still bound when it runs (moe_layer's sum left for the HC SCATTER).
    at.res->next_in_step = ahead != kNoNode && sp && i + 1 < begin_ + sp->end && !rows_.rows_active();
  }

  // Before the ring turns: join any side-stream reads and flush all deferred work, so every kernel reading the slot
  // the ring fills next is submitted on the pass's stream ahead of its refill mark.
  void turn_ring(int block) {
    if (paged::decode_dense_turns(bm_, block)) {
      join(&state_.expert_work, s_->expert_side);
      join(&state_.ahead_work, s_->ahead_side);
      flush_all_pending(cur_);
      state_.clear_staged();
    }
    paged::decode_dense_turn(bm_, block, cur_.v.L.st);
  }

  void join(bool* forked, const SideStream& side) {
    if (std::exchange(*forked, false)) join_side(side, ps_.v.L.st);
  }

  void finish() {
    if (state_.ple_fetch) s_->ple_prefetch.end_pass(cur_);
    join(&state_.expert_work, s_->expert_side);
    settle_experts(cur_);
    join(&state_.ahead_work, s_->ahead_side);
    join(&state_.fold_work, s_->fold_side);
    kept_context_join(ps_);
    flush_all_pending(cur_);
    s_->qsa_stage_end(ps_.v.L.st);
    s_->stage_end(ps_.v.L.st);
    ring_->finish();
    if (carry_) {
      // The next segment's own row scope binds its banks: this one's paged rows' state would hand it a dead scope's.
      if (state_.paged_rows) throw std::logic_error("cuda: a split round with paged row banks");
      *carry_ = state_;  // its side streams joined: the next segment's capture forks them again where it asks
      carry_->clear_staged();
    }
    if (visit_ < visits_.size()) charge_visit();
    // replay_head's pre-head vector: none from a pass that skipped blocks, whose last row is not the head's input
    if (skipped_any_) s_->head_captured = false;
  }

  const Pass& ps_;
  flyx_seq* const s_;
  flyx_bmodel* const bm_;
  flyx_plan* const p_;
  const size_t begin_, end_, target_at_;
  ResState* const carry_;
  const PrefillSteps& steps_;
  const PagedTapWindow& taps_;
  const std::vector<char>& last_rows_;  // last_rows_nodes
  const int last_first_ = ps_.rows - kSampledRows;

  ResState state_;
  Pass cur_;
  ResState last_state_{};
  Pass last_;
  KernelOptions in_order_;
  bool was_last_ = false;  // the node before ran on the last rows
  const SequenceAt at_;

  const std::vector<BusBill::Visit> visits_;
  size_t visit_ = 0;  // the next to charge
  bool skipped_any_ = false;
  bool fold_forked_ = false;

  paged::PagedPassScope pass_;
  PagedRowPassScope rows_;
  size_t need_cursor_ = 0;
  bool step_open_ = false;
  // A decode plan streaming dense weights or running dense MLPs on the CPU: the decode dense ring copies each streamed
  // layer, or a CPU layer's rest, ahead of the nodes that read it (bind_weights.h decode_dense_*).  Under segmented
  // graph capture, the outer runner owns DecodeDenseRoundGuard and turns the ring strictly between segments.
  const bool dense_ring_;
  std::optional<paged::DecodeDenseRoundGuard> ring_;
};

// carry: one segment of a round cut into several (forward_segment), from *carry's state where it resumes, its own left
// there flushed; its lookahead ends at `end`, and the caller holds the round's DecodeDenseRoundGuard.  Null: a pass of
// its own.
void forward_nodes(const Pass& ps, size_t begin, size_t end, int copy_prefix, ResState* carry = nullptr,
                   bool resume = false) {
  if (carry && !ps.round) throw std::logic_error("cuda: a split pass is a round's");
  // The pass's steps, planned once for its nodes (a round runs in none) and admitted against the matching plan's before
  // any of the pass's work -- its stagings, a QSA flush, the scope's tail preload and first pulls, a kernel: a refusal
  // starts nothing (PagedPassScope::admit).
  const std::vector<char> last_rows = last_rows_nodes(ps, begin, end);
  const NodeSteps steps = ps.round ? NodeSteps{} : steps_of_nodes(ps, begin, end, last_rows);
  paged::PassAdmission admission =
      paged::PagedPassScope::admit(const_cast<flyx_bmodel*>(ps.s->m), ps.rows, 0, /*layer_major=*/false, !ps.round,
                                   ps.s, /*aligned_slices=*/true, steps.steps.needs, steps.opens);
  const PassProfiler prof(ps, begin, end, begin == 0);
  stage_caches(ps, begin, end, copy_prefix);
  stage_indexed(ps, begin, end);
  NodeRun(ps, begin, end, steps, last_rows, std::move(admission), carry, resume).run(prof);
  prof.finish();
}

// ---- layer by layer over sub-passes --------------------------------------------------------------------------------

// A layer-major pass's sub-passes, each a pass of its own rows with its slot of the buffers a node leaves to the next
// and its own AttnRes counters.
struct SubPasses {
  std::vector<int> first;  // each one's first row in the pass, and the pass's rows
  std::vector<int> rows;
  std::vector<Pass> pass;
  std::vector<ResState> res;
  std::vector<ScoreRun> score;
  bool score_before_last = false;  // one before the last scores rows
  int count() const { return int(pass.size()); }
};

SubPasses split_pass(const Pass& ps, const LayerMajor& lm) {
  SubPasses out;
  out.first = layer_major_boundaries(ps.rows, lm, ps.s->position);
  const size_t subs = out.first.size() - 1;
  if (int(subs) > lm.slots || !lm.params) throw std::logic_error("cuda: a layer-major pass past its buffers");
  out.rows.resize(subs);
  out.pass.assign(subs, ps);
  out.res.resize(subs);
  out.score.resize(subs);
  for (size_t j = 0; j < subs; ++j) {
    const int first = out.first[j], rows = out.first[j + 1] - first;
    if (rows <= FLYX_MAX_ROWS) throw std::logic_error("cuda: a layer-major sub-pass of a round's rows");
    out.rows[j] = rows;
    Pass& q = out.pass[j];
    q.rows = rows;
    q.v.b = layer_major_slot(ps.s->m, lm, ps.v.b, int(j), first);
    q.sample_last = ps.sample_last && j + 1 == subs;
    q.sub = int(j);
    q.subs = int(subs);
    q.enclosing_rows = ps.rows;
    q.enclosing_position = ps.s->position;
    q.embed_lo = nullptr;
    q.score = nullptr;
    const int32_t* const targets = ps.score && ps.score->targets_host ? ps.score->targets_host + first : nullptr;
    if (targets && std::any_of(targets, targets + rows, [](int32_t t) { return t >= 0; })) {
      out.score[j] = {targets, ps.score->targets_dev + first, ps.score->out_dev + first, rows, ps.score->top_logprobs};
      q.score = &out.score[j];
      if (j + 1 != subs) out.score_before_last = true;
    }
    if (ps.embed_lo) {
      const int lo = ps.embed_lo[j], hi = ps.embed_lo[j + 1];
      q.n_embeds = hi - lo;
      q.embeds = hi > lo ? ps.embeds + size_t(lo) * size_t(ps.s->m->hidden) : nullptr;
      q.embed_rows = hi > lo ? ps.embed_rows + lo : nullptr;
    }
    if (ps.pos_3d) q.pos_3d = ps.pos_3d + size_t(first) * 3;
    if (ps.mtp_pos_3d) q.mtp_pos_3d = ps.mtp_pos_3d + size_t(first) * 3;
    out.res[j].x_cur = q.v.b.x;
    q.res = &out.res[j];
  }
  return out;
}

// Every node over the sub-passes in turn, a step's nodes a sub-pass at a time.
class LayerMajorRun {
 public:
  LayerMajorRun(const Pass& ps, const LayerMajor& lm, SubPasses& subs, const PrefillSteps& steps,
                const PagedTapWindow& taps, const SequenceAt& home, paged::PassAdmission admission)
      : ps_(ps),
        s_(ps.s),
        p_(ps.p),
        lm_(lm),
        subs_(subs),
        steps_(steps),
        taps_(taps),
        home_(home),
        pass_(std::move(admission), ps.v.L.st, ps.p->temporary, ps.return_to_decode),
        rows_(const_cast<flyx_bmodel*>(ps.s->m), &pass_) {
    rows_.set_tap_program(p_);
    rows_.attach(subs.res.data(), subs.first.data(), subs.rows.data(), subs.count(), taps);
    for (const StepSpan& sp : steps.plan.spans) lone_collapse_.push_back(span_skips_collapse_before_last(p_, sp));
  }

  void run(const PassProfiler& prof) {
    for (size_t i = 0; i < p_->nodes.size();) {
      const int span = steps_.plan.span_of[i];
      const size_t to = span < 0 ? i + 1 : steps_.plan.spans[size_t(span)].end;
      if (span < 0) run_free(i);
      else run_span(size_t(span));
      home_.back();
      prof.mark_range(i + 1, to);
      i = to;
    }
    finish();
  }

 private:
  Pass& enter(int j) {
    Pass& cur = subs_.pass[size_t(j)];
    s_->position = home_.position + subs_.first[size_t(j)];
    s_->P = lm_.params + j;
    // A recurrent layer saves exactly the sub-pass containing the checkpoint. At a cut the next sub-pass
    // saves its input state, which is the preceding sub-pass's output state.
    s_->pass_snap =
        home_.snapshot >= s_->position && home_.snapshot < s_->position + cur.rows ? home_.snapshot : -1;
    return cur;
  }

  // Whether sub-pass j runs node i: the head of the pass's last row, with the collapse that is for it alone, runs in
  // the last one and in those that score rows; a drafter's context where its tap window has rows.
  bool runs(size_t i, int j) const {
    const flyx_node& nd = p_->nodes[i];
    const Block* blk = p_->block[i];
    const Pass& cur = subs_.pass[size_t(j)];
    const int span = steps_.plan.span_of[i];
    if (span >= 0 && node_rows(taps_, nd, blk, subs_.first[size_t(j)], cur.rows) <= 0) return false;
    const bool for_last =
        last_row_head(nd, blk) || (span >= 0 && lone_collapse_[size_t(span)] && head_hc_collapse(nd, blk));
    return !for_last || j + 1 == subs_.count() || cur.score;
  }

  // Ahead of node i of sub-pass j: before_node, told the node that sub-pass runs next in the node's step
  // (allow_same_span), or the HC SCATTER's next mix that takes its deferred scatter (next_fused, no step between).
  void before(Pass& cur, size_t i, int j, bool allow_same_span) {
    const LayerMajorLookahead la = layer_major_lookahead(
        i, p_->nodes.size(), steps_.plan.span_of, allow_same_span, rows_.rows_active(), node_is_hc_scatter(p_, i),
        [&](size_t k) { return runs(k, j); }, [&](size_t k) { return node_takes_hc_scatter(p_, k); });
    const bool run = la.kind != LayerMajorLookaheadKind::none && p_->nodes[la.next_node].kind == FLYX_NODE_RUN &&
                     p_->block[la.next_node];
    const bool same_span = run && la.kind == LayerMajorLookaheadKind::same_span;
    before_node(cur, i, same_span ? la.next_node : kNoNode);
    cur.res->next_in_step = same_span && !rows_.rows_active();
    if (run && la.kind == LayerMajorLookaheadKind::hc_scatter) {
      cur.next_block = p_->block[la.next_node];
      cur.next_fused = true;
    }
  }

  void bind_op(const NodeOp& op, Pass& cur) {
    pass_.bind_op(s_->m, op.op_rows, ps_.rows, op.kind, op.is_global, op.has_loop, op.moe_experts, &cur);
  }

  // A session with pageable K/V: the rows sub-pass `cur` wrote, on to host memory right after its attention.
  void flush_pages(size_t i, const Pass& cur) {
    if (s_->page_layers.empty()) return;
    if (const int kv = attention_kv(p_, i); kv >= 0) s_->flush_page_layer(kv, s_->position, cur.rows);
  }

  // A node outside every step, over the sub-passes in turn.
  void run_free(size_t i) {
    const flyx_node& nd = p_->nodes[i];
    const Block* blk = p_->block[i];
    for (int j = 0; j < subs_.count(); ++j) {
      if (!runs(i, j)) continue;
      Pass& cur = enter(j);
      const NodeOp op = node_op(s_->m, nd, blk, cur.rows, ps_.rows);
      if (!op.leave) {
        pass_.map_workspace_only(op.bytes);
        bind_op(op, cur);
      } else if (rows_.rows_active()) {
        cur.v.b.x = cur.res->x_cur;
      }
      before(cur, i, j, /*allow_same_span=*/false);
      audit_node(nd, blk, cur.rows);
      exec_node(cur, i);
      flush_pending_hc_write(cur);  // the next sub-pass's rows run next
      if (rows_.rows_active()) {
        flush_pending_hc_scatter(cur);
        flush_pending_moe_sum(cur);
      }
      cur.res->clear_staged();
      flush_pages(i, cur);
      if (nd.kind == FLYX_NODE_LOOP_NEXT) rows_.on_step_end(j);
    }
  }

  // A step's nodes, one step a sub-pass that runs any of them (the list's entries, in turn).
  void run_span(size_t k) {
    const size_t needs_end = steps_.first_need[k] + steps_.need_count[k];
    for (int j = 0; j < subs_.count(); ++j)
      if (need_cursor_ < needs_end && steps_.needs[need_cursor_].slice == j) run_step(k, j);
  }

  // Sub-pass j's nodes of span k, between its begin_step and end_step.
  void run_step(size_t k, int j) {
    const StepSpan& sp = steps_.plan.spans[k];
    Pass& cur = enter(j);
    const paged::StepNeed& need = take_need(steps_, &need_cursor_, sp, j);
    pass_.begin_step(need.kind, need.visit, need.slice, need.workspace_bytes);
    rows_.bind_step(need.kind, need.visit, need.slice, steps_.need_loop[k] != 0, &cur);
    size_t pull_after = sp.begin;
    for (size_t i = sp.begin; i <= sp.last_member; ++i)
      if (runs(i, j)) pull_after = i;
    ResState::PendingHcWrite next_write{};
    for (size_t i = sp.begin; i < sp.end; ++i) {
      if (!runs(i, j)) continue;
      const flyx_node& nd = p_->nodes[i];
      const Block* blk = p_->block[i];
      if (i != sp.begin && rows_.rows_active()) cur.v.b.x = cur.res->x_cur;
      const NodeOp op =
          node_op(s_->m, nd, blk, node_rows(taps_, nd, blk, subs_.first[size_t(j)], cur.rows), ps_.rows);
      if (!op.leave) bind_op(op, cur);
      before(cur, i, j, /*allow_same_span=*/true);
      if (nd.kind == FLYX_NODE_TAP && audit::on()) audit::step("tap", nd.block, cur.rows);
      else audit_node(nd, blk, cur.rows);
      if (i + 1 == sp.end && writes_across(sp.end, j)) next_write = carry_hc_write(cur, i);
      if (!next_write) exec_node(cur, i);
      flush_pages(i, cur);
      if (i == pull_after) pass_.issue_next_pull();
    }
    flush_step_pending(cur, rows_.rows_active());
    cur.res->pending_hc_write = next_write;
    cur.res->clear_staged();
    pass_.end_step();
    rows_.on_step_end(j);
  }

  // Whether what sub-pass j leaves pending of a static hyper-connection's WRITE at a step's end can go to node `next`,
  // the first of the next step.
  bool writes_across(size_t next, int j) const {
    return next < p_->nodes.size() && !rows_.rows_active() && s_->m->hc_static && steps_.plan.span_of[next] >= 0 &&
           runs(next, j);
  }

  void finish() {
    bool expert_work = false, ahead_work = false;
    for (int j = 0; j < subs_.count(); ++j) {
      const Pass& cur = enter(j);
      expert_work = expert_work || cur.res->expert_work;
      ahead_work = ahead_work || cur.res->ahead_work;
      flush_all_pending(cur);
    }
    home_.back();
    const cudaStream_t st = ps_.v.L.st;
    if (expert_work) join_side(s_->expert_side, st);
    if (ahead_work) join_side(s_->ahead_side, st);
    s_->stage_end(st);
    if (!s_->page_layers.empty() && ps_.pages_flushed) *ps_.pages_flushed = true;
  }

  const Pass& ps_;
  flyx_seq* const s_;
  const flyx_plan* const p_;
  const LayerMajor& lm_;
  SubPasses& subs_;
  const PrefillSteps& steps_;
  const PagedTapWindow& taps_;
  const SequenceAt& home_;
  std::vector<char> lone_collapse_;  // by span: span_skips_collapse_before_last
  paged::PagedPassScope pass_;
  PagedRowPassScope rows_;
  size_t need_cursor_ = 0;
};

// A layer-major pass (LayerMajor): every node over the sub-passes in turn, each sub-pass a pass of its own rows at its
// own position (s->position and s->P moved to it).  A streamed layer's weights are leased and an offloaded MoE's cold
// experts staged once a node.  The attentions stage after the earlier sub-pass's cache writes.  A session with pageable
// K/V moves each pageable cache's rows of a sub-pass to host memory right after its attention's sub-pass, and stages in
// turn on the pass's stream (no copy ahead: the next sub-pass's staging reads host memory the flush before it wrote).
void forward_layer_major(const Pass& ps) {
  flyx_seq* const s = ps.s;
  const LayerMajor& lm = layer_major_of(ps.p);
  const cudaStream_t st = ps.v.L.st;
  const SequenceAt home(s);
  SubPasses subs = split_pass(ps, lm);
  // The pass's steps, planned once for its nodes and sub-passes and admitted against the matching plan's before any of
  // its work -- the sub-passes' parameters, a staging, an expert hold's copies, the scope's tail preload and first
  // pulls, a kernel: a refusal starts nothing (PagedPassScope::admit).
  // Manifest multi-slice offsets follow slice_rows(rows, sub_rows) from row 0; an unaligned follow-up turn shifts
  // slice boundaries, so fall back to direct fixed-VA mapping when the position is not alignment-aligned on several
  // sub-passes (or when earlier ones run scored HeadBlock slices beyond the manifest's last-slice-only HEAD step).
  const bool aligned_slices = subs.count() <= 1 || (home.position % lm.alignment == 0 && !subs.score_before_last);
  // The pass's feature taps and the rows they hold (its admission's plan's, decided the same way ahead of it).
  const PagedTapWindow taps =
      paged_tap_window(s->m, s, ps.p, ps.rows,
                       paged::PagedPassScope::matching_plan_chunk(s->m, ps.rows, lm.sub_rows, /*layer_major=*/true,
                                                                  /*active=*/true, aligned_slices));
  const PrefillSteps steps = layer_major_prefill_steps(ps, subs.pass, subs.first, taps);
  paged::PassAdmission admission =
      paged::PagedPassScope::admit(const_cast<flyx_bmodel*>(s->m), ps.rows, lm.sub_rows, /*layer_major=*/true,
                                   /*active=*/true, s, aligned_slices, steps.needs);
  for (int j = 0; j < subs.count(); ++j)  // P at each sub-pass's first row
    params_at(home.P, lm.params + j, subs.first[size_t(j)], st);
  const PassProfiler prof(ps, 0, ps.p->nodes.size());
  // Earlier sub-passes write into the same cache a later one reads. A copy launched ahead on another
  // stream (including a different staging parity) could read that range before its producer writes it.
  s->stage_begin({}, st);
  LayerMajorRun(ps, lm, subs, steps, taps, home, std::move(admission)).run(prof);
  prof.finish();
}

}  // namespace

void forward(const Pass& ps, int copy_prefix) {
  const int sub_rows = ps.round ? 0 : layer_major_rows_of(ps.p);
  if (ps.sub < 0 && sub_rows > 0 && ps.rows > sub_rows) return forward_layer_major(ps);
  forward_nodes(ps, 0, ps.p->nodes.size(), copy_prefix);
}

void forward_target(const Pass& ps, int copy_prefix) {
  forward_nodes(ps, target_start(ps.p), ps.p->nodes.size(), copy_prefix);
}

void forward_segment(const Pass& ps, size_t begin, size_t end, int copy_prefix, ResState* carry, bool resume) {
  if (!carry) throw std::logic_error("cuda: a segmented round requires carry state");
  if (begin >= end) return;
  forward_nodes(ps, begin, end, copy_prefix, carry, resume);
}

void kept_context(const Pass& ps, int leave, bool beside) {
  ps.s->kept_beside = false;
  if (ps.kept_chunks <= 0) return;
  const flyx_bmodel* m = ps.s->m;
  const int b = m->drafters.dflash_block();
  const Block& blk = m->blocks[size_t(b)];
  // The implementation a round's context node of the block runs (lower: resolve), whose bits it gives.
  const bool fused = !generic_impl(resolve(m, flyx_node{FLYX_NODE_CONTEXT, b, 0, 0}, &blk, FLYX_MAX_ROWS));
  // Beside: draft_block waits on it before its first attention, the first of the round's nodes that reads what the
  // step writes (kept_context_join else).
  ps.s->kept_beside = kept_context_rows(ps, std::get<DFlashBlock>(blk), fused, leave, beside);
}

void kept_context_join(const Pass& ps) {
  if (!ps.s->kept_beside) return;
  join_side(*ps.v.L.side, ps.v.L.st);
  ps.s->kept_beside = false;
}

bool experts_move_beside(const Pass& ps) {
  return ps.round && !ps.batch && ps.res && ps.s->experts_in.st && ps.v.L.st == ps.s->st;
}

void settle_experts(const Pass& ps) {
  if (!ps.res || ps.res->experts_moving.empty()) return;
  const cudaStream_t st = ps.v.L.st;
  const SideStream& side = ps.s->experts_out;
  end_side(side);
  join_side(side, st);
  std::map<const ExpertCacheHead*, const ExpertCacheTables*> caches;
  for (const ExpertCacheTables* t : std::exchange(ps.res->experts_moving, {})) caches.emplace(t->head, t);
  for (const auto& [head, t] : caches) expert_cache_settle(*t, st);
}

void draft_step_range(const Pass& ps, int start, int end) {
  if (start == 0) kept_context(ps, 0, opts(ps.v.L).context_beside);
  for (size_t i = 0; i < ps.p->nodes.size(); ++i) {
    if (ps.p->nodes[i].kind != FLYX_NODE_DRAFT || !ps.p->block[i]) continue;
    const bool fused = ps.p->impl[i] != &kGeneric;
    if (const auto* t = std::get_if<MtpBlock>(ps.p->block[i])) {
      mtp_draft(ps, *t, end, fused, start);
    } else if (const auto* e = std::get_if<Eagle4Block>(ps.p->block[i])) {
      eagle4_draft(ps.s, *e, end, ps.v.L, fused, start);
    } else if (const auto* g = std::get_if<KvSharedMtpBlock>(ps.p->block[i])) {
      kv_shared_mtp_draft(ps.s, *g, end, ps.v.L, fused, start);
    } else if (const auto* d = std::get_if<DFlashBlock>(ps.p->block[i])) {
      draft_block(ps.s, *d, end, ps.v.L, ps.p->nodes[i].arg1 == FLYX_DRAFT_TREE, fused);
    } else if (const auto* ds = std::get_if<DSparkBlock>(ps.p->block[i])) {
      dspark_draft(ps.s, *ds, end, ps.v.L, fused, start, ps.p->width);
    }
    break;
  }
  kept_context_join(ps);
}

}  // namespace flyx::cuda

void flyx_seq::print_profile() {
  std::fprintf(stderr, "flyx-cuda profile (no graphs; per pass, summed over layers):\n");
  std::map<std::string, long> passes;
  for (const auto& [k, v] : prof)
    if (k.ends_with("(passes)")) passes[k.substr(0, k.size() - 8)] = v.calls;
  for (const auto& [ph, np] : passes) {
    double total = 0;
    for (const auto& [k, v] : prof)
      if (k.starts_with(ph) && !k.ends_with("(passes)")) total += v.ms;
    std::fprintf(stderr, "  %s %ld passes, %.3f ms per pass\n", ph.c_str(), np, total / np);
    for (const auto& [k, v] : prof)
      if (k.starts_with(ph) && !k.ends_with("(passes)"))
        std::fprintf(stderr, "    %-24s %8.3f ms  %5.1f%%\n", k.substr(ph.size()).c_str(), v.ms / np,
                     100 * v.ms / total);
  }
}
