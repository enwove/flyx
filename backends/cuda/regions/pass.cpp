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

// carry: one segment of a round cut into several (forward_segment), from *carry's state where it resumes, its own left
// there flushed; its lookahead ends at `end`, and the caller holds the round's DecodeDenseRoundGuard.  Null: a pass of
// its own.
void forward_nodes(const Pass& ps, size_t begin, size_t end, int copy_prefix, ResState* carry = nullptr,
                   bool resume = false) {
  auto* s = ps.s;
  if (carry && !ps.round) throw std::logic_error("cuda: a split pass is a round's");
  // The pass's steps, planned once for its nodes (a round runs in none) and admitted against the matching plan's before
  // any of the pass's work -- its stagings, a QSA flush, the scope's tail preload and first pulls, a kernel: a refusal
  // starts nothing (PagedPassScope::admit).
  PrefillSteps steps;
  std::vector<char> opens;  // per need: whether the traversal opens its step (an idle span's weights are not read)
  // The pass's feature taps and the rows they hold (its admission's plan's, decided the same way ahead of it).
  PagedTapWindow taps;
  const std::vector<char> last_nodes = last_rows_nodes(ps, begin, end);
  auto on_last_rows = [&](size_t i) { return i - begin < last_nodes.size() && last_nodes[i - begin] != 0; };  // node i
  if (!ps.round) {
    taps = paged_tap_window(s->m, s, ps.p, ps.rows,
                            paged::PagedPassScope::matching_plan_chunk(s->m, ps.rows, 0, /*layer_major=*/false,
                                                                       /*active=*/true, /*aligned_slices=*/true));
    std::vector<char> skips(end - begin, 0);
    for (size_t i = begin; i < end; ++i) skips[i - begin] = skipped_node(ps, i);
    steps = pass_prefill_steps(ps, begin, end, skips, last_nodes, taps);
    opens.assign(steps.needs.size(), 1);
    for (size_t k = 0; k < steps.idle.size(); ++k)
      if (steps.idle[k])
        for (size_t j = 0; j < steps.need_count[k]; ++j) opens[steps.first_need[k] + j] = 0;
  }
  auto* bm = const_cast<flyx_bmodel*>(s->m);
  paged::PassAdmission admission = paged::PagedPassScope::admit(bm, ps.rows, 0, /*layer_major=*/false, !ps.round, s,
                                                                /*aligned_slices=*/true, steps.needs, opens);
  const PassProfiler prof(ps, begin, end, begin == 0);
  // What the pass's attentions read through stagings, in order: the caches' views and the copies in
  // host memory (0073); their copies to the stagings start ahead.
  // A prefill's windows of keys past the stagings take the two parities in turn, a small pass past them none (0074).
  std::vector<flyx_seq::StageItem> staged;
  int parity = 0;
  // A copy in host memory: its chunks (copy_plan, made for the round's prefix by copy_for), each to its place in
  // the copy ring (stage_begin), by DMA up to the prefix (stage_dma) or by the stage kernel.  A wide round reads the
  // copy 16 rows at a time: a whole copy (one chunk: flyx_bmodel::wide_round) staged so once for all of them, else each
  // 16 rows copying its chunks itself (flyx_seq::copy_chunks).
  const int dma_end = s->m->opt.stage_dma ? copy_prefix : 0;
  if (s->copy_ring > 0) s->copy_plan.dma_end = dma_end;
  auto stage_kv = [&](int kv_idx) {
    const KvBuf& kb = s->kv[size_t(kv_idx)];
    if (kb.vk && ps.reads_cache(kb)) {
      if (const int windows = ps.round ? 0 : s->windows(kb, ps.rows)) {
        const int from = s->window_from(kb), len = s->window_len(kb), end_pos = s->position + ps.rows;
        for (int w = 0; w < windows; ++w) {
          const int w0 = from + w * len;
          staged.push_back({kv_idx, false, w0, std::min(end_pos, w0 + len), parity});
          parity = kb.wslot[1] >= 0 ? parity ^ 1 : 0;
        }
      } else if (!s->reads_direct(kb, ps.rows, ps.round)) {
        staged.push_back({kv_idx, false});
      }
    }
    if (kb.copy_hosted && ps.reads_copy_only(kb) && (ps.rows <= FLYX_MAX_ROWS || s->copy_plan.n == 1))
      for (int c = 0; c < s->copy_plan.n; ++c)
        staged.push_back({kv_idx, true, dma_end, 0, -1, c});
  };
  for (size_t i = begin; i < end; ++i) {
    if (ps.p->nodes[i].kind != FLYX_NODE_RUN || !ps.p->block[i] || skipped_node(ps, i)) continue;
    if (const auto* a = std::get_if<AttnBlock>(ps.p->block[i])) stage_kv(a->kv);
    else if (const auto* r = std::get_if<RelAttnBlock>(ps.p->block[i])) stage_kv(r->kv);
  }
  if (ps.audit) staged.clear();
  s->stage_begin(std::move(staged), ps.v.L.st);
  std::vector<int> qsa_staged;
  if (!ps.round && !s->qsa_layers.empty() && s->m->qsa_stage_ready() && ps.rows > FLYX_MAX_ROWS) {
    for (size_t i = begin; i < end; ++i) {
      if (ps.p->nodes[i].kind != FLYX_NODE_RUN || !ps.p->block[i] || skipped_node(ps, i)) continue;
      const auto* a = std::get_if<AttnBlock>(ps.p->block[i]);
      if (!a || a->index_state < 0 || a->kv < 0) continue;
      const KvBuf& kb = s->kv[size_t(a->kv)];
      if (!kb.qsa_host()) continue;
      const QsaCache& c = kb.qsa;
      if (s->position <= c.sink || s->position - c.sink > s->m->qsa_stage_positions) continue;
      if (c.row != s->m->qsa_stage_row || c.nkv != s->m->qsa_stage_nkv ||
          kb.fmt != s->m->qsa_stage_fmt)
        continue;
      qsa_staged.push_back(a->kv);
    }
  }
  s->qsa_stage_begin(std::move(qsa_staged), ps.v.L.st);
  // A segment begins no PLE reads: the block's own segment does.
  ResState res_state{};
  if (carry && resume) {
    res_state = *carry;
    if (!res_state.x_cur) res_state.x_cur = ps.v.b.x;
  } else {
    res_state.x_cur = ps.v.b.x;
    res_state.ple_fetch = ps.round && !s->ple_prefetch.empty() && !carry;
  }
  if (res_state.ple_fetch && begin < target_start(ps.p)) s->ple_prefetch.ask_anchor(ps);
  Pass cur = ps;
  cur.res = &res_state;
  // The pass's last rows as a sub-pass (last_rows_nodes): rows with a state of their own, on the buffers that hold a
  // row of the pass each from the first of them and a workspace carved for them, the attention's reduction the pass's
  // (enclosing_rows) and the sequence at their first position while a node of theirs runs, as forward_layer_major's
  // sub-passes.  Its nodes and the pass's others leave each other nothing to fuse with.  The position on the device
  // is written ahead of the first of its nodes in a row, and that node's launches are no programmatic dependents: an
  // attention kernel reads its rows' position before it waits for the kernel before.
  const int last_first = ps.rows - kSampledRows;
  ResState last_state{};
  Pass last = ps;
  last.rows = kSampledRows;
  last.res = &last_state;
  last.enclosing_rows = ps.rows;
  last.enclosing_position = s->position;
  last.n_embeds = 0;
  last.embeds = nullptr;
  last.embed_rows = nullptr;
  if (ps.pos_3d) last.pos_3d = ps.pos_3d + size_t(last_first) * 3;
  if (ps.mtp_pos_3d) last.mtp_pos_3d = ps.mtp_pos_3d + size_t(last_first) * 3;
  KernelOptions in_order = opts(ps.v.L);
  in_order.pdl = false;
  bool was_last = false;
  struct PassAt {
    flyx_seq* s;
    int position;
    DevParams* P;
    ~PassAt() {
      s->position = position;
      s->P = P;
    }
  } pass_at{s, s->position, s->P};
  const auto visits = ps.audit ? ps.audit->visits(ps, begin, end) : std::vector<BusBill::Visit>{};
  auto next = visits.begin();
  bool skipped_any = false;
  paged::PagedPassScope paged_pass(std::move(admission), cur.v.L.st, ps.p->temporary, ps.return_to_decode);
  PagedRowPassScope row_scope(bm, &paged_pass);
  row_scope.set_tap_program(ps.p);
  const int zero_first = 0;
  const int single_rows = ps.rows;
  row_scope.attach(&res_state, &zero_first, &single_rows, 1, taps);
  // Every node of a step runs between its begin_step and end_step (step_spans.h): its layer's weights, K/V and
  // workspace bound for each of them, whatever the program runs between the layer's blocks.
  size_t need_cursor = 0;
  bool step_open = false;
  auto close_step = [&] {
    paged_pass.issue_next_pull();
    flush_step_pending(cur, row_scope.rows_active());
    paged_pass.end_step();
    row_scope.on_step_end(0);
    step_open = false;
  };
  // A decode plan streaming dense weights or running dense MLPs on the CPU: the decode dense ring copies each streamed
  // layer, or a CPU layer's rest, ahead of the nodes that read it (bind_weights.h decode_dense_*).  Under segmented
  // graph capture, the outer runner owns DecodeDenseRoundGuard and turns the ring strictly between segments.
  const bool dense_ring = ps.round && !carry && s->m->paged_streamed_dense_decode;
  paged::DecodeDenseRoundGuard dense_ring_guard(bm, ps.p, begin, end, cur.v.L.st, dense_ring);
  // A drafted round's start: the fold the round before it left, beside its drafting, joined ahead of its target's
  // first node (an adaptive round's: in its graph's root, adaptive_graph.cpp).
  const size_t target_at = target_start(ps.p);
  bool fold_forked = ps.round && begin == 0 && ps.fold_ahead && target_at < end;
  if (fold_forked) {
    fork_side(s->fold_side, ps.v.L.st);
    fold_left(s, s->fold_side.st);
    end_side(s->fold_side);
  }
  // ahead of the round's drafts or beside them (an adaptive round's: draft_step_range)
  if (ps.round && begin == 0) kept_context(ps, 0, opts(ps.v.L).context_beside);
  for (size_t i = begin; i < end; ++i) {
    const flyx_node& nd = ps.p->nodes[i];
    const Block* blk = ps.p->block[i];
    if (fold_forked && i == target_at) {
      join_side(s->fold_side, ps.v.L.st);
      fold_forked = false;
    }
    if (i == target_at) kept_context_join(ps);  // its staging is the row buffers the target fills
    if (ps.audit && next != visits.end()) {
      if (i == next->end) {
        ps.audit->charge(s, next->kind, next->represents);
        ++next;
      }
      if (next != visits.end() && i == next->begin) ps.audit->mark(s);
    }
    const int span = ps.round ? -1 : steps.plan.span_of[i - begin];
    const StepSpan* sp = span >= 0 ? &steps.plan.spans[size_t(span)] : nullptr;
    if (sp && begin + sp->begin == i) {
      // At the step's first node, run or skipped: a plan's step is consumed whatever the pass skips of it.
      const paged::StepNeed& need = take_need(steps, &need_cursor, *sp, 0);
      if (!steps.idle[size_t(span)] || paged_pass.plan_active()) {
        paged_pass.begin_step(need.kind, need.visit, need.slice, need.workspace_bytes);
        row_scope.bind_step(need.kind, need.visit, need.slice, steps.need_loop[size_t(span)] != 0, &cur);
        step_open = true;
      }
    }
    const bool closes_step = sp && begin + sp->end == i + 1 && step_open;
    if (skipped_node(ps, i)) {  // after the audit's edges: a visit begins and ends at its nodes, run or not
      skipped_any = true;
      if (closes_step) close_step();
      prof.mark(i);
      continue;
    }
    const bool lasts = on_last_rows(i);
    Pass& at = lasts ? last : cur;
    if (!ps.round) {
      const NodeOp op = lasts ? node_op(s->m, nd, blk, kSampledRows, ps.rows)
                              : node_op(s->m, nd, blk, node_rows(taps, nd, blk, 0, ps.rows), ps.enclosing_rows);
      if (sp) {
        // In its step, which mapped what its widest node carves: a later node reads the rows the step bound.
        if (begin + sp->begin != i && row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
      } else if (!op.leave) {
        paged_pass.map_workspace_only(op.bytes);
      } else if (row_scope.rows_active()) {
        cur.v.b.x = cur.res->x_cur;
      }
      if (lasts) {
        last.v = cur.v;
        last.v.b = layer_major_slot(s->m, layer_major_of(ps.p), cur.v.b, 0, last_first);
        last_state.x_cur = last.v.b.x;
      }
      if (!op.leave)
        paged_pass.bind_op(s->m, op.op_rows, lasts ? ps.rows : ps.enclosing_rows, op.kind, op.is_global, op.has_loop,
                           op.moe_experts, &at);
    }
    if (lasts != was_last) {
      at.res->clear_staged();
      if (lasts) {
        params_at(pass_at.P, s->P_shift, last_first, cur.v.L.st);
        last.v.L.opt = &in_order;
      }
    }
    if (audit::on())
      if (const char* kind = audit_step_kind(nd, blk)) audit::step(kind, nd.block, at.rows);
    // (when Class 5 paged rows are active, end_step may release or rebind x_cur, so nothing is left for a node past
    // a step that closes)
    size_t ahead = closes_step && row_scope.rows_active() ? kNoNode : next_run(ps, i, end);
    if (ahead != kNoNode && on_last_rows(ahead) != lasts) ahead = kNoNode;
    if (dense_ring && ahead != kNoNode && paged::decode_dense_lands_at(bm, nd.block, ps.p->nodes[ahead].block))
      ahead = kNoNode;
    before_node(at, i, ahead, carry ? end : kNoNode);
    // The next node in this node's step with no step boundary (and no paged rows' rebinding) between: what this node
    // leaves in the step's workspace is still bound when it runs (moe_layer's sum left for the HC SCATTER).
    at.res->next_in_step = ahead != kNoNode && sp && i + 1 < begin + sp->end && !row_scope.rows_active();
    // Before the ring turns: join any side-stream reads and flush all deferred work, so every kernel reading the slot
    // the ring fills next is submitted on cur.v.L.st ahead of its refill mark.
    if (dense_ring && nd.kind == FLYX_NODE_RUN && blk) {
      if (paged::decode_dense_turns(bm, nd.block)) {
        if (res_state.expert_work) {
          join_side(s->expert_side, cur.v.L.st);
          res_state.expert_work = false;
        }
        if (res_state.ahead_work) {
          join_side(s->ahead_side, cur.v.L.st);
          res_state.ahead_work = false;
        }
        flush_all_pending(cur);
        res_state.clear_staged();
      }
      paged::decode_dense_turn(bm, nd.block, cur.v.L.st);
    }
    if (lasts) {
      s->position = pass_at.position + last_first;
      s->P = s->P_shift;
    }
    exec_node(at, i);
    if (blk && at.routed_ahead == std::get_if<MoeBlock>(blk)) at.routed_ahead = nullptr;
    bool moe_fused = false;
    if (const MoeBlock* moe = side_rows_moe(at, i, end, &moe_fused))
      if (moe_route_ahead(at, *moe, moe_fused)) at.routed_ahead = moe;
    if (lasts) {
      s->position = pass_at.position;
      s->P = pass_at.P;
    }
    was_last = lasts;
    if (closes_step) {
      close_step();
    } else if (nd.kind == FLYX_NODE_LOOP_NEXT) {
      row_scope.on_step_end(0);
    }
    prof.mark(i);
  }
  if (res_state.ple_fetch) s->ple_prefetch.end_pass(cur);
  if (res_state.expert_work) join_side(s->expert_side, ps.v.L.st);
  settle_experts(cur);
  if (res_state.ahead_work) join_side(s->ahead_side, ps.v.L.st);
  if (res_state.fold_work) join_side(s->fold_side, ps.v.L.st);
  kept_context_join(ps);
  flush_all_pending(cur);
  s->qsa_stage_end(ps.v.L.st);
  s->stage_end(ps.v.L.st);
  dense_ring_guard.finish();
  if (carry) {
    // The next segment's own row scope binds its banks: this one's paged rows' state would hand it a dead scope's.
    if (res_state.paged_rows) throw std::logic_error("cuda: a split round with paged row banks");
    *carry = res_state;
    carry->expert_work = false;  // joined above: the next segment's capture forks the expert stream again
    carry->ahead_work = false;   // (and the ahead stream where it asks)
    carry->fold_work = false;
    carry->clear_staged();
  }
  if (next != visits.end()) ps.audit->charge(s, next->kind, next->represents);
  // replay_head's pre-head vector: none from a pass that skipped blocks, whose last row is not the head's input
  if (skipped_any) s->head_captured = false;
  prof.finish();
}

// A layer-major pass (LayerMajor): every node over the sub-passes in turn, each sub-pass a pass of its own rows at its
// own position (s->position and s->P moved to it), with its slot of the buffers a node leaves to the next and its own
// AttnRes counters.  A streamed layer's weights are leased and an offloaded MoE's cold experts staged once a node.
// The attentions stage after the earlier sub-pass's cache writes. A session with pageable K/V moves
// each pageable cache's rows of a sub-pass to host memory right after its attention's sub-pass, and stages in turn on
// the pass's stream (no copy ahead: the next sub-pass's staging reads host memory the flush before it wrote).
void forward_layer_major(const Pass& ps) {
  auto* s = ps.s;
  const flyx_bmodel* m = s->m;
  const LayerMajor& lm = layer_major_of(ps.p);
  const cudaStream_t st = ps.v.L.st;
  const int H = m->hidden, pos0 = s->position, snap = s->pass_snap;
  const auto first = layer_major_boundaries(ps.rows, lm, pos0);
  const int subs = int(first.size()) - 1;
  if (subs > lm.slots || !lm.params) throw std::logic_error("cuda: a layer-major pass past its buffers");
  DevParams* const P0 = s->P;
  struct Restore {
    flyx_seq* s;
    int position, snapshot;
    DevParams* P;
    ~Restore() {
      s->position = position;
      s->pass_snap = snapshot;
      s->P = P;
    }
  } restore{s, pos0, snap, P0};
  std::vector<ResState> res(static_cast<size_t>(subs));
  std::vector<Pass> sub(static_cast<size_t>(subs), ps);
  std::vector<ScoreRun> sub_score(static_cast<size_t>(subs));
  bool score_before_last = false;
  for (int j = 0; j < subs; ++j) {
    Pass& q = sub[size_t(j)];
    q.rows = first[size_t(j) + 1] - first[size_t(j)];
    if (q.rows <= FLYX_MAX_ROWS) throw std::logic_error("cuda: a layer-major sub-pass of a round's rows");
    q.v.b = layer_major_slot(m, lm, ps.v.b, j, first[size_t(j)]);
    q.sample_last = ps.sample_last && j + 1 == subs;
    q.sub = j;
    q.subs = subs;
    q.enclosing_rows = ps.rows;
    q.enclosing_position = pos0;
    q.embed_lo = nullptr;
    q.score = nullptr;
    if (ps.score && ps.score->targets_host) {
      bool any_active = false;
      for (int r = 0; r < q.rows; ++r) {
        if (ps.score->targets_host[first[size_t(j)] + r] >= 0) {
          any_active = true;
          break;
        }
      }
      if (any_active) {
        sub_score[size_t(j)] = {ps.score->targets_host + first[size_t(j)], ps.score->targets_dev + first[size_t(j)],
                                ps.score->out_dev + first[size_t(j)], q.rows, ps.score->top_logprobs};
        q.score = &sub_score[size_t(j)];
        if (j + 1 != subs) score_before_last = true;
      }
    }
    if (ps.embed_lo) {
      const int lo = ps.embed_lo[j], hi = ps.embed_lo[j + 1];
      q.n_embeds = hi - lo;
      q.embeds = hi > lo ? ps.embeds + size_t(lo) * size_t(H) : nullptr;
      q.embed_rows = hi > lo ? ps.embed_rows + lo : nullptr;
    }
    if (ps.pos_3d) q.pos_3d = ps.pos_3d + size_t(first[size_t(j)]) * 3;
    if (ps.mtp_pos_3d) q.mtp_pos_3d = ps.mtp_pos_3d + size_t(first[size_t(j)]) * 3;
    res[size_t(j)].x_cur = q.v.b.x;
    q.res = &res[size_t(j)];
  }
  // The pass's steps, planned once for its nodes and sub-passes and admitted against the matching plan's before any of
  // its work -- the sub-passes' parameters, a staging, an expert hold's copies, the scope's tail preload and first
  // pulls, a kernel: a refusal starts nothing (PagedPassScope::admit).
  auto* bm = const_cast<flyx_bmodel*>(m);
  // Manifest multi-slice offsets follow slice_rows(rows, sub_rows) from row 0; an unaligned follow-up turn shifts
  // slice boundaries, so fall back to direct fixed-VA mapping when pos0 is not alignment-aligned on subs > 1
  // (or when earlier sub-passes run scored HeadBlock slices beyond the manifest's last-slice-only HEAD step).
  const bool aligned_slices = (subs <= 1) || (pos0 % lm.alignment == 0 && !score_before_last);
  // The pass's feature taps and the rows they hold (its admission's plan's, decided the same way ahead of it).
  const PagedTapWindow taps =
      paged_tap_window(m, s, ps.p, ps.rows,
                       paged::PagedPassScope::matching_plan_chunk(m, ps.rows, lm.sub_rows, /*layer_major=*/true,
                                                                  /*active=*/true, aligned_slices));
  const PrefillSteps steps = layer_major_prefill_steps(ps, sub, first, taps);
  paged::PassAdmission admission = paged::PagedPassScope::admit(bm, ps.rows, lm.sub_rows, /*layer_major=*/true,
                                                                /*active=*/true, s, aligned_slices, steps.needs);
  for (int j = 0; j < subs; ++j) params_at(P0, lm.params + j, first[size_t(j)], st);  // P at each sub-pass's first row
  auto at = [&](int j) {
    s->position = pos0 + first[size_t(j)];
    s->P = lm.params + j;
    // A recurrent layer saves exactly the sub-pass containing the checkpoint. At a cut the next sub-pass
    // saves its input state, which is the preceding sub-pass's output state.
    s->pass_snap = snap >= s->position && snap < s->position + sub[size_t(j)].rows ? snap : -1;
  };
  const size_t nodes = ps.p->nodes.size();
  const bool pageable = !s->page_layers.empty();
  auto kv_of = [&](size_t i) {
    if (ps.p->nodes[i].kind != FLYX_NODE_RUN || !ps.p->block[i]) return -1;
    if (const auto* a = std::get_if<AttnBlock>(ps.p->block[i])) return a->kv;
    if (const auto* r = std::get_if<RelAttnBlock>(ps.p->block[i])) return r->kv;
    return -1;
  };
  const PassProfiler prof(ps, 0, nodes);
  // Earlier sub-passes write into the same cache a later one reads. A copy launched ahead on another
  // stream (including a different staging parity) could read that range before its producer writes it.
  s->stage_begin({}, st);
  int max_sub_rows = 0;
  std::vector<int> sub_rows_vec(static_cast<size_t>(subs), 0);
  for (int j = 0; j < subs; ++j) {
    sub_rows_vec[size_t(j)] = sub[size_t(j)].rows;
    max_sub_rows = std::max(max_sub_rows, sub[size_t(j)].rows);
  }
  paged::PagedPassScope paged_pass(std::move(admission), st, ps.p->temporary, ps.return_to_decode);
  PagedRowPassScope row_scope(bm, &paged_pass);
  row_scope.set_tap_program(ps.p);
  row_scope.attach(res.data(), first.data(), sub_rows_vec.data(), subs, taps);
  std::vector<char> span_skip_collapse(steps.plan.spans.size(), 0);
  for (size_t k = 0; k < steps.plan.spans.size(); ++k)
    span_skip_collapse[k] = span_skips_collapse_before_last(ps.p, steps.plan.spans[k]) ? 1 : 0;
  auto node_runs_for_sub = [&](size_t i, int j) -> bool {
    const flyx_node& nd = ps.p->nodes[i];
    const Block* blk = ps.p->block[i];
    const int sp_idx = steps.plan.span_of[i];
    if (sp_idx >= 0) {
      if (node_rows(taps, nd, blk, first[size_t(j)], sub[size_t(j)].rows) <= 0) return false;
      if ((last_row_head(nd, blk) || (span_skip_collapse[size_t(sp_idx)] && head_hc_collapse(nd, blk))) &&
          j + 1 != subs && !sub[size_t(j)].score)
        return false;
      return true;
    }
    return !(last_row_head(nd, blk) && j + 1 != subs && !sub[size_t(j)].score);
  };
  // Ahead of node i of sub-pass j: before_node, told the node that sub-pass runs next in the node's step
  // (allow_same_span), or the HC SCATTER's next mix that takes its deferred scatter (next_fused, no step between).
  auto before = [&](Pass& cur, size_t i, int j, bool allow_same_span) {
    const LayerMajorLookahead la = layer_major_lookahead(
        i, nodes, steps.plan.span_of, allow_same_span, row_scope.rows_active(), node_is_hc_scatter(ps.p, i),
        [&](size_t k) { return node_runs_for_sub(k, j); },
        [&](size_t k) { return node_takes_hc_scatter(ps.p, k); });
    const bool run = la.kind != LayerMajorLookaheadKind::none &&
                     ps.p->nodes[la.next_node].kind == FLYX_NODE_RUN && ps.p->block[la.next_node];
    const bool same_span = run && la.kind == LayerMajorLookaheadKind::same_span;
    before_node(cur, i, same_span ? la.next_node : kNoNode);
    cur.res->next_in_step = same_span && !row_scope.rows_active();
    if (run && la.kind == LayerMajorLookaheadKind::hc_scatter) {
      cur.next_block = ps.p->block[la.next_node];
      cur.next_fused = true;
    }
  };
  // A node outside every step, over the sub-passes in turn (the head of the last row: the last sub-pass alone).
  auto run_free = [&](size_t i) {
    const flyx_node& nd = ps.p->nodes[i];
    const Block* blk = ps.p->block[i];
    const int flushed_kv = pageable ? kv_of(i) : -1;
    for (int j = (last_row_head(nd, blk) && !score_before_last) ? subs - 1 : 0; j < subs; ++j) {
      if (last_row_head(nd, blk) && j + 1 != subs && !sub[size_t(j)].score) continue;
      at(j);
      Pass& cur = sub[size_t(j)];
      const NodeOp op = node_op(m, nd, blk, cur.rows, ps.rows);
      if (!op.leave) {
        paged_pass.map_workspace_only(op.bytes);
        paged_pass.bind_op(m, op.op_rows, ps.rows, op.kind, op.is_global, op.has_loop, op.moe_experts, &cur);
      } else if (row_scope.rows_active()) {
        cur.v.b.x = cur.res->x_cur;
      }
      before(cur, i, j, /*allow_same_span=*/false);
      if (audit::on())
        if (const char* kind = audit_step_kind(nd, blk)) audit::step(kind, nd.block, cur.rows);
      exec_node(cur, i);
      flush_pending_hc_write(cur);  // the next sub-pass's rows run next
      if (row_scope.rows_active()) {
        flush_pending_hc_scatter(cur);
        flush_pending_moe_sum(cur);
      }
      cur.res->clear_staged();
      if (flushed_kv >= 0) s->flush_page_layer(flushed_kv, s->position, cur.rows);
      if (nd.kind == FLYX_NODE_LOOP_NEXT) row_scope.on_step_end(j);
    }
  };
  // A step's nodes, one step a sub-pass that runs any of them (the list's entries, in turn): each sub-pass's nodes
  // between its begin_step and end_step.
  size_t need_cursor = 0;
  auto run_span = [&](size_t k) {
    const StepSpan& sp = steps.plan.spans[k];
    const size_t span_needs_end = steps.first_need[k] + steps.need_count[k];
    for (int j = 0; j < subs; ++j) {
      if (need_cursor >= span_needs_end || steps.needs[need_cursor].slice != j) continue;
      at(j);
      Pass& cur = sub[size_t(j)];
      const paged::StepNeed& need = take_need(steps, &need_cursor, sp, j);
      paged_pass.begin_step(need.kind, need.visit, need.slice, need.workspace_bytes);
      row_scope.bind_step(need.kind, need.visit, need.slice, steps.need_loop[k] != 0, &cur);
      ResState::PendingHcWrite next_write{};
      size_t pull_after = sp.begin;
      for (size_t i = sp.begin; i <= sp.last_member; ++i)
        if (node_runs_for_sub(i, j)) pull_after = i;
      for (size_t i = sp.begin; i < sp.end; ++i) {
        if (!node_runs_for_sub(i, j)) continue;
        const flyx_node& nd = ps.p->nodes[i];
        const Block* blk = ps.p->block[i];
        if (i != sp.begin && row_scope.rows_active()) cur.v.b.x = cur.res->x_cur;
        const NodeOp op = node_op(m, nd, blk, node_rows(taps, nd, blk, first[size_t(j)], cur.rows), ps.rows);
        if (!op.leave)
          paged_pass.bind_op(m, op.op_rows, ps.rows, op.kind, op.is_global, op.has_loop, op.moe_experts, &cur);
        before(cur, i, j, /*allow_same_span=*/true);
        if (audit::on()) {
          if (nd.kind == FLYX_NODE_TAP) audit::step("tap", nd.block, cur.rows);
          else if (const char* kind = audit_step_kind(nd, blk)) audit::step(kind, nd.block, cur.rows);
        }
        if (i + 1 == sp.end && sp.end < nodes && !row_scope.rows_active() && m->hc_static &&
            steps.plan.span_of[sp.end] >= 0 && node_runs_for_sub(sp.end, j))
          next_write = carry_hc_write(cur, i);
        if (!next_write) exec_node(cur, i);
        if (const int kv = pageable ? kv_of(i) : -1; kv >= 0) s->flush_page_layer(kv, s->position, cur.rows);
        if (i == pull_after) paged_pass.issue_next_pull();
      }
      flush_step_pending(cur, row_scope.rows_active());
      cur.res->pending_hc_write = next_write;
      cur.res->clear_staged();
      paged_pass.end_step();
      row_scope.on_step_end(j);
    }
  };
  for (size_t i = 0; i < nodes;) {
    const int span = steps.plan.span_of[i];
    size_t to = i + 1;
    if (span < 0) {
      run_free(i);
    } else {
      run_span(size_t(span));
      to = steps.plan.spans[size_t(span)].end;
    }
    s->position = pos0;
    s->P = P0;
    prof.mark_range(i + 1, to);
    i = to;
  }
  bool expert_work = false, ahead_work = false;
  for (int j = 0; j < subs; ++j) {
    at(j);
    expert_work = expert_work || res[size_t(j)].expert_work;
    ahead_work = ahead_work || res[size_t(j)].ahead_work;
    flush_all_pending(sub[size_t(j)]);
  }
  s->position = pos0;
  s->P = P0;
  if (expert_work) join_side(s->expert_side, st);
  if (ahead_work) join_side(s->ahead_side, st);
  s->stage_end(st);
  if (pageable && ps.pages_flushed) *ps.pages_flushed = true;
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
