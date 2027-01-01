// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Rounds of several sequences: what one of them asks of its sequences, its rows, graph and launch.
#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/ple_io.h"
#include "backends/cuda/runtime/runner_parts.h"

namespace flyx::cuda {

// ---- rounds of several sequences ---------------------------------------------------------------------
// Two round plans that run the same nodes after their drafting, by the same implementations (accept takes each
// plan's own width).
bool same_target(const flyx_plan* a, const flyx_plan* b) {
  size_t i = target_start(a), j = target_start(b);
  if (a->nodes.size() - i != b->nodes.size() - j) return false;
  for (; i < a->nodes.size(); ++i, ++j) {
    const flyx_node &x = a->nodes[i], &y = b->nodes[j];
    if (x.kind != y.kind || x.block != y.block || (x.kind != FLYX_NODE_ACCEPT && x.arg0 != y.arg0) ||
        a->impl[i] != b->impl[j])
      return false;
  }
  return true;
}

namespace {

// The class of a round plan's target among the model's round plans: the plans whose rounds run the same nodes after
// their drafting (same_target) share one number, which no later plan is given once they are freed.  0: a plan the
// model keeps no count of.
int target_class(flyx_bmodel* m, const flyx_plan* p) {
  std::lock_guard<std::mutex> lock(m->graph_mu);
  const auto it = m->round_graphs.find(p);
  if (it == m->round_graphs.end()) return 0;
  if (!it->second.target) {
    for (const auto& [q, g] : m->round_graphs)
      if (g.target && same_target(q, p)) {
        it->second.target = g.target;
        break;
      }
    if (!it->second.target) it->second.target = ++m->targets;
  }
  return it->second.target;
}

// A sequence's slice of the batch's rows, from row `first`; the scratch buffers (attention partials, the GEMM
// staging) are shared, as one sequence's kernels at a time use them.
RowView slice(const RowView& v, const flyx_bmodel* m, int first) {
  const RowNeeds& n = m->need;
  const size_t r = size_t(first), H = size_t(m->hidden);
  RowView s = v;
  s.b.tokens += r;
  s.b.choice += r;
  s.b.x += r * H;
  s.b.h += r * H;
  s.b.proj += r * size_t(v.ld_proj);
  s.b.act += r * size_t(v.ld_act);
  s.b.gdn_o += r * size_t(n.gdn_o);
  s.b.qbuf += r * size_t(n.q);
  if (s.b.feats) s.b.feats += r * size_t(v.ld_feats);
  if (s.b.cx) s.b.cx += r * size_t(n.cx);
  if (s.b.ckv) s.b.ckv += r * size_t(v.ld_ckv);
  if (s.b.mcat) s.b.mcat += r * 2 * H;
  if (s.b.mx) s.b.mx += r * H;
  if (s.b.mhn) s.b.mhn += r * H;
  if (s.b.lora) s.b.lora += r * size_t(n.lora);
  if (s.b.pli) s.b.pli += r * size_t(n.per_layer);
  if (s.b.hc_wide) {  // a stack of hyper-connections: its wide residual, the mixes' norms and injections
    const size_t W = size_t(n.hc_streams) * H;
    s.b.hc_wide += r * W;
    s.b.hc_norm += r * W;
    s.b.hc_inject += r * size_t(n.hc_streams);
  }
  s.logits += r * size_t(m->vocab);
  return s;
}

// batch_fault_for_test's point: the next round of several sequences that comes to it fails there, once, as a driver
// call refused there would.
std::atomic<int> g_batch_fault{kBatchFaultNone};

void batch_fault(int point) {
  if (g_batch_fault.load(std::memory_order_relaxed) != point) return;  // (a load, as every round asks)
  int armed = point;
  if (g_batch_fault.compare_exchange_strong(armed, kBatchFaultNone, std::memory_order_relaxed))
    ck(cudaErrorLaunchOutOfResources, "launch_batch (batch_fault_for_test)");
}

}  // namespace

void batch_fault_for_test(int point) { g_batch_fault.store(point, std::memory_order_relaxed); }

int launch_batch(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens,
                 int32_t n) {
  if (!plans || !seqs || !gens || n < 1) return fail("launch_batch: invalid batch");
  // (the round's tables and its graphs' keys hold that many sequences; the engine plans no batch of more)
  if (n > FLYX_MAX_ROWS) return fail("launch_batch: more than FLYX_MAX_ROWS sequences");
  for (int i = 0; i < n; ++i) {
    if (!seqs[i]) return no_sequence("launch_batch");
    if (!plans[i] || seqs[i]->m != plans[i]->m) return fail("launch_batch: invalid plan");
  }
  if (n == 1) return launch(plans[0], seqs[0], gens[0]);
  for (int i = 0; i < n; ++i) seqs[i]->ple_prefetch.end_prefill();
  flyx_bmodel* m = seqs[0]->m;
  std::shared_lock residency(m->residency_mu);
  m->residency_barrier.store(nullptr);
  // Each member's paged K/V and Strata draft pointers bound under the decode plan before anything reads them
  // (shares_round asks each sequence's strata_phase, which its draft's pointers decide); its Strata scratch sized by
  // its own rows, as its own round's (submit_round) and its strata attention in a batch's (check_strata_rows) are.
  // An OWNER's planes the live plan lays out otherwise throw (bind_kv.cpp require_own_planes), as a CUDA failure
  // does: the C ABI's error, before any member's round goes out.
  const bool decode_plan = m->paged && m->paged->has_plan() && m->paged->plan_phase() == 1u;
  if (decode_plan) {
    // Every member's planes grown to its round's rows (a decode plan backs them as the position comes to them:
    // ensure_active_paged_kv) and backed, before any member's sync, which materializes its Strata draft from them.
    for (int i = 0; i < n; ++i) {
      if (seqs[i]->m != m || plans[i]->phase != FLYX_PHASE_ROUND) continue;
      const int r_rows = std::max(plans[i]->width + 1, 1);
      const int64_t r_end = int64_t(seqs[i]->position) + int64_t(seqs[i]->in_flight_rows()) + int64_t(r_rows);
      if (const int rc = guarded([&] {
            return paged::ensure_active_paged_kv(m, seqs[i], r_end, seqs[i]->st, /*lock_prefill=*/true), 0;
          }))
        return rc;
      if (const int rc = refuse_unbacked_round(seqs[i], "launch_batch", r_rows)) return rc;
    }
    if (const int rc = guarded([&] {
          for (int i = 0; i < n; ++i)
            if (seqs[i]->m == m && plans[i]->phase == FLYX_PHASE_ROUND)
              paged::sync_paged_kv_pointers(m, seqs[i], /*materialize_draft=*/true, plans[i]->width + 1);
          return 0;
        }))
      return rc;
  }
  // A model without batched rounds (no BatchRounds) submits on each sequence's stream, and the rounds of a plan that
  // computes experts or a dense MLP on the CPU or stages experts from pageable memory (a sequence's own round's work,
  // on its own stream) or streams dense weights (it copies them from the host on every round) run one
  // after the other too, as do the rounds that share none (shares_round: the model's stack, or run_batch's own
  // blocks).
  const bool serial = !m->batch || m->paged_any_cpu_decode || m->paged_any_pageable_decode ||
                      m->paged_streamed_dense_decode || m->paged_any_cpu_dense_decode ||
                      !shares_round(plans, seqs, gens, n);
  // One by one, submit_round maps a load-time sequence's planes itself (phase 2, no paged weights) before its round.
  const bool maps_direct = serial && m->paged && m->paged->has_plan() && m->paged->plan_phase() == 2u &&
                           !paged::has_paged_weights(m);
  auto validate = [&](int i) {
    if (plans[i]->phase != FLYX_PHASE_ROUND || seqs[i]->m != m)
      return fail("launch_batch: round plans of the sequences' model");
    for (int j = 0; j < i; ++j)
      if (seqs[j] == seqs[i]) return fail("launch_batch: a sequence twice");
    if (const int rc = validate_round(plans[i], seqs[i], gens[i])) return rc;
    const int r_rows = std::max(plans[i]->width + 1, 1);
    const int64_t r_end = int64_t(seqs[i]->position) + int64_t(seqs[i]->in_flight_rows()) + int64_t(r_rows);
    if (const int rc = guarded([&] {
          ensure_seq_demand_buffers(seqs[i], r_end, seqs[i]->st);
          return 0;
        }))
      return rc;
    // Every member's planes backed before the first member's round goes out (under a decode plan: above, before the
    // members' sync).
    return (maps_direct || decode_plan) ? 0 : refuse_unbacked_round(seqs[i], "launch_batch", r_rows);
  };
  if (serial)
    return launch_serial_batch(
        n, validate,
        [&](int i) {
          if (const int rc = i > 0 ? guarded([] { return batch_fault(kBatchFaultSerial), 0; }) : 0) return rc;
          return submit_round(plans[i], seqs[i], gens[i]);
        },
        [&](int i) { seqs[i]->keep_failed_launch(g_error); });
  int rows = 0;
  for (int i = 0; i < n; ++i) {
    if (const int rc = validate(i)) return rc;
    rows += plans[i]->width + 1;
  }
  // Canonicalize sequence order by pointer so equivalent batches share one cached graph regardless of caller order.
  int ord[FLYX_MAX_ROWS];
  for (int i = 0; i < n; ++i) ord[i] = i;
  std::sort(ord, ord + n, [&](int a, int b) { return uintptr_t(seqs[a]) < uintptr_t(seqs[b]); });

  BatchRounds& B = *m->batch;
  bool any_qsa = false;
  for (int i = 0; i < n; ++i) any_qsa = any_qsa || !seqs[ord[i]]->qsa_layers.empty();
  // Whether this round is out on the batch's stream: once its launches there begin (a first launch that is refused
  // counts too: an error does not say how far the launches came; a graph of the whole round that is refused launched
  // nothing and leaves it unset).  A failure before that refuses the batch: nothing of the round ran, and the caller
  // launches its rounds one by one (what went out ahead of it writes no sequence's state: on the sequences' own
  // streams their requests' parameters, their prefixes' copies and the zeros of the windows of a sequence with no row
  // yet, which a round of each alone sends again, and the context step on the taps their rounds kept (settle_kept),
  // whose rows are the ones a round of each alone writes; on the batch's stream the round's tables, the model's).
  // From then on a failure is its sequences' own (below).
  bool out = false;
  const int rc = guarded([&] {
    if (any_qsa) {
      for (int i = 0; i < n; ++i)
        if (!seqs[ord[i]]->qsa_layers.empty()) seqs[ord[i]]->qsa_round_dirty = true;
      if (m->qsa_stage_held.load(std::memory_order_acquire) > 0) {
        std::lock_guard prefill_lock(m->prefill_mu);
        release_qsa_stage(m);
      }
    }
    std::lock_guard<std::mutex> lock(B.mu);
    flyx_seq* lead = seqs[ord[0]];
    BatchPass bp;
    bp.rows = rows;
    bp.v.b = lead->own;
    bp.v.logits = lead->logits;
    bp.v.ld_proj = m->need.proj;
    bp.v.ld_act = m->need.act;
    bp.v.ld_feats = m->need.feats;
    bp.v.ld_ckv = m->need.ckv;
    bp.v.ld_lora = m->need.lora;
    bp.v.L = Launch{B.st, &lead->own.scratch, &m->opt.kernels, nullptr, &B.side};
    bp.v.L.round_rows = true;
    BatchKey key;
    key.n = n;
    bool any_page_exact = false;
    for (int i = 0, at = 0; i < n; ++i) {
      const int idx = ord[i];
      flyx_seq* s = seqs[idx];
      s->kept_state = true;  // as submit_round: the round writes rows from its position on
      if (decode_plan) zero_fresh_windows(s);  // (as submit_round too: after the members' sync above)
      if (s->bus_bill) s->bus_bill->launch(false);
      const int seq_rows = plans[idx]->width + 1;
      const int strata = s->strata_phase(seq_rows);
      if (s->has_page_exact(strata, seq_rows)) any_page_exact = true;
      s->snap_pos = -1;  // rounds write the round slots
      set_gen(s, gens[idx]);
      set_drafts(s, gens[idx]);
      // A batch's graph is the same for every launch of its key: its copy chunks are planned at the start of the
      // sequence's span of positions, which the key holds (copy_epoch below).
      const int copy_epoch = s->copy_ring > 0 && strata == kStrataAll ? s->position / kCopyPrefixSpan : -1;
      copy_for(s, strata, seq_rows, copy_epoch < 0 ? 0 : copy_epoch * kCopyPrefixSpan);  // on the sequence's stream, before the batch's waits
      late_before(s, seq_rows, true);  // (a checkpoint's rings these rows would reach: ahead too)
      settle_kept(s);  // the round's context step writes its rows, after every row before them
      settle_fold(s);  // its gated delta nets start from its last round's state
      // The batch's stream after everything on the sequence's (its rounds in flight, the uploads above).
      CK(cudaEventRecord(s->ready_ev, s->st));
      CK(cudaStreamWaitEvent(B.st, s->ready_ev, 0));
      Pass ps{plans[idx], s, seq_rows, true, false, penalized(gens[idx])};
      ps.strata = strata;
      ps.want_logprobs = gens[idx]->want_logprobs != 0;
      ps.v = slice(bp.v, m, at);
      bp.seq.push_back(ps);
      bp.first.push_back(at);
      at += ps.rows;
      key.seqs[i] = {uintptr_t(s), uintptr_t(plans[idx]),
                     (ps.want_logprobs ? 1 : 0) | (ps.pen ? 2 : 0) | (ps.strata << 2) | (s->copy_dev ? 16 : 0) |
                         ((copy_epoch + 1) << 5)};
    }
    seq_tables(B, &bp);  // (a stack of relative-position attention: its sequences' tables, ahead of the round)
    ++B.launched;
    B.rows += rows;
    B.sequences += n;
    // A stack whose rows' pass launches nothing of a sequence's own (its tables give every such kernel one launch
    // for all the rows): that pass is a graph of its own, kept by the lead sequence (whose buffers hold the rows),
    // the rows and the plans' target, whichever sequences the rows are; what is launched on the sequences' own
    // state (their drafting and their rows' tokens before, their choice, accept, commit and context after) is
    // launched around it.
    // Kept for other sequences, it serves these where their caches pick the same kernels (BatchRounds::seq_kernels).
    const SharedStack* stack = B.stack;
    const bool one_launch = stack && stack->one_launch && stack->one_launch(bp);
    bool rows_only = one_launch && !any_page_exact && rows_apart(plans[ord[0]], *stack);
    const int target = rows_only ? target_class(m, plans[ord[0]]) : 0;
    rows_only = target > 0;
    const int holders = rows_only ? 1 : n;  // the sequences in whose rooms the graph is held
    if (rows_only) {
      key = BatchKey{};
      key.n = 1;
      key.rows = rows;
      key.target = target;
      key.seqs[0].seq = uintptr_t(lead);
    }
    DraftGroups drafted{};  // (the round's drafting, where this launch runs it)
    // A std::logic_error the rows' pass threw while it was recorded as their graph (BatchPass::own_launch: a launch
    // of a sequence's own where SharedStack::one_launch said none): the round's error once capture_graph has ended
    // the capture, not a refused capture.
    std::exception_ptr own_launch_error;
    auto record = [&] {
      if (rows_only) {
        try {
          run_batch(bp, kBatchRows);
        } catch (const std::logic_error&) {
          own_launch_error = std::current_exception();
          throw;
        }
        return;
      }
      drafted = run_batch(bp);
      for (int i = 0; i < n; ++i) copy_ring(seqs[ord[i]], B.st);
    };
    // A plain MoE model's rounds share one launch with experts off the device (batch_takes): on a layer with a live
    // expert cache, what the round launches on the batch's stream follows the last other stream's turn, as a round
    // alone does (submit_round), in turns of the round's own (paged::ExpertCacheTurn): its sequences' drafting and
    // tokens ahead of the rows here, then the rows and what follows them.  The round graphs' books (graph_mu, before
    // the cache's mutex in the lock order) and the capture, which launches nothing, are kept between the two.
    if (rows_only) {
      paged::ExpertCacheTurn cache_turn(m, B.st);
      out = true;  // (each sequence's drafting and its rows' tokens, ahead of the rows)
      drafted = run_batch(bp, kBatchBefore);
    }
    const uint64_t ggen = m->paged ? m->opened_epoch.load(std::memory_order_relaxed) : 0;
    auto it = any_page_exact ? B.graphs.end() : B.graphs.find(key);
    if (it != B.graphs.end()) {
      // A member restarted since its capture with a publish since (graph_restarted), or paged weights or K/V moved
      // (gather_gen / expert_base_epoch):
      // drop and capture again, as submit_round does for solo rounds.  (A graph of rows alone: one made of other
      // kernels than these rows' too, BatchRounds::seq_kernels; its members are its holders.)
      bool stale = it->second.gather_gen != ggen ||
                   (it->second.expert_base_epoch &&
                    it->second.expert_base_epoch != m->expert_base_epoch.load(std::memory_order_relaxed)) ||
                   (rows_only && it->second.kernels != B.seq_kernels);
      for (int i = 0; i < holders && !stale; ++i)
        stale = graph_restarted(seqs[ord[i]], it->second.restart_gen[i], it->second.layout_gen);
      if (stale) {
        bool synced = false;
        drop_batch_graph(B, it, &synced);
        it = B.graphs.end();
      }
    }
    if (it == B.graphs.end() && !any_page_exact && B.graphs_ok && m->rounds_capture(FLYX_ROUND_GRAPHS_BATCH) &&
        !m->paged_any_pageable_decode && !m->paged_streamed_dense_decode && !m->paged_any_cpu_dense_decode) {
      // Only capture once a batch key repeats enough to amortize graph instantiation cost.
      if (B.hits.size() >= BatchRounds::kMaxHitEntries && B.hits.find(key) == B.hits.end()) B.hits.clear();
      const uint32_t seen = ++B.hits[key];
      if (seen >= (rows_only ? BatchRounds::kRowsGraphWarmHits : BatchRounds::kGraphWarmHits)) {
        B.hits.erase(key);
        ++B.captured;
        Captured c;
        cudaGraphExec_t exec = nullptr;
        std::vector<flyx_seq*> members;
        for (int i = 0; i < holders; ++i) members.push_back(seqs[ord[i]]);
        bp.rows_graph = rows_only;  // (BatchPass::own_launch)
        uint64_t direct_expert_epoch = 0;
        bp.direct_expert_epoch = &direct_expert_epoch;
        for (flyx_seq* s : members) ++s->graph_capture_attempts;
        const bool ok = capture_graph(B.st, record, &c.graph);
        bp.direct_expert_epoch = nullptr;
        const GraphSize size = ok ? graph_size(c.graph, m->graph_prices) : GraphSize{};
        bp.rows_graph = false;
        if (own_launch_error) std::rethrow_exception(own_launch_error);
        // A share of what it takes in each sequence's room for graphs; no room: this batch without
        // (it comes its warm hits more before the next capture).
        const size_t share = (size.bytes + size_t(holders) - 1) / size_t(holders);
        const bool room = ok && make_batch_room(B, members.data(), holders, share);
        if (room && B.graphs.size() >= BatchRounds::kMaxGraphs) {  // before the new one is made: nothing to leak
          auto victim = B.graphs.begin();
          for (auto g = B.graphs.begin(); g != B.graphs.end(); ++g)
            if (g->second.used < victim->second.used) victim = g;
          bool synced = false;
          drop_batch_graph(B, victim, &synced);
        }
        if (room && instantiate(c, &exec, m)) {
          BatchRounds::CachedGraph cg;
          cg.exec = exec;
          cg.used = uint64_t(B.launched);
          cg.share = share;
          for (int i = 0; i < holders; ++i) cg.restart_gen[i] = seqs[ord[i]]->restart_gen;
          cg.layout_gen = m->layout_gen.load(std::memory_order_relaxed);
          cg.gather_gen = ggen;
          cg.expert_base_epoch = direct_expert_epoch;
          cg.drafted = drafted;
          if (rows_only) cg.kernels = B.seq_kernels;
          it = B.graphs.emplace(key, cg).first;
          for (flyx_seq* s : members) {
            s->graph_held += share;
            note_graph(s, size);
          }
          say_graph(m, rows_only ? "batch rows" : "batch round", rows, 0, size);
        } else if (!ok || room) {  // refused (no room: this batch without)
          B.graphs_ok = false;
          if (m->verbose) std::fprintf(stderr, "flyx-cuda: batch graph capture failed, running batches eagerly\n");
        }
      }
    }
    {
      paged::ExpertCacheTurn cache_turn(m, B.st);
      if (it != B.graphs.end()) {
        it->second.used = uint64_t(B.launched);
        for (int i = 0; i < holders; ++i) it->second.ran[i] = seqs[ord[i]]->seq_no + 1;  // the seq_no this launch takes
        batch_fault(kBatchFaultRows);
        CK(cudaGraphLaunch(it->second.exec, B.st));  // (refused, it launched nothing)
      } else {
        out = true;  // (kernel by kernel: out once its launches begin, whichever of them fails)
        batch_fault(kBatchFaultRows);
        record();
      }
      out = true;
      if (rows_only) {
        run_batch(bp, kBatchAfter);
        batch_fault(kBatchFaultOwn);
        for (int i = 0; i < n; ++i) copy_ring(seqs[ord[i]], B.st);
      }
    }
    if (it != B.graphs.end()) ++B.graphed;
    if (stack && stack->one_launch && !one_launch) ++B.by_sequence;
    // (a graph of the whole round holds its capture's drafting)
    if (it != B.graphs.end() && !rows_only) drafted = it->second.drafted;
    B.draft_seqs += drafted.seqs;
    for (int i = 0; i < n; ++i) {
      auto& stats = seqs[i]->graph_stats;
      ++(it != B.graphs.end() ? stats.from_graph : stats.without_graph);
    }
    // The round's events, every driver call of them ahead of the sequences' accounts of the round: a round is each
    // sequence's to read, or (a failure up to the last of these calls) no sequence's.
    batch_fault(kBatchFaultDone);
    CK(cudaEventRecord(B.done, B.st));
    for (int i = 0; i < n; ++i) {
      flyx_seq* s = seqs[ord[i]];
      CK(cudaEventRecord(s->ev[(s->seq_no + 1) % kRing], B.st));  // (the entry's, at the seq_no it takes below)
      CK(cudaStreamWaitEvent(s->st, B.done, 0));  // what the sequence does next, after this round
    }
    CK(cudaGetLastError());
    // No driver call and no launch from here: the accounts are the host's alone (the entry's place among those to
    // read, which may allocate, comes first for each sequence).
    for (int i = 0; i < n; ++i) {
      flyx_seq* s = seqs[ord[i]];
      const auto& phase = bp.seq[size_t(i)];
      s->pending.push_back({'R', phase.rows, phase.want_logprobs});
      ++s->seq_no;
      s->shared_round = B.launched;  // (its head's rows: among the round's, in the lead's logits)
      s->shared_first = bp.first[size_t(i)];
      s->shared_rows = phase.rows;
      if (s->bus_bill) s->bus_bill->submitted(phase);
      s->update_write_hi();
    }
    B.last_lead = lead;
    return 0;
  });
  if (rc == 0) {
    // As submit_round's: the round is out and in every sequence's accounts.
    (void)guarded([&] {
      for (int i = 0; i < n; ++i) late_ahead(seqs[i], plans[i]->width + 1);
      return 0;
    });
    return 0;
  }
  if (!out) return rc;
  // The round failed with work of it out on the batch's stream: some of its sequences may have committed it on the
  // device, and none has it in its accounts.  A batch refused now would be launched again sequence by sequence on
  // top of that, so the failure is each sequence's own, as a serial batch's member's is (launch_serial_batch): its
  // read reports it after its rounds before, and its state is unknown past its position until a rewind, a restore
  // or a snapshot load recovers it (validate_round refuses its rounds till then).  Nothing of the round still runs
  // when a sequence recovers where fail_exception waited for the device or found it lost; a device short of memory
  // can refuse that wait (context_failed), and work of the round may then still run on the batch's streams.
  for (int i = 0; i < n; ++i) {
    seqs[i]->keep_failed_launch(g_error);
    seqs[i]->unread_dropped = true;
  }
  return 0;
}

}  // namespace flyx::cuda
