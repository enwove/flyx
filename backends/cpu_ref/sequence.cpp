// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "backends/cpu_ref/head.h"
#include "backends/cpu_ref/layers.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

void reset_state(RefSeq* s) {
  const auto& states = s->m->states;
  for (auto& sl : s->slot) {
    sl.S.assign(states.size(), {});
    sl.conv.assign(states.size(), {});
    sl.sc.assign(states.size(), {});
    sl.replay_valid = false;
    for (size_t i = 0; i < states.size(); ++i) {
      if (states[i].kind == FLYX_STATE_GDN) {
        const auto& g = states[i];
        sl.S[i].assign(size_t(g.nv) * g.dv * g.dk, 0.0);
        sl.conv[i].assign(size_t(g.conv - 1) * cdim_of(g), 0.0);
      } else if (states[i].kind == FLYX_STATE_PLE) {
        const auto& st = states[i];
        sl.sc[i].assign(size_t(st.conv - 1) * st.channels, 0.0);
        sl.sc[i].insert(sl.sc[i].end(), st.width, -1.0);
      } else if (states[i].kind == FLYX_STATE_SHORTCONV) {
        const auto& sc = states[i];
        sl.sc[i].assign(size_t(sc.conv - 1) * size_t(sc.channels), 0.0);
      }
    }
  }
  s->position = 0;
  s->round = 0;
  s->rope_delta = 0;
  s->prev_pos3d_at = -1;
  s->head_pos = -1;
  s->stopped = false;
  s->ring_logprobs.clear();
}

void accept(RefSeq* s, int width) {
  const flyx_gen_params& g = s->gen;
  const int n_stop = std::min<int>(g.n_stop_ids, FLYX_MAX_STOP_IDS);
  flyx_round_result r{};
  r.seq_no = ++s->seq_no;
  if (s->stopped) {
    s->noop = true;
    r.stopped = 1;
    r.position = s->position;
    s->ring.push_back(r);
    return;
  }
  const int n = accepted_drafts(s->drafts.data(), s->choice.data(), width, g.stop_ids, n_stop);
  r.n_tokens = n + 1;
  r.n_accepted = n;
  for (int i = 0; i <= n; ++i) {
    r.tokens[i] = s->choice[i];
    count_token(s, s->choice[i]);
  }
  r.n_drafts = width;
  for (int i = 0; i < width; ++i) r.drafts[i] = s->drafts[i], r.parents[i] = i - 1;
  s->last_n = n;
  s->last_slot = cur_slot(s);
  s->start = s->position;
  s->position += n + 1;
  s->anchor = s->choice[n];
  s->round += 1;
  s->stopped = reply_ends(s->choice[n], s->position, g.limit, s->max_ctx, g.stop_ids, n_stop);
  r.stopped = s->stopped;
  r.position = s->position;
  s->ring.push_back(r);
  if (g.want_logprobs && int(s->row_logprobs.size()) >= n + 1) {
    record_ring_logprobs(s, r.seq_no,
                         std::vector<flyx_token_logprob>(s->row_logprobs.begin(), s->row_logprobs.begin() + n + 1));
  }
}

void fold_into(RefSeq* s, int from, int to, int rows) {
  const auto& states = s->m->states;
  Slot& a = s->slot[from];
  Slot& b = s->slot[to];
  for (size_t L = 0; L < states.size(); ++L) {
    const auto& st = states[L];
    if (st.kind == FLYX_STATE_GDN) {
      const int nv = st.nv, dk = st.dk, dv = st.dv, cdim = cdim_of(st), u = std::max(st.updates, 1);
      Vec S = a.S[L], win = a.conv[L];
      for (int r = 0; r < rows; ++r) {
        for (int vh = 0; vh < nv; ++vh) {  // the row's u steps of value head vh, as its mixer stored them
          const size_t at = size_t(r) * nv + vh;
          double* Sh = &S[size_t(vh) * dv * dk];
          const double *k = &a.k[L][at * u * dk], *v = &a.v[L][at * u * dv];  // q, unread without an output: k
          if (st.gdn_rule == FLYX_GDN_RULE_SSM) ssm_row(Sh, k, k, v, a.beta[L][at], a.g[L][at], 0.0, dk, dv, nullptr);
          else gdn_product_row(Sh, k, k, v, &a.beta[L][at * u], a.g[L][at], u, dk, dv, nullptr);
        }
        conv_push(win.data(), &a.mixed[L][size_t(r) * cdim], cdim, st.conv);
      }
      b.S[L] = std::move(S);
      b.conv[L] = std::move(win);
    } else if (st.kind == FLYX_STATE_PLE) {
      Vec win = a.sc[L];
      for (int r = 0; r < rows; ++r) {
        const auto* input = a.sc_in[L].data() + size_t(r) * (st.channels + 1);
        ple_push(win, st, input, int32_t(input[st.channels]));
      }
      b.sc[L] = std::move(win);
    } else if (st.kind == FLYX_STATE_SHORTCONV) {
      Vec win = a.sc[L];
      for (int r = 0; r < rows; ++r)
        conv_push(win.data(), &a.sc_in[L][size_t(r) * size_t(st.channels)], st.channels, st.conv);
      b.sc[L] = std::move(win);
    }
  }
}

void commit(RefSeq* s) {
  if (s->noop) return;
  const int from = s->last_slot, to = flyx_round_slot(from + 1);
  fold_into(s, from, to, s->last_n + 1);
  s->slot[from].replay_valid = true;
  s->slot[from].start_pos = s->start;
  s->slot[from].rows = s->last_n + 1;
  s->slot[from].rope_delta = s->rope_delta;
  s->slot[to].replay_valid = false;
}

void ensure_slot_buffers(RefSeq* s) {
  const size_t n = s->m->states.size();
  for (auto& sl : s->slot) {
    sl.k.resize(n);
    sl.v.resize(n);
    sl.beta.resize(n);
    sl.g.resize(n);
    sl.mixed.resize(n);
    sl.sc_in.resize(n);
  }
}

}  // namespace flyx::backends::cpu_ref
